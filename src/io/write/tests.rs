// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use approx::assert_abs_diff_eq;
use crossbeam_channel::bounded;
use crossbeam_utils::{atomic::AtomicCell, thread};
use marlu::{Jones, LatLngHeight};
use ndarray::prelude::*;
use scopeguard::defer_on_unwind;
use serial_test::serial;
use std::collections::HashSet;
use tempfile::TempDir;
use vec1::{vec1, Vec1};

use super::*;
use crate::{
    averaging::{channels_to_chanblocks, timesteps_to_timeblocks},
    io::read::{MsReader, UvfitsReader, VisRead},
    math::TileBaselineFlags,
};
use marlu::{PolConvention, UvwFrame};

fn synthesize_test_data(
    shape: (usize, usize, usize),
) -> (ArcArray<Jones<f32>, Ix3>, ArcArray<f32, Ix3>) {
    let vis_data = ArcArray::<Jones<f32>, Ix3>::from_shape_fn(shape, |(t, c, b)| {
        let t = t as f32;
        let c = c as f32;
        let b = b as f32;
        Jones::from([
            t + b + c,
            t * 2.0 + b + c,
            t * 3.0 + b + c,
            t * 4.0 + b + c,
            t * 5.0 + b + c,
            t * 6.0 + b + c,
            t * 7.0 + b + c,
            t * 8.0 + b + c,
        ])
    });
    let vis_weights =
        ArcArray::<f32, Ix3>::from_shape_fn(shape, |(t, c, b)| (t + c + b + 1) as f32);

    (vis_data, vis_weights)
}

#[test]
#[serial]
fn test_vis_output_no_time_averaging_no_gaps() {
    let vis_time_average_factor = NonZeroUsize::new(1).unwrap();
    let vis_freq_average_factor = NonZeroUsize::new(1).unwrap();

    let num_timesteps = 5;
    let num_channels = 10;
    let ant_pairs = vec![(0, 1), (0, 2), (1, 2)];

    let obsid = 1090000000;
    let start_timestamp = Epoch::from_gpst_seconds(obsid as f64);

    let time_res = Duration::from_seconds(1.);
    let timesteps = vec1![0, 1, 2, 3, 4];
    let timestamps = Vec1::try_from_vec(
        (0..num_timesteps)
            .map(|i| start_timestamp + time_res * i as f64)
            .collect(),
    )
    .unwrap();
    let timeblocks = timesteps_to_timeblocks(
        &timestamps,
        time_res,
        vis_time_average_factor,
        Some(&timesteps),
    );

    let freq_res = 10e3;
    let fine_chan_freqs = Vec1::try_from_vec(
        (0..num_channels)
            .map(|i| 150_000_000.0 + freq_res * i as f64)
            .collect(),
    )
    .unwrap();

    let spw = &channels_to_chanblocks(
        &fine_chan_freqs,
        freq_res,
        NonZeroUsize::new(1).unwrap(),
        &HashSet::new(),
    )[0];

    let vis_ctx = VisContext {
        num_sel_timesteps: timesteps.len(),
        start_timestamp,
        int_time: time_res,
        num_sel_chans: num_channels,
        start_freq_hz: 128_000_000.,
        freq_resolution_hz: freq_res,
        sel_baselines: ant_pairs.clone(),
        avg_time: 1,
        avg_freq: 1,
        num_vis_pols: 4,
    };
    let tmp_dir = TempDir::new().expect("couldn't make tmp dir");
    let out_vis_paths = vec1![
        (tmp_dir.path().join("vis.uvfits"), VisOutputType::Uvfits),
        (tmp_dir.path().join("vis.ms"), VisOutputType::MeasurementSet)
    ];

    let array_pos = LatLngHeight::mwa();
    let phase_centre = RADec::from_degrees(0., -27.);
    #[rustfmt::skip]
    let tile_xyzs = [
        XyzGeodetic { x: 0., y: 0., z: 0., },
        XyzGeodetic { x: 1., y: 0., z: 0., },
        XyzGeodetic { x: 0., y: 1., z: 0., },
    ];
    let tile_names = ["tile_0_0".into(), "tile_1_0".into(), "tile_0_1".into()];

    let shape = (timesteps.len(), num_channels, ant_pairs.len());
    let (vis_data, vis_weights) = synthesize_test_data(shape);
    let tile_baseline_flags = TileBaselineFlags::new(3, HashSet::new());

    let (tx, rx) = bounded(1);
    let error = AtomicCell::new(false);
    let scoped_threads_result = thread::scope(|scope| {
        // Input visibility-generating thread.
        let data_handle = scope.spawn(|_| {
            for (i_timestep, &timestep) in timesteps.iter().enumerate() {
                let timestamp = timestamps[timestep];
                match tx.send(VisTimestep {
                    cross_data_fb: vis_data.slice(s![i_timestep, .., ..]).to_shared(),
                    cross_weights_fb: vis_weights.slice(s![i_timestep, .., ..]).to_shared(),
                    autos: None,
                    timestamp,
                }) {
                    Ok(()) => (),
                    // If we can't send the message, it's because the channel
                    // has been closed on the other side. That should only
                    // happen because the writer has exited due to error; in
                    // that case, just exit this thread.
                    Err(_) => return Ok(()),
                }
            }

            Ok(())
        });

        // Vis writing thread.
        let write_handle = scope.spawn(|_| {
            defer_on_unwind! { error.store(true); }

            let marlu_mwa_obs_context = None;
            let result = write_vis(
                &out_vis_paths,
                array_pos,
                phase_centre,
                None,
                &tile_xyzs,
                &tile_names,
                Some(obsid),
                &timeblocks,
                time_res,
                Duration::default(),
                PolConvention::MWA,
                UvwFrame::Hyperdrive,
                marlu::VisUnits::Uncalib,
                spw,
                &ant_pairs,
                vis_time_average_factor,
                vis_freq_average_factor,
                marlu_mwa_obs_context,
                false,
                true,
                rx,
                &error,
                None,
            );
            if result.is_err() {
                error.store(true);
            }
            result
        });

        let result: Result<Result<(), VisWriteError>, _> = data_handle.join();
        match result {
            Err(_) | Ok(Err(_)) => result.map(|_| Ok(String::new())),
            Ok(Ok(())) => write_handle.join(),
        }
    });

    match scoped_threads_result {
        Ok(Ok(r)) => r.unwrap(),
        Err(_) | Ok(Err(_)) => panic!("A panic occurred in the async threads"),
    };

    // Read the visibilities in and check everything is fine.
    for (path, vis_type) in out_vis_paths {
        if matches!(vis_type, VisOutputType::Uvfits) {
            // The uvfits file says which hyperdrive commit wrote it.
            let mut fptr = fitsio::FitsFile::open(&path).unwrap();
            let hdu = fptr.primary_hdu().unwrap();
            let git_label: String = hdu.read_key(&mut fptr, "GITLABEL").unwrap();
            assert_eq!(git_label, crate::cli::git_label());
            let software: String = hdu.read_key(&mut fptr, "SOFTWARE").unwrap();
            assert_eq!(software, "mwa_hyperdrive");
        }
        let reader: Box<dyn VisRead> = match vis_type {
            VisOutputType::Uvfits => Box::new(UvfitsReader::new(path, None, None).unwrap()),
            VisOutputType::MeasurementSet => {
                Box::new(MsReader::new(path, None, None, None).unwrap())
            }
        };
        let obs_context = reader.get_obs_context();
        assert_eq!(&obs_context.all_timesteps, &timesteps);

        let expected = vec1![
            start_timestamp,
            start_timestamp + time_res,
            start_timestamp + time_res * 2.0,
            start_timestamp + time_res * 3.0,
            start_timestamp + time_res * 4.0,
        ];
        assert_eq!(
            obs_context.timestamps,
            expected,
            "\ngot (GPS): {:?}\nexpected:  {:?}",
            obs_context.timestamps.mapped_ref(|t| t.to_gpst_seconds()),
            expected.mapped_ref(|t| t.to_gpst_seconds())
        );

        assert_eq!(obs_context.time_res, Some(time_res));
        assert_eq!(obs_context.freq_res, Some(freq_res));

        let avg_shape = (
            obs_context.fine_chan_freqs.len(),
            vis_ctx.sel_baselines.len(),
        );
        let mut avg_data = Array2::zeros(avg_shape);
        let mut avg_weights = Array2::zeros(avg_shape);
        let flagged_fine_chans: HashSet<u16> =
            obs_context.flagged_fine_chans.iter().copied().collect();

        for i_timestep in 0..timesteps.len() {
            reader
                .read_crosses(
                    avg_data.view_mut(),
                    avg_weights.view_mut(),
                    i_timestep,
                    &tile_baseline_flags,
                    &flagged_fine_chans,
                )
                .unwrap();

            assert_abs_diff_eq!(vis_data.slice(s![i_timestep, .., ..]), avg_data);
            assert_abs_diff_eq!(
                vis_weights.slice(s![i_timestep, .., ..]),
                avg_weights.view()
            );
        }
    }
}

#[test]
#[serial]
fn test_vis_output_conventions_round_trip() {
    let vis_time_average_factor = NonZeroUsize::new(1).unwrap();
    let vis_freq_average_factor = NonZeroUsize::new(1).unwrap();

    let num_timesteps = 5;
    let num_channels = 10;
    let ant_pairs = vec![(0, 1), (0, 2), (1, 2)];

    let obsid = 1090000000;
    let start_timestamp = Epoch::from_gpst_seconds(obsid as f64);

    let time_res = Duration::from_seconds(1.);
    let timesteps = vec1![0, 1, 2, 3, 4];
    let timestamps = Vec1::try_from_vec(
        (0..num_timesteps)
            .map(|i| start_timestamp + time_res * i as f64)
            .collect(),
    )
    .unwrap();
    let timeblocks = timesteps_to_timeblocks(
        &timestamps,
        time_res,
        vis_time_average_factor,
        Some(&timesteps),
    );

    let freq_res = 10e3;
    let fine_chan_freqs = Vec1::try_from_vec(
        (0..num_channels)
            .map(|i| 150_000_000.0 + freq_res * i as f64)
            .collect(),
    )
    .unwrap();

    let spw = &channels_to_chanblocks(
        &fine_chan_freqs,
        freq_res,
        NonZeroUsize::new(1).unwrap(),
        &HashSet::new(),
    )[0];

    let vis_ctx = VisContext {
        num_sel_timesteps: timesteps.len(),
        start_timestamp,
        int_time: time_res,
        num_sel_chans: num_channels,
        start_freq_hz: 128_000_000.,
        freq_resolution_hz: freq_res,
        sel_baselines: ant_pairs.clone(),
        avg_time: 1,
        avg_freq: 1,
        num_vis_pols: 4,
    };
    let tmp_dir = TempDir::new().expect("couldn't make tmp dir");
    let out_vis_paths = vec1![
        (tmp_dir.path().join("iau.uvfits"), VisOutputType::Uvfits),
        (tmp_dir.path().join("iau.ms"), VisOutputType::MeasurementSet)
    ];

    let array_pos = LatLngHeight::mwa();
    let phase_centre = RADec::from_degrees(0., -27.);
    #[rustfmt::skip]
    let tile_xyzs = [
        XyzGeodetic { x: 0., y: 0., z: 0., },
        XyzGeodetic { x: 1., y: 0., z: 0., },
        XyzGeodetic { x: 0., y: 1., z: 0., },
    ];
    let tile_names = ["tile_0_0".into(), "tile_1_0".into(), "tile_0_1".into()];

    let shape = (timesteps.len(), num_channels, ant_pairs.len());
    let (vis_data, vis_weights) = synthesize_test_data(shape);
    let tile_baseline_flags = TileBaselineFlags::new(3, HashSet::new());

    let (tx, rx) = bounded(1);
    let error = AtomicCell::new(false);
    let scoped_threads_result = thread::scope(|scope| {
        // Input visibility-generating thread.
        let data_handle = scope.spawn(|_| {
            for (i_timestep, &timestep) in timesteps.iter().enumerate() {
                let timestamp = timestamps[timestep];
                match tx.send(VisTimestep {
                    cross_data_fb: vis_data.slice(s![i_timestep, .., ..]).to_shared(),
                    cross_weights_fb: vis_weights.slice(s![i_timestep, .., ..]).to_shared(),
                    autos: None,
                    timestamp,
                }) {
                    Ok(()) => (),
                    // If we can't send the message, it's because the channel
                    // has been closed on the other side. That should only
                    // happen because the writer has exited due to error; in
                    // that case, just exit this thread.
                    Err(_) => return Ok(()),
                }
            }

            Ok(())
        });

        // Vis writing thread.
        let write_handle = scope.spawn(|_| {
            defer_on_unwind! { error.store(true); }

            let marlu_mwa_obs_context = None;
            let result = write_vis(
                &out_vis_paths,
                array_pos,
                phase_centre,
                None,
                &tile_xyzs,
                &tile_names,
                Some(obsid),
                &timeblocks,
                time_res,
                Duration::default(),
                PolConvention::ASKAP,
                UvwFrame::Casacore,
                marlu::VisUnits::Jy,
                spw,
                &ant_pairs,
                vis_time_average_factor,
                vis_freq_average_factor,
                marlu_mwa_obs_context,
                false,
                true,
                rx,
                &error,
                None,
            );
            if result.is_err() {
                error.store(true);
            }
            result
        });

        let result: Result<Result<(), VisWriteError>, _> = data_handle.join();
        match result {
            Err(_) | Ok(Err(_)) => result.map(|_| Ok(String::new())),
            Ok(Ok(())) => write_handle.join(),
        }
    });

    match scoped_threads_result {
        Ok(Ok(r)) => r.unwrap(),
        Err(_) | Ok(Err(_)) => panic!("A panic occurred in the async threads"),
    };

    // Read the files back; the conventions must be recovered from what the
    // writers recorded (marlu_* keywords, feed angles, UVW sign), and the
    // visibilities must come back as written. (uvfits stores casacore-frame
    // data conjugated, with antenna1 - antenna2 baselines, and the reader
    // undoes that.)
    for (path, vis_type) in out_vis_paths {
        let reader: Box<dyn VisRead> = match vis_type {
            VisOutputType::Uvfits => Box::new(UvfitsReader::new(path, None, None).unwrap()),
            VisOutputType::MeasurementSet => {
                Box::new(MsReader::new(path, None, None, None).unwrap())
            }
        };
        let obs_context = reader.get_obs_context();
        assert_eq!(obs_context.pol_convention, PolConvention::ASKAP);
        // The Stokes convention is only recorded with calibrated units.
        assert_eq!(obs_context.vis_units, marlu::VisUnits::Jy);
        assert_eq!(obs_context.uvw_frame, UvwFrame::Casacore);
        let feed_angles = obs_context.feed_angles.as_ref().unwrap();
        assert_eq!(feed_angles.len(), tile_xyzs.len());
        for angles in feed_angles {
            assert_abs_diff_eq!(angles[0], 0.0, epsilon = 1e-12);
            assert_abs_diff_eq!(angles[1], std::f64::consts::FRAC_PI_2, epsilon = 1e-12);
        }

        let shape = (
            obs_context.fine_chan_freqs.len(),
            vis_ctx.sel_baselines.len(),
        );
        let mut data = Array2::zeros(shape);
        let mut weights = Array2::zeros(shape);
        reader
            .read_crosses(
                data.view_mut(),
                weights.view_mut(),
                0,
                &tile_baseline_flags,
                &HashSet::new(),
            )
            .unwrap();
        assert_abs_diff_eq!(vis_data.slice(s![0, .., ..]), data);
    }
}

#[test]
#[serial]
fn test_vis_output_no_time_averaging_with_gaps() {
    let vis_time_average_factor = NonZeroUsize::new(1).unwrap();
    let vis_freq_average_factor = NonZeroUsize::new(1).unwrap();

    let num_timestamps = 10;
    let num_channels = 10;
    let ant_pairs = vec![(0, 1), (0, 2), (1, 2)];

    let obsid = 1090000000;
    let start_timestamp = Epoch::from_gpst_seconds(obsid as f64);

    let time_res = Duration::from_seconds(1.);
    let timesteps = vec1![1, 3, 9];
    let timestamps = Vec1::try_from_vec(
        (0..num_timestamps)
            .map(|i| start_timestamp + time_res * i as f64)
            .collect(),
    )
    .unwrap();
    let timeblocks = timesteps_to_timeblocks(
        &timestamps,
        time_res,
        vis_time_average_factor,
        Some(&timesteps),
    );

    let freq_res = 10e3;
    let fine_chan_freqs = Vec1::try_from_vec(
        (0..num_channels)
            .map(|i| 150_000_000.0 + freq_res * i as f64)
            .collect(),
    )
    .unwrap();

    let spw = &channels_to_chanblocks(
        &fine_chan_freqs,
        freq_res,
        NonZeroUsize::new(1).unwrap(),
        &HashSet::new(),
    )[0];

    let vis_ctx = VisContext {
        num_sel_timesteps: timesteps.len(),
        start_timestamp,
        int_time: time_res,
        num_sel_chans: num_channels,
        start_freq_hz: 128_000_000.,
        freq_resolution_hz: freq_res,
        sel_baselines: ant_pairs.clone(),
        avg_time: 1,
        avg_freq: 1,
        num_vis_pols: 4,
    };
    let tmp_dir = TempDir::new().expect("couldn't make tmp dir");
    let out_vis_paths = vec1![
        (tmp_dir.path().join("vis.uvfits"), VisOutputType::Uvfits),
        (tmp_dir.path().join("vis.ms"), VisOutputType::MeasurementSet)
    ];

    let array_pos = LatLngHeight::mwa();
    let phase_centre = RADec::from_degrees(0., -27.);
    #[rustfmt::skip]
    let tile_xyzs = [
        XyzGeodetic { x: 0., y: 0., z: 0., },
        XyzGeodetic { x: 1., y: 0., z: 0., },
        XyzGeodetic { x: 0., y: 1., z: 0., },
    ];
    let tile_names = ["tile_0_0".into(), "tile_1_0".into(), "tile_0_1".into()];

    let shape = (timesteps.len(), num_channels, ant_pairs.len());
    let (vis_data, vis_weights) = synthesize_test_data(shape);
    let tile_baseline_flags = TileBaselineFlags::new(3, HashSet::new());

    let (tx, rx) = bounded(1);
    let error = AtomicCell::new(false);
    let scoped_threads_result = thread::scope(|scope| {
        // Input visibility-generating thread.
        let data_handle = scope.spawn(|_| {
            for (i_timestep, &timestep) in timesteps.iter().enumerate() {
                let timestamp = timestamps[timestep];
                match tx.send(VisTimestep {
                    cross_data_fb: vis_data.slice(s![i_timestep, .., ..]).to_shared(),
                    cross_weights_fb: vis_weights.slice(s![i_timestep, .., ..]).to_shared(),
                    autos: None,
                    timestamp,
                }) {
                    Ok(()) => (),
                    // If we can't send the message, it's because the channel
                    // has been closed on the other side. That should only
                    // happen because the writer has exited due to error; in
                    // that case, just exit this thread.
                    Err(_) => return Ok(()),
                }
            }

            Ok(())
        });

        // Vis writing thread.
        let write_handle = scope.spawn(|_| {
            defer_on_unwind! { error.store(true); }

            let marlu_mwa_obs_context = None;
            let result = write_vis(
                &out_vis_paths,
                array_pos,
                phase_centre,
                None,
                &tile_xyzs,
                &tile_names,
                Some(obsid),
                &timeblocks,
                time_res,
                Duration::default(),
                PolConvention::MWA,
                UvwFrame::Hyperdrive,
                marlu::VisUnits::Uncalib,
                spw,
                &ant_pairs,
                vis_time_average_factor,
                vis_freq_average_factor,
                marlu_mwa_obs_context,
                false,
                true,
                rx,
                &error,
                None,
            );
            if result.is_err() {
                error.store(true);
            }
            result
        });

        let result: Result<Result<(), VisWriteError>, _> = data_handle.join();
        match result {
            Err(_) | Ok(Err(_)) => result.map(|_| Ok(String::new())),
            Ok(Ok(())) => write_handle.join(),
        }
    });

    match scoped_threads_result {
        Ok(Ok(r)) => r.unwrap(),
        Err(_) | Ok(Err(_)) => panic!("A panic occurred in the async threads"),
    };

    // Read the visibilities in and check everything is fine.
    // New timesteps for the gapped data.
    let timesteps = [0, 1, 2];
    for (path, vis_type) in out_vis_paths {
        let reader: Box<dyn VisRead> = match vis_type {
            VisOutputType::Uvfits => Box::new(UvfitsReader::new(path, None, None).unwrap()),
            VisOutputType::MeasurementSet => {
                Box::new(MsReader::new(path, None, None, None).unwrap())
            }
        };
        let obs_context = reader.get_obs_context();
        assert_eq!(&obs_context.all_timesteps, &timesteps);

        let expected = vec1![
            Epoch::from_gpst_seconds((obsid + 1) as f64),
            Epoch::from_gpst_seconds((obsid + 3) as f64),
            Epoch::from_gpst_seconds((obsid + 9) as f64),
        ];
        assert_eq!(
            obs_context.timestamps,
            expected,
            "\ngot (GPS): {:?}\nexpected:  {:?}",
            obs_context.timestamps.mapped_ref(|t| t.to_gpst_seconds()),
            expected.mapped_ref(|t| t.to_gpst_seconds())
        );
        assert_eq!(obs_context.time_res, Some(time_res));
        assert_eq!(obs_context.freq_res, Some(freq_res));

        let avg_shape = (
            obs_context.fine_chan_freqs.len(),
            vis_ctx.sel_baselines.len(),
        );
        let mut avg_data = Array2::zeros(avg_shape);
        let mut avg_weights = Array2::zeros(avg_shape);
        let flagged_fine_chans: HashSet<u16> =
            obs_context.flagged_fine_chans.iter().copied().collect();

        for i_timestep in 0..timesteps.len() {
            reader
                .read_crosses(
                    avg_data.view_mut(),
                    avg_weights.view_mut(),
                    i_timestep,
                    &tile_baseline_flags,
                    &flagged_fine_chans,
                )
                .unwrap();

            assert_abs_diff_eq!(vis_data.slice(s![i_timestep, .., ..]), avg_data);
            assert_abs_diff_eq!(
                vis_weights.slice(s![i_timestep, .., ..]),
                avg_weights.view()
            );
        }
    }
}

#[test]
#[serial]
fn test_vis_output_time_averaging() {
    let vis_time_average_factor = NonZeroUsize::new(3).unwrap();
    let vis_freq_average_factor = NonZeroUsize::new(1).unwrap();

    let num_timestamps = 10;
    let num_channels = 10;
    let ant_pairs = vec![(0, 1), (0, 2), (1, 2)];

    let obsid = 1090000000;
    let start_timestamp = Epoch::from_gpst_seconds(obsid as f64);

    let time_res = Duration::from_seconds(1.);
    // we start at timestep index 1, with averaging 3. Averaged timesteps look like this:
    // [[1, _, 3], [_, _, _], [_, _, 9]]
    let timesteps = vec1![1, 3, 9];
    let timestamps = Vec1::try_from_vec(
        (0..num_timestamps)
            .map(|i| start_timestamp + time_res * i as f64)
            .collect(),
    )
    .unwrap();
    let timeblocks = timesteps_to_timeblocks(
        &timestamps,
        time_res,
        vis_time_average_factor,
        Some(&timesteps),
    );

    let freq_res = 10e3;
    let fine_chan_freqs = Vec1::try_from_vec(
        (0..num_channels)
            .map(|i| 150_000_000.0 + freq_res * i as f64)
            .collect(),
    )
    .unwrap();

    let spw = &channels_to_chanblocks(
        &fine_chan_freqs,
        freq_res,
        NonZeroUsize::new(1).unwrap(),
        &HashSet::new(),
    )[0];

    let vis_ctx = VisContext {
        num_sel_timesteps: timesteps.len(),
        start_timestamp,
        int_time: time_res,
        num_sel_chans: num_channels,
        start_freq_hz: 128_000_000.,
        freq_resolution_hz: freq_res,
        sel_baselines: ant_pairs.clone(),
        avg_time: 1,
        avg_freq: 1,
        num_vis_pols: 4,
    };
    let tmp_dir = TempDir::new().expect("couldn't make tmp dir");
    let out_vis_paths = vec1![
        (tmp_dir.path().join("vis.uvfits"), VisOutputType::Uvfits),
        (tmp_dir.path().join("vis.ms"), VisOutputType::MeasurementSet)
    ];

    let array_pos = LatLngHeight::mwa();
    let phase_centre = RADec::from_degrees(0., -27.);
    #[rustfmt::skip]
    let tile_xyzs = [
        XyzGeodetic { x: 0., y: 0., z: 0., },
        XyzGeodetic { x: 1., y: 0., z: 0., },
        XyzGeodetic { x: 0., y: 1., z: 0., },
    ];
    let tile_names = ["tile_0_0".into(), "tile_1_0".into(), "tile_0_1".into()];

    let shape = (timesteps.len(), num_channels, ant_pairs.len());
    let (vis_data, mut vis_weights) = synthesize_test_data(shape);
    let tile_baseline_flags = TileBaselineFlags::new(3, HashSet::new());
    // I'm keeping the weights simple because predicting the vis values is
    // hurting my head.
    vis_weights.fill(1.0);

    let (tx, rx) = bounded(1);
    let error = AtomicCell::new(false);
    let scoped_threads_result = thread::scope(|scope| {
        // Input visibility-generating thread.
        let data_handle = scope.spawn(|_| {
            for (i_timestep, &timestep) in timesteps.iter().enumerate() {
                let timestamp = timestamps[timestep];
                match tx.send(VisTimestep {
                    cross_data_fb: vis_data.slice(s![i_timestep, .., ..]).to_shared(),
                    cross_weights_fb: vis_weights.slice(s![i_timestep, .., ..]).to_shared(),
                    autos: None,
                    timestamp,
                }) {
                    Ok(()) => (),
                    // If we can't send the message, it's because the channel
                    // has been closed on the other side. That should only
                    // happen because the writer has exited due to error; in
                    // that case, just exit this thread.
                    Err(_) => return Ok(()),
                }
            }

            Ok(())
        });

        // Vis writing thread.
        let write_handle = scope.spawn(|_| {
            defer_on_unwind! { error.store(true); }

            let marlu_mwa_obs_context = None;
            let result = write_vis(
                &out_vis_paths,
                array_pos,
                phase_centre,
                None,
                &tile_xyzs,
                &tile_names,
                Some(obsid),
                &timeblocks,
                time_res,
                Duration::default(),
                PolConvention::MWA,
                UvwFrame::Hyperdrive,
                marlu::VisUnits::Uncalib,
                spw,
                &ant_pairs,
                vis_time_average_factor,
                vis_freq_average_factor,
                marlu_mwa_obs_context,
                false,
                true,
                rx,
                &error,
                None,
            );
            if result.is_err() {
                error.store(true);
            }
            result
        });

        let result: Result<Result<(), VisWriteError>, _> = data_handle.join();
        match result {
            Err(_) | Ok(Err(_)) => result.map(|_| Ok(String::new())),
            Ok(Ok(())) => write_handle.join(),
        }
    });

    match scoped_threads_result {
        Ok(Ok(r)) => r.unwrap(),
        Err(_) | Ok(Err(_)) => panic!("A panic occurred in the async threads"),
    };

    // Read the visibilities in and check everything is fine.
    // New timesteps for averaged data.
    let timesteps = [0, 1];
    for (path, vis_type) in out_vis_paths {
        let reader: Box<dyn VisRead> = match vis_type {
            VisOutputType::Uvfits => Box::new(UvfitsReader::new(path, None, None).unwrap()),
            VisOutputType::MeasurementSet => {
                Box::new(MsReader::new(path, None, None, None).unwrap())
            }
        };
        let obs_context = reader.get_obs_context();
        assert_eq!(&obs_context.all_timesteps, &timesteps);

        let expected = vec1![
            Epoch::from_gpst_seconds((obsid + 2) as f64),
            Epoch::from_gpst_seconds((obsid + 8) as f64),
        ];
        assert_eq!(
            obs_context.timestamps,
            expected,
            "\ngot (GPS): {:?}\nexpected:  {:?}",
            obs_context.timestamps.mapped_ref(|t| t.to_gpst_seconds()),
            expected.mapped_ref(|t| t.to_gpst_seconds())
        );
        assert_eq!(obs_context.time_res, Some(Duration::from_seconds(3.0)));
        assert_eq!(obs_context.freq_res, Some(freq_res));

        let avg_shape = (
            obs_context.fine_chan_freqs.len(),
            vis_ctx.sel_baselines.len(),
        );
        let mut avg_data = Array2::zeros(avg_shape);
        let mut avg_weights = Array2::zeros(avg_shape);
        let flagged_fine_chans: HashSet<u16> =
            obs_context.flagged_fine_chans.iter().copied().collect();

        for i_timestep in 0..timesteps.len() {
            reader
                .read_crosses(
                    avg_data.view_mut(),
                    avg_weights.view_mut(),
                    i_timestep,
                    &tile_baseline_flags,
                    &flagged_fine_chans,
                )
                .unwrap();

            match i_timestep {
                0 => {
                    let vis_data = Array2::from_shape_fn(
                        (vis_ctx.num_sel_chans, vis_ctx.sel_baselines.len()),
                        |(b, c)| {
                            // This function similar to that within
                            // `synthesize_test_data`, but modified to match
                            // what we expect is the averaged data for this
                            // timestep.
                            let t = 1.0;
                            let b = (2 * b) as f32;
                            let c = (2 * c) as f32;
                            Jones::from([
                                t + b + c,
                                t * 2.0 + b + c,
                                t * 3.0 + b + c,
                                t * 4.0 + b + c,
                                t * 5.0 + b + c,
                                t * 6.0 + b + c,
                                t * 7.0 + b + c,
                                t * 8.0 + b + c,
                            ])
                        },
                    ) / 2.0;

                    assert_abs_diff_eq!(vis_data, avg_data);
                    assert_abs_diff_eq!(avg_weights, Array2::ones(avg_weights.dim()) * 2.0);
                }
                1 => {
                    let vis_data = Array2::from_shape_fn(
                        (vis_ctx.num_sel_chans, vis_ctx.sel_baselines.len()),
                        |(b, c)| {
                            let t = 2.0;
                            let b = b as f32;
                            let c = c as f32;
                            Jones::from([
                                t + b + c,
                                t * 2.0 + b + c,
                                t * 3.0 + b + c,
                                t * 4.0 + b + c,
                                t * 5.0 + b + c,
                                t * 6.0 + b + c,
                                t * 7.0 + b + c,
                                t * 8.0 + b + c,
                            ])
                        },
                    );

                    assert_abs_diff_eq!(vis_data, avg_data);
                    assert_abs_diff_eq!(avg_weights, Array2::ones(avg_weights.dim()));
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn missing_chanblocks_tolerates_fractional_widths() {
    use super::missing_chanblocks;

    let res = 48828.125;
    let grid: Vec<f64> = (0..16).map(|i| 150e6 + res * i as f64).collect();
    // All present (chanblock centroids may differ by rounding noise).
    let present: Vec<f64> = grid.iter().map(|f| f + 1e-6).collect();
    assert!(missing_chanblocks(&grid, &present, res).is_empty());
    // Drop two chanblocks; exactly those grid slots are missing.
    let fewer: Vec<f64> = grid
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 3 && *i != 15)
        .map(|(_, f)| *f)
        .collect();
    let missing = missing_chanblocks(&grid, &fewer, res);
    assert_eq!(missing, HashSet::from([3, 15]));
    // Unordered input is fine.
    let mut shuffled = fewer.clone();
    shuffled.reverse();
    assert_eq!(
        missing_chanblocks(&grid, &shuffled, res),
        HashSet::from([3, 15])
    );
}

/// The UVWs written out should only be precessed if we asked for it.
#[test]
#[serial]
fn test_vis_output_precess_uvws() {
    use marlu::{
        precession::{get_lmst, precess_time},
        rubbl_casatables::{Table, TableOpenMode},
        UVW,
    };

    let obsid = 1090000000;
    let timestamp = Epoch::from_gpst_seconds(obsid as f64);
    let time_res = Duration::from_seconds(1.);
    let timestamps = vec1![timestamp];
    let timeblocks = timesteps_to_timeblocks(
        &timestamps,
        time_res,
        NonZeroUsize::new(1).unwrap(),
        Some(&vec1![0]),
    );
    let freq_res = 1e6;
    let spw = &channels_to_chanblocks(
        &vec1![744e6, 745e6],
        freq_res,
        NonZeroUsize::new(1).unwrap(),
        &HashSet::new(),
    )[0];
    let array_pos = LatLngHeight::mwa();
    let phase_centre = RADec::from_degrees(98.2119, -30.861);
    #[rustfmt::skip]
    let tile_xyzs = [
        XyzGeodetic { x: 0., y: 0., z: 0., },
        XyzGeodetic { x: 1000., y: 500., z: 100., },
    ];
    let tile_names = ["tile_0".into(), "tile_1".into()];
    let ant_pairs = [(0, 1)];
    let (vis_data, vis_weights) = synthesize_test_data((1, 2, 1));

    let mut written_uvws = vec![];
    for precess_uvws in [false, true] {
        let tmp_dir = TempDir::new().expect("couldn't make tmp dir");
        let ms_path = tmp_dir.path().join("vis.ms");
        let (tx, rx) = bounded(1);
        tx.send(VisTimestep {
            cross_data_fb: vis_data.slice(s![0, .., ..]).to_shared(),
            cross_weights_fb: vis_weights.slice(s![0, .., ..]).to_shared(),
            autos: None,
            timestamp,
        })
        .unwrap();
        drop(tx);
        write_vis(
            &vec1![(ms_path.clone(), VisOutputType::MeasurementSet)],
            array_pos,
            phase_centre,
            None,
            &tile_xyzs,
            &tile_names,
            Some(obsid),
            &timeblocks,
            time_res,
            Duration::default(),
            PolConvention::MWA,
            UvwFrame::Hyperdrive,
            marlu::VisUnits::Uncalib,
            spw,
            &ant_pairs,
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(1).unwrap(),
            None,
            false,
            precess_uvws,
            rx,
            &AtomicCell::new(false),
            None,
        )
        .unwrap();

        let mut main_table = Table::open(&ms_path, TableOpenMode::Read).unwrap();
        let uvw: Vec<f64> = main_table.get_cell_as_vec("UVW", 0).unwrap();
        let time: f64 = main_table.get_cell("TIME", 0).unwrap();
        written_uvws.push((
            UVW {
                u: uvw[0],
                v: uvw[1],
                w: uvw[2],
            },
            Epoch::from_mjd_utc(time / 86400.0),
        ));
    }

    // Unprecessed UVWs use the tile positions and LMST as they are.
    let (uvw, time) = written_uvws[0];
    let lmst = get_lmst(array_pos.longitude_rad, time, Duration::default());
    let expected = UVW::from_xyz(tile_xyzs[0] - tile_xyzs[1], phase_centre.to_hadec(lmst));
    assert_abs_diff_eq!(uvw.u, expected.u, epsilon = 1e-6);
    assert_abs_diff_eq!(uvw.v, expected.v, epsilon = 1e-6);
    assert_abs_diff_eq!(uvw.w, expected.w, epsilon = 1e-6);

    // Precessed UVWs are noticeably different.
    let (uvw, time) = written_uvws[1];
    let prec_info = precess_time(
        array_pos.longitude_rad,
        array_pos.latitude_rad,
        phase_centre,
        time,
        Duration::default(),
    );
    let xyzs = prec_info.precess_xyz(&tile_xyzs);
    let expected = UVW::from_xyz(xyzs[0] - xyzs[1], prec_info.hadec_j2000);
    assert_abs_diff_eq!(uvw.u, expected.u, epsilon = 1e-6);
    assert_abs_diff_eq!(uvw.v, expected.v, epsilon = 1e-6);
    assert_abs_diff_eq!(uvw.w, expected.w, epsilon = 1e-6);
    let diff = written_uvws[0].0 - written_uvws[1].0;
    assert!((diff.u * diff.u + diff.v * diff.v + diff.w * diff.w).sqrt() > 1.0);
}
