// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#[cfg(test)]
mod tests;

use std::{path::PathBuf, str::FromStr};

use clap::Parser;
use log::{debug, trace};
use mwa_hyperbeam::analytic::AnalyticType;
use ndarray::prelude::*;
use serde::{Deserialize, Serialize};

use super::{InfoPrinter, Warn};
use crate::{
    beam::{
        validate_delays, AnalyticBeam, Beam, BeamError, BeamType, Delays, FEEBeam, NoBeam,
        BEAM_TYPES_COMMA_SEPARATED,
    },
    io::read::VisInputType,
};

lazy_static::lazy_static! {
    static ref BEAM_TYPE_HELP: String =
        format!("The beam model to use. Supported models: {}. Default: {}", *BEAM_TYPES_COMMA_SEPARATED, BeamType::default());

    static ref NO_BEAM_HELP: String =
        format!("Don't apply a beam response when generating a sky model. The default is to use the {} beam.", BeamType::default());

    static ref BEAM_FILE_HELP: String =
        "The path to the HDF5 MWA FEE beam file. Only useful if the beam type is 'fee'. If not specified, this must be provided by the MWA_BEAM_FILE environment variable.".to_string();
}

#[derive(Parser, Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct BeamArgs {
    #[arg(short, long, help_heading = "BEAM", help = BEAM_TYPE_HELP.as_str())]
    pub(crate) beam_type: Option<String>,

    #[arg(long, conflicts_with("beam_type"), help_heading = "BEAM", help = NO_BEAM_HELP.as_str())]
    #[serde(default)]
    pub(crate) no_beam: bool,

    /// If specified, use these dipole delays for the MWA pointing. e.g. 0 1 2 3
    /// 0 1 2 3 0 1 2 3 0 1 2 3
    #[arg(long, num_args(1..), help_heading = "BEAM")]
    pub(crate) delays: Option<Vec<u32>>,

    /// Pretend that all MWA dipoles are alive and well, ignoring whatever is in
    /// the metafits file.
    #[arg(long, help_heading = "BEAM")]
    #[serde(default)]
    pub(crate) unity_dipole_gains: bool,

    /// The path to the HDF5 MWA FEE beam file. If not specified, this must be
    /// provided by the MWA_BEAM_FILE environment variable.
    #[arg(long, help_heading = "BEAM", help = BEAM_FILE_HELP.as_str())]
    pub(crate) beam_file: Option<PathBuf>,

    /// The spacing of the frequencies at which the beam is evaluated when
    /// modelling, e.g. 80kHz or 1.28MHz. Beam responses at fine channels are
    /// splined from the responses at these "knots". The default (1.28MHz) is
    /// the MWA coarse-channel width and the resolution of the standard FEE
    /// beam file. A beam file sampled more finely (e.g. 10 kHz) is thinned to
    /// knots at least this far apart; a smaller spacing follows it more
    /// closely, but beam-response memory grows with the number of knots.
    #[arg(long, help_heading = "BEAM")]
    pub(crate) beam_knot_spacing: Option<String>,
}

/// Parse `--beam-knot-spacing` into Hz; `None` is the default.
pub(crate) fn parse_beam_knot_spacing(s: Option<&str>) -> Result<f64, BeamError> {
    let Some(s) = s else {
        return Ok(crate::beam::DEFAULT_BEAM_KNOT_SPACING_HZ);
    };
    let (quantity, format) =
        crate::unit_parsing::parse_freq(s).map_err(|_| BeamError::BadKnotSpacing(s.to_string()))?;
    let hz = match format {
        None | Some(crate::unit_parsing::FreqFormat::Hz) => quantity,
        Some(crate::unit_parsing::FreqFormat::kHz) => 1e3 * quantity,
        Some(crate::unit_parsing::FreqFormat::MHz) => 1e6 * quantity,
    };
    if hz.is_finite() && hz > 0.0 {
        Ok(hz)
    } else {
        Err(BeamError::BadKnotSpacing(s.to_string()))
    }
}

impl BeamArgs {
    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            beam_type: self.beam_type.or(other.beam_type),
            no_beam: self.no_beam || other.no_beam,
            delays: self.delays.or(other.delays),
            unity_dipole_gains: self.unity_dipole_gains || other.unity_dipole_gains,
            beam_file: self.beam_file.or(other.beam_file),
            beam_knot_spacing: self.beam_knot_spacing.or(other.beam_knot_spacing),
        }
    }

    pub(crate) fn parse(
        self,
        total_num_tiles: usize,
        data_dipole_delays: Option<Delays>,
        dipole_gains: Option<Array2<f64>>,
        input_data_type: Option<VisInputType>,
    ) -> Result<Box<dyn Beam>, BeamError> {
        let Self {
            beam_type,
            no_beam,
            delays: user_dipole_delays,
            unity_dipole_gains,
            beam_file,
            beam_knot_spacing,
        } = self;

        let mut printer = InfoPrinter::new("Beam info".into());
        debug!("Beam file: {beam_file:?}");

        // Set from this run's option either way, so that a previous run in the
        // same process (e.g. a test) can't leave its spacing behind.
        let knot_spacing_hz = parse_beam_knot_spacing(beam_knot_spacing.as_deref())?;
        crate::beam::set_beam_knot_spacing_hz(knot_spacing_hz);
        if knot_spacing_hz != crate::beam::DEFAULT_BEAM_KNOT_SPACING_HZ {
            printer.push_line(format!("Beam knot spacing: {} kHz", knot_spacing_hz / 1e3).into());
        }

        let beam_type = match (
            no_beam,
            beam_type.as_deref(),
            beam_type
                .as_deref()
                .and_then(|b| BeamType::from_str(b).ok()),
        ) {
            (true, _, _) => BeamType::None,
            (false, None, _) => BeamType::default(),
            (false, Some(_), Some(b)) => b,
            (false, Some(s), None) => return Err(BeamError::Unrecognised(s.to_string())),
        };

        let beam: Box<dyn Beam> = match beam_type {
            BeamType::None => {
                debug!("Setting up a \"NoBeam\" object");
                printer.push_line("Not using any beam responses".into());
                Box::new(NoBeam {
                    num_tiles: total_num_tiles,
                })
            }

            BeamType::FEE => {
                debug!("Setting up a FEE beam object");
                printer.push_line("Type: FEE".into());

                let (dipole_delays, dipole_gains) = parse_delays_and_gains(
                    "FEE",
                    total_num_tiles,
                    user_dipole_delays,
                    data_dipole_delays,
                    dipole_gains,
                    unity_dipole_gains,
                    input_data_type,
                    &mut printer,
                )?;

                let beam = if let Some(bf) = beam_file {
                    // Set up the FEE beam struct from the specified beam file.
                    FEEBeam::new(&bf, total_num_tiles, dipole_delays, dipole_gains)?
                } else {
                    // Set up the FEE beam struct from the MWA_BEAM_FILE environment
                    // variable.
                    FEEBeam::new_from_env(total_num_tiles, dipole_delays, dipole_gains)?
                };
                Box::new(beam)
            }

            BeamType::AnalyticMwaPb | BeamType::AnalyticRts => {
                let at = beam_type
                    .analytic_type()
                    .expect("only the analytic beam types reach this arm");
                let flavour = match at {
                    AnalyticType::MwaPb => "mwa_pb",
                    AnalyticType::Rts => "RTS",
                };
                debug!("Setting up an {flavour}-flavoured analytic beam object");
                printer.push_line(format!("Type: Analytic ({flavour})").into());

                // Only the FEE beam reads a beam file.
                if beam_file.is_some() {
                    "Ignoring the supplied beam file; it is only used by the FEE beam".warn()
                }

                let (dipole_delays, dipole_gains) = parse_delays_and_gains(
                    "Analytic",
                    total_num_tiles,
                    user_dipole_delays,
                    data_dipole_delays,
                    dipole_gains,
                    unity_dipole_gains,
                    input_data_type,
                    &mut printer,
                )?;

                Box::new(AnalyticBeam::new(
                    at,
                    total_num_tiles,
                    dipole_delays,
                    dipole_gains,
                )?)
            }
        };

        if let Some(d) = beam.get_ideal_dipole_delays() {
            printer.push_block(vec![
                format!(
                    "Ideal dipole delays: [{:>2} {:>2} {:>2} {:>2}",
                    d[0], d[1], d[2], d[3]
                )
                .into(),
                format!(
                    "                      {:>2} {:>2} {:>2} {:>2}",
                    d[4], d[5], d[6], d[7]
                )
                .into(),
                format!(
                    "                      {:>2} {:>2} {:>2} {:>2}",
                    d[8], d[9], d[10], d[11]
                )
                .into(),
                format!(
                    "                      {:>2} {:>2} {:>2} {:>2}]",
                    d[12], d[13], d[14], d[15]
                )
                .into(),
            ]);
        }

        if let Some(f) = beam.get_beam_file() {
            printer.push_line(format!("File: {}", f.display()).into());
        }

        printer.display();
        Ok(beam)
    }
}

/// Work out the dipole delays and dipole gains that a beam object should be
/// created with. All of the beam types that model the MWA tile beam need this;
/// only [`BeamType::None`] doesn't.
///
/// `beam_name` is used to describe the beam if no delays are available.
#[allow(clippy::too_many_arguments)]
fn parse_delays_and_gains(
    beam_name: &'static str,
    total_num_tiles: usize,
    user_dipole_delays: Option<Vec<u32>>,
    data_dipole_delays: Option<Delays>,
    dipole_gains: Option<Array2<f64>>,
    unity_dipole_gains: bool,
    input_data_type: Option<VisInputType>,
    printer: &mut InfoPrinter,
) -> Result<(Delays, Option<Array2<f64>>), BeamError> {
    let mut dipole_delays = match user_dipole_delays {
        Some(d) => Some(Delays::parse(d)?),
        None => data_dipole_delays,
    }
    .ok_or(BeamError::NoDelays(beam_name))?;
    trace!("Attempting to use delays:");
    match &dipole_delays {
        Delays::Full(d) => {
            let mut last_row = None;
            for (i, row) in d.outer_iter().enumerate() {
                if let Some(last_row) = last_row {
                    if row == last_row {
                        continue;
                    }
                }
                trace!("{i:03} {row}");
                last_row = Some(row);
            }
        }
        Delays::Partial(d) => trace!("{d:?}"),
    }

    // Check that the delays are sensible. The beam objects do this too, but
    // doing it here means we don't print anything else before complaining.
    validate_delays(&dipole_delays, total_num_tiles)?;

    let dipole_gains = if unity_dipole_gains {
        printer.push_line("Assuming all dipoles are \"alive\"".into());
        None
    } else {
        // If we don't have dipole gains from the input data, then we issue a
        // warning that we must assume no dead dipoles.
        if dipole_gains.is_none() {
            match input_data_type {
                Some(VisInputType::MeasurementSet) => [
                    "Measurement sets cannot supply dead dipole information.".into(),
                    "Without a metafits file, we must assume all dipoles are alive.".into(),
                    "This will make beam Jones matrices inaccurate in sky-model generation.".into(),
                ]
                .warn(),
                Some(VisInputType::Uvfits) => [
                    "uvfits files cannot supply dead dipole information.".into(),
                    "Without a metafits file, we must assume all dipoles are alive.".into(),
                    "This will make beam Jones matrices inaccurate in sky-model generation.".into(),
                ]
                .warn(),
                Some(VisInputType::Raw) => {
                    unreachable!("Raw data inputs always specify dipole gains")
                }
                None => (),
            }
        }
        dipole_gains
    };
    if let Some(dipole_gains) = dipole_gains.as_ref() {
        trace!("Attempting to use dipole gains:");
        let mut last_row = None;
        for (i, row) in dipole_gains.outer_iter().enumerate() {
            if let Some(last_row) = last_row {
                if row == last_row {
                    continue;
                }
            }
            trace!("{i:03} {row}");
            last_row = Some(row);
        }

        // Currently, the only way to have dipole gains other than zero or one
        // is by using Aman's "DipAmps" metafits column.
        if dipole_gains.iter().any(|&g| g != 0.0 && g != 1.0) {
            printer.push_line("Using Aman's 'DipAmps' dipole gains from the metafits".into());
        } else {
            let num_tiles_with_dead_dipoles = dipole_gains
                .outer_iter()
                .filter(|tile_dipole_gains| {
                    tile_dipole_gains.iter().any(|g| g.abs() < f64::EPSILON)
                })
                .count();
            printer.push_line(
                format!(
                    "Using dead dipole information ({num_tiles_with_dead_dipoles} tiles affected)"
                )
                .into(),
            );
        }
    } else {
        // If we don't have dipole gains, we must assume all dipoles are
        // "alive". But, if any dipole delays are 32, then the beam code will
        // still ignore those dipoles. So use ideal dipole delays for all tiles.
        dipole_delays.set_to_ideal_delays();
        let ideal_delays = dipole_delays.get_ideal_delays();

        // Warn the user if they wanted unity dipole gains but the ideal dipole
        // delays contain 32.
        if unity_dipole_gains && ideal_delays.contains(&32) {
            "Some ideal dipole delays are 32; these dipoles will not have unity gains".warn()
        }
    }

    Ok((dipole_delays, dipole_gains))
}
