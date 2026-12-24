//! The reader for the coefficients of the MT_CKD water-vapour continuum.

use std::path::Path;

use super::netcdf::Dataset;
use crate::Result;
use crate::continuum::{WaterCoefficients, WaterContinuum};

/// Which foreign continuum of an MT_CKD file to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ForeignContinuum {
    /// `for_absco_ref`, the model's own.
    #[default]
    Standard,
    /// `for_closure_absco_ref`, the alternative that AER gives since version 4.2 for the infrared
    /// window (it differs from 610 to 1380 cm⁻¹ in version 4.3): it brings calculations into
    /// agreement with surface radiance measurements, presumably because it includes the radiative
    /// effect of aerosols (the file's `Note_about_for_closure_absco_ref`).
    Closure,
}

/// Reads the coefficients of the MT_CKD water-vapour continuum from AER's netCDF file
/// `absco-ref_wv-mt-ckd.nc` (<https://github.com/AER-RC/MT_CKD_H2O>, in `data/`; versions 4.1 and
/// later; also linked from <https://hitran.org/mtckd/>).
///
/// The continuum holds the pedestals of the H₂O lines for a cutoff of 25 cm⁻¹: compute the lines
/// with [`Options::subtract_pedestal`](crate::Options::subtract_pedestal) and that cutoff.
///
/// AER licenses the file for scientific and research purposes only, and not for use in a
/// commercial product without its written consent: see the `LICENSE.md` that comes with it. This
/// crate's licence does not cover it, and the crate does not contain it.
///
/// # Errors
///
/// - [`Error::Io`](crate::Error::Io) if the file cannot be read;
/// - [`Error::Format`](crate::Error::Format) if it is not a classic netCDF file, a variable is
///   missing or not floating-point, or the coefficients are invalid ([`WaterContinuum::new`]).
pub fn read_mt_ckd_water(
    path: impl AsRef<Path>,
    foreign: ForeignContinuum,
) -> Result<WaterContinuum> {
    let file = Dataset::read(path.as_ref())?;
    let scalar = |name: &str| match file.values(name)?[..] {
        [value] => Ok(value),
        _ => Err(file.error(format!("the variable {name:?} is not a scalar"))),
    };
    let coefficients = WaterCoefficients {
        wavenumber: file.values("wavenumbers")?,
        self_coefficient: file.values("self_absco_ref")?,
        self_exponent: file.values("self_texp")?,
        foreign_coefficient: file.values(match foreign {
            ForeignContinuum::Standard => "for_absco_ref",
            ForeignContinuum::Closure => "for_closure_absco_ref",
        })?,
        reference_temperature: scalar("ref_temp")?,
        // mbar in the file.
        reference_pressure: 100.0 * scalar("ref_press")?,
    };
    let title = file.text("Title").unwrap_or_default().to_owned();
    match WaterContinuum::new(coefficients) {
        Ok(continuum) => Ok(continuum.with_title(title)),
        Err(crate::Error::InvalidInput(message)) => Err(file.error(message)),
        Err(other) => Err(other),
    }
}
