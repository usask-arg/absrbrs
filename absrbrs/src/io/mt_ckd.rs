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
/// `absco-ref_wv-mt-ckd.nc` (<https://github.com/AER-RC/MT_CKD_H2O>, in `data/`; also linked from
/// <https://hitran.org/mtckd/>). Versions 4.0.1 to 4.3 have been checked; 4.0.1 has no title.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Condition, State};

    /// Opt-in: the user's own checkout of AER's MT_CKD_H2O repository, against the sample output
    /// that comes with it (`run_example/`: 300 K, 1013 mbar and an H₂O fraction of 0.00990098).
    /// Set ABSRBRS_MT_CKD_DIR to the checkout, of version 4.1 or later (4.0.1's sample leaves out
    /// the radiation term); skipped otherwise (and never run in CI, since AER's data is not
    /// redistributed).
    #[test]
    fn agrees_with_the_sample_output_of_a_local_copy() {
        let Ok(dir) = std::env::var("ABSRBRS_MT_CKD_DIR") else {
            eprintln!("skipped: set ABSRBRS_MT_CKD_DIR to a checkout of AER's MT_CKD_H2O");
            return;
        };
        let dir = Path::new(&dir);
        let path = dir.join("data/absco-ref_wv-mt-ckd.nc");
        let continuum = read_mt_ckd_water(&path, ForeignContinuum::Standard).unwrap();
        println!("{}", continuum.title());
        let sample = Dataset::read(&dir.join("run_example/mt_ckd_h2o_output.nc")).unwrap();
        let grid = sample.values("wavenumbers").unwrap();
        assert!(!grid.is_empty());
        let vmr = 0.009_900_98;
        let condition = [Condition::new(300.0, 101_300.0, vmr)];
        let (mut sigma, mut d) = (vec![0.0; grid.len()], vec![0.0; grid.len()]);
        let states = [State::Vmr];
        continuum
            .cross_section_state_jacobian(&grid, &condition, &states, &mut sigma, &mut d, None)
            .unwrap();
        // The sample has the two parts, in cm²: σ is their sum, and ∂σ/∂VMR gives each.
        let own = sample.values("self_absorption").unwrap();
        let foreign = sample.values("frgn_absorption").unwrap();
        let mut worst = 0.0f64;
        for i in 0..grid.len() {
            let parts = [
                vmr * (sigma[i] + (1.0 - vmr) * d[i]),
                (1.0 - vmr) * (sigma[i] - vmr * d[i]),
            ];
            for (part, expected) in parts.into_iter().zip([own[i], foreign[i]]) {
                worst = worst.max((1e4 * part / expected - 1.0).abs());
            }
        }
        println!("largest relative difference: {worst:.1e}");
        // AER's c₂ is 1.4387752 cm K, 5e-7 below the SI's.
        assert!(worst <= 1e-6, "{worst:e}");
    }
}
