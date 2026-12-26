//! Molecular absorption cross sections with first-class linearization.
//!
//! The design is described in `docs/specs/2026-10-14-absrbrs-design.md` in the repository.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod continuum;
mod cpu;
pub mod engine;
pub mod error;
pub mod faddeeva;
pub mod io;
pub mod lines;
pub mod partition;
mod profile;
mod state;
pub mod tabulated;
#[cfg(test)]
mod test_data;

pub use engine::{
    Condition, Derivatives, LineByLine, LineGradient, LineJacobianLayout, LineParam, Options,
    State, TILE,
};
pub use error::{Error, Result};
