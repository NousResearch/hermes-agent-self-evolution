//! Exact statistics: paired permutation, sign flip tests, ratios, and usage
//! summaries.

#![forbid(unsafe_code)]

mod numeric;

pub mod continuation;
pub mod economics;
pub mod error;
pub mod pair_gate;
pub mod permutation;

pub use error::{Result, StatsError};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
