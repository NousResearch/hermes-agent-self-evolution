//! Shared primitives for configuration, canonical encoding, diagnostics, atomic file writes, and random streams.

#![forbid(unsafe_code)]

pub mod config;
pub mod digest;
pub mod error;
pub mod fs;
pub mod local_probe;
pub mod process_outcome;
pub mod pyrand;
pub mod version;

pub use error::{EvolutionError, Result};
pub use pyrand::PyRandom;

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
