//! Dataset assembly: example records, seeded group-aware splits, bounded JSONL
//! reading and writing, and pure leakage, label, and balance audits.
//!
//! The crate is pure Rust and side-effect free apart from filesystem access in
//! the JSONL helpers.

#![forbid(unsafe_code)]

pub mod audit;
pub mod error;
pub mod io;
pub mod split;
pub mod types;

pub use error::{DatasetError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
