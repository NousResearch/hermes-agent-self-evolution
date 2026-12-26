//! Code search: counterexample-guided synthesis, replay, and proof contract fingerprinting.
//!
//! # Feature flags
//!
//! No feature is enabled by default. The `cpython-reference` feature builds the
//! CPython differential runner used by the integer bridge. With the feature
//! disabled, [`int_bridge::run_cpython`] returns a typed error before resolving
//! or spawning an interpreter.

#![forbid(unsafe_code)]

pub mod error;
pub mod int_bridge;
pub mod replay;
pub mod search;
pub mod summary;
pub mod verified_search;

mod fsutil;
mod json;
mod process;
mod util;

pub use error::{CodeError, Result};

/// Alias for [`CodeError`], the crate error type.
pub type Error = CodeError;

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
