//! Inference surfaces: role routing, endpoint validation, call budgets, retry policy,
//! native client types, and pure route validation helpers.
//!
//! Upstream identifiers are kept verbatim for parity.

#![forbid(unsafe_code)]

pub mod budget;
pub mod cache;
pub mod client;
pub mod error;
pub mod nous;
pub mod roles;
mod unicode;

pub use error::{LmError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
