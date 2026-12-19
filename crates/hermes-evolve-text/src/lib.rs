//! Text analysis for skill documents: frontmatter splitting and parsing,
//! artifact discovery order, code span extraction, and hard text constraints.
//!
//! The crate is pure Rust and side-effect free apart from reading files and
//! environment variables in the discovery helpers.

#![forbid(unsafe_code)]

pub mod constraints;
pub mod error;
pub mod frontmatter;

pub use error::{Result, TextError};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
