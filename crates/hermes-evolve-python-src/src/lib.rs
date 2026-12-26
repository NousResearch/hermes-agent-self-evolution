//! Restricted lexical scanning, extraction, and analysis of Python source text.
//!
//! [`lexer`] scans Python into spanned tokens with indentation blocks,
//! [`source`] extracts module-level symbols, functions, text, and normalized
//! hashes, and [`analysis`] ports the consumer-role and string-neighbor checks.

#![forbid(unsafe_code)]

pub mod analysis;
pub mod error;
pub mod lexer;
pub mod source;

pub use error::{PySrcError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
