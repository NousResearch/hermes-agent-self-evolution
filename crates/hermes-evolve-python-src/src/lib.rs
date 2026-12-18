//! CPython compatibility: seeded random streams, lexical scanning, and restricted parsing of Python sources.

#![forbid(unsafe_code)]

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
