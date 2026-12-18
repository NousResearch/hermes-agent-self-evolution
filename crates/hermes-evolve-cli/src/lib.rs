//! Command surface: subcommands, flags, and exit codes for the evolve binary.

#![forbid(unsafe_code)]

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
