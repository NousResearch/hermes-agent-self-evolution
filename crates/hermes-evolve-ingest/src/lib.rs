//! Ingestion: local history importers, redaction, and schema store provenance ranking.
//!
//! This crate is a pure-Rust port of the reference Python modules
//! `evolution.core.external_importers`, `evolution.core.session_import`, and
//! `evolution.core.dataset_builder`. It never invokes Python at runtime.

#![forbid(unsafe_code)]

mod casefold;
mod util;

pub mod dataset_builder;
pub mod error;
pub mod external_importers;
/// Python-compatible `json.dumps` rendering shared with dependent crates.
pub mod pyjson;
pub mod session_import;

pub use error::{IngestError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
