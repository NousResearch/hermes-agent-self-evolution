//! Factory: bounded grammar search, single-member gzip transfer checks, and
//! joint skill-catalog optimization, ported to pure Rust.
//!
//! The crate contains no runtime Python, no `unsafe`, and mirrors the wire
//! formats of the reference `evolution.factory` package: canonical SHA-256
//! digests, sparse policy search records, envelope fixtures, and catalog
//! development reports.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

pub mod catalog;
pub mod envelope;
pub mod error;
pub mod grade_reuse;
pub mod gzip;
pub mod json;
pub mod pyrandom;
pub mod query_cache;
pub mod routing;
pub mod search;

pub use error::{FactoryError, Result};
pub use search::{
    HistoryRow, Loss, METHODS, SearchConfig, SearchResult, replay, replay_result, search,
};

/// SHA-256 digest of the canonical compact Python JSON encoding.
///
/// Mirrors `json.dumps(value, sort_keys=True, allow_nan=False,
/// separators=(',', ':'))` followed by SHA-256.
pub fn digest(value: &serde_json::Value) -> Result<String> {
    json::digest_value(value)
}

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
