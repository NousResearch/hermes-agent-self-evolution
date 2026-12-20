//! Routing: catalog snapshots, lexical selectors, metrics, paired comparison,
//! ablations, order stress, and shortlist pilots.

#![forbid(unsafe_code)]

mod util;

/// Offline benchmark ablations and negative controls.
pub mod benchmark;
/// Catalog snapshots and description contract validation.
pub mod catalog;
/// Labelled requests, JSONL loading, and split integrity checks.
pub mod dataset;
/// Shared routing error and result types.
pub mod error;
/// Metrics, calibration, paired comparison, and regression gates.
pub mod evaluate;
/// Fixed prompt-format ablations and trace summarization.
pub mod formats;
/// Counterbalanced catalog-order stress planning and replay.
pub mod order;
/// Selector implementations and response parsing.
pub mod selectors;
/// Shortlist reachability, body fill, and replay summaries.
pub mod shortlist;
/// One metered remote routing smoke with offline replay.
pub mod smoke;
/// Opt-in surface coverage for routing replays.
pub mod surface;

pub use error::{Result, RoutingError};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
