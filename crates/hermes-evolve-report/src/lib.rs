//! Reporting: run artifacts, metrics documents, portable summary export, and
//! read-only library inspection.

#![forbid(unsafe_code)]

pub mod dataset;
pub mod error;
mod fsutil;
pub mod library;
pub mod limits;
pub mod portable;
mod pyjson;

pub use error::{ReportError, Result};
pub use portable::{
    ReportField, ReportFormat, ReportTable, ReportValue, SummaryBlock, SummaryReport,
    SummarySection, html_escape, markdown_escape, phase1_validation_summary,
    phase1_validation_summary_now, render_summary, write_portable_report,
};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
