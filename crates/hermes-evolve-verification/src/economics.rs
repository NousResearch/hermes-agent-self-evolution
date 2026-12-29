//! Descriptive economics for one model, provider, and experimental arm.
//!
//! The exact usage, generation-budget, and cache-sensitivity implementations
//! live in the shared statistics crate and are re-exported here for callers
//! using the verification surface.

/// Shared economics summaries, budgets, and cache sensitivity.
pub use hermes_evolve_stats::economics::{
    BudgetProjection, CacheBounds, CacheSensitivityInput, GenerationBudgetInput, Objective,
    UsageSummary, cache_sensitivity, generation_budget, summarize,
};
