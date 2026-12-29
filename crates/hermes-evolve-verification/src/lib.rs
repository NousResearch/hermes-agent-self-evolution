//! Verification: sealed hidden sets, freeze, evaluation, replay, and grading.

#![forbid(unsafe_code)]

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Structured answer record grading.
pub mod answer;
/// arXiv metadata, splits, tasks, and grading.
pub mod arxiv;
/// Pre-launch attempt recording and reconciliation for placebo panels.
pub mod attempt_ledger;
/// Recorded paired budget and quality gate with receipt replay.
pub mod budget_quality;
/// Read-only campaign run and request totals.
pub mod campaign_usage;
/// Deterministic command-line interface.
pub mod cli;
/// Net modelled input cost of a request-shrinking arm once compaction moves.
pub mod compaction_cost;
/// Offline coverage of tool-free compaction trials, not a cost or promotion gate.
pub mod compaction_coverage;
/// Learned-text placebo comparison against matched controls.
pub mod content_placebo;
/// Exact decimal parsing and adjusted-exponent handling.
pub mod decimal;
/// Optimistic decision ceiling screening.
pub mod decision_ceiling;
/// Training support checks for target decision rows.
pub mod decision_support;
/// Economics and usage summaries.
pub mod economics;
/// Recorded skill-edit effect against a repeat baseline and an unrelated edit.
pub mod edit_effect;
/// Verification error and result types.
pub mod error;
/// Evidence-stop summaries, probes, and budget frontiers.
pub mod evidence_stop;
/// Futility screening over verified receipts and routes.
pub mod futility;
/// Grader answer controls checked before any paid run.
pub mod grader_controls;
/// Per-family loss reporting for supported campaign confirmations.
pub mod group_regressions;
/// Sealed hidden-set harness and replay.
pub mod harness;
/// Per-decision skill delivery evidence checks.
pub mod instruction_delivery;
/// Minimal sufficient edit builds for declared footprints.
pub mod interaction_plan;
/// Strict JSON parsing and Python-compatible JSON formatting.
pub mod json;
/// Recorded-label sensitivity of supported campaign confirmations.
pub mod label_sensitivity;
/// Learned-arm-only rival selection under a pinned contract.
pub mod learned_selection;
/// Whole-scenario comparison against three matched alternatives.
pub mod matched_baselines;
/// Order-equivalence checks across pytest reports.
pub mod order_equivalence;
/// Order selection and payback calculations.
pub mod order_selection;
/// Paired development-pilot gains with conservative missing-outcome bounds.
pub mod paired_gain;
/// Property-aware screening of a composed repair against its parents.
pub mod patch_union;
/// Minimum diagnostic panel selection with failure-preserving splits.
pub mod placement;
/// Confirmation power limits by independent origin.
pub mod power_ceiling;
/// Pure pytest evidence digest helpers.
pub mod pytest_evidence;
/// Pytest freshness and snapshot comparisons.
pub mod pytest_freshness;
/// Exact proposal-order sensitivity under matched check budgets.
pub mod queue_order;
/// Matched queue replay without statistical clearance.
pub mod queue_outcome;
/// Ratchet comparison of required check sets.
pub mod ratchet;
/// Preflight checks for reference edits outside a declared task boundary.
pub mod reference_scope;
/// Destination and declared user-split checks for text relay packets.
pub mod relay;
/// Content-addressed repair checkpoints and speculative grading.
pub mod repair_checkpoint;
/// Retry controller for repair attempts.
pub mod repair_controller;
/// Retrospective request-limit curves for one graded repair run.
pub mod repair_curve;
/// Filesystem snapshot diff collection for repair edits.
pub mod repair_edits;
/// Repair outcome and fault-panel evaluation.
pub mod repair_outcome;
/// Exact CPU and RSS resource ceilings for repair panels.
pub mod repair_resources;
/// Standalone repair source and bytecode cache auditing.
pub mod repair_sources;
/// Content transitions across one trusted capture stream.
pub mod repair_transitions;
/// Search-replace edit footprints and their interaction plans.
pub mod replace_plan;
/// Rival-skill selection and fresh-family confirmation.
pub mod rival_confirmation;
/// Required scope evidence validation against pipeline runs.
pub mod scope_evidence;
/// Exact rational selection bounds and suggestions.
pub mod selection_bounds;
/// Selection benchmark position and order-shortcut audit.
pub mod selection_order;
/// Selector ceiling screening with cost and time feasibility.
pub mod selector_ceiling;
/// Shared promotion cutoff applied across a rival campaign's ledgers.
pub mod shared_confirmation;
/// Promotion-verdict verification over `metrics.json`.
pub mod skill_gate_report;
/// Three-arm execution-order checks under pair-specific carryover.
pub mod three_arm_order;
/// Hindsight gains available from identical selector-visible transcripts.
pub mod transcript_ceiling;
/// Restricted Unicode normalization helpers.
pub mod unicode;
/// Bounded file access and numeric helpers.
pub mod util;
/// Bounded interaction-probe generation from ordered fixtures.
pub mod witness_selection;
/// Weighted workload mixture screening.
pub mod workload_mix;
/// Count-only workload preflight and rebalance proposals.
pub mod workload_preflight;
/// Reach funnel screening.
pub mod workload_reach;

/// Re-exported paper metadata and grading entry points.
pub use arxiv::{Paper, grade, split_by_paper};
/// Re-exported error and result types.
pub use error::{Result, VerificationError};
/// Re-exported sealed hidden-set evaluation entry points.
pub use harness::{evaluate, freeze, hidden_questions, replay, seal};
