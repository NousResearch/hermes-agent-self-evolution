//! Instruments: shared primitives, panel, repair, and test evidence surfaces
//! for verification.
//!
//! The crate provides deterministic, offline checks over JSON-like evidence
//! records, bounded Python source inspection, and a small set of callback
//! contracts for integration with external workers.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

mod bits;
mod evidence;
mod fsutil;
mod pyjson;
mod pysource;
mod rational;
mod unicode_tables;
mod value;

/// Shared instrument error and result types.
pub mod error;

/// Compare one control and candidate rollout without exposing action labels.
pub mod action_divergence;
/// Screen a timed serial batch against fixed setup, calibration and audit costs.
pub mod batch_payback;
/// Choose two probes for independent review from output equality alone.
pub mod blind_witness;
/// Observe bound argument modes of one synchronous target per panel.
pub mod caller_modes;
/// Optional ordering that reproduces a likely failure sooner. It never drops a test.
pub mod changed_first;
/// Screen control-side reach without deleting bypass costs.
pub mod choice_transfer;
/// Aggregate one ordered session without exporting tool content.
pub mod composition;
/// Conservative follow-up screen for one task in reversed-order pairs.
pub mod crossover;
/// Compile proposed Kanban test data into reason expectations.
pub mod deadline_templates;
/// Host-side byte-preservation cases for single exact row deletions.
pub mod deletion_boundary;
/// Offline Chat Completions canary for an isolated repair worker.
pub mod dispatch;
/// Compare trusted handler observations, including failed-case side effects.
pub mod dispatch_contract;
/// Paired controls for accepted reasoning levels and the max-effort clamp.
pub mod effort_contrasts;
/// Scratch capability probes and same-action replay comparison.
pub mod environment_parity;
/// Grade exact source rows exposed before and after follow-up calls.
pub mod evidence_exposure;
/// Offline prerequisite timing screen.
pub mod instruction_timing;
/// Check paired runtime-insertion and human-authored intent controls.
pub mod intent_invariance;
/// Offline repeat audit for one matched judge comparison.
pub mod judge_repeats;
/// Grade observations from an isolated kernel lifecycle probe.
pub mod kernel_lifecycle;
/// Independent expectations for the isolated nested dispatcher probe.
pub mod nested_dispatch;
/// Mine candidate equivalences from synthetic aligned observations.
pub mod observed_relations;
/// Compare which unequal-outcome pairs become indistinguishable.
pub mod outcome_collisions;
/// Reconcile read receipts against an immutable page inventory.
pub mod page_coverage;
/// Compare matched single responses, not autonomous trajectories.
pub mod paired_requests;
/// Screen a composed repair against its base and both standalone repairs.
pub mod patch_union;
/// Derive code-span and separator controls from trusted Markdown fixtures.
pub mod pipe_variants;
/// Select a minimum diagnostic panel for an observed patch family.
pub mod placement;
/// Compare test suites on frozen sources and one-fault variants.
pub mod probe_preservation;
/// Propose matched prose perturbations.
pub mod prose_contrast;
/// Propose Python repair variants without executing input.
pub mod recombine;
/// Check the last JSON boundary of a text-only Chat Completions relay.
pub mod relay;
/// Bound target traffic represented by a panel.
pub mod route_support;
/// Check a frozen pytest inventory against pipeline receipts.
pub mod scope_evidence;
/// Account for forked rollouts without double-counting shared inference.
pub mod shared_decision;
/// Suggest preservation checks from baseline deletion and replacement runs.
pub mod sibling_screen;
/// Frozen punctuation transfer panel for synthetic text round-trip checks.
pub mod text_roundtrip;
/// Retrospective trace reach and failure recall audit.
pub mod trace_audit;
/// Compare directed test outcome witnesses on one ordered history.
pub mod transition_coverage;
/// Audit a frozen regression corpus against origins and challenges.
pub mod witness_replay;
/// Select equal-cost fixture transformations on development faults only.
pub mod witness_selection;

/// Call-site roles and sites re-exported from the shared Python source crate.
pub mod consumer_roles {
    pub use hermes_evolve_python_src::analysis::{CallRole, CallSite, sites};
}

/// Lexical string neighbor generation re-exported from the shared source crate.
pub mod string_neighbors {
    pub use hermes_evolve_python_src::analysis::neighbors;
}

pub use error::{InstrumentsError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Return whether a character belongs to a Python `\w` word.
///
/// Python's `\w` accepts what `str.isalnum()` accepts plus the underscore,
/// so combining marks such as Hebrew vowel points end a word where
/// [`char::is_alphanumeric`] would keep one going.
pub fn is_python_word(ch: char) -> bool {
    unicode_tables::is_python_word(ch)
}

/// Append the Python `str.casefold()` mapping of one character.
///
/// Characters without a case-fold mapping are appended unchanged.
pub fn push_python_casefold(ch: char, output: &mut String) {
    let mappings = unicode_tables::CASE_FOLD_MAPPINGS;
    if let Ok(index) = mappings.binary_search_by_key(&ch, |(source, _)| *source)
        && let Some((_, replacement)) = mappings.get(index)
    {
        output.push_str(replacement);
    } else {
        output.push(ch);
    }
}
