//! Read-only library inventory, duplicate detection, snapshots, and run
//! inspection.
//!
//! Two surfaces are provided, neither of which edits a skill, dataset, or run:
//!
//! * [`inventory`] walks skill roots without leaving a resolved root, records
//!   validation issues, lookup shadowing, exact and near duplicates, dataset
//!   readiness, and snapshot diffs.
//! * [`inspect_run`] and [`list_runs`] read run directories containing
//!   `metrics.json` and saved artifacts, verify recorded body digests, and
//!   optionally compare the live skill with the baseline or evolved body.
//!
//! Directory symlinks are never descended. A symlinked `SKILL.md` is read only
//! when it resolves inside its own root. Every skipped path is reported.

mod duplicates;
mod inventory;
mod runs;
mod snapshot;
mod types;

pub use crate::dataset::dataset_status;
pub use crate::limits::{
    InventoryOptions, MAX_DATASET_BYTES, MAX_METRICS_BYTES, MAX_SKILL_BYTES, MAX_SNAPSHOT_BYTES,
    MAX_WALK_DEPTH, MAX_WALK_ENTRIES, MAX_WALK_FILES, MIN_HOLDOUT_EXAMPLES, MIN_TRAIN_EXAMPLES,
    RUN_ARTIFACTS, SNAPSHOT_SCHEMA, WalkLimits,
};
pub use duplicates::{
    MAX_CANDIDATE_PAIRS, MAX_PAIR_COMPARISONS, MAX_SHINGLE_POSTINGS, duplicate_report,
    duplicate_report_with,
};
pub use inventory::{
    body_sha256, inventory, inventory_with, iter_skill_files, iter_skill_files_with,
    resolution_report, slug,
};
pub use runs::{
    MAX_RUN_ENTRIES, MAX_RUN_RECORDS, artifact_body_sha, inspect_run, list_runs, read_run_diff,
};
pub use snapshot::{compare_snapshot, read_snapshot, snapshot_view, write_snapshot};
pub use types::{
    DatasetCounts, DatasetStatus, DuplicateReport, Inventory, MovedEntry, NearDuplicate,
    ResolutionEntry, RunArtifacts, RunInfo, SameNameGroup, SkillEntry, SkillFile, SkippedEntry,
    Snapshot, SnapshotDiff,
};
