//! Shared constants and configurable walk limits.

/// Snapshot schema identifier.
pub const SNAPSHOT_SCHEMA: &str = "skill-library-snapshot-v1";
/// Portable summary schema identifier.
pub const PORTABLE_SUMMARY_SCHEMA: &str = "portable-summary-v1";
/// Maximum skill file size read by the monitor, in bytes.
pub const MAX_SKILL_BYTES: usize = 1_000_000;
/// Maximum metrics file size read by the monitor, in bytes.
pub const MAX_METRICS_BYTES: usize = 5_000_000;
/// Maximum dataset split file size, in bytes.
pub const MAX_DATASET_BYTES: u64 = 50_000_000;
/// Maximum snapshot file size read by the monitor, in bytes.
pub const MAX_SNAPSHOT_BYTES: usize = 50_000_000;
/// Default maximum directory depth visited by an inventory walk.
pub const MAX_WALK_DEPTH: usize = 64;
/// Default maximum number of skill files collected by one walk.
pub const MAX_WALK_FILES: usize = 10_000;
/// Default maximum number of directory entries inspected by one walk.
pub const MAX_WALK_ENTRIES: usize = 200_000;
/// Run artifacts checked by run inspection.
pub const RUN_ARTIFACTS: [&str; 3] = ["baseline_skill.md", "evolved_skill.md", "skill.diff"];
/// Minimum training examples required for dataset readiness.
pub const MIN_TRAIN_EXAMPLES: usize = 2;
/// Minimum holdout examples required for dataset readiness.
pub const MIN_HOLDOUT_EXAMPLES: usize = 1;
/// Maximum sections accepted in one portable summary.
pub const MAX_REPORT_SECTIONS: usize = 1_000;
/// Maximum blocks accepted in one portable summary.
pub const MAX_REPORT_BLOCKS: usize = 10_000;
/// Maximum table rows accepted in one portable summary.
pub const MAX_REPORT_ROWS: usize = 100_000;
/// Maximum table cells accepted in one portable summary.
pub const MAX_REPORT_CELLS: usize = 1_000_000;
/// Maximum rendered portable summary size, in bytes.
pub const MAX_REPORT_BYTES: usize = 10_000_000;

/// Configurable limits for a bounded skill inventory walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkLimits {
    /// Maximum directory depth relative to each root.
    pub max_depth: usize,
    /// Maximum number of skill files collected.
    pub max_files: usize,
    /// Maximum directory entries inspected.
    pub max_entries: usize,
    /// Maximum bytes read from one skill file.
    pub max_skill_bytes: usize,
}

impl Default for WalkLimits {
    fn default() -> Self {
        Self {
            max_depth: MAX_WALK_DEPTH,
            max_files: MAX_WALK_FILES,
            max_entries: MAX_WALK_ENTRIES,
            max_skill_bytes: MAX_SKILL_BYTES,
        }
    }
}

/// Options controlling skill inventory collection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InventoryOptions {
    /// When set, subdirectories whose names start with a dot or are excluded
    /// skill directories are skipped.
    pub visible_only: bool,
    /// Walk and read bounds.
    pub limits: WalkLimits,
}
