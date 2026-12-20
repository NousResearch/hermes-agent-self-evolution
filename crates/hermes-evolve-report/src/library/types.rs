//! Serialized document types for library inspection.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A path skipped during a library walk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedEntry {
    /// Path that was skipped.
    pub path: String,
    /// Reason the path was skipped.
    pub reason: String,
}

/// Example counts for one dataset after loading or splitting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetCounts {
    /// Number of training examples.
    pub train: usize,
    /// Number of validation examples.
    pub val: usize,
    /// Number of holdout examples.
    pub holdout: usize,
}

/// Dataset readiness metadata for one skill.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetStatus {
    /// Whether a dataset root was supplied.
    #[serde(default)]
    pub checked: bool,
    /// Whether the dataset satisfies the training and holdout minimums.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready: Option<bool>,
    /// Example counts after loading or splitting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counts: Option<DatasetCounts>,
    /// Dataset directory path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Reason the dataset is not ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl DatasetStatus {
    /// Unchecked status used when no dataset root is configured.
    pub fn unchecked() -> Self {
        Self {
            checked: false,
            ready: None,
            counts: None,
            path: None,
            reason: None,
        }
    }

    /// Not-ready status with a reason and no counts.
    pub fn not_ready(reason: &str) -> Self {
        Self {
            checked: true,
            ready: Some(false),
            counts: None,
            path: None,
            reason: Some(reason.to_owned()),
        }
    }

    /// Invalid or unavailable dataset status.
    pub fn invalid() -> Self {
        Self::not_ready("invalid or unavailable dataset")
    }
}

/// Default dataset status for deserializing snapshots without that field.
fn default_dataset_status() -> DatasetStatus {
    DatasetStatus::unchecked()
}

/// One skill discovered by the inventory walk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillEntry {
    /// Root path as supplied to the inventory call.
    pub root: String,
    /// Position of the root in the supplied root list.
    pub root_order: usize,
    /// Path relative to the root.
    pub rel_path: String,
    /// Full path of the skill file.
    pub path: String,
    /// Directory name containing the skill file.
    pub dir_name: String,
    /// Whether the skill file is a symlink resolving inside its root.
    pub symlink: bool,
    /// Validation issue labels.
    pub issues: Vec<String>,
    /// Frontmatter name.
    pub name: String,
    /// Whitespace-collapsed frontmatter description.
    pub description: String,
    /// Character count of the decoded file.
    pub size: usize,
    /// SHA-256 of the full decoded file.
    pub sha256: String,
    /// SHA-256 of the stripped body.
    pub body_sha256: String,
    /// Dataset readiness metadata.
    #[serde(default = "default_dataset_status")]
    pub dataset: DatasetStatus,
    /// Decoded body retained for duplicate detection; not serialized.
    #[serde(skip)]
    pub body: String,
}

/// Result of a bounded skill inventory walk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inventory {
    /// Snapshot schema identifier.
    pub schema: String,
    /// Root paths in search order.
    pub roots: Vec<String>,
    /// Skill entries discovered under the roots.
    pub skills: Vec<SkillEntry>,
    /// Paths skipped during the walk.
    pub skipped: Vec<SkippedEntry>,
}

/// One skill file found by the walker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillFile {
    /// Full path of the skill file.
    pub path: PathBuf,
    /// Whether the path is a symlink resolving inside the root.
    pub symlink: bool,
}

/// One lookup key that resolves to a file while shadowing others.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolutionEntry {
    /// Lookup key (directory or frontmatter name).
    pub key: String,
    /// File returned by the lookup.
    pub resolves_to: String,
    /// Other files claiming the same key.
    pub shadowed: Vec<String>,
    /// Whether the winning match came from a directory name or frontmatter.
    pub via: String,
}

/// A group of skills sharing the same frontmatter name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SameNameGroup {
    /// Case-folded shared name.
    pub name: String,
    /// Paths of skills using the name.
    pub paths: Vec<String>,
}

/// A near-duplicate pair of skill bodies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NearDuplicate {
    /// First representative path.
    pub a: String,
    /// Second representative path.
    pub b: String,
    /// Jaccard similarity rounded to three decimals.
    pub jaccard: f64,
}

/// Exact and near duplicate findings across a skill library.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateReport {
    /// Groups of skills with identical stripped bodies.
    pub exact_body: Vec<Vec<String>>,
    /// Skills sharing a case-folded name.
    pub same_name: Vec<SameNameGroup>,
    /// Near-duplicate body pairs above the threshold.
    pub near_body: Vec<NearDuplicate>,
    /// Number of candidate pairs produced by the inverted shingle index.
    pub candidate_pairs: usize,
}

/// A skill library snapshot keyed by root and relative path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Snapshot schema identifier.
    #[serde(default)]
    pub schema: String,
    /// Root paths recorded in the snapshot.
    #[serde(default)]
    pub roots: Vec<String>,
    /// Skill entries recorded in the snapshot.
    #[serde(default)]
    pub skills: Vec<SkillEntry>,
}

/// A skill whose body moved to a new path between snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovedEntry {
    /// Previous `root/rel_path` location.
    pub from: String,
    /// Current `root/rel_path` location.
    pub to: String,
}

/// Changes between two snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotDiff {
    /// Newly added `root/rel_path` entries.
    pub added: Vec<String>,
    /// Removed `root/rel_path` entries.
    pub removed: Vec<String>,
    /// Entries whose full-file digest changed.
    pub changed: Vec<String>,
    /// Entries that moved while keeping the same body digest.
    pub moved: Vec<MovedEntry>,
    /// Entries that lost dataset readiness.
    pub dataset_readiness_lost: Vec<String>,
}

/// Presence of the run artifacts checked by inspection.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunArtifacts {
    /// Whether `baseline_skill.md` is present as a regular file.
    #[serde(rename = "baseline_skill.md")]
    pub baseline_skill_md: bool,
    /// Whether `evolved_skill.md` is present as a regular file.
    #[serde(rename = "evolved_skill.md")]
    pub evolved_skill_md: bool,
    /// Whether `evolved_candidate.md` was checked and is present as a regular
    /// file; `None` means the artifact was not checked.
    #[serde(
        rename = "evolved_candidate.md",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub evolved_candidate_md: Option<bool>,
    /// Whether `skill.diff` is present as a regular file.
    #[serde(rename = "skill.diff")]
    pub skill_diff: bool,
}

/// Inspection summary for one evolution run directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunInfo {
    /// Run directory path as supplied.
    pub run_dir: String,
    /// Parent skill directory name.
    pub skill_slug: String,
    /// Run directory name.
    pub timestamp: String,
    /// Inspection findings.
    pub findings: Vec<String>,
    /// Artifact presence map.
    pub artifacts: RunArtifacts,
    /// Status recorded in metrics or an inspection placeholder.
    pub status: Value,
    /// Recorded skill name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_name: Option<Value>,
    /// Recorded skill path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_path: Option<Value>,
    /// Recorded optimizer name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer: Option<Value>,
    /// Recorded fitness metric name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitness: Option<Value>,
    /// Recorded baseline score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_score: Option<Value>,
    /// Recorded evolved score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evolved_score: Option<Value>,
    /// Recorded improvement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub improvement: Option<Value>,
    /// Recorded p-value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_value: Option<Value>,
    /// Recorded holdout unit count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout_units: Option<Value>,
    /// Recorded holdout example count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout_examples: Option<Value>,
    /// Recorded constraint pass flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints_passed: Option<Value>,
    /// Recorded baseline size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_size: Option<Value>,
    /// Recorded evolved size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evolved_size: Option<Value>,
    /// Recorded elapsed seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_seconds: Option<Value>,
    /// Recorded optimization seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization_seconds: Option<Value>,
    /// Names of constraints that did not pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_constraints: Option<Vec<Value>>,
    /// Live skill state when live checking was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live: Option<String>,
}

impl RunInfo {
    /// Return the status text when the recorded status is a string.
    pub fn status_text(&self) -> Option<&str> {
        self.status.as_str()
    }
}
