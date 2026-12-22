//! Run directory layout and atomic artifact persistence.

use std::path::{Path, PathBuf};

use crate::Result;
use crate::fsutil::{
    create_dir_all_checked, create_private_dir, ensure_no_symlink_components, validate_component,
    validate_timestamp, write_atomic,
};

/// File name of the saved baseline skill document.
pub const BASELINE_SKILL: &str = "baseline_skill.md";
/// File name of the evolved skill document that would ship.
pub const EVOLVED_SKILL: &str = "evolved_skill.md";
/// File name of a preserved candidate that was not verified.
pub const EVOLVED_CANDIDATE: &str = "evolved_candidate.md";
/// File name of the unified skill diff.
pub const SKILL_DIFF: &str = "skill.diff";
/// File name of the preserved unverified candidate diff.
pub const CANDIDATE_DIFF: &str = "candidate.diff";
/// File name of the run metrics document.
pub const METRICS_JSON: &str = "metrics.json";
/// File name of the lesson-probe report.
pub const LESSON_PROBES_JSON: &str = "lesson_probes.json";

/// One run directory under `output_dir/skill_slug/timestamp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunDirectory {
    run_dir: PathBuf,
    timestamp: String,
    skill_slug: String,
}

impl RunDirectory {
    /// Create a fresh run directory, refusing symbolic links and collisions.
    pub fn open(output_dir: &Path, skill_slug: &str, timestamp: &str) -> Result<Self> {
        validate_component(skill_slug, "skill slug")?;
        validate_timestamp(timestamp)?;
        create_dir_all_checked(output_dir)?;
        let skill_dir = output_dir.join(skill_slug);
        ensure_no_symlink_components(&skill_dir)?;
        create_dir_all_checked(&skill_dir)?;
        let run_dir = skill_dir.join(timestamp);
        create_private_dir(&run_dir)?;
        ensure_no_symlink_components(&run_dir)?;
        Ok(Self {
            run_dir,
            timestamp: timestamp.to_owned(),
            skill_slug: skill_slug.to_owned(),
        })
    }

    /// Return the run directory path.
    pub fn path(&self) -> &Path {
        &self.run_dir
    }

    /// Return the timestamp component of the run directory.
    pub fn timestamp(&self) -> &str {
        &self.timestamp
    }

    /// Return the skill slug component of the run directory.
    pub fn skill_slug(&self) -> &str {
        &self.skill_slug
    }

    /// Atomically write the baseline skill artifact.
    pub fn write_baseline(&self, text: &str) -> Result<()> {
        self.write_named(BASELINE_SKILL, text)
    }

    /// Atomically write the evolved skill artifact.
    pub fn write_evolved(&self, text: &str) -> Result<()> {
        self.write_named(EVOLVED_SKILL, text)
    }

    /// Atomically write a preserved unverified candidate artifact.
    pub fn write_candidate(&self, text: &str) -> Result<()> {
        self.write_named(EVOLVED_CANDIDATE, text)
    }

    /// Atomically write the unified skill diff artifact.
    pub fn write_diff(&self, text: &str) -> Result<()> {
        self.write_named(SKILL_DIFF, text)
    }

    /// Atomically write the preserved unverified candidate diff artifact.
    pub fn write_candidate_diff(&self, text: &str) -> Result<()> {
        self.write_named(CANDIDATE_DIFF, text)
    }

    /// Atomically write the lesson-probe report artifact.
    pub fn write_lesson_probes(&self, text: &str) -> Result<()> {
        self.write_named(LESSON_PROBES_JSON, text)
    }

    /// Atomically write the run metrics artifact.
    pub fn write_metrics(&self, text: &str) -> Result<()> {
        self.write_named(METRICS_JSON, text)
    }

    /// Atomically write a named artifact inside this run directory.
    pub fn write_named(&self, name: &str, text: &str) -> Result<()> {
        validate_component(name, "artifact name")?;
        write_atomic(&self.run_dir.join(name), text.as_bytes())
    }
}
