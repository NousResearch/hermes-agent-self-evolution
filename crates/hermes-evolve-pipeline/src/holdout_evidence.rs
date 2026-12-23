//! Opt-in local holdout evidence recording.
//!
//! `--record-holdout` writes `holdout_evidence.jsonl` beside `metrics.json`.
//! The file contains full task text, responses, judge dimensions and scores,
//! so it is local-only and created with owner-only permissions. Recording is
//! bounded to 8 MiB; reaching the cap marks the evidence incomplete instead of
//! growing without limit. An incomplete file is intentionally not replayable.
//!
//! Lines are JSON objects separated by a literal `\n` byte. Unicode line
//! separators such as U+2028 and U+0085 stay inside their JSON string; readers
//! must not use `str::lines` semantics that split on them only when they are
//! literal line separators (this module writes only `\n`).

use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use hermes_evolve_core::digest::sha256_hex;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::{FitnessScore, Fraction};
use hermes_evolve_ingest::dataset_builder::task_vote_key;
use serde_json::{Value, json};

use crate::options::MetricKind;
use crate::{PipelineError, Result};

/// Evidence file name written inside a run directory.
pub const EVIDENCE_FILENAME: &str = "holdout_evidence.jsonl";
/// Evidence schema version understood by the offline replay.
pub const EVIDENCE_SCHEMA: u64 = 2;
/// Hard cap on the local evidence file.
pub const MAX_EVIDENCE_BYTES: usize = 8 * 1024 * 1024;

/// Protected-rule fields copied into the evidence header.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtectedEvidenceHeader {
    /// Category names protected during the run.
    pub categories: Vec<String>,
    /// Row score at or above which a protected row counts as passing.
    pub pass_threshold: f64,
    /// Independent baseline-passing units required per category.
    pub min_units: usize,
}

/// Metadata fixed before the first holdout row is recorded.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceMetadata {
    /// Fitness metric used for the run.
    pub metric: MetricKind,
    /// Complete model-factory description written into the header.
    pub models: Value,
    /// Seed used for arm order and the paired test.
    pub seed: i64,
    /// Significance level fixed before scoring.
    pub alpha: f64,
    /// Effective trial identifier, or an empty string.
    pub trial_id: String,
    /// Run timestamp.
    pub timestamp: String,
    /// Skill name.
    pub skill_name: String,
    /// Digest of the trimmed baseline body.
    pub baseline_sha256: String,
    /// Digest of the trimmed evolved body.
    pub evolved_sha256: String,
    /// Number of holdout examples expected.
    pub examples: usize,
    /// Ordered holdout rows whose public fields are copied into every row.
    pub holdout_rows: Vec<EvalExample>,
    /// Task-role model identifier recorded on every row.
    pub task_model: String,
    /// Judge-role model identifier recorded on judge rows.
    pub judge_model: Option<String>,
    /// Protected rule copied from the live run, when enabled.
    pub protected: Option<ProtectedEvidenceHeader>,
    /// Digest of the complete protected dataset, when protected rows are enabled.
    pub protected_dataset_digest: Option<String>,
}

/// Bounded, owner-only writer for holdout responses and scores.
pub struct HoldoutRecorder {
    path: PathBuf,
    file: Option<File>,
    max_bytes: usize,
    expected_rows: usize,
    rows: usize,
    bytes: usize,
    capped: bool,
    metric: MetricKind,
    models: Value,
    task_model: String,
    judge_model: Option<String>,
    holdout_rows: Vec<EvalExample>,
}

impl HoldoutRecorder {
    /// Create a recorder with the default 8 MiB cap.
    pub fn open(run_dir: &Path, metadata: EvidenceMetadata) -> Result<Self> {
        Self::open_with_limit(run_dir, metadata, MAX_EVIDENCE_BYTES)
    }

    /// Create a recorder with an explicit byte cap.
    ///
    /// The cap applies to the complete file, including the header line.
    pub fn open_with_limit(
        run_dir: &Path,
        metadata: EvidenceMetadata,
        max_bytes: usize,
    ) -> Result<Self> {
        if metadata.examples == 0 {
            return Err(PipelineError::Value(
                "holdout evidence needs at least one example".to_owned(),
            ));
        }
        if !metadata.alpha.is_finite() || metadata.alpha <= 0.0 || metadata.alpha >= 1.0 {
            return Err(PipelineError::Value(
                "holdout evidence alpha must be strictly between 0 and 1".to_owned(),
            ));
        }
        if !metadata.models.is_object() {
            return Err(PipelineError::Value(
                "holdout evidence models must be an object".to_owned(),
            ));
        }
        if metadata.holdout_rows.len() != metadata.examples {
            return Err(PipelineError::Value(
                "holdout evidence rows do not match the expected example count".to_owned(),
            ));
        }
        let expected_rows = metadata.examples.checked_mul(2).ok_or_else(|| {
            PipelineError::Value("holdout evidence row count overflow".to_owned())
        })?;
        if max_bytes < 2 {
            return Err(PipelineError::Value(
                "holdout evidence byte cap is too small".to_owned(),
            ));
        }
        let path = run_dir.join(EVIDENCE_FILENAME);
        let header = header_value(&metadata, max_bytes);
        let header_line = serde_json::to_string(&header)?;
        let header_bytes = header_line.len().saturating_add(1);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        set_private_mode(&mut options);
        let mut file = options.open(&path)?;
        if header_bytes > max_bytes {
            // Even the header line cannot fit inside the cap: the empty file
            // stays and the evidence is marked capped from the start instead
            // of writing past the configured cap.
            return Ok(Self {
                path,
                file: None,
                max_bytes,
                expected_rows,
                rows: 0,
                bytes: 0,
                capped: true,
                metric: metadata.metric,
                models: metadata.models,
                task_model: metadata.task_model,
                judge_model: metadata.judge_model,
                holdout_rows: metadata.holdout_rows,
            });
        }
        file.write_all(header_line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        Ok(Self {
            path,
            file: Some(file),
            max_bytes,
            expected_rows,
            rows: 0,
            bytes: header_bytes,
            capped: false,
            metric: metadata.metric,
            models: metadata.models,
            task_model: metadata.task_model,
            judge_model: metadata.judge_model,
            holdout_rows: metadata.holdout_rows,
        })
    }

    /// Return the evidence file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Report whether the byte cap stopped recording.
    pub fn capped(&self) -> bool {
        self.capped
    }

    /// Record one arm's response and exact score.
    ///
    /// `score` is the exact textual form used by the replay (`0.3` for judge
    /// composites, `3/10` for heuristic ratios, and the float rendering for
    /// literal exact labels). `judge` is present only for judge metrics;
    /// `detail_feedback` is present only for judge-less metrics.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        example_index: usize,
        unit_id: usize,
        arm: u8,
        first: bool,
        response: &str,
        score: &str,
        judge: Option<&FitnessScore>,
        detail_feedback: Option<&str>,
    ) -> Result<()> {
        if self.capped {
            return Ok(());
        }
        if arm > 1 {
            return Err(PipelineError::Value(
                "holdout evidence arm must be 0 or 1".to_owned(),
            ));
        }
        let example = self.holdout_rows.get(example_index).ok_or_else(|| {
            PipelineError::Value("holdout evidence example index is out of range".to_owned())
        })?;
        let task_key = task_vote_key(&example.task_input);
        let example_fields = serde_json::to_value(example)?;
        let judge_value = match judge {
            Some(fitness) => json!({
                "correctness": fitness.correctness,
                "procedure_following": fitness.procedure_following,
                "conciseness": fitness.conciseness,
                "length_penalty": fitness.length_penalty,
                "feedback": fitness.feedback.clone(),
            }),
            None => Value::Null,
        };
        let detail_value = match judge {
            Some(_) => Value::Null,
            None => json!({"feedback": detail_feedback.unwrap_or("")}),
        };
        let models = json!({
            "task": self.task_model.clone(),
            "judge": self.judge_model.clone(),
        });
        let row = json!({
            "example": example_index,
            "unit": unit_id,
            "arm": arm,
            "first": first,
            "task_key": task_key,
            "task_input": example.task_input.clone(),
            "expected_behavior": example.expected_behavior.clone(),
            "example_fields": example_fields,
            "response": response,
            "response_sha256": sha256_hex(response.as_bytes()),
            "score": score,
            "judge": judge_value,
            "detail": detail_value,
            "models": models,
        });
        let line = serde_json::to_string(&row)?;
        let line_bytes = line.len().saturating_add(1);
        if self.bytes.saturating_add(line_bytes) > self.max_bytes {
            self.capped = true;
            return Ok(());
        }
        let Some(file) = self.file.as_mut() else {
            return Err(PipelineError::Value(
                "holdout evidence writer is already closed".to_owned(),
            ));
        };
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        self.bytes = self.bytes.saturating_add(line_bytes);
        self.rows = self.rows.saturating_add(1);
        Ok(())
    }

    /// Close the evidence file and return its digest block.
    pub fn finalize(mut self) -> Result<Value> {
        drop(self.file.take());
        let raw = fs::read(&self.path)?;
        let complete = self.rows == self.expected_rows && !self.capped;
        Ok(json!({
            "file": EVIDENCE_FILENAME,
            "sha256": sha256_hex(&raw),
            "rows": self.rows,
            "bytes": raw.len(),
            "complete": complete,
            "max_bytes": self.max_bytes,
        }))
    }

    /// Return the metric this recorder was opened with.
    pub fn metric(&self) -> MetricKind {
        self.metric
    }

    /// Return the complete model description written into the header.
    pub fn models(&self) -> &Value {
        &self.models
    }
}

/// Build one evidence header object.
fn header_value(metadata: &EvidenceMetadata, max_bytes: usize) -> Value {
    let protected = metadata.protected.as_ref().map_or(Value::Null, |rule| {
        json!({
            "categories": rule.categories,
            "pass_threshold": rule.pass_threshold,
            "min_units": rule.min_units,
        })
    });
    json!({
        "record": "header",
        "schema": EVIDENCE_SCHEMA,
        "metric": metadata.metric.as_str(),
        "seed": metadata.seed,
        "alpha": metadata.alpha,
        "trial_id": metadata.trial_id,
        "timestamp": metadata.timestamp,
        "skill_name": metadata.skill_name,
        "baseline_sha256": metadata.baseline_sha256,
        "evolved_sha256": metadata.evolved_sha256,
        "holdout_examples": metadata.examples,
        "models": metadata.models,
        "max_bytes": max_bytes,
        "protected": protected,
        "protected_dataset_digest": metadata.protected_dataset_digest,
    })
}

/// Render a literal-exact score without losing the reference float spelling.
pub fn float_score_text(score: f64) -> String {
    serde_json::Number::from_f64(score).map_or_else(String::new, |number| number.to_string())
}

/// Render a recorded fraction exactly as the replay expects.
pub fn fraction_score_text(score: &Fraction) -> String {
    score.to_string()
}

/// Build a judge row score from the exact holdout composite.
pub fn judge_score_text(score: &Fraction) -> String {
    score.to_string()
}

/// Set owner-only permissions on Unix without failing elsewhere.
fn set_private_mode(options: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    #[cfg(not(unix))]
    {
        let _ = options;
    }
}
