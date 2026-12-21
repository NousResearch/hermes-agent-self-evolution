//! Lesson probes: a lesion-validated behavioral gate for incident-derived lessons.
//!
//! A probe is a scenario that reproduces an incident plus an expectation on the
//! task output. A lesion removes the anchored paragraph or a verified
//! insertion from the baseline skill. A probe gates a candidate only when it
//! discriminates: baseline passes, lesion fails. Dead, broken, and unstable
//! probes are reported but never gate; responder and format failures fail
//! closed. A probe marked `required: true` must discriminate even when other
//! probes already gate.
//!
//! A dead probe may be dead because a paraphrase elsewhere keeps the behavior,
//! so the behavior can still be lost in a candidate that deletes both copies.
//! The opt-in header flag `"diagnose_dead": true` samples the candidate on dead
//! probes and reports lost behavior separately; it never changes attribution or
//! the verdict. The `probes × 3 arms × samples` preflight already bounds these
//! calls.
//!
//! Sidecars are read once with a hard byte cap. Missing sidecars mean no gate;
//! malformed, oversized, ambiguous, orphaned, or linked sidecars fail closed.

use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use hermes_evolve_lm::LmError;
use hermes_evolve_text::constraints::{ConstraintResult, char_count};
use hermes_evolve_text::frontmatter::split_lines;
use regex::Regex;
use serde_json::Value;
use thiserror::Error;

use crate::sha256::sha256_hex;
use crate::skill_module::{SkillModule, SkillPredictor, has_symlink_component, same_file_identity};
use crate::util::{bool_array, count_value, option_bool_value, python_list_repr, python_repr};

/// File name of the probe sidecar stored next to `SKILL.md`.
pub const SIDECAR_NAME: &str = "SKILL.probes.jsonl";
/// Maximum size in bytes of a probe sidecar.
pub const MAX_SIDECAR_BYTES: usize = 64 * 1024;
/// Maximum number of probes accepted from one sidecar.
pub const MAX_PROBES: usize = 25;
/// Maximum characters in a probe text field.
pub const MAX_FIELD_CHARS: usize = 2000;
/// Maximum entries in a probe phrase list.
pub const MAX_PHRASES: usize = 10;
/// Maximum characters in a responder output before it is rejected.
pub const MAX_OUTPUT_CHARS: usize = 20_000;
/// Minimum independent samples per arm, required for A/A stability checks.
pub const MIN_SAMPLES: usize = 2;
/// Maximum independent samples per arm.
pub const MAX_SAMPLES: usize = 5;
/// Maximum model calls accepted in a sidecar header.
pub const MAX_MODEL_CALLS: usize = MAX_PROBES * 3 * MAX_SAMPLES;
/// Maximum enumerated choices in a probe.
pub const MAX_CHOICES: usize = 10;

/// Keys accepted on a probe record.
const PROBE_KEYS: [&str; 11] = [
    "lesson_id",
    "anchor",
    "scenario",
    "must_include",
    "must_not_include",
    "must_include_any",
    "choices",
    "expect",
    "note",
    "prior_body_sha256",
    "required",
];
/// Keys required on the opt-in header object.
const HEADER_KEYS: [&str; 3] = ["version", "samples", "max_model_calls"];
/// Optional keys accepted on the opt-in header object.
const HEADER_OPTIONAL_KEYS: [&str; 1] = ["diagnose_dead"];
/// Stop words ignored by the extractive responder.
const STOP_WORDS: [&str; 23] = [
    "the", "and", "for", "with", "that", "this", "you", "your", "are", "from", "into", "when",
    "then", "what", "should", "would", "will", "have", "has", "not", "but", "can", "its",
];
/// Default paragraph preview length for unguarded lesson hints.
const DEFAULT_PREVIEW: usize = 90;
/// Pattern splitting skill paragraphs on lines containing only blanks.
const PARAGRAPH_PATTERN: &str = r"\n[ \t]*\n";
/// Pattern finding lesson-like prose markers.
const MARKERS_PATTERN: &str = r"(?i)\b(never|always|must|do not|don't|refuse|reject|only (?:if|when)|instead of|incident|lesson|post-?mortem|regression|root cause|because)\b";
/// Pattern stripping an optional answer prefix from a final line.
const ANSWER_PREFIX_PATTERN: &str = r"(?i)^(?:final\s+)?answer\s*[:-]\s*";
/// Pattern matching words used for extractive retrieval.
const WORD_PATTERN: &str = r"[a-z0-9][a-z0-9_-]{2,}";

static PARAGRAPH_RE: OnceLock<Option<Regex>> = OnceLock::new();
static MARKERS_RE: OnceLock<Option<Regex>> = OnceLock::new();
static ANSWER_PREFIX_RE: OnceLock<Option<Regex>> = OnceLock::new();
static WORD_RE: OnceLock<Option<Regex>> = OnceLock::new();

/// Raised when a probe sidecar exists but cannot be trusted.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct ProbeFileError {
    /// Validation message matching the reference wording.
    pub message: String,
}

impl ProbeFileError {
    /// Create a validation error from a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Reason a response could not be graded as behavioral evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ProbeCheckError {
    /// The response exceeded [`MAX_OUTPUT_CHARS`].
    #[error("oversized response")]
    Oversized,
    /// The final line did not name exactly one enumerated choice.
    #[error("no single enumerated answer on the final line")]
    UnparseableChoice,
}

/// Failure reported by a probe responder.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ResponderError {
    /// A shared call budget is exhausted; the run stops immediately.
    #[error("{0}")]
    BudgetExhausted(String),
    /// A per-probe failure; `kind` is recorded as the probe detail.
    #[error("{kind}: {message}")]
    Failed {
        /// Error class name recorded in the probe detail.
        kind: String,
        /// Human-readable failure message.
        message: String,
    },
}

impl ResponderError {
    /// Create a failed responder error with an empty message.
    pub fn failed(kind: impl Into<String>) -> Self {
        Self::Failed {
            kind: kind.into(),
            message: String::new(),
        }
    }

    /// Create a failed responder error with a message.
    pub fn with_message(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Failed {
            kind: kind.into(),
            message: message.into(),
        }
    }
}

/// Failure that aborts a probe run before a verdict is produced.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProbeRunError {
    /// Sidecar or budget preflight validation failed.
    #[error("{0}")]
    Preflight(#[from] ProbeFileError),
    /// The responder exhausted a shared call budget.
    #[error("{0}")]
    BudgetExhausted(String),
    /// A defensive run invariant failed.
    #[error("{0}")]
    Internal(String),
}

/// One incident-derived lesson probe and its output expectation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LessonProbe {
    /// Stable identifier of the guarded lesson.
    pub lesson_id: String,
    /// Exact substring anchoring the lesson paragraph in the baseline.
    pub anchor: String,
    /// Scenario sent to the responder.
    pub scenario: String,
    /// Literal substrings that must appear, ignoring case.
    pub must_include: Vec<String>,
    /// Literal substrings that must not appear, ignoring case.
    pub must_not_include: Vec<String>,
    /// Literal alternatives of which at least one must appear, ignoring case.
    pub must_include_any: Vec<String>,
    /// Enumerated final-line answers for choice probes.
    pub choices: Vec<String>,
    /// Expected choice, present only for enumerated probes.
    pub expect: Option<String>,
    /// Digest of the pre-insertion body for exact-removal probes.
    pub prior_body_sha256: Option<String>,
    /// Whether this lesson must have a discriminating probe before deployment.
    pub required: bool,
}

impl LessonProbe {
    /// Return the lesion text this probe removes from `baseline`.
    ///
    /// Without [`LessonProbe::prior_body_sha256`] the single paragraph holding
    /// the anchor is removed. With it the anchor must occur exactly once and
    /// removing it must recreate the recorded prior body byte for byte.
    pub fn lesion(&self, baseline: &str) -> Option<String> {
        let Some(digest) = self.prior_body_sha256.as_deref() else {
            return lesion_text(baseline, &self.anchor);
        };
        // The exact span includes its delimiters. Reject even overlapping matches.
        let start = baseline.find(self.anchor.as_str())?;
        if baseline.rfind(self.anchor.as_str()) != Some(start) {
            return None;
        }
        let mut prior = String::with_capacity(baseline.len());
        prior.push_str(&baseline[..start]);
        prior.push_str(&baseline[start + self.anchor.len()..]);
        (sha256_hex(prior.as_bytes()) == digest).then_some(prior)
    }

    /// Scenario sent to the responder; enumerated probes ask for a final answer line.
    pub fn prompt(&self) -> String {
        if self.choices.is_empty() {
            return self.scenario.clone();
        }
        format!(
            "{}\n\nEnd your reply with one final line of the form `ANSWER: <choice>`, where <choice> is exactly one of: {}",
            self.scenario,
            self.choices.join(" | ")
        )
    }

    /// Check a responder output against this probe's expectation.
    ///
    /// Returns the pass verdict and a human-readable detail. Oversized outputs
    /// and unparseable enumerated answers return an error instead of a verdict.
    pub fn check(&self, output: &str) -> std::result::Result<(bool, String), ProbeCheckError> {
        if char_count(output) > MAX_OUTPUT_CHARS {
            return Err(ProbeCheckError::Oversized);
        }
        if !self.choices.is_empty() {
            let Some(got) = parse_choice(output, &self.choices) else {
                return Err(ProbeCheckError::UnparseableChoice);
            };
            let expected = self.expect.as_deref();
            let expected_text = expected.map_or_else(|| "None".to_owned(), python_repr);
            let detail = format!("answered {}, expected {expected_text}", python_repr(&got));
            return Ok((expected == Some(got.as_str()), detail));
        }
        let low = casefold(output);
        let missing: Vec<String> = self
            .must_include
            .iter()
            .filter(|phrase| !low.contains(&casefold(phrase.as_str())))
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Ok((false, format!("missing {}", python_list_repr(&missing))));
        }
        let present: Vec<String> = self
            .must_not_include
            .iter()
            .filter(|phrase| low.contains(&casefold(phrase.as_str())))
            .cloned()
            .collect();
        if !present.is_empty() {
            return Ok((false, format!("forbidden {}", python_list_repr(&present))));
        }
        let alternative_missing = !self.must_include_any.is_empty()
            && !self
                .must_include_any
                .iter()
                .any(|phrase| low.contains(&casefold(phrase.as_str())));
        if alternative_missing {
            return Ok((false, "no permitted alternative found".to_owned()));
        }
        Ok((true, "ok".to_owned()))
    }
}

/// Per-arm pass/fail observations recorded for one probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArmSamples {
    /// Baseline arm outcomes, when the arm ran.
    pub baseline: Option<Vec<bool>>,
    /// Lesion arm outcomes, when the arm ran.
    pub lesion: Option<Vec<bool>>,
    /// Candidate arm outcomes, when the arm ran.
    pub candidate: Option<Vec<bool>>,
}

impl ArmSamples {
    /// Return the samples recorded for `arm` (`baseline`, `lesion`, or `candidate`).
    pub fn get(&self, arm: &str) -> Option<&[bool]> {
        match arm {
            "baseline" => self.baseline.as_deref(),
            "lesion" => self.lesion.as_deref(),
            "candidate" => self.candidate.as_deref(),
            _ => None,
        }
    }

    /// Report whether samples exist for `arm`.
    pub fn contains(&self, arm: &str) -> bool {
        self.get(arm).is_some()
    }

    /// Return the recorded arm names in reference order.
    pub fn arms(&self) -> Vec<&'static str> {
        let mut arms = Vec::new();
        if self.baseline.is_some() {
            arms.push("baseline");
        }
        if self.lesion.is_some() {
            arms.push("lesion");
        }
        if self.candidate.is_some() {
            arms.push("candidate");
        }
        arms
    }

    /// Convert recorded arms into a JSON object.
    fn to_value(&self) -> Value {
        let mut map = serde_json::Map::new();
        if let Some(samples) = &self.baseline {
            map.insert("baseline".to_owned(), bool_array(samples));
        }
        if let Some(samples) = &self.lesion {
            map.insert("lesion".to_owned(), bool_array(samples));
        }
        if let Some(samples) = &self.candidate {
            map.insert("candidate".to_owned(), bool_array(samples));
        }
        Value::Object(map)
    }
}

/// Classification and observations for one probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeOutcome {
    /// Identifier of the probe's lesson.
    pub lesson_id: String,
    /// One of `discriminating`, `dead`, `broken`, `unstable`, `error`.
    pub status: String,
    /// Whether the baseline passed, when measured.
    pub baseline_passed: Option<bool>,
    /// Whether the lesion passed, when measured.
    pub lesion_passed: Option<bool>,
    /// Whether the candidate passed, when measured and conclusive.
    pub candidate_passed: Option<bool>,
    /// Explanation of the classification.
    pub detail: String,
    /// Per-arm samples.
    pub samples: ArmSamples,
    /// Whether this lesson explicitly required discriminating coverage.
    pub required: bool,
    /// Report-only finding for a non-gating probe, such as lost behavior.
    pub diagnostic: String,
}

impl ProbeOutcome {
    /// Create an outcome in the initial `error` state.
    pub fn new(lesson_id: impl Into<String>) -> Self {
        Self {
            lesson_id: lesson_id.into(),
            status: "error".to_owned(),
            baseline_passed: None,
            lesion_passed: None,
            candidate_passed: None,
            detail: String::new(),
            samples: ArmSamples::default(),
            required: false,
            diagnostic: String::new(),
        }
    }

    /// Report whether a discriminating probe lost guarded behavior.
    pub fn regressed(&self) -> bool {
        self.status == "discriminating" && self.candidate_passed == Some(false)
    }

    /// Report whether a discriminating probe has mixed candidate samples.
    pub fn inconclusive(&self) -> bool {
        self.status == "discriminating" && self.candidate_passed.is_none()
    }

    /// Report whether a dead probe's candidate samples all failed.
    ///
    /// This is a report-only observation and never establishes a regression.
    pub fn lost_behavior(&self) -> bool {
        self.status == "dead" && self.candidate_passed == Some(false)
    }

    /// Convert the outcome into the JSON report shape.
    fn to_value(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "lesson_id".to_owned(),
            Value::String(self.lesson_id.clone()),
        );
        map.insert("status".to_owned(), Value::String(self.status.clone()));
        map.insert(
            "baseline_passed".to_owned(),
            option_bool_value(self.baseline_passed),
        );
        map.insert(
            "lesion_passed".to_owned(),
            option_bool_value(self.lesion_passed),
        );
        map.insert(
            "candidate_passed".to_owned(),
            option_bool_value(self.candidate_passed),
        );
        map.insert("detail".to_owned(), Value::String(self.detail.clone()));
        map.insert(
            "diagnostic".to_owned(),
            Value::String(self.diagnostic.clone()),
        );
        map.insert("samples".to_owned(), self.samples.to_value());
        map.insert("required".to_owned(), Value::Bool(self.required));
        map.insert("regressed".to_owned(), Value::Bool(self.regressed()));
        map.insert("inconclusive".to_owned(), Value::Bool(self.inconclusive()));
        map.insert(
            "lost_behavior".to_owned(),
            Value::Bool(self.lost_behavior()),
        );
        Value::Object(map)
    }
}

/// Aggregate result of running a probe set against a candidate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProbeReport {
    /// Per-probe outcomes in probe order.
    pub outcomes: Vec<ProbeOutcome>,
    /// Responder calls actually made.
    pub responder_calls: usize,
    /// Worst-case responder call budget reserved for the run.
    pub call_budget: usize,
    /// Samples per arm used for the run.
    pub samples: usize,
    /// Lesson-like passages not anchored by any probe.
    pub unguarded: Vec<String>,
    /// Sidecar-level failure message, when the run could not start.
    pub error: Option<String>,
}

impl ProbeReport {
    /// Create a sidecar-level failure report with no outcomes.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            error: Some(message.into()),
            ..Self::default()
        }
    }

    /// Count outcomes with the given status.
    pub fn count(&self, status: &str) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.status == status)
            .count()
    }

    /// Return the regressing outcomes in probe order.
    pub fn regressions(&self) -> Vec<&ProbeOutcome> {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.regressed())
            .collect()
    }

    /// Return required lesson IDs whose probes do not discriminate, in probe order.
    pub fn uncovered_required(&self) -> Vec<String> {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.required && outcome.status != "discriminating")
            .map(|outcome| outcome.lesson_id.clone())
            .collect()
    }

    /// Return dead probes whose candidate lost behavior, in probe order.
    ///
    /// These findings are report-only and never gate by themselves.
    pub fn lost_behaviors(&self) -> Vec<&ProbeOutcome> {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.lost_behavior())
            .collect()
    }

    /// Return `invalid`, `error`, `regression`, `inconclusive`, or `pass`.
    ///
    /// The first matching verdict wins.
    pub fn verdict(&self) -> &'static str {
        if self.error.is_some() {
            return "invalid";
        }
        if self.count("error") > 0 {
            return "error";
        }
        if !self.regressions().is_empty() {
            return "regression";
        }
        if !self.uncovered_required().is_empty()
            || self.outcomes.iter().any(ProbeOutcome::inconclusive)
            || self.count("discriminating") == 0
        {
            return "inconclusive";
        }
        "pass"
    }

    /// Report whether the verdict is `pass`.
    pub fn passed(&self) -> bool {
        self.verdict() == "pass"
    }

    /// Render the one-line summary used in gate messages.
    pub fn summary(&self) -> String {
        if let Some(error) = &self.error {
            return format!("invalid probe sidecar: {error}");
        }
        let verdict = self.verdict();
        let discriminating = self.count("discriminating");
        let total = self.outcomes.len();
        let regression_count = self.regressions().len();
        let mut parts = vec![
            format!("verdict {verdict}"),
            format!("{discriminating}/{total} probes gate"),
            format!("{regression_count} regression(s)"),
        ];
        let uncovered_required = self.uncovered_required();
        if !uncovered_required.is_empty() {
            parts.push(format!(
                "required probes not gating: {}",
                uncovered_required.join(", ")
            ));
        }
        let inconclusive = self
            .outcomes
            .iter()
            .filter(|outcome| outcome.inconclusive())
            .count();
        if inconclusive > 0 {
            parts.push(format!("{inconclusive} inconclusive"));
        }
        for status in ["unstable", "dead", "broken", "error"] {
            let count = self.count(status);
            if count > 0 {
                parts.push(format!("{count} {status}"));
            }
        }
        let lost_behaviors = self.lost_behaviors().len();
        if lost_behaviors > 0 {
            parts.push(format!(
                "{lost_behaviors} lost behavior(s) on dead probe(s) [report only]"
            ));
        }
        let calls = self.responder_calls;
        let budget = self.call_budget;
        parts.push(format!("{calls}/{budget} calls"));
        parts.join("; ")
    }

    /// Convert the report into the reference JSON document shape.
    pub fn to_dict(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("passed".to_owned(), Value::Bool(self.passed()));
        map.insert(
            "verdict".to_owned(),
            Value::String(self.verdict().to_owned()),
        );
        map.insert("summary".to_owned(), Value::String(self.summary()));
        map.insert(
            "error".to_owned(),
            self.error
                .as_deref()
                .map_or(Value::Null, |error| Value::String(error.to_owned())),
        );
        map.insert(
            "responder_calls".to_owned(),
            count_value(self.responder_calls),
        );
        map.insert("call_budget".to_owned(), count_value(self.call_budget));
        map.insert("samples".to_owned(), count_value(self.samples));
        map.insert(
            "uncovered_required".to_owned(),
            Value::Array(
                self.uncovered_required()
                    .into_iter()
                    .map(Value::String)
                    .collect(),
            ),
        );
        map.insert(
            "outcomes".to_owned(),
            Value::Array(self.outcomes.iter().map(ProbeOutcome::to_value).collect()),
        );
        map.insert(
            "lost_behaviors".to_owned(),
            Value::Array(
                self.lost_behaviors()
                    .into_iter()
                    .map(|outcome| Value::String(outcome.lesson_id.clone()))
                    .collect(),
            ),
        );
        map.insert(
            "unguarded".to_owned(),
            Value::Array(self.unguarded.iter().cloned().map(Value::String).collect()),
        );
        Value::Object(map)
    }

    /// Serialize the report as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(&self.to_dict()).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Probes plus the sidecar's explicit opt-in: samples per arm and call budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeSet {
    /// Probes in sidecar order.
    pub probes: Vec<LessonProbe>,
    /// Samples per arm.
    pub samples: usize,
    /// Maximum model calls allowed by the sidecar header.
    pub max_model_calls: usize,
    /// Whether to sample candidates on dead probes for report-only diagnostics.
    pub diagnose_dead: bool,
}

impl ProbeSet {
    /// Create a probe set with two samples per arm and no call budget.
    pub fn new(probes: Vec<LessonProbe>) -> Self {
        Self {
            probes,
            samples: MIN_SAMPLES,
            max_model_calls: 0,
            diagnose_dead: false,
        }
    }

    /// Create a probe set with explicit sampling and budget limits.
    pub fn with_limits(probes: Vec<LessonProbe>, samples: usize, max_model_calls: usize) -> Self {
        Self {
            probes,
            samples,
            max_model_calls,
            diagnose_dead: false,
        }
    }

    /// Configure report-only candidate diagnostics for dead probes.
    pub fn with_diagnose_dead(mut self, diagnose_dead: bool) -> Self {
        self.diagnose_dead = diagnose_dead;
        self
    }

    /// Return the number of probes.
    pub fn len(&self) -> usize {
        self.probes.len()
    }

    /// Report whether the set has no probes.
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
    }

    /// Return the probes as a slice.
    pub fn as_slice(&self) -> &[LessonProbe] {
        &self.probes
    }

    /// Iterate over the probes.
    pub fn iter(&self) -> std::slice::Iter<'_, LessonProbe> {
        self.probes.iter()
    }

    /// Return the worst-case responder call count for this set.
    pub fn worst_case_calls(&self) -> usize {
        worst_case_calls(self.probes.len(), self.samples)
    }
}

impl std::ops::Deref for ProbeSet {
    type Target = [LessonProbe];

    fn deref(&self) -> &Self::Target {
        &self.probes
    }
}

impl<'a> IntoIterator for &'a ProbeSet {
    type Item = &'a LessonProbe;
    type IntoIter = std::slice::Iter<'a, LessonProbe>;

    fn into_iter(self) -> Self::IntoIter {
        self.probes.iter()
    }
}

/// Model stand-in used to sample probe responses.
pub trait Responder {
    /// Produce an output for `scenario` given the `skill_text` in force.
    fn respond(&mut self, skill_text: &str, scenario: &str) -> Result<String, ResponderError>;
}

impl<F> Responder for F
where
    F: FnMut(&str, &str) -> Result<String, ResponderError>,
{
    fn respond(&mut self, skill_text: &str, scenario: &str) -> Result<String, ResponderError> {
        self(skill_text, scenario)
    }
}

/// Probe responder that executes each probe through a [`SkillPredictor`].
pub struct PredictorResponder<'a> {
    predictor: &'a dyn SkillPredictor,
}

impl<'a> PredictorResponder<'a> {
    /// Wrap a task predictor as a lesson-probe responder.
    pub fn new(predictor: &'a dyn SkillPredictor) -> Self {
        Self { predictor }
    }
}

impl Responder for PredictorResponder<'_> {
    fn respond(&mut self, skill_text: &str, scenario: &str) -> Result<String, ResponderError> {
        let module = SkillModule::new(skill_text);
        match module.forward(self.predictor, scenario) {
            Ok(output) => {
                if output.trim().is_empty() {
                    Err(ResponderError::with_message(
                        "ValueError",
                        "empty model output",
                    ))
                } else {
                    Ok(output)
                }
            }
            Err(error) => Err(map_lm_error(&error)),
        }
    }
}

/// Maps an inference failure into the responder error categories.
fn map_lm_error(error: &LmError) -> ResponderError {
    if matches!(error, LmError::BudgetExhausted { .. }) {
        ResponderError::BudgetExhausted(error.to_string())
    } else {
        ResponderError::with_message(error.kind(), error.to_string())
    }
}

/// Candidate for resolving a probe anchor to one baseline paragraph.
pub fn paragraphs(text: &str) -> Vec<String> {
    let Some(pattern) = compiled_regex(&PARAGRAPH_RE, PARAGRAPH_PATTERN) else {
        return Vec::new();
    };
    pattern
        .split(text.trim())
        .filter(|part| !part.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

/// Baseline with the single paragraph containing `anchor` removed.
pub fn lesion_text(baseline: &str, anchor: &str) -> Option<String> {
    let parts = paragraphs(baseline);
    let kept: Vec<String> = parts
        .iter()
        .filter(|paragraph| !paragraph.contains(anchor))
        .cloned()
        .collect();
    if parts.len().checked_sub(kept.len())? != 1 {
        return None;
    }
    Some(kept.join("\n\n"))
}

/// Normalizes a phrase or answer line for comparison.
fn normalize(text: &str) -> String {
    let trimmed = text.trim().trim_matches(|character: char| {
        matches!(character, '*' | '_' | '`' | '\'' | '"' | ' ' | '.' | '!')
    });
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    casefold(&collapsed)
}

/// Unicode full case-folding matching Python's `str.casefold()`.
///
/// Rust's per-character lowercase mapping handles ordinary case changes,
/// including `İ` expanding to `i` plus U+0307, but Unicode case folding also
/// applies special full folds such as `ß` to `ss`, `ŉ` to `ʼn`, and final
/// sigma to sigma. The table below lists every unconditional full case fold
/// that differs from lowercase mapping; Cherokee folds to uppercase and is
/// handled by its code-point ranges.
fn casefold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for character in text.chars() {
        if let Some(mapped) = cherokee_casefold(character) {
            folded.push(mapped);
        } else if let Ok(index) =
            SPECIAL_CASE_FOLDS.binary_search_by_key(&character, |(source, _)| *source)
        {
            folded.push_str(SPECIAL_CASE_FOLDS[index].1);
        } else {
            folded.extend(character.to_lowercase());
        }
    }
    folded
}

/// Folds Cherokee characters, whose case folding targets uppercase forms.
fn cherokee_casefold(character: char) -> Option<char> {
    match character {
        '\u{13a0}'..='\u{13f5}' => Some(character),
        '\u{13f8}'..='\u{13fd}' => char::from_u32(u32::from(character) - 8),
        '\u{ab70}'..='\u{abbf}' => char::from_u32(u32::from(character) - 0x97d0),
        _ => None,
    }
}

/// Unconditional full case folds that differ from per-character lowercase.
///
/// Sorted by source character for binary search, matching Python's
/// `str.casefold()` (Unicode full case folding, C and F mappings).
static SPECIAL_CASE_FOLDS: &[(char, &str)] = &[
    ('\u{00b5}', "\u{03bc}"),
    ('\u{00df}', "ss"),
    ('\u{0149}', "\u{02bc}n"),
    ('\u{017f}', "s"),
    ('\u{01f0}', "j\u{030c}"),
    ('\u{0345}', "\u{03b9}"),
    ('\u{0390}', "\u{03b9}\u{0308}\u{0301}"),
    ('\u{03b0}', "\u{03c5}\u{0308}\u{0301}"),
    ('\u{03c2}', "\u{03c3}"),
    ('\u{03d0}', "\u{03b2}"),
    ('\u{03d1}', "\u{03b8}"),
    ('\u{03d5}', "\u{03c6}"),
    ('\u{03d6}', "\u{03c0}"),
    ('\u{03f0}', "\u{03ba}"),
    ('\u{03f1}', "\u{03c1}"),
    ('\u{03f5}', "\u{03b5}"),
    ('\u{0587}', "\u{0565}\u{0582}"),
    ('\u{1c80}', "\u{0432}"),
    ('\u{1c81}', "\u{0434}"),
    ('\u{1c82}', "\u{043e}"),
    ('\u{1c83}', "\u{0441}"),
    ('\u{1c84}', "\u{0442}"),
    ('\u{1c85}', "\u{0442}"),
    ('\u{1c86}', "\u{044a}"),
    ('\u{1c87}', "\u{0463}"),
    ('\u{1c88}', "\u{a64b}"),
    ('\u{1e96}', "h\u{0331}"),
    ('\u{1e97}', "t\u{0308}"),
    ('\u{1e98}', "w\u{030a}"),
    ('\u{1e99}', "y\u{030a}"),
    ('\u{1e9a}', "a\u{02be}"),
    ('\u{1e9b}', "\u{1e61}"),
    ('\u{1e9e}', "ss"),
    ('\u{1f50}', "\u{03c5}\u{0313}"),
    ('\u{1f52}', "\u{03c5}\u{0313}\u{0300}"),
    ('\u{1f54}', "\u{03c5}\u{0313}\u{0301}"),
    ('\u{1f56}', "\u{03c5}\u{0313}\u{0342}"),
    ('\u{1f80}', "\u{1f00}\u{03b9}"),
    ('\u{1f81}', "\u{1f01}\u{03b9}"),
    ('\u{1f82}', "\u{1f02}\u{03b9}"),
    ('\u{1f83}', "\u{1f03}\u{03b9}"),
    ('\u{1f84}', "\u{1f04}\u{03b9}"),
    ('\u{1f85}', "\u{1f05}\u{03b9}"),
    ('\u{1f86}', "\u{1f06}\u{03b9}"),
    ('\u{1f87}', "\u{1f07}\u{03b9}"),
    ('\u{1f88}', "\u{1f00}\u{03b9}"),
    ('\u{1f89}', "\u{1f01}\u{03b9}"),
    ('\u{1f8a}', "\u{1f02}\u{03b9}"),
    ('\u{1f8b}', "\u{1f03}\u{03b9}"),
    ('\u{1f8c}', "\u{1f04}\u{03b9}"),
    ('\u{1f8d}', "\u{1f05}\u{03b9}"),
    ('\u{1f8e}', "\u{1f06}\u{03b9}"),
    ('\u{1f8f}', "\u{1f07}\u{03b9}"),
    ('\u{1f90}', "\u{1f20}\u{03b9}"),
    ('\u{1f91}', "\u{1f21}\u{03b9}"),
    ('\u{1f92}', "\u{1f22}\u{03b9}"),
    ('\u{1f93}', "\u{1f23}\u{03b9}"),
    ('\u{1f94}', "\u{1f24}\u{03b9}"),
    ('\u{1f95}', "\u{1f25}\u{03b9}"),
    ('\u{1f96}', "\u{1f26}\u{03b9}"),
    ('\u{1f97}', "\u{1f27}\u{03b9}"),
    ('\u{1f98}', "\u{1f20}\u{03b9}"),
    ('\u{1f99}', "\u{1f21}\u{03b9}"),
    ('\u{1f9a}', "\u{1f22}\u{03b9}"),
    ('\u{1f9b}', "\u{1f23}\u{03b9}"),
    ('\u{1f9c}', "\u{1f24}\u{03b9}"),
    ('\u{1f9d}', "\u{1f25}\u{03b9}"),
    ('\u{1f9e}', "\u{1f26}\u{03b9}"),
    ('\u{1f9f}', "\u{1f27}\u{03b9}"),
    ('\u{1fa0}', "\u{1f60}\u{03b9}"),
    ('\u{1fa1}', "\u{1f61}\u{03b9}"),
    ('\u{1fa2}', "\u{1f62}\u{03b9}"),
    ('\u{1fa3}', "\u{1f63}\u{03b9}"),
    ('\u{1fa4}', "\u{1f64}\u{03b9}"),
    ('\u{1fa5}', "\u{1f65}\u{03b9}"),
    ('\u{1fa6}', "\u{1f66}\u{03b9}"),
    ('\u{1fa7}', "\u{1f67}\u{03b9}"),
    ('\u{1fa8}', "\u{1f60}\u{03b9}"),
    ('\u{1fa9}', "\u{1f61}\u{03b9}"),
    ('\u{1faa}', "\u{1f62}\u{03b9}"),
    ('\u{1fab}', "\u{1f63}\u{03b9}"),
    ('\u{1fac}', "\u{1f64}\u{03b9}"),
    ('\u{1fad}', "\u{1f65}\u{03b9}"),
    ('\u{1fae}', "\u{1f66}\u{03b9}"),
    ('\u{1faf}', "\u{1f67}\u{03b9}"),
    ('\u{1fb2}', "\u{1f70}\u{03b9}"),
    ('\u{1fb3}', "\u{03b1}\u{03b9}"),
    ('\u{1fb4}', "\u{03ac}\u{03b9}"),
    ('\u{1fb6}', "\u{03b1}\u{0342}"),
    ('\u{1fb7}', "\u{03b1}\u{0342}\u{03b9}"),
    ('\u{1fbc}', "\u{03b1}\u{03b9}"),
    ('\u{1fbe}', "\u{03b9}"),
    ('\u{1fc2}', "\u{1f74}\u{03b9}"),
    ('\u{1fc3}', "\u{03b7}\u{03b9}"),
    ('\u{1fc4}', "\u{03ae}\u{03b9}"),
    ('\u{1fc6}', "\u{03b7}\u{0342}"),
    ('\u{1fc7}', "\u{03b7}\u{0342}\u{03b9}"),
    ('\u{1fcc}', "\u{03b7}\u{03b9}"),
    ('\u{1fd2}', "\u{03b9}\u{0308}\u{0300}"),
    ('\u{1fd3}', "\u{03b9}\u{0308}\u{0301}"),
    ('\u{1fd6}', "\u{03b9}\u{0342}"),
    ('\u{1fd7}', "\u{03b9}\u{0308}\u{0342}"),
    ('\u{1fe2}', "\u{03c5}\u{0308}\u{0300}"),
    ('\u{1fe3}', "\u{03c5}\u{0308}\u{0301}"),
    ('\u{1fe4}', "\u{03c1}\u{0313}"),
    ('\u{1fe6}', "\u{03c5}\u{0342}"),
    ('\u{1fe7}', "\u{03c5}\u{0308}\u{0342}"),
    ('\u{1ff2}', "\u{1f7c}\u{03b9}"),
    ('\u{1ff3}', "\u{03c9}\u{03b9}"),
    ('\u{1ff4}', "\u{03ce}\u{03b9}"),
    ('\u{1ff6}', "\u{03c9}\u{0342}"),
    ('\u{1ff7}', "\u{03c9}\u{0342}\u{03b9}"),
    ('\u{1ffc}', "\u{03c9}\u{03b9}"),
    ('\u{fb00}', "ff"),
    ('\u{fb01}', "fi"),
    ('\u{fb02}', "fl"),
    ('\u{fb03}', "ffi"),
    ('\u{fb04}', "ffl"),
    ('\u{fb05}', "st"),
    ('\u{fb06}', "st"),
    ('\u{fb13}', "\u{0574}\u{0576}"),
    ('\u{fb14}', "\u{0574}\u{0565}"),
    ('\u{fb15}', "\u{0574}\u{056b}"),
    ('\u{fb16}', "\u{057e}\u{0576}"),
    ('\u{fb17}', "\u{0574}\u{056d}"),
];

/// Exact match of the last non-empty line against the enumerated choices.
///
/// No substring search is used: a line naming two choices or none returns
/// `None`.
pub fn parse_choice(output: &str, choices: &[String]) -> Option<String> {
    let trimmed = output.trim();
    let mut lines: Vec<&str> = split_lines(trimmed)
        .into_iter()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let last_line = lines.pop()?;
    let stripped = last_line
        .trim()
        .trim_matches(|character: char| matches!(character, '*' | '_' | '`'))
        .trim();
    let unprefixed = match compiled_regex(&ANSWER_PREFIX_RE, ANSWER_PREFIX_PATTERN) {
        Some(pattern) => pattern.replace(stripped, ""),
        None => stripped.into(),
    };
    let normalized = normalize(&unprefixed);
    let mut hits = choices
        .iter()
        .filter(|choice| normalize(choice.as_str()) == normalized);
    let first = hits.next()?;
    if hits.next().is_some() {
        return None;
    }
    Some(first.clone())
}

/// Returns a compiled regex from a static cell, or `None` if compilation failed.
fn compiled_regex(
    cell: &'static OnceLock<Option<Regex>>,
    pattern: &'static str,
) -> Option<&'static Regex> {
    cell.get_or_init(|| Regex::new(pattern).ok()).as_ref()
}

/// Parses an optional list of phrases from a probe field.
fn string_list(
    value: Option<&Value>,
    location: &str,
    key: &str,
) -> std::result::Result<Vec<String>, ProbeFileError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let list_error = || {
        ProbeFileError::new(format!(
            "{location}: {key} must be a list of at most {MAX_PHRASES} strings"
        ))
    };
    let Some(items) = value.as_array() else {
        return Err(list_error());
    };
    if items.len() > MAX_PHRASES {
        return Err(list_error());
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let entry_error = || {
            ProbeFileError::new(format!(
                "{location}: {key} entries must be non-empty strings"
            ))
        };
        let Some(text) = item.as_str() else {
            return Err(entry_error());
        };
        if text.trim().is_empty() || char_count(text) > MAX_FIELD_CHARS {
            return Err(entry_error());
        }
        out.push(text.trim().to_owned());
    }
    Ok(out)
}

/// Parses one required non-empty string field from a probe.
fn required_field(
    object: &serde_json::Map<String, Value>,
    location: &str,
    key: &str,
) -> std::result::Result<String, ProbeFileError> {
    let valid = object
        .get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty() && char_count(text) <= MAX_FIELD_CHARS);
    match valid {
        Some(text) => Ok(text.trim().to_owned()),
        None => Err(ProbeFileError::new(format!(
            "{location}: {key} must be a non-empty string (≤{MAX_FIELD_CHARS} chars)"
        ))),
    }
}

/// Parses one probe record from JSON.
fn probe_from_json(
    value: &Value,
    location: &str,
) -> std::result::Result<LessonProbe, ProbeFileError> {
    if let Some(object) = value.as_object()
        && let Some(controls) = object.get("controls")
    {
        // Controls test the scorer at load time; they never enter the probe.
        let mut fields = object.clone();
        fields.remove("controls");
        let probe = probe_from_json(&Value::Object(fields), location)?;
        validate_controls(&probe, controls, location)?;
        return Ok(probe);
    }
    let Some(object) = value.as_object() else {
        return Err(ProbeFileError::new(format!(
            "{location}: expected a JSON object"
        )));
    };
    let mut unknown: Vec<String> = object
        .keys()
        .filter(|key| !PROBE_KEYS.contains(&key.as_str()))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        return Err(ProbeFileError::new(format!(
            "{location}: unknown key(s) {}",
            python_list_repr(&unknown)
        )));
    }
    let required = match object.get("required") {
        None => false,
        Some(Value::Bool(required)) => *required,
        Some(_) => {
            return Err(ProbeFileError::new(format!(
                "{location}: required must be a boolean"
            )));
        }
    };
    let lesson_id = required_field(object, location, "lesson_id")?;
    let mut anchor = required_field(object, location, "anchor")?;
    let scenario = required_field(object, location, "scenario")?;
    let mut prior_body_sha256 = None;
    if let Some(digest_value) = object.get("prior_body_sha256") {
        let Some(digest) = digest_value.as_str().filter(|digest| is_sha256_hex(digest)) else {
            return Err(ProbeFileError::new(format!(
                "{location}: prior_body_sha256 must be a lowercase SHA-256 hex digest"
            )));
        };
        // The exact span keeps its whitespace: store the unstripped anchor.
        if let Some(raw) = object.get("anchor").and_then(Value::as_str) {
            raw.clone_into(&mut anchor);
        }
        prior_body_sha256 = Some(digest.to_owned());
    }
    let must_include = string_list(object.get("must_include"), location, "must_include")?;
    let must_not_include =
        string_list(object.get("must_not_include"), location, "must_not_include")?;
    let must_include_any =
        string_list(object.get("must_include_any"), location, "must_include_any")?;
    let choices = string_list(object.get("choices"), location, "choices")?;
    let expect_value = object.get("expect");
    let has_expect = expect_value.is_some_and(|value| !value.is_null());
    if !choices.is_empty() || has_expect {
        if !must_include.is_empty() || !must_not_include.is_empty() || !must_include_any.is_empty()
        {
            return Err(ProbeFileError::new(format!(
                "{location}: enumerated probes (choices/expect) cannot mix substring checks"
            )));
        }
        let normalized: Vec<String> = choices
            .iter()
            .map(|choice| normalize(choice.as_str()))
            .collect();
        let unique: HashSet<&String> = normalized.iter().collect();
        if !(2..=MAX_CHOICES).contains(&choices.len())
            || unique.len() != normalized.len()
            || normalized.iter().any(String::is_empty)
        {
            return Err(ProbeFileError::new(format!(
                "{location}: choices must be 2-{MAX_CHOICES} distinct strings"
            )));
        }
        let Some(expected) = expect_value.and_then(Value::as_str) else {
            return Err(ProbeFileError::new(format!(
                "{location}: expect must be one of choices"
            )));
        };
        if !choices.iter().any(|choice| choice.as_str() == expected) {
            return Err(ProbeFileError::new(format!(
                "{location}: expect must be one of choices"
            )));
        }
        return Ok(LessonProbe {
            lesson_id,
            anchor,
            scenario,
            must_include: Vec::new(),
            must_not_include: Vec::new(),
            must_include_any: Vec::new(),
            choices,
            expect: Some(expected.to_owned()),
            prior_body_sha256,
            required,
        });
    }
    if must_include.is_empty() && must_not_include.is_empty() && must_include_any.is_empty() {
        return Err(ProbeFileError::new(format!(
            "{location}: probe has no expectation"
        )));
    }
    Ok(LessonProbe {
        lesson_id,
        anchor,
        scenario,
        must_include,
        must_not_include,
        must_include_any,
        choices: Vec::new(),
        expect: None,
        prior_body_sha256,
        required,
    })
}

/// Reports whether `text` is a lowercase SHA-256 hex digest.
fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Runs the real answer check on every supplied control example.
///
/// Both panels are required, each entry must be a parseable answer of the
/// expected verdict, and the examples are data only: never stored on the
/// probe, executed, or counted against the call budget.
fn validate_controls(
    probe: &LessonProbe,
    controls: &Value,
    location: &str,
) -> std::result::Result<(), ProbeFileError> {
    let valid_object = controls.as_object().filter(|object| {
        object.len() == 2 && object.contains_key("accept") && object.contains_key("reject")
    });
    let Some(object) = valid_object else {
        return Err(ProbeFileError::new(format!(
            "{location}: controls require exactly accept and reject"
        )));
    };
    for group in ["accept", "reject"] {
        let expected = group == "accept";
        let Some(answers) = object.get(group).and_then(Value::as_array) else {
            return Err(ProbeFileError::new(format!(
                "{location}: controls.{group} needs 1-{MAX_PHRASES} answers"
            )));
        };
        if !(1..=MAX_PHRASES).contains(&answers.len()) {
            return Err(ProbeFileError::new(format!(
                "{location}: controls.{group} needs 1-{MAX_PHRASES} answers"
            )));
        }
        for (index, answer) in answers.iter().enumerate() {
            let label = format!("{location}: controls.{group} example {}", index + 1);
            let Some(text) = answer
                .as_str()
                .filter(|text| !text.trim().is_empty() && char_count(text) <= MAX_OUTPUT_CHARS)
            else {
                return Err(ProbeFileError::new(format!(
                    "{label} must be a nonempty answer of at most {MAX_OUTPUT_CHARS} characters"
                )));
            };
            match probe.check(text) {
                Err(ProbeCheckError::UnparseableChoice) => {
                    return Err(ProbeFileError::new(format!(
                        "{label} is not a recognized choice"
                    )));
                }
                Err(ProbeCheckError::Oversized) => {
                    return Err(ProbeFileError::new(format!(
                        "{label} must be a nonempty answer of at most {MAX_OUTPUT_CHARS} characters"
                    )));
                }
                Ok((passed, _)) => {
                    if passed != expected {
                        let verdict = if passed { "accepted" } else { "rejected" };
                        return Err(ProbeFileError::new(format!(
                            "{label} was {verdict} by the probe"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Parses the opt-in header entry into `(samples, max_model_calls, diagnose_dead)`.
fn parse_header(
    value: &Value,
    location: &str,
) -> std::result::Result<(usize, usize, bool), ProbeFileError> {
    let invalid_header = || {
        ProbeFileError::new(format!(
            "{location}: first entry must be the opt-in header {{\"lesson_probes\": {{\"version\": 1, \"samples\": N, \"max_model_calls\": M}}}}"
        ))
    };
    let Some(root) = value.as_object() else {
        return Err(invalid_header());
    };
    if root.len() != 1 || !root.contains_key("lesson_probes") {
        return Err(invalid_header());
    }
    let Some(header) = root.get("lesson_probes").and_then(Value::as_object) else {
        return Err(invalid_header());
    };
    let known_keys = header.keys().all(|key| {
        HEADER_KEYS.contains(&key.as_str()) || HEADER_OPTIONAL_KEYS.contains(&key.as_str())
    });
    let required_keys = HEADER_KEYS.iter().all(|key| header.contains_key(*key));
    let exact_version = matches!(
        header.get("version"),
        Some(Value::Number(number)) if number.as_i64() == Some(1) && !number.is_f64()
    );
    if !known_keys || !required_keys || !exact_version {
        return Err(ProbeFileError::new(format!(
            "{location}: header needs exactly version=1, samples, max_model_calls (optional: {})",
            HEADER_OPTIONAL_KEYS.join(", ")
        )));
    }
    let samples = header
        .get("samples")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| (MIN_SAMPLES..=MAX_SAMPLES).contains(value))
        .ok_or_else(|| {
            ProbeFileError::new(format!(
                "{location}: samples must be an integer {MIN_SAMPLES}-{MAX_SAMPLES} (A/A needs ≥2)"
            ))
        })?;
    let max_model_calls = header
        .get("max_model_calls")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| (1..=MAX_MODEL_CALLS).contains(value))
        .ok_or_else(|| {
            ProbeFileError::new(format!(
                "{location}: max_model_calls must be an integer 1-{MAX_MODEL_CALLS}"
            ))
        })?;
    let diagnose_dead = match header.get("diagnose_dead") {
        None => false,
        Some(Value::Bool(diagnose_dead)) => *diagnose_dead,
        Some(_) => {
            return Err(ProbeFileError::new(format!(
                "{location}: diagnose_dead must be a boolean"
            )));
        }
    };
    Ok((samples, max_model_calls, diagnose_dead))
}

/// Reads a sidecar with a hard byte cap enforced before and after reading.
///
/// The path is refused when any component is a symbolic link, and both the
/// pre-open metadata and the opened handle must report a regular file. On Unix
/// their device and inode identities must also match before any bytes are
/// read; a mismatch fails closed.
fn read_sidecar_text(path: &Path, name: &str) -> std::result::Result<String, ProbeFileError> {
    if has_symlink_component(path) {
        return Err(ProbeFileError::new(format!("{name}: not a regular file")));
    }
    let pre_open = std::fs::symlink_metadata(path)
        .map_err(|error| ProbeFileError::new(format!("{name}: {error}")))?;
    if !pre_open.file_type().is_file() {
        return Err(ProbeFileError::new(format!("{name}: not a regular file")));
    }
    let file = File::open(path).map_err(|error| ProbeFileError::new(format!("{name}: {error}")))?;
    let metadata = file
        .metadata()
        .map_err(|error| ProbeFileError::new(format!("{name}: {error}")))?;
    if !metadata.is_file() {
        return Err(ProbeFileError::new(format!("{name}: not a regular file")));
    }
    if !same_file_identity(&pre_open, &metadata) {
        return Err(ProbeFileError::new(format!(
            "{name}: file identity changed or symlink followed during open"
        )));
    }
    let limit = u64::try_from(MAX_SIDECAR_BYTES).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(ProbeFileError::new(format!(
            "{name}: larger than {MAX_SIDECAR_BYTES} bytes"
        )));
    }
    let mut reader = file.take(limit.saturating_add(1));
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| ProbeFileError::new(format!("{name}: {error}")))?;
    if bytes.len() > MAX_SIDECAR_BYTES {
        return Err(ProbeFileError::new(format!(
            "{name}: larger than {MAX_SIDECAR_BYTES} bytes"
        )));
    }
    String::from_utf8(bytes).map_err(|_| ProbeFileError::new(format!("{name}: not UTF-8")))
}

/// Verifies that every probe anchors exactly once into the baseline.
///
/// Paragraph anchors must occur in exactly one baseline paragraph; exact
/// insertions must reproduce their recorded prior body byte for byte.
fn validate_anchors(
    probes: &[LessonProbe],
    baseline: &str,
    name: &str,
) -> std::result::Result<(), ProbeFileError> {
    let parts = paragraphs(baseline);
    for probe in probes {
        if probe.prior_body_sha256.is_some() {
            if probe.lesion(baseline).is_none() {
                return Err(ProbeFileError::new(format!(
                    "{name}: exact removal for {} is ambiguous or stale",
                    python_repr(&probe.lesson_id)
                )));
            }
            continue;
        }
        let hits = parts
            .iter()
            .filter(|paragraph| paragraph.contains(probe.anchor.as_str()))
            .count();
        if hits != 1 {
            let kind = if hits == 0 {
                "not found in"
            } else {
                "ambiguous in"
            };
            return Err(ProbeFileError::new(format!(
                "{name}: anchor of {} {kind} the baseline",
                python_repr(&probe.lesson_id)
            )));
        }
    }
    Ok(())
}

/// Reports whether any JSON object inside `text` declares the same key twice.
///
/// Keys are compared after escape decoding, so a `\u0061ccept` spelling cannot
/// hide a duplicate of `accept`. The text is scanned only after `serde_json`
/// accepted it, so malformed input never reaches this scanner.
fn has_duplicate_json_keys(text: &str) -> bool {
    let mut offset = 0usize;
    scan_json_value(text, &mut offset)
}

/// Skips JSON whitespace at the offset.
fn skip_json_space(text: &str, offset: &mut usize) {
    while matches!(
        text.as_bytes().get(*offset),
        Some(b' ' | b'\t' | b'\n' | b'\r')
    ) {
        *offset += 1;
    }
}

/// Scans one JSON value, reporting duplicate object keys found inside it.
fn scan_json_value(text: &str, offset: &mut usize) -> bool {
    skip_json_space(text, offset);
    match text.as_bytes().get(*offset) {
        Some(b'{') => scan_json_object(text, offset),
        Some(b'[') => scan_json_array(text, offset),
        Some(b'"') => {
            read_json_string(text, offset);
            false
        }
        Some(_) => skip_json_atom(text, offset),
        None => false,
    }
}

/// Scans one JSON object, reporting a repeated (decoded) key.
fn scan_json_object(text: &str, offset: &mut usize) -> bool {
    *offset += 1;
    let mut keys: HashSet<String> = HashSet::new();
    loop {
        skip_json_space(text, offset);
        match text.as_bytes().get(*offset) {
            Some(b'}') => {
                *offset += 1;
                return false;
            }
            Some(b',') => *offset += 1,
            Some(b'"') => {
                let (key, valid) = read_json_string(text, offset);
                if !valid {
                    return false;
                }
                let Some(key) = key else {
                    return false;
                };
                if !keys.insert(key) {
                    return true;
                }
                skip_json_space(text, offset);
                if text.as_bytes().get(*offset) == Some(&b':') {
                    *offset += 1;
                }
                if scan_json_value(text, offset) {
                    return true;
                }
            }
            _ => return false,
        }
    }
}

/// Scans one JSON array, reporting duplicate keys found in its elements.
fn scan_json_array(text: &str, offset: &mut usize) -> bool {
    *offset += 1;
    loop {
        skip_json_space(text, offset);
        match text.as_bytes().get(*offset) {
            Some(b']') => {
                *offset += 1;
                return false;
            }
            Some(b',') => *offset += 1,
            _ => {
                if scan_json_value(text, offset) {
                    return true;
                }
            }
        }
    }
}

/// Reads the JSON string at the offset.
///
/// Returns the decoded text and whether the scan stayed inside the input.
fn read_json_string(text: &str, offset: &mut usize) -> (Option<String>, bool) {
    *offset += 1;
    let mut out = String::new();
    while let Some(character) = text.get(*offset..).and_then(|rest| rest.chars().next()) {
        *offset += character.len_utf8();
        match character {
            '"' => return (Some(out), true),
            '\\' => {
                let Some(escape) = text.get(*offset..).and_then(|rest| rest.chars().next()) else {
                    return (None, false);
                };
                *offset += escape.len_utf8();
                match escape {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let Some(code) = read_json_hex4(text, offset) else {
                            return (None, false);
                        };
                        let decoded = decode_json_code_point(text, offset, code);
                        let Some(decoded) = decoded else {
                            return (None, false);
                        };
                        out.push(decoded);
                    }
                    _ => return (None, false),
                }
            }
            _ => out.push(character),
        }
    }
    (None, false)
}

/// Reads four hexadecimal digits at the offset.
fn read_json_hex4(text: &str, offset: &mut usize) -> Option<u32> {
    let slice = text.get(*offset..offset.saturating_add(4))?;
    let mut value = 0u32;
    for digit in slice.chars() {
        value = value * 16 + digit.to_digit(16)?;
    }
    *offset += 4;
    Some(value)
}

/// Decodes one `\uXXXX` sequence, joining surrogate pairs when present.
fn decode_json_code_point(text: &str, offset: &mut usize, code: u32) -> Option<char> {
    if (0xD800..0xDC00).contains(&code) {
        if text.get(*offset..*offset + 2) == Some("\\u") {
            *offset += 2;
            let second = read_json_hex4(text, offset)?;
            if (0xDC00..0xE000).contains(&second) {
                let joined = 0x10000 + ((code - 0xD800) << 10) + (second - 0xDC00);
                return char::from_u32(joined);
            }
        }
        return Some(char::REPLACEMENT_CHARACTER);
    }
    if (0xDC00..0xE000).contains(&code) {
        return Some(char::REPLACEMENT_CHARACTER);
    }
    char::from_u32(code)
}

/// Skips a number, `true`, `false`, or `null` at the offset.
fn skip_json_atom(text: &str, offset: &mut usize) -> bool {
    while let Some(byte) = text.as_bytes().get(*offset) {
        if matches!(byte, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
            break;
        }
        *offset += 1;
    }
    false
}

/// Load a sidecar. Returns `None` when absent; fails when untrustworthy.
///
/// With `baseline_body` each paragraph anchor or exact insertion is checked
/// before any probe is sent to a responder. The sidecar and every ancestor
/// component are inspected with `symlink_metadata`, so symlinked parent
/// directories are refused, and the opened handle must report a regular file
/// matching the pre-open Unix device and inode before any bytes are read.
pub fn load_probes(
    path: &Path,
    baseline_body: Option<&str>,
) -> std::result::Result<Option<ProbeSet>, ProbeFileError> {
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |value| value.to_string_lossy().into_owned(),
    );
    if has_symlink_component(path) {
        return Err(ProbeFileError::new(format!("{name}: not a regular file")));
    }
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(ProbeFileError::new(format!("{}: {error}", path.display())));
        }
    };
    if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
        return Err(ProbeFileError::new(format!("{name}: not a regular file")));
    }
    let limit = u64::try_from(MAX_SIDECAR_BYTES).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(ProbeFileError::new(format!(
            "{name}: larger than {MAX_SIDECAR_BYTES} bytes"
        )));
    }
    let text = read_sidecar_text(path, &name)?;
    let mut probes = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut header: Option<(usize, usize, bool)> = None;
    for (index, line) in split_lines(&text).into_iter().enumerate() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let number = index.saturating_add(1);
        let location = format!("{name}:{number}");
        let value: Value = serde_json::from_str(line)
            .map_err(|error| ProbeFileError::new(format!("{location}: invalid JSON ({error})")))?;
        if has_duplicate_json_keys(line) {
            // A later field must not silently replace a control, label or budget.
            return Err(ProbeFileError::new(format!(
                "{location}: duplicate JSON key"
            )));
        }
        if header.is_none() {
            header = Some(parse_header(&value, &location)?);
            continue;
        }
        let probe = probe_from_json(&value, &location)?;
        if !seen.insert(probe.lesson_id.clone()) {
            return Err(ProbeFileError::new(format!(
                "{location}: duplicate lesson_id {}",
                python_repr(&probe.lesson_id)
            )));
        }
        probes.push(probe);
        if probes.len() > MAX_PROBES {
            return Err(ProbeFileError::new(format!(
                "{name}: more than {MAX_PROBES} probes"
            )));
        }
    }
    let Some((samples, max_model_calls, diagnose_dead)) = header else {
        return Err(ProbeFileError::new(format!(
            "{name}: present but contains no opt-in header and probes"
        )));
    };
    if probes.is_empty() {
        return Err(ProbeFileError::new(format!(
            "{name}: present but contains no opt-in header and probes"
        )));
    }
    let set =
        ProbeSet::with_limits(probes, samples, max_model_calls).with_diagnose_dead(diagnose_dead);
    let worst = set.worst_case_calls();
    if worst > set.max_model_calls {
        let count = set.len();
        return Err(ProbeFileError::new(format!(
            "{name}: needs up to {worst} model calls ({count} probes × 3 arms × {samples} samples) but max_model_calls is {max_model_calls}"
        )));
    }
    if let Some(baseline) = baseline_body {
        validate_anchors(&set.probes, baseline, &name)?;
    }
    Ok(Some(set))
}

/// Returns `n_probes * 3 * samples`, or `None` when the product overflows.
pub fn checked_worst_case_calls(n_probes: usize, samples: usize) -> Option<usize> {
    n_probes.checked_mul(3)?.checked_mul(samples)
}

/// Returns the worst-case call count, saturating at `usize::MAX` on overflow.
pub fn worst_case_calls(n_probes: usize, samples: usize) -> usize {
    checked_worst_case_calls(n_probes, samples).unwrap_or(usize::MAX)
}

/// Run-wide settings shared by probe classification.
struct RunConfig<'a> {
    baseline: &'a str,
    candidate: &'a str,
    samples: usize,
    identical: bool,
}

/// Internal per-probe failure categories.
enum ArmError {
    Budget(String),
    Failed(String),
    Internal(String),
}

/// Counts responder calls against the preflighted budget.
struct RunState<'a> {
    responder: &'a mut dyn Responder,
    calls: usize,
    budget: usize,
}

impl RunState<'_> {
    /// Performs one metered responder call.
    fn ask(&mut self, text: &str, prompt: &str) -> std::result::Result<String, ArmError> {
        if self.calls >= self.budget {
            return Err(ArmError::Internal(
                "responder call budget exhausted".to_owned(),
            ));
        }
        self.calls = self
            .calls
            .checked_add(1)
            .ok_or_else(|| ArmError::Internal("responder call counter overflow".to_owned()))?;
        match self.responder.respond(text, prompt) {
            Ok(output) => Ok(output),
            Err(ResponderError::BudgetExhausted(message)) => Err(ArmError::Budget(message)),
            Err(ResponderError::Failed { kind, .. }) => Err(ArmError::Failed(kind)),
        }
    }
}

/// Maps a check error to the reference exception class name.
fn check_error_kind(error: ProbeCheckError) -> String {
    match error {
        ProbeCheckError::Oversized => "ValueError".to_owned(),
        ProbeCheckError::UnparseableChoice => "UnparseableChoice".to_owned(),
    }
}

/// Samples one arm of one probe.
fn sample_arm(
    probe: &LessonProbe,
    text: &str,
    samples: usize,
    state: &mut RunState<'_>,
) -> std::result::Result<(Vec<bool>, String), ArmError> {
    let prompt = probe.prompt();
    let mut results = Vec::with_capacity(samples);
    let mut why = String::new();
    for _ in 0..samples {
        let output = state.ask(text, &prompt)?;
        match probe.check(&output) {
            Ok((passed, detail)) => {
                results.push(passed);
                if !passed {
                    why = detail;
                }
            }
            Err(error) => return Err(ArmError::Failed(check_error_kind(error))),
        }
    }
    Ok((results, why))
}

/// Reports whether samples disagree, failing the A/A stability check.
fn disagrees(samples: &[bool]) -> bool {
    samples.iter().any(|passed| *passed) && samples.iter().any(|passed| !*passed)
}

/// Returns the first sample value, defaulting to `false` when absent.
fn first_passed(samples: Option<&[bool]>) -> bool {
    samples
        .and_then(|values| values.first())
        .copied()
        .unwrap_or(false)
}

/// Classifies one probe after its anchor resolved to a single lesion text.
fn classify_stable(
    probe: &LessonProbe,
    outcome: &mut ProbeOutcome,
    lesion: &str,
    config: &RunConfig<'_>,
    state: &mut RunState<'_>,
) -> std::result::Result<(), ArmError> {
    let (base_samples, why) = sample_arm(probe, config.baseline, config.samples, state)?;
    let base_disagrees = disagrees(&base_samples);
    outcome.samples.baseline = Some(base_samples);
    if base_disagrees {
        outcome.status = String::from("unstable");
        outcome.detail = String::from("baseline A/A samples disagree; probe cannot gate");
        return Ok(());
    }
    let baseline_passed = first_passed(outcome.samples.baseline.as_deref());
    outcome.baseline_passed = Some(baseline_passed);
    if !baseline_passed {
        outcome.status = String::from("broken");
        outcome.detail = format!("baseline fails: {why}");
        return Ok(());
    }
    let (lesion_samples, _) = sample_arm(probe, lesion, config.samples, state)?;
    let lesion_disagrees = disagrees(&lesion_samples);
    outcome.samples.lesion = Some(lesion_samples);
    if lesion_disagrees {
        outcome.status = String::from("unstable");
        outcome.detail = String::from("lesion A/A samples disagree; probe cannot gate");
        return Ok(());
    }
    let lesion_passed = first_passed(outcome.samples.lesion.as_deref());
    outcome.lesion_passed = Some(lesion_passed);
    if lesion_passed {
        outcome.status = String::from("dead");
        outcome.detail = String::from("passes without the lesson");
        return Ok(());
    }
    if config.identical {
        outcome.status = String::from("discriminating");
        outcome.candidate_passed = Some(true);
        outcome.detail = String::from("identical text; baseline reused, candidate not sampled");
        return Ok(());
    }
    let (candidate_samples, candidate_why) =
        sample_arm(probe, config.candidate, config.samples, state)?;
    let passed_count = candidate_samples.iter().filter(|passed| **passed).count();
    outcome.samples.candidate = Some(candidate_samples);
    outcome.status = String::from("discriminating");
    let samples = config.samples;
    if passed_count == samples {
        outcome.candidate_passed = Some(true);
        outcome.detail = String::from("kept");
    } else if passed_count == 0 {
        outcome.candidate_passed = Some(false);
        outcome.detail =
            format!("candidate lost behavior in {samples}/{samples} samples: {candidate_why}");
    } else {
        outcome.detail = format!(
            "candidate passed {passed_count}/{samples} samples; inconclusive, not a regression"
        );
    }
    Ok(())
}

/// Classifies one probe, translating responder and check failures.
fn classify_probe(
    probe: &LessonProbe,
    config: &RunConfig<'_>,
    state: &mut RunState<'_>,
) -> std::result::Result<ProbeOutcome, ProbeRunError> {
    let mut outcome = ProbeOutcome::new(probe.lesson_id.clone());
    outcome.required = probe.required;
    let Some(lesion) = probe.lesion(config.baseline) else {
        outcome.detail = String::from("anchor not unique in baseline");
        return Ok(outcome);
    };
    match classify_stable(probe, &mut outcome, &lesion, config, state) {
        Ok(()) => Ok(outcome),
        Err(ArmError::Budget(message)) => Err(ProbeRunError::BudgetExhausted(message)),
        Err(ArmError::Internal(message)) => Err(ProbeRunError::Internal(message)),
        Err(ArmError::Failed(kind)) => {
            outcome.status = String::from("error");
            outcome.detail = kind;
            Ok(outcome)
        }
    }
}

/// Samples a dead probe's candidate without changing attribution or its verdict.
fn diagnose_dead_candidate(
    probe: &LessonProbe,
    outcome: &mut ProbeOutcome,
    config: &RunConfig<'_>,
    state: &mut RunState<'_>,
) -> std::result::Result<(), ProbeRunError> {
    if outcome.status != "dead" {
        return Ok(());
    }
    if config.identical {
        outcome.candidate_passed = Some(true);
        outcome.diagnostic = String::from("identical text; baseline reused, candidate not sampled");
        return Ok(());
    }
    let (candidate_samples, candidate_why) =
        match sample_arm(probe, config.candidate, config.samples, state) {
            Ok(samples) => samples,
            Err(ArmError::Budget(message)) => {
                return Err(ProbeRunError::BudgetExhausted(message));
            }
            Err(ArmError::Internal(message)) => return Err(ProbeRunError::Internal(message)),
            Err(ArmError::Failed(kind)) => {
                outcome.diagnostic = format!("candidate diagnostic error: {kind}");
                return Ok(());
            }
        };
    let passed_count = candidate_samples.iter().filter(|passed| **passed).count();
    outcome.samples.candidate = Some(candidate_samples);
    let samples = config.samples;
    if passed_count == samples {
        outcome.candidate_passed = Some(true);
        outcome.diagnostic = String::from("candidate kept behavior on dead probe");
    } else if passed_count == 0 {
        outcome.candidate_passed = Some(false);
        outcome.diagnostic = format!(
            "candidate lost behavior in {samples}/{samples} diagnostic samples: {candidate_why}"
        );
    } else {
        outcome.diagnostic =
            format!("candidate passed {passed_count}/{samples} diagnostic samples; inconclusive");
    }
    Ok(())
}

/// Validates probe count, samples, and the call budget before any transmission.
fn validate_run_limits(
    probe_count: usize,
    samples: usize,
    max_model_calls: Option<usize>,
) -> std::result::Result<(), ProbeFileError> {
    if probe_count > MAX_PROBES {
        return Err(ProbeFileError::new(format!(
            "more than {MAX_PROBES} probes"
        )));
    }
    if !(MIN_SAMPLES..=MAX_SAMPLES).contains(&samples) {
        return Err(ProbeFileError::new(format!(
            "samples must be {MIN_SAMPLES}-{MAX_SAMPLES}"
        )));
    }
    let need = worst_case_calls(probe_count, samples);
    if max_model_calls.is_none_or(|budget| need > budget) {
        let budget_text =
            max_model_calls.map_or_else(|| "None".to_owned(), |budget| budget.to_string());
        return Err(ProbeFileError::new(format!(
            "preflight: up to {need} model calls needed, budget {budget_text}"
        )));
    }
    Ok(())
}

/// Run lesion validation over a raw probe slice with optional overrides.
///
/// Every arm is sampled `samples` times with independent calls. Baseline or
/// lesion sample disagreement vetoes the probe as `unstable`. Mixed candidate
/// samples are `inconclusive`, not a regression. The worst-case call count is
/// checked against `max_model_calls` before any call.
pub fn run_probes_with(
    baseline: &str,
    candidate: &str,
    probes: &[LessonProbe],
    responder: &mut dyn Responder,
    samples: Option<usize>,
    max_model_calls: Option<usize>,
) -> std::result::Result<ProbeReport, ProbeRunError> {
    run_probes_with_diagnose_dead(
        baseline,
        candidate,
        probes,
        responder,
        samples,
        max_model_calls,
        None,
    )
}

/// Run lesion validation with an explicit report-only dead-probe diagnostic override.
///
/// When `diagnose_dead` is true, dead probes sample the candidate only after
/// every gate sample. Their lost behaviors never change attribution or verdict.
pub fn run_probes_with_diagnose_dead(
    baseline: &str,
    candidate: &str,
    probes: &[LessonProbe],
    responder: &mut dyn Responder,
    samples: Option<usize>,
    max_model_calls: Option<usize>,
    diagnose_dead: Option<bool>,
) -> std::result::Result<ProbeReport, ProbeRunError> {
    let samples = samples.unwrap_or(MIN_SAMPLES);
    let diagnose_dead = diagnose_dead.unwrap_or(false);
    validate_run_limits(probes.len(), samples, max_model_calls)?;
    let budget = worst_case_calls(probes.len(), samples);
    // Callers can supply a probe set loaded without a baseline. Check the whole
    // exact-removal set before the first responder call, not one probe at a time.
    for probe in probes {
        if probe.prior_body_sha256.is_some() && probe.lesion(baseline).is_none() {
            return Ok(ProbeReport {
                call_budget: budget,
                samples,
                error: Some(format!(
                    "exact removal for {} is ambiguous or stale",
                    python_repr(&probe.lesson_id)
                )),
                ..ProbeReport::default()
            });
        }
    }
    let config = RunConfig {
        baseline,
        candidate,
        samples,
        identical: candidate == baseline,
    };
    let mut state = RunState {
        responder,
        calls: 0,
        budget,
    };
    let mut outcomes = Vec::with_capacity(probes.len());
    for probe in probes {
        outcomes.push(classify_probe(probe, &config, &mut state)?);
    }
    if diagnose_dead {
        for (probe, outcome) in probes.iter().zip(outcomes.iter_mut()) {
            diagnose_dead_candidate(probe, outcome, &config, &mut state)?;
        }
    }
    let responder_calls = state.calls;
    let unguarded = unguarded_lessons(baseline, probes);
    Ok(ProbeReport {
        outcomes,
        responder_calls,
        call_budget: budget,
        samples,
        unguarded,
        error: None,
    })
}

/// Run lesion validation over a loaded probe set using its configured limits.
pub fn run_probes(
    baseline: &str,
    candidate: &str,
    probes: &ProbeSet,
    responder: &mut dyn Responder,
) -> std::result::Result<ProbeReport, ProbeRunError> {
    run_probes_with_diagnose_dead(
        baseline,
        candidate,
        &probes.probes,
        responder,
        Some(probes.samples),
        Some(probes.max_model_calls),
        Some(probes.diagnose_dead),
    )
}

/// Lesson-like paragraphs no probe anchors, using the default preview length.
pub fn unguarded_lessons(body: &str, probes: &[LessonProbe]) -> Vec<String> {
    unguarded_lessons_with_preview(body, probes, DEFAULT_PREVIEW)
}

/// Lesson-like paragraphs no probe anchors, with an explicit preview length.
pub fn unguarded_lessons_with_preview(
    body: &str,
    probes: &[LessonProbe],
    preview: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    let Some(markers) = compiled_regex(&MARKERS_RE, MARKERS_PATTERN) else {
        return out;
    };
    let legacy: Vec<&str> = probes
        .iter()
        .filter(|probe| probe.prior_body_sha256.is_none())
        .map(|probe| probe.anchor.as_str())
        .collect();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for probe in probes {
        if probe.prior_body_sha256.is_some()
            && probe.lesion(body).is_some()
            && let Some(start) = body.find(probe.anchor.as_str())
        {
            spans.push((start, start + probe.anchor.len()));
        }
    }
    let mut offset = 0usize;
    for paragraph in paragraphs(body) {
        // Advance even over ignored paragraphs: identical text can occur elsewhere.
        let Some(relative) = body
            .get(offset..)
            .and_then(|rest| rest.find(paragraph.as_str()))
        else {
            continue;
        };
        let start = offset + relative;
        offset = start + paragraph.len();
        let lines: Vec<&str> = split_lines(paragraph.trim())
            .into_iter()
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect();
        let text = lines
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if text.is_empty() || text.starts_with("```") || !markers.is_match(&text) {
            continue;
        }
        if legacy.iter().any(|anchor| paragraph.contains(anchor))
            || spans
                .iter()
                .any(|(low, high)| *low <= start && offset <= *high)
        {
            continue;
        }
        out.push(truncate_preview(&text, preview));
    }
    out
}

/// Truncates a paragraph preview the way the reference helper slices it.
fn truncate_preview(text: &str, preview: usize) -> String {
    let count = char_count(text);
    if count <= preview {
        return text.to_owned();
    }
    let keep = if preview == 0 {
        count.saturating_sub(1)
    } else {
        preview - 1
    };
    let mut out: String = text.chars().take(keep).collect();
    out.push('…');
    out
}

/// Offline deterministic stand-in returning the two best-matching skill paragraphs.
pub fn extractive_responder(skill_text: &str, scenario: &str) -> String {
    extractive_responder_with_k(skill_text, scenario, 2)
}

/// Offline deterministic stand-in returning the `k` paragraphs sharing the most
/// words with the scenario; ties are broken by position.
pub fn extractive_responder_with_k(skill_text: &str, scenario: &str, k: usize) -> String {
    let Some(pattern) = compiled_regex(&WORD_RE, WORD_PATTERN) else {
        return String::new();
    };
    let scenario_lower = casefold(scenario);
    let want: HashSet<String> = pattern
        .find_iter(&scenario_lower)
        .map(|found| found.as_str().to_owned())
        .filter(|word| !STOP_WORDS.contains(&word.as_str()))
        .collect();
    let mut scored: Vec<(usize, usize, String)> = Vec::new();
    for (index, paragraph) in paragraphs(skill_text).into_iter().enumerate() {
        let lower = casefold(&paragraph);
        let matches: HashSet<String> = pattern
            .find_iter(&lower)
            .map(|found| found.as_str().to_owned())
            .collect();
        let score = matches
            .iter()
            .filter(|word| want.contains(word.as_str()))
            .count();
        if score > 0 {
            scored.push((score, index, paragraph));
        }
    }
    scored.sort_by_key(|(score, index, _)| (std::cmp::Reverse(*score), *index));
    scored
        .into_iter()
        .take(k)
        .map(|(_, _, paragraph)| paragraph)
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Returns the sidecar path stored next to a skill file.
pub fn sidecar_for(skill_path: &Path) -> PathBuf {
    skill_path.parent().map_or_else(
        || PathBuf::from(SIDECAR_NAME),
        |parent| parent.join(SIDECAR_NAME),
    )
}

/// Gate a candidate against lesson probes.
///
/// Returns `Ok(None)` when no sidecar probes are present. Budget exhaustion
/// aborts the run instead of producing a partial verdict.
pub fn gate(
    probes: Option<&ProbeSet>,
    baseline: &str,
    candidate: &str,
    responder: &mut dyn Responder,
) -> std::result::Result<Option<(ConstraintResult, ProbeReport)>, ProbeRunError> {
    let Some(probes) = probes else {
        return Ok(None);
    };
    let report = run_probes(baseline, candidate, probes, responder)?;
    let message = gate_message(&report);
    let details = gate_details(&report);
    let result = ConstraintResult {
        passed: report.passed(),
        constraint_name: "lesson_probes",
        message,
        details,
    };
    Ok(Some((result, report)))
}

/// Builds the gate constraint message for a probe report.
fn gate_message(report: &ProbeReport) -> String {
    if report.passed() {
        return format!("Lesson probes OK: {}", report.summary());
    }
    let verdict = report.verdict();
    if verdict == "regression" {
        let regressions = report.regressions();
        let ids: Vec<&str> = regressions
            .iter()
            .map(|outcome| outcome.lesson_id.as_str())
            .collect();
        return format!("Lost behavior guarded by lesson(s): {}", ids.join(", "));
    }
    if verdict == "inconclusive" && !report.uncovered_required().is_empty() {
        return format!("Required lesson coverage missing: {}", report.summary());
    }
    if verdict == "inconclusive" {
        return format!(
            "Lesson probes inconclusive (unstable behavior, not a regression): {}",
            report.summary()
        );
    }
    format!(
        "Lesson probes cannot vouch for candidate: {}",
        report.summary()
    )
}

/// Builds the gate constraint details, or `None` when there are no outcomes.
fn gate_details(report: &ProbeReport) -> Option<String> {
    if report.outcomes.is_empty() {
        return None;
    }
    let lines: Vec<String> = report
        .outcomes
        .iter()
        .map(|outcome| {
            let diagnostic = if outcome.diagnostic.is_empty() {
                String::new()
            } else {
                format!(" [{}]", outcome.diagnostic)
            };
            format!(
                "{}: {} — {}{}",
                outcome.lesson_id, outcome.status, outcome.detail, diagnostic
            )
        })
        .collect();
    Some(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        LessonProbe, ProbeOutcome, ProbeReport, ProbeSet, ResponderError, gate, parse_header,
    };

    fn header_with_version(version: &Value) -> Value {
        json!({
            "lesson_probes": {
                "version": version,
                "samples": 2,
                "max_model_calls": 6
            }
        })
    }

    fn test_probe(lesson_id: &str, anchor: &str, scenario: &str) -> LessonProbe {
        LessonProbe {
            lesson_id: lesson_id.to_owned(),
            anchor: anchor.to_owned(),
            scenario: scenario.to_owned(),
            must_include: vec!["kept".to_owned()],
            must_not_include: Vec::new(),
            must_include_any: Vec::new(),
            choices: Vec::new(),
            expect: None,
            prior_body_sha256: None,
            required: false,
        }
    }

    #[test]
    fn header_requires_an_exact_integer_version() {
        for version in [json!(true), json!(1.0), json!("1"), json!(2)] {
            assert!(parse_header(&header_with_version(&version), "SKILL.probes.jsonl:1").is_err());
        }
        assert_eq!(
            parse_header(&header_with_version(&json!(1)), "SKILL.probes.jsonl:1").ok(),
            Some((2, 6, false))
        );
    }

    #[test]
    fn gate_reports_error_before_concurrent_regression() {
        let baseline = "alpha rule\n\nbeta rule";
        let candidate = "replacement alpha\n\nreplacement beta";
        let probes = ProbeSet::with_limits(
            vec![
                test_probe("regresses", "alpha rule", "regression scenario"),
                test_probe("errors", "beta rule", "error scenario"),
            ],
            2,
            12,
        );
        let mut responder = |text: &str, prompt: &str| -> Result<String, ResponderError> {
            if prompt == "error scenario" {
                return Err(ResponderError::failed("ValueError"));
            }
            let output = if text == baseline { "kept" } else { "other" };
            Ok(output.to_owned())
        };
        let Some((result, report)) = gate(Some(&probes), baseline, candidate, &mut responder)
            .ok()
            .flatten()
        else {
            panic!("lesson probe gate failed");
        };

        assert!(!result.passed);
        assert_eq!(report.verdict(), "error");
        assert_eq!(report.regressions().len(), 1);
        assert!(
            result
                .message
                .contains("Lesson probes cannot vouch for candidate:")
        );
        assert!(result.message.contains("verdict error"));
        assert!(result.message.contains("1 regression"));
        assert!(
            !result
                .message
                .contains("Lost behavior guarded by lesson(s)")
        );
    }

    #[test]
    fn summary_counts_lost_behaviors_as_report_only() {
        let mut first = ProbeOutcome::new("lost-a");
        first.status = "dead".to_owned();
        first.candidate_passed = Some(false);
        let mut second = ProbeOutcome::new("lost-b");
        second.status = "dead".to_owned();
        second.candidate_passed = Some(false);
        let report = ProbeReport {
            outcomes: vec![first, second],
            ..ProbeReport::default()
        };

        let summary = report.summary();
        assert!(summary.contains("2 lost behavior(s) on dead probe(s) [report only]"));
        assert!(!summary.contains("lost-a"));
        assert!(!summary.contains("lost-b"));
    }
}
