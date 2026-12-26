//! Constraint-checked proposal search over one target text.
//!
//! [`run_gepa`] is a pure-Rust bounded GEPA-style local search with a
//! train-feedback warm start and best-mean selection. It is not bit-identical
//! to external `gepa.optimize` with Pareto selection. Live execution uses an
//! injected [`crate::cli::LiveBackend`] trait rather than external
//! `dspy`/LiteLLM.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;

use hermes_evolve_core::pyrand::PyRandom;
use hermes_evolve_text::constraints::code_span_retention;
use serde::{Deserialize, Serialize};

use crate::contract::{DecisionExample, Suite, Target, complete_scenarios};
use crate::error::{Result, TargetsError};
use crate::fsutil;
use crate::policy::{LlmMessage, LlmRequest, Lm, Policy, tokens};
use crate::util::{is_py_whitespace, py_format_fixed, py_mean, python_repr, trim_py};

/// Component name of the editable target text.
pub const COMPONENT: &str = "target_text";

/// Default reflection output-token budget.
pub const DEFAULT_REFLECTION_MAX_TOKENS: i64 = 4000;

/// Default minibatch size used when reserving search budget.
pub const DEFAULT_MINIBATCH: usize = 4;

/// Calls reserved for two minibatches plus one full validation pass.
///
/// With merge disabled, one search iteration may score two minibatches and then
/// a full validation split. The CLI checks this floor before setting up models.
pub fn iteration_reserve(n_train: usize, n_val: usize, minibatch: usize) -> usize {
    minibatch
        .min(n_train)
        .saturating_mul(2)
        .saturating_add(n_val)
}

/// Template used to request a revised target text from a backend.
pub const LM_TEMPLATE: &str = "You are revising the {kind} text for the option \"{label}\" that an AI agent sees when choosing among: {labels}.\n\nCurrent text:\n<text>\n{current}\n</text>\n\nRecent decisions with feedback:\n{feedback}\n\nRevise the text so the agent picks \"{label}\" exactly when it should. Keep every protected phrase, command and code span. Revise, don't rewrite. At most {limit} characters.\n{issues}Return only the revised text between <text> and </text>.";

/// Compute the effective character ceiling for a candidate target text.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn candidate_limit(target: &Target) -> i64 {
    let baseline_chars = i64::try_from(target.text.chars().count()).unwrap_or(i64::MAX);
    let growth_limit = (baseline_chars as f64 * (1.0 + target.max_growth)) as i64;
    target.max_chars.min(growth_limit)
}

/// Constraint violations for a candidate target text; empty means valid.
pub fn target_problems(text: &str, suite: &Suite) -> Vec<String> {
    let target = &suite.target;
    let mut found = Vec::new();
    if trim_py(text).is_empty() {
        found.push("text is empty".to_owned());
    }
    let limit = candidate_limit(target);
    let length = i64::try_from(text.chars().count()).unwrap_or(i64::MAX);
    if length > limit {
        found.push(format!("{length} chars exceeds limit {limit}"));
    }
    for pattern in &target.protected {
        if !text.contains(pattern.as_str()) {
            found.push(format!("lost protected content /{pattern}/"));
        }
    }
    let (retention, lost) = code_span_retention(text, &target.text);
    if retention < 1.0 {
        let reported: Vec<&str> = lost.iter().take(5).map(String::as_str).collect();
        found.push(format!("dropped code spans: {}", reported.join("; ")));
    }
    found
}

/// Exact-match scores and predictions for one arm on one split.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scored {
    /// Per-example scores in `[0, 1]`.
    pub scores: Vec<f64>,
    /// Per-example chosen labels.
    pub predictions: Vec<String>,
}

impl Scored {
    /// Return the arithmetic mean, or zero for an empty score list.
    pub fn mean(&self) -> f64 {
        if self.scores.is_empty() {
            0.0
        } else {
            py_mean(&self.scores)
        }
    }
}

/// Score one candidate text by exact label match under a policy.
pub fn score_text(
    policy: &dyn Policy,
    suite: &Suite,
    text: &str,
    examples: &[DecisionExample],
) -> Result<Scored> {
    let cards = suite.cards_with(text);
    let mut predictions = Vec::with_capacity(examples.len());
    for example in examples {
        predictions.push(policy.decide(&cards, &example.request)?);
    }
    let scores = predictions
        .iter()
        .zip(examples)
        .map(|(prediction, example)| {
            if prediction == &example.gold {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    Ok(Scored {
        scores,
        predictions,
    })
}

/// One evaluated example with its prediction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trajectory {
    /// Evaluated example.
    pub example: DecisionExample,
    /// Predicted label.
    pub pred: String,
}

/// One adapter evaluation result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvaluationBatch {
    /// Predicted labels.
    pub outputs: Vec<String>,
    /// Exact-match scores.
    pub scores: Vec<f64>,
    /// Per-example traces when capture was requested.
    #[serde(default)]
    pub trajectories: Option<Vec<Trajectory>>,
}

/// One row of reflective feedback for a proposal request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackRow {
    /// Request text.
    #[serde(rename = "Inputs")]
    pub inputs: String,
    /// Model prediction.
    #[serde(rename = "Generated Outputs")]
    pub generated_outputs: String,
    /// Feedback category and detail.
    #[serde(rename = "Feedback")]
    pub feedback: String,
}

/// Text proposer used by the search adapter.
pub trait Proposer {
    /// Propose a new text from the current text and reflective rows.
    fn propose(&mut self, current: &str, rows: &[FeedbackRow], suite: &Suite) -> Result<String>;

    /// Return the number of proposals rejected by constraints.
    fn rejected(&self) -> usize {
        0
    }
}

/// Constraint-checked adapter connecting a search loop to a policy and proposer.
pub struct TargetAdapter<'a> {
    suite: &'a Suite,
    policy: &'a dyn Policy,
    proposer: &'a mut dyn Proposer,
    limit: usize,
    calls: usize,
    failure: Option<String>,
}

impl<'a> TargetAdapter<'a> {
    /// Create an adapter with a hard metric-call budget.
    pub fn new(
        suite: &'a Suite,
        policy: &'a dyn Policy,
        proposer: &'a mut dyn Proposer,
        limit: usize,
    ) -> Self {
        Self {
            suite,
            policy,
            proposer,
            limit,
            calls: 0,
            failure: None,
        }
    }

    /// Return the number of scored decisions charged so far.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Return the stored policy failure message, if any.
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// Score one candidate against a batch, refusing any budget overrun.
    pub fn evaluate(
        &mut self,
        batch: &[DecisionExample],
        candidate: &BTreeMap<String, String>,
        capture_traces: bool,
    ) -> Result<EvaluationBatch> {
        if self.calls.saturating_add(batch.len()) > self.limit {
            return Err(TargetsError::Contract(
                "GEPA batch exceeds remaining search metric budget".to_owned(),
            ));
        }
        self.calls += batch.len();
        if let Some(message) = &self.failure {
            return Err(TargetsError::Policy(message.clone()));
        }
        let text = candidate
            .get(COMPONENT)
            .ok_or_else(|| TargetsError::Contract("missing target_text component".to_owned()))?;
        let scored = match score_text(self.policy, self.suite, text, batch) {
            Ok(scored) => scored,
            Err(error) => {
                let stored = match &error {
                    TargetsError::Policy(message) => Some(message.clone()),
                    _ => None,
                };
                if let Some(message) = stored {
                    self.failure = Some(message);
                }
                return Err(error);
            }
        };
        let trajectories = if capture_traces {
            Some(
                batch
                    .iter()
                    .cloned()
                    .zip(scored.predictions.iter().cloned())
                    .map(|(example, pred)| Trajectory { example, pred })
                    .collect(),
            )
        } else {
            None
        };
        Ok(EvaluationBatch {
            outputs: scored.predictions,
            scores: scored.scores,
            trajectories,
        })
    }

    /// Turn an evaluation batch into reflective feedback rows per component.
    pub fn make_reflective_dataset(
        &self,
        _candidate: &BTreeMap<String, String>,
        eval_batch: &EvaluationBatch,
        components_to_update: &[String],
    ) -> BTreeMap<String, Vec<FeedbackRow>> {
        let label = &self.suite.target.label;
        let mut rows = Vec::new();
        if let Some(trajectories) = &eval_batch.trajectories {
            for (trajectory, score) in trajectories.iter().zip(&eval_batch.scores) {
                let example = &trajectory.example;
                let pred = &trajectory.pred;
                let feedback = if *score >= 1.0 {
                    "correct".to_owned()
                } else if example.gold.as_str() == label.as_str() {
                    format!("missed: should have chosen {label}, chose {pred}")
                } else if pred.as_str() == label.as_str() {
                    format!(
                        "false positive: chose {label}, correct was {}",
                        example.gold
                    )
                } else {
                    format!(
                        "wrong between other options: chose {pred}, correct was {}",
                        example.gold
                    )
                };
                rows.push(FeedbackRow {
                    inputs: example.request.clone(),
                    generated_outputs: pred.clone(),
                    feedback,
                });
            }
        }
        let mut result = BTreeMap::new();
        for component in components_to_update {
            result.insert(component.clone(), rows.clone());
        }
        result
    }

    /// Ask the proposer for new component texts, failing closed on error.
    pub fn propose_new_texts(
        &mut self,
        candidate: &BTreeMap<String, String>,
        reflective_dataset: &BTreeMap<String, Vec<FeedbackRow>>,
        components_to_update: &[String],
    ) -> Result<BTreeMap<String, String>> {
        if let Some(message) = &self.failure {
            return Err(TargetsError::Policy(message.clone()));
        }
        let mut proposed = BTreeMap::new();
        for component in components_to_update {
            let Some(current) = candidate.get(component) else {
                self.failure = Some("KeyError".to_owned());
                return Err(TargetsError::Policy("KeyError".to_owned()));
            };
            let rows = reflective_dataset
                .get(component)
                .cloned()
                .unwrap_or_default();
            let suite = self.suite;
            let outcome = self.proposer.propose(current, &rows, suite);
            match outcome {
                Ok(text) => {
                    proposed.insert(component.clone(), text);
                }
                Err(error) => {
                    let mapped = match error {
                        TargetsError::Policy(message) => TargetsError::Policy(message),
                        other => TargetsError::Policy(other.kind_name().to_owned()),
                    };
                    if let TargetsError::Policy(message) = &mapped {
                        self.failure = Some(message.clone());
                    }
                    return Err(mapped);
                }
            }
        }
        Ok(proposed)
    }
}

/// Append-only iteration log kept out of the CLI's JSON output.
pub struct FileLogger {
    path: Option<PathBuf>,
}

impl FileLogger {
    /// Create a logger writing to `path` when present.
    pub fn new(path: Option<PathBuf>) -> Self {
        Self { path }
    }

    /// Append one line to the log file, if configured.
    ///
    /// The file is opened with `O_NOFOLLOW` on Unix and verified to be a
    /// regular file, so a path swapped for a symbolic link between the
    /// component check and the append is refused.
    pub fn log(&self, message: &str) -> Result<()> {
        if let Some(path) = &self.path {
            let mut handle = fsutil::open_append(path)?;
            writeln!(handle, "{message}")?;
        }
        Ok(())
    }
}

/// Find a trailing `Covers: ...` block at or after `min_start` and return its match start and content.
fn find_covers_tail(text: &str, min_start: usize) -> Option<(usize, &str)> {
    const PREFIX: &str = "Covers: ";
    let mut from = min_start;
    while from < text.len() {
        let relative = text[from..].find(PREFIX)?;
        let prefix_start = from + relative;
        let content_start = prefix_start + PREFIX.len();
        let rest = &text[content_start..];
        if let Some(dot_offset) = rest.find('.') {
            let dot = content_start + dot_offset;
            let after = dot + 1;
            let anchored = after == text.len()
                || (after + 1 == text.len() && text.as_bytes().get(after) == Some(&b'\n'));
            if anchored {
                let mut start = prefix_start;
                while start > min_start {
                    let Some(character) = text[min_start..start].chars().next_back() else {
                        break;
                    };
                    if is_py_whitespace(character) {
                        start -= character.len_utf8();
                    } else {
                        break;
                    }
                }
                return Some((start, &text[content_start..dot]));
            }
        }
        from = prefix_start + 1;
    }
    None
}

/// Offline proposer editing the target vocabulary from train feedback only.
#[derive(Clone, Debug)]
pub struct TermFeedbackProposer {
    /// Maximum number of new terms appended in one proposal.
    pub max_terms: usize,
    /// Minimum number of distinct missed requests that must mention a term.
    pub min_support: usize,
    /// Count of proposals rejected by constraints.
    pub rejected: usize,
    missed_seen: Vec<(String, BTreeSet<String>)>,
}

impl Default for TermFeedbackProposer {
    fn default() -> Self {
        Self::new(4, 2)
    }
}

impl TermFeedbackProposer {
    /// Create a term-feedback proposer.
    pub fn new(max_terms: usize, min_support: usize) -> Self {
        Self {
            max_terms,
            min_support,
            rejected: 0,
            missed_seen: Vec::new(),
        }
    }

    /// Propose a constrained revision, keeping the current text on failure.
    pub fn call(&mut self, current: &str, rows: &[FeedbackRow], suite: &Suite) -> String {
        let have: BTreeSet<String> = tokens(current).into_iter().collect();
        let mut harmful: BTreeMap<String, usize> = BTreeMap::new();
        for row in rows {
            if row.feedback.starts_with("missed") {
                let seen: BTreeSet<String> = tokens(&row.inputs).into_iter().collect();
                if let Some(position) = self
                    .missed_seen
                    .iter()
                    .position(|(inputs, _)| inputs == &row.inputs)
                {
                    self.missed_seen[position].1 = seen;
                } else {
                    self.missed_seen.push((row.inputs.clone(), seen));
                }
            } else if row.feedback.starts_with("false positive") {
                let seen: BTreeSet<String> = tokens(&row.inputs).into_iter().collect();
                for token in seen {
                    if have.contains(&token) {
                        *harmful.entry(token).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut missed_tokens: Vec<String> = Vec::new();
        let mut missed_counts: Vec<usize> = Vec::new();
        let mut missed_index: BTreeMap<String, usize> = BTreeMap::new();
        for (_, seen) in &self.missed_seen {
            for token in seen {
                if have.contains(token) {
                    continue;
                }
                if let Some(&slot) = missed_index.get(token) {
                    missed_counts[slot] += 1;
                } else {
                    let slot = missed_tokens.len();
                    missed_index.insert(token.clone(), slot);
                    missed_tokens.push(token.clone());
                    missed_counts.push(1);
                }
            }
        }
        let mut order: Vec<usize> = (0..missed_tokens.len()).collect();
        order.sort_by(|&left, &right| {
            missed_counts[right]
                .cmp(&missed_counts[left])
                .then_with(|| missed_tokens[left].cmp(&missed_tokens[right]))
        });

        let min_start = if current.starts_with(&suite.target.text) {
            suite.target.text.len()
        } else {
            0
        };
        let cover = find_covers_tail(current, min_start);
        let mut added: Vec<String> = match cover {
            Some((_, content)) => content
                .split(',')
                .map(|word| trim_py(word).to_owned())
                .filter(|word| !word.is_empty() && !harmful.contains_key(word))
                .collect(),
            None => Vec::new(),
        };
        let fresh: Vec<String> = order
            .into_iter()
            .filter(|&slot| {
                missed_counts[slot] >= self.min_support && !added.contains(&missed_tokens[slot])
            })
            .map(|slot| missed_tokens[slot].clone())
            .collect();

        let base = cover.map_or(current, |(start, _)| &current[..start]);
        let build = |terms: &[String]| -> String {
            let mut proposal = base.to_owned();
            if !terms.is_empty() {
                proposal.push_str(" Covers: ");
                proposal.push_str(&terms.join(", "));
                proposal.push('.');
            }
            proposal
        };
        // An oversized term must not displace every shorter term ranked after it.
        let mut accepted = 0_usize;
        for term in fresh {
            if accepted >= self.max_terms {
                break;
            }
            added.push(term);
            let trial = build(&added);
            if target_problems(&trial, suite).is_empty() {
                accepted += 1;
            } else {
                added.pop();
            }
        }
        let mut proposal = build(&added);
        while !added.is_empty() && !target_problems(&proposal, suite).is_empty() {
            added.pop();
            proposal = build(&added);
        }
        if !target_problems(&proposal, suite).is_empty() {
            self.rejected += 1;
            return current.to_owned();
        }
        proposal
    }
}

impl Proposer for TermFeedbackProposer {
    fn propose(&mut self, current: &str, rows: &[FeedbackRow], suite: &Suite) -> Result<String> {
        Ok(self.call(current, rows, suite))
    }

    fn rejected(&self) -> usize {
        self.rejected
    }
}

/// Build the reflection prompt from the shared template.
fn reflection_prompt(
    kind: &str,
    label: &str,
    labels: &str,
    current: &str,
    feedback: &str,
    limit: i64,
    issues: &str,
) -> String {
    format!(
        "You are revising the {kind} text for the option \"{label}\" that an AI agent sees when choosing among: {labels}.\n\nCurrent text:\n<text>\n{current}\n</text>\n\nRecent decisions with feedback:\n{feedback}\n\nRevise the text so the agent picks \"{label}\" exactly when it should. Keep every protected phrase, command and code span. Revise, don't rewrite. At most {limit} characters.\n{issues}Return only the revised text between <text> and </text>."
    )
}

/// Opening delimiter of the proposal block in reflection exchanges.
const TEXT_OPEN: &str = "<text>";
/// Closing delimiter of the proposal block in reflection exchanges.
const TEXT_CLOSE: &str = "</text>";

/// Reports whether `text` contains a reflection-prompt delimiter marker.
fn contains_text_markers(text: &str) -> bool {
    text.contains(TEXT_OPEN) || text.contains(TEXT_CLOSE)
}

/// Extract the first `<text>...</text>` block, rejecting marker smuggling.
///
/// The content between the first opening and first closing delimiter must
/// not contain any further marker: a model reply that embeds the delimiters
/// cannot name its proposal unambiguously, so it is treated as a failed
/// proposal, reported as a constraint violation, and retried.
fn extract_tagged_text(source: &str) -> Option<String> {
    let open = source.find(TEXT_OPEN)?;
    let rest = &source[open + TEXT_OPEN.len()..];
    let close = rest.find(TEXT_CLOSE)?;
    let content = &rest[..close];
    if contains_text_markers(content) {
        return None;
    }
    Some(trim_py(content).to_owned())
}

/// Live proposer asking a reflection backend for one constrained revision.
pub struct LMProposer {
    lm: Box<dyn Lm>,
    max_attempts: usize,
    max_tokens: i64,
    /// Count of proposals that fell back to the parent text.
    pub rejected: usize,
}

impl LMProposer {
    /// Default generation cap per proposal request.
    pub const DEFAULT_MAX_TOKENS: i64 = DEFAULT_REFLECTION_MAX_TOKENS;

    /// Create a proposer with two attempts and the default token budget.
    pub fn new(lm: Box<dyn Lm>) -> Result<Self> {
        Self::with_options(lm, 2, Self::DEFAULT_MAX_TOKENS)
    }

    /// Create a proposer with explicit attempt and token budgets.
    pub fn with_options(lm: Box<dyn Lm>, max_attempts: i64, max_tokens: i64) -> Result<Self> {
        if max_tokens < 1 {
            return Err(TargetsError::Contract(
                "reflection max_tokens must be a positive integer".to_owned(),
            ));
        }
        let attempts = usize::try_from(max_attempts.max(1)).unwrap_or(usize::MAX);
        Ok(Self {
            lm,
            max_attempts: attempts,
            max_tokens,
            rejected: 0,
        })
    }

    /// Return the generation cap requested per proposal.
    pub fn max_tokens(&self) -> i64 {
        self.max_tokens
    }

    /// Return the number of attempts allowed per proposal.
    pub fn max_attempts(&self) -> usize {
        self.max_attempts
    }

    /// Ask the backend for a revision, retrying once with named violations.
    ///
    /// A current text that contains the prompt delimiters themselves is
    /// refused before any request is sent: embedding it between `<text>` and
    /// `</text>` would let the trailing content break out of the quoted
    /// region and masquerade as instructions, so the proposal fails closed
    /// and the parent text is kept.
    pub fn call(&mut self, current: &str, rows: &[FeedbackRow], suite: &Suite) -> Result<String> {
        if contains_text_markers(current) {
            self.rejected += 1;
            return Ok(current.to_owned());
        }
        let target = &suite.target;
        let limit = candidate_limit(target);
        let feedback = rows
            .iter()
            .take(12)
            .map(|row| {
                format!(
                    "- request: {} -> {}",
                    python_repr(&row.inputs),
                    row.feedback
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let labels = suite.labels().join(", ");
        let kind = target.kind.replace('_', " ");
        let mut issues = String::new();
        for _ in 0..self.max_attempts {
            let prompt = reflection_prompt(
                &kind,
                &target.label,
                &labels,
                current,
                &feedback,
                limit,
                &issues,
            );
            let request = LlmRequest {
                model: self.lm.model().to_owned(),
                system: None,
                messages: vec![LlmMessage::user(prompt)],
                temperature: Some(1.0),
                max_tokens: Some(self.max_tokens),
            };
            let response = self.lm.complete(&request)?;
            let output = response.text.as_deref().unwrap_or("");
            let proposal = extract_tagged_text(output).unwrap_or_default();
            let proposal = trim_py(&proposal).to_owned();
            let problems = target_problems(&proposal, suite);
            if problems.is_empty() {
                return Ok(proposal);
            }
            issues = format!(
                "Your previous attempt was rejected because: {}.\n",
                problems.join("; ")
            );
        }
        self.rejected += 1;
        Ok(current.to_owned())
    }
}

impl Proposer for LMProposer {
    fn propose(&mut self, current: &str, rows: &[FeedbackRow], suite: &Suite) -> Result<String> {
        self.call(current, rows, suite)
    }

    fn rejected(&self) -> usize {
        self.rejected
    }
}

fn score_sum(scores: &[f64]) -> f64 {
    scores
        .iter()
        .copied()
        .fold(0.0, |total, score| total + score)
}

fn complete_count(val: &[DecisionExample], scores: &[f64]) -> Option<usize> {
    complete_scenarios(val, scores)
        .ok()
        .map(|done| done.values().filter(|value| **value).count())
}

fn select_complete_rows(
    candidate_texts: &[String],
    val_subscores: &[BTreeMap<usize, f64>],
    best_idx: usize,
    val: &[DecisionExample],
    rivals: &[Vec<f64>],
) -> (usize, Vec<usize>) {
    let expected: BTreeSet<usize> = (0..val.len()).collect();
    if val_subscores.len() != candidate_texts.len()
        || val_subscores
            .iter()
            .any(|scores| scores.keys().copied().collect::<BTreeSet<_>>() != expected)
    {
        return (best_idx, Vec::new());
    }
    let mut rows = Vec::with_capacity(val_subscores.len());
    for scores in val_subscores {
        let mut row = Vec::with_capacity(val.len());
        for index in 0..val.len() {
            let Some(score) = scores.get(&index) else {
                return (best_idx, Vec::new());
            };
            row.push(*score);
        }
        rows.push(row);
    }
    let mut complete = Vec::with_capacity(rows.len());
    for scores in &rows {
        let Some(count) = complete_count(val, scores) else {
            return (best_idx, Vec::new());
        };
        complete.push(count);
    }
    let keys: Vec<(f64, usize)> = rows
        .iter()
        .zip(&complete)
        .map(|(scores, count)| (score_sum(scores), *count))
        .collect();
    let Some(&(baseline_total, baseline_complete)) = keys.first() else {
        return (best_idx, complete);
    };
    let baseline_tokens: Vec<&str> = if let Some(text) = candidate_texts.first() {
        text.split(is_py_whitespace)
            .filter(|token| !token.is_empty())
            .collect()
    } else {
        Vec::new()
    };
    let mut eligible: Vec<usize> = keys
        .iter()
        .enumerate()
        .filter_map(|(index, &(total, count))| {
            let edited = candidate_texts.get(index).is_some_and(|text| {
                text.split(is_py_whitespace)
                    .filter(|token| !token.is_empty())
                    .collect::<Vec<_>>()
                    != baseline_tokens
            });
            (total > baseline_total && count > baseline_complete && edited).then_some(index)
        })
        .collect();
    let mut bars = Vec::with_capacity(rivals.len());
    for rival in rivals {
        let Some(count) = complete_count(val, rival) else {
            return (best_idx, complete);
        };
        bars.push((score_sum(rival), count));
    }
    let narrowed: Vec<usize> = eligible
        .iter()
        .copied()
        .filter(|index| {
            keys.get(*index).is_some_and(|(total, count)| {
                bars.iter()
                    .all(|(bar_total, bar_complete)| total > bar_total && count > bar_complete)
            })
        })
        .collect();
    if !narrowed.is_empty() {
        eligible = narrowed;
    }
    if eligible.contains(&best_idx) {
        return (best_idx, complete);
    }
    let mut selected = best_idx;
    let mut selected_key: Option<&(f64, usize)> = None;
    for index in eligible {
        let Some(key) = keys.get(index) else {
            continue;
        };
        let better = match selected_key {
            None => true,
            Some((total, count)) => {
                key.0 > *total || (key.0.total_cmp(total).is_eq() && key.1 > *count)
            }
        };
        if better {
            selected = index;
            selected_key = Some(key);
        }
    }
    (selected, complete)
}

/// Pick a candidate using only the validation rows search already scored.
pub fn select_complete(result: &SearchResult, val: &[DecisionExample]) -> (usize, Vec<usize>) {
    let best_idx = result
        .gepa_best_idx
        .or(result.selected_idx)
        .unwrap_or_default();
    select_complete_rows(
        &result.candidate_texts,
        &result.val_subscores,
        best_idx,
        val,
        &[],
    )
}

/// Pick a candidate that also beats each rival's validation scores.
pub fn select_complete_against(
    result: &SearchResult,
    val: &[DecisionExample],
    rivals: &[Vec<f64>],
) -> (usize, Vec<usize>) {
    let best_idx = result
        .gepa_best_idx
        .or(result.selected_idx)
        .unwrap_or_default();
    select_complete_rows(
        &result.candidate_texts,
        &result.val_subscores,
        best_idx,
        val,
        rivals,
    )
}

/// Options for one deterministic search run.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchOptions {
    /// Hard cap on scored decisions.
    pub max_metric_calls: usize,
    /// Seed for minibatch sampling.
    pub seed: i64,
    /// Optional directory for iteration logs.
    pub run_dir: Option<PathBuf>,
    /// Maximum minibatch size.
    pub minibatch: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            max_metric_calls: 0,
            seed: 0,
            run_dir: None,
            minibatch: DEFAULT_MINIBATCH,
        }
    }
}

impl SearchOptions {
    /// Create options with the default minibatch size and no run directory.
    pub fn new(max_metric_calls: usize, seed: i64) -> Self {
        Self {
            max_metric_calls,
            seed,
            run_dir: None,
            minibatch: DEFAULT_MINIBATCH,
        }
    }
}

/// Outcome of one search run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    /// Text of the best candidate found.
    pub best_text: String,
    /// Number of candidates evaluated on validation.
    pub num_candidates: usize,
    /// Validation means for each candidate in discovery order.
    pub val_scores: Vec<f64>,
    /// Decisions charged during search.
    pub metric_calls: usize,
    /// Configured decision budget.
    pub metric_limit: usize,
    /// Count of proposer rejections reported by the proposer.
    pub proposer_rejections: usize,
    /// Complete-scenario counts for each candidate when variants are declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_complete: Option<Vec<usize>>,
    /// Search's own best candidate index when variants are declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gepa_best_idx: Option<usize>,
    /// Candidate index selected after complete-scenario checks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_idx: Option<usize>,
    /// Raw validation scores for each candidate, keyed by validation row.
    #[serde(skip)]
    pub val_subscores: Vec<BTreeMap<usize, f64>>,
    /// Candidate text in discovery order.
    #[serde(skip)]
    pub candidate_texts: Vec<String>,
}

struct Candidate {
    text: String,
    val_mean: f64,
    val_scores: Vec<f64>,
}

fn candidate_map(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert(COMPONENT.to_owned(), text.to_owned());
    map
}

fn best_candidate(candidates: &[Candidate]) -> usize {
    let mut best_index = 0_usize;
    let mut best_mean = candidates
        .first()
        .map_or(f64::NEG_INFINITY, |candidate| candidate.val_mean);
    for (index, candidate) in candidates.iter().enumerate().skip(1) {
        if candidate.val_mean > best_mean {
            best_mean = candidate.val_mean;
            best_index = index;
        }
    }
    best_index
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn random_sample_indices(
    rng: &mut PyRandom,
    population: usize,
    count: usize,
) -> Result<Vec<usize>> {
    if count > population {
        return Err(TargetsError::Contract(format!(
            "Sample larger than population or is negative: {count} > {population}"
        )));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut result = Vec::with_capacity(count);
    let mut setsize = 21_usize;
    if count > 5 {
        let needed = count.saturating_mul(3);
        let mut factor = 1_usize;
        while factor < needed {
            factor = factor.saturating_mul(4);
        }
        setsize = setsize.saturating_add(factor);
    }
    if population <= setsize {
        let mut pool: Vec<usize> = (0..population).collect();
        for offset in 0..count {
            let remaining = population - offset;
            let bound = u64::try_from(remaining)
                .map_err(|_| TargetsError::Contract("invalid sample bound".to_owned()))?;
            let draw = rng
                .randbelow(bound)
                .map_err(|error| TargetsError::Contract(error.to_string()))?;
            let index = usize::try_from(draw)
                .map_err(|_| TargetsError::Contract("invalid sample index".to_owned()))?;
            result.push(pool[index]);
            let last = population - offset - 1;
            pool[index] = pool[last];
        }
    } else {
        let bound = u64::try_from(population)
            .map_err(|_| TargetsError::Contract("invalid sample bound".to_owned()))?;
        let mut selected: BTreeSet<usize> = BTreeSet::new();
        while result.len() < count {
            let draw = rng
                .randbelow(bound)
                .map_err(|error| TargetsError::Contract(error.to_string()))?;
            let index = usize::try_from(draw)
                .map_err(|_| TargetsError::Contract("invalid sample index".to_owned()))?;
            if selected.insert(index) {
                result.push(index);
            }
        }
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn run_search_iterations(
    adapter: &mut TargetAdapter<'_>,
    candidates: &mut Vec<Candidate>,
    train: &[DecisionExample],
    val: &[DecisionExample],
    options: &SearchOptions,
    batch_size: usize,
    logger: &FileLogger,
    rng: &mut PyRandom,
) -> Result<()> {
    let mut iteration = 0_usize;
    loop {
        if adapter.failure().is_some() || batch_size == 0 {
            break;
        }
        let reserved = adapter.calls().saturating_add(iteration_reserve(
            train.len(),
            val.len(),
            options.minibatch,
        ));
        if reserved > options.max_metric_calls {
            break;
        }
        let selected_index = best_candidate(candidates);
        let parent_text = candidates[selected_index].text.clone();
        let parent_val_mean = candidates[selected_index].val_mean;
        let indices = random_sample_indices(rng, train.len(), batch_size)?;
        let batch: Vec<DecisionExample> = indices
            .iter()
            .filter_map(|&index| train.get(index).cloned())
            .collect();
        let parent_map = candidate_map(&parent_text);
        let parent_eval = adapter.evaluate(&batch, &parent_map, true)?;
        let parent_batch_mean = py_mean(&parent_eval.scores);
        iteration += 1;
        if parent_eval.scores.iter().all(|score| *score >= 1.0) {
            logger.log(&format!(
                "iteration {iteration}: candidate {selected_index} perfect on minibatch"
            ))?;
        } else {
            let components = vec![COMPONENT.to_owned()];
            let reflective =
                adapter.make_reflective_dataset(&parent_map, &parent_eval, &components);
            let proposed = adapter.propose_new_texts(&parent_map, &reflective, &components)?;
            let child_text = proposed
                .get(COMPONENT)
                .cloned()
                .unwrap_or_else(|| parent_text.clone());
            if child_text == parent_text {
                logger.log(&format!("iteration {iteration}: proposal unchanged"))?;
            } else {
                let child_map = candidate_map(&child_text);
                let child_eval = adapter.evaluate(&batch, &child_map, false)?;
                let child_batch_mean = py_mean(&child_eval.scores);
                if child_batch_mean > parent_batch_mean {
                    let val_outcome = adapter.evaluate(val, &child_map, false)?;
                    let child_val_mean = py_mean(&val_outcome.scores);
                    logger.log(&format!(
                        "iteration {iteration}: candidate {selected_index} -> new candidate val={} (parent {})",
                        py_format_fixed(child_val_mean, 4),
                        py_format_fixed(parent_val_mean, 4)
                    ))?;
                    candidates.push(Candidate {
                        text: child_text,
                        val_mean: child_val_mean,
                        val_scores: val_outcome.scores,
                    });
                } else {
                    logger.log(&format!(
                        "iteration {iteration}: proposal rejected minibatch={} <= {}",
                        py_format_fixed(child_batch_mean, 4),
                        py_format_fixed(parent_batch_mean, 4)
                    ))?;
                }
            }
        }
        if adapter.calls() >= options.max_metric_calls {
            break;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn warm_start_candidates(
    adapter: &mut TargetAdapter<'_>,
    suite: &Suite,
    train: &[DecisionExample],
    val: &[DecisionExample],
    options: &SearchOptions,
    baseline_map: &BTreeMap<String, String>,
    logger: &FileLogger,
    candidates: &mut Vec<Candidate>,
) -> Result<()> {
    // The warm start is a Rust-port addition: the reference delegates the
    // first candidate evaluation to the external optimizer. It runs only
    // when one full train pass and one full validation pass still fit in the
    // remaining budget; a tighter budget keeps every call for the seeded
    // search loop instead of spending it on an unfinishable warm start.
    if train.is_empty() {
        return Ok(());
    }
    let needed = adapter
        .calls()
        .saturating_add(train.len())
        .saturating_add(val.len());
    if needed > options.max_metric_calls {
        return Ok(());
    }
    let train_eval = adapter.evaluate(train, baseline_map, true)?;
    let components = vec![COMPONENT.to_owned()];
    let reflective = adapter.make_reflective_dataset(baseline_map, &train_eval, &components);
    let first = adapter.propose_new_texts(baseline_map, &reflective, &components)?;
    let first_text = first
        .get(COMPONENT)
        .cloned()
        .unwrap_or_else(|| suite.target.text.clone());
    if first_text == suite.target.text {
        logger.log("warm-start proposal unchanged")?;
        return Ok(());
    }
    let first_map = candidate_map(&first_text);
    let second = adapter.propose_new_texts(&first_map, &reflective, &components)?;
    let refined = second.get(COMPONENT).cloned().unwrap_or(first_text);
    if refined == suite.target.text {
        return Ok(());
    }
    let refined_map = candidate_map(&refined);
    let refined_eval = adapter.evaluate(val, &refined_map, false)?;
    let refined_mean = py_mean(&refined_eval.scores);
    logger.log(&format!(
        "warm-start candidate val={}",
        py_format_fixed(refined_mean, 4)
    ))?;
    candidates.push(Candidate {
        text: refined,
        val_mean: refined_mean,
        val_scores: refined_eval.scores,
    });
    Ok(())
}

/// Search for a constrained target text within a hard metric-call budget.
///
/// This routine is a pure-Rust bounded GEPA-style local search with a
/// train-feedback warm start and best-mean selection. It is not bit-identical
/// to external `gepa.optimize`, which uses Pareto selection. Live execution
/// uses an injected [`crate::cli::LiveBackend`] trait rather than external
/// `dspy`/LiteLLM.
pub fn run_gepa(
    suite: &Suite,
    policy: &dyn Policy,
    proposer: &mut dyn Proposer,
    train: &[DecisionExample],
    val: &[DecisionExample],
    options: &SearchOptions,
) -> Result<SearchResult> {
    if let Some(run_dir) = &options.run_dir {
        fsutil::ensure_no_symlink_components(run_dir)?;
        std::fs::create_dir_all(run_dir)?;
    }
    if options.max_metric_calls < val.len() {
        return Err(TargetsError::Contract(format!(
            "search needs at least {} calls for baseline validation",
            val.len()
        )));
    }
    let log_path = options
        .run_dir
        .as_ref()
        .map(|directory| directory.join("gepa.log"));
    let logger = FileLogger::new(log_path);
    let batch_size = options.minibatch.min(train.len());
    logger.log(&format!(
        "start max_metric_calls={} seed={} train={} val={} batch_size={}",
        options.max_metric_calls,
        options.seed,
        train.len(),
        val.len(),
        batch_size
    ))?;
    let (candidate_texts, val_scores, val_subscores, best_index, metric_calls) = {
        let mut adapter =
            TargetAdapter::new(suite, policy, &mut *proposer, options.max_metric_calls);
        let mut candidates: Vec<Candidate> = Vec::new();
        let baseline_map = candidate_map(&suite.target.text);
        let baseline_eval = adapter.evaluate(val, &baseline_map, false)?;
        let baseline_mean = py_mean(&baseline_eval.scores);
        candidates.push(Candidate {
            text: suite.target.text.clone(),
            val_mean: baseline_mean,
            val_scores: baseline_eval.scores,
        });
        warm_start_candidates(
            &mut adapter,
            suite,
            train,
            val,
            options,
            &baseline_map,
            &logger,
            &mut candidates,
        )?;
        let mut rng = PyRandom::from_seed_i64(options.seed);
        run_search_iterations(
            &mut adapter,
            &mut candidates,
            train,
            val,
            options,
            batch_size,
            &logger,
            &mut rng,
        )?;
        let best_index = best_candidate(&candidates);
        let candidate_texts: Vec<String> = candidates
            .iter()
            .map(|candidate| candidate.text.clone())
            .collect();
        let val_scores: Vec<f64> = candidates
            .iter()
            .map(|candidate| candidate.val_mean)
            .collect();
        let val_subscores: Vec<BTreeMap<usize, f64>> = candidates
            .iter()
            .map(|candidate| candidate.val_scores.iter().copied().enumerate().collect())
            .collect();
        (
            candidate_texts,
            val_scores,
            val_subscores,
            best_index,
            adapter.calls(),
        )
    };
    let mut selected_idx = best_index;
    let mut val_complete = None;
    if suite.required_variants.is_some() {
        let (chosen, complete) =
            select_complete_rows(&candidate_texts, &val_subscores, best_index, val, &[]);
        selected_idx = chosen;
        val_complete = Some(complete);
    }
    let best_text = candidate_texts
        .get(selected_idx)
        .map_or_else(|| suite.target.text.clone(), Clone::clone);
    let num_candidates = val_scores.len();
    let proposer_rejections = proposer.rejected();
    let required_variants = suite.required_variants.is_some();
    Ok(SearchResult {
        best_text,
        num_candidates,
        val_scores,
        metric_calls,
        metric_limit: options.max_metric_calls,
        proposer_rejections,
        val_complete,
        gepa_best_idx: required_variants.then_some(best_index),
        selected_idx: required_variants.then_some(selected_idx),
        val_subscores,
        candidate_texts,
    })
}
