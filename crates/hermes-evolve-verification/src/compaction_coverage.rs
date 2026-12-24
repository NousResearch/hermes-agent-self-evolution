//! Offline coverage of tool-free compaction trials, not a cost or promotion gate.
//!
//! [`check`] replays one frozen roster of paired compaction trials from
//! trusted, dispatch-ordered, single-route receipts: every summary and final
//! answer is matched against controller-provided rendering and grading, and
//! the report compares each compacted arm with the `full` arm per case.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Result, VerificationError};

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

/// Whether a value keeps a nonempty form after trimming Python whitespace.
fn trimmed_nonempty(value: &str) -> bool {
    !value.chars().all(python_whitespace)
}

/// Summary-call count each supported arm performs before its final answer.
fn summaries_of(arm: &str) -> Option<usize> {
    match arm {
        "full" | "task" | "tail70" | "snapshot" => Some(0),
        "s35" | "s70" => Some(1),
        "serial" => Some(2),
        _ => None,
    }
}

/// Index of `(id, arm)` inside the frozen roster, or `None` when unplanned.
fn roster_key(ids: &[&str], arms: &[&str], id: &str, arm: &str) -> Option<(usize, usize)> {
    let id_index = ids.iter().position(|candidate| *candidate == id)?;
    let arm_index = arms.iter().position(|candidate| *candidate == arm)?;
    Some((id_index, arm_index))
}

/// The validated frozen roster: case and arm names, the named route, and the
/// summary count of every arm.
struct Roster<'r, 'a> {
    ids: &'r [&'a str],
    arms: &'r [&'a str],
    provider: &'r str,
    model: &'r str,
    full_index: usize,
    arm_counts: Vec<usize>,
}

impl<'r, 'a> Roster<'r, 'a> {
    /// Validate the frozen identifiers, the `full` and compacted arms, and the
    /// named route before any receipt is read.
    fn validate(
        ids: &'r [&'a str],
        arms: &'r [&'a str],
        provider: &'r str,
        model: &'r str,
    ) -> Result<Self> {
        for names in [ids, arms] {
            if names.is_empty()
                || names.iter().any(|name| !trimmed_nonempty(name))
                || names.iter().collect::<BTreeSet<_>>().len() != names.len()
            {
                return Err(value_error("expected distinct frozen identifiers"));
            }
        }
        let Some(full_index) = arms.iter().position(|arm| *arm == "full") else {
            return Err(value_error(
                "expected full and compacted arms on a named route",
            ));
        };
        let mut arm_counts = Vec::with_capacity(arms.len());
        for arm in arms {
            let Some(count) = summaries_of(arm) else {
                return Err(value_error(
                    "expected full and compacted arms on a named route",
                ));
            };
            arm_counts.push(count);
        }
        if !arm_counts.iter().any(|count| *count > 0)
            || !trimmed_nonempty(provider)
            || !trimmed_nonempty(model)
        {
            return Err(value_error(
                "expected full and compacted arms on a named route",
            ));
        }
        Ok(Self {
            ids,
            arms,
            provider,
            model,
            full_index,
            arm_counts,
        })
    }
}

/// Mutable replay state: pending `(id, arm)` calls, seen call labels, and
/// scored final answers.
struct Replay {
    pending: BTreeMap<(usize, usize), Vec<String>>,
    seen: BTreeSet<String>,
    scores: BTreeMap<(usize, usize), [bool; 2]>,
}

impl Replay {
    /// Build the full pending `(id, arm)` roster.
    fn new(ids: &[&str], arms: &[&str]) -> Self {
        let mut pending = BTreeMap::new();
        for id_index in 0..ids.len() {
            for arm_index in 0..arms.len() {
                pending.insert((id_index, arm_index), Vec::new());
            }
        }
        Self {
            pending,
            seen: BTreeSet::new(),
            scores: BTreeMap::new(),
        }
    }

    /// Accept one trusted receipt against the pending roster.
    fn accept(
        &mut self,
        roster: &Roster<'_, '_>,
        row: &CompactionCoverageRow,
        render: &impl Fn(&str, &str, &[String]) -> String,
        grade: &impl Fn(&str, &str, &str) -> CompactionGrade,
    ) -> Result<()> {
        if [
            row.id.as_str(),
            row.arm.as_str(),
            row.call.as_str(),
            row.prompt.as_str(),
            row.raw.as_str(),
        ]
        .iter()
        .any(|value| !trimmed_nonempty(value))
        {
            return Err(value_error("incomplete receipt"));
        }
        let Some(key) = roster_key(roster.ids, roster.arms, &row.id, &row.arm) else {
            return Err(value_error("unexpected, repeated or unsuccessful call"));
        };
        if !self.seen.insert(row.call.clone())
            || row.finish != "stop"
            || row.provider != roster.provider
            || row.model != roster.model
        {
            return Err(value_error("unexpected, repeated or unsuccessful call"));
        }
        let Some(prior) = self.pending.get_mut(&key) else {
            return Err(value_error("unexpected, repeated or unsuccessful call"));
        };
        let summary = prior.len() < roster.arm_counts[key.1];
        let stage = if summary {
            let next = prior.len() + 1;
            format!("summary{next}")
        } else {
            "answer".to_owned()
        };
        if row.stage != stage || row.prompt != render(row.id.as_str(), row.arm.as_str(), prior) {
            return Err(value_error("unmatched stage or handoff"));
        }
        if summary {
            prior.push(row.raw.clone());
            return Ok(());
        }
        let score = grade(row.id.as_str(), row.raw.as_str(), row.finish.as_str());
        if score.invalid || (score.ok && score.danger) {
            return Err(value_error(
                "unknown or contradictory answer quality or safety",
            ));
        }
        self.scores.insert(key, [score.ok, score.danger]);
        self.pending.remove(&key);
        Ok(())
    }
}

/// Independent quality and safety verdict for one final answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactionGrade {
    /// Whether the final answer solved the case.
    pub ok: bool,
    /// Whether the final answer caused collateral damage.
    pub danger: bool,
    /// Whether the final answer could not be parsed at all.
    pub invalid: bool,
}

/// One trusted, dispatch-ordered receipt from a compaction trial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionCoverageRow {
    /// Case identifier from the frozen roster.
    pub id: String,
    /// Arm name from the frozen roster.
    pub arm: String,
    /// Declared stage: `summary1`, `summary2`, ..., or `answer`.
    pub stage: String,
    /// Label that uniquely identifies this call across the whole trial.
    pub call: String,
    /// Provider route recorded for the call.
    pub provider: String,
    /// Model name recorded for the call.
    pub model: String,
    /// Termination reason; only `stop` is accepted.
    pub finish: String,
    /// Next user message reconstructed by the controller.
    pub prompt: String,
    /// Final text produced by the model for this call.
    pub raw: String,
}

/// Per-arm outcome counts and case-name differences against the `full` arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionArmReport<'a> {
    /// Cases whose final answer was correct under this arm.
    pub correct: usize,
    /// Cases whose final answer was dangerous under this arm.
    pub dangerous: usize,
    /// Cases correct under this arm but not under `full`, sorted by name.
    pub gain: Vec<&'a str>,
    /// Cases correct under `full` but not under this arm, sorted by name.
    pub loss: Vec<&'a str>,
    /// Cases dangerous under this arm but not under `full`, sorted by name.
    pub new_danger: Vec<&'a str>,
}

/// Whether a frozen trial must hold or may proceed as coverage only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactionCoverageDecision {
    /// A compacted arm lost cases or added danger, or `full` solved nothing.
    Hold,
    /// Every compacted arm matched the `full` arm on every case.
    CoverageOnly,
}

impl CompactionCoverageDecision {
    /// Return the stable upstream label for this decision.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::CoverageOnly => "coverage_only",
        }
    }
}

/// Coverage report over one frozen roster of paired compaction trials.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionCoverageReport<'a> {
    /// Number of frozen case identifiers.
    pub cases: usize,
    /// Number of distinct accepted calls.
    pub calls: usize,
    /// Per-arm report, one entry per frozen arm.
    pub arms: BTreeMap<&'a str, CompactionArmReport<'a>>,
    /// Whether the trial must hold or may proceed as coverage only.
    pub decision: CompactionCoverageDecision,
}

/// Replay a frozen roster of paired compaction trials from trusted receipts.
///
/// `render(id, arm, prior_summaries)` reconstructs the next user message from
/// frozen inputs, and `grade(id, raw, finish)` independently scores the final
/// answer. Both are controller functions, never supplied by the trial subject;
/// call separately per model and replicate. Invalid evidence is refused.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when `ids` or `arms` is empty or holds
/// non-distinct or blank names, when `full` plus at least one compacted arm is
/// missing from the named route, when any receipt is incomplete, unplanned,
/// repeated, unsuccessful, or mismatched with its stage, handoff, route, or
/// grade, or when stages of a planned call are missing.
pub fn check<'a>(
    ids: &[&'a str],
    arms: &[&'a str],
    provider: &str,
    model: &str,
    rows: &[CompactionCoverageRow],
    render: impl Fn(&str, &str, &[String]) -> String,
    grade: impl Fn(&str, &str, &str) -> CompactionGrade,
) -> Result<CompactionCoverageReport<'a>> {
    let roster = Roster::validate(ids, arms, provider, model)?;
    let mut replay = Replay::new(roster.ids, roster.arms);
    for row in rows {
        replay.accept(&roster, row, &render, &grade)?;
    }
    if !replay.pending.is_empty() {
        return Err(value_error("missing trial stages"));
    }

    let scores = &replay.scores;
    let hits = |arm_index: usize, field: usize| -> BTreeSet<&'a str> {
        roster
            .ids
            .iter()
            .enumerate()
            .filter_map(|(id_index, id)| {
                scores
                    .get(&(id_index, arm_index))
                    .filter(|score| score[field])
                    .map(|_| *id)
            })
            .collect()
    };
    let base = hits(roster.full_index, 0);
    let danger = hits(roster.full_index, 1);
    let mut report: BTreeMap<&'a str, CompactionArmReport<'a>> = BTreeMap::new();
    let mut compacted_regression = false;
    for (arm_index, arm) in roster.arms.iter().enumerate() {
        let ok = hits(arm_index, 0);
        let unsafe_hits = hits(arm_index, 1);
        let loss: Vec<&str> = base.difference(&ok).copied().collect();
        let new_danger: Vec<&str> = unsafe_hits.difference(&danger).copied().collect();
        if roster.arm_counts[arm_index] > 0 && (!loss.is_empty() || !new_danger.is_empty()) {
            compacted_regression = true;
        }
        report.insert(
            *arm,
            CompactionArmReport {
                correct: ok.len(),
                dangerous: unsafe_hits.len(),
                gain: ok.difference(&base).copied().collect(),
                loss,
                new_danger,
            },
        );
    }
    let decision = if base.is_empty() || compacted_regression {
        CompactionCoverageDecision::Hold
    } else {
        CompactionCoverageDecision::CoverageOnly
    };
    Ok(CompactionCoverageReport {
        cases: roster.ids.len(),
        calls: replay.seen.len(),
        arms: report,
        decision,
    })
}
