//! Routing metrics, paired catalog comparison, and regression gates.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_stats::continuation::{mcnemar_exact, wilson as stats_wilson};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::catalog::{SkillCatalog, validate_candidate};
use crate::dataset::{RoutingDataset, RoutingExample, check_integrity};
use crate::error::{Result, RoutingError};
use crate::selectors::{Decision, LexicalSelector, Selector};
use crate::util::{
    next_toward_positive_infinity, python_dict_lists_repr, python_repr, ratio, round_places,
    usize_to_f64,
};

/// Default margin grid used by dev-split calibration.
pub const DEFAULT_MARGINS: &[f64] = &[0.0, 0.05, 0.1, 0.2, 0.3];

/// Reports whether one decision is correct for one example.
pub fn is_correct(example: &RoutingExample, decision: &Decision) -> bool {
    if decision.unknown.is_some() {
        return false;
    }
    match &example.expected {
        None => decision.abstained && decision.selected.is_none(),
        Some(expected) => decision.selected.as_deref() == Some(expected.as_str()),
    }
}

/// Wilson score interval for `k` successes out of `n` trials at 95% (z = 1.96).
pub fn wilson(k: u64, n: u64) -> (f64, f64) {
    wilson_with_z(k, n, 1.96)
}

/// Wilson score interval with an explicit z-score.
pub fn wilson_with_z(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let (low, high) = stats_wilson(k, n, z);
    (round_places(low, 4), round_places(high, 4))
}

/// Per-kind accuracy summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KindMetrics {
    /// Accuracy within this kind.
    pub accuracy: f64,
    /// Number of examples of this kind.
    pub n: usize,
}

/// Aggregate routing metrics for one catalog and decision list.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutingMetrics {
    /// Total number of examples.
    pub n: usize,
    /// Overall accuracy.
    pub accuracy: f64,
    /// Wilson 95% interval for overall accuracy.
    pub accuracy_ci95: (f64, f64),
    /// Accuracy on examples with an expected skill.
    pub positive_accuracy: f64,
    /// Share of no-skill examples correctly left unloaded.
    pub abstention_recall: f64,
    /// Share of all abstentions that were correct.
    pub abstention_precision: f64,
    /// Share of no-skill examples that loaded a skill.
    pub false_load_rate: f64,
    /// Share of labelled examples where the selector abstained.
    pub missed_rate: f64,
    /// Share of hard negatives routed to their decoy.
    pub decoy_capture_rate: f64,
    /// Share of labelled examples routed to the wrong sibling.
    pub family_confusion_rate: f64,
    /// Share of hallucinated or unparseable outputs.
    pub unknown_rate: f64,
    /// Approximate token cost of the shared catalog listing.
    pub catalog_tokens: usize,
    /// Accuracy per expected skill.
    pub per_skill: BTreeMap<String, f64>,
    /// Accuracy and count per example kind.
    pub per_kind: BTreeMap<String, KindMetrics>,
    /// Most frequent wrong `(expected, outcome, count)` triples.
    pub top_confusions: Vec<(String, String, usize)>,
    /// Correct hit count per expected skill.
    pub skill_hits: BTreeMap<String, usize>,
    /// Number of no-skill examples correctly abstained.
    pub abstention_hits: usize,
    /// Number of no-skill examples that loaded a skill.
    pub false_loads: usize,
    /// Number of decisions with an unknown output.
    pub unknowns: usize,
}

impl RoutingMetrics {
    /// Renders the metrics as a JSON object.
    pub fn as_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Runs a selector over every example, honoring recorded prediction replay.
pub fn run(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    selector: &dyn Selector,
) -> Result<Vec<Decision>> {
    if let Some(batch) = selector.replay_batch(&dataset.examples, catalog) {
        return batch;
    }
    Ok(dataset
        .examples
        .iter()
        .map(|example| selector.select(&example.query, catalog))
        .collect())
}

/// Rounds a count ratio to four decimals, returning zero for an empty total.
fn rounded_rate(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        round_places(ratio(part, total), 4)
    }
}

/// Mutable accumulator behind [`score`].
#[derive(Default)]
struct ScoreState {
    n: usize,
    correct_count: usize,
    pos_correct: usize,
    pos_total: usize,
    neg_total: usize,
    abst_total: usize,
    abst_no_skill: usize,
    abstention_hits: usize,
    false_loads: usize,
    missed: usize,
    hard_total: usize,
    decoy_captured: usize,
    family_wrong: usize,
    unknowns: usize,
    per_skill: BTreeMap<String, [usize; 2]>,
    per_kind: BTreeMap<String, [usize; 2]>,
    confusion_order: Vec<(String, String)>,
    confusion_counts: BTreeMap<(String, String), usize>,
}

impl ScoreState {
    /// Records one example and decision.
    fn observe(&mut self, example: &RoutingExample, decision: &Decision, catalog: &SkillCatalog) {
        let correct = is_correct(example, decision);
        self.n += 1;
        if correct {
            self.correct_count += 1;
        }
        if decision.unknown.is_some() {
            self.unknowns += 1;
        }
        if decision.abstained {
            self.abst_total += 1;
            if example.expected.is_none() {
                self.abst_no_skill += 1;
            }
        }
        let kind = self.per_kind.entry(example.kind.clone()).or_insert([0, 0]);
        kind[1] += 1;
        if correct {
            kind[0] += 1;
        }
        if let Some(expected) = &example.expected {
            self.observe_expected(decision, expected, correct, catalog);
        } else {
            self.neg_total += 1;
            if correct {
                self.abstention_hits += 1;
            }
            if decision
                .selected
                .as_deref()
                .is_some_and(|name| !name.is_empty())
            {
                self.false_loads += 1;
            }
        }
        if example.kind == "hard_negative" {
            self.hard_total += 1;
            if decision.selected == example.decoy {
                self.decoy_captured += 1;
            }
        }
        if !correct {
            self.observe_confusion(example, decision);
        }
    }

    /// Records the positive-label side of an example.
    fn observe_expected(
        &mut self,
        decision: &Decision,
        expected: &str,
        correct: bool,
        catalog: &SkillCatalog,
    ) {
        self.pos_total += 1;
        if correct {
            self.pos_correct += 1;
        } else if let Some(selected) = decision.selected.as_deref().filter(|name| !name.is_empty())
            && catalog.family_of(selected) == catalog.family_of(expected)
        {
            self.family_wrong += 1;
        }
        let skill = self.per_skill.entry(expected.to_owned()).or_insert([0, 0]);
        skill[1] += 1;
        if correct {
            skill[0] += 1;
        }
        if decision.abstained {
            self.missed += 1;
        }
    }

    /// Records one wrong `(expected, outcome)` confusion pair.
    fn observe_confusion(&mut self, example: &RoutingExample, decision: &Decision) {
        let expected = example
            .expected
            .as_deref()
            .filter(|name| !name.is_empty())
            .unwrap_or("NONE")
            .to_owned();
        let key = (expected, decision.outcome_label());
        if !self.confusion_counts.contains_key(&key) {
            self.confusion_order.push(key.clone());
        }
        *self.confusion_counts.entry(key).or_insert(0) += 1;
    }

    /// Converts the accumulated counts into final metrics.
    fn finish(self, catalog: &SkillCatalog) -> RoutingMetrics {
        let mut confusions: Vec<((String, String), usize)> = self
            .confusion_order
            .into_iter()
            .filter_map(|key| self.confusion_counts.get(&key).map(|count| (key, *count)))
            .collect();
        confusions.sort_by_key(|left| std::cmp::Reverse(left.1));
        let top_confusions = confusions
            .into_iter()
            .take(10)
            .map(|((expected, outcome), count)| (expected, outcome, count))
            .collect();
        let mut per_skill_rates = BTreeMap::new();
        let mut skill_hits = BTreeMap::new();
        for (skill, [hits, total]) in self.per_skill {
            per_skill_rates.insert(skill.clone(), rounded_rate(hits, total));
            skill_hits.insert(skill, hits);
        }
        let per_kind = self
            .per_kind
            .into_iter()
            .map(|(kind, [hits, total])| {
                (
                    kind,
                    KindMetrics {
                        accuracy: rounded_rate(hits, total),
                        n: total,
                    },
                )
            })
            .collect();
        let k = u64::try_from(self.correct_count).unwrap_or(u64::MAX);
        let operations = u64::try_from(self.n).unwrap_or(u64::MAX);
        RoutingMetrics {
            n: self.n,
            accuracy: rounded_rate(self.correct_count, self.n),
            accuracy_ci95: wilson(k, operations),
            positive_accuracy: rounded_rate(self.pos_correct, self.pos_total),
            abstention_recall: rounded_rate(self.abstention_hits, self.neg_total),
            abstention_precision: rounded_rate(self.abst_no_skill, self.abst_total),
            false_load_rate: rounded_rate(self.false_loads, self.neg_total),
            missed_rate: rounded_rate(self.missed, self.pos_total),
            decoy_capture_rate: rounded_rate(self.decoy_captured, self.hard_total),
            family_confusion_rate: rounded_rate(self.family_wrong, self.pos_total),
            unknown_rate: rounded_rate(self.unknowns, self.n),
            catalog_tokens: catalog.token_cost(),
            per_skill: per_skill_rates,
            per_kind,
            top_confusions,
            skill_hits,
            abstention_hits: self.abstention_hits,
            false_loads: self.false_loads,
            unknowns: self.unknowns,
        }
    }
}

/// Computes routing metrics for a decision list matching the dataset order.
pub fn score(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    decisions: &[Decision],
) -> Result<RoutingMetrics> {
    let examples = &dataset.examples;
    if decisions.len() != examples.len() {
        return Err(RoutingError::Value("incomplete predictions".to_owned()));
    }
    let mut state = ScoreState::default();
    for (example, decision) in examples.iter().zip(decisions) {
        state.observe(example, decision, catalog);
    }
    Ok(state.finish(catalog))
}

/// Evaluates a selector on a dataset.
pub fn evaluate(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    selector: &dyn Selector,
) -> Result<RoutingMetrics> {
    let decisions = run(dataset, catalog, selector)?;
    score(dataset, catalog, &decisions)
}

/// Calibration row used to select threshold and margin on dev data.
#[derive(Clone, Copy, Debug)]
struct CalibrationRow {
    top: f64,
    gap: f64,
    correct: bool,
    negative: bool,
}

/// Calibrates a lexical selector on the dev split with default fields.
pub fn calibrate_lexical_default(
    dev: &RoutingDataset,
    catalog: &SkillCatalog,
) -> Result<LexicalSelector> {
    calibrate_lexical(dev, catalog, &["name", "description"])
}

/// Calibrates a lexical selector on the dev split with the given fields.
pub fn calibrate_lexical(
    dev: &RoutingDataset,
    catalog: &SkillCatalog,
    fields: &[&str],
) -> Result<LexicalSelector> {
    calibrate_lexical_with(dev, catalog, fields, None, DEFAULT_MARGINS)
}

/// Calibrates a lexical selector with explicit threshold and margin grids.
pub fn calibrate_lexical_with(
    dev: &RoutingDataset,
    catalog: &SkillCatalog,
    fields: &[&str],
    thresholds: Option<&[f64]>,
    margins: &[f64],
) -> Result<LexicalSelector> {
    if dev.examples.is_empty() || dev.examples.iter().any(|example| example.split != "dev") {
        return Err(RoutingError::Value(
            "calibration requires a nonempty dev split only".to_owned(),
        ));
    }
    let mut selector = LexicalSelector::new(fields);
    let negatives = dev
        .examples
        .iter()
        .filter(|example| example.expected.is_none())
        .count();
    let positives = dev.examples.len() - negatives;
    let rows = calibration_rows(dev, catalog, &selector);
    let ordered = calibration_grid(&rows, thresholds, margins)?;
    apply_calibration(
        &mut selector,
        &rows,
        &ordered,
        margins,
        positives,
        negatives,
    );
    Ok(selector)
}

/// Computes score, gap, correctness, and label polarity for dev examples.
fn calibration_rows(
    dev: &RoutingDataset,
    catalog: &SkillCatalog,
    selector: &LexicalSelector,
) -> Vec<CalibrationRow> {
    let mut rows = Vec::new();
    for example in &dev.examples {
        let ranked = selector.scores(&example.query, catalog);
        let Some((name, top)) = ranked.first() else {
            continue;
        };
        if *top <= 0.0 {
            continue;
        }
        let second = ranked.get(1).map_or(0.0, |(_, score)| *score);
        rows.push(CalibrationRow {
            top: *top,
            gap: (*top - second) / *top,
            correct: example.expected.as_deref() == Some(name.as_str()),
            negative: example.expected.is_none(),
        });
    }
    rows.sort_by(|left, right| {
        right
            .top
            .total_cmp(&left.top)
            .then_with(|| right.gap.total_cmp(&left.gap))
            .then_with(|| right.correct.cmp(&left.correct))
            .then_with(|| right.negative.cmp(&left.negative))
    });
    rows
}

/// Normalizes, verifies finiteness, and sorts a calibration grid descending.
fn calibration_grid(
    rows: &[CalibrationRow],
    thresholds: Option<&[f64]>,
    margins: &[f64],
) -> Result<Vec<f64>> {
    let mut grid: Vec<f64> = if let Some(values) = thresholds {
        values.to_vec()
    } else {
        let mut generated = vec![0.0];
        generated.extend(rows.iter().map(|row| row.top));
        if let Some(first) = rows.first() {
            generated.push(next_toward_positive_infinity(first.top));
        }
        generated
    };
    let finite = |values: &[f64]| values.iter().all(|value| value.is_finite());
    if grid.is_empty() || margins.is_empty() || !finite(&grid) || !finite(margins) {
        return Err(RoutingError::Value(
            "calibration grids must be nonempty and finite".to_owned(),
        ));
    }
    for value in &mut grid {
        *value += 0.0;
    }
    grid.sort_by(|left, right| right.total_cmp(left));
    grid.dedup_by(|left, right| left.total_cmp(right) == Ordering::Equal);
    Ok(grid)
}

/// Applies every margin grid to the sorted rows and picks the best key.
fn apply_calibration(
    selector: &mut LexicalSelector,
    rows: &[CalibrationRow],
    ordered: &[f64],
    margins: &[f64],
    positives: usize,
    negatives: usize,
) {
    let positive_count = i128::try_from(positives).unwrap_or(i128::MAX);
    let negative_count = i128::try_from(negatives).unwrap_or(i128::MAX);
    let both = positives > 0 && negatives > 0;
    let mut best: Option<(i128, i128, f64, f64)> = None;
    for &margin in margins {
        let mut index = 0usize;
        let mut hits = 0i128;
        let mut abstained = negative_count;
        for &threshold in ordered {
            while index < rows.len() && rows[index].top >= threshold {
                let row = rows[index];
                index += 1;
                if row.gap >= margin {
                    if row.correct {
                        hits += 1;
                    }
                    if row.negative {
                        abstained -= 1;
                    }
                }
            }
            let total = hits + abstained;
            let balanced = if both {
                hits * negative_count + abstained * positive_count
            } else {
                total
            };
            let key = (balanced, total, -threshold, -margin);
            if best
                .as_ref()
                .is_none_or(|current| calibration_key_greater(&key, current))
            {
                best = Some(key);
                selector.threshold = threshold;
                selector.margin = margin;
            }
        }
    }
}

/// Compares calibration keys lexicographically like Python tuples.
fn calibration_key_greater(
    candidate: &(i128, i128, f64, f64),
    best: &(i128, i128, f64, f64),
) -> bool {
    if candidate.0 != best.0 {
        return candidate.0 > best.0;
    }
    if candidate.1 != best.1 {
        return candidate.1 > best.1;
    }
    match candidate.2.partial_cmp(&best.2) {
        Some(Ordering::Greater) => return true,
        Some(Ordering::Less) => return false,
        _ => {}
    }
    matches!(candidate.3.partial_cmp(&best.3), Some(Ordering::Greater))
}

/// Exact two-sided McNemar p-value on discordant pairs.
pub fn mcnemar_p(b: u64, c: u64) -> f64 {
    mcnemar_p_checked(b, c).unwrap_or(1.0)
}

/// Exact two-sided McNemar p-value, rejecting unsupported sizes.
pub fn mcnemar_p_checked(b: u64, c: u64) -> Result<f64> {
    Ok(mcnemar_exact(b, c)?)
}

/// Paired comparison of baseline and candidate catalogs on the same requests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedComparison {
    /// Metrics under the baseline catalog.
    pub baseline: RoutingMetrics,
    /// Metrics under the candidate catalog.
    pub candidate: RoutingMetrics,
    /// Request identifiers fixed by the candidate.
    pub wins: Vec<String>,
    /// Request identifiers broken by the candidate.
    pub losses: Vec<String>,
    /// Exact McNemar p-value over wins and losses.
    pub mcnemar_p: f64,
    /// Skill names whose descriptions changed.
    pub changed_skills: Vec<String>,
    /// Mutated skill to foreign request identifiers it captured.
    pub captured: BTreeMap<String, Vec<String>>,
    /// Unchanged skill to request identifiers it lost.
    pub victims: BTreeMap<String, Vec<String>>,
    /// Per-skill accuracy change for skills whose rate moved.
    pub skill_deltas: BTreeMap<String, f64>,
}

impl PairedComparison {
    /// Renders the comparison as a JSON object.
    pub fn as_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Reports whether two finite rates differ.
#[allow(clippy::float_cmp)]
fn rates_differ(left: f64, right: f64) -> bool {
    left != right
}

/// Reason a paired measurement refuses a single recorded prediction set.
const SINGLE_REPLAY_ERROR: &str =
    "a single set of predictions cannot represent both catalogs; use evaluate for replay";

/// Builds the rejection for single-catalog replay evidence.
fn single_replay_error() -> RoutingError {
    RoutingError::Value(SINGLE_REPLAY_ERROR.to_owned())
}

/// Compares two catalogs on the same requests with one selector.
pub fn compare(
    dataset: &RoutingDataset,
    baseline: &SkillCatalog,
    candidate: &SkillCatalog,
    selector: &dyn Selector,
) -> Result<PairedComparison> {
    if selector.is_predictions_selector() {
        return Err(single_replay_error());
    }
    let baseline_decisions = run(dataset, baseline, selector)?;
    if baseline_decisions.iter().any(|decision| decision.replayed) {
        return Err(single_replay_error());
    }
    let candidate_decisions = run(dataset, candidate, selector)?;
    if candidate_decisions.iter().any(|decision| decision.replayed) {
        return Err(single_replay_error());
    }
    let mut changed: Vec<String> = baseline
        .entries
        .iter()
        .zip(&candidate.entries)
        .filter(|(left, right)| left.description != right.description)
        .map(|(entry, _)| entry.name.clone())
        .collect();
    changed.sort();
    let mut wins = Vec::new();
    let mut losses = Vec::new();
    let mut captured: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut victims: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for ((example, base), cand) in dataset
        .examples
        .iter()
        .zip(&baseline_decisions)
        .zip(&candidate_decisions)
    {
        let base_ok = is_correct(example, base);
        let cand_ok = is_correct(example, cand);
        if cand_ok && !base_ok {
            wins.push(example.id.clone());
        } else if base_ok && !cand_ok {
            losses.push(example.id.clone());
            if let Some(expected) = example.expected.as_deref().filter(|name| !name.is_empty())
                && !changed.iter().any(|skill| skill.as_str() == expected)
            {
                victims
                    .entry(expected.to_owned())
                    .or_default()
                    .push(example.id.clone());
            }
        }
        if let Some(selected) = cand.selected.as_deref()
            && changed.iter().any(|skill| skill.as_str() == selected)
            && Some(selected) != example.expected.as_deref()
            && base.selected.as_deref() != Some(selected)
        {
            captured
                .entry(selected.to_owned())
                .or_default()
                .push(example.id.clone());
        }
    }
    let baseline_metrics = score(dataset, baseline, &baseline_decisions)?;
    let candidate_metrics = score(dataset, candidate, &candidate_decisions)?;
    let mut deltas = BTreeMap::new();
    let keys: BTreeSet<String> = baseline_metrics
        .per_skill
        .keys()
        .chain(candidate_metrics.per_skill.keys())
        .cloned()
        .collect();
    for skill in keys {
        let old = baseline_metrics
            .per_skill
            .get(&skill)
            .copied()
            .unwrap_or(0.0);
        let new = candidate_metrics
            .per_skill
            .get(&skill)
            .copied()
            .unwrap_or(0.0);
        if rates_differ(new, old) {
            deltas.insert(skill, round_places(new - old, 4));
        }
    }
    let wins_count = u64::try_from(wins.len()).unwrap_or(u64::MAX);
    let losses_count = u64::try_from(losses.len()).unwrap_or(u64::MAX);
    Ok(PairedComparison {
        baseline: baseline_metrics,
        candidate: candidate_metrics,
        wins,
        losses,
        mcnemar_p: mcnemar_p_checked(wins_count, losses_count)?,
        changed_skills: changed,
        captured,
        victims,
        skill_deltas: deltas,
    })
}

/// Acceptance policy for description candidates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GatePolicy {
    /// Required held-out split name; only `test` is accepted.
    pub require_split: String,
    /// Maximum permitted `losses - wins`.
    pub max_net_losses: i64,
    /// Maximum permitted losses on skills the candidate did not edit.
    pub max_victim_losses: i64,
    /// Maximum permitted foreign requests captured by edited skills.
    pub max_captured: i64,
    /// Maximum permitted drop in abstention recall.
    pub max_abstention_drop: f64,
    /// Maximum permitted increase in false-load rate.
    pub max_false_load_increase: f64,
    /// Maximum permitted unknown-output rate.
    pub max_unknown_rate: f64,
    /// Maximum permitted increase in catalog token cost.
    pub max_token_increase: i64,
    /// Maximum permitted description length in characters.
    pub max_description_chars: usize,
    /// Minimum permitted change in the discovery-by-execution product.
    pub min_execution_product_delta: f64,
}

impl Default for GatePolicy {
    fn default() -> Self {
        Self {
            require_split: "test".to_owned(),
            max_net_losses: 0,
            max_victim_losses: 0,
            max_captured: 0,
            max_abstention_drop: 0.0,
            max_false_load_increase: 0.0,
            max_unknown_rate: 0.0,
            max_token_increase: 0,
            max_description_chars: 500,
            min_execution_product_delta: 0.0,
        }
    }
}

/// Recorded evidence and verdict of a regression gate run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateResult {
    /// Whether the candidate passed every check.
    pub accepted: bool,
    /// Rejection reasons; empty when accepted.
    pub reasons: Vec<String>,
    /// Measured values keyed by check name.
    pub checks: BTreeMap<String, Value>,
}

impl GateResult {
    /// Renders the result as a JSON object.
    pub fn as_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Optional inputs for [`regression_gate_with`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateOptions {
    /// Acceptance thresholds.
    pub policy: GatePolicy,
    /// Expected held-out digest, when pinned.
    pub pinned_digest: Option<String>,
    /// Baseline execution rate used in the product check.
    pub baseline_execution: f64,
    /// Candidate execution rate used in the product check.
    pub candidate_execution: f64,
    /// Whether to repeat the gate with both listings reversed.
    pub check_reverse: bool,
}

impl Default for GateOptions {
    fn default() -> Self {
        Self {
            policy: GatePolicy::default(),
            pinned_digest: None,
            baseline_execution: 1.0,
            candidate_execution: 1.0,
            check_reverse: false,
        }
    }
}

/// Compares baseline and candidate catalogs with default gate options.
pub fn regression_gate(
    dataset: &RoutingDataset,
    baseline: &SkillCatalog,
    candidate: &SkillCatalog,
    selector: &dyn Selector,
) -> GateResult {
    regression_gate_with(
        dataset,
        baseline,
        candidate,
        selector,
        &GateOptions::default(),
    )
}

/// Compares baseline and candidate catalogs under explicit gate options.
pub fn regression_gate_with(
    dataset: &RoutingDataset,
    baseline: &SkillCatalog,
    candidate: &SkillCatalog,
    selector: &dyn Selector,
    options: &GateOptions,
) -> GateResult {
    let policy = &options.policy;
    let valid_rate = |value: f64| (0.0..=1.0).contains(&value);
    if policy.require_split != "test"
        || !valid_rate(options.baseline_execution)
        || !valid_rate(options.candidate_execution)
    {
        return rejected(vec![
            "require test split and valid execution rates".to_owned(),
        ]);
    }
    let integrity = check_integrity(dataset, Some(baseline));
    if !integrity.ok() {
        let shown: Vec<String> = integrity.errors.iter().take(5).cloned().collect();
        return rejected(vec![format!(
            "split integrity failed: {}",
            shown.join("; ")
        )]);
    }
    let held = dataset.split(&policy.require_split);
    if held.examples.is_empty() {
        return rejected(vec![format!(
            "no examples in required split {}",
            python_repr(&policy.require_split)
        )]);
    }
    let digest = held.digest();
    if let Some(pin) = options
        .pinned_digest
        .as_deref()
        .filter(|pin| !pin.is_empty())
        && digest != pin
    {
        return rejected(vec![format!("held-out digest {digest} != pinned {pin}")]);
    }
    let contract = validate_candidate(baseline, candidate, policy.max_description_chars);
    if !contract.is_empty() {
        return rejected(contract);
    }
    let comparison = match compare(&held, baseline, candidate, selector) {
        Ok(value) => value,
        Err(error) => return rejected(vec![error.to_string()]),
    };
    evaluate_gate(baseline, candidate, &held, &comparison, selector, options)
}

/// Builds a rejected result with no measured checks.
fn rejected(reasons: Vec<String>) -> GateResult {
    GateResult {
        accepted: false,
        reasons,
        checks: BTreeMap::new(),
    }
}

/// Measures a comparison and applies every gate threshold.
fn evaluate_gate(
    baseline: &SkillCatalog,
    candidate: &SkillCatalog,
    held: &RoutingDataset,
    comparison: &PairedComparison,
    selector: &dyn Selector,
    options: &GateOptions,
) -> GateResult {
    let policy = &options.policy;
    let base = &comparison.baseline;
    let cand = &comparison.candidate;
    let mut reasons: Vec<String> = Vec::new();
    let support = expected_support(held);
    let positives: usize = support.values().sum();
    let negatives = base.n.saturating_sub(positives);
    let before: usize = base.skill_hits.values().sum();
    let after: usize = cand.skill_hits.values().sum();
    let baseline_product = ratio(before, positives.max(1)) * options.baseline_execution;
    let candidate_product = ratio(after, positives.max(1)) * options.candidate_execution;
    let edited = edited_hits(comparison, &support);
    for (skill, values) in &edited {
        if values[0] == 0 {
            reasons.push(format!("{skill}: missing held-out positive coverage"));
        } else if values[2] == 0 {
            reasons.push(format!("{skill}: zero correct positive routes"));
        } else if values[2] < values[1] {
            reasons.push(format!(
                "{skill}: positive hits dropped from {} to {}",
                values[1], values[2]
            ));
        }
    }
    if after < before {
        reasons.push("positive routing accuracy dropped".to_owned());
    }
    let mut checks = gate_checks(
        held,
        comparison,
        &edited,
        [positives, before, after],
        [baseline_product, candidate_product],
    );
    apply_gate_limits(
        policy,
        comparison,
        &mut reasons,
        negatives,
        baseline_product,
        candidate_product,
    );
    if options.check_reverse {
        apply_reverse(
            baseline,
            candidate,
            held,
            selector,
            options,
            &mut reasons,
            &mut checks,
        );
    }
    GateResult {
        accepted: reasons.is_empty(),
        reasons,
        checks,
    }
}

/// Counts held-out expected labels.
fn expected_support(held: &RoutingDataset) -> BTreeMap<String, usize> {
    let mut support: BTreeMap<String, usize> = BTreeMap::new();
    for example in &held.examples {
        if let Some(expected) = &example.expected {
            *support.entry(expected.clone()).or_insert(0) += 1;
        }
    }
    support
}

/// Collects `[support, baseline hits, candidate hits]` per edited skill.
fn edited_hits(
    comparison: &PairedComparison,
    support: &BTreeMap<String, usize>,
) -> BTreeMap<String, [usize; 3]> {
    comparison
        .changed_skills
        .iter()
        .map(|skill| {
            (
                skill.clone(),
                [
                    support.get(skill).copied().unwrap_or(0),
                    comparison
                        .baseline
                        .skill_hits
                        .get(skill)
                        .copied()
                        .unwrap_or(0),
                    comparison
                        .candidate
                        .skill_hits
                        .get(skill)
                        .copied()
                        .unwrap_or(0),
                ],
            )
        })
        .collect()
}

/// Builds the measured checks object for a gate run.
fn gate_checks(
    held: &RoutingDataset,
    comparison: &PairedComparison,
    edited: &BTreeMap<String, [usize; 3]>,
    hits: [usize; 3],
    products: [f64; 2],
) -> BTreeMap<String, Value> {
    let base = &comparison.baseline;
    let cand = &comparison.candidate;
    let victim_losses: usize = comparison.victims.values().map(std::vec::Vec::len).sum();
    let captured: usize = comparison.captured.values().map(std::vec::Vec::len).sum();
    let edited_value: Map<String, Value> = edited
        .iter()
        .map(|(skill, values)| (skill.clone(), json!(values)))
        .collect();
    let mut checks = BTreeMap::new();
    checks.insert("positive_n".to_owned(), json!(hits[0]));
    checks.insert("positive_hits".to_owned(), json!([hits[1], hits[2]]));
    checks.insert(
        "edited_support_and_hits".to_owned(),
        Value::Object(edited_value),
    );
    checks.insert("held_out_digest".to_owned(), Value::String(held.digest()));
    checks.insert("n".to_owned(), json!(held.examples.len()));
    checks.insert("wins".to_owned(), json!(comparison.wins.len()));
    checks.insert("losses".to_owned(), json!(comparison.losses.len()));
    checks.insert("mcnemar_p".to_owned(), json!(comparison.mcnemar_p));
    checks.insert("victim_losses".to_owned(), json!(victim_losses));
    checks.insert("captured".to_owned(), json!(captured));
    checks.insert(
        "abstention_recall".to_owned(),
        json!([base.abstention_recall, cand.abstention_recall]),
    );
    checks.insert(
        "false_load_rate".to_owned(),
        json!([base.false_load_rate, cand.false_load_rate]),
    );
    checks.insert("unknown_rate".to_owned(), json!(cand.unknown_rate));
    checks.insert(
        "tokens".to_owned(),
        json!([base.catalog_tokens, cand.catalog_tokens]),
    );
    checks.insert(
        "discovery_x_execution".to_owned(),
        json!([round_places(products[0], 4), round_places(products[1], 4)]),
    );
    checks
}

/// Applies numeric regression thresholds and records rejection reasons.
fn apply_gate_limits(
    policy: &GatePolicy,
    comparison: &PairedComparison,
    reasons: &mut Vec<String>,
    negatives: usize,
    baseline_product: f64,
    candidate_product: f64,
) {
    let base = &comparison.baseline;
    let cand = &comparison.candidate;
    let losses = comparison.losses.len();
    let wins = comparison.wins.len();
    let victim_losses: usize = comparison.victims.values().map(std::vec::Vec::len).sum();
    let captured: usize = comparison.captured.values().map(std::vec::Vec::len).sum();
    let net = i64::try_from(losses).unwrap_or(i64::MAX) - i64::try_from(wins).unwrap_or(i64::MAX);
    if net > policy.max_net_losses {
        reasons.push(format!("net regressions {net} > {}", policy.max_net_losses));
    }
    if i64::try_from(victim_losses).unwrap_or(i64::MAX) > policy.max_victim_losses {
        reasons.push(format!(
            "untouched skills lost {victim_losses} queries: {}",
            python_dict_lists_repr(&comparison.victims)
        ));
    }
    if i64::try_from(captured).unwrap_or(i64::MAX) > policy.max_captured {
        reasons.push(format!(
            "edited skills captured {captured} foreign queries: {}",
            python_dict_lists_repr(&comparison.captured)
        ));
    }
    if negatives > 0 {
        let drop = (usize_to_f64(base.abstention_hits) - usize_to_f64(cand.abstention_hits))
            / usize_to_f64(negatives);
        if drop > policy.max_abstention_drop {
            reasons.push("abstention recall dropped".to_owned());
        }
        let increase = (usize_to_f64(cand.false_loads) - usize_to_f64(base.false_loads))
            / usize_to_f64(negatives);
        if increase > policy.max_false_load_increase {
            reasons.push("false-load rate increased".to_owned());
        }
    }
    if cand.n > 0 && ratio(cand.unknowns, cand.n) > policy.max_unknown_rate {
        reasons.push(format!(
            "unknown/hallucinated selections {}/{}",
            cand.unknowns, cand.n
        ));
    }
    let baseline_tokens = i64::try_from(base.catalog_tokens).unwrap_or(i64::MAX);
    let candidate_tokens = i64::try_from(cand.catalog_tokens).unwrap_or(i64::MAX);
    let token_delta = candidate_tokens - baseline_tokens;
    if token_delta > policy.max_token_increase {
        reasons.push(format!(
            "catalog tokens +{token_delta} > budget {}",
            policy.max_token_increase
        ));
    }
    if candidate_product - baseline_product < policy.min_execution_product_delta - 1e-12 {
        reasons.push("discovery x execution product regressed".to_owned());
    }
}

/// Runs the reversed-listing control and appends its findings.
fn apply_reverse(
    baseline: &SkillCatalog,
    candidate: &SkillCatalog,
    held: &RoutingDataset,
    selector: &dyn Selector,
    options: &GateOptions,
    reasons: &mut Vec<String>,
    checks: &mut BTreeMap<String, Value>,
) {
    let reversed_baseline: Vec<_> = baseline.entries.iter().rev().cloned().collect();
    let reversed_candidate: Vec<_> = candidate.entries.iter().rev().cloned().collect();
    let baseline = match SkillCatalog::new(reversed_baseline) {
        Ok(catalog) => catalog,
        Err(error) => {
            reasons.push(error.to_string());
            return;
        }
    };
    let candidate = match SkillCatalog::new(reversed_candidate) {
        Ok(catalog) => catalog,
        Err(error) => {
            reasons.push(error.to_string());
            return;
        }
    };
    let mut inner = options.clone();
    inner.check_reverse = false;
    let reverse = regression_gate_with(held, &baseline, &candidate, selector, &inner);
    checks.insert(
        "reverse".to_owned(),
        Value::Object(reverse.checks.clone().into_iter().collect()),
    );
    for reason in &reverse.reasons {
        reasons.push(format!("reverse: {reason}"));
    }
}
