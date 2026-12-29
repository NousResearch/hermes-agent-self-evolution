//! Paired shortlist pilot helpers for routing reachability and replay scoring.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Index;

use hermes_evolve_core::digest::sha256_str;
use serde::Serialize;
use serde_json::Value;

use crate::catalog::SkillCatalog;
use crate::dataset::RoutingDataset;
use crate::error::{Result, RoutingError};
use crate::evaluate::{is_correct, mcnemar_p_checked};
use crate::selectors::{LexicalSelector, parse_selection};
use crate::util::{json_string, u64_to_f64, value_map};

/// Returns a shortlist of up to `k` highest ranked names, or the full catalog.
pub fn pool(lex: &LexicalSelector, query: &str, catalog: &SkillCatalog, k: usize) -> SkillCatalog {
    if k == catalog.entries.len() {
        return catalog.clone();
    }
    pool_from_ranked(&lex.scores(query, catalog), catalog, k)
}

/// Builds a baseline pool from an existing lexical ranking.
fn baseline_pool(ranked: &[(String, f64)], catalog: &SkillCatalog, k: usize) -> SkillCatalog {
    if k == catalog.entries.len() {
        return catalog.clone();
    }
    pool_from_ranked(ranked, catalog, k)
}

/// Restricts the catalog to the top `k` names of an existing ranking.
fn pool_from_ranked(ranked: &[(String, f64)], catalog: &SkillCatalog, k: usize) -> SkillCatalog {
    let names: Vec<String> = ranked
        .iter()
        .take(k)
        .map(|(name, _)| name.clone())
        .collect();
    catalog.restrict(names)
}

/// Keeps positive listing hits and ranks vacant slots by skill body text.
pub fn body_fill(
    lex: &LexicalSelector,
    body: &LexicalSelector,
    query: &str,
    catalog: &SkillCatalog,
    k: usize,
) -> Result<SkillCatalog> {
    body_fill_from_ranked(&lex.scores(query, catalog), body, query, catalog, k)
}

/// Body fill over an existing lexical ranking.
fn body_fill_from_ranked(
    ranked: &[(String, f64)],
    body: &LexicalSelector,
    query: &str,
    catalog: &SkillCatalog,
    k: usize,
) -> Result<SkillCatalog> {
    if k == 0 || k > catalog.entries.len() {
        return Err(RoutingError::Value("invalid shortlist width".to_owned()));
    }
    let mut hits: Vec<String> = ranked
        .iter()
        .take(k)
        .filter(|(_, score)| *score > 0.0)
        .map(|(name, _)| name.clone())
        .collect();
    if hits.len() < k {
        let seen: BTreeSet<String> = hits.iter().cloned().collect();
        for (name, _) in body.scores(query, catalog) {
            if !seen.contains(&name) {
                hits.push(name);
                if hits.len() >= k {
                    break;
                }
            }
        }
    }
    Ok(catalog.restrict(hits))
}

/// Summary of body-fill reachability.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FillAudit {
    /// Examples with an expected skill.
    pub labelled: usize,
    /// Requests whose shortlist differed from the baseline pool.
    pub changed: usize,
    /// Labelled requests whose target was visible in the baseline pool.
    pub baseline_visible: usize,
    /// Labelled requests whose target was visible in the filled pool.
    pub filled_visible: usize,
    /// Requests rescued by body filling.
    pub rescued: usize,
    /// Requests lost by body filling.
    pub lost: usize,
    /// Characters in baseline listings.
    pub baseline_chars: usize,
    /// Characters in filled listings.
    pub filled_chars: usize,
    /// Shortlist width.
    pub k: usize,
    /// Number of examples.
    pub n: usize,
    /// Catalog digest.
    pub catalog: String,
    /// Digest of the skill bodies.
    pub bodies: String,
    /// Dataset digest.
    pub dataset: String,
    #[serde(skip)]
    raw: BTreeMap<String, Value>,
}

impl FillAudit {
    /// Renders the audit as a JSON object.
    pub fn as_dict(&self) -> Value {
        Value::Object(self.raw.clone().into_iter().collect())
    }

    /// Stores the serialized form backing `Index<&str>` lookups.
    fn with_raw(mut self) -> Self {
        self.raw = value_map(&self);
        self
    }
}

impl Index<&str> for FillAudit {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.raw[key]
    }
}

/// Computes the body-fill audit for one shortlist width.
pub fn fill_audit(dataset: &RoutingDataset, catalog: &SkillCatalog, k: usize) -> Result<FillAudit> {
    if dataset.examples.is_empty() {
        return Err(RoutingError::Value("empty dataset".to_owned()));
    }
    let lex = LexicalSelector::default();
    let body = LexicalSelector::new(&["body"]);
    let names = catalog.names();
    let mut labelled = 0usize;
    let mut changed = 0usize;
    let mut baseline_visible = 0usize;
    let mut filled_visible = 0usize;
    let mut rescued = 0usize;
    let mut lost = 0usize;
    let mut baseline_chars = 0usize;
    let mut filled_chars = 0usize;
    for example in &dataset.examples {
        // One lexical ranking is shared by the baseline pool and the body
        // fill, so each query is scored once instead of twice.
        let ranked = lex.scores(&example.query, catalog);
        let filled = body_fill_from_ranked(&ranked, &body, &example.query, catalog, k)?;
        let base = baseline_pool(&ranked, catalog, k);
        changed += usize::from(base != filled);
        baseline_chars += base.listing().chars().count();
        filled_chars += filled.listing().chars().count();
        let Some(expected) = &example.expected else {
            continue;
        };
        if !names.contains(expected) {
            return Err(RoutingError::Value(
                "expected skill missing from full catalog".to_owned(),
            ));
        }
        let before = base.get(expected).is_some();
        let after = filled.get(expected).is_some();
        labelled += 1;
        baseline_visible += usize::from(before);
        filled_visible += usize::from(after);
        rescued += usize::from(after && !before);
        lost += usize::from(before && !after);
    }
    let bodies = bodies_digest(catalog);
    Ok(FillAudit {
        labelled,
        changed,
        baseline_visible,
        filled_visible,
        rescued,
        lost,
        baseline_chars,
        filled_chars,
        k,
        n: dataset.examples.len(),
        catalog: catalog.digest(),
        bodies,
        dataset: dataset.digest(),
        raw: BTreeMap::new(),
    }
    .with_raw())
}

/// Computes the digest of `[name, body]` pairs with the reference formatting.
fn bodies_digest(catalog: &SkillCatalog) -> String {
    let rows: Vec<String> = catalog
        .entries
        .iter()
        .map(|entry| {
            format!(
                "[{}, {}]",
                json_string(&entry.name, true),
                json_string(&entry.body, true)
            )
        })
        .collect();
    let payload = format!("[{}]", rows.join(", "));
    sha256_str(&payload)
}

/// Best reachable score for a strict selector at one width.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ceiling {
    /// Number of examples.
    pub n: usize,
    /// Shortlist width.
    pub k: usize,
    /// Number of labelled examples.
    pub labelled: usize,
    /// Targets excluded from their shortlist.
    pub excluded: usize,
    /// Maximum possible correct count.
    pub max_correct: usize,
    #[serde(skip)]
    raw: BTreeMap<String, Value>,
}

impl Ceiling {
    /// Renders the result as a JSON object.
    pub fn as_dict(&self) -> Value {
        Value::Object(self.raw.clone().into_iter().collect())
    }

    /// Stores the serialized form backing `Index<&str>` lookups.
    fn with_raw(mut self) -> Self {
        self.raw = value_map(&self);
        self
    }
}

impl Index<&str> for Ceiling {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.raw[key]
    }
}

/// Computes the best reachable score for a strict selector at width `k`.
pub fn ceiling(dataset: &RoutingDataset, catalog: &SkillCatalog, k: usize) -> Result<Ceiling> {
    if dataset.examples.is_empty() || k == 0 || k > catalog.entries.len() {
        return Err(RoutingError::Value(
            "need a nonempty dataset and valid shortlist width".to_owned(),
        ));
    }
    let lex = LexicalSelector::default();
    let names = catalog.names();
    let mut labelled = 0usize;
    let mut excluded = 0usize;
    for example in &dataset.examples {
        let Some(expected) = &example.expected else {
            continue;
        };
        if !names.contains(expected) {
            return Err(RoutingError::Value(
                "expected skill missing from full catalog".to_owned(),
            ));
        }
        labelled += 1;
        let visible = pool(&lex, &example.query, catalog, k);
        if visible.get(expected).is_none() {
            excluded += 1;
        }
    }
    let n = dataset.examples.len();
    Ok(Ceiling {
        n,
        k,
        labelled,
        excluded,
        max_correct: n - excluded,
        raw: BTreeMap::new(),
    }
    .with_raw())
}

/// Reachability row for one shortlist width.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FrontierRow {
    /// Shortlist width.
    pub k: usize,
    /// Number of examples.
    pub n: usize,
    /// Number of labelled examples.
    pub labelled: usize,
    /// Targets excluded at this width.
    pub excluded: usize,
    /// Maximum possible correct count.
    pub max_correct: usize,
    /// Labelled requests where the target can be excluded by ties.
    pub strict_misses: usize,
    /// Labelled requests that can be excluded only by tie order.
    pub tie_excluded: usize,
    /// Labelled requests included only by tie order.
    pub tie_included: usize,
    /// Zero-score targets included at this width.
    pub zero_target_included: usize,
    #[serde(skip)]
    raw: BTreeMap<String, Value>,
}

impl FrontierRow {
    /// Renders the row as a JSON object.
    pub fn as_dict(&self) -> Value {
        Value::Object(self.raw.clone().into_iter().collect())
    }

    /// Stores the serialized form backing `Index<&str>` lookups.
    fn with_raw(mut self) -> Self {
        self.raw = value_map(&self);
        self
    }
}

impl Index<&str> for FrontierRow {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.raw[key]
    }
}

/// Audits every shortlist width using one ranking per labelled request.
#[allow(clippy::float_cmp)]
pub fn frontier(dataset: &RoutingDataset, catalog: &SkillCatalog) -> Result<Vec<FrontierRow>> {
    let n = dataset.examples.len();
    let size = catalog.entries.len();
    if n == 0 || size == 0 {
        return Err(RoutingError::Value(
            "need a nonempty dataset and catalog".to_owned(),
        ));
    }
    let lex = LexicalSelector::default();
    let names = catalog.names();
    let mut first = vec![0usize; size + 1];
    let mut actual = vec![0usize; size + 1];
    let mut last = vec![0usize; size + 1];
    let mut zero = vec![0usize; size + 1];
    let mut labelled = 0usize;
    for example in &dataset.examples {
        let Some(expected) = &example.expected else {
            continue;
        };
        if !names.contains(expected) {
            return Err(RoutingError::Value(
                "expected skill missing from full catalog".to_owned(),
            ));
        }
        let ranked = lex.scores(&example.query, catalog);
        let Some((position, (_, score))) = ranked
            .iter()
            .enumerate()
            .find(|(_, (name, _))| name == expected)
        else {
            return Err(RoutingError::Value(
                "expected skill missing from full catalog".to_owned(),
            ));
        };
        let rank = position + 1;
        let score = *score;
        let strictly_better = ranked.iter().filter(|(_, value)| *value > score).count();
        let at_least = ranked.iter().filter(|(_, value)| *value >= score).count();
        first[1 + strictly_better] += 1;
        actual[rank] += 1;
        last[at_least] += 1;
        zero[rank] += usize::from(score == 0.0);
        labelled += 1;
    }
    let mut rows = Vec::with_capacity(size);
    let mut possible = 0usize;
    let mut included = 0usize;
    let mut guaranteed = 0usize;
    let mut no_signal = 0usize;
    for k in 1..=size {
        possible += first[k];
        included += actual[k];
        guaranteed += last[k];
        no_signal += zero[k];
        rows.push(
            FrontierRow {
                k,
                n,
                labelled,
                excluded: labelled - included,
                max_correct: n - labelled + included,
                strict_misses: labelled - possible,
                tie_excluded: possible - included,
                tie_included: included - guaranteed,
                zero_target_included: no_signal,
                raw: BTreeMap::new(),
            }
            .with_raw(),
        );
    }
    Ok(rows)
}

/// Returns the shared identity recorded on trace rows, or `None` when absent.
pub fn trace_model(rows: &[Value]) -> Result<Option<String>> {
    let mut identities: BTreeSet<Option<String>> = BTreeSet::new();
    for row in rows {
        let Some(object) = row.as_object() else {
            return Err(RoutingError::Value(
                "invalid or mismatched model identity".to_owned(),
            ));
        };
        let has_identity = object.contains_key("model") || object.contains_key("requested");
        let identity = if has_identity {
            let Some(model) = object
                .get("model")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
            else {
                return Err(RoutingError::Value(
                    "invalid or mismatched model identity".to_owned(),
                ));
            };
            if let Some(requested) = object.get("requested")
                && requested.as_str() != Some(model)
            {
                return Err(RoutingError::Value(
                    "invalid or mismatched model identity".to_owned(),
                ));
            }
            Some(model.to_owned())
        } else {
            None
        };
        identities.insert(identity);
    }
    if identities.len() > 1 {
        return Err(RoutingError::Value(
            "mixed or partially missing model identities".to_owned(),
        ));
    }
    Ok(identities.into_iter().next().flatten())
}

/// Accumulated statistics for one shortlist arm.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ArmStats {
    /// Correct decisions.
    pub correct: usize,
    /// Unknown outputs.
    pub unknown: usize,
    /// Labelled targets outside the visible pool.
    pub excluded: usize,
    /// Labelled requests where the selector abstained.
    pub missed: usize,
    /// No-skill requests that loaded a skill.
    pub false_load: usize,
    /// Wrong skill choices on labelled requests.
    pub wrong_skill: usize,
    /// Labelled requests processed.
    pub labelled: usize,
    /// Summed input tokens.
    pub input_tokens: u64,
    /// Summed output tokens.
    pub output_tokens: u64,
    /// Summed prefill nanoseconds.
    pub prefill_ns: u64,
    /// Summed elapsed seconds.
    pub seconds: f64,
}

/// Paired replay summary across the full and short arms.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ShortlistSummary {
    /// Shared identity recorded on rows, when present.
    pub model: Option<String>,
    /// Dataset digest.
    pub dataset: String,
    /// Catalog digest.
    pub catalog: String,
    /// Number of examples.
    pub n: usize,
    /// Shortlist width.
    pub k: usize,
    /// Full-catalog arm statistics.
    pub full: ArmStats,
    /// Shortlist arm statistics.
    pub short: ArmStats,
    /// Requests fixed by the short arm.
    pub wins: usize,
    /// Requests broken by the short arm.
    pub losses: usize,
    /// Exact McNemar p-value over wins and losses.
    pub mcnemar_p: f64,
    #[serde(skip)]
    raw: BTreeMap<String, Value>,
}

impl ShortlistSummary {
    /// Renders the summary as a JSON object.
    pub fn as_dict(&self) -> Value {
        Value::Object(self.raw.clone().into_iter().collect())
    }

    /// Stores the serialized form backing `Index<&str>` lookups.
    fn with_raw(mut self) -> Self {
        self.raw = value_map(&self);
        self
    }
}

impl Index<&str> for ShortlistSummary {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.raw[key]
    }
}

/// Validates row coverage and returns a lookup by `(id, width)`.
fn summary_index<'a>(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    rows: &'a [Value],
    k: usize,
) -> Result<BTreeMap<(String, u64), &'a Value>> {
    let full = catalog.entries.len();
    if dataset.examples.is_empty() || k == 0 || k >= full {
        return Err(RoutingError::Value(
            "need a nonempty dataset and a strict shortlist".to_owned(),
        ));
    }
    let mut index = BTreeMap::new();
    for row in rows {
        let id = row.get("id").and_then(Value::as_str);
        let width = row.get("k").and_then(Value::as_u64);
        let (Some(id), Some(width)) = (id, width) else {
            return Err(RoutingError::Value(
                "duplicate, missing or extra predictions".to_owned(),
            ));
        };
        index.insert((id.to_owned(), width), row);
    }
    let full_width = u64::try_from(full).unwrap_or(u64::MAX);
    let short_width = u64::try_from(k).unwrap_or(u64::MAX);
    let mut expected = BTreeSet::new();
    for example in &dataset.examples {
        expected.insert((example.id.clone(), full_width));
        expected.insert((example.id.clone(), short_width));
    }
    if index.len() != rows.len()
        || index.len() != expected.len()
        || index.len() != 2 * dataset.examples.len()
    {
        return Err(RoutingError::Value(
            "duplicate, missing or extra predictions".to_owned(),
        ));
    }
    for key in &expected {
        if !index.contains_key(key) {
            return Err(RoutingError::Value(
                "duplicate, missing or extra predictions".to_owned(),
            ));
        }
    }
    Ok(index)
}

/// Reads one positive integer metric field from a row.
fn integer_metric(row: &Value, key: &str) -> Result<u64> {
    let Some(number) = row.get(key).and_then(Value::as_number) else {
        return Err(RoutingError::Value(format!("invalid {key}")));
    };
    if !number.is_i64() && !number.is_u64() {
        return Err(RoutingError::Value(format!("invalid {key}")));
    }
    let value = if let Some(unsigned) = number.as_u64() {
        unsigned
    } else if let Some(signed) = number.as_i64()
        && signed > 0
    {
        u64::try_from(signed).unwrap_or(0)
    } else {
        return Err(RoutingError::Value(format!("invalid {key}")));
    };
    if value == 0 {
        return Err(RoutingError::Value(format!("invalid {key}")));
    }
    Ok(value)
}

/// Reads one positive numeric field, allowing floats for seconds.
fn numeric_metric(row: &Value, key: &str) -> Result<f64> {
    let Some(value) = row.get(key) else {
        return Err(RoutingError::Value(format!("invalid {key}")));
    };
    if let Some(number) = value.as_number() {
        if key == "seconds" {
            if let Some(float) = number.as_f64()
                && float.is_finite()
                && float > 0.0
            {
                return Ok(float);
            }
            return Err(RoutingError::Value(format!("invalid {key}")));
        }
        let integer = integer_metric(row, key)?;
        return Ok(u64_to_f64(integer));
    }
    Err(RoutingError::Value(format!("invalid {key}")))
}

/// Summarizes one arm across all examples.
fn summarize_arm(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    index: &BTreeMap<(String, u64), &Value>,
    width: usize,
) -> Result<(ArmStats, Vec<bool>)> {
    let lex = LexicalSelector::default();
    let width_key = u64::try_from(width).unwrap_or(u64::MAX);
    let mut stats = ArmStats::default();
    let mut outcomes = Vec::with_capacity(dataset.examples.len());
    for example in &dataset.examples {
        let Some(row) = index.get(&(example.id.clone(), width_key)) else {
            return Err(RoutingError::Value(
                "duplicate, missing or extra predictions".to_owned(),
            ));
        };
        let Some(output) = row
            .get("output")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
        else {
            return Err(RoutingError::Value("incomplete output".to_owned()));
        };
        let input_tokens = integer_metric(row, "input_tokens")?;
        let output_tokens = integer_metric(row, "output_tokens")?;
        let prefill_ns = integer_metric(row, "prefill_ns")?;
        let seconds = numeric_metric(row, "seconds")?;
        stats.input_tokens = stats.input_tokens.saturating_add(input_tokens);
        stats.output_tokens = stats.output_tokens.saturating_add(output_tokens);
        stats.prefill_ns = stats.prefill_ns.saturating_add(prefill_ns);
        stats.seconds += seconds;
        let visible = pool(&lex, &example.query, catalog, width);
        let decision = parse_selection(output, &visible);
        let correct = is_correct(example, &decision);
        outcomes.push(correct);
        stats.correct += usize::from(correct);
        stats.unknown += usize::from(decision.unknown.is_some());
        if let Some(expected) = &example.expected {
            stats.labelled += 1;
            stats.excluded += usize::from(visible.get(expected).is_none());
            stats.missed += usize::from(decision.abstained);
            stats.wrong_skill += usize::from(decision.selected.is_some() && !correct);
        } else {
            stats.false_load += usize::from(decision.selected.is_some());
        }
    }
    Ok((stats, outcomes))
}

/// Scores paired full and shortlist replay rows.
pub fn summarize(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    rows: &[Value],
    k: usize,
) -> Result<ShortlistSummary> {
    let index = summary_index(dataset, catalog, rows, k)?;
    let model = trace_model(rows)?;
    let full_width = catalog.entries.len();
    let (full, full_outcomes) = summarize_arm(dataset, catalog, &index, full_width)?;
    let (short, short_outcomes) = summarize_arm(dataset, catalog, &index, k)?;
    let mut wins = 0usize;
    let mut losses = 0usize;
    for (full_ok, short_ok) in full_outcomes.iter().zip(&short_outcomes) {
        if !*full_ok && *short_ok {
            wins += 1;
        } else if *full_ok && !*short_ok {
            losses += 1;
        }
    }
    let wins_count = u64::try_from(wins).unwrap_or(u64::MAX);
    let losses_count = u64::try_from(losses).unwrap_or(u64::MAX);
    Ok(ShortlistSummary {
        model,
        dataset: dataset.digest(),
        catalog: catalog.digest(),
        n: dataset.examples.len(),
        k,
        full,
        short,
        wins,
        losses,
        mcnemar_p: mcnemar_p_checked(wins_count, losses_count)?,
        raw: BTreeMap::new(),
    }
    .with_raw())
}
