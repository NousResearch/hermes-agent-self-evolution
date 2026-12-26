//! Selectors map `(query, catalog)` pairs to a [`crate::selectors::Decision`].
//!
//! A decision is one of three distinct outcomes:
//! * a skill in the catalog: `selected` is set;
//! * an explicit abstention: `selected` is `None` and `abstained` is true;
//! * an unknown or hallucinated name: `selected` is `None` and `unknown` holds
//!   the raw output, which is always scored as wrong.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::rc::Rc;

use hermes_evolve_core::PyRandom;
use serde_json::{Map, Value};

use crate::catalog::{SkillCatalog, SkillEntry};
use crate::dataset::{RoutingDataset, RoutingExample};
use crate::error::{Result, RoutingError};
use crate::shortlist::trace_model;
use crate::util::{ascii_words, read_bounded_lines, round_places, usize_to_f64};

/// Maximum prediction file size accepted when loading predictions.
pub const MAX_PREDICTION_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum line length accepted in a prediction file.
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of lines accepted in a prediction file.
pub const MAX_ROWS: usize = 500_000;

/// Output tokens that count as an explicit abstention.
pub const ABSTAIN_TOKENS: &[&str] = &[
    "none", "no skill", "no_skill", "null", "abstain", "n/a", "no",
];

/// Words ignored during lexical tokenization.
const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "to", "and", "or", "of", "for", "in", "on", "my", "me", "i", "it", "with",
    "via", "from", "is", "this", "that", "can", "you", "your", "be", "please", "need", "want",
    "help", "some", "all", "any", "what", "how", "do", "does", "use", "using", "into", "out", "up",
    "get",
];

/// Suffixes removed by the lexical stemmer, longest first within each share.
const STEM_SUFFIXES: &[&str] = &["ings", "ing", "ers", "ies", "ed", "es", "er", "s"];

/// One routing decision with optional top ranking scores.
#[derive(Clone, Default)]
pub struct Decision {
    /// Chosen skill name, when one was selected.
    pub selected: Option<String>,
    /// Whether the selector explicitly abstained.
    pub abstained: bool,
    /// Raw unknown output, when it did not match a catalog name.
    pub unknown: Option<String>,
    /// Top scoring `(name, score)` pairs, rounded for display.
    pub scores: Vec<(String, f64)>,
    /// Whether the decision was replayed from recorded predictions.
    ///
    /// Forwarding wrappers can hide the selector type, but not the returned
    /// evidence. The marker never affects equality or debug output.
    pub replayed: bool,
}

impl PartialEq for Decision {
    fn eq(&self, other: &Self) -> bool {
        self.selected == other.selected
            && self.abstained == other.abstained
            && self.unknown == other.unknown
    }
}

impl Eq for Decision {}

// `replayed` is intentionally omitted from Debug output to match the contract.
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for Decision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decision")
            .field("selected", &self.selected)
            .field("abstained", &self.abstained)
            .field("unknown", &self.unknown)
            .field("scores", &self.scores)
            .finish()
    }
}

impl Decision {
    /// Builds a decision that selected a skill.
    pub fn select(name: impl Into<String>) -> Self {
        Self {
            selected: Some(name.into()),
            ..Self::default()
        }
    }

    /// Builds an explicit abstention.
    pub fn abstain() -> Self {
        Self {
            abstained: true,
            ..Self::default()
        }
    }

    /// Builds a decision for an unparseable or hallucinated output.
    pub fn rejection(raw: impl Into<String>) -> Self {
        Self {
            unknown: Some(raw.into()),
            ..Self::default()
        }
    }

    /// Marks this decision as replayed from recorded evidence.
    pub fn mark_replayed(mut self) -> Self {
        self.replayed = true;
        self
    }

    /// Returns the label used for confusion reporting.
    pub fn outcome_label(&self) -> String {
        if self.unknown.is_some() {
            "UNKNOWN".to_owned()
        } else {
            self.selected.clone().unwrap_or_else(|| "NONE".to_owned())
        }
    }
}

/// A callable routing selector.
pub trait Selector {
    /// Chooses a skill, abstains, or reports an unknown output.
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision;

    /// Returns recorded decisions for a whole dataset when the selector
    /// stores per-request predictions.
    fn replay_batch(
        &self,
        _examples: &[RoutingExample],
        _catalog: &SkillCatalog,
    ) -> Option<Result<Vec<Decision>>> {
        None
    }

    /// Reports whether this selector replays recorded single-catalog
    /// predictions, which cannot certify a paired comparison.
    fn is_predictions_selector(&self) -> bool {
        false
    }
}

impl Selector for fn(&str, &SkillCatalog) -> Decision {
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        (*self)(query, catalog)
    }
}

/// Adapter that turns a selection closure into a [`Selector`].
pub struct FnSelector<F> {
    select: F,
}

impl<F> FnSelector<F>
where
    F: Fn(&str, &SkillCatalog) -> Decision,
{
    /// Wraps a selection closure.
    pub fn new(select: F) -> Self {
        Self { select }
    }

    /// Runs the wrapped closure.
    pub fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        (self.select)(query, catalog)
    }
}

impl<F> Selector for FnSelector<F>
where
    F: Fn(&str, &SkillCatalog) -> Decision,
{
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        (self.select)(query, catalog)
    }
}

/// Strict parser for free-text selector output.
///
/// Accepts the exact catalog name, optionally wrapped in quotes or backticks
/// or prefixed with `/`. Case-insensitive matching applies only when it is
/// unambiguous. Everything else is unknown, including an empty string, a bare
/// `/`, and multi-name answers.
pub fn parse_selection(raw: &str, catalog: &SkillCatalog) -> Decision {
    let mut text = raw.trim();
    text = text
        .trim_matches(|character| matches!(character, '`' | '\'' | '"' | ' ' | '\t' | '\n' | '.'));
    let lowered = text.to_lowercase();
    if ABSTAIN_TOKENS.contains(&lowered.as_str()) {
        return Decision::abstain();
    }
    if let Some(rest) = text.strip_prefix('/') {
        text = rest.trim();
    }
    if text.is_empty() {
        return Decision::rejection(raw);
    }
    if catalog.entries.iter().any(|entry| entry.name == text) {
        return Decision::select(text);
    }
    let target = text.to_lowercase();
    let mut folded: Option<&str> = None;
    for entry in &catalog.entries {
        if entry.name.to_lowercase() == target {
            if folded.is_some() {
                return Decision::rejection(raw);
            }
            folded = Some(entry.name.as_str());
        }
    }
    match folded {
        Some(name) => Decision::select(name),
        None => Decision::rejection(raw),
    }
}

/// Removes one common English suffix from an ASCII token.
fn stem(token: &str) -> String {
    for &suffix in STEM_SUFFIXES {
        if token.len() > suffix.len() + 3 && token.ends_with(suffix) {
            let base = &token[..token.len() - suffix.len()];
            if suffix == "ies" {
                return format!("{base}y");
            }
            return base.to_owned();
        }
    }
    token.to_owned()
}

/// Tokenizes text into lowercased, stop-word-filtered, stemmed ASCII words.
pub fn tokenize(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    ascii_words(&lowered)
        .into_iter()
        .filter(|token| !STOP_WORDS.contains(token))
        .map(stem)
        .collect()
}

/// Built BM25 postings structure for one catalog.
#[derive(Clone, Debug)]
struct RankedIndex {
    names: Vec<String>,
    lengths: Vec<usize>,
    postings: BTreeMap<String, Vec<(usize, usize)>>,
    idf: BTreeMap<String, f64>,
    avg: f64,
    first: Vec<String>,
}

/// Cache entry keyed by the catalog fields that feed one ranking index.
#[derive(Clone, Debug)]
struct CachedIndex {
    /// Field names the index was built over.
    fields: Vec<String>,
    /// Per-entry key of the fields the ranking index reads: the name plus
    /// each selected field, in canonical order. Fields the index never reads
    /// (for example the body under the default field set) are neither copied
    /// nor compared.
    keys: Vec<Vec<String>>,
    index: Rc<RankedIndex>,
}

/// Deterministic BM25 selector with calibrated abstention.
///
/// `fields` controls which entry text is visible: `name`, `description`,
/// `category`, and `body`. The selector abstains when the top score is below
/// `threshold` or the relative margin to the runner-up is below `margin`.
#[derive(Debug)]
pub struct LexicalSelector {
    /// Field names included in the indexed text.
    pub fields: Vec<String>,
    /// Minimum top score required to select a skill.
    pub threshold: f64,
    /// Minimum relative gap to the runner-up required to select a skill.
    pub margin: f64,
    /// BM25 term-frequency saturation parameter.
    pub k1: f64,
    /// BM25 length-normalization parameter.
    pub b: f64,
    cache: RefCell<Vec<CachedIndex>>,
    terms: RefCell<BTreeMap<String, Vec<String>>>,
}

impl Clone for LexicalSelector {
    fn clone(&self) -> Self {
        Self {
            fields: self.fields.clone(),
            threshold: self.threshold,
            margin: self.margin,
            k1: self.k1,
            b: self.b,
            cache: RefCell::new(Vec::new()),
            terms: RefCell::new(BTreeMap::new()),
        }
    }
}

impl Default for LexicalSelector {
    fn default() -> Self {
        Self::new(&["name", "description"])
    }
}

impl LexicalSelector {
    /// Creates a selector over the supplied fields with default parameters.
    pub fn new(fields: &[&str]) -> Self {
        Self::configured(fields, 0.0, 0.0, 1.2, 0.75)
    }

    /// Creates a selector with every parameter set explicitly.
    pub fn configured(fields: &[&str], threshold: f64, margin: f64, k1: f64, b: f64) -> Self {
        Self {
            fields: fields.iter().map(|field| (*field).to_owned()).collect(),
            threshold,
            margin,
            k1,
            b,
            cache: RefCell::new(Vec::new()),
            terms: RefCell::new(BTreeMap::new()),
        }
    }

    /// Sets the visible fields.
    pub fn with_fields(mut self, fields: &[&str]) -> Self {
        self.fields = fields.iter().map(|field| (*field).to_owned()).collect();
        self
    }

    /// Sets the abstention threshold.
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the abstention margin.
    pub fn with_margin(mut self, margin: f64) -> Self {
        self.margin = margin;
        self
    }

    /// Sets the term-frequency saturation parameter.
    pub fn with_k1(mut self, k1: f64) -> Self {
        self.k1 = k1;
        self
    }

    /// Sets the length-normalization parameter.
    pub fn with_b(mut self, b: f64) -> Self {
        self.b = b;
        self
    }

    /// Returns cached tokens for one text, bounding the per-selector cache.
    fn tokens_for(&self, text: &str) -> Vec<String> {
        if text.chars().count() > 512 {
            return tokenize(text);
        }
        if let Some(found) = self.terms.borrow().get(text) {
            return found.clone();
        }
        let terms = tokenize(text);
        let mut cache = self.terms.borrow_mut();
        if cache.len() >= 512 {
            cache.clear();
        }
        cache.insert(text.to_owned(), terms.clone());
        terms
    }

    /// Returns the cached ranking index for a catalog and field list.
    ///
    /// A slot matches only when every entry still carries the same values in
    /// every field the index reads. The comparison skips the fields the index
    /// never consults, so a body edit cannot invalidate a name-and-description
    /// index, and the hot lookup never scans skill bodies under the default
    /// field set.
    fn index(&self, catalog: &SkillCatalog) -> Rc<RankedIndex> {
        {
            let cache = self.cache.borrow();
            if let Some(found) = cache.iter().find(|entry| {
                entry.fields == self.fields
                    && entry.keys.len() == catalog.entries.len()
                    && entry
                        .keys
                        .iter()
                        .zip(&catalog.entries)
                        .all(|(key, entry)| self.index_key_matches(key, entry))
            }) {
                return Rc::clone(&found.index);
            }
        }
        let index = Rc::new(self.build_index(catalog));
        let mut cache = self.cache.borrow_mut();
        if cache.len() >= 16 {
            cache.clear();
        }
        cache.push(CachedIndex {
            fields: self.fields.clone(),
            keys: catalog
                .entries
                .iter()
                .map(|entry| self.index_key(entry))
                .collect(),
            index: Rc::clone(&index),
        });
        index
    }

    /// Reports whether one field appears in the selector's field list.
    fn uses_field(&self, field: &str) -> bool {
        self.fields.iter().any(|visible| visible == field)
    }

    /// Builds the per-entry cache key of every field the index reads.
    ///
    /// The name is always part of the key because the ranking structure
    /// stores it directly; each other field is included only when selected.
    fn index_key(&self, entry: &SkillEntry) -> Vec<String> {
        let mut key = Vec::with_capacity(4);
        key.push(entry.name.clone());
        if self.uses_field("description") {
            key.push(entry.description.clone());
        }
        if self.uses_field("category") {
            key.push(entry.category.clone());
        }
        if self.uses_field("body") {
            key.push(entry.body.clone());
        }
        key
    }

    /// Reports whether a cached per-entry key still matches `entry`.
    ///
    /// The cached values are compared slot by slot without building a new
    /// key, and the trailing length check keeps the walk honest should the
    /// field list ever disagree with the stored layout.
    fn index_key_matches(&self, cached: &[String], entry: &SkillEntry) -> bool {
        let mut slot = 0_usize;
        Self::cache_slot_matches(cached, &mut slot, &entry.name)
            && (!self.uses_field("description")
                || Self::cache_slot_matches(cached, &mut slot, &entry.description))
            && (!self.uses_field("category")
                || Self::cache_slot_matches(cached, &mut slot, &entry.category))
            && (!self.uses_field("body")
                || Self::cache_slot_matches(cached, &mut slot, &entry.body))
            && slot == cached.len()
    }

    /// Compares one cached key slot against `value`, advancing the slot.
    fn cache_slot_matches(cached: &[String], slot: &mut usize, value: &str) -> bool {
        let Some(cached_value) = cached.get(*slot) else {
            return false;
        };
        *slot += 1;
        cached_value == value
    }

    /// Builds the BM25 postings structure for one catalog.
    fn build_index(&self, catalog: &SkillCatalog) -> RankedIndex {
        let mut names = Vec::with_capacity(catalog.entries.len());
        let mut lengths = Vec::with_capacity(catalog.entries.len());
        let mut postings: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
        for (position, entry) in catalog.entries.iter().enumerate() {
            let tokens = self.tokens_for(&self.entry_text(entry));
            names.push(entry.name.clone());
            lengths.push(tokens.len());
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for token in tokens {
                *counts.entry(token).or_insert(0) += 1;
            }
            for (term, count) in counts {
                postings.entry(term).or_default().push((position, count));
            }
        }
        let total: usize = lengths.iter().sum();
        let avg = usize_to_f64(total) / usize_to_f64(names.len().max(1));
        let count = usize_to_f64(names.len());
        let idf: BTreeMap<String, f64> = postings
            .iter()
            .map(|(term, rows)| {
                let matches = usize_to_f64(rows.len());
                let value = 1.0 + (count - matches + 0.5) / (matches + 0.5);
                (term.clone(), value.ln())
            })
            .collect();
        let mut first = names.clone();
        first.sort();
        first.truncate(3);
        RankedIndex {
            names,
            lengths,
            postings,
            idf,
            avg,
            first,
        }
    }

    /// Joins the visible fields of one entry in fixed field order.
    fn entry_text(&self, entry: &SkillEntry) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.fields.iter().any(|field| field == "name") {
            parts.push(entry.name.replace('-', " "));
        }
        if self.fields.iter().any(|field| field == "description") {
            parts.push(entry.description.clone());
        }
        if self.fields.iter().any(|field| field == "category") {
            parts.push(entry.category.replace('-', " "));
        }
        if self.fields.iter().any(|field| field == "body") {
            parts.push(entry.body.clone());
        }
        parts.join(" ")
    }

    /// Ranks entries against a query, optionally skipping zero-score entries.
    fn rank(&self, query: &str, catalog: &SkillCatalog, partial: bool) -> Vec<(String, f64)> {
        let index = self.index(catalog);
        let effective = self.tokens_for(query);
        if partial {
            let mut scores: BTreeMap<usize, f64> = BTreeMap::new();
            for term in &effective {
                let Some(rows) = index.postings.get(term) else {
                    continue;
                };
                let Some(&idf) = index.idf.get(term) else {
                    continue;
                };
                for &(position, frequency) in rows {
                    let length = usize_to_f64(index.lengths[position]);
                    let value = self.score(idf, frequency, length, index.avg);
                    *scores.entry(position).or_insert(0.0) += value;
                }
            }
            let mut out: Vec<(String, f64)> = scores
                .into_iter()
                .filter_map(|(position, value)| {
                    index.names.get(position).map(|name| (name.clone(), value))
                })
                .collect();
            if out.len() < 3 {
                let seen: BTreeSet<String> = out.iter().map(|(name, _)| name.clone()).collect();
                for name in &index.first {
                    if !seen.contains(name) {
                        out.push((name.clone(), 0.0));
                    }
                }
            }
            return sort_ranked(out);
        }
        let mut scores = vec![0.0_f64; index.names.len()];
        for term in &effective {
            let Some(rows) = index.postings.get(term) else {
                continue;
            };
            let Some(&idf) = index.idf.get(term) else {
                continue;
            };
            for &(position, frequency) in rows {
                let length = usize_to_f64(index.lengths[position]);
                let value = self.score(idf, frequency, length, index.avg);
                if let Some(slot) = scores.get_mut(position) {
                    *slot += value;
                }
            }
        }
        let out: Vec<(String, f64)> = index.names.iter().cloned().zip(scores).collect();
        sort_ranked(out)
    }

    /// Computes one BM25 term contribution.
    fn score(&self, idf: f64, frequency: usize, length: f64, avg: f64) -> f64 {
        let frequency = usize_to_f64(frequency);
        idf * frequency * (self.k1 + 1.0)
            / (frequency + self.k1 * (1.0 - self.b + self.b * length / avg))
    }

    /// Returns every catalog entry ranked by descending score, name tie-break.
    pub fn scores(&self, query: &str, catalog: &SkillCatalog) -> Vec<(String, f64)> {
        self.rank(query, catalog, false)
    }

    /// Reports whether the configured BM25 parameters use the defaults.
    #[allow(clippy::float_cmp)]
    fn uses_default_bm25(&self) -> bool {
        self.k1 == 1.2 && self.b == 0.75
    }

    /// Selects a skill or abstains for one request.
    pub fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        let ranked = self.rank(query, catalog, self.uses_default_bm25());
        self.decide(&ranked)
    }

    /// Applies threshold and margin rules to a ranking.
    pub fn decide(&self, ranked: &[(String, f64)]) -> Decision {
        let top: Vec<(String, f64)> = ranked
            .iter()
            .take(3)
            .map(|(name, score)| (name.clone(), round_places(*score, 4)))
            .collect();
        let Some((best, first_score)) = ranked.first() else {
            return Decision {
                abstained: true,
                scores: top,
                ..Decision::default()
            };
        };
        if *first_score <= 0.0 {
            return Decision {
                abstained: true,
                scores: top,
                ..Decision::default()
            };
        }
        let second_score = ranked.get(1).map_or(0.0, |(_, score)| *score);
        if *first_score < self.threshold
            || (*first_score - second_score) / *first_score < self.margin
        {
            return Decision {
                abstained: true,
                scores: top,
                ..Decision::default()
            };
        }
        Decision {
            selected: Some(best.clone()),
            scores: top,
            ..Decision::default()
        }
    }
}

impl Selector for LexicalSelector {
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        let ranked = self.rank(query, catalog, self.uses_default_bm25());
        self.decide(&ranked)
    }
}

/// Sorts ranked entries by descending score and ascending name.
fn sort_ranked(mut ranked: Vec<(String, f64)>) -> Vec<(String, f64)> {
    ranked.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    ranked
}

/// Where one loaded prediction row was keyed.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum RowKey {
    /// An identifier-keyed row.
    Id(String),
    /// A query-keyed row recorded without an identifier.
    Query(String),
}

/// Replays recorded raw outputs offline.
///
/// A query or identifier with no recorded output is unknown, not an
/// abstention. `rows` stores direct query lookups while `id_outputs` keeps
/// per-example outputs so repeated query text stays distinguishable.
///
/// Rows may also say what request they answered, in the fields `routing
/// order` records: `dataset`, `catalog`, `arm`, `model` and `requested`.
/// [`PredictionsSelector::provenance`] checks them.
#[derive(Clone, Debug, Default)]
pub struct PredictionsSelector {
    /// Recorded raw outputs keyed by query text.
    pub rows: BTreeMap<String, String>,
    id_outputs: BTreeMap<String, BTreeMap<String, String>>,
    saved: BTreeMap<RowKey, Value>,
}

impl PredictionsSelector {
    /// Creates a selector from recorded query outputs.
    pub fn new<I, K, V>(rows: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let mapped = rows
            .into_iter()
            .map(|(query, output)| (query.as_ref().to_owned(), output.as_ref().to_owned()))
            .collect();
        Self {
            rows: mapped,
            id_outputs: BTreeMap::new(),
            saved: BTreeMap::new(),
        }
    }

    /// Loads predictions from a JSONL file, binding identifiers to examples.
    pub fn load(path: &Path, examples: &[RoutingExample]) -> Result<Self> {
        let mut by_id: BTreeMap<String, String> = BTreeMap::new();
        for example in examples {
            by_id.insert(example.id.clone(), example.query.clone());
        }
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for query in by_id.values() {
            *counts.entry(query.clone()).or_insert(0) += 1;
        }
        let mut replay = Self::default();
        read_bounded_lines(
            path,
            MAX_PREDICTION_FILE_BYTES,
            MAX_LINE_BYTES,
            MAX_ROWS,
            true,
            |_number, line| {
                let value: Value = serde_json::from_str(line)?;
                let Some(object) = value.as_object() else {
                    return Err(RoutingError::Value(
                        "prediction row must be an object".to_owned(),
                    ));
                };
                if object.contains_key("id") {
                    replay.load_id_row(object, &by_id, &counts)?;
                } else {
                    replay.load_query_row(object, &counts)?;
                }
                Ok(())
            },
        )?;
        Ok(replay)
    }

    /// Loads query-keyed predictions without example bindings.
    pub fn load_queries(path: &Path) -> Result<Self> {
        Self::load(path, &[])
    }

    /// Processes one identifier-keyed prediction row.
    fn load_id_row(
        &mut self,
        object: &serde_json::Map<String, Value>,
        by_id: &BTreeMap<String, String>,
        counts: &BTreeMap<String, usize>,
    ) -> Result<()> {
        let id = object
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| RoutingError::Value("prediction id must be a string".to_owned()))?;
        let query = by_id
            .get(id)
            .ok_or_else(|| RoutingError::Value(format!("unknown prediction id '{id}'")))?;
        if let Some(value) = object.get("query")
            && value.as_str() != Some(query.as_str())
        {
            return Err(RoutingError::Value(
                "duplicate or inconsistent prediction".to_owned(),
            ));
        }
        let outputs = self.id_outputs.entry(query.clone()).or_default();
        if outputs.contains_key(id) {
            return Err(RoutingError::Value(
                "duplicate or inconsistent prediction".to_owned(),
            ));
        }
        let output = prediction_output(object)?;
        outputs.insert(id.to_owned(), output.clone());
        self.saved
            .insert(RowKey::Id(id.to_owned()), Value::Object(object.clone()));
        if counts.get(query).copied().unwrap_or(0) > 1 {
            return Ok(());
        }
        self.insert_query_row(query, output)
    }

    /// Processes one query-keyed prediction row.
    fn load_query_row(
        &mut self,
        object: &serde_json::Map<String, Value>,
        counts: &BTreeMap<String, usize>,
    ) -> Result<()> {
        let query = object
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| RoutingError::Value("prediction query must be a string".to_owned()))?;
        if counts.get(query).copied().unwrap_or(0) > 1 {
            return Err(RoutingError::Value(
                "ambiguous prediction for repeated query: supply an id".to_owned(),
            ));
        }
        let output = prediction_output(object)?;
        self.insert_query_row(query, output)?;
        self.saved.insert(
            RowKey::Query(query.to_owned()),
            Value::Object(object.clone()),
        );
        Ok(())
    }

    /// Stores a direct query lookup, rejecting duplicates.
    fn insert_query_row(&mut self, query: &str, output: String) -> Result<()> {
        if self.rows.contains_key(query) {
            return Err(RoutingError::Value(
                "duplicate or inconsistent prediction".to_owned(),
            ));
        }
        self.rows.insert(query.to_owned(), output);
        Ok(())
    }

    /// Refuse scored rows recorded for other requests, another listing, or
    /// mixed arms or models.
    ///
    /// Each matched row may carry the fields `routing order` records:
    /// `dataset`, `catalog`, `arm`, `model` and `requested`. Every supplied
    /// `dataset` or `catalog` digest must equal the scored one, `arm` must
    /// agree across rows, and `requested`, when present, must equal `model`.
    /// The report says which of the digests were recorded; missing
    /// predictions still score as unknown.
    pub fn provenance(&self, examples: &[RoutingExample], catalog: &SkillCatalog) -> Result<Value> {
        let rows: Vec<Value> = examples
            .iter()
            .filter_map(|example| {
                let key = if self.id_outputs.contains_key(&example.query) {
                    RowKey::Id(example.id.clone())
                } else {
                    RowKey::Query(example.query.clone())
                };
                self.saved.get(&key).cloned()
            })
            .collect();
        let identities = [
            ("dataset", RoutingDataset::new(examples.to_vec()).digest()),
            ("catalog", catalog.digest()),
        ];
        let mut report = Map::new();
        for (name, now) in identities {
            let bound = rows.iter().any(|row| row.get(name).is_some());
            report.insert(format!("{name}_bound"), Value::Bool(bound));
            let expected = Value::String(now.clone());
            if bound && rows.iter().any(|row| row.get(name) != Some(&expected)) {
                return Err(RoutingError::Value(format!(
                    "predictions were not all recorded for this {name} ({now})"
                )));
            }
        }
        let arms: Vec<Option<&Value>> = rows
            .iter()
            .map(|row| row.get("arm").filter(|value| !value.is_null()))
            .collect();
        if let Some(first) = arms.first().copied()
            && arms.iter().any(|arm| *arm != first)
        {
            return Err(RoutingError::Value(
                "predictions mix experimental arms".to_owned(),
            ));
        }
        report.insert(
            "arm".to_owned(),
            arms.first()
                .copied()
                .flatten()
                .cloned()
                .unwrap_or(Value::Null),
        );
        report.insert(
            "model".to_owned(),
            trace_model(&rows)?.map_or(Value::Null, Value::String),
        );
        Ok(Value::Object(report))
    }

    /// Replays predictions for a sequence of examples.
    pub fn replay(
        &self,
        examples: &[RoutingExample],
        catalog: &SkillCatalog,
    ) -> Result<Vec<Decision>> {
        self.provenance(examples, catalog)?;
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut decisions = Vec::with_capacity(examples.len());
        for example in examples {
            let query = &example.query;
            if self.rows.contains_key(query)
                && !self.id_outputs.contains_key(query)
                && !seen.insert(query.clone())
            {
                return Err(RoutingError::Value(
                    "ambiguous prediction for repeated query: supply an id".to_owned(),
                ));
            }
            decisions.push(self.for_example(example, catalog));
        }
        Ok(decisions)
    }

    /// Returns the decision for one example.
    fn for_example(&self, example: &RoutingExample, catalog: &SkillCatalog) -> Decision {
        if let Some(outputs) = self.id_outputs.get(&example.query) {
            return Self::recorded(outputs, &example.id, catalog);
        }
        self.predict(&example.query, catalog)
    }

    /// Returns the decision for one query.
    fn predict(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        Self::recorded(&self.rows, query, catalog)
    }

    /// Returns a recorded decision marked as replayed evidence.
    fn recorded(rows: &BTreeMap<String, String>, key: &str, catalog: &SkillCatalog) -> Decision {
        rows.get(key).map_or_else(
            || Decision::rejection("<missing prediction>").mark_replayed(),
            |output| parse_selection(output, catalog).mark_replayed(),
        )
    }

    /// Selects a skill or reports the missing prediction.
    pub fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        self.predict(query, catalog)
    }
}

impl Selector for PredictionsSelector {
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        self.predict(query, catalog)
    }

    fn replay_batch(
        &self,
        examples: &[RoutingExample],
        catalog: &SkillCatalog,
    ) -> Option<Result<Vec<Decision>>> {
        Some(self.replay(examples, catalog))
    }

    fn is_predictions_selector(&self) -> bool {
        true
    }
}

/// Extracts the raw output string from a prediction row.
fn prediction_output(object: &serde_json::Map<String, Value>) -> Result<String> {
    object
        .get("output")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| RoutingError::Value("prediction output must be a string".to_owned()))
}

/// Builds the shared selection prompt for one request and catalog.
pub fn selection_prompt(query: &str, catalog: &SkillCatalog) -> String {
    format!(
        "Pick the single skill whose description best matches the request, or answer NONE \
         if no skill applies. Reply with the exact skill name only.\n\nSkills:\n{}\n\nRequest: {query}\nSkill:",
        catalog.listing()
    )
}

/// Selector backed by a text completion closure and strict parsing.
pub struct TextSelector<F> {
    complete: F,
}

impl<F> TextSelector<F>
where
    F: Fn(&str) -> String,
{
    /// Wraps a completion closure.
    pub fn new(complete: F) -> Self {
        Self { complete }
    }

    /// Builds the prompt, calls the closure, and parses the response.
    fn decide(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        let prompt = selection_prompt(query, catalog);
        parse_selection(&(self.complete)(&prompt), catalog)
    }

    /// Selects a skill or reports the parsed response.
    pub fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        self.decide(query, catalog)
    }
}

impl<F> Selector for TextSelector<F>
where
    F: Fn(&str) -> String,
{
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        self.decide(query, catalog)
    }
}

/// Wraps a text completion closure into a strictly parsed selector.
pub fn text_selector<F>(complete: F) -> TextSelector<F>
where
    F: Fn(&str) -> String,
{
    TextSelector::new(complete)
}

/// Seeded chance baseline with a configurable abstention probability.
pub struct RandomSelector {
    state: RefCell<PyRandom>,
    /// Probability of abstaining instead of selecting a skill.
    pub abstain_rate: f64,
}

impl Default for RandomSelector {
    fn default() -> Self {
        Self::new(0, 0.2)
    }
}

impl RandomSelector {
    /// Creates a seeded selector with the given abstention rate.
    pub fn new(seed: i64, abstain_rate: f64) -> Self {
        Self {
            state: RefCell::new(PyRandom::from_seed_i64(seed)),
            abstain_rate,
        }
    }

    /// Draws an abstention or a uniformly chosen sorted catalog name.
    fn draw(&self, catalog: &SkillCatalog) -> Decision {
        let mut state = self.state.borrow_mut();
        if state.random() < self.abstain_rate {
            return Decision::abstain();
        }
        let names = catalog.names();
        if names.is_empty() {
            return Decision::abstain();
        }
        let count = u64::try_from(names.len()).unwrap_or(u64::MAX);
        let Ok(index) = state.randbelow(count) else {
            return Decision::abstain();
        };
        let Ok(index) = usize::try_from(index) else {
            return Decision::abstain();
        };
        match names.into_iter().nth(index) {
            Some(name) => Decision::select(name),
            None => Decision::abstain(),
        }
    }

    /// Selects a skill or abstains for one request.
    pub fn select(&self, _query: &str, catalog: &SkillCatalog) -> Decision {
        self.draw(catalog)
    }
}

impl Selector for RandomSelector {
    fn select(&self, _query: &str, catalog: &SkillCatalog) -> Decision {
        self.draw(catalog)
    }
}
