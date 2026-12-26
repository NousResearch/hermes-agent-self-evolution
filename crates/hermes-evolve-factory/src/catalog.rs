//! Joint skill-catalog optimization benchmark on top of factory search.
//!
//! Protocol: freeze a lexical router calibrated on dev, discover sparse
//! token-neutral edit slots from train confusions only, run the four search
//! methods on the same paired seeds and grade budget, select a method and a
//! seed-free consensus on dev, then freeze among original, handwritten, and
//! search candidates. The test split is never visible here.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use serde_json::Value;

use crate::grade_reuse::{GradeReuse, supports as supports_grade_reuse};
use crate::json::{DumpOptions, PyJson, digest_pyjson, dump_python, round_f64, true_divide};
use crate::query_cache::{QueryCache, QueryView, supports};
use crate::routing::validate_candidate;
use crate::routing::{
    Decision, LexicalSelector, RoutingDataset, RoutingExample, STOP_WORDS, Selector, SkillCatalog,
    SkillEntry, calibrate_lexical, check_integrity, check_integrity_with, is_correct, tokenize,
};
use crate::search::{HistoryRow, Loss, SearchConfig, replay_result, search};
use crate::{FactoryError, Result};

/// Search methods compared by the catalog benchmark, in reference order.
pub const METHODS: [&str; 4] = ["archive", "random", "hill", "walk"];
/// Maximum options retained per discovered edit slot.
pub const MAX_OPTIONS: usize = 6;
/// Sparsity contract: more active slots than this is a witnessed violation.
pub const MAX_EDITS: usize = 8;

/// Exploratory handwritten comparator descriptions.
pub const HANDWRITTEN_ENTRIES: [(&str, &str); 19] = [
    (
        "apple-notes",
        "Mac Notes app (memo CLI): create, search, edit notes.",
    ),
    (
        "imessage",
        "Text people: send/read iMessage/SMS on Mac via imsg.",
    ),
    (
        "computer-use",
        "Click, type and operate desktop GUI apps on screen.",
    ),
    (
        "ascii-video",
        "Video clip to text-character ASCII art animation/GIF.",
    ),
    (
        "baoyu-infographic",
        "Infographics: visual one-pager, data poster (信息图).",
    ),
    (
        "humanizer",
        "Rewrite text that sounds like AI: strip AI-isms, add voice.",
    ),
    (
        "manim-video",
        "Manim math animations: 3Blue1Brown proofs, algorithms.",
    ),
    (
        "songwriting-and-ai-music",
        "Write song lyrics, chorus; Suno AI music prompts.",
    ),
    (
        "maps",
        "Routes, drive time, distance, POIs, geocode via OSM/OSRM.",
    ),
    (
        "meeting-action-items",
        "Meeting notes/minutes to decisions, owners, tickets.",
    ),
    (
        "microsoft-office",
        "Word, Excel spreadsheet, PowerPoint files: create, edit.",
    ),
    (
        "product-price-monitor",
        "Watch product/flight prices; alert when price drops.",
    ),
    (
        "weekly-review-planning",
        "Weekly review: reset, stalled work, plan coming week.",
    ),
    (
        "arxiv",
        "Search arXiv papers/preprints by topic, author, or ID.",
    ),
    (
        "competitor-news-monitor",
        "Keep tabs on named companies' news; cited digests.",
    ),
    (
        "grounded-citations",
        "Back up claims with cited, verifiable source links.",
    ),
    (
        "codebase-inspection",
        "Count lines of code by language in a repo (pygount).",
    ),
    (
        "systematic-debugging",
        "Root-cause debugging of failing/flaky bugs before fixes.",
    ),
    (
        "spike",
        "Quick throwaway prototype testing whether an idea works.",
    ),
];

/// Handwritten comparator keyed by catalog skill name.
pub static HANDWRITTEN: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
    HANDWRITTEN_ENTRIES
        .iter()
        .map(|(name, description)| ((*name).to_owned(), (*description).to_owned()))
        .collect()
});

/// Compatibility no-op: routing is embedded in this pure-Rust crate.
pub fn attach_routing(_routing_root: Option<&Path>) -> Result<()> {
    Ok(())
}

/// One ASCII alphanumeric word span using code-point offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordSpan {
    /// Matched word text.
    pub word: String,
    /// Start code-point index.
    pub start: usize,
    /// End code-point index.
    pub end: usize,
}

/// Return `[A-Za-z0-9]+` word spans with reference code-point offsets.
pub fn spans(text: &str) -> Vec<WordSpan> {
    raw_word_spans(text)
        .into_iter()
        .map(|(word, start, end, _, _)| WordSpan { word, start, end })
        .collect()
}

type RawSpan = (String, usize, usize, usize, usize);

fn raw_word_spans(text: &str) -> Vec<RawSpan> {
    let mut output = Vec::new();
    let mut active_word = String::new();
    let mut active_start_char = 0_usize;
    let mut active_start_byte = 0_usize;
    let mut in_word = false;
    let mut char_index = 0_usize;
    for (byte_index, character) in text.char_indices() {
        if character.is_ascii_alphanumeric() {
            if !in_word {
                in_word = true;
                active_word.clear();
                active_start_char = char_index;
                active_start_byte = byte_index;
            }
            active_word.push(character);
        } else if in_word {
            output.push((
                std::mem::take(&mut active_word),
                active_start_char,
                char_index,
                active_start_byte,
                byte_index,
            ));
            in_word = false;
        }
        char_index += 1;
    }
    if in_word {
        output.push((
            active_word,
            active_start_char,
            char_index,
            active_start_byte,
            text.len(),
        ));
    }
    output
}

/// Apply one `(skill, old, new)` edit; `None` if `old` is absent.
pub fn apply_edit<A: AsRef<str>, B: AsRef<str>, C: AsRef<str>>(
    description: &str,
    edit: &(A, B, C),
) -> Option<String> {
    let old = edit.1.as_ref();
    let new = edit.2.as_ref();
    for (word, _, _, byte_start, byte_end) in raw_word_spans(description) {
        if word.to_ascii_lowercase() == old {
            if !new.is_empty() {
                let mut output = String::with_capacity(description.len() + new.len());
                output.push_str(&description[..byte_start]);
                output.push_str(new);
                output.push_str(&description[byte_end..]);
                return Some(output);
            }
            let mut output = String::with_capacity(description.len());
            output.push_str(&description[..byte_start]);
            output.push_str(&description[byte_end..]);
            return Some(cleanup_deletion(&output));
        }
    }
    None
}

fn cleanup_deletion(text: &str) -> String {
    // re.sub(r'\s+([,.;:)])', r'\1', out)
    let mut first = String::new();
    let mut whitespace = String::new();
    for character in text.chars() {
        if character.is_whitespace() {
            whitespace.push(character);
        } else if matches!(character, ',' | '.' | ';' | ':' | ')') {
            whitespace.clear();
            first.push(character);
        } else {
            if !whitespace.is_empty() {
                first.push_str(&whitespace);
                whitespace.clear();
            }
            first.push(character);
        }
    }
    first.push_str(&whitespace);
    // re.sub(r'\s{2,}', ' ', out).strip()
    let mut second = String::new();
    let mut run = String::new();
    for character in first.chars() {
        if character.is_whitespace() {
            run.push(character);
        } else {
            let count = run.chars().count();
            if count >= 2 {
                second.push(' ');
            } else if count == 1 {
                second.push_str(&run);
            }
            run.clear();
            second.push(character);
        }
    }
    let count = run.chars().count();
    if count >= 2 {
        second.push(' ');
    } else if count == 1 {
        second.push_str(&run);
    }
    second.trim().to_owned()
}

fn casefold(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            'ß' | 'ẞ' => output.push_str("ss"),
            'İ' => {
                output.push('i');
                output.push('\u{307}');
            }
            'ſ' => output.push('s'),
            'ς' => output.push('σ'),
            'µ' => output.push('μ'),
            other => {
                for lower in other.to_lowercase() {
                    output.push(lower);
                }
            }
        }
    }
    output
}

fn casefold_words(text: &str) -> Vec<String> {
    let folded = casefold(text);
    let mut words = Vec::new();
    let mut current = String::new();
    for character in folded.chars() {
        if character.is_alphanumeric() || character == '_' {
            current.push(character);
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// Validate that a dataset contains only one split with unique requests and IDs.
pub fn check_examples(dataset: &RoutingDataset, split: &str) -> Result<()> {
    let mut seen: HashSet<Vec<String>> = HashSet::new();
    let mut ids: HashSet<String> = HashSet::new();
    for example in &dataset.examples {
        if example.split != split {
            return Err(FactoryError::Value(format!(
                "expected only {split} examples"
            )));
        }
        let key = casefold_words(&example.query);
        if key.is_empty() || seen.contains(&key) || ids.contains(&example.id) {
            return Err(FactoryError::Value(format!(
                "empty or duplicate {split} request or ID: {}",
                example.id
            )));
        }
        seen.insert(key);
        ids.insert(example.id.clone());
    }
    Ok(())
}

/// One discovered sparse catalog edit slot.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EditSlot {
    /// Source example ID.
    pub source: String,
    /// `boost` or `suppress`.
    pub kind: String,
    /// Target skill name.
    pub skill: String,
    /// Ordered `(skill, old, new)` options; gene 0 is the no-op.
    pub options: Vec<(String, String, String)>,
}

impl EditSlot {
    /// Encode in reference dictionary order.
    pub fn to_pyjson(&self) -> PyJson {
        let options = PyJson::Array(
            self.options
                .iter()
                .map(|(skill, old, new)| {
                    PyJson::Array(vec![
                        PyJson::String(skill.clone()),
                        PyJson::String(old.clone()),
                        PyJson::String(new.clone()),
                    ])
                })
                .collect(),
        );
        PyJson::object(vec![
            ("source", PyJson::String(self.source.clone())),
            ("kind", PyJson::String(self.kind.clone())),
            ("skill", PyJson::String(self.skill.clone())),
            ("options", options),
        ])
    }

    /// Convert to a `serde_json` value.
    pub fn to_value(&self) -> Result<Value> {
        self.to_pyjson().to_value()
    }
}

/// Discover edit slots from train confusion pairs only.
pub fn discover<S: Selector + ?Sized>(
    catalog: &SkillCatalog,
    train: &RoutingDataset,
    selector: &S,
) -> Result<Vec<EditSlot>> {
    check_examples(train, "train")?;
    let mut document_frequency: HashMap<String, u64> = HashMap::new();
    for entry in &catalog.entries {
        let mut unique: HashSet<String> = HashSet::new();
        for span in spans(&entry.description) {
            unique.insert(span.word.to_ascii_lowercase());
        }
        for word in unique {
            *document_frequency.entry(word).or_insert(0) += 1;
        }
    }
    let decisions: Vec<Decision> = train
        .examples
        .iter()
        .map(|example| selector.select(&example.query, catalog))
        .collect();
    let mut slots = Vec::new();
    for (example, decision) in train.examples.iter().zip(decisions.iter()) {
        if is_correct(example, decision) {
            continue;
        }
        let mut query_words = Vec::new();
        let mut query_seen = HashSet::new();
        for span in spans(&example.query) {
            let word = span.word.to_ascii_lowercase();
            if !query_seen.insert(word.clone()) {
                continue;
            }
            if STOP_WORDS.contains(&word.as_str()) || word.len() < 3 {
                continue;
            }
            query_words.push(word);
        }
        let mut query_stems = HashSet::new();
        for word in &query_words {
            let tokens = tokenize(word);
            if let Some(first) = tokens.first() {
                query_stems.insert(first.clone());
            }
        }
        if let Some(expected) = example.expected.as_deref()
            && !expected.is_empty()
        {
            let entry = catalog.get(expected).ok_or_else(|| {
                FactoryError::Value(format!("unknown expected skill: {expected}"))
            })?;
            let combined = format!("{} {}", entry.description, entry.name.replace('-', " "));
            let have: HashSet<String> = tokenize(&combined).into_iter().collect();
            let mut new_words: Vec<String> = query_words
                .iter()
                .filter(|word| {
                    let tokens = tokenize(word.as_str());
                    !tokens.is_empty() && !have.contains(&tokens[0])
                })
                .cloned()
                .collect();
            let frequency = |word: &String| *document_frequency.get(word).unwrap_or(&0);
            new_words.sort_by(|left, right| {
                frequency(left)
                    .cmp(&frequency(right))
                    .then_with(|| right.len().cmp(&left.len()))
                    .then_with(|| left.cmp(right))
            });
            new_words.truncate(3);
            let name_stems: HashSet<String> = tokenize(&entry.name.replace('-', " "))
                .into_iter()
                .collect();
            let excluded: HashSet<String> = name_stems.union(&query_stems).cloned().collect();
            let mut old_set: HashSet<String> = HashSet::new();
            for span in spans(&entry.description) {
                let word = span.word.to_ascii_lowercase();
                let tokens: HashSet<String> = tokenize(&word).into_iter().collect();
                if tokens.is_disjoint(&excluded) {
                    old_set.insert(word);
                }
            }
            let mut olds: Vec<String> = old_set.into_iter().collect();
            olds.sort_by(|left, right| {
                frequency(right)
                    .cmp(&frequency(left))
                    .then_with(|| right.len().cmp(&left.len()))
                    .then_with(|| left.cmp(right))
            });
            let mut options: Vec<(String, String, String)> = Vec::new();
            for new_word in &new_words {
                let mut taken = 0_usize;
                for old_word in &olds {
                    if old_word.len() >= new_word.len() {
                        options.push((entry.name.clone(), old_word.clone(), new_word.clone()));
                        taken += 1;
                        if taken >= 2 {
                            break;
                        }
                    }
                }
            }
            if !options.is_empty() {
                options.truncate(MAX_OPTIONS);
                slots.push(EditSlot {
                    source: example.id.clone(),
                    kind: "boost".to_owned(),
                    skill: entry.name.clone(),
                    options,
                });
            }
        }
        if let Some(selected) = decision.selected.as_deref()
            && !selected.is_empty()
            && Some(selected) != example.expected.as_deref()
        {
            let predicted = catalog.get(selected).ok_or_else(|| {
                FactoryError::Value(format!("unknown selected skill: {selected}"))
            })?;
            let mut hits = Vec::new();
            for span in spans(&predicted.description) {
                let word = span.word.to_ascii_lowercase();
                let tokens: HashSet<String> = tokenize(&word).into_iter().collect();
                if !tokens.is_disjoint(&query_stems) {
                    hits.push(word);
                }
            }
            let mut seen = HashSet::new();
            let mut options = Vec::new();
            for word in hits {
                if seen.insert(word.clone()) {
                    options.push((predicted.name.clone(), word, String::new()));
                    if options.len() >= MAX_OPTIONS {
                        break;
                    }
                }
            }
            if !options.is_empty() {
                slots.push(EditSlot {
                    source: example.id.clone(),
                    kind: "suppress".to_owned(),
                    skill: predicted.name.clone(),
                    options,
                });
            }
        }
    }
    Ok(slots)
}

/// Convert policy genes into a candidate catalog; `None` on a contract violation.
pub fn build(catalog: &SkillCatalog, slots: &[EditSlot], policy: &[u64]) -> Option<SkillCatalog> {
    if policy.iter().filter(|gene| **gene != 0).count() > MAX_EDITS {
        return None;
    }
    let mut descriptions: HashMap<String, String> = HashMap::new();
    for (slot, gene) in slots.iter().zip(policy.iter()) {
        if *gene == 0 {
            continue;
        }
        let index = usize::try_from(*gene - 1).ok()?;
        let edit = slot.options.get(index)?;
        let base_description = catalog.get(&edit.0)?.description.clone();
        let current = descriptions
            .get(&edit.0)
            .cloned()
            .unwrap_or(base_description);
        let next = apply_edit(
            &current,
            &(edit.0.as_str(), edit.1.as_str(), edit.2.as_str()),
        )?;
        if next.trim().is_empty() {
            return None;
        }
        descriptions.insert(edit.0.clone(), next);
    }
    let candidate = catalog.with_descriptions(&descriptions).ok()?;
    if !validate_candidate(catalog, &candidate, 500).is_empty() {
        return None;
    }
    if candidate.token_cost() > catalog.token_cost() {
        return None;
    }
    Some(candidate)
}

/// Memoized grader turning policy genes into train losses.
pub struct CatalogGrader<'a, S: Selector + ?Sized> {
    catalog: &'a SkillCatalog,
    slots: &'a [EditSlot],
    by_id: HashMap<String, &'a RoutingExample>,
    selector: &'a S,
    memo: HashMap<Vec<u64>, Option<SkillCatalog>>,
    query_cache: Option<&'a QueryCache<'a>>,
    views: HashMap<Vec<u64>, QueryView>,
    memo_limit: usize,
    views_limit: usize,
}

/// Candidate memo capacity before the candidate memo and views are dropped.
pub const MAX_GRADER_MEMO: usize = 100_000;
/// Per-policy view capacity before the view map is dropped.
pub const MAX_GRADER_VIEWS: usize = 4_096;

impl<'a, S: Selector + ?Sized> CatalogGrader<'a, S> {
    /// Construct a grader over the train-only dataset.
    pub fn new(
        catalog: &'a SkillCatalog,
        slots: &'a [EditSlot],
        dataset: &'a RoutingDataset,
        selector: &'a S,
    ) -> Result<Self> {
        check_examples(dataset, "train")?;
        let by_id = dataset
            .examples
            .iter()
            .map(|example| (example.id.clone(), example))
            .collect();
        Ok(Self {
            catalog,
            slots,
            by_id,
            selector,
            memo: HashMap::new(),
            query_cache: None,
            views: HashMap::new(),
            memo_limit: MAX_GRADER_MEMO,
            views_limit: MAX_GRADER_VIEWS,
        })
    }

    /// Override both cache capacities for a bounded regression check.
    #[cfg(test)]
    fn set_cache_limits(&mut self, memo_limit: usize, views_limit: usize) {
        self.memo_limit = memo_limit;
        self.views_limit = views_limit;
    }

    /// Grade one policy against one train example ID.
    ///
    /// With a query cache attached, only the routing decision comes from the
    /// cache; the loss is always scored against this example's own label.
    #[allow(clippy::cognitive_complexity)]
    pub fn grade(&mut self, policy: &[u64], task: &str) -> Result<Option<Loss>> {
        let Self {
            catalog,
            slots,
            by_id,
            selector,
            memo,
            query_cache,
            views,
            memo_limit,
            views_limit,
        } = self;
        if !memo.contains_key(policy) {
            if memo.len() >= *memo_limit {
                memo.clear();
                views.clear();
            }
            let built = build(catalog, slots, policy);
            memo.insert(policy.to_vec(), built);
        }
        let Some(candidate) = memo.get(policy).and_then(|entry| entry.as_ref()) else {
            return Ok(None);
        };
        let example = *by_id
            .get(task)
            .ok_or_else(|| FactoryError::Value(format!("missing task {task}")))?;
        let decision = match query_cache {
            None => selector.select(&example.query, candidate),
            Some(cache) => {
                if !views.contains_key(policy) {
                    if views.len() >= *views_limit {
                        views.clear();
                    }
                    let view = cache.view(candidate)?;
                    views.insert(policy.to_vec(), view);
                }
                let Some(view) = views.get_mut(policy) else {
                    return Err(FactoryError::Value(
                        "missing query cache view for policy".to_owned(),
                    ));
                };
                cache.decide(view, &example.query)?
            }
        };
        let loss = i128::from(!is_correct(example, &decision));
        Ok(Some(Loss::Int(loss)))
    }
}

impl<'a> CatalogGrader<'a, LexicalSelector> {
    /// Construct a grader whose routing decisions come from a shared cache.
    ///
    /// The cache must belong to the same base catalog and selector; losses
    /// still score against each example's own label.
    pub fn with_query_cache(
        catalog: &'a SkillCatalog,
        slots: &'a [EditSlot],
        dataset: &'a RoutingDataset,
        selector: &'a LexicalSelector,
        query_cache: &'a QueryCache<'a>,
    ) -> Result<Self> {
        if !std::ptr::eq(query_cache.catalog(), catalog)
            || !std::ptr::eq(query_cache.selector(), selector)
        {
            return Err(FactoryError::Value(
                "query cache belongs to another catalog or selector".to_owned(),
            ));
        }
        let mut grader = CatalogGrader::new(catalog, slots, dataset, selector)?;
        grader.query_cache = Some(query_cache);
        Ok(grader)
    }
}

/// Build a memoized grader over the train-only dataset.
pub fn make_grader<'a, S: Selector + ?Sized>(
    catalog: &'a SkillCatalog,
    slots: &'a [EditSlot],
    dataset: &'a RoutingDataset,
    selector: &'a S,
) -> Result<CatalogGrader<'a, S>> {
    CatalogGrader::new(catalog, slots, dataset, selector)
}

/// Build a memoized grader whose decisions come from a shared query cache.
pub fn make_cached_grader<'a>(
    catalog: &'a SkillCatalog,
    slots: &'a [EditSlot],
    dataset: &'a RoutingDataset,
    selector: &'a LexicalSelector,
    query_cache: &'a QueryCache<'a>,
) -> Result<CatalogGrader<'a, LexicalSelector>> {
    CatalogGrader::with_query_cache(catalog, slots, dataset, selector, query_cache)
}

/// Crossover outcome counters describing one search history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrossoverAudit {
    /// Scored crossover children.
    pub scored: u64,
    /// Crossover attempts stopped by contract violations.
    pub refuted: u64,
    /// Pairs whose improvements nest, including equality.
    pub nested: u64,
    /// Nested pairs whose child beat both parents.
    pub nested_wins: u64,
    /// Children passing more training tasks than either parent.
    pub count_wins: u64,
    /// Children retaining every pass of each parent.
    pub preserving_wins: u64,
    /// Children losing at least one task both parents passed.
    pub shared_pass_losses: u64,
}

impl CrossoverAudit {
    /// Encode in reference dictionary order.
    pub fn to_pyjson(&self) -> PyJson {
        PyJson::object(vec![
            ("scored", PyJson::Int(i128::from(self.scored))),
            ("refuted", PyJson::Int(i128::from(self.refuted))),
            ("nested", PyJson::Int(i128::from(self.nested))),
            ("nested_wins", PyJson::Int(i128::from(self.nested_wins))),
            ("count_wins", PyJson::Int(i128::from(self.count_wins))),
            (
                "preserving_wins",
                PyJson::Int(i128::from(self.preserving_wins)),
            ),
            (
                "shared_pass_losses",
                PyJson::Int(i128::from(self.shared_pass_losses)),
            ),
        ])
    }
}

fn loss_truthy(loss: &Loss) -> bool {
    match loss {
        Loss::Int(value) => *value != 0,
        Loss::Float(value) => *value != 0.0,
    }
}

fn proper_subset(child: &HashSet<usize>, parent: &HashSet<usize>) -> bool {
    child.is_subset(parent) && child.len() < parent.len()
}

/// Describe binary train outcomes after search; never use refutations as task scores.
pub fn crossover_audit(history: &[HistoryRow]) -> Result<CrossoverAudit> {
    let mut counts = CrossoverAudit::default();
    let mut failures: HashMap<Vec<u64>, HashSet<usize>> = HashMap::new();
    for row in history {
        let cross = row.op == "cross";
        if row.status != "scored" {
            counts.refuted += u64::from(cross);
            continue;
        }
        let child: HashSet<usize> = row
            .losses
            .iter()
            .enumerate()
            .filter(|(_, loss)| loss.as_ref().is_some_and(loss_truthy))
            .map(|(index, _)| index)
            .collect();
        failures.insert(row.genes.clone(), child.clone());
        if !cross {
            continue;
        }
        let [first, second] = row.parents.as_slice() else {
            return Err(FactoryError::Value(
                "crossover rows must name two parents".to_owned(),
            ));
        };
        let parent = |genes: &[u64]| {
            failures
                .get(genes)
                .cloned()
                .ok_or_else(|| FactoryError::Value("missing crossover parent".to_owned()))
        };
        let a = parent(first)?;
        let b = parent(second)?;
        let baseline = history
            .first()
            .and_then(|first_row| failures.get(&first_row.genes))
            .cloned()
            .ok_or_else(|| FactoryError::Value("missing crossover baseline".to_owned()))?;
        let left: HashSet<usize> = baseline.difference(&a).copied().collect();
        let right: HashSet<usize> = baseline.difference(&b).copied().collect();
        let nested = left.is_subset(&right) || right.is_subset(&left);
        let wins = child.len() < a.len().min(b.len());
        counts.scored += 1;
        counts.nested += u64::from(nested);
        counts.nested_wins += u64::from(nested && wins);
        counts.count_wins += u64::from(wins);
        counts.preserving_wins += u64::from(proper_subset(&child, &a) && proper_subset(&child, &b));
        counts.shared_pass_losses += u64::from(
            child
                .iter()
                .any(|index| !a.contains(index) && !b.contains(index)),
        );
    }
    Ok(counts)
}

/// Exact two-sided paired sign-test p-value.
pub fn sign_p(wins: u64, losses: u64) -> f64 {
    let trials = wins + losses;
    if trials == 0 {
        return 1.0;
    }
    let tail = wins.min(losses);
    let mut sum = BigInt::zero();
    let mut term = BigInt::one();
    for index in 0..=tail {
        sum += term.clone();
        if index < tail {
            term = term * BigInt::from(trials - index) / BigInt::from(index + 1);
        }
    }
    let numerator = sum * BigInt::from(2);
    let shift = usize::try_from(trials).unwrap_or(0);
    let denominator = BigInt::one() << shift;
    let ratio = BigRational::new(numerator, denominator)
        .to_f64()
        .unwrap_or(0.0);
    let capped = if ratio > 1.0 { 1.0 } else { ratio };
    round_f64(capped, 6)
}

/// Paired dev-hit comparison summary.
#[derive(Clone, Debug, PartialEq)]
pub struct PairedStats {
    /// Mean difference per example, rounded to four decimals.
    pub mean_diff: f64,
    /// Seeds where the first arm scored higher.
    pub wins: u64,
    /// Seeds where the first arm scored lower.
    pub losses: u64,
    /// Seeds with equal dev hits.
    pub ties: u64,
    /// Exact paired sign-test p-value.
    pub sign_p: f64,
}

impl PairedStats {
    /// Encode in reference dictionary order.
    pub fn to_pyjson(&self) -> PyJson {
        PyJson::object(vec![
            ("mean_diff", PyJson::Float(self.mean_diff)),
            ("wins", PyJson::Int(i128::from(self.wins))),
            ("losses", PyJson::Int(i128::from(self.losses))),
            ("ties", PyJson::Int(i128::from(self.ties))),
            ("sign_p", PyJson::Float(self.sign_p)),
        ])
    }
}

/// Paired comparison over equal-length per-seed hit lists.
pub fn paired(left: &[i64], right: &[i64], n: usize) -> PairedStats {
    let length = left.len().min(right.len());
    let mut total = 0_i128;
    let mut wins = 0_u64;
    let mut losses = 0_u64;
    for index in 0..length {
        let difference = i128::from(left[index]) - i128::from(right[index]);
        total += difference;
        if difference > 0 {
            wins += 1;
        } else if difference < 0 {
            losses += 1;
        }
    }
    let count = u64::try_from(length).unwrap_or(u64::MAX);
    let ties = count - wins - losses;
    let denominator = i128::try_from(n)
        .unwrap_or(i128::MAX)
        .saturating_mul(i128::from(count));
    let mean_diff = if denominator == 0 {
        0.0
    } else {
        round_f64(true_divide(total, denominator), 4)
    };
    PairedStats {
        mean_diff,
        wins,
        losses,
        ties,
        sign_p: sign_p(wins, losses),
    }
}

/// Count correct selector decisions over a dataset.
pub fn hits<S: Selector + ?Sized>(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    selector: &S,
) -> u64 {
    dataset
        .examples
        .iter()
        .filter(|example| {
            let decision = selector.select(&example.query, catalog);
            is_correct(example, &decision)
        })
        .count() as u64
}

/// Select a method by total dev hits; ties favor the simpler search.
pub fn select_method<S: BuildHasher>(
    dev_by: &HashMap<String, Vec<i64>, S>,
) -> Result<&'static str> {
    let mut best: Option<&'static str> = None;
    let mut best_total = 0_i128;
    for method in ["random", "walk", "hill", "archive"] {
        let values = dev_by
            .get(method)
            .ok_or_else(|| FactoryError::Value(format!("missing method {method}")))?;
        let total = values
            .iter()
            .try_fold(0_i128, |accumulator, value| {
                accumulator.checked_add(i128::from(*value))
            })
            .ok_or_else(|| FactoryError::Value("dev hits overflow".to_owned()))?;
        if best.is_none() || total > best_total {
            best = Some(method);
            best_total = total;
        }
    }
    best.ok_or_else(|| FactoryError::Value("no methods to compare".to_owned()))
}

/// Map skill name to changed description between two catalogs.
pub fn changed_descriptions(
    base: &SkillCatalog,
    candidate: &SkillCatalog,
) -> BTreeMap<String, String> {
    let mut output = BTreeMap::new();
    for (left, right) in base.entries.iter().zip(candidate.entries.iter()) {
        if left.description != right.description {
            output.insert(left.name.clone(), right.description.clone());
        }
    }
    output
}

fn descriptions_pyjson(descriptions: &BTreeMap<String, String>) -> PyJson {
    PyJson::Object(
        descriptions
            .iter()
            .map(|(name, description)| (name.clone(), PyJson::String(description.clone())))
            .collect(),
    )
}

struct RunRow {
    seed: i64,
    winner: Vec<u64>,
    calls: u64,
    stop: String,
    scored: u64,
    attempts: u64,
    niches: u64,
    edits: u64,
    train_hits: u64,
    dev_hits: u64,
    train: f64,
    dev: f64,
    commitment: String,
    crossover: CrossoverAudit,
}

impl RunRow {
    fn to_pyjson(&self) -> PyJson {
        PyJson::object(vec![
            ("seed", PyJson::Int(i128::from(self.seed))),
            (
                "winner",
                PyJson::Array(
                    self.winner
                        .iter()
                        .map(|gene| PyJson::Int(i128::from(*gene)))
                        .collect(),
                ),
            ),
            ("calls", PyJson::Int(i128::from(self.calls))),
            ("stop", PyJson::String(self.stop.clone())),
            ("scored", PyJson::Int(i128::from(self.scored))),
            ("attempts", PyJson::Int(i128::from(self.attempts))),
            ("niches", PyJson::Int(i128::from(self.niches))),
            ("edits", PyJson::Int(i128::from(self.edits))),
            ("train_hits", PyJson::Int(i128::from(self.train_hits))),
            ("dev_hits", PyJson::Int(i128::from(self.dev_hits))),
            ("train", PyJson::Float(self.train)),
            ("dev", PyJson::Float(self.dev)),
            ("commitment", PyJson::String(self.commitment.clone())),
            ("crossover", self.crossover.to_pyjson()),
        ])
    }
}

/// Result of [`develop`]: report dictionary, frozen catalog, and selector.
#[derive(Clone, Debug)]
pub struct DevelopResult {
    /// Report dictionary matching the reference JSON.
    pub report: Value,
    /// Frozen catalog chosen by dev.
    pub frozen_catalog: SkillCatalog,
    /// Calibrated lexical selector used by the run.
    pub selector: LexicalSelector,
}

/// Validate the seed list before any routing or catalog work.
pub fn validate_seeds(seeds: &[i64]) -> Result<()> {
    if seeds.is_empty() {
        return Err(FactoryError::Value(
            "need nonempty integer seeds with distinct absolute values".to_owned(),
        ));
    }
    let mut absolute = HashSet::new();
    for &seed in seeds {
        if !absolute.insert(seed.unsigned_abs()) {
            return Err(FactoryError::Value(
                "need nonempty integer seeds with distinct absolute values".to_owned(),
            ));
        }
    }
    Ok(())
}

fn fmean(values: impl Iterator<Item = u64>) -> f64 {
    let mut total = 0.0_f64;
    let mut count = 0_u64;
    for value in values {
        total += value as f64;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// Optional development-time behaviours of one `develop` call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DevelopOptions {
    /// Share one incremental decision cache across this call's search graders.
    ///
    /// The report is unchanged, field for field; replay keeps the public
    /// grader and unsupported selectors fall back to it.
    pub query_cache: bool,
    /// Reuse complete candidate losses across this call's seeds and methods.
    ///
    /// Replay always uses a fresh public grader. The report and search budgets
    /// are unchanged, and unsupported selectors fall back to full grading.
    pub reuse_grades: bool,
    /// Replay every search seed with a fresh public grader.
    ///
    /// The default replays only the first seed of each method. A successful
    /// full run adds `replayed_seeds` to the report.
    pub replay_all: bool,
}

/// Run development up to the frozen winner; never receives the test split.
pub fn develop<S: BuildHasher>(
    catalog: &SkillCatalog,
    train: &RoutingDataset,
    dev: &RoutingDataset,
    seeds: &[i64],
    policies: u64,
    handwritten: Option<&HashMap<String, String, S>>,
) -> Result<DevelopResult> {
    develop_with_options(
        catalog,
        train,
        dev,
        seeds,
        policies,
        handwritten,
        DevelopOptions::default(),
    )
}

/// Run development with explicit cache, grade-reuse, and replay options.
pub fn develop_with_options<S: BuildHasher>(
    catalog: &SkillCatalog,
    train: &RoutingDataset,
    dev: &RoutingDataset,
    seeds: &[i64],
    policies: u64,
    handwritten: Option<&HashMap<String, String, S>>,
    options: DevelopOptions,
) -> Result<DevelopResult> {
    validate_seeds(seeds)?;
    let train_n = train.examples.len();
    let dev_n = dev.examples.len();
    if train_n == 0 || dev_n == 0 {
        return Err(FactoryError::Value(
            "train and dev must both be nonempty".to_owned(),
        ));
    }
    check_examples(train, "train")?;
    check_examples(dev, "dev")?;
    let mut combined_examples = train.examples.clone();
    combined_examples.extend(dev.examples.iter().cloned());
    let combined = RoutingDataset {
        examples: combined_examples,
    };
    let integrity = check_integrity_with(&combined, Some(catalog), 0.8, false);
    if !integrity.ok() {
        let listed = integrity
            .errors
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        return Err(FactoryError::Value(format!(
            "duplicate or invalid development data: {listed}"
        )));
    }
    let selector = calibrate_lexical(dev, catalog)?;
    let slots = discover(catalog, train, &selector)?;
    if slots.is_empty() {
        return Err(FactoryError::Value(
            "no train confusions to search over".to_owned(),
        ));
    }
    let radices: Vec<u64> = slots
        .iter()
        .map(|slot| u64::try_from(1 + slot.options.len()).unwrap_or(u64::MAX))
        .collect();
    let baseline = vec![0_u64; slots.len()];
    let tasks: Vec<String> = train
        .examples
        .iter()
        .map(|example| example.id.clone())
        .collect();
    let task_count = u64::try_from(tasks.len()).unwrap_or(u64::MAX);
    let budget = policies.saturating_mul(task_count);

    // Search graders may share call-local work; replay always uses a fresh public grader.
    let query_cache = match options
        .query_cache
        .then(|| supports(&selector).then(|| QueryCache::new(catalog, &selector)))
        .flatten()
    {
        Some(built) => Some(built?),
        None => None,
    };
    let mut reuse = if options.reuse_grades && supports_grade_reuse(&selector) {
        Some(GradeReuse::new(catalog, &slots, train, &selector)?)
    } else {
        None
    };
    let mut runs: HashMap<&'static str, Vec<RunRow>> = HashMap::new();
    let mut run_json_entries: Vec<(&'static str, PyJson)> = Vec::new();
    for method in METHODS {
        let mut rows = Vec::new();
        for &seed in seeds {
            let mut grader = match &query_cache {
                Some(cache) => make_cached_grader(catalog, &slots, train, &selector, cache)?,
                None => make_grader(catalog, &slots, train, &selector)?,
            };
            let config = SearchConfig {
                radices: radices.clone(),
                baseline: baseline.clone(),
                tasks: tasks.clone(),
                budget,
                seed,
                method: method.to_owned(),
                radius: Some(u64::try_from(MAX_EDITS).unwrap_or(8)),
            };
            let result = match reuse.as_mut() {
                Some(reuse) => {
                    let grade = reuse.wrap(
                        catalog,
                        &slots,
                        train,
                        &selector,
                        |policy: &[u64], task: &String| grader.grade(policy, task.as_str()),
                    )?;
                    search(grade, &config)
                }
                None => search(
                    |policy: &[u64], task: &String| grader.grade(policy, task.as_str()),
                    &config,
                ),
            }?;
            if let Some(reuse) = &reuse {
                reuse.check(catalog, &slots, train, &selector)?;
            }
            if options.replay_all || seed == seeds[0] {
                let mut replay_grader = make_grader(catalog, &slots, train, &selector)?;
                replay_result(
                    &result,
                    |policy: &[u64], task: &String| replay_grader.grade(policy, task.as_str()),
                    &config,
                )?;
            }
            let winner = result.winner.clone();
            let candidate = build(catalog, &slots, &winner)
                .ok_or_else(|| FactoryError::Value("invalid winner candidate".to_owned()))?;
            let train_hits = hits(train, &candidate, &selector);
            let dev_hits = hits(dev, &candidate, &selector);
            let scored = result
                .history
                .iter()
                .filter(|row| row.status == "scored")
                .count() as u64;
            let attempts = result.history.len() as u64;
            let niches = result.niches as u64;
            let edits = winner.iter().filter(|gene| **gene != 0).count() as u64;
            let train_rate = round_f64(
                true_divide(
                    i128::from(train_hits),
                    i128::try_from(train_n).unwrap_or(i128::MAX),
                ),
                4,
            );
            let dev_rate = round_f64(
                true_divide(
                    i128::from(dev_hits),
                    i128::try_from(dev_n).unwrap_or(i128::MAX),
                ),
                4,
            );
            let crossover = crossover_audit(&result.history)?;
            rows.push(RunRow {
                seed,
                winner,
                calls: result.calls,
                stop: result.stop,
                scored,
                attempts,
                niches,
                edits,
                train_hits,
                dev_hits,
                train: train_rate,
                dev: dev_rate,
                commitment: result.commitment,
                crossover,
            });
        }
        let json_rows = PyJson::Array(rows.iter().map(RunRow::to_pyjson).collect());
        run_json_entries.push((method, json_rows));
        runs.insert(method, rows);
    }
    if let Some(reuse) = reuse.as_mut() {
        reuse.close();
    }
    if let Some(cache) = &query_cache {
        cache.close();
    }

    let mut dev_by: HashMap<String, Vec<i64>> = HashMap::new();
    for method in METHODS {
        let values: Vec<i64> = runs.get(method).map_or_default(|rows| {
            rows.iter()
                .map(|row| i64::try_from(row.dev_hits).unwrap_or(i64::MAX))
                .collect()
        });
        dev_by.insert(method.to_owned(), values);
    }

    let train_i128 = i128::try_from(train_n).unwrap_or(i128::MAX);
    let dev_i128 = i128::try_from(dev_n).unwrap_or(i128::MAX);
    let mut summary_entries: Vec<(&'static str, PyJson)> = Vec::new();
    for method in METHODS {
        let Some(rows) = runs.get(method) else {
            continue;
        };
        let seed_count = i128::try_from(rows.len()).unwrap_or(i128::MAX);
        let total_train: i128 = rows.iter().map(|row| i128::from(row.train_hits)).sum();
        let total_dev: i128 = rows.iter().map(|row| i128::from(row.dev_hits)).sum();
        let train_mean = round_f64(true_divide(total_train, train_i128 * seed_count), 4);
        let dev_mean = round_f64(true_divide(total_dev, dev_i128 * seed_count), 4);
        let dev_values: &[i64] = dev_by.get(method).map_or(&[], std::vec::Vec::as_slice);
        let dev_min_value = dev_values.iter().copied().min().unwrap_or(0);
        let dev_max_value = dev_values.iter().copied().max().unwrap_or(0);
        let dev_min = round_f64(true_divide(i128::from(dev_min_value), dev_i128), 4);
        let dev_max = round_f64(true_divide(i128::from(dev_max_value), dev_i128), 4);
        let scored: i128 = rows.iter().map(|row| i128::from(row.scored)).sum();
        let refuted: i128 = rows
            .iter()
            .map(|row| i128::from(row.attempts - row.scored))
            .sum();
        let calls_mean = fmean(rows.iter().map(|row| row.calls));
        let edits_mean = fmean(rows.iter().map(|row| row.edits));
        let summary = PyJson::object(vec![
            ("train_mean", PyJson::Float(train_mean)),
            ("dev_mean", PyJson::Float(dev_mean)),
            ("dev_min", PyJson::Float(dev_min)),
            ("dev_max", PyJson::Float(dev_max)),
            ("scored", PyJson::Int(scored)),
            ("refuted", PyJson::Int(refuted)),
            ("calls_mean", PyJson::Float(calls_mean)),
            ("edits_mean", PyJson::Float(edits_mean)),
        ]);
        summary_entries.push((method, summary));
    }

    let paired_entries = vec![
        (
            "archive_vs_random",
            paired(
                dev_by.get("archive").map_or(&[], std::vec::Vec::as_slice),
                dev_by.get("random").map_or(&[], std::vec::Vec::as_slice),
                dev_n,
            )
            .to_pyjson(),
        ),
        (
            "archive_vs_walk",
            paired(
                dev_by.get("archive").map_or(&[], std::vec::Vec::as_slice),
                dev_by.get("walk").map_or(&[], std::vec::Vec::as_slice),
                dev_n,
            )
            .to_pyjson(),
        ),
        (
            "archive_vs_hill",
            paired(
                dev_by.get("archive").map_or(&[], std::vec::Vec::as_slice),
                dev_by.get("hill").map_or(&[], std::vec::Vec::as_slice),
                dev_n,
            )
            .to_pyjson(),
        ),
        (
            "hill_vs_random",
            paired(
                dev_by.get("hill").map_or(&[], std::vec::Vec::as_slice),
                dev_by.get("random").map_or(&[], std::vec::Vec::as_slice),
                dev_n,
            )
            .to_pyjson(),
        ),
    ];

    let selected_method = select_method(&dev_by)?.to_owned();
    let selected_rows = runs
        .get(selected_method.as_str())
        .ok_or_else(|| FactoryError::Value("missing selected method rows".to_owned()))?;
    let winners: Vec<&Vec<u64>> = selected_rows.iter().map(|row| &row.winner).collect();
    let mut consensus = Vec::with_capacity(radices.len());
    if let Some(first_winner) = winners.first() {
        for position in 0..first_winner.len() {
            let mut counts: Vec<(u64, usize)> = Vec::new();
            for winner in &winners {
                let value = winner[position];
                if let Some(entry) = counts.iter_mut().find(|entry| entry.0 == value) {
                    entry.1 += 1;
                } else {
                    counts.push((value, 1));
                }
            }
            let mut best_value = counts[0].0;
            let mut best_count = counts[0].1;
            for &(value, count) in &counts {
                if count > best_count {
                    best_count = count;
                    best_value = value;
                }
            }
            if best_count * 2 > winners.len() {
                consensus.push(best_value);
            } else {
                consensus.push(0);
            }
        }
    }
    let mut search_catalog = build(catalog, &slots, &consensus);
    let mut consensus_source = "majority";
    if search_catalog.is_none() {
        if let Some(first_winner) = winners.first() {
            search_catalog = build(catalog, &slots, first_winner);
        }
        consensus_source = "first-seed fallback";
    }
    let search_catalog = search_catalog
        .ok_or_else(|| FactoryError::Value("search candidate violates contract".to_owned()))?;

    let default_hand = &*HANDWRITTEN;
    let hand = match handwritten {
        Some(descriptions) => catalog.with_descriptions(descriptions)?,
        None => catalog.with_descriptions(default_hand)?,
    };
    if !validate_candidate(catalog, &hand, 500).is_empty()
        || hand.token_cost() > catalog.token_cost()
    {
        return Err(FactoryError::Value(
            "handwritten baseline violates the token-neutral contract".to_owned(),
        ));
    }

    let arms: Vec<(String, SkillCatalog)> = vec![
        ("original".to_owned(), catalog.clone()),
        ("handwritten".to_owned(), hand),
        (format!("search:{selected_method}"), search_catalog),
    ];
    let mut arm_scores: Vec<(String, PyJson)> = Vec::new();
    let mut arm_dev_hits: Vec<u64> = Vec::new();
    for (name, candidate) in &arms {
        let train_hits = hits(train, candidate, &selector);
        let dev_hits = hits(dev, candidate, &selector);
        let changed = changed_descriptions(catalog, candidate).len();
        let score = PyJson::object(vec![
            ("train_hits", PyJson::Int(i128::from(train_hits))),
            ("dev_hits", PyJson::Int(i128::from(dev_hits))),
            (
                "train",
                PyJson::Float(round_f64(
                    true_divide(i128::from(train_hits), train_i128),
                    4,
                )),
            ),
            (
                "dev",
                PyJson::Float(round_f64(true_divide(i128::from(dev_hits), dev_i128), 4)),
            ),
            (
                "tokens",
                PyJson::Int(i128::try_from(candidate.token_cost()).unwrap_or(i128::MAX)),
            ),
            (
                "changed",
                PyJson::Int(i128::try_from(changed).unwrap_or(i128::MAX)),
            ),
        ]);
        arm_scores.push((name.clone(), score));
        arm_dev_hits.push(dev_hits);
    }
    let mut frozen_index = 0_usize;
    let mut frozen_hits = arm_dev_hits.first().copied().unwrap_or(0);
    for (index, &value) in arm_dev_hits.iter().enumerate().skip(1) {
        if value > frozen_hits {
            frozen_hits = value;
            frozen_index = index;
        }
    }
    let frozen_name = arms
        .get(frozen_index)
        .map(|(name, _)| name.clone())
        .ok_or_else(|| FactoryError::Value("no frozen arm".to_owned()))?;
    let frozen_catalog = arms
        .get(frozen_index)
        .map(|(_, catalog)| catalog.clone())
        .ok_or_else(|| FactoryError::Value("no frozen arm".to_owned()))?;
    let frozen_descriptions = changed_descriptions(catalog, &frozen_catalog);
    let frozen_digest = digest_pyjson(&descriptions_pyjson(&frozen_descriptions))?;

    let mut report_entries: Vec<(&str, PyJson)> = vec![
        ("train_n", PyJson::Int(train_i128)),
        ("dev_n", PyJson::Int(dev_i128)),
        (
            "selector",
            PyJson::object(vec![
                ("threshold", PyJson::Float(selector.threshold)),
                ("margin", PyJson::Float(selector.margin)),
            ]),
        ),
        (
            "slots",
            PyJson::Array(slots.iter().map(EditSlot::to_pyjson).collect()),
        ),
        (
            "radices",
            PyJson::Array(
                radices
                    .iter()
                    .map(|value| PyJson::Int(i128::from(*value)))
                    .collect(),
            ),
        ),
        ("budget_per_run", PyJson::Int(i128::from(budget))),
        (
            "seeds",
            PyJson::Array(
                seeds
                    .iter()
                    .map(|seed| PyJson::Int(i128::from(*seed)))
                    .collect(),
            ),
        ),
        (
            "runs",
            PyJson::Object(
                run_json_entries
                    .into_iter()
                    .map(|(key, value)| (key.to_owned(), value))
                    .collect(),
            ),
        ),
        (
            "methods",
            PyJson::Object(
                summary_entries
                    .into_iter()
                    .map(|(key, value)| (key.to_owned(), value))
                    .collect(),
            ),
        ),
        (
            "paired_dev",
            PyJson::Object(
                paired_entries
                    .into_iter()
                    .map(|(key, value)| (key.to_owned(), value))
                    .collect(),
            ),
        ),
        ("selected_method", PyJson::String(selected_method)),
        ("consensus", PyJson::String(consensus_source.to_owned())),
        ("arms", PyJson::Object(arm_scores)),
        ("frozen", PyJson::String(frozen_name)),
        (
            "frozen_descriptions",
            descriptions_pyjson(&frozen_descriptions),
        ),
        ("frozen_digest", PyJson::String(frozen_digest)),
    ];
    if options.replay_all {
        report_entries.push((
            "replayed_seeds",
            PyJson::Array(
                seeds
                    .iter()
                    .map(|seed| PyJson::Int(i128::from(*seed)))
                    .collect(),
            ),
        ));
    }
    let report = PyJson::object(report_entries).to_value()?;
    Ok(DevelopResult {
        report,
        frozen_catalog,
        selector,
    })
}

/// Run the full development-only benchmark from a skills directory and dataset.
pub fn run_benchmark(
    skills_dir: &Path,
    dataset_path: &Path,
    seeds: &[i64],
    policies: u64,
) -> Result<Value> {
    run_benchmark_with_options(
        skills_dir,
        dataset_path,
        seeds,
        policies,
        DevelopOptions::default(),
    )
}

/// Run the full development-only benchmark with explicit options.
pub fn run_benchmark_with_options(
    skills_dir: &Path,
    dataset_path: &Path,
    seeds: &[i64],
    policies: u64,
    options: DevelopOptions,
) -> Result<Value> {
    let catalog = SkillCatalog::from_skills_dir(skills_dir)?;
    let entries: Vec<SkillEntry> = catalog
        .entries
        .iter()
        .map(|entry| SkillEntry {
            body: String::new(),
            ..entry.clone()
        })
        .collect();
    let catalog = SkillCatalog::new(entries)?;
    let dataset = RoutingDataset::load(dataset_path)?;
    let report = check_integrity(&dataset, Some(&catalog));
    if !report.ok() {
        let listed = report
            .errors
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        return Err(FactoryError::Value(format!(
            "dataset integrity failed: {listed}"
        )));
    }
    let train = dataset.split("train");
    let dev = dataset.split("dev");
    let development = develop_with_options(
        &catalog,
        &train,
        &dev,
        seeds,
        policies,
        None::<&HashMap<String, String>>,
        options,
    )?;
    PyJson::object(vec![
        (
            "catalog",
            PyJson::object(vec![
                (
                    "skills",
                    PyJson::Int(i128::try_from(catalog.entries.len()).unwrap_or(i128::MAX)),
                ),
                ("digest", PyJson::String(catalog.digest())),
                (
                    "tokens",
                    PyJson::Int(i128::try_from(catalog.token_cost()).unwrap_or(i128::MAX)),
                ),
            ]),
        ),
        ("dataset_digest", PyJson::String(dataset.digest())),
        ("protocol", PyJson::String("development only".to_owned())),
        ("development", PyJson::from_value(&development.report)),
    ])
    .to_value()
}

struct CliArgs {
    skills_dir: PathBuf,
    dataset: Option<PathBuf>,
    routing_root: Option<PathBuf>,
    seeds: i64,
    first_seed: i64,
    policies: i64,
    replay_all: bool,
    query_cache: bool,
    reuse_grades: bool,
    output: Option<PathBuf>,
}

enum CliParse {
    Help,
    Args(CliArgs),
    Error(String),
}

fn parse_cli(argv: &[String]) -> CliParse {
    let mut skills_dir: Option<PathBuf> = None;
    let mut dataset: Option<PathBuf> = None;
    let mut routing_root: Option<PathBuf> = None;
    let mut seeds: i64 = 24;
    let mut first_seed: i64 = 0;
    let mut policies: i64 = 60;
    let mut replay_all = false;
    let mut query_cache = false;
    let mut reuse_grades = false;
    let mut output: Option<PathBuf> = None;
    let mut index = 0_usize;
    while index < argv.len() {
        let argument = &argv[index];
        if argument == "-h" || argument == "--help" {
            return CliParse::Help;
        }
        if argument == "--replay-all" {
            replay_all = true;
            index += 1;
            continue;
        }
        if argument == "--query-cache" {
            query_cache = true;
            index += 1;
            continue;
        }
        if argument == "--reuse-grades" {
            reuse_grades = true;
            index += 1;
            continue;
        }
        let (flag, inline) = match argument.split_once('=') {
            Some((flag, value)) => (flag.to_owned(), Some(value.to_owned())),
            None => (argument.clone(), None),
        };
        if !flag.starts_with("--") {
            return CliParse::Error(format!("unrecognized arguments: {argument}"));
        }
        let value = if let Some(inline) = inline {
            inline
        } else {
            index += 1;
            if index >= argv.len() {
                return CliParse::Error(format!("argument {flag}: expected one argument"));
            }
            argv[index].clone()
        };
        match flag.as_str() {
            "--skills-dir" => skills_dir = Some(PathBuf::from(value)),
            "--dataset" => dataset = Some(PathBuf::from(value)),
            "--routing-root" => routing_root = Some(PathBuf::from(value)),
            "--seeds" => match value.parse::<i64>() {
                Ok(parsed) => seeds = parsed,
                Err(_) => {
                    return CliParse::Error(format!(
                        "argument --seeds: invalid int value: '{value}'"
                    ));
                }
            },
            "--first-seed" => match value.parse::<i64>() {
                Ok(parsed) => first_seed = parsed,
                Err(_) => {
                    return CliParse::Error(format!(
                        "argument --first-seed: invalid int value: '{value}'"
                    ));
                }
            },
            "--policies" => match value.parse::<i64>() {
                Ok(parsed) => policies = parsed,
                Err(_) => {
                    return CliParse::Error(format!(
                        "argument --policies: invalid int value: '{value}'"
                    ));
                }
            },
            "--output" => output = Some(PathBuf::from(value)),
            other => {
                return CliParse::Error(format!("unrecognized arguments: {other}"));
            }
        }
        index += 1;
    }
    let Some(skills_dir) = skills_dir else {
        return CliParse::Error("the following arguments are required: --skills-dir".to_owned());
    };
    CliParse::Args(CliArgs {
        skills_dir,
        dataset,
        routing_root,
        seeds,
        first_seed,
        policies,
        replay_all,
        query_cache,
        reuse_grades,
        output,
    })
}

/// Command-line entry point mirroring `python -m evolution.factory.catalog`.
///
/// Returns the process exit code (`0`, `1`, or `2`) instead of terminating.
pub fn main(argv: &[String]) -> i32 {
    let parsed = match parse_cli(argv) {
        CliParse::Help => {
            println!(
                "usage: hermes-evolve-factory catalog --skills-dir PATH [--dataset PATH] [--seeds N] [--first-seed N] [--policies N] [--replay-all] [--query-cache] [--reuse-grades] [--output PATH]"
            );
            return 0;
        }
        CliParse::Error(message) => {
            eprintln!("error: {message}");
            return 2;
        }
        CliParse::Args(parsed_args) => parsed_args,
    };
    if parsed.policies < 0 {
        eprintln!("error: --policies must be a nonnegative integer");
        return 2;
    }
    if parsed.seeds < 1 || parsed.policies < 1 {
        eprintln!("error: --seeds and --policies must be >= 1");
        return 2;
    }
    let Ok(policies) = u64::try_from(parsed.policies) else {
        eprintln!("error: --policies must be a nonnegative integer");
        return 2;
    };
    if let Err(error) = attach_routing(parsed.routing_root.as_deref()) {
        eprintln!("error: {error}");
        return 2;
    }
    let dataset = parsed.dataset.clone().unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../evolution/routing/data/hermes_public_v1.jsonl")
    });
    let mut seed_values = Vec::new();
    for offset in 0..parsed.seeds {
        seed_values.push(parsed.first_seed.saturating_add(offset));
    }
    let options = DevelopOptions {
        query_cache: parsed.query_cache,
        reuse_grades: parsed.reuse_grades,
        replay_all: parsed.replay_all,
    };
    let report = match run_benchmark_with_options(
        &parsed.skills_dir,
        &dataset,
        &seed_values,
        policies,
        options,
    ) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let options = DumpOptions::python_indent(1, false);
    let report_json = PyJson::from_value(&report);
    let text = match dump_python(&report_json, &options) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    if let Some(output) = &parsed.output
        && let Err(error) = write_report(output, &text)
    {
        eprintln!("error: {error}");
        return 2;
    }
    let development = report.get("development");
    let field = |name: &str| {
        development
            .and_then(|value| value.get(name))
            .map_or(PyJson::Null, PyJson::from_value)
    };
    let brief = PyJson::object(vec![
        ("methods", field("methods")),
        ("paired_dev", field("paired_dev")),
        ("arms", field("arms")),
        ("frozen", field("frozen")),
    ]);
    match dump_python(&brief, &options) {
        Ok(text) => println!("{text}"),
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    }
    0
}

/// Write one catalog report atomically, refusing a target reached through a link.
///
/// A reader never observes a partial report, and a path swapped for a
/// symbolic link between validation and the write is never followed.
fn write_report(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    hermes_evolve_core::fs::write_atomic(path, format!("{text}\n").as_bytes())
        .map_err(|error| FactoryError::Value(error.to_string()))
}

#[cfg(test)]
mod cache_bound_tests {
    #![allow(clippy::float_cmp, clippy::too_many_lines, clippy::type_complexity)]

    use super::*;
    use crate::query_cache::QueryCache;
    use crate::routing::{
        LexicalSelector, RoutingDataset, RoutingExample, SkillCatalog, SkillEntry,
    };

    fn grader_fixture() -> Option<(SkillCatalog, LexicalSelector, RoutingDataset, Vec<EditSlot>)> {
        let catalog = SkillCatalog::new(vec![
            SkillEntry::new("alpha-skill", "organize inventory items"),
            SkillEntry::new("beta-skill", "plan calendar entries"),
        ])
        .ok()?;
        let selector = LexicalSelector::default();
        let dataset = RoutingDataset {
            examples: vec![RoutingExample::new(
                "a",
                "organize inventory",
                Some("alpha-skill"),
                "train",
            )],
        };
        let slots = vec![EditSlot {
            source: "a".to_owned(),
            kind: "boost".to_owned(),
            skill: "alpha-skill".to_owned(),
            options: vec![
                (
                    "alpha-skill".to_owned(),
                    "inventory".to_owned(),
                    "inventory list".to_owned(),
                ),
                (
                    "alpha-skill".to_owned(),
                    "inventory".to_owned(),
                    "inventory table".to_owned(),
                ),
            ],
        }];
        Some((catalog, selector, dataset, slots))
    }

    #[test]
    fn grader_caches_stay_bounded_and_losses_are_unchanged() {
        let Some((catalog, selector, dataset, slots)) = grader_fixture() else {
            return;
        };
        let Ok(cache) = QueryCache::new(&catalog, &selector) else {
            return;
        };
        let Ok(mut capped) =
            CatalogGrader::with_query_cache(&catalog, &slots, &dataset, &selector, &cache)
        else {
            return;
        };
        capped.set_cache_limits(1, 1);
        let first = capped.grade(&[1], "a");
        let second = capped.grade(&[2], "a");
        let third = capped.grade(&[1], "a");
        assert!(capped.memo.len() <= 1);
        assert!(capped.views.len() <= 1);

        let Ok(plain_cache) = QueryCache::new(&catalog, &selector) else {
            return;
        };
        let Ok(mut plain) =
            CatalogGrader::with_query_cache(&catalog, &slots, &dataset, &selector, &plain_cache)
        else {
            return;
        };
        assert_eq!(first.ok().flatten(), plain.grade(&[1], "a").ok().flatten());
        assert_eq!(second.ok().flatten(), plain.grade(&[2], "a").ok().flatten());
        assert_eq!(third.ok().flatten(), plain.grade(&[1], "a").ok().flatten());
    }

    #[test]
    fn catalog_main_refuses_negative_policies() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let skills = temp.path().display().to_string();
        let args = vec![
            "--skills-dir".to_owned(),
            skills,
            "--policies".to_owned(),
            "-1".to_owned(),
        ];
        assert_eq!(main(&args), 2);
    }
}
