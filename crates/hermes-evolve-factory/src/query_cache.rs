//! Opt-in incremental BM25 decision cache for catalog search graders.
//!
//! Every candidate catalog built during development differs from the frozen
//! base catalog in a few descriptions. A [`QueryCache`] keeps the base BM25
//! index and scores a candidate by patching only the changed documents.
//! Routing *decisions* are memoized under a key that captures everything the
//! BM25 decision for one query can depend on:
//!
//!   * the exact query text (not its tokens: near-duplicate requests stay
//!     apart),
//!   * the total corpus length (which fixes the average document length),
//!   * for every changed document whose new *or* base text shares a query
//!     term: its index, its new length and its new count of each query term.
//!
//! Unchanged documents contribute identical postings, lengths and document
//! frequencies, so equal keys give bit-identical scores and decisions.
//!
//! Only decisions are cached; losses are always recomputed against each
//! example's own label, so a cache entry can never carry a label from one
//! example to another.
//!
//! Scope and lifetime: one cache per selector and base catalog, created by
//! `develop` and discarded when it returns. Only search graders share it;
//! replay always runs the public grader so its verification stays
//! independent of the cache. Unsupported selectors are refused by
//! [`supports`] and development then falls back to the public grader.
//! Offline and deterministic: no model or network calls.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};

use crate::routing::{Decision, LexicalSelector, SkillCatalog, sort_rank, tokenize};
use crate::{FactoryError, Result};

/// Fields the cached ranking reproduces.
pub const FIELDS: [&str; 2] = ["name", "description"];
/// Decision memo capacity before the whole memo is dropped.
pub const MAX_ENTRIES: usize = 1_000_000;
/// Query-token memo capacity before further queries stop being memoized.
pub const MAX_QUERY_TOKENS: usize = 65_536;
/// Per-view term memo capacity before further terms stop being memoized.
pub const MAX_TERM_ENTRIES: usize = 4_096;

/// Reports whether only the stock lexical router ranking is reproduced here.
pub fn supports(selector: &LexicalSelector) -> bool {
    selector.k1.to_bits() == 1.2_f64.to_bits()
        && selector.b.to_bits() == 0.75_f64.to_bits()
        && selector.fields == FIELDS
}

/// A cached decision key: query text, corpus length, changed documents.
type CacheKey = (String, usize, Vec<(usize, usize, Vec<usize>)>);

/// One changed document: per-term counts and token length.
type ChangedDoc = (HashMap<String, usize>, usize);

/// One term posting: `(doc_idx, term_freq, doc_len)`.
type TermPosting = (usize, usize, usize);

/// Cached BM25 IDF and posting list for one term.
type TermMemoEntry = (f64, Vec<TermPosting>);

/// Per-candidate grading view over the base catalog.
///
/// Holds the documents that changed relative to the cached base catalog plus
/// a local term memo valid for that candidate only.
pub struct QueryView {
    changed: BTreeMap<usize, ChangedDoc>,
    avg: f64,
    total: usize,
    term_memo: HashMap<String, TermMemoEntry>,
}

/// Incremental BM25 over one base catalog plus a decision memo.
///
/// The cache lives for one development call; [`QueryCache::close`] releases
/// its memos before the rest of the caller's work continues.
pub struct QueryCache<'a> {
    catalog: &'a SkillCatalog,
    selector: &'a LexicalSelector,
    frozen: (f64, f64, f64, f64, Vec<String>),
    k1: f64,
    b: f64,
    names: Vec<String>,
    descriptions: Vec<String>,
    counts: Vec<HashMap<String, usize>>,
    lengths: Vec<usize>,
    postings: HashMap<String, Vec<(usize, usize)>>,
    documents: usize,
    total: usize,
    first: Vec<String>,
    query_tokens: RefCell<HashMap<String, Vec<String>>>,
    memo: RefCell<HashMap<CacheKey, Decision>>,
    max_entries: usize,
    max_query_tokens: usize,
    max_term_entries: usize,
    hits: Cell<usize>,
    misses: Cell<usize>,
}

impl<'a> QueryCache<'a> {
    /// Build a cache over one base catalog and selector.
    ///
    /// Refuses selectors other than the stock lexical router; check
    /// [`supports`] first to fall back to the public grader instead.
    pub fn new(catalog: &'a SkillCatalog, selector: &'a LexicalSelector) -> Result<Self> {
        Self::with_limits(
            catalog,
            selector,
            MAX_ENTRIES,
            MAX_QUERY_TOKENS,
            MAX_TERM_ENTRIES,
        )
    }

    /// Build a cache with explicit map capacities.
    ///
    /// A full decision memo is dropped before the next insert. Full auxiliary
    /// memos stop accepting entries, so memory stays bounded while every
    /// decision remains exactly the uncached result.
    pub fn with_limits(
        catalog: &'a SkillCatalog,
        selector: &'a LexicalSelector,
        max_entries: usize,
        max_query_tokens: usize,
        max_term_entries: usize,
    ) -> Result<Self> {
        if !supports(selector) {
            return Err(FactoryError::Value(
                "query cache supports only the default LexicalSelector".to_owned(),
            ));
        }
        let mut names = Vec::with_capacity(catalog.entries.len());
        let mut descriptions = Vec::with_capacity(catalog.entries.len());
        let mut counts = Vec::with_capacity(catalog.entries.len());
        let mut lengths = Vec::with_capacity(catalog.entries.len());
        let mut postings: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (index, entry) in catalog.entries.iter().enumerate() {
            let (document_counts, length) = Self::document(&entry.name, &entry.description);
            for (term, frequency) in &document_counts {
                postings
                    .entry(term.clone())
                    .or_default()
                    .push((index, *frequency));
            }
            counts.push(document_counts);
            lengths.push(length);
            names.push(entry.name.clone());
            descriptions.push(entry.description.clone());
        }
        let total = lengths.iter().copied().fold(0_usize, usize::saturating_add);
        let mut first = names.clone();
        first.sort();
        first.truncate(3);
        Ok(Self {
            catalog,
            selector,
            frozen: (
                selector.threshold,
                selector.margin,
                selector.k1,
                selector.b,
                selector.fields.clone(),
            ),
            k1: selector.k1,
            b: selector.b,
            names,
            descriptions,
            counts,
            lengths,
            postings,
            documents: catalog.entries.len(),
            total,
            first,
            query_tokens: RefCell::new(HashMap::new()),
            memo: RefCell::new(HashMap::new()),
            max_entries,
            max_query_tokens,
            max_term_entries,
            hits: Cell::new(0),
            misses: Cell::new(0),
        })
    }

    /// The base catalog this cache was built over.
    pub fn catalog(&self) -> &'a SkillCatalog {
        self.catalog
    }

    /// The selector this cache was built for.
    pub fn selector(&self) -> &'a LexicalSelector {
        self.selector
    }

    /// Decisions served from the memo.
    pub fn hits(&self) -> usize {
        self.hits.get()
    }

    /// Decisions computed from a ranking.
    pub fn misses(&self) -> usize {
        self.misses.get()
    }

    /// Tokenizes one document exactly as the stock router indexes it.
    fn document(name: &str, description: &str) -> ChangedDoc {
        let text = format!("{} {}", name.replace('-', " "), description);
        let tokens = tokenize(&text);
        let length = tokens.len();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for token in tokens {
            *counts.entry(token).or_insert(0) += 1;
        }
        (counts, length)
    }

    /// Fails when selector parameters moved after the cache was built.
    ///
    /// A changed threshold or margin must not reuse decisions made under the
    /// old ones, so every grade re-checks the frozen parameters.
    pub fn check(&self) -> Result<()> {
        let selector = self.selector;
        let frozen = &self.frozen;
        let params_match = selector.threshold.to_bits() == frozen.0.to_bits()
            && selector.margin.to_bits() == frozen.1.to_bits()
            && selector.k1.to_bits() == frozen.2.to_bits()
            && selector.b.to_bits() == frozen.3.to_bits()
            && selector.fields == frozen.4;
        if !params_match {
            return Err(FactoryError::Value(
                "selector changed during a cached benchmark".to_owned(),
            ));
        }
        Ok(())
    }

    /// Summarizes the documents of `candidate` that changed from the base.
    pub fn view(&self, candidate: &SkillCatalog) -> Result<QueryView> {
        let same_names = candidate
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .eq(self.names.iter().map(String::as_str));
        if !same_names {
            return Err(FactoryError::Value(
                "candidate does not share the cached base catalog names".to_owned(),
            ));
        }
        let mut changed: BTreeMap<usize, ChangedDoc> = BTreeMap::new();
        for (index, entry) in candidate.entries.iter().enumerate() {
            if entry.description != self.descriptions[index] {
                changed.insert(index, Self::document(&entry.name, &entry.description));
            }
        }
        let mut total = self.total;
        for (index, (_, length)) in &changed {
            total = total
                .checked_sub(self.lengths[*index])
                .and_then(|value| value.checked_add(*length))
                .unwrap_or(usize::MAX);
        }
        let average = total as f64 / self.documents.max(1) as f64;
        Ok(QueryView {
            changed,
            avg: average,
            total,
            term_memo: HashMap::new(),
        })
    }

    /// Tokenizes a query once per cache.
    fn toks(&self, query: &str) -> Vec<String> {
        if let Some(found) = self.query_tokens.borrow().get(query) {
            return found.clone();
        }
        let tokens = tokenize(query);
        let mut memo = self.query_tokens.borrow_mut();
        if memo.len() < self.max_query_tokens {
            memo.insert(query.to_owned(), tokens.clone());
        }
        tokens
    }

    /// Builds the memo key for one query under one candidate view.
    fn key(&self, view: &QueryView, query: &str) -> CacheKey {
        let mut terms = self.toks(query);
        terms.sort();
        terms.dedup();
        let mut relevant = Vec::new();
        for (index, (counts, length)) in &view.changed {
            let shares_term = terms
                .iter()
                .any(|term| counts.contains_key(term) || self.counts[*index].contains_key(term));
            if shares_term {
                let per_term: Vec<usize> = terms
                    .iter()
                    .map(|term| counts.get(term).copied().unwrap_or(0))
                    .collect();
                relevant.push((*index, *length, per_term));
            }
        }
        (query.to_owned(), view.total, relevant)
    }

    /// Inverse document frequency and posting rows for one term under a view.
    fn term(&self, view: &mut QueryView, term: &str) -> (f64, Vec<(usize, usize, usize)>) {
        if let Some(found) = view.term_memo.get(term) {
            return found.clone();
        }
        let mut rows: Vec<(usize, usize, usize)> = Vec::new();
        if let Some(posting) = self.postings.get(term) {
            for &(index, frequency) in posting {
                if !view.changed.contains_key(&index) {
                    rows.push((index, frequency, self.lengths[index]));
                }
            }
        }
        for (index, (counts, length)) in &view.changed {
            if let Some(&frequency) = counts.get(term) {
                rows.push((*index, frequency, *length));
            }
        }
        rows.sort_unstable();
        let document_frequency = rows.len();
        let idf = if rows.is_empty() {
            0.0
        } else {
            (1.0 + (self.documents as f64 - document_frequency as f64 + 0.5)
                / (document_frequency as f64 + 0.5))
                .ln()
        };
        let entry = (idf, rows);
        if view.term_memo.len() < self.max_term_entries {
            view.term_memo.insert(term.to_owned(), entry.clone());
        }
        entry
    }

    /// Ranks one query exactly as the stock router's partial ranking would.
    fn rank(&self, view: &mut QueryView, query: &str) -> Vec<(String, f64)> {
        let average = view.avg;
        let k1 = self.k1;
        let b = self.b;
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for term in self.toks(query) {
            let (idf, rows) = self.term(view, &term);
            for (index, frequency, document_length) in rows {
                let f = frequency as f64;
                let length = document_length as f64;
                let contribution =
                    idf * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * length / average));
                *scores.entry(index).or_insert(0.0) += contribution;
            }
        }
        let mut ranked: Vec<(String, f64)> = scores
            .into_iter()
            .map(|(index, score)| (self.names[index].clone(), score))
            .collect();
        if ranked.len() < 3 {
            let seen: Vec<String> = ranked.iter().map(|(name, _)| name.clone()).collect();
            for name in &self.first {
                if !seen.contains(name) {
                    ranked.push((name.clone(), 0.0));
                }
            }
        }
        sort_rank(&mut ranked);
        ranked
    }

    /// Serves one routing decision for `query` under `view`, memoized.
    ///
    /// The decision is computed with the selector's own threshold and margin
    /// rules over the incremental ranking; only the decision is cached.
    pub fn decide(&self, view: &mut QueryView, query: &str) -> Result<Decision> {
        self.check()?;
        let key = self.key(view, query);
        {
            let memo = self.memo.borrow();
            if let Some(found) = memo.get(&key) {
                self.hits.set(self.hits.get() + 1);
                return Ok(found.clone());
            }
        }
        self.misses.set(self.misses.get() + 1);
        let ranked = self.rank(view, query);
        let decision = self.selector.decide(&ranked);
        let mut memo = self.memo.borrow_mut();
        if memo.len() >= self.max_entries {
            memo.clear();
        }
        memo.insert(key, decision.clone());
        Ok(decision)
    }

    /// Releases the decision and query-token memos.
    pub fn close(&self) {
        self.memo.borrow_mut().clear();
        self.query_tokens.borrow_mut().clear();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, clippy::too_many_lines, clippy::type_complexity)]

    use std::collections::HashMap;

    use super::*;
    use crate::routing::{SkillCatalog, SkillEntry};

    fn fixture() -> Option<(SkillCatalog, LexicalSelector, SkillCatalog)> {
        let catalog = SkillCatalog::new(vec![
            SkillEntry::new("alpha-skill", "organize inventory items"),
            SkillEntry::new("beta-skill", "plan calendar entries"),
        ])
        .ok()?;
        let selector = LexicalSelector::default();
        let mut descriptions = HashMap::new();
        descriptions.insert(
            "alpha-skill".to_owned(),
            "organize inventory items list".to_owned(),
        );
        let candidate = catalog.with_descriptions(&descriptions).ok()?;
        Some((catalog, selector, candidate))
    }

    #[test]
    fn auxiliary_memos_stop_at_their_capacity_without_changing_results() {
        let Some((catalog, selector, candidate)) = fixture() else {
            return;
        };
        let Ok(cache) = QueryCache::with_limits(&catalog, &selector, 8, 2, 2) else {
            return;
        };
        for query in ["alpha one", "alpha two", "alpha three"] {
            let _ = cache.toks(query);
        }
        assert_eq!(cache.query_tokens.borrow().len(), 2);

        let Ok(mut view) = cache.view(&candidate) else {
            return;
        };
        for term in ["alpha", "beta", "gamma", "delta"] {
            let bounded = cache.term(&mut view, term);
            let Ok(fresh_cache) = QueryCache::new(&catalog, &selector) else {
                return;
            };
            let Ok(mut fresh_view) = fresh_cache.view(&candidate) else {
                return;
            };
            assert_eq!(bounded, fresh_cache.term(&mut fresh_view, term));
        }
        assert_eq!(view.term_memo.len(), 2);

        let bounded_decision = cache.decide(&mut view, "alpha inventory");
        let Ok(uncapped_cache) = QueryCache::new(&catalog, &selector) else {
            return;
        };
        let Ok(mut uncapped_view) = uncapped_cache.view(&candidate) else {
            return;
        };
        let uncapped_decision = uncapped_cache.decide(&mut uncapped_view, "alpha inventory");
        let (Ok(bounded), Ok(uncapped)) = (bounded_decision, uncapped_decision) else {
            return;
        };
        assert_eq!(bounded.selected, uncapped.selected);
        assert_eq!(bounded.abstained, uncapped.abstained);
        assert_eq!(bounded.scores, uncapped.scores);
    }
}
