//! Opt-in reuse of complete candidate grades across catalog searches.
//!
//! A single search never grades the same policy twice, but later seeds and
//! methods often revisit candidates. Within one frozen catalog, slot, training
//! example, and selector context those losses are deterministic. This module
//! reuses complete `(policy genes, task ID)` results for that context only.
//!
//! Both scored losses and witnessed contract violations (`Ok(None)`) are
//! cached. Errors are returned without storing a result. Replay must always
//! use a fresh public catalog grader rather than a wrapped grader.

use std::collections::HashMap;

use crate::catalog::EditSlot;
use crate::query_cache;
use crate::routing::{LexicalSelector, RoutingDataset, RoutingExample, SkillCatalog};
use crate::search::Loss;
use crate::{FactoryError, Result};

/// Maximum number of candidate policies whose per-task rows are retained.
pub const MAX_CANDIDATES: usize = 10_000;

/// Reports whether the selector has the stock deterministic router ranking.
///
/// Threshold and margin calibration remain supported and are frozen by value.
pub fn supports(selector: &LexicalSelector) -> bool {
    query_cache::supports(selector)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ContextSnapshot {
    catalog: SkillCatalog,
    slots: Vec<EditSlot>,
    examples: Vec<RoutingExample>,
    fields: Vec<String>,
    threshold: u64,
    margin: u64,
    k1: u64,
    b: u64,
}

impl ContextSnapshot {
    fn capture(
        catalog: &SkillCatalog,
        slots: &[EditSlot],
        dataset: &RoutingDataset,
        selector: &LexicalSelector,
    ) -> Self {
        Self {
            catalog: catalog.clone(),
            slots: slots.to_vec(),
            examples: dataset.examples.clone(),
            fields: selector.fields.clone(),
            threshold: selector.threshold.to_bits(),
            margin: selector.margin.to_bits(),
            k1: selector.k1.to_bits(),
            b: selector.b.to_bits(),
        }
    }
}

/// Call-local losses keyed by full policy genes and training example ID.
///
/// At most [`MAX_CANDIDATES`] candidate rows are retained by default. Once
/// full, new candidates are still graded but are not stored. Existing rows
/// remain readable and can acquire losses for their remaining tasks.
pub struct GradeReuse {
    context: ContextSnapshot,
    rows: HashMap<Vec<u64>, HashMap<String, Option<Loss>>>,
    max_candidates: usize,
    hits: usize,
    misses: usize,
}

impl GradeReuse {
    /// Construct a grade-reuse store over one frozen development context.
    pub fn new(
        catalog: &SkillCatalog,
        slots: &[EditSlot],
        dataset: &RoutingDataset,
        selector: &LexicalSelector,
    ) -> Result<Self> {
        Self::with_max_candidates(catalog, slots, dataset, selector, MAX_CANDIDATES)
    }

    /// Construct a store with an explicit positive candidate-row bound.
    pub fn with_max_candidates(
        catalog: &SkillCatalog,
        slots: &[EditSlot],
        dataset: &RoutingDataset,
        selector: &LexicalSelector,
        max_candidates: usize,
    ) -> Result<Self> {
        if !supports(selector) {
            return Err(FactoryError::Value(
                "grade reuse supports only the default LexicalSelector".to_owned(),
            ));
        }
        if max_candidates == 0 {
            return Err(FactoryError::Value(
                "max_candidates must be a positive integer".to_owned(),
            ));
        }
        Ok(Self {
            context: ContextSnapshot::capture(catalog, slots, dataset, selector),
            rows: HashMap::new(),
            max_candidates,
            hits: 0,
            misses: 0,
        })
    }

    /// Fail closed if any supplied input differs from the frozen context.
    pub fn check(
        &self,
        catalog: &SkillCatalog,
        slots: &[EditSlot],
        dataset: &RoutingDataset,
        selector: &LexicalSelector,
    ) -> Result<()> {
        let current = ContextSnapshot::capture(catalog, slots, dataset, selector);
        if !supports(selector) || current != self.context {
            return Err(FactoryError::Value(
                "evaluation context changed during grade reuse".to_owned(),
            ));
        }
        Ok(())
    }

    /// Grade one policy/task pair, reusing a previously returned loss if present.
    ///
    /// `misses` counts completed computations, including uncached computations
    /// performed after the candidate bound is reached. An error stores nothing
    /// and, like the upstream implementation, does not increment `misses`.
    fn grade<T, F>(&mut self, policy: &[u64], task: &T, mut grade: F) -> Result<Option<Loss>>
    where
        T: AsRef<str> + ?Sized,
        F: FnMut(&[u64], &T) -> Result<Option<Loss>>,
    {
        let task_id = task.as_ref();
        if let Some(loss) = self.rows.get(policy).and_then(|tasks| tasks.get(task_id)) {
            self.hits = self.hits.saturating_add(1);
            return Ok(loss.clone());
        }

        let loss = grade(policy, task)?;
        self.misses = self.misses.saturating_add(1);
        if !self.rows.contains_key(policy) && self.rows.len() >= self.max_candidates {
            return Ok(loss);
        }
        self.rows
            .entry(policy.to_vec())
            .or_default()
            .insert(task_id.to_owned(), loss.clone());
        Ok(loss)
    }

    /// Wrap a grader built over this exact context, checking it before use.
    ///
    /// The caller should run [`GradeReuse::check`] again after each search so a
    /// mutation made during the final search cannot escape validation.
    pub fn wrap<'b, T, F>(
        &'b mut self,
        catalog: &SkillCatalog,
        slots: &[EditSlot],
        dataset: &RoutingDataset,
        selector: &LexicalSelector,
        mut grade: F,
    ) -> Result<impl FnMut(&[u64], &T) -> Result<Option<Loss>> + 'b>
    where
        T: AsRef<str> + ?Sized + 'b,
        F: FnMut(&[u64], &T) -> Result<Option<Loss>> + 'b,
    {
        self.check(catalog, slots, dataset, selector)?;
        Ok(move |policy: &[u64], task: &T| self.grade(policy, task, &mut grade))
    }

    /// Number of previously computed losses returned without calling a grader.
    pub const fn hits(&self) -> usize {
        self.hits
    }

    /// Number of cache misses for which the underlying grader returned.
    pub const fn misses(&self) -> usize {
        self.misses
    }

    /// Number of candidate policy rows currently retained.
    pub fn candidate_count(&self) -> usize {
        self.rows.len()
    }

    /// Release every retained loss while leaving the validated context usable.
    pub fn close(&mut self) {
        self.rows.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routing::SkillEntry;

    #[test]
    fn snapshots_keep_order_and_exact_float_bits() {
        let catalog = SkillCatalog {
            entries: vec![
                SkillEntry::new("first", "one"),
                SkillEntry::new("second", "two"),
            ],
        };
        let dataset = RoutingDataset {
            examples: vec![
                RoutingExample::new("a", "one", Some("first"), "train"),
                RoutingExample::new("b", "two", Some("second"), "train"),
            ],
        };
        let slots = Vec::new();
        let selector = LexicalSelector::default();
        let original = ContextSnapshot::capture(&catalog, &slots, &dataset, &selector);

        let mut negative_zero = selector.clone();
        negative_zero.threshold = -0.0;
        assert_ne!(
            original,
            ContextSnapshot::capture(&catalog, &slots, &dataset, &negative_zero)
        );

        let mut reordered = dataset.clone();
        reordered.examples.reverse();
        assert_ne!(
            original,
            ContextSnapshot::capture(&catalog, &slots, &reordered, &selector)
        );

        let mut reordered_catalog = catalog.clone();
        reordered_catalog.entries.reverse();
        assert_ne!(
            original,
            ContextSnapshot::capture(&reordered_catalog, &slots, &dataset, &selector)
        );
    }
}
