//! Keep skill GEPA runs inside their evaluation limit and report what was spent.
//!
//! GEPA charges one evaluation per logical case, including cases whose task call
//! fails before scoring. The search stops unless one whole iteration still fits;
//! the declared limit itself is never raised.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use serde_json::Value;

use crate::error::{OptimizeError, Result};

/// Reflection minibatch size; smaller training sets are padded up to it.
pub const MINIBATCH: usize = 3;
/// Validation cases sampled before a merge receives full validation.
pub const MERGE_SAMPLE: usize = 5;

/// Whether a metric invocation is ordinary scoring or repeated feedback scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricPhase {
    /// A metric call covered by the logical evaluation allowance.
    Scoring,
    /// A repeated metric call for reflection feedback, outside that allowance.
    Feedback,
}

/// Actual metric invocations started during the search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetricCalls {
    /// Calls made while scoring logical slots.
    pub scoring: u64,
    /// Calls made again to obtain reflection feedback.
    pub feedback: u64,
    /// Calls in either category that returned an error.
    pub raised: u64,
}

/// Stable metrics snapshot for one GEPA run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GepaBudgetReport {
    /// Declared logical evaluation limit.
    pub evaluation_limit: u64,
    /// Slots reserved for one complete subsequent iteration.
    pub iteration_reserve: u64,
    /// Logical cases charged, or `None` before baseline validation completes.
    pub evaluations_charged: Option<u64>,
    /// Actual metric invocations at the reporting boundary.
    pub metric_calls: MetricCalls,
}

impl GepaBudgetReport {
    /// Convert the report into its reference JSON shape.
    pub fn to_value(self) -> Value {
        let calls = BTreeMap::from([
            (
                "feedback".to_owned(),
                Value::from(self.metric_calls.feedback),
            ),
            ("raised".to_owned(), Value::from(self.metric_calls.raised)),
            ("scoring".to_owned(), Value::from(self.metric_calls.scoring)),
        ]);
        let report = BTreeMap::from([
            (
                "evaluation_limit".to_owned(),
                Value::from(self.evaluation_limit),
            ),
            (
                "evaluations_charged".to_owned(),
                self.evaluations_charged.map_or(Value::Null, Value::from),
            ),
            (
                "iteration_reserve".to_owned(),
                Value::from(self.iteration_reserve),
            ),
            (
                "metric_calls".to_owned(),
                Value::Object(calls.into_iter().collect()),
            ),
        ]);
        Value::Object(report.into_iter().collect())
    }
}

#[derive(Debug, Default)]
struct BudgetState {
    attempted: usize,
    evaluations_charged: Option<usize>,
    calls: MetricCalls,
}

/// Logical evaluation budget shared by a search and its metric instrumentation.
#[derive(Debug)]
pub struct GepaBudget {
    cases: usize,
    limit: usize,
    reserve: usize,
    minimum: usize,
    min_iterations: usize,
    state: Mutex<BudgetState>,
}

impl GepaBudget {
    /// Declare a limit of `iterations * (n_train + n_val)` logical slots.
    pub fn new(iterations: usize, n_train: usize, n_val: usize) -> Result<Self> {
        let cases = n_train
            .checked_add(n_val)
            .ok_or_else(|| OptimizeError::value("GEPA dataset size overflow"))?;
        if cases == 0 {
            return Err(OptimizeError::value(
                "GEPA needs at least one training or validation case",
            ));
        }
        let limit = iterations
            .checked_mul(cases)
            .ok_or_else(|| OptimizeError::value("GEPA evaluation limit overflow"))?;
        let validation = if n_val == 0 { n_train } else { n_val };
        let reserve = (2 * MINIBATCH)
            .max(MERGE_SAMPLE)
            .checked_add(validation)
            .ok_or_else(|| OptimizeError::value("GEPA iteration reserve overflow"))?;
        let minimum = validation
            .checked_add(reserve)
            .ok_or_else(|| OptimizeError::value("GEPA minimum evaluation count overflow"))?;
        let min_iterations = minimum / cases + usize::from(!minimum.is_multiple_of(cases));
        Ok(Self {
            cases,
            limit,
            reserve,
            minimum,
            min_iterations,
            state: Mutex::new(BudgetState::default()),
        })
    }

    /// Override the declared limit for a bounded offline experiment.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Number of training plus validation cases in one declared iteration.
    pub const fn cases(&self) -> usize {
        self.cases
    }

    /// Declared logical evaluation limit.
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Slots reserved for one complete subsequent iteration.
    pub const fn reserve(&self) -> usize {
        self.reserve
    }

    /// Minimum slots needed for baseline validation and one proposed edit.
    pub const fn minimum(&self) -> usize {
        self.minimum
    }

    /// Smallest iteration count that reaches [`GepaBudget::minimum`].
    pub const fn min_iterations(&self) -> usize {
        self.min_iterations
    }

    fn lock_state(&self) -> MutexGuard<'_, BudgetState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Record a completed optimizer checkpoint and decide whether search must stop.
    pub fn should_stop(&self, total_num_evals: usize) -> bool {
        self.lock_state().evaluations_charged = Some(total_num_evals);
        total_num_evals.saturating_add(self.reserve) > self.limit
    }

    /// Check that an entire batch fits without charging its cases early.
    pub fn begin_batch(&self, slots: usize) -> Result<()> {
        let state = self.lock_state();
        let reserved = state
            .attempted
            .checked_add(slots)
            .ok_or_else(|| OptimizeError::value("GEPA batch reservation overflow"))?;
        if reserved > self.limit {
            return Err(OptimizeError::value(
                "GEPA refused to exceed its logical evaluation limit",
            ));
        }
        Ok(())
    }

    /// Charge one logical slot before its first physical task attempt.
    pub fn start_slot(&self) -> Result<()> {
        let mut state = self.lock_state();
        if state.attempted >= self.limit {
            return Err(OptimizeError::value(
                "GEPA refused to exceed its logical evaluation limit",
            ));
        }
        state.attempted = state
            .attempted
            .checked_add(1)
            .ok_or_else(|| OptimizeError::value("GEPA logical evaluation count overflow"))?;
        Ok(())
    }

    /// Publish all slots charged so far after a whole batch finishes.
    pub fn complete_batch(&self) {
        let attempted = self.lock_state().attempted;
        self.lock_state().evaluations_charged = Some(attempted);
    }

    /// Leave the charge unknown when baseline validation could not finish.
    pub fn abandon_baseline(&self) {
        self.lock_state().evaluations_charged = None;
    }

    /// Count an actual metric invocation immediately before it starts.
    pub fn metric_started(&self, phase: MetricPhase) -> Result<()> {
        let mut state = self.lock_state();
        let calls = &mut state.calls;
        let count = match phase {
            MetricPhase::Scoring => &mut calls.scoring,
            MetricPhase::Feedback => &mut calls.feedback,
        };
        *count = count
            .checked_add(1)
            .ok_or_else(|| OptimizeError::value("GEPA metric call count overflow"))?;
        Ok(())
    }

    /// Record that the metric invocation in progress returned an error.
    pub fn metric_raised(&self) -> Result<()> {
        let mut state = self.lock_state();
        state.calls.raised = state
            .calls
            .raised
            .checked_add(1)
            .ok_or_else(|| OptimizeError::value("GEPA raised metric count overflow"))?;
        Ok(())
    }

    /// Snapshot logical charges and actual metric calls at one reporting boundary.
    pub fn report(&self) -> GepaBudgetReport {
        let state = self.lock_state();
        GepaBudgetReport {
            evaluation_limit: u64::try_from(self.limit).unwrap_or(u64::MAX),
            iteration_reserve: u64::try_from(self.reserve).unwrap_or(u64::MAX),
            evaluations_charged: state
                .evaluations_charged
                .map(|count| u64::try_from(count).unwrap_or(u64::MAX)),
            metric_calls: state.calls,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{GepaBudget, MERGE_SAMPLE, MetricPhase};

    #[test]
    fn report_before_the_baseline_finishes_has_no_charge() {
        let budget = GepaBudget::new(2, 10, 5);
        assert!(budget.is_ok());
        let Ok(budget) = budget else {
            return;
        };
        let report = budget.report();
        assert_eq!(report.evaluations_charged, None);
        assert_eq!(report.evaluation_limit, 30);
        assert_eq!(report.iteration_reserve, 11);
        assert_eq!(report.metric_calls.scoring, 0);
        assert_eq!(
            report.to_value(),
            json!({
                "evaluation_limit": 30,
                "iteration_reserve": 11,
                "evaluations_charged": null,
                "metric_calls": {"scoring": 0, "feedback": 0, "raised": 0}
            })
        );
    }

    #[test]
    fn minimum_and_reserve_match_every_split_shape() {
        for (train, val, validation) in [(10, 5, 5), (5, 20, 20), (2, 2, 2), (8, 0, 8)] {
            let budget = GepaBudget::new(1, train, val);
            assert!(budget.is_ok());
            let Ok(budget) = budget else {
                continue;
            };
            assert_eq!(budget.reserve(), 6 + validation);
            assert_eq!(budget.minimum(), 2 * validation + 6);
            assert_eq!(
                budget.min_iterations(),
                budget.minimum().div_ceil(train + val)
            );
        }
    }

    #[test]
    fn merge_fits_the_same_reserve_at_its_boundary() {
        for seed in [5, 7] {
            let validation = 10;
            let start = 100 + seed;
            let budget = GepaBudget::new(1, 10, validation);
            assert!(budget.is_ok());
            let Ok(budget) = budget else {
                continue;
            };
            let budget = budget.with_limit(200);
            assert!(MERGE_SAMPLE + validation <= budget.reserve());
            assert!(!budget.should_stop(start));
            let exact = GepaBudget::new(1, 10, validation);
            assert!(exact.is_ok());
            let Ok(exact) = exact else {
                continue;
            };
            let exact_limit = start + exact.reserve();
            let exact = exact.with_limit(exact_limit);
            assert!(!exact.should_stop(start));
            let short = GepaBudget::new(1, 10, validation);
            assert!(short.is_ok());
            let Ok(short) = short else {
                continue;
            };
            let short_limit = start + short.reserve() - 1;
            let short = short.with_limit(short_limit);
            assert!(short.should_stop(start));
        }
    }

    #[test]
    fn failed_tasks_are_charged_without_being_scored() {
        let budget = GepaBudget::new(3, 10, 5);
        assert!(budget.is_ok());
        let Ok(budget) = budget else {
            return;
        };
        assert!(budget.begin_batch(5).is_ok());
        for _ in 0..5 {
            assert!(budget.start_slot().is_ok());
            assert!(budget.metric_started(MetricPhase::Scoring).is_ok());
        }
        budget.complete_batch();
        assert!(budget.begin_batch(3).is_ok());
        for _ in 0..3 {
            assert!(budget.start_slot().is_ok());
        }
        budget.complete_batch();
        assert!(budget.metric_started(MetricPhase::Feedback).is_ok());
        let report = budget.report();
        assert_eq!(report.evaluations_charged, Some(8));
        assert!(report.metric_calls.scoring < report.evaluations_charged.unwrap_or(0));
        assert!(report.metric_calls.feedback > 0);
        assert!(report.evaluations_charged.unwrap_or(0) <= report.evaluation_limit);
    }

    #[test]
    fn raised_metric_calls_are_reported_without_publishing_the_batch() {
        let budget = GepaBudget::new(1, 10, 5).map(|budget| budget.with_limit(16));
        assert!(budget.is_ok());
        let Ok(budget) = budget else {
            return;
        };
        for _ in 0..8 {
            assert!(budget.start_slot().is_ok());
            assert!(budget.metric_started(MetricPhase::Scoring).is_ok());
            assert!(budget.metric_raised().is_ok());
        }
        let report = budget.report();
        assert_eq!(report.metric_calls.scoring, 8);
        assert_eq!(report.metric_calls.feedback, 0);
        assert_eq!(report.metric_calls.raised, 8);
        assert_eq!(report.evaluations_charged, None);
        budget.complete_batch();
        assert_eq!(budget.report().evaluations_charged, Some(8));
    }

    #[test]
    fn failed_baseline_leaves_the_charge_unknown() {
        let budget = GepaBudget::new(1, 10, 5);
        assert!(budget.is_ok());
        let Ok(budget) = budget else {
            return;
        };
        assert!(budget.start_slot().is_ok());
        assert!(budget.metric_started(MetricPhase::Scoring).is_ok());
        assert!(budget.metric_raised().is_ok());
        budget.complete_batch();
        budget.abandon_baseline();
        assert_eq!(budget.report().evaluations_charged, None);
        assert_eq!(budget.report().metric_calls.scoring, 1);
        assert_eq!(budget.report().metric_calls.raised, 1);
    }

    #[test]
    fn invalid_sizes_and_cap_crossings_return_errors() {
        assert!(GepaBudget::new(1, 0, 0).is_err());
        assert!(GepaBudget::new(usize::MAX, 2, 1).is_err());
        let budget = GepaBudget::new(1, 2, 1).map(|budget| budget.with_limit(1));
        assert!(budget.is_ok());
        let Ok(budget) = budget else {
            return;
        };
        assert!(budget.begin_batch(2).is_err());
        assert!(budget.start_slot().is_ok());
        assert!(budget.start_slot().is_err());
        assert_eq!(budget.report().evaluations_charged, None);
    }
}
