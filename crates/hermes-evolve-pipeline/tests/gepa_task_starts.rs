//! Run-local physical task-start caps for reflective GEPA searches.

use std::cell::{Cell, RefCell};
use std::sync::Barrier;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::SkillMetric;
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::UsageSnapshot;
use hermes_evolve_lm::client::{LlmClient, LlmRequest, LlmResponse, MockLlm};
use hermes_evolve_optimize::gepa_budget::{GepaBudget, GepaBudgetReport};
use hermes_evolve_optimize::proposer::{ReflectionLm, SkillEditProposer};
use hermes_evolve_optimize::skill_module::SkillPredictor;
use hermes_evolve_pipeline::optimizer::{OptimizeRequest, SkillOptimizer};
use hermes_evolve_pipeline::{OptimizerKind, ReflectiveOptimizer};

const BASELINE: &str = "start";

#[derive(Debug)]
struct SearchRun {
    report: GepaBudgetReport,
    reconciled: bool,
    seen: usize,
    outcome: Result<String, String>,
}

#[derive(Debug, Default)]
struct Calls(Cell<usize>);

impl Calls {
    fn increment(&self) {
        self.0.set(self.0.get().saturating_add(1));
    }

    fn seen(&self) -> usize {
        self.0.get()
    }
}

trait CountedPredictor: SkillPredictor {
    fn seen(&self) -> usize;
}

#[derive(Debug, Default)]
struct RulesPredictor {
    calls: Calls,
}

impl SkillPredictor for RulesPredictor {
    fn predict(&self, skill_text: &str, task_input: &str) -> Result<String, LmError> {
        self.calls.increment();
        Ok(rules_output(skill_text, task_input))
    }
}

impl CountedPredictor for RulesPredictor {
    fn seen(&self) -> usize {
        self.calls.seen()
    }
}

struct NestedPredictor<F> {
    calls: Calls,
    fired: Cell<bool>,
    on_first: F,
}

impl<F> NestedPredictor<F> {
    fn new(on_first: F) -> Self {
        Self {
            calls: Calls::default(),
            fired: Cell::new(false),
            on_first,
        }
    }
}

impl<F> SkillPredictor for NestedPredictor<F>
where
    F: Fn() -> Result<(), String>,
{
    fn predict(&self, skill_text: &str, task_input: &str) -> Result<String, LmError> {
        self.calls.increment();
        if !self.fired.replace(true) {
            (self.on_first)().map_err(LmError::Client)?;
        }
        Ok(rules_output(skill_text, task_input))
    }
}

impl<F> CountedPredictor for NestedPredictor<F>
where
    F: Fn() -> Result<(), String>,
{
    fn seen(&self) -> usize {
        self.calls.seen()
    }
}

struct NestedClient<F> {
    inner: MockLlm,
    fired: Cell<bool>,
    on_first: F,
}

impl<F> NestedClient<F> {
    fn new(on_first: F) -> Self {
        Self {
            inner: MockLlm::new(responses(128)),
            fired: Cell::new(false),
            on_first,
        }
    }
}

impl<F> LlmClient for NestedClient<F>
where
    F: Fn() -> Result<(), String>,
{
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse, LmError> {
        if !self.fired.replace(true) {
            (self.on_first)().map_err(LmError::Client)?;
        }
        self.inner.complete(request)
    }
}

fn rules_output(skill_text: &str, task_input: &str) -> String {
    let number = task_input
        .rsplit_once('-')
        .and_then(|(_, suffix)| suffix.parse::<usize>().ok())
        .unwrap_or(0);
    if skill_text.contains(&format!("rule{}", number % 5)) {
        "yes".to_owned()
    } else {
        "no".to_owned()
    }
}

fn responses(count: usize) -> Vec<LlmResponse> {
    (0..count)
        .map(|index| {
            LlmResponse::new(
                format!("<skill>start rule{index}</skill>"),
                UsageSnapshot::default(),
            )
        })
        .collect()
}

fn examples(prefix: &str, numbers: std::ops::Range<usize>) -> Vec<EvalExample> {
    numbers
        .map(|number| EvalExample::new(format!("{prefix}-{number}"), "exact:yes"))
        .collect()
}

fn search(cap: bool) -> Result<SearchRun, String> {
    let predictor = RulesPredictor::default();
    let reflection = MockLlm::new(responses(128));
    search_with(cap, &predictor, &reflection)
}

fn search_with<P: CountedPredictor>(
    cap: bool,
    predictor: &P,
    reflection: &dyn LlmClient,
) -> Result<SearchRun, String> {
    let iterations = 2;
    let config = EvolutionConfig {
        iterations,
        ..EvolutionConfig::default()
    };
    let train = examples("train", 0..3);
    let val = examples("val", 100..103);
    let metric = SkillMetric::exact();
    let mut optimizer = ReflectiveOptimizer::new(ReflectionLm::new(reflection, "reflection"));
    let mut proposer =
        SkillEditProposer::new(BASELINE, 4_096, 0.0).map_err(|error| error.to_string())?;
    let mut budget =
        GepaBudget::new(iterations, train.len(), val.len()).map_err(|error| error.to_string())?;
    if cap {
        budget.cap_starts();
    }
    let mut request = OptimizeRequest {
        optimizer: OptimizerKind::Gepa,
        iterations,
        baseline_body: BASELINE,
        frontmatter: "name: example\ndescription: example",
        proposer: &mut proposer,
        config: &config,
        task_model: "task",
        reflection_model: "reflection",
        train: &train,
        val: &val,
        predictor,
        metric: &metric,
        seed: 0,
        gepa_budget: Some(&mut budget),
    };
    let outcome = optimizer
        .optimize(&mut request)
        .map_err(|error| error.to_string());
    Ok(SearchRun {
        report: budget.report(),
        reconciled: budget.starts_reconciled(),
        seen: predictor.seen(),
        outcome,
    })
}

fn seen_u64(run: &SearchRun) -> u64 {
    u64::try_from(run.seen).unwrap_or(u64::MAX)
}

fn assert_capped(run: &SearchRun) {
    assert!(run.outcome.is_ok(), "{:?}", run.outcome);
    let seen = seen_u64(run);
    assert_eq!(run.report.task_starts, Some(seen));
    assert_eq!(run.report.task_starts_refused, Some(0));
    assert_eq!(run.report.evaluations_charged, Some(seen));
    assert_eq!(run.report.metric_calls.scoring, seen);
    assert!(run.reconciled);
}

fn assert_stock(run: &SearchRun) {
    assert!(run.outcome.is_ok(), "{:?}", run.outcome);
    assert_eq!(run.report.task_starts, None);
    assert_eq!(run.report.task_starts_refused, None);
    assert_eq!(run.report.evaluations_charged, Some(seen_u64(run)));
    assert!(run.reconciled);
}

#[test]
fn cap_is_local_to_its_run_when_runs_overlap() -> Result<(), String> {
    let barrier = std::sync::Arc::new(Barrier::new(4));
    let cases = [true, false, true, false];
    let mut workers = Vec::new();
    for cap in cases {
        let barrier = std::sync::Arc::clone(&barrier);
        workers.push((
            cap,
            std::thread::spawn(move || {
                barrier.wait();
                search(cap)
            }),
        ));
    }
    let mut runs = Vec::new();
    for (cap, worker) in workers {
        let run = worker
            .join()
            .map_err(|_| "overlapping search panicked".to_owned())??;
        runs.push((cap, run));
    }
    assert_eq!(runs.len(), 4);
    for (cap, run) in &runs {
        if *cap {
            assert_capped(run);
        } else {
            assert_stock(run);
        }
    }
    Ok(())
}

fn record_nested(runs: &RefCell<Vec<SearchRun>>, cap: bool) -> Result<(), String> {
    let run = search(cap)?;
    runs.borrow_mut().push(run);
    Ok(())
}

#[test]
fn cap_ignores_a_search_nested_in_a_task_or_proposal() -> Result<(), String> {
    for proposal in [false, true] {
        for inner_cap in [false, true] {
            let nested = RefCell::new(Vec::new());
            let outer = if proposal {
                let predictor = RulesPredictor::default();
                let reflection = NestedClient::new(|| record_nested(&nested, inner_cap));
                search_with(true, &predictor, &reflection)?
            } else {
                let predictor = NestedPredictor::new(|| record_nested(&nested, inner_cap));
                let reflection = MockLlm::new(responses(128));
                search_with(true, &predictor, &reflection)?
            };
            assert_capped(&outer);
            let nested = nested.into_inner();
            assert_eq!(nested.len(), 1);
            for run in &nested {
                if inner_cap {
                    assert_capped(run);
                } else {
                    assert_stock(run);
                }
            }
        }
    }
    Ok(())
}
