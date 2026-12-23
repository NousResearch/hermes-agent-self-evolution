//! Optimizer boundary and prompt-budget helpers.

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::types::EvalExample;
use hermes_evolve_gates::SkillMetric;
use hermes_evolve_optimize::gepa_budget::GepaBudget;
use hermes_evolve_optimize::proposer::SkillEditProposer;
use hermes_evolve_optimize::skill_module::{SkillDocument, SkillPredictor, reassemble_skill};
use hermes_evolve_text::constraints::char_count;

use crate::Result;
use crate::options::OptimizerKind;
use crate::util::{ensure_finite, trunc_to_usize, usize_to_f64};

/// Context supplied to an optimizer for one run.
pub struct OptimizeRequest<'a> {
    /// Optimizer family requested by the caller.
    pub optimizer: OptimizerKind,
    /// GEPA logical iteration allowance; MIPRO selects its automatic budget instead.
    pub iterations: usize,
    /// Baseline skill body without frontmatter.
    pub baseline_body: &'a str,
    /// Baseline frontmatter text.
    pub frontmatter: &'a str,
    /// Constraint-aware proposer seeded with the body character budget.
    pub proposer: &'a mut SkillEditProposer,
    /// Effective run configuration.
    pub config: &'a EvolutionConfig,
    /// Model identifier used for task execution.
    pub task_model: &'a str,
    /// Model identifier used for reflective proposals.
    pub reflection_model: &'a str,
    /// Training examples available for reflective minibatches.
    pub train: &'a [EvalExample],
    /// Validation examples used to rank candidates, falling back to training rows.
    pub val: &'a [EvalExample],
    /// Task execution boundary shared with holdout scoring.
    pub predictor: &'a dyn SkillPredictor,
    /// Fitness metric shared with holdout scoring.
    pub metric: &'a SkillMetric,
    /// Deterministic run seed.
    pub seed: u64,
    /// Logical evaluation ledger required for GEPA and absent for MIPRO.
    pub gepa_budget: Option<&'a mut GepaBudget>,
}

/// Produces a candidate skill body from the baseline context.
pub trait SkillOptimizer {
    /// Run optimization and return a candidate body.
    fn optimize(&mut self, request: &mut OptimizeRequest<'_>) -> Result<String>;
}

/// Largest skill body, in characters, that still satisfies size and growth limits.
///
/// The calculation assembles the frontmatter with an empty body to measure
/// structural overhead, scales the original raw size by the configured growth
/// allowance, clamps to the size limit, and subtracts the overhead.
pub fn body_char_budget(skill: &SkillDocument, config: &EvolutionConfig) -> Result<usize> {
    ensure_finite(config.max_prompt_growth, "max_prompt_growth")?;
    let overhead = char_count(&reassemble_skill(&skill.frontmatter, ""));
    let growth = 1.0 + config.max_prompt_growth;
    let scaled = ensure_finite(
        usize_to_f64(char_count(&skill.raw)) * growth,
        "prompt growth",
    )?;
    let max_full = trunc_to_usize(scaled, "prompt growth")?.min(config.max_skill_size);
    Ok(max_full.saturating_sub(overhead))
}
