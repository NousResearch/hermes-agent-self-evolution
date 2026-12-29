//! Configuration and source repository discovery.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{EvolutionError, Result};

const REPOSITORY_ERROR: &str = "Cannot find hermes-agent repo. Set HERMES_AGENT_REPO env var or ensure it exists at ~/.hermes/hermes-agent";

/// Configuration for an evolution run.
#[allow(clippy::struct_excessive_bools)]
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct EvolutionConfig {
    /// Optional source repository path discovered at construction time.
    pub hermes_agent_path: Option<PathBuf>,
    /// GEPA logical iteration allowance; MIPRO selects its automatic budget instead.
    pub iterations: usize,
    /// Number of candidates in each population.
    pub population_size: usize,
    /// Number of parallel evaluation workers.
    pub num_threads: usize,
    /// Seed used for reproducible runs.
    pub seed: u64,
    /// Reflection endpoint identifier.
    pub optimizer_model: String,
    /// Evaluation endpoint identifier.
    pub eval_model: String,
    /// Scoring endpoint identifier.
    pub judge_model: String,
    /// Maximum skill size in bytes.
    pub max_skill_size: usize,
    /// Maximum tool description size in characters.
    pub max_tool_desc_size: usize,
    /// Maximum parameter description size in characters.
    pub max_param_desc_size: usize,
    /// Maximum fractional prompt growth over the baseline.
    pub max_prompt_growth: f64,
    /// Minimum retained share of baseline code spans.
    pub min_content_retention: f64,
    /// Total number of evaluation examples to generate.
    pub eval_dataset_size: usize,
    /// Fraction allocated to training examples.
    pub train_ratio: f64,
    /// Fraction allocated to validation examples.
    pub val_ratio: f64,
    /// Fraction allocated to holdout examples.
    pub holdout_ratio: f64,
    /// Required significance level for an improvement.
    pub significance_alpha: f64,
    /// Whether the test suite gate is enabled.
    pub run_pytest: bool,
    /// Test suite timeout in seconds.
    pub test_timeout_seconds: u64,
    /// Whether the expensive regression gate is enabled.
    pub run_tblite: bool,
    /// Maximum permitted fractional regression.
    pub tblite_regression_threshold: f64,
    /// Directory in which run outputs are written.
    pub output_dir: PathBuf,
    /// Whether a pull request should be created.
    pub create_pr: bool,
}

impl Default for EvolutionConfig {
    fn default() -> Self {
        Self {
            hermes_agent_path: discover_hermes_agent_path(),
            iterations: 10,
            population_size: 5,
            num_threads: 4,
            seed: 0,
            optimizer_model: String::new(),
            eval_model: String::new(),
            judge_model: String::new(),
            max_skill_size: 15_000,
            max_tool_desc_size: 500,
            max_param_desc_size: 200,
            max_prompt_growth: 0.2,
            min_content_retention: 0.8,
            eval_dataset_size: 20,
            train_ratio: 0.5,
            val_ratio: 0.25,
            holdout_ratio: 0.25,
            significance_alpha: 0.05,
            run_pytest: true,
            test_timeout_seconds: 300,
            run_tblite: false,
            tblite_regression_threshold: 0.02,
            output_dir: PathBuf::from("./output"),
            create_pr: true,
        }
    }
}

/// Find the source repository, returning an error when it is unavailable.
pub fn get_hermes_agent_path() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent);
    get_hermes_agent_path_with(
        std::env::var("HERMES_AGENT_REPO").ok().as_deref(),
        home.as_deref(),
        repo_root,
    )
}

/// Find the source repository without failing when it is unavailable.
pub fn discover_hermes_agent_path() -> Option<PathBuf> {
    get_hermes_agent_path().ok()
}

/// Resolve an explicit repository override or fall back to discovery.
pub fn resolve_hermes_agent_path(hermes_repo: Option<&str>) -> Result<PathBuf> {
    match hermes_repo {
        Some(value) if !value.is_empty() => {
            let home = std::env::var_os("HOME").map(PathBuf::from);
            Ok(expand_user(value, home.as_deref()))
        }
        _ => get_hermes_agent_path(),
    }
}

/// Find a repository using explicit environment, home, and checkout inputs.
pub fn get_hermes_agent_path_with(
    env_val: Option<&str>,
    home: Option<&Path>,
    repo_root: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(value) = env_val.filter(|value| !value.is_empty()) {
        let path = expand_user(value, home);
        if path.exists() {
            return Ok(path);
        }
    }

    if let Some(home) = home {
        let path = home.join(".hermes").join("hermes-agent");
        if path.exists() {
            return Ok(path);
        }
    }

    if let Some(root) = repo_root {
        let path = root.join("hermes-agent");
        if path.exists() {
            return Ok(path);
        }
    }

    Err(EvolutionError::FileNotFound(REPOSITORY_ERROR.to_owned()))
}

fn expand_user(value: &str, home: Option<&Path>) -> PathBuf {
    match home {
        Some(home) if value == "~" => home.to_path_buf(),
        Some(home) => value.strip_prefix("~/").map_or_else(
            || PathBuf::from(value),
            |suffix| home.join(suffix.trim_start_matches('/')),
        ),
        None => PathBuf::from(value),
    }
}
