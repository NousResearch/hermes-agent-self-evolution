//! Hard constraint gates applied to evolved artifacts.
//!
//! Size, growth, content retention, non-empty, and skill structure checks are
//! delegated to [`hermes_evolve_text::constraints`], which shares frontmatter
//! parsing and code-span extraction with the rest of the text pipeline. This
//! module wires those checks to [`EvolutionConfig`] and adds the reference
//! test-suite and disposable-checkout gates.

use std::path::{Path, PathBuf};

use hermes_evolve_core::config::EvolutionConfig;

use crate::pycompat::trim_python;

pub use hermes_evolve_text::constraints::{
    ArtifactType, ConstraintLimits, ConstraintResult, char_count, check_content_retention,
    check_growth, check_non_empty, check_size, check_skill_constraints, check_skill_structure,
    code_span_retention, extract_code_spans, has_nested_frontmatter, prose_retention_failure,
};

/// Identifier of the test-suite gate.
const TEST_SUITE: &str = "test_suite";
/// Failure message for a checkout whose tracked skill differs from the baseline.
const UNCHANGED_SKILL: &str = "Expected an unchanged, tracked skill at HEAD";
/// Failure message for a candidate modified while the test suite ran.
const CHANGED_CANDIDATE: &str = "Candidate changed during tests";

/// Build constraint limits from an evolution configuration.
pub fn limits_from_config(config: &EvolutionConfig) -> ConstraintLimits {
    ConstraintLimits {
        max_skill_size: config.max_skill_size,
        max_tool_desc_size: config.max_tool_desc_size,
        max_param_desc_size: config.max_param_desc_size,
        max_prompt_growth: config.max_prompt_growth,
        min_content_retention: config.min_content_retention,
    }
}

/// Map a reference artifact type name to its typed variant.
///
/// Unknown names map to [`ArtifactType::Other`], which applies the skill size
/// budget as the reference validator's default branch.
pub fn artifact_type_from_name(name: &str) -> ArtifactType {
    match name {
        "skill" => ArtifactType::Skill,
        "tool_description" => ArtifactType::ToolDescription,
        "param_description" => ArtifactType::ParamDescription,
        _ => ArtifactType::Other,
    }
}

/// Outcome reported by a test-suite runner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestSuiteOutcome {
    /// The test command finished with an exit status and captured output.
    Completed {
        /// Exit status returned by the test command.
        returncode: i32,
        /// Captured standard output.
        stdout: String,
    },
    /// The test command exceeded its timeout.
    TimedOut,
    /// The test command could not be started or observed.
    Failed(String),
}

/// Executes the repository test suite for a checkout.
pub trait TestSuiteRunner {
    /// Run tests rooted at `repo` with an optional environment repository and
    /// the configured timeout in seconds.
    fn run(
        &self,
        repo: &Path,
        environment: Option<&Path>,
        timeout_seconds: u64,
    ) -> TestSuiteOutcome;
}

/// A disposable checkout used to test a candidate skill without touching the
/// source tree.
pub trait CandidateEnvironment {
    /// Error reported while preparing or inspecting the checkout, convertible
    /// into a failure message.
    type Error: Into<String>;

    /// Resolve `source` to a path relative to the resolved `repo` root.
    fn relative_source(&self, repo: &Path, source: &Path) -> Result<PathBuf, Self::Error>;

    /// Clone `repo` into a disposable tree and return its root.
    fn clone_repo(&mut self, repo: &Path) -> Result<PathBuf, Self::Error>;

    /// Report whether `relative` is a regular file inside `root` without
    /// following a link outside the tree.
    fn is_regular_file(&self, root: &Path, relative: &Path) -> Result<bool, Self::Error>;

    /// Read the UTF-8 file at `relative` inside `root`.
    fn read_file(&self, root: &Path, relative: &Path) -> Result<String, Self::Error>;

    /// Replace the UTF-8 file at `relative` inside `root` with `text`.
    fn write_file(&mut self, root: &Path, relative: &Path, text: &str) -> Result<(), Self::Error>;
}

/// Validates evolved artifacts against configuration-driven hard constraints.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConstraintValidator {
    /// Configuration supplying limits and the test-suite timeout.
    pub config: EvolutionConfig,
}

impl ConstraintValidator {
    /// Build a validator from an evolution configuration.
    pub fn new(config: EvolutionConfig) -> Self {
        Self { config }
    }

    /// Snapshot the limits derived from the current configuration.
    pub fn limits(&self) -> ConstraintLimits {
        limits_from_config(&self.config)
    }

    /// Run every applicable constraint in reference order: size, growth and
    /// content retention when a non-empty baseline is supplied, non-empty,
    /// and skill structure.
    pub fn validate_all(
        &self,
        artifact_text: &str,
        artifact_type: ArtifactType,
        baseline_text: Option<&str>,
    ) -> Vec<ConstraintResult> {
        hermes_evolve_text::constraints::ConstraintValidator::new(self.limits()).validate_all(
            artifact_text,
            artifact_type,
            baseline_text,
        )
    }

    /// Run every applicable constraint using the reference artifact type name.
    pub fn validate_all_named(
        &self,
        artifact_text: &str,
        artifact_type: &str,
        baseline_text: Option<&str>,
    ) -> Vec<ConstraintResult> {
        self.validate_all(
            artifact_text,
            artifact_type_from_name(artifact_type),
            baseline_text,
        )
    }

    /// Validate a tool description's size budget and non-empty requirement.
    pub fn check_tool_description(&self, text: &str) -> Vec<ConstraintResult> {
        self.validate_all(text, ArtifactType::ToolDescription, None)
    }

    /// Validate a parameter description's size budget and non-empty requirement.
    pub fn check_param_description(&self, text: &str) -> Vec<ConstraintResult> {
        self.validate_all(text, ArtifactType::ParamDescription, None)
    }

    /// Check that `text` fits the size budget for `artifact_type`.
    pub fn check_size(&self, text: &str, artifact_type: ArtifactType) -> ConstraintResult {
        check_size(text, artifact_type, &self.limits())
    }

    /// Check that `text` did not grow beyond the configured fraction of
    /// `baseline`.
    pub fn check_growth(&self, text: &str, baseline: &str) -> ConstraintResult {
        check_growth(text, baseline, &self.limits())
    }

    /// Check that `text` keeps the configured share of the baseline's content.
    pub fn check_content_retention(&self, text: &str, baseline: &str) -> ConstraintResult {
        check_content_retention(text, baseline, &self.limits())
    }

    /// Check that `text` is non-empty after trimming.
    #[allow(clippy::unused_self)]
    pub fn check_non_empty(&self, text: &str) -> ConstraintResult {
        check_non_empty(text)
    }

    /// Check that `text` has valid skill frontmatter and a Markdown body.
    #[allow(clippy::unused_self)]
    pub fn check_skill_structure(&self, text: &str) -> ConstraintResult {
        check_skill_structure(text)
    }

    /// Exercise a tracked skill in a disposable checkout without modifying the
    /// source tree.
    ///
    /// The environment supplies checkout operations and the runner executes
    /// the test suite. Any checkout failure is reported as a failing
    /// `test_suite` result with a `Could not test candidate:` prefix.
    pub fn test_candidate<E, R>(
        &self,
        environment: &mut E,
        runner: &R,
        repo: &Path,
        source: &Path,
        baseline: &str,
        candidate: &str,
    ) -> ConstraintResult
    where
        E: CandidateEnvironment,
        R: TestSuiteRunner,
    {
        self.try_test_candidate(environment, runner, repo, source, baseline, candidate)
            .unwrap_or_else(|message| {
                ConstraintResult::fail(TEST_SUITE, format!("Could not test candidate: {message}"))
            })
    }

    fn try_test_candidate<E, R>(
        &self,
        environment: &mut E,
        runner: &R,
        repo: &Path,
        source: &Path,
        baseline: &str,
        candidate: &str,
    ) -> Result<ConstraintResult, String>
    where
        E: CandidateEnvironment,
        R: TestSuiteRunner,
    {
        let relative = environment
            .relative_source(repo, source)
            .map_err(Into::into)?;
        let tree = environment.clone_repo(repo).map_err(Into::into)?;
        let regular = environment
            .is_regular_file(&tree, &relative)
            .map_err(Into::into)?;
        if !regular {
            return Err(UNCHANGED_SKILL.to_owned());
        }
        let contents = environment
            .read_file(&tree, &relative)
            .map_err(Into::into)?;
        if contents != baseline {
            return Err(UNCHANGED_SKILL.to_owned());
        }
        environment
            .write_file(&tree, &relative, candidate)
            .map_err(Into::into)?;
        let result = self.run_test_suite_with(runner, &tree, Some(repo));
        let final_contents = environment
            .read_file(&tree, &relative)
            .map_err(Into::into)?;
        if final_contents != candidate {
            return Err(CHANGED_CANDIDATE.to_owned());
        }
        Ok(result)
    }

    /// Run the full repository test suite with an optional environment repository.
    pub fn run_test_suite_with<R: TestSuiteRunner>(
        &self,
        runner: &R,
        repo: &Path,
        environment: Option<&Path>,
    ) -> ConstraintResult {
        let timeout = self.config.test_timeout_seconds;
        let outcome = runner.run(repo, environment, timeout);
        test_suite_result(outcome, timeout)
    }

    /// Run the full repository test suite.
    pub fn run_test_suite<R: TestSuiteRunner>(&self, runner: &R, repo: &Path) -> ConstraintResult {
        self.run_test_suite_with(runner, repo, None)
    }
}

/// Convert a runner outcome into a reference-compatible constraint result.
fn test_suite_result(outcome: TestSuiteOutcome, timeout_seconds: u64) -> ConstraintResult {
    match outcome {
        TestSuiteOutcome::Completed { returncode, stdout } => {
            if returncode == 0 {
                ConstraintResult::pass(TEST_SUITE, "All tests passed")
                    .with_details(last_stdout_line(&stdout))
            } else {
                ConstraintResult::fail(TEST_SUITE, "Test suite failed")
                    .with_details(last_stdout_lines(&stdout, 5))
            }
        }
        TestSuiteOutcome::TimedOut => ConstraintResult::fail(
            TEST_SUITE,
            format!("Test suite timed out ({timeout_seconds}s)"),
        ),
        TestSuiteOutcome::Failed(message) => {
            ConstraintResult::fail(TEST_SUITE, format!("Failed to run tests: {message}"))
        }
    }
}

/// Return the final line of captured test output.
fn last_stdout_line(stdout: &str) -> String {
    if stdout.is_empty() {
        return String::new();
    }
    trim_python(stdout)
        .split('\n')
        .next_back()
        .unwrap_or_default()
        .to_owned()
}

/// Return the final `count` lines of captured test output.
fn last_stdout_lines(stdout: &str, count: usize) -> String {
    if stdout.is_empty() {
        return String::new();
    }
    let trimmed = trim_python(stdout);
    let lines: Vec<&str> = trimmed.split('\n').collect();
    let start = lines.len().saturating_sub(count);
    lines
        .get(start..)
        .map_or_else(String::new, |tail| tail.join("\n"))
}
