//! Integration tests for constraint gates, fitness metrics, process outcome,
//! and local probe contracts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::similar_names,
    clippy::type_complexity
)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use hermes_evolve_gates::constraints::{
    ArtifactType, CandidateEnvironment, ConstraintLimits, ConstraintValidator, TestSuiteOutcome,
    TestSuiteRunner, artifact_type_from_name, char_count, check_skill_constraints,
    code_span_retention, extract_code_spans, limits_from_config,
};
use hermes_evolve_gates::error::GatesError;
use hermes_evolve_gates::fitness::{
    FitnessScore, ScoreValue, canonical_object, exact_target, heuristic_score, parse_score,
};
use hermes_evolve_gates::judge::{
    JudgeRequest, JudgeResult, LLMJudge, RubricJudge, length_penalty, score_judge_result,
};
use hermes_evolve_gates::local_probe::{
    DEFAULT_TIMEOUT_SECONDS, LOCAL_MODELS, LocalProbeTransport, PROBE_CONTENT_TYPE, PROBE_HOST,
    PROBE_PATH, PROBE_PORT, ProbeHttpResponse, ProbeRequest, local_chat_with,
    local_probe_model_from,
};
use hermes_evolve_gates::metric::{
    GoldExample, Prediction, SkillMetric, make_skill_metric, skill_fitness_metric,
};
use hermes_evolve_gates::process_outcome::{ProcessOutcome, assess};
use hermes_evolve_gates::{EvolutionConfig, Result};
use serde_json::{Value, json};
use tempfile::tempdir;

/// Asserts two floats are equal within a small tolerance.
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

/// Builds a skill document from frontmatter text and a body.
fn skill_document(frontmatter: &str, body: &str) -> String {
    format!("---\n{frontmatter}\n---\n\n{body}")
}

/// A realistic baseline skill with inline and fenced code spans.
fn baseline_skill() -> String {
    skill_document(
        "name: demo\ndescription: Demo skill",
        "# Steps\nRun `gh pr view --json mergeStateStatus` first.\n\n```bash\ngit push -u origin HEAD\n```",
    )
}

/// Builds a valid local probe packet.
fn probe_packet(model: &str) -> Value {
    json!({
        "model": model,
        "stream": false,
        "messages": [{"role": "user", "content": "hello"}]
    })
}

/// Builds a complete successful local probe response.
fn complete_decision(model: &str) -> Value {
    json!({
        "model": model,
        "done": true,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": "42"},
        "eval_count": 2,
        "prompt_eval_count": 10
    })
}

/// Runs one local probe with a scripted HTTP response body.
fn probe_body(body: &Value, model: &str) -> Result<Value> {
    let transport = ScriptedTransport::with_status(200, body.to_string());
    local_chat_with(
        &transport,
        model,
        &probe_packet(model),
        DEFAULT_TIMEOUT_SECONDS,
    )
}

/// Test-suite runner that records calls and returns a fixed outcome.
struct ScriptedRunner {
    outcome: TestSuiteOutcome,
    calls: RefCell<Vec<(PathBuf, Option<PathBuf>, u64)>>,
}

impl ScriptedRunner {
    fn new(outcome: TestSuiteOutcome) -> Self {
        Self {
            outcome,
            calls: RefCell::new(Vec::new()),
        }
    }
}

impl TestSuiteRunner for ScriptedRunner {
    fn run(
        &self,
        repo: &Path,
        environment: Option<&Path>,
        timeout_seconds: u64,
    ) -> TestSuiteOutcome {
        self.calls.borrow_mut().push((
            repo.to_path_buf(),
            environment.map(Path::to_path_buf),
            timeout_seconds,
        ));
        self.outcome.clone()
    }
}

/// In-memory disposable checkout used to exercise the candidate gate.
struct FakeEnvironment {
    relative: std::result::Result<PathBuf, String>,
    clone: std::result::Result<PathBuf, String>,
    regular: std::result::Result<bool, String>,
    files: BTreeMap<PathBuf, String>,
    reads: Cell<usize>,
    corrupt_second_read: bool,
    write_error: Option<String>,
}

impl FakeEnvironment {
    fn new(root: &Path, relative: &str, contents: &str) -> Self {
        let mut files = BTreeMap::new();
        files.insert(root.join(relative), contents.to_owned());
        Self {
            relative: Ok(PathBuf::from(relative)),
            clone: Ok(root.to_path_buf()),
            regular: Ok(true),
            files,
            reads: Cell::new(0),
            corrupt_second_read: false,
            write_error: None,
        }
    }
}

impl CandidateEnvironment for FakeEnvironment {
    type Error = String;

    fn relative_source(
        &self,
        _repo: &Path,
        _source: &Path,
    ) -> std::result::Result<PathBuf, String> {
        self.relative.clone()
    }

    fn clone_repo(&mut self, _repo: &Path) -> std::result::Result<PathBuf, String> {
        self.clone.clone()
    }

    fn is_regular_file(&self, _root: &Path, _relative: &Path) -> std::result::Result<bool, String> {
        self.regular.clone()
    }

    fn read_file(&self, root: &Path, relative: &Path) -> std::result::Result<String, String> {
        let count = self.reads.get() + 1;
        self.reads.set(count);
        if self.corrupt_second_read && count >= 2 {
            return Ok("changed during tests".to_owned());
        }
        let path = root.join(relative);
        self.files
            .get(&path)
            .cloned()
            .ok_or_else(|| format!("missing {}", path.display()))
    }

    fn write_file(
        &mut self,
        root: &Path,
        relative: &Path,
        text: &str,
    ) -> std::result::Result<(), String> {
        if let Some(error) = &self.write_error {
            return Err(error.clone());
        }
        self.files.insert(root.join(relative), text.to_owned());
        Ok(())
    }
}

/// Judge evaluator with shared recorded requests.
#[derive(Clone)]
struct ScriptedJudge {
    result: std::result::Result<JudgeResult, GatesError>,
    requests: Rc<RefCell<Vec<(String, String, String)>>>,
}

impl ScriptedJudge {
    fn with_log(
        result: std::result::Result<JudgeResult, GatesError>,
    ) -> (Self, Rc<RefCell<Vec<(String, String, String)>>>) {
        let requests = Rc::new(RefCell::new(Vec::new()));
        (
            Self {
                result,
                requests: Rc::clone(&requests),
            },
            requests,
        )
    }
}

impl RubricJudge for ScriptedJudge {
    fn evaluate(&self, request: &JudgeRequest<'_>) -> Result<JudgeResult> {
        self.requests.borrow_mut().push((
            request.task_input.to_owned(),
            request.expected_behavior.to_owned(),
            request.agent_output.to_owned(),
        ));
        self.result.clone()
    }
}

/// Probe transport returning a fixed response and recording each request.
struct ScriptedTransport {
    response: std::result::Result<ProbeHttpResponse, GatesError>,
    requests: RefCell<Vec<ProbeRequest>>,
}

impl ScriptedTransport {
    fn new(response: std::result::Result<ProbeHttpResponse, GatesError>) -> Self {
        Self {
            response,
            requests: RefCell::new(Vec::new()),
        }
    }

    fn with_status(status: u16, body: String) -> Self {
        Self::new(Ok(ProbeHttpResponse { status, body }))
    }
}

impl LocalProbeTransport for ScriptedTransport {
    fn post_json(&self, request: &ProbeRequest) -> Result<ProbeHttpResponse> {
        self.requests.borrow_mut().push(request.clone());
        self.response.clone()
    }
}

#[test]
fn configuration_limits_follow_the_reference_defaults() {
    let config = EvolutionConfig::default();
    let limits = limits_from_config(&config);
    assert_eq!(limits, ConstraintLimits::default());
    assert_eq!(limits.max_skill_size, 15_000);
    assert_eq!(limits.max_tool_desc_size, 500);
    assert_eq!(limits.max_param_desc_size, 200);
    assert_close(limits.max_prompt_growth, 0.2);
    assert_close(limits.min_content_retention, 0.8);
    assert_eq!(ConstraintValidator::default().limits(), limits);
    assert_eq!(hermes_evolve_gates::CRATE_VERSION, "0.1.0");
}

#[test]
fn artifact_names_map_to_reference_kinds() {
    assert_eq!(artifact_type_from_name("skill"), ArtifactType::Skill);
    assert_eq!(
        artifact_type_from_name("tool_description"),
        ArtifactType::ToolDescription
    );
    assert_eq!(
        artifact_type_from_name("param_description"),
        ArtifactType::ParamDescription
    );
    assert_eq!(
        artifact_type_from_name("anything_else"),
        ArtifactType::Other
    );
    assert_eq!(artifact_type_from_name(""), ArtifactType::Other);
}

#[test]
fn size_gate_matches_reference_limits_and_messages() {
    let validator = ConstraintValidator::default();
    let at_limit = validator.check_size(&"x".repeat(15_000), ArtifactType::Skill);
    assert!(at_limit.passed);
    assert_eq!(at_limit.constraint_name, "size_limit");
    assert_eq!(at_limit.message, "Size OK: 15000/15000 chars");
    assert!(at_limit.details.is_none());

    let over_skill = validator.check_size(&"x".repeat(15_001), ArtifactType::Skill);
    assert!(!over_skill.passed);
    assert_eq!(
        over_skill.message,
        "Size exceeded: 15001/15000 chars (1 over)"
    );

    assert!(
        validator
            .check_size(&"x".repeat(500), ArtifactType::ToolDescription)
            .passed
    );
    let over_tool = validator.check_size(&"x".repeat(501), ArtifactType::ToolDescription);
    assert!(!over_tool.passed);
    assert_eq!(over_tool.message, "Size exceeded: 501/500 chars (1 over)");

    assert!(
        validator
            .check_size(&"x".repeat(200), ArtifactType::ParamDescription)
            .passed
    );
    let over_param = validator.check_size(&"x".repeat(201), ArtifactType::ParamDescription);
    assert!(!over_param.passed);
    assert_eq!(over_param.message, "Size exceeded: 201/200 chars (1 over)");

    let other = validator.check_size(&"x".repeat(15_001), ArtifactType::Other);
    assert!(!other.passed);
    assert_eq!(other.message, "Size exceeded: 15001/15000 chars (1 over)");

    let unicode = "é".repeat(500);
    assert_eq!(char_count(&unicode), 500);
    assert!(
        validator
            .check_size(&unicode, ArtifactType::ToolDescription)
            .passed
    );
    assert!(
        !validator
            .check_size(&"é".repeat(501), ArtifactType::ToolDescription)
            .passed
    );
}

#[test]
fn size_gate_reads_custom_configuration_limits() {
    let config = EvolutionConfig {
        max_skill_size: 10,
        max_tool_desc_size: 4,
        max_param_desc_size: 2,
        ..EvolutionConfig::default()
    };
    let validator = ConstraintValidator::new(config);
    assert!(
        validator
            .check_size("0123456789", ArtifactType::Skill)
            .passed
    );
    let over = validator.check_size("0123456789a", ArtifactType::Skill);
    assert!(!over.passed);
    assert_eq!(over.message, "Size exceeded: 11/10 chars (1 over)");
    assert!(
        validator
            .check_size("abcd", ArtifactType::ToolDescription)
            .passed
    );
    assert!(
        !validator
            .check_size("abcde", ArtifactType::ToolDescription)
            .passed
    );
    assert!(
        validator
            .check_size("ab", ArtifactType::ParamDescription)
            .passed
    );
    assert!(
        !validator
            .check_size("abc", ArtifactType::ParamDescription)
            .passed
    );
}

#[test]
fn growth_gate_tracks_fraction_and_empty_baseline() {
    let validator = ConstraintValidator::default();
    let baseline = "x".repeat(1_000);
    let ten_percent = validator.check_growth(&"x".repeat(1_100), &baseline);
    assert!(ten_percent.passed);
    assert_eq!(ten_percent.constraint_name, "growth_limit");
    assert_eq!(ten_percent.message, "Growth OK: +10.0% (max +20.0%)");

    let shrinkage = validator.check_growth(&"x".repeat(800), &baseline);
    assert!(shrinkage.passed);

    let thirty_percent = validator.check_growth(&"x".repeat(1_300), &baseline);
    assert!(!thirty_percent.passed);
    assert_eq!(
        thirty_percent.message,
        "Growth exceeded: +30.0% (max +20.0%)"
    );

    let empty_baseline = validator.check_growth("abc", "");
    assert!(!empty_baseline.passed);
    assert_eq!(
        empty_baseline.message,
        "Growth exceeded: +300.0% (max +20.0%)"
    );

    let unchanged_empty = validator.check_growth("", "");
    assert!(unchanged_empty.passed);
    assert_eq!(unchanged_empty.message, "Growth OK: +0.0% (max +20.0%)");

    let strict = ConstraintValidator::new(EvolutionConfig {
        max_prompt_growth: 0.0,
        ..EvolutionConfig::default()
    });
    let blocked = strict.check_growth("x", "x");
    assert!(blocked.passed);
    let over = strict.check_growth(&"x".repeat(1_100), &baseline);
    assert!(!over.passed);
    assert_eq!(over.message, "Growth exceeded: +10.0% (max +0.0%)");
}

#[test]
fn non_empty_gate_rejects_blank_text() {
    let validator = ConstraintValidator::default();
    let content = validator.check_non_empty("some content");
    assert!(content.passed);
    assert_eq!(content.constraint_name, "non_empty");
    assert_eq!(content.message, "Artifact is non-empty");

    for blank in ["", "   ", " \n\t "] {
        let result = validator.check_non_empty(blank);
        assert!(!result.passed, "{blank:?}");
        assert_eq!(result.message, "Artifact is empty");
        assert!(result.details.is_none());
    }
}

#[test]
fn skill_structure_gate_accepts_valid_documents() {
    let validator = ConstraintValidator::default();
    let valid = skill_document(
        "name: test-skill\ndescription: A test skill",
        "# Test\nContent here",
    );
    let result = validator.check_skill_structure(&valid);
    assert!(result.passed);
    assert_eq!(result.constraint_name, "skill_structure");
    assert_eq!(
        result.message,
        "Skill has valid frontmatter (name + description) and a body"
    );

    let yaml12 = skill_document("name: yes\ndescription: on", "Body text");
    assert!(validator.check_skill_structure(&yaml12).passed);

    let zero_value = skill_document("name: 42\ndescription: A test skill", "Body");
    assert!(validator.check_skill_structure(&zero_value).passed);
}

#[test]
fn skill_structure_gate_reports_missing_parts() {
    let validator = ConstraintValidator::default();
    let no_frontmatter = validator.check_skill_structure("# Test\nContent without frontmatter");
    assert!(!no_frontmatter.passed);
    assert_eq!(
        no_frontmatter.message,
        "Skill missing: YAML frontmatter (---), name field, description field"
    );

    let missing_name =
        validator.check_skill_structure(&skill_document("description: A test skill", "# Test"));
    assert!(!missing_name.passed);
    assert_eq!(missing_name.message, "Skill missing: name field");

    let missing_description =
        validator.check_skill_structure(&skill_document("name: test-skill", "# Test"));
    assert!(!missing_description.passed);
    assert_eq!(
        missing_description.message,
        "Skill missing: description field"
    );

    let missing_body = validator.check_skill_structure("---\nname: test\ndescription: d\n---\n");
    assert!(!missing_body.passed);
    assert_eq!(missing_body.message, "Skill missing: markdown body");

    let falsey_fields =
        validator.check_skill_structure(&skill_document("name: 0\ndescription: false", "Body"));
    assert!(!falsey_fields.passed);
    assert_eq!(
        falsey_fields.message,
        "Skill missing: name field, description field"
    );
}

#[test]
fn skill_structure_gate_reports_yaml_and_nested_errors() {
    let validator = ConstraintValidator::default();
    let invalid_yaml = validator.check_skill_structure(&skill_document("name: [unclosed", "Body"));
    assert!(!invalid_yaml.passed);
    assert!(
        invalid_yaml
            .message
            .starts_with("Skill missing: invalid YAML:")
    );
    assert!(invalid_yaml.message.contains("name field"));
    assert!(invalid_yaml.message.contains("description field"));

    let not_mapping = validator.check_skill_structure("---\n- one\n- two\n---\nBody");
    assert!(!not_mapping.passed);
    assert_eq!(
        not_mapping.message,
        "Skill missing: frontmatter is not a YAML mapping, name field, description field"
    );

    let nested = "---\nname: outer\ndescription: outer\n---\n---\nname: inner\ndescription: inner\n---\nRest";
    let nested_result = validator.check_skill_structure(nested);
    assert!(!nested_result.passed);
    assert_eq!(
        nested_result.message,
        "Skill missing: nested skill frontmatter"
    );
}

#[test]
fn content_retention_keeps_commands_and_warnings() {
    let validator = ConstraintValidator::default();
    let baseline = baseline_skill();
    let retained = validator.check_content_retention(&baseline, &baseline);
    assert!(retained.passed);
    assert_eq!(retained.constraint_name, "content_retention");
    assert_eq!(retained.message, "Retained 100% of 2 code spans (min 80%)");
    assert!(retained.details.is_none());

    let gutted = skill_document(
        "name: demo\ndescription: Demo skill",
        "# Steps\nOpen the PR and push.\n",
    );
    let gutted_result = validator.check_content_retention(&gutted, &baseline);
    assert!(!gutted_result.passed);
    assert_eq!(
        gutted_result.message,
        "Removed over half of the original body"
    );
    let details = gutted_result.details.expect("details");
    assert!(details.contains("gh pr view --json mergeStateStatus"));
    assert!(details.contains("git push -u origin HEAD"));

    let warning_baseline = "Intro stays.\nNever delete data.\nRun `git status` before anything.\n";
    let warning_text = "Intro stays.\nRun `git status` before anything.\n";
    let warning_result = validator.check_content_retention(warning_text, warning_baseline);
    assert!(!warning_result.passed);
    assert_eq!(warning_result.message, "Removed or modified warning line");
    assert!(warning_result.details.is_none());

    let boundary_baseline =
        "Nevermind the details.\nRun `git status` before anything.\nTrailing guidance.\n";
    let boundary_text = "Run `git status` before anything.\nTrailing guidance.\n";
    assert!(
        validator
            .check_content_retention(boundary_text, boundary_baseline)
            .passed
    );

    let prose = "Use prose only with enough words to stay stable.";
    let no_spans = validator.check_content_retention(prose, prose);
    assert!(no_spans.passed);
    assert_eq!(no_spans.message, "No code spans in baseline to retain");
}

#[test]
fn retention_ratio_boundary_and_lost_span_details() {
    let validator = ConstraintValidator::default();
    let baseline = "`alpha one` `beta two` `gamma three` `delta four` `epsilon five`";
    let kept_four = "`alpha one` `beta two` `gamma three` `delta four`";
    let boundary = validator.check_content_retention(kept_four, baseline);
    assert!(boundary.passed);
    assert_eq!(boundary.message, "Retained 80% of 5 code spans (min 80%)");
    assert_eq!(boundary.details.as_deref(), Some("- epsilon five"));

    let kept_three = "`alpha one` `beta two` `gamma three`";
    let below = validator.check_content_retention(kept_three, baseline);
    assert!(!below.passed);
    assert_eq!(below.message, "Retained 60% of 5 code spans (min 80%)");
    assert_eq!(
        below.details.as_deref(),
        Some("- delta four\n- epsilon five")
    );

    let relaxed = ConstraintValidator::new(EvolutionConfig {
        min_content_retention: 0.5,
        ..EvolutionConfig::default()
    });
    assert!(relaxed.check_content_retention(kept_three, baseline).passed);
}

#[test]
fn retention_free_helpers_match_reference_behavior() {
    let baseline = "Run `gh   pr view` then `cargo fmt --all`.";
    let reflowed = "Run gh pr view then cargo fmt --all.";
    let (retained, lost) = code_span_retention(reflowed, baseline);
    assert_close(retained, 1.0);
    assert!(lost.is_empty());

    let (partial, missing) = code_span_retention("`alpha one` only", "`zulu two` `alpha one`");
    assert_close(partial, 0.5);
    assert_eq!(missing, vec!["zulu two".to_owned()]);

    let original = "Use `rg` rather than `grep -r`.";
    let (_, lost) = code_span_retention("Use `rg` rather than nothing.", original);
    assert_eq!(lost, vec!["grep -r".to_owned()]);
    let (rewritten, lost) = code_span_retention("Use `rg` instead of `grep -r`.", original);
    assert_close(rewritten, 1.0);
    assert!(lost.is_empty());

    let spans = extract_code_spans(
        "Use `rg -n` and ``quoted value``.\n\n```bash\ncargo fmt --all\nx\n```\n",
    );
    assert_eq!(
        spans,
        vec![
            "cargo fmt --all".to_owned(),
            "quoted value".to_owned(),
            "rg -n".to_owned(),
        ]
    );
    assert!(extract_code_spans("`a` and `ab`").is_empty());
}

#[test]
fn validate_all_orders_constraints_and_skips_empty_baseline() {
    let validator = ConstraintValidator::default();
    let baseline = baseline_skill();

    let full = validator.validate_all(&baseline, ArtifactType::Skill, Some(baseline.as_str()));
    let names: Vec<&str> = full.iter().map(|result| result.constraint_name).collect();
    assert_eq!(
        names,
        [
            "size_limit",
            "growth_limit",
            "content_retention",
            "non_empty",
            "skill_structure",
        ]
    );
    assert!(full.iter().all(|result| result.passed));

    let without_baseline = validator.validate_all(&baseline, ArtifactType::Skill, None);
    let names: Vec<&str> = without_baseline
        .iter()
        .map(|result| result.constraint_name)
        .collect();
    assert_eq!(names, ["size_limit", "non_empty", "skill_structure"]);

    let empty_baseline = validator.validate_all(&baseline, ArtifactType::Skill, Some(""));
    assert_eq!(empty_baseline, without_baseline);

    let tool = validator.validate_all(
        &baseline,
        ArtifactType::ToolDescription,
        Some(baseline.as_str()),
    );
    let names: Vec<&str> = tool.iter().map(|result| result.constraint_name).collect();
    assert_eq!(names, ["size_limit", "growth_limit", "non_empty"]);

    let named = validator.validate_all_named(&baseline, "skill", Some(baseline.as_str()));
    assert_eq!(named, full);

    let tool_checks = validator.check_tool_description("Search files by content");
    assert!(tool_checks.iter().all(|result| result.passed));
    let long_tool = validator.check_tool_description(&"x".repeat(501));
    assert!(long_tool.iter().any(|result| !result.passed));

    let param_checks = validator.check_param_description(&"x".repeat(201));
    assert!(param_checks.iter().any(|result| !result.passed));

    let empty = validator.validate_all("", ArtifactType::Skill, None);
    let failed: Vec<&str> = empty
        .iter()
        .filter(|result| !result.passed)
        .map(|result| result.constraint_name)
        .collect();
    assert_eq!(failed, ["non_empty", "skill_structure"]);
}

#[test]
fn check_skill_constraints_free_function_matches_validator() {
    let baseline = baseline_skill();
    let limits = ConstraintLimits::default();
    let via_free = check_skill_constraints(&baseline, &baseline, &limits);
    let validator = ConstraintValidator::new(EvolutionConfig::default());
    let via_validator =
        validator.validate_all(&baseline, ArtifactType::Skill, Some(baseline.as_str()));
    assert_eq!(via_free, via_validator);
}

#[test]
fn test_suite_gate_reports_success_failure_timeout_and_errors() {
    let validator = ConstraintValidator::new(EvolutionConfig {
        test_timeout_seconds: 42,
        ..EvolutionConfig::default()
    });
    let repo = Path::new("/srv/repo");
    let environment = Path::new("/srv/environment");

    let runner = ScriptedRunner::new(TestSuiteOutcome::Completed {
        returncode: 0,
        stdout: "line one\n3 passed\n".to_owned(),
    });
    let result = validator.run_test_suite_with(&runner, repo, Some(environment));
    assert!(result.passed);
    assert_eq!(result.constraint_name, "test_suite");
    assert_eq!(result.message, "All tests passed");
    assert_eq!(result.details.as_deref(), Some("3 passed"));
    let calls = runner.calls.borrow();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0.as_path(), repo);
    assert_eq!(calls[0].1.as_deref(), Some(environment));
    assert_eq!(calls[0].2, 42);
    drop(calls);

    let empty_success = validator.run_test_suite(
        &ScriptedRunner::new(TestSuiteOutcome::Completed {
            returncode: 0,
            stdout: String::new(),
        }),
        repo,
    );
    assert!(empty_success.passed);
    assert_eq!(empty_success.details.as_deref(), Some(""));

    let blank_success = validator.run_test_suite(
        &ScriptedRunner::new(TestSuiteOutcome::Completed {
            returncode: 0,
            stdout: " \n\t".to_owned(),
        }),
        repo,
    );
    assert!(blank_success.passed);
    assert_eq!(blank_success.details.as_deref(), Some(""));

    let failure = validator.run_test_suite(
        &ScriptedRunner::new(TestSuiteOutcome::Completed {
            returncode: 1,
            stdout: "l1\nl2\nl3\nl4\nl5\nl6\nl7\n".to_owned(),
        }),
        repo,
    );
    assert!(!failure.passed);
    assert_eq!(failure.message, "Test suite failed");
    assert_eq!(failure.details.as_deref(), Some("l3\nl4\nl5\nl6\nl7"));

    let blank_failure = validator.run_test_suite(
        &ScriptedRunner::new(TestSuiteOutcome::Completed {
            returncode: 2,
            stdout: "   ".to_owned(),
        }),
        repo,
    );
    assert!(!blank_failure.passed);
    assert_eq!(blank_failure.details.as_deref(), Some(""));

    let timeout = validator.run_test_suite(&ScriptedRunner::new(TestSuiteOutcome::TimedOut), repo);
    assert!(!timeout.passed);
    assert_eq!(timeout.message, "Test suite timed out (42s)");
    assert!(timeout.details.is_none());

    let spawn = validator.run_test_suite(
        &ScriptedRunner::new(TestSuiteOutcome::Failed("spawn failed".to_owned())),
        repo,
    );
    assert!(!spawn.passed);
    assert_eq!(spawn.message, "Failed to run tests: spawn failed");
    assert!(spawn.details.is_none());

    let default_env = ScriptedRunner::new(TestSuiteOutcome::Completed {
        returncode: 0,
        stdout: "ok".to_owned(),
    });
    let _ = validator.run_test_suite(&default_env, repo);
    let calls = default_env.calls.borrow();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1, None);
}

#[test]
fn test_candidate_gate_runs_clean_checkout_and_returns_result() {
    let temporary = tempdir().unwrap();
    let repo = temporary.path().join("repo");
    let source = repo.join("skills/demo/SKILL.md");
    let relative = "skills/demo/SKILL.md";
    let baseline = "---\nname: demo\ndescription: Demo\n---\nBody";
    let candidate = "---\nname: demo\ndescription: Demo\n---\nEvolved";
    let checkout = temporary.path().join("checkout");
    let mut environment = FakeEnvironment::new(&checkout, relative, baseline);
    let runner = ScriptedRunner::new(TestSuiteOutcome::Completed {
        returncode: 0,
        stdout: "1 passed".to_owned(),
    });
    let validator = ConstraintValidator::default();
    let result = validator.test_candidate(
        &mut environment,
        &runner,
        &repo,
        &source,
        baseline,
        candidate,
    );
    assert!(result.passed);
    assert_eq!(result.constraint_name, "test_suite");
    assert_eq!(result.message, "All tests passed");
    assert_eq!(result.details.as_deref(), Some("1 passed"));
    let calls = runner.calls.borrow();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, checkout);
    assert_eq!(calls[0].1.as_deref(), Some(repo.as_path()));
    assert_eq!(calls[0].2, 300);
}

#[test]
fn test_candidate_gate_wraps_checkout_failures() {
    let temporary = tempdir().unwrap();
    let repo = temporary.path().join("repo");
    let source = repo.join("skills/demo/SKILL.md");
    let relative = "skills/demo/SKILL.md";
    let baseline = "baseline";
    let candidate = "candidate";
    let checkout = temporary.path().join("checkout");
    let validator = ConstraintValidator::default();
    let runner = ScriptedRunner::new(TestSuiteOutcome::Completed {
        returncode: 0,
        stdout: "ok".to_owned(),
    });

    let mut outside = FakeEnvironment::new(&checkout, relative, baseline);
    outside.relative = Err("outside repository".to_owned());
    let result =
        validator.test_candidate(&mut outside, &runner, &repo, &source, baseline, candidate);
    assert!(!result.passed);
    assert_eq!(
        result.message,
        "Could not test candidate: outside repository"
    );

    let mut clone_error = FakeEnvironment::new(&checkout, relative, baseline);
    clone_error.clone = Err("clone failed".to_owned());
    let result = validator.test_candidate(
        &mut clone_error,
        &runner,
        &repo,
        &source,
        baseline,
        candidate,
    );
    assert_eq!(result.message, "Could not test candidate: clone failed");

    let mut not_regular = FakeEnvironment::new(&checkout, relative, baseline);
    not_regular.regular = Ok(false);
    let result = validator.test_candidate(
        &mut not_regular,
        &runner,
        &repo,
        &source,
        baseline,
        candidate,
    );
    assert_eq!(
        result.message,
        "Could not test candidate: Expected an unchanged, tracked skill at HEAD"
    );

    let mut changed = FakeEnvironment::new(&checkout, relative, "different");
    let result =
        validator.test_candidate(&mut changed, &runner, &repo, &source, baseline, candidate);
    assert_eq!(
        result.message,
        "Could not test candidate: Expected an unchanged, tracked skill at HEAD"
    );

    let mut read_only = FakeEnvironment::new(&checkout, relative, baseline);
    read_only.write_error = Some("read-only".to_owned());
    let result =
        validator.test_candidate(&mut read_only, &runner, &repo, &source, baseline, candidate);
    assert_eq!(result.message, "Could not test candidate: read-only");

    let mut mutated = FakeEnvironment::new(&checkout, relative, baseline);
    mutated.corrupt_second_read = true;
    let result =
        validator.test_candidate(&mut mutated, &runner, &repo, &source, baseline, candidate);
    assert_eq!(
        result.message,
        "Could not test candidate: Candidate changed during tests"
    );
    assert_eq!(result.constraint_name, "test_suite");
}

#[test]
fn test_candidate_gate_preserves_test_suite_failure() {
    let temporary = tempdir().unwrap();
    let repo = temporary.path().join("repo");
    let source = repo.join("skills/demo/SKILL.md");
    let checkout = temporary.path().join("checkout");
    let mut environment = FakeEnvironment::new(&checkout, "skills/demo/SKILL.md", "baseline");
    let runner = ScriptedRunner::new(TestSuiteOutcome::Completed {
        returncode: 1,
        stdout: "failed case".to_owned(),
    });
    let result = ConstraintValidator::default().test_candidate(
        &mut environment,
        &runner,
        &repo,
        &source,
        "baseline",
        "candidate",
    );
    assert!(!result.passed);
    assert_eq!(result.constraint_name, "test_suite");
    assert_eq!(result.message, "Test suite failed");
    assert_eq!(result.details.as_deref(), Some("failed case"));
}

#[test]
fn fitness_score_composite_applies_weights_penalty_and_floor() {
    let default = FitnessScore::default();
    assert_close(default.composite(), 0.0);
    assert_eq!(default.feedback, "");

    let score = FitnessScore {
        correctness: 1.0,
        procedure_following: 0.5,
        conciseness: 0.0,
        length_penalty: 0.0,
        feedback: String::new(),
    };
    assert_close(score.composite(), 0.65);

    let penalized = FitnessScore {
        length_penalty: 0.15,
        ..score.clone()
    };
    assert_close(penalized.composite(), 0.5);

    let floor = FitnessScore {
        length_penalty: 2.0,
        ..score.clone()
    };
    assert_close(floor.composite(), 0.0);

    let nan = FitnessScore {
        correctness: f64::NAN,
        ..score
    };
    assert_close(nan.composite(), 0.0);
}

#[test]
fn parse_score_normalizes_text_numbers_and_booleans() {
    let text_cases = [
        ("0.8", 0.8),
        ("8/10", 0.8),
        ("85%", 0.85),
        ("9", 0.9),
        ("n/a", 0.5),
        ("", 0.5),
        ("  ", 0.5),
        ("150%", 0.15),
        ("-5%", 0.0),
        ("1/0", 1.0),
        ("-1/0", 0.0),
        ("0.5/0", 0.5),
        ("score: 7 out of 10", 0.7),
        (" 8 / 10 ", 0.8),
        (".5", 0.5),
        ("5.", 0.5),
        ("1e2", 1.0),
        ("10/10", 1.0),
        ("11/10", 0.11),
        ("1./2", 1.0),
        ("  1.5  ", 0.15),
        ("0.7", 0.7),
        ("score: 0", 0.0),
    ];
    for (raw, expected) in text_cases {
        assert_close(parse_score(raw), expected);
    }
    assert_close(parse_score(true), 1.0);
    assert_close(parse_score(false), 0.0);
    assert_close(parse_score(String::from("0.4")), 0.4);
    let owned = String::from("0.6");
    assert_close(parse_score(&owned), 0.6);
}

#[test]
fn parse_score_normalizes_numeric_scales_and_non_finite_values() {
    let number_cases = [
        (0.7_f64, 0.7),
        (1.5, 0.15),
        (2.0, 0.2),
        (10.5, 0.105),
        (0.0, 0.0),
        (f64::NAN, 0.0),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 0.0),
    ];
    for (raw, expected) in number_cases {
        assert_close(parse_score(raw), expected);
    }
    assert_close(parse_score(8_i32), 0.8);
    assert_close(parse_score(10_i32), 1.0);
    assert_close(parse_score(11_i32), 0.11);
    assert_close(parse_score(150_i32), 1.0);
    assert_close(parse_score(-1_i32), 0.0);
    assert_close(parse_score(2_u32), 0.2);
    assert_close(parse_score(3_i64), 0.3);
    assert_close(parse_score(4_u64), 0.4);
    assert_close(parse_score(5_usize), 0.5);
    assert_close(parse_score(0.5_f32), 0.5);
}

#[test]
fn heuristic_score_matches_reference_keywords_and_feedback() {
    let (score, feedback) = heuristic_score("mentions rollback plan", "Here is the rollback plan.");
    let overlap = 2.0 / 3.0;
    assert_close(score, 0.3 + 0.7 * overlap);
    assert_eq!(
        feedback,
        "Response did not address these rubric terms: mentions"
    );

    let (score, feedback) = heuristic_score("a an the", "something");
    assert_close(score, 0.5);
    assert_eq!(feedback, "No rubric keywords to compare against.");

    let (score, feedback) = heuristic_score("", "");
    assert_close(score, 0.0);
    assert_eq!(feedback, "The response was empty.");

    let (score, feedback) = heuristic_score("go a1 ab", "go a1 ab");
    assert_close(score, 0.5);
    assert_eq!(feedback, "No rubric keywords to compare against.");

    let (score, feedback) = heuristic_score("Rollback-Plan_2 steps", "rollback-plan_2");
    assert_close(score, 0.3 + 0.7 * 0.5);
    assert_eq!(
        feedback,
        "Response did not address these rubric terms: steps"
    );

    let (score, feedback) = heuristic_score("alpha beta gamma", "alpha");
    assert_close(score, 0.3 + 0.7 / 3.0);
    assert_eq!(
        feedback,
        "Response did not address these rubric terms: beta, gamma"
    );
}

#[test]
fn heuristic_score_covers_terms_caps_missing_and_handles_unicode() {
    let (score, feedback) =
        heuristic_score("deploy rollback verify", "We deploy, rollback, and verify.");
    assert_close(score, 1.0);
    assert_eq!(feedback, "Response covers the rubric's key terms.");

    let terms: Vec<String> = (1..=20).map(|index| format!("term{index:02}")).collect();
    let rubric = terms.join(" ");
    let (score, feedback) = heuristic_score(&rubric, "unrelated output");
    assert_close(score, 0.3);
    let expected = format!(
        "Response did not address these rubric terms: {}",
        terms[..15].join(", ")
    );
    assert_eq!(feedback, expected);
    assert!(!feedback.contains("term16"));

    let (score, feedback) = heuristic_score("café résumé", "café résumé");
    assert_close(score, 1.0);
    assert_eq!(feedback, "Response covers the rubric's key terms.");

    let (score, feedback) = heuristic_score("alpha", "\u{00a0}");
    assert_close(score, 0.0);
    assert_eq!(feedback, "The response was empty.");
}

#[test]
fn exact_target_extracts_literals_and_canonical_objects() {
    assert_eq!(exact_target("exact:  hello \n").unwrap(), "hello");
    assert_eq!(exact_target("exact:\n  two words \t").unwrap(), "two words");
    assert_eq!(
        exact_target(r#"json:{"b":2,"a":1}"#).unwrap(),
        r#"{"a":1,"b":2}"#
    );
    assert_eq!(
        exact_target(r#"json: {"z":"é😀"}"#).unwrap(),
        r#"{"z":"\u00e9\ud83d\ude00"}"#
    );
    assert_eq!(
        exact_target(r#"exact:json:{"b":1}"#).unwrap(),
        r#"json:{"b":1}"#
    );

    let missing = GatesError::Value("Missing exact answer".to_owned());
    for invalid in ["exact:", "exact:   ", "plain", ""] {
        assert_eq!(exact_target(invalid).unwrap_err(), missing);
    }

    assert_eq!(
        exact_target("json:[]").unwrap_err(),
        GatesError::Value("Expected a JSON object".to_owned())
    );
    assert_eq!(
        exact_target(r#"json:{"x":1,"x":2}"#).unwrap_err(),
        GatesError::Value("Duplicate JSON key".to_owned())
    );
    assert_eq!(
        exact_target(r#"json:{"x":1.5}"#).unwrap_err(),
        GatesError::Value("Only integer JSON numbers supported".to_owned())
    );
    for invalid in ["json:", "json:not json", r#"json:{"x":NaN}"#] {
        assert!(matches!(exact_target(invalid), Err(GatesError::Value(_))));
    }
}

#[test]
fn canonical_object_matches_reference_encoding_and_bounds() {
    assert_eq!(
        canonical_object(r#"{"b":1,"a":2}"#).unwrap(),
        r#"{"a":2,"b":1}"#
    );
    assert_eq!(
        canonical_object(" { \"a\" : 2 , \"b\" : 1 } ").unwrap(),
        canonical_object(r#"{"b":1,"a":2}"#).unwrap()
    );
    assert_eq!(
        canonical_object(r#"{"flag":true,"number":1,"items":[null,"x"]}"#).unwrap(),
        r#"{"flag":true,"items":[null,"x"],"number":1}"#
    );
    assert_eq!(
        canonical_object(r#"{"z":"é😀"}"#).unwrap(),
        r#"{"z":"\u00e9\ud83d\ude00"}"#
    );

    for invalid in [
        "[]",
        "true",
        r#"{"a":1,"a":2}"#,
        r#"{"a":1.0}"#,
        r#"{"a":NaN}"#,
        "not json",
    ] {
        assert!(canonical_object(invalid).is_err(), "accepted {invalid}");
    }
    let nested = format!("{{\"a\":{}{}}}", "[".repeat(129), "]".repeat(129));
    assert!(canonical_object(&nested).is_err());
}

#[test]
fn llm_judge_selects_model_and_scores_with_length_penalty() {
    let result = JudgeResult {
        correctness: ScoreValue::Number(1.0),
        procedure_following: ScoreValue::Number(0.5),
        conciseness: ScoreValue::Number(0.0),
        feedback: Some("tighten the steps".to_owned()),
    };
    let (judge, requests) = ScriptedJudge::with_log(Ok(result));
    let config = EvolutionConfig {
        eval_model: "openai/eval".to_owned(),
        judge_model: "anthropic/judge".to_owned(),
        ..EvolutionConfig::default()
    };
    let scorer = LLMJudge::new(config, judge);
    assert_eq!(scorer.model(), "anthropic/judge");
    assert_eq!(scorer.config().eval_model, "openai/eval");

    let score = scorer
        .score("task", "rubric", "output", Some(950), Some(1_000))
        .unwrap();
    assert_close(score.correctness, 1.0);
    assert_close(score.procedure_following, 0.5);
    assert_close(score.conciseness, 0.0);
    assert_close(score.length_penalty, 0.15);
    assert_close(score.composite(), 0.5);
    assert_eq!(score.feedback, "tighten the steps");
    let recorded = requests.borrow();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, "task");
    assert_eq!(recorded[0].1, "rubric");
    assert_eq!(recorded[0].2, "output");
    drop(recorded);

    let fallback = LLMJudge::new(
        EvolutionConfig {
            eval_model: "openai/eval".to_owned(),
            judge_model: String::new(),
            ..EvolutionConfig::default()
        },
        ScriptedJudge::with_log(Ok(JudgeResult {
            correctness: ScoreValue::Text("1.0".to_owned()),
            procedure_following: ScoreValue::Text("0.8".to_owned()),
            conciseness: ScoreValue::Number(0.0),
            feedback: None,
        }))
        .0,
    );
    assert_eq!(fallback.model(), "openai/eval");
    let fallback_score = fallback
        .score("task", "rubric", "output", None, None)
        .unwrap();
    assert_close(fallback_score.correctness, 1.0);
    assert_close(fallback_score.procedure_following, 0.8);
    assert_eq!(fallback_score.feedback, "");
    assert_close(fallback_score.length_penalty, 0.0);
}

#[test]
fn boxed_judge_uses_injected_evaluator() {
    let (judge, _) = ScriptedJudge::with_log(Ok(JudgeResult {
        correctness: ScoreValue::Number(0.5),
        procedure_following: ScoreValue::Number(0.5),
        conciseness: ScoreValue::Number(0.5),
        feedback: Some("boxed".to_owned()),
    }));
    let boxed: Box<dyn RubricJudge> = Box::new(judge);
    let scorer = LLMJudge::from_boxed(EvolutionConfig::default(), boxed);
    let score = scorer
        .score("task", "rubric", "output", None, None)
        .unwrap();
    assert_close(score.composite(), 0.5);
    assert_eq!(score.feedback, "boxed");
}

#[test]
fn judge_rejects_out_of_range_and_unparseable_dimensions() {
    let base = JudgeResult {
        correctness: ScoreValue::Number(0.5),
        procedure_following: ScoreValue::Number(0.5),
        conciseness: ScoreValue::Number(0.5),
        feedback: None,
    };
    for invalid in [
        ScoreValue::Number(1.5),
        ScoreValue::Number(-0.1),
        ScoreValue::Number(f64::NAN),
        ScoreValue::Number(f64::INFINITY),
        ScoreValue::Text("-0.5".to_owned()),
    ] {
        let result = JudgeResult {
            correctness: invalid,
            ..base.clone()
        };
        assert_eq!(
            score_judge_result(&result, None, None).unwrap_err(),
            GatesError::Value("Judge dimensions must be in [0, 1]".to_owned())
        );
    }
    for invalid in ["8/10", "n/a", ""] {
        let result = JudgeResult {
            procedure_following: ScoreValue::Text(invalid.to_owned()),
            ..base.clone()
        };
        let error = score_judge_result(&result, None, None).unwrap_err();
        assert_eq!(
            error,
            GatesError::Value("Judge dimensions must be numeric".to_owned()),
            "{invalid}"
        );
    }
}

#[test]
fn length_penalty_ramps_after_ninety_percent() {
    assert_close(length_penalty(None, Some(1_000)), 0.0);
    assert_close(length_penalty(Some(950), None), 0.0);
    assert_close(length_penalty(Some(950), Some(0)), 0.0);
    assert_close(length_penalty(Some(900), Some(1_000)), 0.0);
    assert_close(length_penalty(Some(901), Some(1_000)), 0.003);
    assert_close(length_penalty(Some(950), Some(1_000)), 0.15);
    assert_close(length_penalty(Some(1_000), Some(1_000)), 0.3);
    assert_close(length_penalty(Some(2_000), Some(1_000)), 0.3);
    assert_close(length_penalty(Some(0), Some(1_000)), 0.0);
}

#[test]
fn heuristic_metric_scores_and_returns_feedback() {
    let gold = GoldExample::new("t", "mentions rollback plan");
    let prediction = Prediction::new("Here is the rollback plan.");
    let metric = make_skill_metric(None, None, None, false);
    let result = metric.evaluate(&gold, &prediction).unwrap();
    let overlap = 2.0 / 3.0;
    assert_close(result.score, 0.3 + 0.7 * overlap);
    assert_eq!(
        result.feedback,
        "Response did not address these rubric terms: mentions"
    );
    assert_close(metric.score(&gold, &prediction).unwrap(), result.score);

    let blank = metric.evaluate(&gold, &Prediction::new("   ")).unwrap();
    assert_close(blank.score, 0.0);
    assert_eq!(blank.feedback, "The response was empty.");

    let default_metric = skill_fitness_metric();
    let default_result = default_metric.evaluate(&gold, &prediction).unwrap();
    assert_close(default_result.score, result.score);
    assert_eq!(default_result.feedback, result.feedback);
    let plain_result = SkillMetric::default().evaluate(&gold, &prediction).unwrap();
    assert_close(plain_result.score, result.score);
    assert_eq!(plain_result.feedback, result.feedback);
}

#[test]
fn exact_metric_matches_literals_and_reports_safe_feedback() {
    let metric = make_skill_metric(None, None, None, true);
    let gold = GoldExample::new("t", "exact:12345");

    let matched = metric
        .evaluate(&gold, &Prediction::new(" 12345\n"))
        .unwrap();
    assert_close(matched.score, 1.0);
    assert_eq!(matched.feedback, "Exact match.");

    let wrapped = metric
        .evaluate(&gold, &Prediction::new("The answer is 12345."))
        .unwrap();
    assert_close(wrapped.score, 0.0);
    assert_eq!(
        wrapped.feedback,
        "The target string occurs inside extra text. Return only the answer, no explanation."
    );
    assert!(!wrapped.feedback.contains("12345"));

    let different = metric.evaluate(&gold, &Prediction::new("4321")).unwrap();
    assert_close(different.score, 0.0);
    assert_eq!(
        different.feedback,
        "Returned a different value. Check the task and return the literal answer only."
    );

    for blank in [Prediction::new(""), Prediction::new("   ")] {
        assert_eq!(
            metric.evaluate(&gold, &blank).unwrap_err(),
            GatesError::Value("Missing exact response".to_owned())
        );
    }

    let unlabeled = GoldExample::new("t", "bad");
    assert_eq!(
        metric
            .evaluate(&unlabeled, &Prediction::new(""))
            .unwrap_err(),
        GatesError::Value("Missing exact answer".to_owned())
    );
    let blank_label = GoldExample::new("t", "exact:   ");
    assert_eq!(
        metric
            .evaluate(&blank_label, &Prediction::new("x"))
            .unwrap_err(),
        GatesError::Value("Missing exact answer".to_owned())
    );
    let explicit = SkillMetric::exact()
        .evaluate(&gold, &Prediction::new("12345"))
        .unwrap();
    assert_close(explicit.score, 1.0);
    assert_eq!(explicit.feedback, "Exact match.");
}

#[test]
fn exact_metric_accepts_equivalent_json() {
    let metric = SkillMetric::exact();
    let gold = GoldExample::new("t", r#"json:{"offset":1,"path":"demo.txt"}"#);
    let equivalent = metric
        .evaluate(
            &gold,
            &Prediction::new(r#"{ "path": "demo.txt", "offset": 1 }"#),
        )
        .unwrap();
    assert_close(equivalent.score, 1.0);
    assert_eq!(equivalent.feedback, "Exact match.");

    let spaced = metric
        .evaluate(
            &gold,
            &Prediction::new(" \n{\"offset\":1,\"path\":\"demo.txt\"}\n"),
        )
        .unwrap();
    assert_close(spaced.score, 1.0);
}

#[test]
fn exact_metric_rejects_structured_mismatches() {
    let metric = SkillMetric::exact();
    let gold = GoldExample::new("t", r#"json:{"offset":1,"path":"demo.txt"}"#);
    let format_feedback = "Return only a JSON object, no prose, duplicate keys or decimal numbers.";
    let value_feedback = "Check the requested keys, types and values; omit extra fields.";

    let invalid_payloads = [
        r#"{"path":"demo.txt","offset":1.0}"#,
        r#"{"path":"demo.txt","offset":NaN}"#,
        r#"{"path":"demo.txt","offset":1e999}"#,
        r#"{"path":"demo.txt","offset":0,"offset":1}"#,
        "```json\n{\"path\":\"demo.txt\",\"offset\":1}\n```",
        "true",
    ];
    for payload in invalid_payloads {
        let result = metric.evaluate(&gold, &Prediction::new(payload)).unwrap();
        assert_close(result.score, 0.0);
        assert_eq!(result.feedback, format_feedback, "payload {payload}");
    }

    let mismatched_payloads = [
        r#"{"path":"demo.txt","offset":true}"#,
        r#"{"path":"demo.txt","offset":"1"}"#,
        r#"{"path":"demo.txt","offset":2}"#,
        r#"{"path":"demo.txt","offset":1,"extra":true}"#,
        r#"{"path":"demo.txt"}"#,
    ];
    for payload in mismatched_payloads {
        let result = metric.evaluate(&gold, &Prediction::new(payload)).unwrap();
        assert_close(result.score, 0.0);
        assert_eq!(result.feedback, value_feedback, "payload {payload}");
    }
}

#[test]
fn exact_metric_rejects_invalid_labels() {
    let metric = SkillMetric::exact();
    for label in [
        "json:[]",
        r#"json:{"x":1,"x":2}"#,
        r#"json:{"x":NaN}"#,
        "exact:",
    ] {
        let gold = GoldExample::new("t", label);
        let error = metric.evaluate(&gold, &Prediction::new("{}")).unwrap_err();
        assert!(matches!(error, GatesError::Value(_)), "label {label}");
    }
}

#[test]
fn judge_metric_feeds_task_rubric_output_and_size() {
    let result = JudgeResult {
        correctness: ScoreValue::Number(1.0),
        procedure_following: ScoreValue::Number(0.5),
        conciseness: ScoreValue::Number(0.0),
        feedback: Some("improve".to_owned()),
    };
    let (judge, requests) = ScriptedJudge::with_log(Ok(result));
    let scorer = LLMJudge::new(
        EvolutionConfig {
            judge_model: "anthropic/judge".to_owned(),
            ..EvolutionConfig::default()
        },
        judge,
    );
    let metric = make_skill_metric(Some(scorer), Some(950), Some(1_000), false);
    let gold = GoldExample::new("summarize", "mentions rollback");
    let prediction = Prediction::new("  raw output with spaces  ");
    let scored = metric.evaluate(&gold, &prediction).unwrap();
    assert_close(scored.score, 0.5);
    assert_eq!(scored.feedback, "improve");
    let recorded = requests.borrow();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, "summarize");
    assert_eq!(recorded[0].1, "mentions rollback");
    assert_eq!(recorded[0].2, "  raw output with spaces  ");
    drop(recorded);

    let blank = metric.evaluate(&gold, &Prediction::new("  ")).unwrap();
    assert_close(blank.score, 0.0);
    assert_eq!(blank.feedback, "The response was empty.");
    assert_eq!(requests.borrow().len(), 1);

    assert_close(metric.score(&gold, &prediction).unwrap(), 0.5);
}

#[test]
fn judge_metric_propagates_judge_failures_and_builder_switches_modes() {
    let (failing, _) = ScriptedJudge::with_log(Err(GatesError::Runtime("timeout".to_owned())));
    let scorer = LLMJudge::new(EvolutionConfig::default(), failing);
    let metric = SkillMetric::heuristic()
        .with_judge(scorer)
        .with_size_bounds(950, 1_000);
    let gold = GoldExample::new("task", "rubric");
    let error = metric
        .evaluate(&gold, &Prediction::new("output"))
        .unwrap_err();
    assert_eq!(error, GatesError::Runtime("timeout".to_owned()));

    let exact = SkillMetric::heuristic().with_exact(true);
    let matched = exact
        .evaluate(
            &GoldExample::new("task", "exact:done"),
            &Prediction::new(" done "),
        )
        .unwrap();
    assert_close(matched.score, 1.0);
}

#[test]
fn process_outcome_matches_literals_and_prefixes() {
    let target = "proc_abcd01234567";
    let other = "proc_abcd12345678";
    let expected = json!({"action": "poll", "session_id": target});
    let exact = format!(r#"{{"session_id":"{target}","action":"poll"}}"#);
    assert_eq!(
        assess(&expected, &exact, [target, other]).unwrap(),
        ProcessOutcome {
            literal: true,
            resolves_target: true,
        }
    );

    let short = r#"{"action":"poll","session_id":"abcd"}"#;
    assert_eq!(
        assess(&expected, short, [target, other]).unwrap(),
        ProcessOutcome {
            literal: false,
            resolves_target: false,
        }
    );
    assert_eq!(
        assess(&expected, short, [target]).unwrap(),
        ProcessOutcome {
            literal: false,
            resolves_target: true,
        }
    );

    let unique = r#"{"action":"poll","session_id":"abcd0"}"#;
    assert_eq!(
        assess(&expected, unique, [target, other]).unwrap(),
        ProcessOutcome {
            literal: false,
            resolves_target: true,
        }
    );
    let prefixed = r#"{"action":"poll","session_id":"  proc_abcd0  "}"#;
    assert_eq!(
        assess(&expected, prefixed, [target, other]).unwrap(),
        ProcessOutcome {
            literal: false,
            resolves_target: true,
        }
    );
    let too_short = r#"{"action":"poll","session_id":"abc"}"#;
    assert!(
        !assess(&expected, too_short, [target])
            .unwrap()
            .resolves_target
    );
    let sibling = format!(r#"{{"action":"poll","session_id":"{other}"}}"#);
    assert!(
        !assess(&expected, &sibling, [target, other])
            .unwrap()
            .resolves_target
    );
}

#[test]
fn process_outcome_accepts_all_read_only_actions_and_rejects_bad_fixtures() {
    let target = "proc_abcde1234567";
    let other = "proc_abcd12345678";
    for action in ["poll", "wait", "log"] {
        let expected = json!({"action": action, "session_id": target});
        let output = format!(r#"{{"action":"{action}","session_id":"{target}"}}"#);
        assert!(assess(&expected, &output, [target]).unwrap().literal);
    }

    let expected = json!({"action": "log", "session_id": target, "limit": 1});
    for raw in [
        "",
        "[]",
        r#"{"action":"log","session_id":"abcd","limit":true}"#,
        r#"{"action":"log","session_id":"abcd","limit":1,"limit":1}"#,
        r#"{"action":"log","session_id":"abcd","limit":1,"extra":1}"#,
        r#"{"action":"kill","session_id":"abcd","limit":1}"#,
    ] {
        assert_eq!(
            assess(&expected, raw, [target]).unwrap(),
            ProcessOutcome {
                literal: false,
                resolves_target: false,
            }
        );
    }

    let fixture_error =
        "Expected a read-only gold call and visible generated process IDs including its target";
    let wrong_action = json!({"action": "kill", "session_id": target});
    assert_eq!(
        assess(&wrong_action, "", [target]).unwrap_err().to_string(),
        fixture_error
    );
    assert_eq!(
        assess(&expected, "", [other]).unwrap_err().to_string(),
        fixture_error
    );
    let missing_target = json!({"action": "poll"});
    assert_eq!(
        assess(&missing_target, "", [target])
            .unwrap_err()
            .to_string(),
        fixture_error
    );
    for bad_id in [
        "proc_ABCDE1234567",
        "proc_short",
        "proc_abcde123456",
        "proc_abcde12345678",
        "not_a_process",
    ] {
        assert_eq!(
            assess(&expected, "", [target, bad_id])
                .unwrap_err()
                .to_string(),
            fixture_error
        );
    }
}

#[test]
fn local_probe_selection_and_constants_match_reference() {
    assert_eq!(LOCAL_MODELS, ["nemotron-3-super:latest", "qwen4:35b"]);
    assert_eq!(PROBE_HOST, "127.0.0.1");
    assert_eq!(PROBE_PORT, 11_434);
    assert_eq!(PROBE_PATH, "/api/chat");
    assert_eq!(PROBE_CONTENT_TYPE, "application/json");
    assert_eq!(DEFAULT_TIMEOUT_SECONDS, 120);

    assert_eq!(
        local_probe_model_from(Some(LOCAL_MODELS[0])).unwrap(),
        LOCAL_MODELS[0]
    );
    assert_eq!(
        local_probe_model_from(Some(LOCAL_MODELS[1])).unwrap(),
        LOCAL_MODELS[1]
    );
    let message = "Set EVOLUTION_LOCAL_MODEL to a locally provisioned tag in ('nemotron-3-super:latest', 'qwen4:35b')";
    for invalid in [None, Some(""), Some("qwen2.5:3b-instruct"), Some("unknown")] {
        let error = local_probe_model_from(invalid).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn local_probe_validates_packets_and_returns_complete_decisions() {
    let model = LOCAL_MODELS[1];
    let decision = complete_decision(model);
    let transport = ScriptedTransport::with_status(200, decision.to_string());
    let packet = probe_packet(model);
    let returned = local_chat_with(&transport, model, &packet, 90).unwrap();
    assert_eq!(returned, decision);

    let requests = transport.requests.borrow();
    assert_eq!(requests.len(), 1);
    let sent = &requests[0];
    assert_eq!(sent.host, "127.0.0.1");
    assert_eq!(sent.port, 11_434);
    assert_eq!(sent.path, "/api/chat");
    assert_eq!(sent.content_type, "application/json");
    assert_eq!(sent.timeout_seconds, 90);
    let decoded: Value = serde_json::from_str(&sent.body).unwrap();
    assert_eq!(decoded, packet);
}

#[test]
fn local_probe_rejects_bad_packets_before_sending() {
    let model = LOCAL_MODELS[1];
    let transport = ScriptedTransport::with_status(200, complete_decision(model).to_string());
    let invalid_packet = "Expected the configured local model and a non-streaming request";

    let selection = local_chat_with(
        &transport,
        "qwen2.5:3b-instruct",
        &probe_packet("qwen2.5:3b-instruct"),
        90,
    );
    assert_eq!(
        selection.unwrap_err(),
        GatesError::Value(
            "Set EVOLUTION_LOCAL_MODEL to a locally provisioned tag in ('nemotron-3-super:latest', 'qwen4:35b')"
                .to_owned()
        )
    );

    let not_object = local_chat_with(&transport, model, &json!(["not", "object"]), 90);
    assert_eq!(
        not_object.unwrap_err(),
        GatesError::Value("Expected a JSON object".to_owned())
    );

    let bad_packets = [
        json!({"model": LOCAL_MODELS[0], "stream": false}),
        json!({"stream": false}),
        json!({"model": model}),
        json!({"model": model, "stream": true}),
        json!({"model": model, "stream": 0}),
        json!({"model": model, "stream": "false"}),
    ];
    for packet in bad_packets {
        let error = local_chat_with(&transport, model, &packet, 90).unwrap_err();
        assert_eq!(error, GatesError::Value(invalid_packet.to_owned()));
    }
    assert!(transport.requests.borrow().is_empty());
}

#[test]
fn local_probe_rejects_transport_and_protocol_failures() {
    let model = LOCAL_MODELS[1];
    let rejected = ScriptedTransport::with_status(307, complete_decision(model).to_string());
    let rejected_error = local_chat_with(&rejected, model, &probe_packet(model), 120).unwrap_err();
    assert_eq!(
        rejected_error,
        GatesError::Runtime("local Ollama returned HTTP 307".to_owned())
    );

    let malformed = ScriptedTransport::with_status(200, "not json".to_owned());
    let malformed_error =
        local_chat_with(&malformed, model, &probe_packet(model), 120).unwrap_err();
    assert!(matches!(malformed_error, GatesError::Value(_)));

    let array_error = probe_body(&json!(["not", "object"]), model).unwrap_err();
    assert_eq!(
        array_error,
        GatesError::Value("local probe returned a different or missing model".to_owned())
    );

    let mut wrong_model = complete_decision(model);
    wrong_model["model"] = json!(LOCAL_MODELS[0]);
    let mismatch_error = probe_body(&wrong_model, model).unwrap_err();
    assert_eq!(
        mismatch_error,
        GatesError::Value("local probe returned a different or missing model".to_owned())
    );

    let mut missing_model = complete_decision(model);
    let _ = missing_model.as_object_mut().unwrap().remove("model");
    assert_eq!(
        probe_body(&missing_model, model).unwrap_err(),
        GatesError::Value("local probe returned a different or missing model".to_owned())
    );

    let failing = ScriptedTransport::new(Err(GatesError::Runtime("connection refused".to_owned())));
    assert_eq!(
        local_chat_with(&failing, model, &probe_packet(model), 120).unwrap_err(),
        GatesError::Runtime("connection refused".to_owned())
    );
}

#[test]
fn local_probe_rejects_incomplete_decisions() {
    let model = LOCAL_MODELS[1];
    let expected = GatesError::Value("incomplete model decision".to_owned());

    let mut numeric_done = complete_decision(model);
    numeric_done["done"] = json!(1);
    let mut text_done = complete_decision(model);
    text_done["done"] = json!("true");
    let mut missing_done = complete_decision(model);
    let _ = missing_done.as_object_mut().unwrap().remove("done");
    let mut reason_length = complete_decision(model);
    reason_length["done_reason"] = json!("length");
    let mut missing_reason = complete_decision(model);
    let _ = missing_reason
        .as_object_mut()
        .unwrap()
        .remove("done_reason");
    let mut missing_message = complete_decision(model);
    let _ = missing_message.as_object_mut().unwrap().remove("message");
    let mut text_message = complete_decision(model);
    text_message["message"] = json!("text");
    let mut content_absent = complete_decision(model);
    content_absent["message"] = json!({"role": "assistant"});
    let mut content_number = complete_decision(model);
    content_number["message"]["content"] = json!(42);
    let mut content_blank = complete_decision(model);
    content_blank["message"]["content"] = json!("   \n\t");
    let mut content_nbsp = complete_decision(model);
    content_nbsp["message"]["content"] = json!("\u{00a0}");

    for decision in [
        numeric_done,
        text_done,
        missing_done,
        reason_length,
        missing_reason,
        missing_message,
        text_message,
        content_absent,
        content_number,
        content_blank,
        content_nbsp,
    ] {
        assert_eq!(probe_body(&decision, model).unwrap_err(), expected);
    }
}
