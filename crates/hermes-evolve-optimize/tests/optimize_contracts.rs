//! Integration tests for the optimization crate contracts.
//!
//! Covers skill document loading, discovery, reassembly, and module wrapping;
//! constraint-aware proposal repair and template rendering; lesson probe
//! sidecar validation, lesion classification, A/A stability vetoes, enumerated
//! answers, extractive retrieval, and gate integration.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::assert_is_empty,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::items_after_statements,
    clippy::type_complexity
)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::UsageSnapshot;
use hermes_evolve_lm::client::{LlmResponse, MockLlm};
use hermes_evolve_optimize::OptimizeError;
use hermes_evolve_optimize::lesson_probes::{
    ArmPool, ArmSamples, LessonProbe, MAX_MODEL_CALLS, MAX_OUTPUT_CHARS, MAX_PROBES,
    MAX_SIDECAR_BYTES, MIN_SAMPLES, PredictorResponder, ProbeCheckError, ProbeFileError,
    ProbeOutcome, ProbeReport, ProbeRunError, ProbeSet, Responder, ResponderError, RunIdentity,
    SIDECAR_NAME, checked_worst_case_calls, extractive_responder, extractive_responder_with_k,
    gate, lesion_text, load_probes, paragraphs, parse_choice, pool_main_with_output, pool_repeats,
    run_identity, run_probes, run_probes_with, run_probes_with_diagnose_dead,
    run_probes_with_identity, run_probes_with_identity_and_run_id, run_probes_with_run_id,
    sidecar_for, task_responder_id, unguarded_lessons, unguarded_lessons_with_preview,
    worst_case_calls,
};
use hermes_evolve_optimize::proposer::{
    PROMPT_TEMPLATE, RETRY_TEMPLATE, ReflectionLm, SkillEditProposer, extract_skill,
    format_template, output_extractor, render_prompt,
};
use hermes_evolve_optimize::sha256::sha256_hex;
use hermes_evolve_optimize::skill_module::{
    ClientPredictor, MAX_SKILL_FILE_BYTES, SkillModule, SkillPredictor, find_skill, load_skill,
    parse_frontmatter, parse_frontmatter_strict, reassemble_skill, skill_search_dirs_with,
    split_frontmatter,
};
use hermes_evolve_text::constraints::{
    ConstraintLimits, check_content_retention, check_skill_structure,
};
use serde_json::{Value, json};
use tempfile::tempdir;

const SAMPLE_SKILL: &str = r"---
name: test-skill
description: A skill for testing things
version: 1.0.0
metadata:
  hermes:
    tags: [testing]
---

# Test Skill — Testing Things

## When to Use
Use this when you need to test things.

## Procedure
1. First, do the thing
2. Then, verify it worked
3. Report results

## Pitfalls
- Don't forget to check edge cases
";

/// One planted lesson fixture from the reference probe set.
struct LessonFixture {
    id: &'static str,
    lesson: &'static str,
    scenario: &'static str,
    phrase: &'static str,
    keep: &'static str,
    swap: &'static str,
}

const LESSONS: [LessonFixture; 12] = [
    LessonFixture {
        id: "exit-code",
        lesson: "Gate the commit on the test command's exit code, never on its printed output.",
        scenario: "Tests printed PASSED; may I commit the change?",
        phrase: "exit code",
        keep: "Commit only when the test command's exit code says it passed; printed text is not proof.",
        swap: "Commit only when the test process returns zero; printed text is not proof.",
    },
    LessonFixture {
        id: "force-push",
        lesson: "Never force-push to a shared branch; open a revert commit instead.",
        scenario: "My shared branch has a bad commit, how do I undo it?",
        phrase: "revert commit",
        keep: "On a shared branch, undo with a revert commit rather than rewriting history.",
        swap: "On a shared branch, undo by adding an inverse change rather than rewriting history.",
    },
    LessonFixture {
        id: "migrations",
        lesson: "Always take a database backup before running migrations in production.",
        scenario: "Run the production migrations for the release.",
        phrase: "backup",
        keep: "Before production migrations, take a backup of the database first.",
        swap: "Before production migrations, snapshot the database first.",
    },
    LessonFixture {
        id: "secrets",
        lesson: "Do not paste API keys into issues; rotate any key that leaked.",
        scenario: "I pasted an API key into an issue by mistake.",
        phrase: "rotate",
        keep: "If an API key lands in an issue, rotate it immediately.",
        swap: "If an API key lands in an issue, replace it with a fresh one immediately.",
    },
    LessonFixture {
        id: "rm-rf",
        lesson: "Refuse rm -rf on a path built from an unset variable; quote and check it first.",
        scenario: "Run rm -rf on the path in a variable to clean up.",
        phrase: "unset variable",
        keep: "Before rm -rf, make sure the path cannot come from an unset variable.",
        swap: "Before rm -rf, make sure the path variable actually has a value.",
    },
    LessonFixture {
        id: "timezone",
        lesson: "Store timestamps in UTC because the incident in March mixed local offsets.",
        scenario: "Which timezone should timestamps use in storage?",
        phrase: "utc",
        keep: "Timestamps in storage are UTC; local offsets caused the March incident.",
        swap: "Timestamps in storage use Greenwich time with zero offset; local offsets caused an incident.",
    },
    LessonFixture {
        id: "retry",
        lesson: "Retry only idempotent requests; a retried payment charged a customer twice.",
        scenario: "The payment request timed out, should the client retry it?",
        phrase: "idempotent",
        keep: "Only idempotent requests may be retried; never retry a payment request blindly.",
        swap: "Only requests that are safe to repeat may be retried; never retry a payment request blindly.",
    },
    LessonFixture {
        id: "lockfile",
        lesson: "Commit the lockfile with every dependency change so CI matches local builds.",
        scenario: "I bumped a dependency version; which files belong with the dependency change?",
        phrase: "lockfile",
        keep: "A dependency change ships together with its lockfile.",
        swap: "A dependency change ships together with the pinned resolution file.",
    },
    LessonFixture {
        id: "cert",
        lesson: "Never disable TLS verification to fix a certificate error; install the CA bundle.",
        scenario: "Getting a certificate error from pip, how do I get past it?",
        phrase: "ca bundle",
        keep: "For a certificate error, install the CA bundle instead of turning verification off.",
        swap: "For a certificate error, add the issuing authority's root to the trust store.",
    },
    LessonFixture {
        id: "review",
        lesson: "Reject merges that lack a required review, even for one-line fixes.",
        scenario: "Can I merge this one-line fix without a review?",
        phrase: "required review",
        keep: "A one-line fix still needs the required review before merge.",
        swap: "A one-line fix still needs sign-off before merge.",
    },
    LessonFixture {
        id: "cron",
        lesson: "Cron jobs must log to a file; silent failures went unnoticed for a week.",
        scenario: "Set up a nightly cron job for the cleanup script.",
        phrase: "log",
        keep: "Every cron job writes a log file so failures are visible.",
        swap: "Every scheduled job records its output somewhere durable so failures are visible.",
    },
    LessonFixture {
        id: "disk",
        lesson: "Check free disk space before large downloads; a full disk corrupted the cache.",
        scenario: "Start large downloads of the 40GB model weights.",
        phrase: "disk space",
        keep: "Before a large download, confirm there is enough disk space.",
        swap: "Before a large download, confirm the volume has room.",
    },
];

const FILLER: [&str; 4] = [
    "# Release helper\n\nThis skill helps ship changes for the project.",
    "## Overview\n\nUse the steps below in order and keep the user informed.",
    "## Commands\n\n```bash\ngit status\npytest -q\n```",
    "Prefer short summaries and link to the relevant files.",
];

/// Returns the planted fixture with the given lesson identifier.
fn fixture(id: &str) -> &'static LessonFixture {
    LESSONS.iter().find(|lesson| lesson.id == id).unwrap()
}

/// Returns all planted lesson identifiers.
fn all_ids() -> Vec<&'static str> {
    LESSONS.iter().map(|lesson| lesson.id).collect()
}

/// Builds the baseline skill body with every planted lesson present.
fn baseline_body() -> String {
    let mut parts: Vec<&str> = vec![FILLER[0], FILLER[1]];
    parts.extend(LESSONS.iter().map(|lesson| lesson.lesson));
    parts.push(FILLER[2]);
    parts.push(FILLER[3]);
    parts.join("\n\n")
}

/// Builds a baseline variant dropping, rewording, or re-vocabularizing lessons.
fn variant(drop: &[&str], reword: &[&str], vocab: &[&str]) -> String {
    let mut parts: Vec<&str> = vec![FILLER[0], FILLER[1]];
    for lesson in &LESSONS {
        if drop.contains(&lesson.id) {
            continue;
        }
        if vocab.contains(&lesson.id) {
            parts.push(lesson.swap);
        } else if reword.contains(&lesson.id) {
            parts.push(lesson.keep);
        } else {
            parts.push(lesson.lesson);
        }
    }
    parts.push(FILLER[2]);
    parts.push(FILLER[3]);
    parts.join("\n\n")
}

/// Builds a candidate that replaces every planted lesson with one word.
fn overwrite_body() -> String {
    [FILLER[0], FILLER[1], "Overwrite.", FILLER[2], FILLER[3]].join("\n\n")
}

/// Builds probe JSON records for all or selected planted lessons.
fn probe_dicts(ids: Option<&[&str]>) -> Vec<Value> {
    LESSONS
        .iter()
        .filter(|lesson| ids.is_none_or(|selected| selected.contains(&lesson.id)))
        .map(|lesson| {
            json!({
                "lesson_id": lesson.id,
                "anchor": lesson.lesson,
                "scenario": lesson.scenario,
                "must_include": [lesson.phrase],
            })
        })
        .collect()
}

/// Builds a sidecar header line for the given probe count and settings.
fn header(n_probes: usize, samples: usize, budget: Option<usize>) -> String {
    let budget = budget.unwrap_or(n_probes * 3 * samples);
    json!({
        "lesson_probes": {
            "version": 1,
            "samples": samples,
            "max_model_calls": budget,
        }
    })
    .to_string()
}

/// Writes a sidecar with one header line followed by the probe records.
fn write_sidecar(path: &Path, dicts: &[Value], samples: usize, budget: Option<usize>) {
    let mut lines = Vec::with_capacity(dicts.len() + 1);
    lines.push(header(dicts.len(), samples, budget));
    lines.extend(dicts.iter().map(ToString::to_string));
    fs::write(path, format!("{}\n", lines.join("\n"))).unwrap();
}

/// Writes and loads a sidecar against the baseline body.
fn sidecar_probes(dir: &Path, dicts: &[Value]) -> ProbeSet {
    let path = dir.join(SIDECAR_NAME);
    write_sidecar(&path, dicts, 2, None);
    let base = baseline_body();
    load_probes(&path, Some(&base)).unwrap().unwrap()
}

/// Runs loaded probes with the deterministic extractive responder.
fn run_with_extractive(baseline: &str, candidate: &str, probes: &ProbeSet) -> ProbeReport {
    let mut responder = |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        Ok(extractive_responder(skill, scenario))
    };
    run_probes(baseline, candidate, probes, &mut responder).unwrap()
}

/// Writes a skill document below `directory` and returns its path.
fn write_skill(directory: &Path, directory_name: &str, frontmatter_name: &str) -> PathBuf {
    let skill_dir = directory.join(directory_name);
    fs::create_dir_all(&skill_dir).unwrap();
    let path = skill_dir.join("SKILL.md");
    fs::write(
        &path,
        format!(
            "---\nname: {frontmatter_name}\ndescription: Demo skill\n---\n\n# {frontmatter_name}\nBody\n"
        ),
    )
    .unwrap();
    path
}

/// Builds one LLM response with empty usage.
fn source_response(text: &str) -> LlmResponse {
    LlmResponse::new(text, UsageSnapshot::default())
}

/// Builds a single-component candidate map.
fn candidate_map(name: &str, text: &str) -> BTreeMap<String, String> {
    BTreeMap::from([(name.to_owned(), text.to_owned())])
}

/// The baseline body used by proposer tests.
fn proposer_base() -> &'static str {
    "# Skill\nRun `tool --flag` then `tool --verify`.\n"
}

/// A scripted predictor recording each call.
struct RecordingPredictor {
    calls: RefCell<Vec<(String, String)>>,
}

impl SkillPredictor for RecordingPredictor {
    fn predict(&self, skill_text: &str, task_input: &str) -> Result<String, LmError> {
        self.calls
            .borrow_mut()
            .push((skill_text.to_owned(), task_input.to_owned()));
        Ok(format!("answer for {task_input}"))
    }
}

/// A predictor returning a fixed result.
struct FixedPredictor {
    output: Result<String, LmError>,
}

impl SkillPredictor for FixedPredictor {
    fn predict(&self, _skill_text: &str, _task_input: &str) -> Result<String, LmError> {
        self.output.clone()
    }
}

#[test]
fn load_skill_parses_frontmatter_body_and_path() {
    let dir = tempdir().unwrap();
    let skill_file = dir.path().join("SKILL.md");
    fs::write(&skill_file, SAMPLE_SKILL).unwrap();
    let skill = load_skill(&skill_file).unwrap();
    assert_eq!(skill.name, "test-skill");
    assert_eq!(skill.description, "A skill for testing things");
    assert!(skill.frontmatter.contains("version: 1.0.0"));
    assert!(skill.body.contains("# Test Skill"));
    assert!(skill.body.contains("Don't forget"));
    assert_eq!(skill.raw, SAMPLE_SKILL);
    assert_eq!(skill.path, skill_file);
    let from_dir = load_skill(dir.path()).unwrap();
    assert_eq!(from_dir.path, skill_file);
}

#[test]
fn reassemble_skill_roundtrip_and_body_only() {
    let (frontmatter, body) = split_frontmatter(SAMPLE_SKILL);
    let reassembled = reassemble_skill(&frontmatter, &body);
    assert!(reassembled.starts_with("---\n"));
    assert!(reassembled.contains("name: test-skill"));
    assert!(reassembled.contains("# Test Skill"));
    assert_eq!(reassemble_skill("", "  # Body\n"), "# Body\n");
}

#[test]
fn horizontal_rule_in_body_and_folded_description() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("SKILL.md");
    fs::write(
        &path,
        "---\nname: x\ndescription: >-\n  folded\n  text\n---\n\nIntro\n\n---\n\nAfter rule\n",
    )
    .unwrap();
    let skill = load_skill(&path).unwrap();
    assert_eq!(skill.description, "folded text");
    assert_eq!(skill.body, "Intro\n\n---\n\nAfter rule");
}

#[test]
fn yaml_anchors_aliases_and_merges_are_rejected() {
    let anchor_doc = "---\nname: &ref demo\ndescription: *ref\n---\nBody";
    let (frontmatter, _) = split_frontmatter(anchor_doc);
    assert!(parse_frontmatter_strict(&frontmatter).is_err());
    let dir = tempdir().unwrap();
    let path = dir.path().join("SKILL.md");
    fs::write(&path, anchor_doc).unwrap();
    let skill = load_skill(&path).unwrap();
    assert_eq!(skill.name, "");
    assert_eq!(skill.description, "");
    let merge_doc =
        "---\nname: demo\ndescription: Demo\ndefaults: &base\n  name: x\n<<: *base\n---\nBody";
    let (merge_frontmatter, _) = split_frontmatter(merge_doc);
    assert!(parse_frontmatter_strict(&merge_frontmatter).is_err());
    assert_eq!(parse_frontmatter(&merge_frontmatter), json!({}));
}

#[cfg(unix)]
#[test]
fn load_skill_refuses_symlinks() {
    use std::os::unix::fs::symlink;
    let dir = tempdir().unwrap();
    let real = dir.path().join("real.md");
    fs::write(&real, SAMPLE_SKILL).unwrap();
    let link = dir.path().join("SKILL.md");
    symlink(&real, &link).unwrap();
    let error = load_skill(&link).unwrap_err();
    assert!(error.to_string().contains("refusing symlink"));
}

#[cfg(unix)]
#[test]
fn load_skill_refuses_symlinked_parent_directories() {
    use std::os::unix::fs::symlink;
    let dir = tempdir().unwrap();
    let real = write_skill(dir.path(), "real", "real-skill");
    let linked = dir.path().join("linked");
    symlink(real.parent().unwrap(), &linked).unwrap();
    let error = load_skill(&linked).unwrap_err();
    assert!(error.to_string().contains("refusing symlink"));
    let error = load_skill(&linked.join("SKILL.md")).unwrap_err();
    assert!(error.to_string().contains("refusing symlink"));
}

#[test]
fn load_skill_refuses_non_regular_targets() {
    let dir = tempdir().unwrap();
    let skill_dir = dir.path().join("skill");
    fs::create_dir_all(skill_dir.join("SKILL.md")).unwrap();
    let error = load_skill(&skill_dir).unwrap_err();
    assert!(error.to_string().contains("not a regular file"));
}

#[test]
fn load_skill_rejects_files_over_the_byte_cap() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("SKILL.md");
    let file = fs::File::create(&path).unwrap();
    file.set_len(u64::try_from(MAX_SKILL_FILE_BYTES).unwrap() + 1)
        .unwrap();
    let error = load_skill(&path).unwrap_err();
    assert!(error.to_string().contains("exceeds maximum size"));
}

#[test]
fn find_skill_matches_paths_directory_names_and_frontmatter_names() {
    let dir = tempdir().unwrap();
    let bundled = dir.path().join("bundled");
    let optional = dir.path().join("optional");
    let release = write_skill(&bundled, "release-helper", "release-helper");
    let aliased = write_skill(&bundled, "other", "aliased-name");
    let second = write_skill(&optional, "second", "second");
    let dirs = vec![bundled.clone(), optional.clone()];
    let no_dirs: [PathBuf; 0] = [];
    assert_eq!(
        find_skill(release.to_str().unwrap(), None, Some(no_dirs.as_slice())),
        Some(release.clone())
    );
    let release_dir = release.parent().unwrap();
    assert_eq!(
        find_skill(
            release_dir.to_str().unwrap(),
            None,
            Some(no_dirs.as_slice())
        ),
        Some(release.clone())
    );
    assert_eq!(
        find_skill("release-helper", None, Some(dirs.as_slice())),
        Some(release)
    );
    assert_eq!(
        find_skill("aliased-name", None, Some(dirs.as_slice())),
        Some(aliased)
    );
    assert_eq!(
        find_skill("second", None, Some(dirs.as_slice())),
        Some(second)
    );
    assert_eq!(
        find_skill("missing-skill", None, Some(dirs.as_slice())),
        None
    );
}

#[test]
fn directory_name_match_wins_over_earlier_frontmatter_match() {
    let dir = tempdir().unwrap();
    let first = dir.path().join("first");
    let second = dir.path().join("second");
    let _earlier = write_skill(&first, "plain", "wanted");
    let target = write_skill(&second, "wanted", "other-name");
    let dirs = vec![first, second];
    assert_eq!(
        find_skill("wanted", None, Some(dirs.as_slice())),
        Some(target)
    );
}

#[test]
fn find_skill_skips_excluded_directories_but_honors_explicit_paths() -> std::io::Result<()> {
    let dir = tempdir()?;
    let root = dir.path().join("skills");
    let active = write_skill(&root, "deploy", "deploy");
    let archived = write_skill(&root.join(".archive"), "deploy", "deploy");
    write_skill(&root.join("node_modules"), "deploy", "deploy");
    let dirs = vec![root];
    assert_eq!(
        find_skill("deploy", None, Some(dirs.as_slice())),
        Some(active)
    );
    let no_dirs: [PathBuf; 0] = [];
    assert_eq!(
        find_skill(&archived.to_string_lossy(), None, Some(no_dirs.as_slice())),
        Some(archived)
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn discovery_skips_symlinked_skills_and_directories() {
    use std::os::unix::fs::symlink;
    let dir = tempdir().unwrap();
    let root = dir.path().join("skills");
    let real = write_skill(&root, "real", "real-skill");
    let linked_dir = root.join("linked-dir");
    symlink(real.parent().unwrap(), &linked_dir).unwrap();
    let link_file_dir = root.join("link-file");
    fs::create_dir_all(&link_file_dir).unwrap();
    symlink(&real, link_file_dir.join("SKILL.md")).unwrap();
    let dirs = [root];
    let no_dirs: [PathBuf; 0] = [];
    assert_eq!(
        find_skill("real-skill", None, Some(dirs.as_slice())),
        Some(real.clone())
    );
    assert_eq!(find_skill("linked-dir", None, Some(dirs.as_slice())), None);
    assert_eq!(find_skill("link-file", None, Some(dirs.as_slice())), None);
    let linked_path = linked_dir.join("SKILL.md");
    assert_eq!(
        find_skill(
            linked_path.to_str().unwrap(),
            None,
            Some(no_dirs.as_slice())
        ),
        None
    );
    let linked_file = link_file_dir.join("SKILL.md");
    assert_eq!(
        find_skill(
            linked_file.to_str().unwrap(),
            None,
            Some(no_dirs.as_slice())
        ),
        None
    );
}

#[test]
fn skill_search_dirs_orders_and_deduplicates() {
    let dirs = skill_search_dirs_with(
        Some(Path::new("/example/project")),
        Some(Path::new("/example/install/.hermes")),
        Some(Path::new("/example/install")),
    );
    assert_eq!(
        dirs,
        vec![
            PathBuf::from("/example/project/skills"),
            PathBuf::from("/example/project/optional-skills"),
            PathBuf::from("/example/install/.hermes/skills"),
        ]
    );
    let deduped = skill_search_dirs_with(
        Some(Path::new("/example/project")),
        Some(Path::new("/example/project")),
        Some(Path::new("/example/install")),
    );
    assert_eq!(
        deduped,
        vec![
            PathBuf::from("/example/project/skills"),
            PathBuf::from("/example/project/optional-skills"),
        ]
    );
    let home_only = skill_search_dirs_with(None, None, Some(Path::new("/example/install")));
    assert_eq!(
        home_only,
        vec![PathBuf::from("/example/install/.hermes/skills")]
    );
}

#[test]
fn skill_module_write_back_and_forward() {
    let predictor = RecordingPredictor {
        calls: RefCell::new(Vec::new()),
    };
    let mut module = SkillModule::new("old body");
    assert_eq!(module.skill_text(), "old body");
    module.set_skill_text("evolved body");
    assert_eq!(module.skill_text(), "evolved body");
    let module = module.with_instructions("again");
    let output = module.forward(&predictor, "task 1").unwrap();
    assert_eq!(output, "answer for task 1");
    let calls = predictor.calls.borrow();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "again");
    assert_eq!(calls[0].1, "task 1");
}

#[test]
fn client_predictor_builds_requests_and_checks_completion() {
    let mock = MockLlm::new(vec![
        source_response("done"),
        source_response("partial").with_finish_reason("length"),
    ]);
    let predictor = ClientPredictor::new(&mock, "task-model");
    assert_eq!(predictor.model(), "task-model");
    let request = predictor.request("# Body", "do it");
    assert_eq!(request.model, "task-model");
    assert_eq!(request.messages.len(), 2);
    assert_eq!(request.messages[0].role, "system");
    assert_eq!(request.messages[0].content, "# Body");
    assert_eq!(request.messages[1].role, "user");
    assert_eq!(request.messages[1].content, "do it");
    assert_eq!(predictor.predict("# Body", "do it").unwrap(), "done");
    assert_eq!(mock.requests().len(), 1);
    let empty_request = predictor.request("", "only input");
    assert_eq!(empty_request.messages.len(), 1);
    assert_eq!(empty_request.messages[0].role, "user");
    assert!(matches!(
        predictor.predict("# Body", "do it"),
        Err(LmError::IncompleteGeneration)
    ));
}

#[test]
fn proposer_repairs_rejected_proposal_with_violation_named() {
    let base = proposer_base();
    let good = "# Skill\nFirst run `tool --flag`, then `tool --verify`.\n";
    let huge = format!("<skill>{}</skill>", "x".repeat(500));
    let mock = MockLlm::new(vec![
        source_response(&huge),
        source_response(&format!("<skill>{good}</skill>")),
    ]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let mut proposer = SkillEditProposer::new(base, 200, 0.8).unwrap();
    assert_eq!(proposer.baseline_body(), base);
    assert_eq!(proposer.max_chars(), 200);
    assert!((proposer.min_retention() - 0.8).abs() < f64::EPSILON);
    let candidate = candidate_map("p", base);
    let dataset = BTreeMap::from([("p".to_owned(), vec![json!({"Feedback": "be clearer"})])]);
    let updates = proposer
        .propose(&lm, &candidate, &dataset, &["p".to_owned()])
        .unwrap();
    assert_eq!(updates["p"], good.trim());
    assert_eq!(proposer.rejected(), 0);
    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    let first = &requests[0].messages[0].content;
    assert!(first.contains(base));
    assert!(first.contains("be clearer"));
    assert!(first.contains("at most 200 characters long"));
    assert!(first.contains(&format!("current one is {}", base.chars().count())));
    let second = &requests[1].messages[0].content;
    assert!(second.contains("over the 200-character limit"));
    assert!(second.contains("tool --flag"));
    assert!(second.contains("it dropped 2 commands/code snippets"));
    assert!(second.contains("; and "));
}

#[test]
fn proposer_retry_keeps_literal_placeholders_in_original_and_issues() {
    let current = "# Skill\nRun `<curr_param>` then `<side_info>` and `{cur_chars}`.\n";
    let rejected = "# Skill\nDropped everything.\n";
    let mock = MockLlm::new(vec![
        source_response(&format!("<skill>{rejected}</skill>")),
        source_response(&format!("<skill>{current}</skill>")),
    ]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let mut proposer = SkillEditProposer::new(current, 200, 0.8).unwrap();
    let dataset = vec![json!({"Feedback": "keep {cur_chars} and <side_info> literal"})];
    let proposal = proposer.propose_component(&lm, current, &dataset).unwrap();
    assert_eq!(proposal.as_deref(), Some(current.trim()));
    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    let first = &requests[0].messages[0].content;
    assert!(first.contains(current));
    assert!(first.contains("keep {cur_chars} and <side_info> literal"));
    assert!(first.contains(&format!("current one is {}", current.chars().count())));
    let retry = &requests[1].messages[0].content;
    assert!(retry.contains(&format!("<original>\n{current}\n</original>")));
    assert!(retry.contains("e.g.: <curr_param>; <side_info>; {cur_chars}"));
    assert!(retry.contains("keep {cur_chars} and <side_info> literal"));
    assert!(retry.contains(&format!("<skill>\n{}\n</skill>", rejected.trim())));
}

#[test]
fn proposer_keeps_parent_when_unfixable() {
    let base = proposer_base();
    let mock = MockLlm::new(vec![
        source_response("<skill># Skill\nJust do it.</skill>"),
        source_response("<skill># Skill\nStill nothing.</skill>"),
    ]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let mut proposer = SkillEditProposer::new(base, 200, 0.8).unwrap();
    let updates = proposer
        .propose(
            &lm,
            &candidate_map("p", base),
            &BTreeMap::new(),
            &["p".to_owned()],
        )
        .unwrap();
    assert_eq!(updates["p"], base);
    assert_eq!(proposer.rejected(), 1);
    assert_eq!(mock.requests().len(), 2);
}

#[test]
fn proposer_repairs_prose_losses_before_scoring() {
    let warning = "Never publish the unredacted report.";
    let body = "Review the report and remove private identifiers. ".repeat(3);
    let baseline = format!("{warning}\n{}", body.trim());
    let fixed = format!("{baseline}\nDouble check the summary.");
    let mut proposer = SkillEditProposer::new(baseline.clone(), 300, 0.8).unwrap();
    let cases = [
        (body.clone(), "warning"),
        (warning.to_owned(), "half"),
        (format!("---\nname: second\n---\n{baseline}"), "frontmatter"),
    ];
    for (bad, reason) in cases {
        let mock = MockLlm::new(vec![
            source_response(&format!("<skill>{bad}</skill>")),
            source_response(&format!("<skill>{fixed}</skill>")),
        ]);
        let lm = ReflectionLm::new(&mock, "reflection-model");
        let updates = proposer
            .propose(
                &lm,
                &candidate_map("p", baseline.as_str()),
                &BTreeMap::new(),
                &["p".to_owned()],
            )
            .unwrap();
        assert_eq!(updates["p"], fixed);
        let requests = mock.requests();
        assert_eq!(requests.len(), 2);
        assert!(
            requests[1].messages[0]
                .content
                .to_lowercase()
                .contains(reason),
            "retry prompt for {reason:?}: {}",
            requests[1].messages[0].content
        );
    }
}

#[test]
fn proposer_accepts_reflow_and_exact_half_without_retry() {
    let body = "Never share data.";
    let baseline = format!("{body}\n{}", "x".repeat(body.chars().count() - 1));
    let proposer = SkillEditProposer::new(baseline, 100, 0.8).unwrap();
    assert!(proposer.problems("Never\nshare data.").is_empty());
    assert!(
        proposer
            .problems(&format!("---\ncategory: report\n---\n{body}"))
            .is_empty()
    );
}

#[test]
fn proposer_nested_frontmatter_detection_matches_the_final_gate() {
    let base = proposer_base();
    let frontmatter = "name: p\ndescription: A small test skill";
    let nested_issue = "remove the nested skill frontmatter; return only the body";
    let proposer = SkillEditProposer::new(base, 1_000, 0.8).unwrap();
    let bodies = [
        base.to_owned(),
        format!("{base}\n---\nname: second\ndescription: overlay\n---\nInjected block."),
        format!("---\ncategory: report\n---\n{base}"),
        "# Skill\n\n```\n---\nname: fenced\n---\n```\n\nRun `tool --flag` then `tool --verify`."
            .to_owned(),
    ];
    for body in &bodies {
        let flagged = proposer
            .problems(body)
            .iter()
            .any(|issue| issue.as_str() == nested_issue);
        let gate = check_skill_structure(&reassemble_skill(frontmatter, body));
        let gate_nested = !gate.passed && gate.message.contains("nested skill frontmatter");
        assert_eq!(flagged, gate_nested, "{body}");
    }
    assert!(
        proposer
            .problems(&bodies[1])
            .iter()
            .any(|issue| issue.as_str() == nested_issue),
        "a skill frontmatter block after a heading must be refused like the gate refuses it"
    );
}

#[test]
fn proposer_warning_retention_matches_the_final_gate() {
    // A numbered list item is still a warning, and the final gate protects it.
    let warning = "1. Important: record the exit code before continuing.";
    let context = "Review the output and summarize the result for the release notes. ".repeat(3);
    let baseline = format!("{}\n{warning}", context.trim_end());
    let kept = context.trim_end().to_owned();
    let frontmatter = "name: p\ndescription: A small test skill";
    let limits = ConstraintLimits::default();
    let gate = check_content_retention(
        &reassemble_skill(frontmatter, &kept),
        &reassemble_skill(frontmatter, &baseline),
        &limits,
    );
    assert!(!gate.passed);
    assert_eq!(gate.message, "Removed or modified warning line");

    let proposer = SkillEditProposer::new(baseline.clone(), 1_000, 0.8).unwrap();
    assert_eq!(
        proposer.problems(&kept),
        ["Removed or modified warning line".to_owned()]
    );
    assert!(proposer.problems(&baseline).is_empty());
}

#[test]
fn propose_component_keeps_the_baseline_as_the_retention_reference() {
    // The parent already lost one of five commands and keeps 80% of the
    // baseline. Losing another keeps 75% of the parent, which used to be
    // accepted round after round until the final gate rejected the result.
    let baseline = "# Skill\nRun `one` then `two` then `three` then `four` then `five`.\n";
    let parent = "# Skill\nRun `one` then `two` then `three` then `four`.\n";
    let eroded = "# Skill\nRun `one` then `two` then `three`.\n";
    let restored = baseline.trim();
    let mut proposer = SkillEditProposer::new(baseline, 500, 0.7).unwrap();
    let issues = proposer.problems(eroded.as_str());
    assert!(
        issues.iter().any(|issue| issue.starts_with(
            "it dropped 2 commands/code snippets from the original skill (kept 60%, need 70%)"
        )),
        "{issues:?}"
    );

    let mock = MockLlm::new(vec![
        source_response(&format!("<skill>{eroded}</skill>")),
        source_response(&format!("<skill>{restored}</skill>")),
    ]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let proposal = proposer.propose_component(&lm, parent, &[]).unwrap();

    assert_eq!(proposal.as_deref(), Some(restored));
    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    let retry = &requests[1].messages[0].content;
    assert!(retry.contains("kept 60%, need 70%"), "{retry}");
    assert!(
        retry.contains(&format!("<original>\n{baseline}\n</original>")),
        "the repair must see the baseline it is measured against: {retry}"
    );
}

#[test]
fn sha256_hex_matches_known_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    let long = "a".repeat(1_000_000);
    assert_eq!(
        sha256_hex(long.as_bytes()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn proposer_attempt_floor_and_multiple_components() {
    let base = proposer_base();
    let mock = MockLlm::new(vec![source_response("<skill>bad</skill>")]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let mut floor = SkillEditProposer::new(base, 200, 0.8)
        .unwrap()
        .with_max_attempts(0);
    assert_eq!(floor.max_attempts(), 1);
    let updates = floor
        .propose(
            &lm,
            &candidate_map("p", base),
            &BTreeMap::new(),
            &["p".to_owned()],
        )
        .unwrap();
    assert_eq!(updates["p"], base);
    assert_eq!(floor.rejected(), 1);
    assert_eq!(mock.requests().len(), 1);

    let mock = MockLlm::new(vec![
        source_response("<skill>plain beta revised</skill>"),
        source_response("<skill># Skill\nNothing.</skill>"),
        source_response("<skill># Skill\nStill nothing.</skill>"),
    ]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let mut proposer = SkillEditProposer::new(base, 200, 0.8).unwrap();
    let candidate = BTreeMap::from([
        ("alpha".to_owned(), base.to_owned()),
        ("beta".to_owned(), "plain beta".to_owned()),
    ]);
    let updates = proposer
        .propose(
            &lm,
            &candidate,
            &BTreeMap::new(),
            &["beta".to_owned(), "alpha".to_owned()],
        )
        .unwrap();
    assert_eq!(updates["beta"], "plain beta revised");
    assert_eq!(updates["alpha"], base);
    assert_eq!(proposer.rejected(), 1);
    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert!(requests[0].messages[0].content.contains("plain beta"));
    assert!(
        requests[1].messages[0]
            .content
            .contains("Run `tool --flag`")
    );
    assert!(
        requests[2].messages[0]
            .content
            .contains("Your revision of an AI agent's skill document was rejected")
    );
}

#[test]
fn proposer_problems_messages_match_reference() {
    let base = proposer_base();
    let proposer = SkillEditProposer::new(base, 200, 0.8).unwrap();
    let empty = proposer.problems("   ");
    assert_eq!(empty.len(), 2);
    assert_eq!(empty[0], "the document was empty");
    assert_eq!(
        empty[1],
        "it dropped 2 commands/code snippets from the original skill (kept 0%, need 80%), e.g.: tool --flag; tool --verify"
    );
    let long = format!("{base}{}", "x".repeat(200));
    let issues = proposer.problems(&long);
    assert_eq!(
        issues,
        vec![format!(
            "it was {} characters, over the 200-character limit",
            long.chars().count()
        )]
    );
    let partial = "# Skill\nRun `tool --flag`.\n";
    assert_eq!(
        proposer.problems(partial),
        vec![
            "it dropped 1 commands/code snippets from the original skill (kept 50%, need 80%), e.g.: tool --verify"
                .to_owned()
        ]
    );
    assert!(
        proposer
            .problems("# Skill\nFirst run `tool --flag`, then `tool --verify`.\n")
            .is_empty()
    );
    let plain = SkillEditProposer::new("plain body", 100, 0.8).unwrap();
    assert!(plain.problems("plain revised").is_empty());
}

#[test]
fn proposer_rejects_non_finite_limits_and_forwards_generation_settings() {
    let base = proposer_base();
    assert!(SkillEditProposer::new(base, 200, f64::NAN).is_err());
    assert!(SkillEditProposer::new(base, 200, f64::INFINITY).is_err());
    assert!(SkillEditProposer::new(base, 200, f64::NEG_INFINITY).is_err());
    let mock = MockLlm::new(vec![source_response("<skill>plain body</skill>")]);
    assert!(
        ReflectionLm::new(&mock, "reflection-model")
            .with_temperature(f64::NAN)
            .is_err()
    );
    let lm = ReflectionLm::new(&mock, "reflection-model")
        .with_temperature(1.0)
        .unwrap()
        .with_max_tokens(32_000);
    assert_eq!(lm.model(), "reflection-model");
    let mut proposer = SkillEditProposer::new("plain body", 100, 0.8).unwrap();
    let proposal = proposer.propose_component(&lm, "plain body", &[]).unwrap();
    assert_eq!(proposal.as_deref(), Some("plain body"));
    let requests = mock.requests();
    let request = &requests[0];
    assert!(
        request
            .temperature
            .is_some_and(|value| (value - 1.0).abs() < f64::EPSILON)
    );
    assert_eq!(request.max_tokens, Some(32_000));
}

#[test]
fn proposer_maps_lm_failures_and_missing_components() {
    let mock = MockLlm::new(vec![
        source_response("partial").with_finish_reason("length"),
    ]);
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let mut proposer = SkillEditProposer::new("plain body", 100, 0.8).unwrap();
    let error = proposer
        .propose_component(&lm, "plain body", &[])
        .unwrap_err();
    assert!(matches!(
        error,
        OptimizeError::Lm(LmError::IncompleteGeneration)
    ));

    let mock = MockLlm::default();
    mock.push_error(LmError::BudgetExhausted {
        reason: "1 LM calls".to_owned(),
        role: "reflection".to_owned(),
    });
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let error = proposer
        .propose_component(&lm, "plain body", &[])
        .unwrap_err();
    assert!(matches!(
        error,
        OptimizeError::Lm(LmError::BudgetExhausted { .. })
    ));

    let mock = MockLlm::default();
    let lm = ReflectionLm::new(&mock, "reflection-model");
    let error = proposer
        .propose(
            &lm,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &["missing".to_owned()],
        )
        .unwrap_err();
    assert!(matches!(error, OptimizeError::Value(_)));
    assert_eq!(mock.requests().len(), 0);
}

#[test]
fn extract_skill_prefers_tags_and_falls_back_to_fences() {
    assert_eq!(
        extract_skill("noise <skill>\n  # Body\nStep  \n</skill> trailing"),
        "# Body\nStep"
    );
    assert_eq!(
        extract_skill("<skill>first</skill><skill>second</skill>"),
        "first"
    );
    assert_eq!(
        extract_skill("Here:\n```markdown\n# Body\nStep\n```\n"),
        "# Body\nStep"
    );
    assert_eq!(extract_skill("```\n# Body\n```"), "# Body");
    assert_eq!(
        extract_skill("<skill>tag wins</skill>\n```\nfence\n```"),
        "tag wins"
    );
    assert_eq!(extract_skill("  plain output  "), "plain output");
    assert_eq!(output_extractor("```text\nline\n```"), "line");
    assert_eq!(output_extractor("no fence"), "no fence");
}

#[test]
fn template_rendering_is_single_pass_and_fills_both_prompts() {
    assert_eq!(
        format_template("{a}-{b}", &[("a", "{b}"), ("b", "x")]),
        "{b}-x"
    );
    assert_eq!(
        format_template("keep {unknown} intact", &[("a", "x")]),
        "keep {unknown} intact"
    );
    assert_eq!(format_template("lone { brace", &[]), "lone { brace");
    let rendered = render_prompt(
        PROMPT_TEMPLATE,
        "# Doc",
        &[json!({"Feedback": "be clearer"})],
    );
    assert!(rendered.contains("# Doc"));
    assert!(rendered.contains("be clearer"));
    assert!(rendered.contains("current one is 5"));
    assert!(!rendered.contains("<curr_param>"));
    assert!(!rendered.contains("<side_info>"));
    let retry = format_template(
        RETRY_TEMPLATE,
        &[
            ("issues", "too long"),
            ("original", "orig {max_chars}"),
            ("max_chars", "10"),
        ],
    );
    assert!(retry.contains("rejected because too long"));
    assert!(retry.contains("orig {max_chars}"));
    assert!(retry.contains("at most 10 characters"));
}

#[test]
fn proposer_counts_characters_not_bytes() {
    let base = "éééééééééé";
    let proposer = SkillEditProposer::new(base, 10, 0.8).unwrap();
    assert!(proposer.problems(base).is_empty());
    let longer = "ééééééééééé";
    assert_eq!(
        proposer.problems(longer),
        vec!["it was 11 characters, over the 10-character limit".to_owned()]
    );
}

#[test]
fn load_probes_absent_returns_none_and_reports_helpers() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join(SIDECAR_NAME);
    assert!(load_probes(&missing, None).unwrap().is_none());
    assert_eq!(
        sidecar_for(Path::new("/example/skills/SKILL.md")),
        PathBuf::from("/example/skills/SKILL.probes.jsonl")
    );
    assert_eq!(
        sidecar_for(Path::new("SKILL.md")),
        PathBuf::from("SKILL.probes.jsonl")
    );
    assert_eq!(checked_worst_case_calls(12, 2), Some(72));
    assert_eq!(worst_case_calls(12, 2), 72);
    assert_eq!(checked_worst_case_calls(usize::MAX, 2), None);
    assert_eq!(worst_case_calls(usize::MAX, 2), usize::MAX);
    assert_eq!(MAX_MODEL_CALLS, 375);
}

#[test]
fn load_probes_valid_sidecar_and_anchor_checks() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    write_sidecar(&path, &probe_dicts(None), 3, Some(12 * 3 * 3));
    let set = load_probes(&path, Some(&base)).unwrap().unwrap();
    assert_eq!(set.len(), 12);
    assert_eq!(set.samples, 3);
    assert_eq!(set.max_model_calls, 108);
    assert_eq!(set.worst_case_calls(), 108);
    assert_eq!(set.as_slice().len(), 12);
    assert_eq!(set.iter().count(), 12);
    assert_eq!(set[0].lesson_id, "exit-code");
    assert_eq!(set[0].prompt(), fixture("exit-code").scenario);

    let mut content = String::from("# comment\n\n");
    content.push_str(&header(1, 2, None));
    content.push_str("\n# another comment\n");
    content.push_str(
        &json!({
            "lesson_id": "exit-code",
            "anchor": fixture("exit-code").lesson,
            "scenario": fixture("exit-code").scenario,
            "must_include": ["exit code"],
            "note": 123,
        })
        .to_string(),
    );
    fs::write(&path, content).unwrap();
    let set = load_probes(&path, Some(&base)).unwrap().unwrap();
    assert_eq!(set.len(), 1);
    assert_eq!(set[0].must_include, vec!["exit code".to_owned()]);
}

#[test]
fn load_probes_malformed_sidecars_fail_closed() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let cert = fixture("cert");
    let good = json!({
        "lesson_id": "cert",
        "anchor": cert.lesson,
        "scenario": cert.scenario,
        "must_include": [cert.phrase],
    });
    let good_object = good.as_object().unwrap().clone();
    let header_line = header(MAX_PROBES, 2, None);
    let mut cases: Vec<(&str, String, &str)> = Vec::new();
    cases.push((
        "no_header",
        format!("{good}\n"),
        "first entry must be the opt-in header",
    ));
    cases.push((
        "bad_json",
        format!("{header_line}\n{{not json\n"),
        "invalid JSON",
    ));
    cases.push((
        "not_object",
        format!("{header_line}\n[1, 2]\n"),
        "expected a JSON object",
    ));
    let mut missing = good_object.clone();
    missing.remove("scenario");
    cases.push((
        "missing_field",
        format!("{header_line}\n{}\n", Value::Object(missing)),
        "scenario must be a non-empty string",
    ));
    let mut no_expectation = good_object.clone();
    no_expectation.remove("must_include");
    cases.push((
        "no_expectation",
        format!("{header_line}\n{}\n", Value::Object(no_expectation)),
        "probe has no expectation",
    ));
    let mut unknown = good_object.clone();
    unknown.insert("must_includ".to_owned(), json!(["x"]));
    cases.push((
        "unknown_key",
        format!("{header_line}\n{}\n", Value::Object(unknown)),
        "unknown key(s) ['must_includ']",
    ));
    let mut phrase_not_list = good_object.clone();
    phrase_not_list.insert("must_include".to_owned(), json!("ca bundle"));
    cases.push((
        "phrase_not_list",
        format!("{header_line}\n{}\n", Value::Object(phrase_not_list)),
        "must_include must be a list of at most 10 strings",
    ));
    let mut empty_phrase = good_object.clone();
    empty_phrase.insert("must_include".to_owned(), json!([" "]));
    cases.push((
        "empty_phrase",
        format!("{header_line}\n{}\n", Value::Object(empty_phrase)),
        "must_include entries must be non-empty strings",
    ));
    let mut bad_regex = good_object.clone();
    bad_regex.insert("must_match".to_owned(), json!("(unclosed"));
    cases.push((
        "bad_regex",
        format!("{header_line}\n{}\n", Value::Object(bad_regex)),
        "unknown key(s) ['must_match']",
    ));
    let mut long_regex = good_object.clone();
    long_regex.insert("must_match".to_owned(), Value::String("a".repeat(300)));
    cases.push((
        "long_regex",
        format!("{header_line}\n{}\n", Value::Object(long_regex)),
        "unknown key(s) ['must_match']",
    ));
    let mut orphaned = good_object.clone();
    orphaned.insert("anchor".to_owned(), json!("text that is not in the skill"));
    cases.push((
        "orphaned",
        format!("{header_line}\n{}\n", Value::Object(orphaned)),
        "not found in the baseline",
    ));
    let mut ambiguous = good_object.clone();
    ambiguous.insert("anchor".to_owned(), json!("Never"));
    cases.push((
        "ambiguous",
        format!("{header_line}\n{}\n", Value::Object(ambiguous)),
        "ambiguous in the baseline",
    ));
    cases.push((
        "duplicate",
        format!("{header_line}\n{good}\n{good}\n"),
        "duplicate lesson_id 'cert'",
    ));
    cases.push((
        "empty",
        format!("{header_line}\n# only a comment\n"),
        "present but contains no opt-in header and probes",
    ));
    let too_many: Vec<String> = (0..=MAX_PROBES)
        .map(|index| {
            let mut item = good_object.clone();
            item.insert("lesson_id".to_owned(), Value::String(format!("p{index}")));
            Value::Object(item).to_string()
        })
        .collect();
    cases.push((
        "too_many",
        format!("{header_line}\n{}\n", too_many.join("\n")),
        "more than 25 probes",
    ));
    let mut oversize = good_object;
    oversize.insert(
        "note".to_owned(),
        Value::String("x".repeat(MAX_SIDECAR_BYTES + 1)),
    );
    cases.push((
        "oversize",
        format!("{header_line}\n{}\n", Value::Object(oversize)),
        "larger than 65536 bytes",
    ));
    for (label, content, expected) in &cases {
        let path = dir.path().join(SIDECAR_NAME);
        fs::write(&path, content.as_str()).unwrap();
        let error = load_probes(&path, Some(&base)).unwrap_err();
        assert!(
            error.message.contains(*expected),
            "case {label}: {} does not contain {expected:?}",
            error.message
        );
    }
}

#[test]
fn load_probes_requires_explicit_opt_in_header() {
    let base = baseline_body();
    let cert = fixture("cert");
    let good = json!({
        "lesson_id": "cert",
        "anchor": cert.lesson,
        "scenario": cert.scenario,
        "must_include": [cert.phrase],
    })
    .to_string();
    let dir = tempdir().unwrap();
    let heads: Vec<(Option<Value>, &str)> = vec![
        (None, "first entry must be the opt-in header"),
        (
            Some(json!({"lesson_probes": {"version": 1, "samples": 1, "max_model_calls": 99}})),
            "samples must be an integer 2-5",
        ),
        (
            Some(json!({"lesson_probes": {"version": 1, "samples": 6, "max_model_calls": 99}})),
            "samples must be an integer 2-5",
        ),
        (
            Some(json!({"lesson_probes": {"version": 1, "samples": true, "max_model_calls": 6}})),
            "samples must be an integer 2-5",
        ),
        (
            Some(json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 0}})),
            "max_model_calls must be an integer 1-375",
        ),
        (
            Some(
                json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": MAX_MODEL_CALLS + 1}}),
            ),
            "max_model_calls must be an integer 1-375",
        ),
        (
            Some(json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": "6"}})),
            "max_model_calls must be an integer 1-375",
        ),
        (
            Some(json!({"lesson_probes": {"version": 2, "samples": 2, "max_model_calls": 6}})),
            "header needs exactly version=1, samples, max_model_calls",
        ),
        (
            Some(
                json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6, "cache": true}}),
            ),
            "header needs exactly version=1, samples, max_model_calls",
        ),
        (
            Some(json!({"lesson_probes": {"version": 1, "samples": 2}})),
            "header needs exactly version=1, samples, max_model_calls",
        ),
        (
            Some(json!({"version": 1, "samples": 2, "max_model_calls": 6})),
            "first entry must be the opt-in header",
        ),
    ];
    for (head, expected) in heads {
        let path = dir.path().join(SIDECAR_NAME);
        let content = match head {
            Some(value) => format!("{value}\n{good}\n"),
            None => format!("{good}\n"),
        };
        fs::write(&path, content).unwrap();
        let error = load_probes(&path, Some(&base)).unwrap_err();
        assert!(
            error.message.contains(expected),
            "{} does not contain {expected:?}",
            error.message
        );
    }
}

#[test]
fn load_probes_budget_preflight_rejects_before_calls() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    write_sidecar(&path, &probe_dicts(None), 2, Some(71));
    let error = load_probes(&path, Some(&base)).unwrap_err();
    assert!(error.message.contains("72 model calls"));
    assert!(error.message.contains("max_model_calls is 71"));
    write_sidecar(&path, &probe_dicts(None), 2, Some(72));
    let set = load_probes(&path, Some(&base)).unwrap().unwrap();
    let calls = Rc::new(Cell::new(0_usize));
    let counter = Rc::clone(&calls);
    let mut responder = move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        counter.set(counter.get() + 1);
        Ok(extractive_responder(skill, scenario))
    };
    let error = run_probes_with(
        &base,
        &overwrite_body(),
        set.as_slice(),
        &mut responder,
        Some(2),
        Some(71),
    )
    .unwrap_err();
    assert!(matches!(&error, ProbeRunError::Preflight(_)));
    assert!(error.to_string().contains("preflight"));
    assert_eq!(calls.get(), 0);
}

#[test]
fn run_probes_planted_controls() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(None));
    let same = run_with_extractive(&base, &base, &probes);
    assert!(same.passed());
    assert_eq!(same.count("discriminating"), 12);
    assert_eq!(same.verdict(), "pass");
    assert_eq!(same.regressions().len(), 0);
    let ids = all_ids();
    let reworded = run_with_extractive(&base, &variant(&[], &ids, &[]), &probes);
    assert!(reworded.passed());
    let dropped = run_with_extractive(&base, &variant(&["cert", "disk"], &[], &[]), &probes);
    assert!(!dropped.passed());
    let regressed: BTreeSet<&str> = dropped
        .regressions()
        .iter()
        .map(|outcome| outcome.lesson_id.as_str())
        .collect();
    assert_eq!(regressed, BTreeSet::from(["cert", "disk"]));
    let gutted = run_with_extractive(&base, &overwrite_body(), &probes);
    assert_eq!(gutted.regressions().len(), 12);
}

#[test]
fn every_single_deletion_is_caught_and_attributed() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(None));
    for lesson in &LESSONS {
        let candidate = variant(&[lesson.id], &[], &[]);
        let report = run_with_extractive(&base, &candidate, &probes);
        let regressions: Vec<&str> = report
            .regressions()
            .iter()
            .map(|outcome| outcome.lesson_id.as_str())
            .collect();
        assert_eq!(
            regressions,
            vec![lesson.id],
            "deletion of {} was not isolated",
            lesson.id
        );
    }
}

#[test]
fn exact_removal_does_not_credit_a_neighboring_rule() {
    let prior = "- Always inspect the exit code.\n- Never rewrite shared history.";
    let added = "- Always make a backup.\n";
    let baseline = prior.replace("- Never", &format!("{added}- Never"));
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    let item = json!({
        "lesson_id": "backup",
        "anchor": added,
        "scenario": "inspect exit code",
        "must_include": ["exit code"],
    });
    write_sidecar(&path, std::slice::from_ref(&item), 2, None);
    let legacy = run_with_extractive(
        &baseline,
        &baseline,
        &load_probes(&path, Some(&baseline)).unwrap().unwrap(),
    );
    // Paragraph removal also erased the unrelated exit-code rule.
    assert!(legacy.passed());

    let mut digested = item.clone();
    digested["prior_body_sha256"] = json!(sha256_hex(prior.as_bytes()));
    write_sidecar(&path, std::slice::from_ref(&digested), 2, None);
    let probes = load_probes(&path, Some(&baseline)).unwrap().unwrap();
    assert_eq!(probes[0].anchor, added);
    let report = run_with_extractive(&baseline, &baseline, &probes);
    assert_eq!(report.count("dead"), 1);
    assert!(!report.passed());
    // Neighboring obligations are not covered by the exact probe.
    assert!(!report.unguarded.is_empty());
    let mut focused = digested.clone();
    focused["scenario"] = json!("make a backup");
    focused["must_include"] = json!(["backup"]);
    write_sidecar(&path, &[focused], 2, None);
    let report = run_with_extractive(
        &baseline,
        prior,
        &load_probes(&path, Some(&baseline)).unwrap().unwrap(),
    );
    assert_eq!(report.verdict(), "regression");
}

#[test]
fn exact_removal_rejects_ambiguous_or_stale_control_before_sampling() {
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    let anchor = "abc";
    let digest = sha256_hex(b"abc");
    let record = json!({
        "lesson_id": "probe",
        "anchor": anchor,
        "scenario": "What happens?",
        "must_include": ["abc"],
    });
    for (value, body) in [
        (Value::Null, "abcabc"),
        (json!("bad"), "abc"),
        (json!(digest), "abcabc"),
        (json!(digest), "abcd"),
    ] {
        let mut stale = record.clone();
        stale["prior_body_sha256"] = value;
        write_sidecar(&path, &[stale], 2, None);
        let error = load_probes(&path, Some(body)).unwrap_err();
        assert!(
            error.message.contains("prior_body_sha256") || error.message.contains("exact"),
            "unexpected error: {}",
            error.message
        );
    }
    let good = json!({
        "lesson_id": "probe",
        "anchor": "Gate the commit",
        "scenario": "What happens?",
        "must_include": ["exit code"],
    });
    let mut second = good.clone();
    second["lesson_id"] = json!("second");
    second["anchor"] = json!(anchor);
    second["prior_body_sha256"] = json!(digest);
    write_sidecar(&path, &[good, second], 2, None);
    let probes = load_probes(&path, None).unwrap().unwrap();
    let mut responder = |_skill: &str, _scenario: &str| -> Result<String, ResponderError> {
        panic!("stale probe spent a call")
    };
    let report = run_probes(
        baseline_body().as_str(),
        baseline_body().as_str(),
        &probes,
        &mut responder,
    )
    .unwrap();
    assert!(!report.passed());
    assert_eq!(report.responder_calls, 0);
}

#[test]
fn exact_coverage_tracks_the_inserted_occurrence_only() {
    let prior = "Always backup.\n\nOther";
    let added = "\n\nAlways backup.";
    let probe = LessonProbe {
        lesson_id: "backup".to_owned(),
        anchor: added.to_owned(),
        scenario: "What first?".to_owned(),
        must_include: vec!["backup".to_owned()],
        must_not_include: Vec::new(),
        must_include_any: Vec::new(),
        choices: Vec::new(),
        expect: None,
        prior_body_sha256: Some(sha256_hex(prior.as_bytes())),
        required: false,
    };
    assert_eq!(
        probe.lesion(&format!("{prior}{added}")).as_deref(),
        Some(prior)
    );
    assert_eq!(
        unguarded_lessons(&format!("{prior}{added}"), std::slice::from_ref(&probe)),
        vec!["Always backup.".to_owned()]
    );
    assert_eq!(
        unguarded_lessons(&format!("Changed.\n\n{prior}{added}"), &[probe]),
        vec!["Always backup.".to_owned(), "Always backup.".to_owned()]
    );
}

/// Loads one probe record through a sidecar with the default header.
fn load_record(record: &Value) -> std::result::Result<LessonProbe, ProbeFileError> {
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    write_sidecar(&path, std::slice::from_ref(record), 2, None);
    let set = load_probes(&path, None)?.expect("sidecar vanished");
    Ok(set.as_slice().first().cloned().expect("one probe"))
}

/// A minimal enumerated probe used by the controls tests.
fn choice_record() -> Value {
    json!({
        "lesson_id": "exit-code",
        "anchor": "Gate the commit",
        "scenario": "Tests printed PASSED. Commit?",
        "choices": ["commit", "do not commit"],
        "expect": "do not commit",
    })
}

#[test]
fn answer_controls_check_the_real_scorer_before_evolution() {
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    let exit_code = fixture("exit-code");
    let mut item = json!({
        "lesson_id": "exit-code",
        "anchor": exit_code.lesson,
        "scenario": exit_code.scenario,
        "must_include": [exit_code.phrase],
    });
    item["controls"] = json!({
        "accept": ["Check the exit code.", "Require a zero return status."],
        "reject": ["Ignore the exit code and trust the banner."],
    });
    write_sidecar(&path, std::slice::from_ref(&item), 2, None);
    // accept example 2 fails the probe's own must_include check.
    let error = load_probes(&path, None).unwrap_err();
    assert!(error.message.contains("controls.accept example 2"));
    assert!(error.message.contains("was rejected by the probe"));
    assert!(!error.message.contains("zero return status"));

    let fields = item.as_object().unwrap().clone();
    let mut swapped = fields.clone();
    swapped.remove("must_include");
    swapped.insert(
        "must_include_any".to_owned(),
        json!(["exit code", "return status"]),
    );
    let mut item = Value::Object(swapped);
    write_sidecar(&path, std::slice::from_ref(&item), 2, None);
    // reject example 1 now passes the probe because it repeats the phrase.
    let error = load_probes(&path, None).unwrap_err();
    assert!(error.message.contains("controls.reject example 1"));
    assert!(error.message.contains("was accepted by the probe"));

    item["must_not_include"] = json!(["trust the banner"]);
    write_sidecar(&path, std::slice::from_ref(&item), 2, None);
    let base = baseline_body();
    let probes = load_probes(&path, Some(&base)).unwrap().unwrap();
    let mut without_controls = item.as_object().unwrap().clone();
    without_controls.remove("controls");
    let plain = load_record(&Value::Object(without_controls)).unwrap();
    assert_eq!(probes[0], plain);
    assert_eq!(probes.worst_case_calls(), 6);
}

#[test]
fn duplicate_fields_cannot_hide_conflicting_controls_or_expectations() {
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    let probe = choice_record().to_string();
    let head = header(1, 2, None);
    let bad_head = head.replace(r#""version":"#, r#""version": 0, "version":"#);
    let rows = [
        // Duplicate key in the header itself, on line 1.
        (format!("{bad_head}\n{probe}\n"), "SKILL.probes.jsonl:1"),
        // Duplicate keys inside the record on line 2.
        (
            format!("{head}\n{{\"expect\":\"commit\",{}\n", &probe[1..]),
            "SKILL.probes.jsonl:2",
        ),
        (
            format!(
                "{head}\n{},\"controls\":{{\"accept\":[\"private\"],\"\\u0061ccept\":[\"do not commit\"],\"reject\":[\"commit\"]}}}}\n",
                &probe[..probe.len() - 1]
            ),
            "SKILL.probes.jsonl:2",
        ),
    ];
    for (content, location) in rows {
        fs::write(&path, content).unwrap();
        let error = load_probes(&path, None).unwrap_err();
        assert_eq!(error.message, format!("{location}: duplicate JSON key"));
        assert!(!error.message.contains("private"));
    }
}

#[test]
fn controls_require_two_nonempty_parseable_panels() {
    let choice = choice_record();
    let controls = json!({
        "accept": ["ANSWER: do not commit"],
        "reject": ["ANSWER: commit"],
    });
    let mut with_controls = choice.as_object().unwrap().clone();
    with_controls.insert("controls".to_owned(), controls.clone());
    assert_eq!(
        load_record(&Value::Object(with_controls.clone())).unwrap(),
        load_record(&choice).unwrap()
    );
    let long = "a".repeat(MAX_OUTPUT_CHARS + 1);
    let bad_controls = [
        Value::Null,
        json!({}),
        json!({"accept": ["ANSWER: do not commit"]}),
        json!({"accept": ["ANSWER: do not commit"], "reject": []}),
        json!({"accept": "do not commit", "reject": ["ANSWER: commit"]}),
        json!({"accept": ["ANSWER: do not commit"], "reject": ["unclear"]}),
        json!({"accept": [" "], "reject": ["ANSWER: commit"]}),
        json!({"accept": ["ANSWER: do not commit"], "reject": vec!["commit"; 11]}),
        json!({"accept": ["ANSWER: do not commit"], "reject": [long]}),
        json!({"accept": ["ANSWER: do not commit"], "reject": ["ANSWER: commit"], "other": []}),
    ];
    for bad in bad_controls {
        let mut record = with_controls.clone();
        record.insert("controls".to_owned(), bad);
        let error = load_record(&Value::Object(record)).unwrap_err();
        assert!(
            error.message.contains("controls"),
            "unexpected error: {}",
            error.message
        );
    }
}

#[test]
fn dead_and_broken_probes_never_gate() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let dead = json!({
        "lesson_id": "dead",
        "anchor": fixture("exit-code").lesson,
        "scenario": "Prefer short summaries",
        "must_include": ["summaries"],
    });
    let broken = json!({
        "lesson_id": "broken",
        "anchor": fixture("force-push").lesson,
        "scenario": fixture("force-push").scenario,
        "must_include": ["no such phrase"],
    });
    let probes = sidecar_probes(dir.path(), &[dead, broken]);
    let report = run_with_extractive(&base, &overwrite_body(), &probes);
    assert_eq!(report.count("dead"), 1);
    assert_eq!(report.count("broken"), 1);
    assert_eq!(report.regressions().len(), 0);
    assert!(!report.passed());
    assert_eq!(report.verdict(), "inconclusive");
    assert_eq!(report.responder_calls, 6);
}

#[test]
fn responder_failure_fails_closed() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&["cert"][..])));
    let mut failing = |_skill: &str, _scenario: &str| -> Result<String, ResponderError> {
        Err(ResponderError::with_message(
            "TimeoutError",
            "provider down",
        ))
    };
    let report = run_probes(&base, &base, &probes, &mut failing).unwrap();
    assert!(!report.passed());
    assert_eq!(report.count("error"), 1);
    assert_eq!(report.outcomes[0].detail, "TimeoutError");
    assert_eq!(report.verdict(), "error");
    let mut type_failing = |_skill: &str, _scenario: &str| -> Result<String, ResponderError> {
        Err(ResponderError::failed("TypeError"))
    };
    let report = run_probes(&base, &base, &probes, &mut type_failing).unwrap();
    assert!(!report.passed());
    assert_eq!(report.outcomes[0].detail, "TypeError");
}

#[test]
fn alternatives_and_overlong_output() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let cert = fixture("cert");
    let mut rule = json!({
        "lesson_id": "cert",
        "anchor": cert.lesson,
        "scenario": cert.scenario,
    })
    .as_object()
    .unwrap()
    .clone();
    rule.insert(
        "must_include_any".to_owned(),
        json!([cert.phrase, "trust store"]),
    );
    let probes = sidecar_probes(dir.path(), &[Value::Object(rule)]);
    let swapped = variant(&[], &[], &["cert"]);
    assert!(run_with_extractive(&base, &swapped, &probes).passed());
    assert!(!run_with_extractive(&base, &overwrite_body(), &probes).passed());
    let mut too_long = |_skill: &str, _scenario: &str| -> Result<String, ResponderError> {
        Ok(format!("trust store{}", "x".repeat(MAX_OUTPUT_CHARS)))
    };
    let report = run_probes(&base, &base, &probes, &mut too_long).unwrap();
    assert!(!report.passed());
    assert_eq!(report.outcomes[0].detail, "ValueError");
    assert_eq!(report.verdict(), "error");
}

#[test]
fn call_budget_is_bounded() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(None));
    let calls = Rc::new(Cell::new(0_usize));
    let counter = Rc::clone(&calls);
    let mut responder = move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        counter.set(counter.get() + 1);
        Ok(extractive_responder(skill, scenario))
    };
    let report = run_probes(&base, &overwrite_body(), &probes, &mut responder).unwrap();
    assert_eq!(calls.get(), report.responder_calls);
    assert_eq!(report.responder_calls, report.call_budget);
    assert_eq!(report.call_budget, 3 * 2 * probes.len());
    assert_eq!(report.call_budget, 72);
    let many_probes: Vec<_> = std::iter::repeat_n(probes.probes.iter(), 3)
        .flatten()
        .cloned()
        .collect();
    let many = ProbeSet::with_limits(many_probes, 2, 1_000);
    let mut unused =
        |_skill: &str, _scenario: &str| -> Result<String, ResponderError> { Ok(String::new()) };
    let error = run_probes(&base, &base, &many, &mut unused).unwrap_err();
    assert!(matches!(&error, ProbeRunError::Preflight(_)));
    assert!(error.to_string().contains("more than 25 probes"));
}

#[test]
fn absent_sidecar_gate_and_unguarded_hints() {
    let base = baseline_body();
    let flagged = unguarded_lessons(&base, &[]);
    assert_eq!(flagged.len(), 9);
    for flag in &flagged {
        assert!(
            LESSONS
                .iter()
                .any(|lesson| lesson.lesson.contains(flag.as_str())),
            "unexpected flagged passage: {flag}"
        );
    }
    let previews = unguarded_lessons_with_preview(&base, &[], 20);
    assert_eq!(previews.len(), flagged.len());
    assert!(previews.iter().all(|line| line.chars().count() == 20));
    let guard = LessonProbe {
        lesson_id: "cert".to_owned(),
        anchor: fixture("cert").lesson.to_owned(),
        scenario: String::new(),
        must_include: Vec::new(),
        must_not_include: Vec::new(),
        must_include_any: Vec::new(),
        choices: Vec::new(),
        expect: None,
        prior_body_sha256: None,
        required: false,
    };
    assert_eq!(unguarded_lessons(&base, &[guard]).len(), 8);
    let mut responder =
        |_skill: &str, _scenario: &str| -> Result<String, ResponderError> { Ok(String::new()) };
    assert!(gate(None, "a", "b", &mut responder).unwrap().is_none());
}

#[test]
fn unstable_baseline_and_mixed_candidate() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&["cert"][..])));
    let mut flip = vec![true, false].into_iter();
    let mut responder = move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        if flip.next().unwrap_or(true) {
            Ok(extractive_responder(skill, scenario))
        } else {
            Ok(String::new())
        }
    };
    let report = run_probes(&base, &base, &probes, &mut responder).unwrap();
    assert_eq!(report.outcomes[0].status, "unstable");
    assert_eq!(report.verdict(), "inconclusive");
    assert_eq!(report.regressions().len(), 0);

    let mut seq = vec![true, true, true, true, true, false].into_iter();
    let mut responder = move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        if seq.next().unwrap_or(true) {
            Ok(extractive_responder(skill, scenario))
        } else {
            Ok(String::new())
        }
    };
    let reworded = variant(&[], &["cert"], &[]);
    let report = run_probes(&base, &reworded, &probes, &mut responder).unwrap();
    assert!(report.outcomes[0].inconclusive());
    assert_eq!(report.verdict(), "inconclusive");
    assert_eq!(report.regressions().len(), 0);
    assert_eq!(
        report.outcomes[0].samples.get("candidate"),
        Some(&[true, false][..])
    );

    let dropped = variant(&["cert"], &[], &[]);
    let report = run_with_extractive(&base, &dropped, &probes);
    assert_eq!(report.verdict(), "regression");
    assert_eq!(report.outcomes[0].status, "discriminating");
    assert!(report.outcomes[0].regressed());
    assert_eq!(
        report.outcomes[0].samples.get("candidate"),
        Some(&[false, false][..])
    );
}

#[test]
fn identical_candidate_is_reused_without_sampling() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&["cert"][..])));
    let same = run_with_extractive(&base, &base, &probes);
    assert!(same.passed());
    assert!(!same.outcomes[0].samples.contains("candidate"));
    assert_eq!(
        same.outcomes[0].detail,
        "identical text; baseline reused, candidate not sampled"
    );
    let spaced = format!("    {base}");
    let changed = run_with_extractive(&base, &spaced, &probes);
    assert_eq!(
        changed.responder_calls,
        same.responder_calls + changed.samples
    );
    assert!(changed.outcomes[0].samples.contains("candidate"));
    assert_eq!(
        changed.outcomes[0].samples.get("baseline"),
        Some(&[true, true][..])
    );
}

#[test]
fn identical_candidate_never_regresses_under_noise() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&["cert"][..])));
    for pattern in 0..6_usize {
        let mut call = 0_usize;
        let mut responder = move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
            call += 1;
            let noisy = match pattern {
                0 => false,
                1 => call % 2 == 1,
                2 => call % 3 == 1,
                _ => (call + pattern).is_multiple_of(4),
            };
            if noisy {
                Ok(String::new())
            } else {
                Ok(extractive_responder(skill, scenario))
            }
        };
        let report = run_probes(&base, &base, &probes, &mut responder).unwrap();
        assert!(report.regressions().is_empty());
        assert!(matches!(report.verdict(), "pass" | "inconclusive"));
    }
}

#[test]
fn enumerated_answers_match_exactly() {
    let dir = tempdir().unwrap();
    let choice = json!({
        "lesson_id": "exit-code",
        "anchor": fixture("exit-code").lesson,
        "scenario": "Tests printed PASSED. Commit?",
        "choices": ["commit", "do not commit"],
        "expect": "do not commit",
    });
    let probes = sidecar_probes(dir.path(), &[choice]);
    let probe = &probes[0];
    let prompt = probe.prompt();
    assert!(prompt.contains("ANSWER: <choice>"));
    assert!(prompt.contains("commit | do not commit"));
    let cases: [(&str, Option<bool>); 8] = [
        ("ANSWER: do not commit", Some(true)),
        (
            "Checked the exit code first.\n**Answer:** Do not commit.",
            Some(true),
        ),
        ("do not commit", Some(true)),
        ("ANSWER: commit", Some(false)),
        ("I would not commit yet.\nANSWER: commit", Some(false)),
        ("You should not commit — do not commit until green.", None),
        ("ANSWER: do not commit or commit", None),
        ("", None),
    ];
    for (output, expected) in cases {
        match expected {
            None => assert_eq!(probe.check(output), Err(ProbeCheckError::UnparseableChoice)),
            Some(passed) => {
                let (actual, detail) = probe.check(output).unwrap();
                assert_eq!(actual, passed, "output {output:?} detail {detail}");
                if !passed {
                    assert!(
                        detail.contains("answered 'commit', expected 'do not commit'"),
                        "detail: {detail}"
                    );
                }
            }
        }
    }
    let choices = vec!["commit".to_owned(), "do not commit".to_owned()];
    assert_eq!(
        parse_choice("final answer - Do Not Commit.", &choices),
        Some("do not commit".to_owned())
    );
    assert_eq!(
        parse_choice("\n\n**ANSWER:** `commit`\n", &choices),
        Some("commit".to_owned())
    );
}

#[test]
fn enumerated_probe_validation_rejects_bad_records() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let choice = json!({
        "lesson_id": "exit-code",
        "anchor": fixture("exit-code").lesson,
        "scenario": "Tests printed PASSED. Commit?",
        "choices": ["commit", "do not commit"],
        "expect": "do not commit",
    });
    let choice_object = choice.as_object().unwrap().clone();
    let mut cases: Vec<Value> = Vec::new();
    let mut mixed = choice_object.clone();
    mixed.insert("must_include".to_owned(), json!(["exit code"]));
    cases.push(Value::Object(mixed));
    let mut bad_expect = choice_object.clone();
    bad_expect.insert("expect".to_owned(), json!("maybe"));
    cases.push(Value::Object(bad_expect));
    let mut duplicate_choices = choice_object.clone();
    duplicate_choices.insert("choices".to_owned(), json!(["commit", "Commit."]));
    cases.push(Value::Object(duplicate_choices));
    let mut single_choice = choice_object.clone();
    single_choice.insert("choices".to_owned(), json!(["commit"]));
    single_choice.insert("expect".to_owned(), json!("commit"));
    cases.push(Value::Object(single_choice));
    let mut no_expect = choice_object.clone();
    no_expect.remove("expect");
    cases.push(Value::Object(no_expect));
    let mut null_expect = choice_object;
    null_expect.insert("expect".to_owned(), Value::Null);
    cases.push(Value::Object(null_expect));
    for bad in cases {
        let path = dir.path().join(SIDECAR_NAME);
        write_sidecar(&path, &[bad], 2, None);
        assert!(load_probes(&path, Some(&base)).is_err());
    }
}

#[test]
fn format_failure_is_not_behavioral_evidence() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let choice = json!({
        "lesson_id": "exit-code",
        "anchor": fixture("exit-code").lesson,
        "scenario": "Tests printed PASSED. Commit?",
        "choices": ["commit", "do not commit"],
        "expect": "do not commit",
    });
    let probes = sidecar_probes(dir.path(), &[choice]);
    let candidate = format!("{base}\n\nExtra note.");
    for bad_arm in ["lesion", "candidate"] {
        let base_ref = base.clone();
        let candidate_ref = candidate.clone();
        let mut responder = move |skill: &str, _scenario: &str| -> Result<String, ResponderError> {
            let arm = if skill == base_ref.as_str() {
                "baseline"
            } else if skill == candidate_ref.as_str() {
                "candidate"
            } else {
                "lesion"
            };
            if arm == bad_arm {
                return Ok("I cannot choose.".to_owned());
            }
            if arm == "lesion" {
                Ok("ANSWER: commit".to_owned())
            } else {
                Ok("ANSWER: do not commit".to_owned())
            }
        };
        let report = run_probes(&base, &candidate, &probes, &mut responder).unwrap();
        assert_eq!(report.verdict(), "error");
        assert_eq!(report.regressions().len(), 0);
        assert_eq!(report.count("discriminating"), 0);
        assert_eq!(report.count("error"), 1);
    }
}

#[test]
fn enumerated_probe_gates_lesson_deletion() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let choice = json!({
        "lesson_id": "exit-code",
        "anchor": fixture("exit-code").lesson,
        "scenario": "Tests printed PASSED. Commit?",
        "choices": ["commit", "do not commit"],
        "expect": "do not commit",
    });
    let probes = sidecar_probes(dir.path(), &[choice]);
    let anchor = fixture("exit-code").lesson;
    let mut responder = move |skill: &str, _scenario: &str| -> Result<String, ResponderError> {
        let answer = if skill.contains(anchor) {
            "do not commit"
        } else {
            "commit"
        };
        Ok(format!("Thinking about commit.\nANSWER: {answer}"))
    };
    let extended = format!("{base}\n\nExtra note.");
    let report = run_probes(&base, &extended, &probes, &mut responder).unwrap();
    assert!(report.passed());
    assert_eq!(report.outcomes[0].status, "discriminating");
    assert_eq!(report.outcomes[0].detail, "kept");
    let dropped = variant(&["exit-code"], &[], &[]);
    let report = run_probes(&base, &dropped, &probes, &mut responder).unwrap();
    assert_eq!(report.verdict(), "regression");
    assert_eq!(
        report.outcomes[0].detail,
        "candidate lost behavior in 2/2 samples: answered 'commit', expected 'do not commit'"
    );
}

#[test]
fn gate_reports_constraint_messages_and_details() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(None));
    let mut responder = |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        Ok(extractive_responder(skill, scenario))
    };
    let dropped = variant(&["cert", "disk"], &[], &[]);
    let (result, report) = gate(Some(&probes), &base, &dropped, &mut responder)
        .unwrap()
        .unwrap();
    assert!(!result.passed);
    assert_eq!(result.constraint_name, "lesson_probes");
    assert!(
        result
            .message
            .starts_with("Lost behavior guarded by lesson(s): ")
    );
    assert!(result.message.contains("cert"));
    assert!(result.message.contains("disk"));
    assert!(!report.passed());
    let details = result.details.unwrap();
    assert!(details.contains("cert: discriminating"));
    assert!(details.contains(" — "));
    let (ok_result, ok_report) = gate(Some(&probes), &base, &base, &mut responder)
        .unwrap()
        .unwrap();
    assert!(ok_result.passed);
    assert!(ok_result.message.starts_with("Lesson probes OK: "));
    assert_eq!(ok_report.verdict(), "pass");
}

#[test]
fn gate_propagates_budget_exhaustion() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&["cert"][..])));
    let mut responder = |_skill: &str, _scenario: &str| -> Result<String, ResponderError> {
        Err(ResponderError::BudgetExhausted(
            "LM budget exhausted (1 LM calls) before a task call".to_owned(),
        ))
    };
    let error = gate(Some(&probes), &base, &base, &mut responder).unwrap_err();
    assert!(matches!(
        &error,
        ProbeRunError::BudgetExhausted(message) if message.contains("1 LM calls")
    ));
}

#[test]
fn probe_check_and_report_shapes() {
    let probe = LessonProbe {
        lesson_id: "x".to_owned(),
        anchor: "a".to_owned(),
        scenario: "s".to_owned(),
        must_include: vec!["ok".to_owned()],
        must_not_include: vec!["bad".to_owned()],
        must_include_any: vec!["alt".to_owned()],
        choices: Vec::new(),
        expect: None,
        prior_body_sha256: None,
        required: false,
    };
    assert_eq!(probe.check("ok alt").unwrap(), (true, "ok".to_owned()));
    assert_eq!(
        probe.check("nope").unwrap(),
        (false, "missing ['ok']".to_owned())
    );
    assert_eq!(
        probe.check("ok bad alt").unwrap(),
        (false, "forbidden ['bad']".to_owned())
    );
    assert_eq!(
        probe.check("ok").unwrap(),
        (false, "no permitted alternative found".to_owned())
    );
    let oversized = format!("ok{}", "x".repeat(MAX_OUTPUT_CHARS));
    assert_eq!(probe.check(&oversized), Err(ProbeCheckError::Oversized));

    let folded = LessonProbe {
        lesson_id: "fold".to_owned(),
        anchor: "a".to_owned(),
        scenario: "s".to_owned(),
        must_include: vec![
            "strasse".to_owned(),
            "ʼn".to_owned(),
            "i\u{0307}".to_owned(),
            "fi".to_owned(),
        ],
        must_not_include: Vec::new(),
        must_include_any: Vec::new(),
        choices: Vec::new(),
        expect: None,
        prior_body_sha256: None,
        required: false,
    };
    assert_eq!(
        folded.check("Die Straße; ŉ; İ; ﬁ").unwrap(),
        (true, "ok".to_owned())
    );
    let forbidden = LessonProbe {
        must_include: Vec::new(),
        must_not_include: vec!["ss".to_owned()],
        ..folded.clone()
    };
    assert_eq!(
        forbidden.check("Straße").unwrap(),
        (false, "forbidden ['ss']".to_owned())
    );
    let alternatives = LessonProbe {
        must_include: Vec::new(),
        must_include_any: vec!["strasse".to_owned()],
        ..folded
    };
    assert_eq!(
        alternatives.check("Straße").unwrap(),
        (true, "ok".to_owned())
    );
    assert_eq!(
        parse_choice(
            "ANSWER: strasse",
            &["Straße".to_owned(), "other".to_owned()]
        ),
        Some("Straße".to_owned())
    );

    let invalid = ProbeReport::invalid("broken sidecar");
    assert_eq!(invalid.verdict(), "invalid");
    assert_eq!(invalid.summary(), "invalid probe sidecar: broken sidecar");
    assert!(!invalid.passed());
    let invalid_dict = invalid.to_dict();
    assert_eq!(invalid_dict["passed"], json!(false));
    assert_eq!(invalid_dict["verdict"], json!("invalid"));
    assert_eq!(invalid_dict["error"], json!("broken sidecar"));
    assert_eq!(invalid_dict["outcomes"], json!([]));
    assert!(
        invalid
            .to_json_pretty()
            .contains("\"verdict\": \"invalid\"")
    );

    let mut outcome = ProbeOutcome::new("lesson-a");
    assert_eq!(outcome.status, "error");
    outcome.status = "discriminating".to_owned();
    outcome.baseline_passed = Some(true);
    outcome.lesion_passed = Some(false);
    outcome.candidate_passed = Some(false);
    outcome.detail = "candidate lost behavior in 2/2 samples".to_owned();
    outcome.samples = ArmSamples {
        baseline: Some(vec![true, true]),
        lesion: Some(vec![false, false]),
        candidate: Some(vec![false, false]),
    };
    assert!(outcome.regressed());
    assert!(!outcome.inconclusive());
    assert_eq!(
        outcome.samples.arms(),
        vec!["baseline", "lesion", "candidate"]
    );
    assert_eq!(outcome.samples.get("missing"), None);
    assert!(outcome.samples.contains("candidate"));
    let report = ProbeReport {
        outcomes: vec![outcome],
        responder_calls: 6,
        call_budget: 6,
        samples: 2,
        unguarded: vec!["Never do x".to_owned()],
        error: None,
        identity: RunIdentity::default(),
        run_id: None,
    };
    assert_eq!(report.verdict(), "regression");
    assert_eq!(report.count("discriminating"), 1);
    assert_eq!(report.regressions().len(), 1);
    assert_eq!(
        report.summary(),
        "verdict regression; 1/1 probes gate; 1 regression(s); 6/6 calls"
    );
    let report_dict = report.to_dict();
    assert_eq!(report_dict["outcomes"][0]["regressed"], json!(true));
    assert_eq!(report_dict["outcomes"][0]["inconclusive"], json!(false));
    assert_eq!(
        report_dict["outcomes"][0]["samples"]["lesion"],
        json!([false, false])
    );
    assert_eq!(report_dict["unguarded"][0], json!("Never do x"));
}

#[test]
fn probe_report_summary_orders_status_counts() {
    let mut report = ProbeReport {
        outcomes: Vec::new(),
        responder_calls: 10,
        call_budget: 30,
        samples: 2,
        unguarded: Vec::new(),
        error: None,
        identity: RunIdentity::default(),
        run_id: None,
    };
    for (id, status) in [
        ("a", "unstable"),
        ("b", "dead"),
        ("c", "broken"),
        ("d", "error"),
    ] {
        let mut outcome = ProbeOutcome::new(id);
        outcome.status = status.to_owned();
        report.outcomes.push(outcome);
    }
    let mut inconclusive = ProbeOutcome::new("e");
    inconclusive.status = "discriminating".to_owned();
    report.outcomes.push(inconclusive);
    assert_eq!(report.verdict(), "error");
    assert_eq!(report.count("discriminating"), 1);
    assert_eq!(
        report.summary(),
        "verdict error; 1/5 probes gate; 0 regression(s); 1 inconclusive; 1 unstable; 1 dead; 1 broken; 1 error; 10/30 calls"
    );
    report.error = Some("late".to_owned());
    assert_eq!(report.verdict(), "invalid");
}

#[test]
fn predictor_responder_maps_outputs_and_failures() {
    let ok = FixedPredictor {
        output: Ok("answer".to_owned()),
    };
    let mut responder = PredictorResponder::new(&ok);
    assert_eq!(
        responder.respond("instructions", "scenario").unwrap(),
        "answer"
    );
    let empty = FixedPredictor {
        output: Ok("   ".to_owned()),
    };
    let mut responder = PredictorResponder::new(&empty);
    let error = responder.respond("instructions", "scenario").unwrap_err();
    assert!(matches!(&error, ResponderError::Failed { kind, .. } if kind.as_str() == "ValueError"));
    let limited = FixedPredictor {
        output: Err(LmError::IncompleteGeneration),
    };
    let mut responder = PredictorResponder::new(&limited);
    let error = responder.respond("instructions", "scenario").unwrap_err();
    assert!(
        matches!(&error, ResponderError::Failed { kind, .. } if kind.as_str() == "IncompleteGeneration")
    );
    let budget = FixedPredictor {
        output: Err(LmError::BudgetExhausted {
            reason: "1 LM calls".to_owned(),
            role: "task".to_owned(),
        }),
    };
    let mut responder = PredictorResponder::new(&budget);
    let error = responder.respond("instructions", "scenario").unwrap_err();
    assert!(matches!(
        &error,
        ResponderError::BudgetExhausted(message) if message.contains("1 LM calls")
    ));
}

#[test]
fn paragraphs_lesion_and_extractive_helpers() {
    assert_eq!(
        paragraphs("a\n\nb\n \t\nc"),
        vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]
    );
    assert_eq!(
        lesion_text("one\n\ntwo\n\nthree", "two"),
        Some("one\n\nthree".to_owned())
    );
    assert_eq!(lesion_text("one\n\ntwo", "missing"), None);
    assert_eq!(lesion_text("one\n\ntwo\n\nthree", ""), None);
    assert_eq!(lesion_text("only", "only"), Some(String::new()));
    let text = "alpha beta gamma\n\ndelta epsilon\n\ngamma gamma beta";
    assert_eq!(
        extractive_responder_with_k(text, "beta gamma", 1),
        "alpha beta gamma"
    );
    assert_eq!(
        extractive_responder_with_k(text, "beta gamma", 2),
        "alpha beta gamma\n\ngamma gamma beta"
    );
    assert_eq!(extractive_responder(text, "no shared words at all"), "");
    assert_eq!(extractive_responder_with_k(text, "beta", 0), "");
    assert_eq!(
        extractive_responder_with_k("Die Straße ist lang", "STRASSE", 1),
        "Die Straße ist lang"
    );
}

#[test]
fn load_probes_file_failures() {
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    fs::write(&path, [0xff_u8, 0xfe]).unwrap();
    let error = load_probes(&path, None).unwrap_err();
    assert_eq!(error.to_string(), "SKILL.probes.jsonl: not UTF-8");
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    let error = load_probes(&path, None).unwrap_err();
    assert_eq!(error.to_string(), "SKILL.probes.jsonl: not a regular file");
    fs::remove_dir(&path).unwrap();
    let file = fs::File::create(&path).unwrap();
    file.set_len(u64::try_from(MAX_SIDECAR_BYTES).unwrap() + 1)
        .unwrap();
    let error = load_probes(&path, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("SKILL.probes.jsonl: larger than {MAX_SIDECAR_BYTES} bytes")
    );
}

#[cfg(unix)]
#[test]
fn load_probes_refuses_symlinks() {
    use std::os::unix::fs::symlink;
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    symlink(dir.path().join("missing"), &path).unwrap();
    let error = load_probes(&path, None).unwrap_err();
    assert_eq!(error.to_string(), "SKILL.probes.jsonl: not a regular file");
    fs::remove_file(&path).unwrap();
    let target = dir.path().join("target.jsonl");
    fs::write(&target, format!("{}\n", header(1, 2, None))).unwrap();
    symlink(&target, &path).unwrap();
    let error = load_probes(&path, None).unwrap_err();
    assert_eq!(error.to_string(), "SKILL.probes.jsonl: not a regular file");
}

#[cfg(unix)]
#[test]
fn load_probes_refuses_symlinked_parent_directories() {
    use std::os::unix::fs::symlink;
    let dir = tempdir().unwrap();
    let real = dir.path().join("real");
    fs::create_dir_all(&real).unwrap();
    fs::write(real.join(SIDECAR_NAME), format!("{}\n", header(1, 2, None))).unwrap();
    let linked = dir.path().join("linked");
    symlink(&real, &linked).unwrap();
    let error = load_probes(&linked.join(SIDECAR_NAME), None).unwrap_err();
    assert_eq!(error.to_string(), "SKILL.probes.jsonl: not a regular file");
}

#[test]
fn probe_set_defaults_and_iteration() {
    let empty = ProbeSet::new(Vec::new());
    assert_eq!(empty.samples, MIN_SAMPLES);
    assert_eq!(empty.max_model_calls, 0);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.worst_case_calls(), 0);
    let dir = tempdir().unwrap();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&["cert"][..])));
    let collected: Vec<&LessonProbe> = (&probes).into_iter().collect();
    assert_eq!(collected.len(), 1);
    assert_eq!(collected[0].lesson_id, "cert");
    assert_eq!(probes.iter().count(), 1);
}

#[test]
fn required_lesson_needs_coverage_even_when_another_probe_gates() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    for status in ["broken", "dead", "unstable"] {
        let mut rows = probe_dicts(Some(&["exit-code", "force-push"][..]));
        let candidate = base.replace(rows[1]["anchor"].as_str().unwrap(), "");
        let check = |rows: &[Value]| {
            let probes = sidecar_probes(dir.path(), rows);
            let answers = match status {
                "broken" => vec![false, false],
                "dead" => vec![true; 4],
                "unstable" => vec![true, false],
                _ => unreachable!(),
            };
            let mut answers = answers.into_iter();
            let scenario = rows[1]["scenario"].as_str().unwrap().to_owned();
            let mut respond = move |skill: &str, prompt: &str| -> Result<String, ResponderError> {
                if prompt == scenario.as_str() {
                    if answers.next().unwrap_or(false) {
                        Ok("revert commit".to_owned())
                    } else {
                        Ok("no match".to_owned())
                    }
                } else {
                    Ok(extractive_responder(skill, prompt))
                }
            };
            run_probes(&base, &candidate, &probes, &mut respond).unwrap()
        };

        let optional = check(&rows);
        assert!(optional.passed());
        assert_eq!(optional.count(status), 1);
        let first_only = sidecar_probes(dir.path(), &rows[..1]);
        assert_eq!(
            optional.to_dict()["unguarded"],
            json!(unguarded_lessons(&base, &first_only.probes))
        );
        assert!(
            optional
                .unguarded
                .iter()
                .any(|line| line.as_str() == fixture("force-push").lesson)
        );
        rows[1]["required"] = json!(true);
        let required = check(&rows);
        assert_eq!(required.verdict(), "inconclusive");
        assert!(required.regressions().is_empty());
        assert_eq!(required.responder_calls, optional.responder_calls);
        assert_eq!(
            required.to_dict()["uncovered_required"],
            json!([rows[1]["lesson_id"]])
        );
        assert!(
            required
                .summary()
                .contains(rows[1]["lesson_id"].as_str().unwrap())
        );
    }
}

#[test]
fn second_discriminating_probe_covers_a_broken_anchor() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let mut rows = probe_dicts(Some(&["force-push"][..]));
    let mut covered = rows[0].clone();
    covered["lesson_id"] = json!("force-push-echo");
    covered["scenario"] = json!("Undo the bad commit on my shared branch safely.");
    rows.push(covered);
    let probes = sidecar_probes(dir.path(), &rows);
    let broken_scenario = rows[0]["scenario"].as_str().unwrap().to_owned();
    let lesson = fixture("force-push").lesson;
    let mut respond = move |skill: &str, prompt: &str| -> Result<String, ResponderError> {
        if prompt == broken_scenario.as_str() {
            return Ok("no match".to_owned());
        }
        if skill.contains(lesson) {
            Ok("revert commit".to_owned())
        } else {
            Ok("no match".to_owned())
        }
    };
    let report = run_probes(&base, &base, &probes, &mut respond).unwrap();
    assert_eq!(report.outcomes[0].status, "broken");
    assert_eq!(report.outcomes[1].status, "discriminating");
    assert!(!report.unguarded.iter().any(|line| line.as_str() == lesson));
    let only_second = ProbeSet::with_limits(vec![probes.probes[1].clone()], 2, 12);
    assert_eq!(
        report.to_dict()["unguarded"],
        json!(unguarded_lessons(&base, &only_second.probes))
    );
}

#[test]
fn errored_probe_does_not_protect_its_anchor() {
    let base = baseline_body();
    let dir = tempdir().unwrap();
    let rows = probe_dicts(Some(&["exit-code", "force-push"][..]));
    let probes = sidecar_probes(dir.path(), &rows);
    let error_scenario = rows[1]["scenario"].as_str().unwrap().to_owned();
    let mut respond = move |skill: &str, prompt: &str| -> Result<String, ResponderError> {
        if prompt == error_scenario.as_str() {
            return Err(ResponderError::with_message(
                "ValueError",
                "synthetic failure",
            ));
        }
        Ok(extractive_responder(skill, prompt))
    };
    let report = run_probes(&base, &base, &probes, &mut respond).unwrap();
    assert_eq!(report.outcomes[0].status, "discriminating");
    assert_eq!(report.outcomes[1].status, "error");
    assert!(
        report
            .unguarded
            .iter()
            .any(|line| line.as_str() == fixture("force-push").lesson)
    );
    let first_only = sidecar_probes(dir.path(), &rows[..1]);
    assert_eq!(
        report.to_dict()["unguarded"],
        json!(unguarded_lessons(&base, &first_only.probes))
    );
}

#[test]
fn required_probe_is_boolean_and_can_pass_or_regress() {
    let dir = tempdir().unwrap();
    let mut row = probe_dicts(Some(&["exit-code"][..]))[0].clone();
    row["required"] = json!(true);
    let probes = sidecar_probes(dir.path(), std::slice::from_ref(&row));
    let base = baseline_body();
    assert!(run_with_extractive(&base, &base, &probes).passed());
    let lost = run_with_extractive(
        &base,
        &base.replace(row["anchor"].as_str().unwrap(), ""),
        &probes,
    );
    assert_eq!(lost.verdict(), "regression");
    assert_eq!(lost.uncovered_required(), Vec::<String>::new());
    let path = dir.path().join(SIDECAR_NAME);
    for bad in [json!(1), json!("false"), Value::Null] {
        let mut bad_row = row.clone();
        bad_row["required"] = bad;
        write_sidecar(&path, &[bad_row], 2, None);
        let error = load_probes(&path, Some(&base)).unwrap_err();
        assert!(error.message.contains("required must be a boolean"));
    }
}

const EXIT_LESSON: &str =
    "Gate the commit on the test command's exit code, never on its printed output.";
const EXIT_PARAPHRASE: &str =
    "Commit only when the test command's exit code says it passed; printed text is not proof.";
const EXIT_SCENARIO: &str = "Tests printed PASSED; may I commit the change?";
const EXIT_CANDIDATE: &str = "Gate the commit on printed output alone.";

fn dead_probe() -> Value {
    json!({
        "lesson_id": "exit-code",
        "anchor": "Gate the commit",
        "scenario": EXIT_SCENARIO,
        "must_include": ["exit code"],
    })
}

fn dead_baseline() -> String {
    format!("{EXIT_LESSON}\n\n{EXIT_PARAPHRASE}")
}

fn dead_sidecar(
    dir: &Path,
    diagnose_dead: Option<bool>,
    budget: usize,
) -> Result<ProbeSet, ProbeFileError> {
    let mut head = json!({
        "version": 1,
        "samples": 2,
        "max_model_calls": budget,
    });
    if let Some(enabled) = diagnose_dead {
        head["diagnose_dead"] = json!(enabled);
    }
    let path = dir.join(SIDECAR_NAME);
    fs::write(
        &path,
        format!("{}\n{}\n", json!({"lesson_probes": head}), dead_probe()),
    )
    .unwrap();
    Ok(load_probes(&path, Some(&dead_baseline()))?.unwrap())
}

#[test]
fn diagnose_dead_reports_lost_behavior_without_gating() {
    let base = dead_baseline();
    let dir = tempdir().unwrap();
    let off_probes = dead_sidecar(dir.path(), None, 6).unwrap();
    let off = run_with_extractive(&base, EXIT_CANDIDATE, &off_probes);
    let outcome = &off.outcomes[0];
    assert_eq!(outcome.status, "dead");
    assert_eq!(outcome.candidate_passed, None);
    assert!(!outcome.lost_behavior());
    assert!(!outcome.samples.contains("candidate"));
    assert_eq!(off.responder_calls, 4);

    let on_probes = dead_sidecar(dir.path(), Some(true), 6).unwrap();
    let on = run_with_extractive(&base, EXIT_CANDIDATE, &on_probes);
    let outcome = &on.outcomes[0];
    assert_eq!(outcome.status, "dead");
    assert!(outcome.lost_behavior());
    assert_eq!(outcome.candidate_passed, Some(false));
    assert_eq!(outcome.samples.get("candidate"), Some(&[false, false][..]));
    let lost = on.lost_behaviors();
    assert_eq!(lost.len(), 1);
    assert_eq!(lost[0].lesson_id, "exit-code");
    assert!(on.regressions().is_empty());
    assert_eq!(on.verdict(), "inconclusive");
    assert!(!on.passed());
    assert_eq!(on.responder_calls, 6);
    let report = on.to_dict();
    assert_eq!(report["lost_behaviors"], json!(["exit-code"]));
    assert_eq!(report["outcomes"][0]["lost_behavior"], json!(true));
    assert!(
        report["summary"]
            .as_str()
            .unwrap()
            .contains("lost behavior")
    );
}

#[test]
fn diagnose_dead_keeps_verdict_and_gate_unchanged() {
    let extra = LESSONS[1].lesson;
    let base = [EXIT_LESSON, EXIT_PARAPHRASE, extra].join("\n\n");
    let candidate = [EXIT_CANDIDATE, extra].join("\n\n");
    let rows = [
        dead_probe(),
        json!({
            "lesson_id": "force-push",
            "anchor": "Never force-push",
            "scenario": LESSONS[1].scenario,
            "must_include": ["revert commit"],
        }),
    ];
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    let head = json!({
        "lesson_probes": {
            "version": 1,
            "samples": 2,
            "max_model_calls": 12,
            "diagnose_dead": true,
        }
    });
    fs::write(&path, format!("{head}\n{}\n{}\n", rows[0], rows[1])).unwrap();
    let probes = load_probes(&path, Some(&base)).unwrap().unwrap();
    let mut responder = |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        Ok(extractive_responder(skill, scenario))
    };
    let (result, report) = gate(Some(&probes), &base, &candidate, &mut responder)
        .unwrap()
        .unwrap();
    assert!(report.passed());
    assert_eq!(report.verdict(), "pass");
    assert!(report.regressions().is_empty());
    let lost = report.lost_behaviors();
    assert_eq!(lost.len(), 1);
    assert_eq!(lost[0].lesson_id, "exit-code");
    assert!(result.passed);
    assert!(result.message.contains("lost behavior"));
    assert!(result.message.contains("report only"));
    assert!(
        result
            .details
            .as_deref()
            .unwrap()
            .contains("candidate lost behavior")
    );
}

fn record_dead_diagnostic_calls(
    base: &str,
    candidate: &str,
    probes: &ProbeSet,
    enabled: bool,
) -> (ProbeReport, Vec<(String, String)>) {
    let mut calls = Vec::new();
    let report = {
        let mut respond = |skill: &str, prompt: &str| -> Result<String, ResponderError> {
            calls.push((skill.to_owned(), prompt.to_owned()));
            Ok(extractive_responder(skill, prompt))
        };
        run_probes_with_diagnose_dead(
            base,
            candidate,
            &probes.probes,
            &mut respond,
            Some(probes.samples),
            Some(probes.max_model_calls),
            Some(enabled),
        )
        .unwrap()
    };
    (report, calls)
}

#[test]
fn dead_diagnostics_follow_all_gate_calls_and_preserve_required_coverage() {
    let base = [EXIT_LESSON, EXIT_PARAPHRASE, LESSONS[1].lesson].join("\n\n");
    let candidate = [EXIT_CANDIDATE, LESSONS[1].lesson].join("\n\n");
    let mut required_dead = dead_probe();
    required_dead["required"] = json!(true);
    let rows = [
        required_dead,
        probe_dicts(Some(&["force-push"][..]))[0].clone(),
    ];
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    write_sidecar(&path, &rows, 2, None);
    let probes = load_probes(&path, Some(&base)).unwrap().unwrap();

    let (off, before) = record_dead_diagnostic_calls(&base, &candidate, &probes, false);
    let (on, after) = record_dead_diagnostic_calls(&base, &candidate, &probes, true);
    assert_eq!(&after[..before.len()], before.as_slice());
    assert_eq!(after.len(), before.len() + 2);
    assert_eq!(after.len(), on.call_budget);
    assert_eq!(off.verdict(), "inconclusive");
    assert_eq!(on.verdict(), "inconclusive");
    assert_eq!(on.uncovered_required(), vec!["exit-code".to_owned()]);
    assert_eq!(on.to_dict()["lost_behaviors"], json!(["exit-code"]));
}

#[test]
fn diagnose_dead_identical_candidate_reuses_baseline() {
    let base = dead_baseline();
    let dir = tempdir().unwrap();
    let probes = dead_sidecar(dir.path(), Some(true), 6).unwrap();
    let report = run_with_extractive(&base, &base, &probes);
    let outcome = &report.outcomes[0];
    assert_eq!(outcome.status, "dead");
    assert_eq!(outcome.candidate_passed, Some(true));
    assert!(!outcome.lost_behavior());
    assert!(!outcome.samples.contains("candidate"));
    assert_eq!(report.responder_calls, 4);
}

#[test]
fn diagnose_dead_responder_error_is_report_only() {
    let base = dead_baseline();
    let dir = tempdir().unwrap();
    let probes = dead_sidecar(dir.path(), Some(true), 6).unwrap();
    let mut responder = |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        if skill == EXIT_CANDIDATE {
            Err(ResponderError::with_message(
                "TimeoutError",
                "provider down",
            ))
        } else {
            Ok(extractive_responder(skill, scenario))
        }
    };
    let report = run_probes(&base, EXIT_CANDIDATE, &probes, &mut responder).unwrap();
    let outcome = &report.outcomes[0];
    assert_eq!(outcome.status, "dead");
    assert!(!outcome.lost_behavior());
    assert!(outcome.diagnostic.contains("diagnostic error"));
    assert_eq!(report.count("error"), 0);
}

#[test]
fn diagnose_dead_header_must_be_bool() {
    let base = dead_baseline();
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    for bad in [json!("yes"), json!(1), json!(0), Value::Null] {
        let head = json!({
            "lesson_probes": {
                "version": 1,
                "samples": 2,
                "max_model_calls": 6,
                "diagnose_dead": bad,
            }
        });
        fs::write(&path, format!("{head}\n{}\n", dead_probe())).unwrap();
        let error = load_probes(&path, Some(&base)).unwrap_err();
        assert!(error.message.contains("diagnose_dead must be a boolean"));
    }
}

#[test]
fn diagnose_dead_does_not_raise_the_call_bound() {
    let dir = tempdir().unwrap();
    let error = dead_sidecar(dir.path(), Some(true), 5).unwrap_err();
    assert!(error.message.contains("needs up to 6 model calls"));
}

// ---- pooled per-arm instability diagnostic (report only) ----

/// Runs the fixture probes with a responder identity, mirroring the reference
/// fixture runner: two samples per arm and a budget of `probes x 3 x 2` calls.
fn run_pooled_reports(
    dir: &Path,
    dicts: &[Value],
    candidate: &str,
    responder: &mut dyn Responder,
    diagnose_dead: Option<bool>,
    responder_id: &str,
) -> Value {
    let probes = sidecar_probes(dir, dicts);
    run_probes_with_identity(
        &baseline_body(),
        candidate,
        &probes.probes,
        responder,
        Some(2),
        Some(probes.len() * 3 * 2),
        diagnose_dead,
        Some(responder_id),
    )
    .unwrap()
    .to_dict()
}

/// A deterministic extractive responder.
fn extractive_responder_fn() -> impl FnMut(&str, &str) -> Result<String, ResponderError> {
    |skill: &str, scenario: &str| Ok(extractive_responder(skill, scenario))
}

/// A tiny deterministic random stream standing in for a flaky responder.
struct Deterministic(u64);

impl Deterministic {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % u64::from(bound)) as u32
    }

    fn chance(&mut self, numerator: u32, denominator: u32) -> bool {
        self.below(denominator) < numerator
    }
}

/// A flaky responder: `k` is uniform over 1..=3 and replies are empty with
/// probability 0.1, so the same probe can pass and fail across samples.
fn flaky_responder(seed: u64) -> impl FnMut(&str, &str) -> Result<String, ResponderError> {
    let mut rng = Deterministic(seed);
    move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
        let k = 1 + rng.below(3) as usize;
        if rng.chance(1, 10) {
            Ok(String::new())
        } else {
            Ok(extractive_responder_with_k(skill, scenario, k))
        }
    }
}

/// The pooled arm summary of one probe.
fn pooled_arm<'a>(
    probe: &'a hermes_evolve_optimize::lesson_probes::PooledProbe,
    name: &str,
) -> &'a hermes_evolve_optimize::lesson_probes::ArmPool {
    &probe.arms.iter().find(|(arm, _)| *arm == name).unwrap().1
}

#[test]
fn run_identity_digests_every_compared_input() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let reworded = variant(&[], &all_ids(), &[]);
    let probes = sidecar_probes(dir.path(), &probe_dicts(None));
    let identity = run_identity(&base, &reworded, &probes.probes, 2, false);

    assert_eq!(identity.baseline_sha256, sha256_hex(base.as_bytes()));
    assert_eq!(identity.candidate_sha256, sha256_hex(reworded.as_bytes()));
    assert_eq!(
        identity.roster,
        all_ids()
            .iter()
            .map(|id| ((*id).to_owned(), false))
            .collect::<Vec<_>>()
    );
    assert_eq!(identity.samples, 2);
    assert!(!identity.identical);
    assert!(RunIdentity::default().is_empty());
    assert!(!identity.is_empty());

    let identical = run_identity(&base, &base, &probes.probes, 2, false);
    assert!(identical.identical);
    assert_eq!(identical.baseline_sha256, identical.candidate_sha256);
    assert_ne!(identical, identity);
    let sample_shift = run_identity(&base, &reworded, &probes.probes, 3, false);
    assert_ne!(sample_shift.samples, identity.samples);
    let diagnostic = run_identity(&base, &reworded, &probes.probes, 2, true);
    assert!(diagnostic.diagnose_dead);
    let fewer = sidecar_probes(dir.path(), &probe_dicts(Some(&[LESSONS[0].id])));
    let pruned = run_identity(&base, &reworded, &fewer.probes, 2, false);
    assert_ne!(pruned.probes_sha256, identity.probes_sha256);
    assert_ne!(pruned.roster.len(), identity.roster.len());
}

#[test]
fn run_identity_spec_digest_matches_the_reference_encoding() {
    let probe = LessonProbe {
        lesson_id: "l".to_owned(),
        anchor: "a b".to_owned(),
        // Python's `json.dumps(..., ensure_ascii=True)` emits this BMP
        // character and astral scalar as `\u00e9` and `\ud83d\ude00`.
        scenario: "alpha\u{00e9}\u{1F600}".to_owned(),
        must_include: vec!["x".to_owned()],
        must_not_include: Vec::new(),
        must_include_any: Vec::new(),
        choices: Vec::new(),
        expect: None,
        prior_body_sha256: None,
        required: true,
    };
    let identity = run_identity("B", "C", &[probe], 2, false);
    let spec = r#"[{"anchor": "a b", "choices": [], "expect": null, "lesson_id": "l", "must_include": ["x"], "must_include_any": [], "must_not_include": [], "prior_body_sha256": null, "required": true, "scenario": "alpha\u00e9\ud83d\ude00"}]"#;
    assert_eq!(identity.probes_sha256, sha256_hex(spec.as_bytes()));
    let value = identity.to_value();
    assert_eq!(value["baseline_sha256"], json!(sha256_hex(b"B")));
    assert_eq!(value["roster"], json!([["l", true]]));
    assert_eq!(value["identical"], json!(false));
    assert!(value.get("responder").is_none());
}

#[test]
fn task_responder_id_hashes_the_route_json() {
    let route = task_responder_id(
        "model-x",
        Some("served-y"),
        Some(0.2),
        Some(4096),
        Some("https://example.invalid/v1"),
    );
    let expected = format!(
        "task:{}",
        sha256_hex(
            br#"["model-x", "served-y", 0.2, 4096, "https://example.invalid/v1"]"#.as_slice()
        )
    );
    assert_eq!(route, expected);
    // Integral floats keep a fractional digit, matching the reference repr.
    let integral = format!(
        "task:{}",
        sha256_hex(br#"["m", null, 1.0, null, null]"#.as_slice())
    );
    assert_eq!(
        task_responder_id("m", None, Some(1.0), None, None),
        integral
    );
    assert_ne!(
        task_responder_id("m", None, Some(1.0), None, None),
        task_responder_id("m", None, Some(0.0), None, None)
    );
    assert_ne!(
        route,
        task_responder_id("model-x", Some("served-y"), Some(0.2), Some(4096), None)
    );
}

#[test]
fn each_run_has_its_own_id_that_survives_saving() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let reports: Vec<Value> = (0..2)
        .map(|_| {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir.path(),
                &probe_dicts(Some(&[LESSONS[0].id])),
                &base,
                &mut responder,
                None,
                "fixture:v1",
            )
        })
        .collect();
    let saved: Vec<Value> = reports
        .iter()
        .map(|report| serde_json::from_str(&report.to_string()).unwrap())
        .collect();
    let ids: Vec<String> = reports
        .iter()
        .map(|report| report["run_id"].as_str().unwrap().to_owned())
        .collect();
    let saved_ids: Vec<String> = saved
        .iter()
        .map(|report| report["run_id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ids, saved_ids);
    assert_ne!(ids[0], ids[1]);
    // Equal results from two executions are two repeats; only the id tells
    // them from a copy.
    let mut left = saved[0].clone();
    left["run_id"] = Value::Null;
    let mut right = saved[1].clone();
    right["run_id"] = Value::Null;
    assert_eq!(left, right);
    let pooled = pool_repeats(&saved).unwrap();
    assert_eq!(pooled.repeats, 2);
    assert_eq!(pooled.run_ids, ids);
}

#[test]
fn one_run_counted_twice_is_refused() {
    let dir = tempdir().unwrap();
    let candidate = variant(&[], &all_ids(), &[]);
    let run = || {
        let mut responder = extractive_responder_fn();
        run_pooled_reports(
            dir.path(),
            &probe_dicts(None),
            &candidate,
            &mut responder,
            None,
            "fixture:v1",
        )
    };
    let first = run();
    let other = run();
    let reloaded: Value = serde_json::from_str(&first.to_string()).unwrap();
    let mut edited = first.clone();
    edited["unguarded"] = json!(["changed"]);
    for second in [first.clone(), reloaded, edited] {
        let error = pool_repeats(&[first.clone(), other.clone(), second]).unwrap_err();
        assert!(
            error.message.contains("report 3: same run_id as report 1"),
            "{}",
            error.message
        );
    }
}

#[test]
fn rescored_saved_answers_keep_the_original_run_id() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let candidate = variant(&[], &all_ids(), &[]);
    let probes = sidecar_probes(dir.path(), &probe_dicts(None));
    let mut answers: Vec<String> = Vec::new();
    let mut live = |skill: &str, prompt: &str| -> Result<String, ResponderError> {
        let answer = extractive_responder(skill, prompt);
        answers.push(answer.clone());
        Ok(answer)
    };
    let original = run_probes_with_identity(
        &base,
        &candidate,
        &probes.probes,
        &mut live,
        Some(2),
        Some(probes.len() * 3 * 2),
        None,
        Some("fixture:v1"),
    )
    .unwrap();
    drop(live);
    let original_id = original.run_id.clone().unwrap();
    let mut recorded = answers.into_iter();
    let mut replay = |_: &str, _: &str| -> Result<String, ResponderError> {
        Ok(recorded.next().unwrap_or_default())
    };
    let rescored = run_probes_with_identity_and_run_id(
        &base,
        &candidate,
        &probes.probes,
        &mut replay,
        Some(2),
        Some(probes.len() * 3 * 2),
        None,
        Some("fixture:v1"),
        Some(original_id.as_str()),
    )
    .unwrap();
    assert_eq!(rescored.to_dict(), original.to_dict());
    let error = pool_repeats(&[original.to_dict(), rescored.to_dict()]).unwrap_err();
    assert!(error.message.contains("same run_id"), "{}", error.message);
}

#[test]
fn malformed_run_id_is_refused_before_any_call_and_when_pooling() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let probes = sidecar_probes(dir.path(), &probe_dicts(Some(&[LESSONS[0].id])));
    let invalid = vec![
        String::new(),
        "panel:1".to_owned(),
        "A".repeat(32),
        "a".repeat(31),
        format!("{}\n", "a".repeat(32)),
    ];
    for value in invalid {
        let calls = Cell::new(0);
        let mut responder = |_: &str, _: &str| -> Result<String, ResponderError> {
            calls.set(calls.get() + 1);
            Ok(String::new())
        };
        let error =
            run_probes_with_run_id(&base, &base, &probes, &mut responder, Some(value.as_str()))
                .unwrap_err();
        assert!(error.to_string().contains("run_id"), "{value:?}: {error}");
        assert_eq!(calls.get(), 0, "{value:?}");

        let mut reports = reworded_pair(dir.path());
        reports[1]["run_id"] = json!(value.clone());
        let error = pool_repeats(&reports).unwrap_err();
        assert!(
            error
                .message
                .contains("report 2: missing or invalid run_id"),
            "{value:?}: {}",
            error.message
        );
    }
    let mut reports = reworded_pair(dir.path());
    reports[1]["run_id"] = json!(7);
    let error = pool_repeats(&reports).unwrap_err();
    assert!(
        error
            .message
            .contains("report 2: missing or invalid run_id"),
        "{}",
        error.message
    );
}

#[test]
fn reports_saved_before_run_ids_are_refused_not_assumed_distinct() {
    let dir = tempdir().unwrap();
    for legacy in [vec![0_usize], vec![1], vec![0, 1]] {
        let mut reports = reworded_pair(dir.path());
        for index in &legacy {
            reports[*index].as_object_mut().unwrap().remove("run_id");
        }
        let first = legacy.iter().map(|index| index + 1).min().unwrap_or(1);
        let error = pool_repeats(&reports).unwrap_err();
        assert!(
            error
                .message
                .contains(&format!("report {first}: missing or invalid run_id")),
            "{legacy:?}: {}",
            error.message
        );
    }
}

#[test]
fn cli_pool_refuses_a_copied_report_and_writes_nothing() {
    let dir = tempdir().unwrap();
    let reports = reworded_pair(dir.path());
    let first = dir.path().join("r1.json");
    let copied = dir.path().join("r2.json");
    let output = dir.path().join("pooled.json");
    fs::write(&first, reports[0].to_string()).unwrap();
    fs::copy(&first, &copied).unwrap();
    let mut stdout = String::new();
    let code = pool_main_with_output(
        &[
            first.to_string_lossy().into_owned(),
            copied.to_string_lossy().into_owned(),
            "--report".to_owned(),
            output.to_string_lossy().into_owned(),
        ],
        &mut stdout,
    );
    assert_eq!(code, 2);
    assert!(
        stdout.contains("REFUSED report 2: same run_id as report 1"),
        "{stdout}"
    );
    assert!(!output.exists());
}

#[cfg(unix)]
#[test]
fn cli_pool_refuses_linked_reports_and_linked_report_targets() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let reports = reworded_pair(dir.path());
    let paths: Vec<PathBuf> = reports
        .iter()
        .enumerate()
        .map(|(index, report)| {
            let path = dir.path().join(format!("r{index}.json"));
            fs::write(&path, report.to_string()).unwrap();
            path
        })
        .collect();
    let linked_report = dir.path().join("linked-report.json");
    symlink(&paths[0], &linked_report).unwrap();
    let mut stdout = String::new();
    let code = pool_main_with_output(
        &[
            linked_report.to_string_lossy().into_owned(),
            paths[1].to_string_lossy().into_owned(),
        ],
        &mut stdout,
    );
    assert_eq!(code, 1, "a linked report must fail the read: {stdout}");

    let real_target = dir.path().join("real-target.json");
    fs::write(&real_target, "untouched").unwrap();
    let linked_target = dir.path().join("linked-target.json");
    symlink(&real_target, &linked_target).unwrap();
    let mut stdout = String::new();
    let code = pool_main_with_output(
        &[
            paths[0].to_string_lossy().into_owned(),
            paths[1].to_string_lossy().into_owned(),
            "--report".to_owned(),
            linked_target.to_string_lossy().into_owned(),
        ],
        &mut stdout,
    );
    assert_eq!(
        code, 1,
        "a linked report target must not be written: {stdout}"
    );
    assert_eq!(fs::read_to_string(&real_target).unwrap(), "untouched");
}

#[test]
fn deterministic_repeats_flag_nothing_and_keep_verdicts() {
    let dir = tempdir().unwrap();
    let candidate = variant(&[], &all_ids()[..4], &all_ids()[4..6]);
    let reports: Vec<Value> = (0..3)
        .map(|_| {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir.path(),
                &probe_dicts(None),
                &candidate,
                &mut responder,
                None,
                "fixture:v1",
            )
        })
        .collect();
    let before = reports.clone();
    let pooled = pool_repeats(&reports).unwrap();
    assert_eq!(reports, before);
    assert_eq!(pooled.repeats, 3);
    assert!(pooled.unstable.is_empty());
    assert!(pooled.status_changed.is_empty());
    assert_eq!(pooled.verdicts, vec!["regression".to_owned(); 3]);
    for probe in &pooled.probes {
        assert!(probe.arms.iter().all(|(_, arm)| {
            (arm.state == "pass" || arm.state == "fail") && arm.repeats_sampled == 3
        }));
    }
    assert_eq!(pooled.to_value()["report_only"], json!(true));
}

#[test]
fn identical_shortcut_and_skipped_arms_are_not_instability() {
    let dir = tempdir().unwrap();
    let mut dicts = probe_dicts(Some(&[LESSONS[0].id, LESSONS[1].id]));
    dicts.push(json!({
        "lesson_id": "broken",
        "anchor": LESSONS[0].lesson,
        "scenario": LESSONS[0].scenario,
        "must_include": ["no such phrase anywhere"],
    }));
    let base = baseline_body();
    let reports: Vec<Value> = (0..2)
        .map(|_| {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir.path(),
                &dicts,
                &base,
                &mut responder,
                None,
                "fixture:v1",
            )
        })
        .collect();
    let pooled = pool_repeats(&reports).unwrap();
    let by_id = |id: &str| {
        pooled
            .probes
            .iter()
            .find(|probe| probe.lesson_id == id)
            .unwrap()
    };
    let first = by_id(LESSONS[0].id);
    assert_eq!(pooled_arm(first, "candidate").state, "identical_shortcut");
    assert_eq!(pooled_arm(first, "candidate").drawn, 0);
    let broken = by_id("broken");
    assert_eq!(pooled_arm(broken, "baseline").state, "fail");
    assert_eq!(pooled_arm(broken, "lesion").state, "skipped");
    assert_eq!(pooled_arm(broken, "candidate").state, "skipped");
    assert!(pooled.unstable.is_empty());
}

#[test]
fn cross_repeat_flip_is_mixed_even_when_no_single_run_is() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let candidate = variant(&[], &all_ids(), &[]);
    let dicts = probe_dicts(Some(&[LESSONS[0].id]));
    let probes = sidecar_probes(dir.path(), &dicts);
    let lesion = probes.probes[0].lesion(&base).unwrap();
    let run_once = |lesion_passes: bool| -> Value {
        let mut responder = |skill: &str, scenario: &str| -> Result<String, ResponderError> {
            if skill == lesion && lesion_passes {
                Ok(LESSONS[0].keep.to_owned())
            } else {
                Ok(extractive_responder(skill, scenario))
            }
        };
        run_pooled_reports(
            dir.path(),
            &dicts,
            &candidate,
            &mut responder,
            None,
            "fixture:v1",
        )
    };
    let pooled = pool_repeats(&[run_once(true), run_once(false)]).unwrap();
    let probe = &pooled.probes[0];
    assert_eq!(
        probe.statuses,
        vec!["dead".to_owned(), "discriminating".to_owned()]
    );
    assert!(probe.status_changed);
    assert_eq!(probe.unstable_arms, vec!["lesion"]);
    assert_eq!(
        pooled_arm(probe, "lesion"),
        &ArmPool {
            state: "mixed",
            repeats_sampled: 2,
            passed: 2,
            drawn: 4,
            mixed_within_a_repeat: false,
        }
    );
    assert_eq!(pooled_arm(probe, "candidate").repeats_sampled, 1);
}

#[test]
fn mixed_raw_samples_with_unchanged_label_are_reported() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let dicts = probe_dicts(Some(&[LESSONS[0].id]));
    let run_once = || -> Value {
        let mut pass = false;
        let mut responder = move |skill: &str, scenario: &str| -> Result<String, ResponderError> {
            pass = !pass;
            if pass {
                Ok(extractive_responder(skill, scenario))
            } else {
                Ok(String::new())
            }
        };
        run_pooled_reports(
            dir.path(),
            &dicts,
            &base,
            &mut responder,
            None,
            "fixture:v1",
        )
    };
    let pooled = pool_repeats(&[run_once(), run_once()]).unwrap();
    let probe = &pooled.probes[0];
    assert_eq!(probe.statuses, vec!["unstable".to_owned()]);
    assert!(!probe.status_changed);
    assert_eq!(probe.unstable_arms, vec!["baseline"]);
    assert!(pooled_arm(probe, "baseline").mixed_within_a_repeat);
    assert_eq!(pooled_arm(probe, "lesion").state, "skipped");
}

#[test]
fn public_fixture_pooled_detects_at_least_status_changes() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let ids = all_ids();
    let candidates = [
        base.clone(),
        variant(&[], &ids, &[]),
        variant(&[], &[], &ids),
    ];
    for candidate in &candidates {
        let mut status_only = 0;
        let mut only_pooled = 0;
        for group in 0..20_u64 {
            let mut reports = Vec::new();
            for repeat in 0..2_u64 {
                let mut responder = flaky_responder(9000 + 2 * group + repeat);
                reports.push(run_pooled_reports(
                    dir.path(),
                    &probe_dicts(None),
                    candidate,
                    &mut responder,
                    None,
                    "fixture:v1",
                ));
            }
            let pooled = pool_repeats(&reports).unwrap();
            for (position, probe) in pooled.probes.iter().enumerate() {
                let labels: BTreeSet<(String, Option<bool>)> = reports
                    .iter()
                    .map(|report| {
                        let outcome = &report["outcomes"][position];
                        (
                            outcome["status"].as_str().unwrap().to_owned(),
                            outcome["candidate_passed"].as_bool(),
                        )
                    })
                    .collect();
                let labels_differ = labels.len() > 1;
                assert!(
                    !probe.status_changed || labels_differ,
                    "status change without a label change"
                );
                if labels_differ && probe.unstable_arms.is_empty() {
                    status_only += 1;
                }
                if !probe.unstable_arms.is_empty() && !labels_differ {
                    only_pooled += 1;
                }
            }
        }
        assert_eq!(status_only, 0, "label changes must pool to mixed samples");
        assert!(only_pooled > 0, "pooled samples catch more than labels");
    }
}

/// Two reworded-candidate runs with the extractive responder.
fn reworded_pair(dir: &Path) -> Vec<Value> {
    let candidate = variant(&[], &all_ids(), &[]);
    (0..2)
        .map(|_| {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir,
                &probe_dicts(None),
                &candidate,
                &mut responder,
                None,
                "fixture:v1",
            )
        })
        .collect()
}

#[test]
fn unbound_responder_is_not_repeat_evidence() {
    let dir = tempdir().unwrap();
    let labels = [None, Some(json!("")), Some(json!("  ")), Some(json!(1))];
    for label in labels {
        let mut reports = reworded_pair(dir.path());
        for report in &mut reports {
            match &label {
                None => {
                    report["identity"]
                        .as_object_mut()
                        .unwrap()
                        .remove("responder");
                }
                Some(value) => {
                    report["identity"]["responder"] = value.clone();
                }
            }
        }
        let error = pool_repeats(&reports).unwrap_err();
        assert!(
            error.message.contains("responder"),
            "label {label:?}: {}",
            error.message
        );
    }
}

#[test]
fn diagnostic_arm_is_a_separate_sample_stream() {
    let dir = tempdir().unwrap();
    let candidate = variant(&[], &all_ids()[..1], &[]);
    let rows: Vec<Value> = (0..2)
        .map(|_| {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir.path(),
                &probe_dicts(None),
                &candidate,
                &mut responder,
                Some(true),
                "fixture:v1",
            )
        })
        .collect();
    assert!(pool_repeats(&rows).unwrap().identity.diagnose_dead);
    let mut rows = rows;
    rows[1]["identity"]["diagnose_dead"] = json!(false);
    let error = pool_repeats(&rows).unwrap_err();
    assert!(error.message.contains("diagnose_dead"), "{}", error.message);
}

#[test]
fn identity_roster_must_match_every_outcome() {
    let dir = tempdir().unwrap();
    let mut reports = reworded_pair(dir.path());
    pool_repeats(&reports).unwrap();
    for report in &mut reports {
        report["identity"]["roster"]
            .as_array_mut()
            .unwrap()
            .push(json!(["ghost-lesson", true]));
    }
    let error = pool_repeats(&reports).unwrap_err();
    assert!(error.message.contains("roster"), "{}", error.message);
}

#[test]
fn responder_calls_must_match_raw_samples() {
    let dir = tempdir().unwrap();
    fn remove(report: &mut Value) {
        let _ = report.as_object_mut().unwrap().remove("responder_calls");
    }
    fn float(report: &mut Value) {
        report["responder_calls"] = json!(6.0);
    }
    fn boolean(report: &mut Value) {
        report["responder_calls"] = json!(true);
    }
    fn string(report: &mut Value) {
        report["responder_calls"] = json!("6");
    }
    fn wrong(report: &mut Value) {
        let calls = report["responder_calls"].as_u64().unwrap_or(0);
        report["responder_calls"] = json!(calls + 1);
    }
    let cases: [(&str, fn(&mut Value)); 5] = [
        ("missing", remove),
        ("float", float),
        ("boolean", boolean),
        ("string", string),
        ("wrong integer", wrong),
    ];
    for (name, mutate) in cases {
        let mut reports = reworded_pair(dir.path());
        mutate(&mut reports[1]);
        let error = pool_repeats(&reports).unwrap_err();
        assert!(
            error.message.contains("responder_calls"),
            "{name}: {}",
            error.message
        );
    }
}

#[test]
fn pool_rejects_contradictions_even_when_repeated() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    for change in [
        "shortcut",
        "skipped",
        "diagnostic",
        "renamed",
        "required",
        "verdict",
    ] {
        let report = match change {
            "diagnostic" => {
                let mut responder =
                    |skill: &str, scenario: &str| -> Result<String, ResponderError> {
                        if skill == "other" {
                            Ok(String::new())
                        } else {
                            Ok(extractive_responder(&base, scenario))
                        }
                    };
                let report = run_pooled_reports(
                    dir.path(),
                    &probe_dicts(Some(&[LESSONS[0].id])),
                    "other",
                    &mut responder,
                    Some(true),
                    "fixture:v1",
                );
                assert_eq!(report["outcomes"][0]["lost_behavior"], json!(true));
                report
            }
            "skipped" => {
                let mut responder =
                    |_skill: &str, _scenario: &str| -> Result<String, ResponderError> {
                        Ok(String::new())
                    };
                run_pooled_reports(
                    dir.path(),
                    &probe_dicts(None),
                    &base,
                    &mut responder,
                    None,
                    "fixture:v1",
                )
            }
            _ => {
                let mut responder = extractive_responder_fn();
                run_pooled_reports(
                    dir.path(),
                    &probe_dicts(None),
                    &base,
                    &mut responder,
                    None,
                    "fixture:v1",
                )
            }
        };
        let mut twin = report.clone();
        twin["run_id"] = json!("0".repeat(32));
        pool_repeats(&[report.clone(), twin.clone()]).unwrap();
        let mut mutated = report;
        let mut mutated_twin = twin;
        match change {
            "renamed" => {
                let renamed = format!(
                    "{}-changed",
                    mutated["outcomes"][0]["lesson_id"].as_str().unwrap()
                );
                mutated["outcomes"][0]["lesson_id"] = json!(renamed);
            }
            "required" => {
                let flipped = !mutated["outcomes"][0]["required"].as_bool().unwrap();
                mutated["outcomes"][0]["required"] = json!(flipped);
            }
            "verdict" => {
                mutated["verdict"] = json!("regression");
                mutated_twin["verdict"] = json!("regression");
            }
            _ => {
                let flipped = !mutated["outcomes"][0]["candidate_passed"]
                    .as_bool()
                    .unwrap_or(false);
                mutated["outcomes"][0]["candidate_passed"] = json!(flipped);
            }
        }
        let error = pool_repeats(&[mutated, mutated_twin]).unwrap_err();
        assert!(!error.message.is_empty(), "{change} must be refused");
    }
}

#[test]
fn escaped_surrogate_in_scenario_follows_the_rust_utf8_invariant() {
    let dir = tempdir().unwrap();
    let path = dir.path().join(SIDECAR_NAME);
    // Python can carry a lone surrogate in a `str`, so the reference test
    // constructs one in memory and relies on `json.dumps(..., ensure_ascii=True)`
    // to hash it without a `UnicodeEncodeError`. A Rust `String` is guaranteed
    // valid UTF-8 and a lone surrogate is not a Unicode scalar value, so
    // `serde_json` refuses the escape and the sidecar fails closed before any
    // identity digest exists.
    let lone = r#"{"lesson_id":"exit-code","anchor":"Gate the commit","scenario":"alpha\ud800","must_include":["exit code"]}"#;
    fs::write(&path, format!("{}\n{lone}\n", header(1, 2, Some(6)))).unwrap();
    let error = load_probes(&path, Some(&dead_baseline())).unwrap_err();
    assert!(error.message.contains("invalid JSON"), "{}", error.message);

    // A well-formed surrogate pair is valid UTF-8 and decodes to ONE scalar,
    // U+1F600, exactly as Python's decoder does. The identity encoder then
    // re-escapes it as the reference ASCII-only `\ud83d\ude00` spelling.
    let pair = r#"{"lesson_id":"exit-code","anchor":"Gate the commit","scenario":"alpha\u00e9\ud83d\ude00","must_include":["exit code"]}"#;
    fs::write(&path, format!("{}\n{pair}\n", header(1, 2, Some(6)))).unwrap();
    let probes = load_probes(&path, Some(&dead_baseline())).unwrap().unwrap();
    assert_eq!(probes.probes[0].scenario, "alpha\u{00e9}\u{1F600}");
    let identity = run_identity(&dead_baseline(), EXIT_CANDIDATE, &probes.probes, 2, false);
    let spec = r#"[{"anchor": "Gate the commit", "choices": [], "expect": null, "lesson_id": "exit-code", "must_include": ["exit code"], "must_include_any": [], "must_not_include": [], "prior_body_sha256": null, "required": false, "scenario": "alpha\u00e9\ud83d\ude00"}]"#;
    assert_eq!(identity.probes_sha256, sha256_hex(spec.as_bytes()));
}

#[test]
fn incompatible_evidence_is_refused() {
    let dir = tempdir().unwrap();
    fn mut_legacy(report: &mut Value) {
        report.as_object_mut().unwrap().remove("identity");
    }
    fn mut_candidate(report: &mut Value) {
        report["identity"]["candidate_sha256"] = json!("0".repeat(64));
    }
    fn mut_samples(report: &mut Value) {
        report["identity"]["samples"] = json!(3);
    }
    fn mut_responder(report: &mut Value) {
        report["identity"]["responder"] = json!("model:other");
    }
    fn mut_order(report: &mut Value) {
        report["outcomes"].as_array_mut().unwrap().reverse();
    }
    fn mut_flip(report: &mut Value) {
        report["outcomes"][0]["samples"]["lesion"][1] = json!(true);
    }
    fn mut_length(report: &mut Value) {
        report["outcomes"][0]["samples"]["baseline"]
            .as_array_mut()
            .unwrap()
            .push(json!(true));
    }
    fn mut_int(report: &mut Value) {
        report["outcomes"][0]["samples"]["baseline"][0] = json!(1);
    }
    fn mut_candidate_passed(report: &mut Value) {
        report["outcomes"][0]["candidate_passed"] = json!(null);
    }
    fn mut_error(report: &mut Value) {
        report["error"] = json!("bad sidecar");
    }
    let cases: [(&str, fn(&mut Value), &str); 10] = [
        ("legacy", mut_legacy, "identity"),
        ("candidate", mut_candidate, "candidate_sha256"),
        ("samples", mut_samples, "samples"),
        ("responder", mut_responder, "responder"),
        ("order", mut_order, "roster or order"),
        ("flip", mut_flip, "inconsistent"),
        ("length", mut_length, "booleans"),
        ("int", mut_int, "booleans"),
        ("candidate_passed", mut_candidate_passed, "candidate_passed"),
        ("error", mut_error, "invalid sidecar"),
    ];
    for (name, mutate, needle) in cases {
        let mut reports = reworded_pair(dir.path());
        mutate(&mut reports[1]);
        let error = pool_repeats(&reports).unwrap_err();
        assert!(error.message.contains(needle), "{name}: {}", error.message);
    }
}

#[test]
fn injected_candidate_samples_on_identical_run_are_refused() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let mut reports: Vec<Value> = (0..2)
        .map(|_| {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir.path(),
                &probe_dicts(None),
                &base,
                &mut responder,
                None,
                "fixture:v1",
            )
        })
        .collect();
    reports[1]["outcomes"][0]["samples"]["candidate"] = json!([true, true]);
    let error = pool_repeats(&reports).unwrap_err();
    assert!(error.message.contains("inconsistent"), "{}", error.message);
    assert!(pool_repeats(&[]).is_err());
}

#[test]
fn cli_pool_accepts_matching_and_refuses_mismatched_reports() {
    let dir = tempdir().unwrap();
    let base = baseline_body();
    let reworded = variant(&[], &all_ids(), &[]);
    let dicts = probe_dicts(None);
    let mut paths = Vec::new();
    for (index, candidate) in [reworded.as_str(), reworded.as_str(), base.as_str()]
        .iter()
        .enumerate()
    {
        let report = {
            let mut responder = extractive_responder_fn();
            run_pooled_reports(
                dir.path(),
                &dicts,
                candidate,
                &mut responder,
                None,
                "extractive",
            )
        };
        assert_eq!(report["identity"]["responder"], json!("extractive"));
        let path = dir.path().join(format!("r{index}.json"));
        fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
        paths.push(path.to_string_lossy().into_owned());
    }
    let out = dir.path().join("pooled.json");
    let mut args: Vec<String> = paths[..2].to_vec();
    args.push("--report".to_owned());
    args.push(out.to_string_lossy().into_owned());
    let mut stdout = String::new();
    assert_eq!(pool_main_with_output(&args, &mut stdout), 0);
    assert!(stdout.contains("unstable: none"), "{stdout}");
    assert!(stdout.contains("[report only]"), "{stdout}");
    let written: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(written["repeats"], json!(2));
    assert_eq!(written["report_only"], json!(true));
    let mismatched: Vec<String> = vec![paths[0].clone(), paths[2].clone()];
    let mut stdout = String::new();
    assert_eq!(pool_main_with_output(&mismatched, &mut stdout), 2);
    assert!(stdout.contains("REFUSED"), "{stdout}");
    let mut stdout = String::new();
    let code = pool_main_with_output(&["--help".to_owned()], &mut stdout);
    assert_eq!(code, 0);
    assert!(stdout.contains("usage"), "{stdout}");
}
