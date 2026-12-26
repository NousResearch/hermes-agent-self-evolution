//! Integration tests for session-import helpers, ranking, and provenance.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::RefCell;
use std::fs;

use hermes_evolve_core::digest::sha256_hex;
use hermes_evolve_ingest::dataset_builder::EvalDataset;
use hermes_evolve_ingest::external_importers::{
    FilterOptions, RelevanceFilter, RelevanceJudge, ScoringRequest, contains_secret, group_key,
    is_relevant_flag, is_relevant_to_skill, parse_scoring_json, provenance_record, relevance_score,
    saved_task, scrub_for_dataset, validate_eval_example, write_provenance,
};
use hermes_evolve_ingest::session_import::{
    SessionMessage, SkillRanker, normalize_prompt, skill_vocabulary,
};
use serde_json::{Value, json};
use tempfile::tempdir;

const SKILL: &str = "---
name: github-code-review
description: Review pull requests and diffs for bugs, security issues and style.
version: 1.0
---
# Reviewing a pull request
Read the diff, check tests, flag security vulnerabilities and leave inline comments.
## Inline comments
Prefer concrete suggestions with line references.
";

struct StubJudge {
    seen: RefCell<Vec<String>>,
    relevant: Box<dyn Fn(&str) -> bool>,
}

impl StubJudge {
    fn new(relevant: impl Fn(&str) -> bool + 'static) -> Self {
        Self {
            seen: RefCell::new(Vec::new()),
            relevant: Box::new(relevant),
        }
    }

    fn seen(&self) -> Vec<String> {
        self.seen.borrow().clone()
    }
}

impl RelevanceJudge for StubJudge {
    fn score(&self, request: &ScoringRequest<'_>) -> Result<String, String> {
        self.seen.borrow_mut().push(request.user_message.to_owned());
        let ok = (self.relevant)(request.user_message);
        Ok(json!({
            "relevant": ok,
            "expected_behavior": "do it",
            "difficulty": "easy",
            "category": "c"
        })
        .to_string())
    }
}

// ── Grouping, provenance and redaction ────────────────────────────────────

#[test]
fn group_is_opaque_and_idless_prompts_grouped() {
    let sid = "20261213_101010_deadbeef";
    let first = group_key(&SessionMessage::new("hermes", "a").with_session_id(sid));
    let second = group_key(&SessionMessage::new("hermes", "b").with_session_id(sid));
    assert!(!first.contains(sid));
    assert_eq!(first, second);
    assert_ne!(
        first,
        group_key(&SessionMessage::new("copilot", "a").with_session_id(sid))
    );
    let prompt_one =
        group_key(&SessionMessage::new("claude-code", "Fix  the BUG").with_session_id(""));
    let prompt_two = group_key(&SessionMessage::new("claude-code", "fix the bug"));
    assert_eq!(prompt_one, prompt_two);

    let lineage = group_key(
        &SessionMessage::new("hermes", "child")
            .with_session_id("child")
            .with_lineage_root("root"),
    );
    let root = group_key(&SessionMessage::new("hermes", "parent").with_session_id("root"));
    assert_eq!(lineage, root);
}

#[test]
fn provenance_contains_no_raw_ids_paths_or_text() {
    let prompt = concat!("private prompt /ho", "me/alice/project");
    let message = SessionMessage::new("copilot", prompt)
        .with_assistant_response("reply")
        .with_session_id("SECRET-SESSION-1")
        .with_project(concat!("/ho", "me/alice/proj"))
        .with_transcript("claude-projects");
    let record = provenance_record(&message, "heuristic", 2.3456);
    let rendered = record.to_string();
    assert_eq!(record["source"], json!("copilot"));
    assert_eq!(record["extraction_reason"], json!("heuristic"));
    assert_eq!(record["has_response"], json!(true));
    assert_eq!(record["transcript"], json!("claude-projects"));
    assert!(record["project"].as_str().unwrap().starts_with('p'));
    let expected_short = sha256_hex(prompt.as_bytes())[..16].to_owned();
    assert_eq!(record["task_sha256"], json!(expected_short));
    let score = record["heuristic_score"].as_f64().unwrap();
    assert!((score - 2.346).abs() < 1e-12);
    assert!(!rendered.contains("SECRET-SESSION"));
    assert!(!rendered.contains("alice"));
    assert!(!rendered.contains("private prompt"));
}

#[test]
fn provenance_rounding_is_exact_half_even() {
    let message = SessionMessage::new("hermes", "review task");
    let low = provenance_record(&message, "heuristic", 0.0005)["heuristic_score"]
        .as_f64()
        .unwrap();
    assert!((low - 0.001).abs() < 1e-12, "{low}");
    let half = provenance_record(&message, "heuristic", 0.0025)["heuristic_score"]
        .as_f64()
        .unwrap();
    assert!((half - 0.003).abs() < 1e-12, "{half}");
    let down = provenance_record(&message, "heuristic", 1.0005)["heuristic_score"]
        .as_f64()
        .unwrap();
    assert!((down - 1.0).abs() < 1e-12, "{down}");
}

#[test]
fn normalize_prompt_and_scrub_behave_like_reference() {
    assert_eq!(normalize_prompt("  Fix\tTHE\nBug  "), "fix the bug");
    assert_eq!(
        scrub_for_dataset(concat!("file /ho", "me/alice/x.txt mail bob@", "corp.com")),
        "file ~/x.txt mail <email>"
    );
    assert_eq!(
        saved_task(&format!(concat!("{} /ho", "me/alice/x"), "a".repeat(1985))),
        format!("{} ~/x", "a".repeat(1985))
    );
    assert_eq!(saved_task(&"a".repeat(2500)), "a".repeat(2000));
}

#[test]
fn saved_task_and_validation_scrub_before_truncating() {
    let prefix = "a".repeat(1994);
    let raw = format!("{prefix} {}", concat!("ali", "ce@", "example.org"));
    let saved = saved_task(&raw);
    assert_eq!(saved.chars().count(), 2000);
    assert!(!saved.contains("alice"));
    assert!(!saved.contains("example.org"));
    assert!(saved.ends_with("<emai"));
    let expected: String = scrub_for_dataset(&raw).chars().take(2000).collect();
    assert_eq!(saved, expected);

    let validated =
        validate_eval_example(Some(&raw), Some("rubric"), Some("easy"), Some("cat")).unwrap();
    assert_eq!(validated.task_input, saved);

    let path_raw = format!("{} {}", "b".repeat(1999), concat!("/ho", "me/alice/x"));
    let path_validated =
        validate_eval_example(Some(&path_raw), Some("rubric"), Some("easy"), Some("cat")).unwrap();
    assert!(!path_validated.task_input.contains("alice"));
    assert!(!path_validated.task_input.contains("/home/"));
    assert_eq!(path_validated.task_input.chars().count(), 2000);
}

// ── Relevance heuristics and ranking ──────────────────────────────────────

#[test]
fn boolean_heuristic_matches_score_sign() {
    let texts = [
        "github stuff here",
        "unrelated cooking recipe",
        "code review please",
        "pull request diff security",
    ];
    for text in texts {
        assert_eq!(
            is_relevant_to_skill(text, "github-code-review", SKILL),
            relevance_score(text, "github-code-review", SKILL) > 0
        );
    }
    assert!(is_relevant_to_skill(
        "configure the mcp server settings",
        "mcp",
        "Model Context Protocol server management"
    ));
    assert!(!is_relevant_to_skill(
        "send an email to the team",
        "tim-categorize",
        "Sort any batch of text (messages, notes, emails, transcripts) into topics. Works with natural language. Detects topics automatically if none provided. Supports categorization of content by theme."
    ));
}

#[test]
fn skill_vocabulary_and_ranker_prefer_strong_matches() {
    let (terms, phrases) = skill_vocabulary("github-code-review", SKILL);
    assert!(terms.contains("review"));
    assert!(phrases.contains("inline comments"));

    let weak = "my github token rotation chore number 1";
    let strong = "please do a github code review of this pull request diff";
    let corpus = vec![weak.to_owned(), strong.to_owned()];
    let ranker = SkillRanker::new("github-code-review", SKILL, corpus, |text| {
        relevance_score(text, "github-code-review", SKILL)
    });
    assert!(ranker.score(strong) > ranker.score(weak));
}

#[test]
fn strongest_match_last_is_scored_before_the_cap() {
    let mut messages: Vec<SessionMessage> = (0..20)
        .map(|index| {
            SessionMessage::new(
                "hermes",
                format!("my github token rotation chore number {index}"),
            )
        })
        .collect();
    let strong = "please do a github code review of this pull request diff";
    messages.push(SessionMessage::new("hermes", strong));

    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let options = FilterOptions::new(1);
    filter
        .filter_and_score(&judge, &messages, "github-code-review", SKILL, &options)
        .unwrap();
    assert_eq!(judge.seen()[0], strong);
}

#[test]
fn body_vocabulary_reaches_candidates_main_would_miss() {
    let message = "Leave inline comments on this diff and flag the security vulnerabilities";
    assert!(!is_relevant_to_skill(
        message,
        "github-code-review",
        &"x".repeat(600)
    ));
    let mut messages: Vec<SessionMessage> = (0..50)
        .map(|index| {
            SessionMessage::new(
                "hermes",
                format!("weather forecast for city number {index} tomorrow"),
            )
        })
        .collect();
    messages.push(SessionMessage::new("hermes", message));
    let padded_skill = format!("---\n{}\n---\n{SKILL}", "pad ".repeat(200));
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    filter
        .filter_and_score(
            &judge,
            &messages,
            "github-code-review",
            &padded_skill,
            &FilterOptions::new(2),
        )
        .unwrap();
    assert_eq!(judge.seen()[0], message);
}

#[test]
fn duplicate_prompts_across_sources_scored_once() {
    let messages = vec![
        SessionMessage::new("hermes", "github code review of my PR please"),
        SessionMessage::new("copilot", "GitHub  code review of my PR please"),
    ];
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let examples = filter
        .filter_and_score(
            &judge,
            &messages,
            "github-code-review",
            SKILL,
            &FilterOptions::new(5),
        )
        .unwrap();
    assert_eq!(judge.seen().len(), 1);
    assert_eq!(examples.len(), 1);
}

#[test]
fn screening_drops_missing_fields_and_secret_responses() {
    let messages = vec![
        SessionMessage::new("x", ""),
        SessionMessage::new("", "github code review now"),
        SessionMessage::new("x", "github code review now")
            .with_assistant_response(concat!("leaked gh", "p_abcdefghijklmnop1234")),
        SessionMessage::new("x", "github code review now"),
    ];
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let examples = filter
        .filter_and_score(
            &judge,
            &messages,
            "github-code-review",
            SKILL,
            &FilterOptions::new(5),
        )
        .unwrap();
    assert_eq!(judge.seen(), vec!["github code review now".to_owned()]);
    assert_eq!(examples.len(), 1);
}

#[test]
fn judge_echoed_secret_dropped_and_paths_scrubbed() {
    let judge = StubJudge::new(|_| true);
    let echo = EchoJudge;
    let mut filter = RelevanceFilter::new("stub");
    let echoed = filter
        .filter_and_score(
            &echo,
            &[SessionMessage::new("h", "github code review x")],
            "github-code-review",
            SKILL,
            &FilterOptions::new(50),
        )
        .unwrap();
    assert_eq!(
        echoed,
        [] as [hermes_evolve_ingest::dataset_builder::EvalExample; 0]
    );

    let message = SessionMessage::new(
        "h",
        concat!(
            "github code review of /ho",
            "me/alice/repo/x.py for bob@",
            "corp.com"
        ),
    );
    let mut filter = RelevanceFilter::new("stub");
    let out = filter
        .filter_and_score(
            &judge,
            &[message],
            "github-code-review",
            SKILL,
            &FilterOptions::new(50),
        )
        .unwrap();
    assert_eq!(
        out[0].task_input,
        "github code review of ~/repo/x.py for <email>"
    );
}

struct EchoJudge;

impl RelevanceJudge for EchoJudge {
    fn score(&self, _request: &ScoringRequest<'_>) -> Result<String, String> {
        Ok(json!({
            "relevant": true,
            "expected_behavior": concat!("use gh", "p_abcdefghijklmnop1234"),
            "category": "c"
        })
        .to_string())
    }
}

#[test]
fn quoted_credentials_never_reach_relevance_scoring() {
    let prefix = "review this github change ".repeat(50);
    let clean = "review github code for {\"token\": \"CPU\", \"token_count\": 1000}";
    let mut rows = vec![SessionMessage::new("hermes", clean)];
    for key in [
        "password",
        "SECRET",
        "token",
        "access_token",
        "client_secret",
        "api_key",
    ] {
        let encoded = serde_json::to_string("syn\"thetic-canary").unwrap();
        let field = format!("{{\"{key}\": {encoded}}}");
        rows.push(SessionMessage::new("hermes", format!("{prefix}{field}")));
        rows.push(
            SessionMessage::new("copilot", format!("review github code for {key}"))
                .with_assistant_response(field),
        );
    }
    for aligned in [false, true] {
        let judge = StubJudge::new(|_| true);
        let mut filter = RelevanceFilter::new("stub");
        let options = FilterOptions::new(50).with_score_saved_task(aligned);
        let examples = filter
            .filter_and_score(&judge, &rows, "github-code-review", SKILL, &options)
            .unwrap();
        assert_eq!(judge.seen(), vec![clean.to_owned()]);
        let inputs: Vec<&str> = examples
            .iter()
            .map(|example| example.task_input.as_str())
            .collect();
        assert_eq!(inputs, vec![clean]);
    }
}

#[test]
fn saved_task_scoring_is_opt_in_and_matches_dataset() {
    let prefix = "review this github change ".repeat(50);
    let messages = ["first", "second"]
        .iter()
        .map(|key| {
            SessionMessage::new(
                "hermes",
                format!("{prefix} /ho{}{}", "me/alice/project ", key),
            )
            .with_assistant_response("reply".repeat(400))
        })
        .collect::<Vec<_>>();
    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let old = filter
        .filter_and_score(
            &judge,
            &messages,
            "github-code-review",
            SKILL,
            &FilterOptions::new(50),
        )
        .unwrap();
    let prefix_view: String = prefix.chars().take(1000).collect();
    assert_eq!(old.len(), 2);
    assert_eq!(judge.seen(), vec![prefix_view.clone(), prefix_view]);

    let judge = StubJudge::new(|_| true);
    let mut filter = RelevanceFilter::new("stub");
    let new = filter
        .filter_and_score(
            &judge,
            &messages,
            "github-code-review",
            SKILL,
            &FilterOptions::new(50).with_score_saved_task(true),
        )
        .unwrap();
    let seen = judge.seen();
    let new_inputs: Vec<String> = new
        .iter()
        .map(|example| example.task_input.clone())
        .collect();
    let old_inputs: Vec<String> = old
        .iter()
        .map(|example| example.task_input.clone())
        .collect();
    assert_eq!(seen, new_inputs);
    assert_eq!(new_inputs, old_inputs);
    assert!(!seen.iter().any(|text| text.contains("alice")));
    assert!(seen.iter().all(|text| text.chars().count() <= 2000));

    let mut cut = prefix;
    while cut.chars().count() < 1994 {
        cut.push('.');
    }
    cut.push_str(concat!(" ali", "ce@", "example.org"));
    for score_saved_task in [false, true] {
        let judge = StubJudge::new(|_| true);
        let mut filter = RelevanceFilter::new("stub");
        let options = FilterOptions::new(50)
            .with_partitioned(true)
            .with_score_saved_task(score_saved_task);
        let examples = filter
            .filter_and_score(
                &judge,
                &[SessionMessage::new("hermes", cut.clone())],
                "github-code-review",
                SKILL,
                &options,
            )
            .unwrap();
        assert_eq!(examples.len(), 1);
        assert!(!examples[0].task_input.contains("alice"));
        assert!(!examples[0].task_input.contains("example.org"));
        let seen = judge.seen();
        assert_eq!(seen.len(), 1);
        assert!(!seen[0].contains("alice"));
        assert!(!seen[0].contains("example.org"));
        assert!(seen[0].chars().count() <= 2000);
    }
}

#[test]
fn rubric_provenance_matches_saved_content_and_actual_view() {
    for aligned in [false, true] {
        let temporary = tempdir().unwrap();
        let judge = StubJudge::new(|_| true);
        let mut filter = RelevanceFilter::new("stub");
        let message = SessionMessage::new(
            "hermes",
            format!("Review /ho{} {}", "me/alice/", "issue ".repeat(220)),
        )
        .with_assistant_response("private reply");
        let examples = filter
            .filter_and_score(
                &judge,
                &[message],
                "github-code-review",
                SKILL,
                &FilterOptions::new(50).with_score_saved_task(aligned),
            )
            .unwrap();
        assert_eq!(examples.len(), 1);
        let seen = judge.seen();
        write_provenance(
            temporary.path(),
            &EvalDataset {
                train: examples.clone(),
                ..EvalDataset::default()
            },
            Some(&filter.last_provenance),
        )
        .unwrap();
        let raw = fs::read_to_string(temporary.path().join("provenance.jsonl")).unwrap();
        let record: Value = serde_json::from_str(raw.trim()).unwrap();
        assert_eq!(record["rubric_source"], json!("model_generated"));
        assert_eq!(record["judge_input_matches_saved_task"], json!(aligned));
        let chars = u64::try_from(seen[0].chars().count()).unwrap();
        assert_eq!(record["judge_task_chars"], json!(chars));
        assert_eq!(
            record["saved_task_sha256"],
            json!(sha256_hex(examples[0].task_input.as_bytes()))
        );
        assert_eq!(
            record["rubric_sha256"],
            json!(sha256_hex(examples[0].expected_behavior.as_bytes()))
        );
        assert!(!raw.contains("alice"));
        assert!(!raw.contains("private reply"));
        assert!(!raw.contains("do it"));
    }
}

// ── Validation and scoring JSON parsing ───────────────────────────────────

#[test]
fn validate_eval_example_normalizes_and_rejects() {
    let valid = validate_eval_example(
        Some("sort these messages by topic"),
        Some("group by theme"),
        Some("easy"),
        Some("sorting"),
    )
    .unwrap();
    assert_eq!(valid.task_input, "sort these messages by topic");
    assert_eq!(valid.expected_behavior, "group by theme");
    assert_eq!(valid.difficulty, "easy");
    assert_eq!(valid.category, "sorting");

    assert!(validate_eval_example(None, Some("behavior"), Some("easy"), Some("cat")).is_none());
    assert!(validate_eval_example(Some(""), Some("behavior"), Some("easy"), Some("cat")).is_none());
    assert!(
        validate_eval_example(Some("   "), Some("behavior"), Some("easy"), Some("cat")).is_none()
    );
    assert!(validate_eval_example(Some("task"), Some(""), Some("easy"), Some("cat")).is_none());
    assert!(
        validate_eval_example(Some("task"), Some("  \n  "), Some("easy"), Some("cat")).is_none()
    );
    assert!(validate_eval_example(Some("task"), None, Some("easy"), Some("cat")).is_none());

    for difficulty in ["impossible", "", " HARD ", "easy"] {
        let result = validate_eval_example(
            Some("task"),
            Some("behavior"),
            Some(difficulty),
            Some("cat"),
        )
        .unwrap();
        let expected = match difficulty.trim().to_lowercase().as_str() {
            "easy" => "easy",
            "hard" => "hard",
            _ => "medium",
        };
        assert_eq!(result.difficulty, expected);
    }
    assert_eq!(
        validate_eval_example(Some("task"), Some("behavior"), None, None)
            .unwrap()
            .difficulty,
        "medium"
    );
    for category in ["", "   "] {
        let result =
            validate_eval_example(Some("task"), Some("behavior"), Some("easy"), Some(category))
                .unwrap();
        assert_eq!(result.category, "general");
    }
    assert_eq!(
        validate_eval_example(
            Some("task"),
            Some("  behavior with spaces  "),
            Some("easy"),
            Some("  sorting  ")
        )
        .unwrap()
        .expected_behavior,
        "behavior with spaces"
    );
    assert_eq!(
        validate_eval_example(
            Some("task"),
            Some("behavior"),
            Some("easy"),
            Some("  sorting  ")
        )
        .unwrap()
        .category,
        "sorting"
    );
    let capped = validate_eval_example(
        Some(&"x".repeat(5000)),
        Some("behavior"),
        Some("easy"),
        Some("cat"),
    )
    .unwrap();
    assert_eq!(capped.task_input.chars().count(), 2000);
}

#[test]
fn scoring_json_parser_and_relevant_flag() {
    let clean = parse_scoring_json("{\"relevant\": true, \"difficulty\": \"easy\"}").unwrap();
    assert_eq!(clean["relevant"], json!(true));
    let fenced =
        parse_scoring_json("Here is my assessment:\n```json\n{\"relevant\": false}\n```").unwrap();
    assert_eq!(fenced["relevant"], json!(false));
    let prose = parse_scoring_json(
        "I think this is relevant. {\"relevant\": true, \"category\": \"sorting\"} That is my answer.",
    )
    .unwrap();
    assert_eq!(prose["category"], json!("sorting"));
    assert!(parse_scoring_json("This is just plain text with no JSON").is_none());
    assert!(parse_scoring_json("{broken json: ???}").is_none());
    assert!(parse_scoring_json("[1, 2, 3]").is_none());
    assert!(parse_scoring_json("\"just a string\"").is_none());
    assert!(parse_scoring_json("").is_none());
    let nested = parse_scoring_json(
        "Here: {\"relevant\": true, \"expected_behavior\": \"handle {edge} cases\"}",
    )
    .unwrap();
    assert!(
        nested["expected_behavior"]
            .as_str()
            .unwrap()
            .contains("{edge}")
    );
    let stray = parse_scoring_json("note {x} first. {\"relevant\": \"false\"}").unwrap();
    assert_eq!(stray["relevant"], json!("false"));

    assert!(!is_relevant_flag(&json!(false)));
    assert!(is_relevant_flag(&json!(true)));
    assert!(is_relevant_flag(&json!(1)));
    assert!(!is_relevant_flag(&json!(0)));
    assert!(is_relevant_flag(&json!("yes")));
    assert!(is_relevant_flag(&json!(" Relevant ")));
    assert!(!is_relevant_flag(&json!("false")));
    assert!(!is_relevant_flag(&Value::Null));
}

#[test]
fn secret_helpers_are_consistent() {
    assert!(contains_secret(concat!("to", "ken=abcdef1234567890")));
    assert!(!contains_secret(concat!("to", "ken=abc")));
    assert_eq!(scrub_for_dataset(concat!(r"C:\Us", r"ers\Bob\x")), r"~\x");
}

#[test]
fn validated_examples_scrub_rubrics_and_reject_credentials() {
    let email = ["alice", "example.org"].join("@");
    let rubric = format!("Reply to {email}\u{0007} with the summary");
    let validated = validate_eval_example(
        Some("summarize the report"),
        Some(&rubric),
        Some("medium"),
        Some("summary"),
    )
    .unwrap();
    assert!(!validated.expected_behavior.contains("alice"));
    assert!(validated.expected_behavior.contains("<email>"));
    assert!(!validated.expected_behavior.contains('\u{0007}'));

    let secret = concat!("sk-", "ant-api03-abcdefghijklmnopqrstuvwxyz");
    assert!(
        validate_eval_example(
            Some(&format!("use {secret} to call the API")),
            Some("rubric"),
            Some("easy"),
            Some("cat"),
        )
        .is_none()
    );
    assert!(
        validate_eval_example(
            Some("task text"),
            Some(&format!("rubric with {secret}")),
            Some("easy"),
            Some("cat"),
        )
        .is_none()
    );
}
