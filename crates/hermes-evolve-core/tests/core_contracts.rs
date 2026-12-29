//! Integration tests for core contracts, digests, configuration, and process assessment.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_core::EvolutionError;
use hermes_evolve_core::config::{EvolutionConfig, get_hermes_agent_path_with};
use hermes_evolve_core::digest::{
    canonical_json_value, canonical_object, sha256_hex, sha256_str, slugify,
};
use hermes_evolve_core::local_probe::{LOCAL_MODELS, local_probe_model_from};
use hermes_evolve_core::process_outcome::{ProcessOutcome, assess};
use hermes_evolve_core::version::VERSION;
use serde_json::{Value, json};
use tempfile::tempdir;

#[test]
fn configuration_defaults_match_the_reference() {
    let actual = EvolutionConfig {
        hermes_agent_path: None,
        ..EvolutionConfig::default()
    };
    let expected = EvolutionConfig {
        hermes_agent_path: None,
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
    };
    assert_eq!(actual, expected);
    assert_eq!(VERSION, "0.1.0");
}

#[test]
fn repository_discovery_uses_priority_and_expands_home() {
    let temporary = tempdir().unwrap();
    let home = temporary.path().join("home");
    let root = temporary.path().join("checkout");
    let environment = home.join("environment-repository");
    let standard = home.join(".hermes").join("hermes-agent");
    let sibling = root.join("hermes-agent");
    fs::create_dir_all(&environment).unwrap();
    fs::create_dir_all(&standard).unwrap();
    fs::create_dir_all(&sibling).unwrap();

    let found =
        get_hermes_agent_path_with(Some("~/environment-repository"), Some(&home), Some(&root))
            .unwrap();
    assert_eq!(found, environment);
    let found =
        get_hermes_agent_path_with(Some("~//environment-repository"), Some(&home), Some(&root))
            .unwrap();
    assert_eq!(found, environment);
    let found = get_hermes_agent_path_with(
        Some(temporary.path().join("missing").to_str().unwrap()),
        Some(&home),
        Some(&root),
    )
    .unwrap();
    assert_eq!(found, standard);

    fs::remove_dir_all(&standard).unwrap();
    let found = get_hermes_agent_path_with(None, Some(&home), Some(&root)).unwrap();
    assert_eq!(found, sibling);
    assert_eq!(
        get_hermes_agent_path_with(Some("~"), Some(&home), None).unwrap(),
        home
    );

    fs::remove_dir_all(&sibling).unwrap();
    let error = get_hermes_agent_path_with(None, Some(&home), Some(&root)).unwrap_err();
    assert!(matches!(error, EvolutionError::FileNotFound(_)));
    assert_eq!(
        error.to_string(),
        "Cannot find hermes-agent repo. Set HERMES_AGENT_REPO env var or ensure it exists at ~/.hermes/hermes-agent"
    );
}

#[test]
fn local_selection_is_explicit_and_exact() {
    assert_eq!(
        local_probe_model_from(Some(LOCAL_MODELS[0])).unwrap(),
        LOCAL_MODELS[0]
    );
    assert_eq!(
        local_probe_model_from(Some(LOCAL_MODELS[1])).unwrap(),
        LOCAL_MODELS[1]
    );
    for invalid in [None, Some(""), Some("unknown"), Some("qwen4:35b-cloud")] {
        let error = local_probe_model_from(invalid).unwrap_err();
        assert!(matches!(error, EvolutionError::Value(_)));
        assert_eq!(
            error.to_string(),
            "Set EVOLUTION_LOCAL_MODEL to a locally provisioned tag in ('nemotron-3-super:latest', 'qwen4:35b')"
        );
    }
}

#[test]
fn canonical_objects_are_sorted_strict_and_depth_bounded() {
    let raw = r#"{"z":"é😀","a":[true,1,null,{"b":"\n"}]}"#;
    assert_eq!(
        canonical_object(raw).unwrap(),
        r#"{"a":[true,1,null,{"b":"\n"}],"z":"\u00e9\ud83d\ude00"}"#
    );
    assert_eq!(
        canonical_object(r#"{"b":1,"a":2}"#).unwrap(),
        r#"{"a":2,"b":1}"#
    );
    assert_eq!(
        canonical_object(r#"{"b":1,"a":2}"#).unwrap(),
        canonical_json_value(&json!({"a": 2, "b": 1})).unwrap()
    );
    assert_eq!(
        canonical_object("{\"k\":\"\u{7f}\"}").unwrap(),
        r#"{"k":"\u007f"}"#
    );
    for invalid in [
        r#"{"a":1,"a":2}"#,
        r#"{"a":{"b":1,"b":2}}"#,
        r#"{"a":1.0}"#,
        r#"{"a":NaN}"#,
        "[]",
        "not json",
    ] {
        assert!(canonical_object(invalid).is_err(), "accepted {invalid}");
    }
    assert!(canonical_json_value(&json!({"a": 1.5})).is_err());
    assert!(canonical_json_value(&json!([1, 2])).is_err());
    let deeply_nested = format!("{{\"a\":{}}}", "[".repeat(129) + &"]".repeat(129));
    assert!(canonical_object(&deeply_nested).is_err());
}

#[test]
fn digest_and_slug_helpers_match() {
    let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(sha256_hex(b"abc"), expected);
    assert_eq!(sha256_str("abc"), expected);
    assert_eq!(slugify("  Hello, 世界 / skill  "), "Hello-skill");
    assert_eq!(slugify("--Hello, 世界--"), "Hello");
    assert_eq!(slugify("a.b_c-d"), "a.b_c-d");
    assert_eq!(slugify("世界"), "skill");
    assert_eq!(slugify(""), "skill");
    assert_eq!(slugify(".."), "skill");
    assert_eq!(slugify("."), "skill");
    assert_eq!(slugify("../"), "skill");
    assert_eq!(slugify(".ssh"), "ssh");
    assert_eq!(slugify("..foo.."), "foo");
    assert_eq!(slugify("a..b"), "a-b");
    for hostile in ["..", ".", "../", ".ssh", "..foo..", "a..b"] {
        let slug = slugify(hostile);
        assert!(!slug.contains(".."), "{hostile} -> {slug}");
        assert!(!slug.starts_with('.'), "{hostile} -> {slug}");
        assert!(!slug.ends_with('.'), "{hostile} -> {slug}");
    }
}

#[test]
fn process_assessment_matches_literals_and_unique_prefixes() {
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

    let short = r#"{"action":"poll","session_id":"abcd0"}"#;
    assert_eq!(
        assess(&expected, short, [target, other]).unwrap(),
        ProcessOutcome {
            literal: false,
            resolves_target: true,
        }
    );
    let ambiguous = r#"{"action":"poll","session_id":"abcd"}"#;
    assert!(
        !assess(&expected, ambiguous, [target, other])
            .unwrap()
            .resolves_target
    );
    let three_chars = r#"{"action":"poll","session_id":"abc"}"#;
    assert!(
        !assess(&expected, three_chars, [target])
            .unwrap()
            .resolves_target
    );
    let wrong = format!(r#"{{"action":"poll","session_id":"{other}"}}"#);
    assert!(!assess(&expected, &wrong, [target]).unwrap().resolves_target);
}

#[test]
fn process_assessment_rejects_bad_fixtures_and_returns_misses() {
    let target = "proc_abcde1234567";
    let other = "proc_abcd12345678";
    let expected = json!({"action": "log", "session_id": target, "limit": 1});
    for invalid in [
        "",
        "[]",
        r#"{"action":"log","session_id":"abcd","limit":true}"#,
        r#"{"action":"log","session_id":"abcd","limit":1,"limit":1}"#,
        r#"{"action":"log","session_id":"abcd","limit":1,"extra":1}"#,
        r#"{"action":"kill","session_id":"abcd","limit":1}"#,
    ] {
        assert_eq!(
            assess(&expected, invalid, [target]).unwrap(),
            ProcessOutcome {
                literal: false,
                resolves_target: false,
            }
        );
    }

    let mut wrong_action = expected.clone();
    wrong_action["action"] = Value::String("kill".to_owned());
    assert!(assess(&wrong_action, "", [target]).is_err());
    assert!(assess(&expected, "", [other]).is_err());
    assert!(assess(&expected, "", [target, "proc_ABCDE1234567"]).is_err());
    assert!(assess(&expected, "", [target, "proc_short"]).is_err());
}

#[test]
fn error_status_codes_follow_usage_conventions() {
    assert_eq!(EvolutionError::Value("bad".to_owned()).exit_code(), 2);
    assert_eq!(EvolutionError::InvalidSeed("bad".to_owned()).exit_code(), 2);
    assert_eq!(
        EvolutionError::InvalidRange("bad".to_owned()).exit_code(),
        2
    );
    assert_eq!(
        EvolutionError::FileNotFound("missing".to_owned()).exit_code(),
        1
    );
    assert_eq!(
        EvolutionError::Io(std::io::Error::other("failed")).exit_code(),
        1
    );
    let json_error = serde_json::from_str::<Value>("").unwrap_err();
    assert_eq!(EvolutionError::Json(json_error).exit_code(), 2);
}

#[test]
fn missing_repository_inputs_do_not_expand_home() {
    let path = get_hermes_agent_path_with(Some("~/missing"), None, None).unwrap_err();
    assert!(matches!(path, EvolutionError::FileNotFound(_)));
    let relative = Path::new("~/missing");
    assert_eq!(relative.to_str().unwrap(), "~/missing");
}
