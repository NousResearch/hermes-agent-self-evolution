//! Selection gate decisions, controls, grouping, and error paths.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hermes_evolve_targets::contract::{
    DecisionExample, Splits, Suite, load_suite, make_splits, parse_suite,
};
use hermes_evolve_targets::error::TargetsError;
use hermes_evolve_targets::gate::{
    GateReport, IMPROVED, INVALID, NO_IMPROVEMENT, gate, group_scores, majority_score,
};
use hermes_evolve_targets::policy::{LexicalPolicy, Policy};
use hermes_evolve_targets::search::Scored;
use serde_json::{Value, json};

fn example_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evolution/targets/examples/search_files_tool.json")
}

fn example_suite() -> Suite {
    load_suite(example_path()).unwrap()
}

struct ConstantPolicy {
    candidate: String,
}

impl Policy for ConstantPolicy {
    fn name(&self) -> &'static str {
        "constant"
    }

    fn decide(
        &self,
        cards: &BTreeMap<String, String>,
        _request: &str,
    ) -> Result<String, TargetsError> {
        if cards.get("search_files").map(String::as_str) == Some(self.candidate.as_str()) {
            Ok("search_files".to_owned())
        } else {
            Ok("read_file".to_owned())
        }
    }
}

struct FlakyPolicy {
    calls: Cell<usize>,
}

impl Policy for FlakyPolicy {
    fn name(&self) -> &'static str {
        "flaky"
    }

    fn decide(
        &self,
        cards: &BTreeMap<String, String>,
        request: &str,
    ) -> Result<String, TargetsError> {
        let count = self.calls.get() + 1;
        self.calls.set(count);
        if count == 5 {
            return Err(TargetsError::Policy("timeout".to_owned()));
        }
        LexicalPolicy::new().decide(cards, request)
    }
}

fn make_examples(prefix: &str, count: usize, label: &str, group: &str) -> Vec<DecisionExample> {
    (0..count)
        .map(|index| DecisionExample {
            id: format!("{prefix}{index}"),
            request: format!("{prefix} task {index}"),
            gold: label.to_owned(),
            group: group.to_owned(),
        })
        .collect()
}

#[test]
fn gate_constants_and_report_dict_shape() {
    assert_eq!((IMPROVED, NO_IMPROVEMENT, INVALID), (0, 1, 2));
    let report = GateReport {
        decision: "no_improvement".to_owned(),
        exit_code: NO_IMPROVEMENT,
        reasons: vec!["reason".to_owned()],
        selected_on_val: "baseline".to_owned(),
        val: BTreeMap::from([("baseline".to_owned(), 0.5)]),
        test: BTreeMap::new(),
        p_vs_baseline: 1.0,
        p_vs_alternatives: BTreeMap::from([("alt:hand".to_owned(), 0.25)]),
        n_train: 2,
        n_val: 1,
        n_test: 1,
        evolved_text: "text".to_owned(),
    };
    let dictionary = report.to_dict();
    assert_eq!(dictionary["decision"], "no_improvement");
    assert_eq!(dictionary["exit_code"], 1);
    assert_eq!(dictionary["selected_on_val"], "baseline");
    assert_eq!(dictionary["n_train"], 2);
    assert!(dictionary.get("p_vs_alternatives").is_some());
}

#[test]
fn gate_rejects_baseline_and_alternative_ties_on_val() {
    let mut suite = example_suite();
    suite.seed = 0;
    let splits = make_splits(&suite).unwrap();
    let policy = LexicalPolicy::new();

    let unchanged = gate(&suite, &splits, &policy, &suite.target.text, 0.05).unwrap();
    assert_eq!(unchanged.exit_code, NO_IMPROVEMENT);
    assert!(
        unchanged
            .reasons
            .iter()
            .any(|reason| reason.contains("equals baseline"))
    );
    assert_eq!(unchanged.selected_on_val, "alt:handwritten");
    assert!(unchanged.test.is_empty());
    assert_eq!(unchanged.val.get("baseline").copied(), Some(0.3889));
    assert_eq!(unchanged.val.get("alt:handwritten").copied(), Some(0.5));
    assert_eq!(
        unchanged.val.get("alt:keyword_stuffed").copied(),
        Some(0.3889)
    );

    let handwritten = format!(
        "{} ",
        suite
            .alternatives
            .get("handwritten")
            .expect("handwritten alternative")
    );
    let tied = gate(&suite, &splits, &policy, &handwritten, 0.05).unwrap();
    assert_eq!(tied.exit_code, NO_IMPROVEMENT);
    assert_ne!(tied.selected_on_val, "evolved");
    assert!(tied.test.is_empty());
    assert_eq!(tied.val.get("evolved").copied(), Some(0.5));
    assert!(
        tied.reasons
            .iter()
            .any(|reason| reason.contains("wins or ties on val"))
    );
}

#[test]
fn gate_reproduces_a_real_win_with_exact_statistics() {
    let mut suite = example_suite();
    suite.seed = 0;
    let splits = make_splits(&suite).unwrap();
    let good = format!(
        "{} Covers: grep, occurrence, regex, locate, mention, usage, reference.",
        suite.target.text
    );
    let report = gate(&suite, &splits, &LexicalPolicy::new(), &good, 0.05).unwrap();
    assert_eq!(report.decision, "improved");
    assert_eq!(report.exit_code, IMPROVED);
    assert!(report.reasons.is_empty(), "{:?}", report.reasons);
    assert_eq!(report.selected_on_val, "evolved");
    assert_eq!(report.n_train, 36);
    assert_eq!(report.n_val, 18);
    assert_eq!(report.n_test, 18);
    assert_eq!(report.evolved_text, good);
    assert_eq!(report.val.get("evolved").copied(), Some(0.7222));
    assert_eq!(report.test.get("evolved").copied(), Some(1.0));
    assert_eq!(report.test.get("baseline").copied(), Some(0.5556));
    assert_eq!(report.test.get("alt:handwritten").copied(), Some(0.5));
    assert_eq!(
        report.test.get("alt:keyword_stuffed").copied(),
        Some(0.5556)
    );
    let majority = report.test.get("control:majority").copied().unwrap();
    let group_majority = report.test.get("control:group_majority").copied().unwrap();
    assert!((majority - 2.0 / 3.0).abs() < 1e-12);
    assert!((group_majority - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(report.p_vs_baseline, 1.0 / 256.0);
    assert_eq!(
        report.p_vs_alternatives.get("alt:handwritten").copied(),
        Some(1.0 / 512.0)
    );
    assert_eq!(
        report.p_vs_alternatives.get("alt:keyword_stuffed").copied(),
        Some(1.0 / 256.0)
    );
    let dictionary = report.to_dict();
    assert_eq!(dictionary["decision"], "improved");
    assert_eq!(dictionary["exit_code"], 0);
}

#[test]
fn gate_rejects_invalid_alpha_and_policy_failures() {
    let suite = example_suite();
    let splits = make_splits(&suite).unwrap();
    for alpha in [0.0, 1.0, f64::NAN, -0.5, 1.5] {
        let error = gate(
            &suite,
            &splits,
            &LexicalPolicy::new(),
            &suite.target.text,
            alpha,
        )
        .unwrap_err();
        assert!(matches!(error, TargetsError::Contract(_)));
        assert!(error.to_string().contains("alpha must be in (0, 1)"));
    }
    let candidate = format!("{} grep", suite.target.text);
    let error = gate(
        &suite,
        &splits,
        &FlakyPolicy {
            calls: Cell::new(0),
        },
        &candidate,
        0.05,
    )
    .unwrap_err();
    assert!(matches!(error, TargetsError::Policy(_)));
    assert_eq!(error.to_string(), "timeout");
}

#[test]
fn gate_rejects_leaks_before_scoring() {
    let suite = example_suite();
    let splits = Splits {
        train: vec![DecisionExample {
            id: "t".to_owned(),
            request: "open page".to_owned(),
            gold: "read_file".to_owned(),
            group: String::new(),
        }],
        val: vec![DecisionExample {
            id: "v".to_owned(),
            request: "needle validation".to_owned(),
            gold: "search_files".to_owned(),
            group: String::new(),
        }],
        test: (0..10)
            .map(|index| DecisionExample {
                id: index.to_string(),
                request: format!("needle test{}", "!".repeat(index)),
                gold: "search_files".to_owned(),
                group: if index == 0 {
                    String::new()
                } else {
                    index.to_string()
                },
            })
            .collect(),
    };
    let error = gate(
        &suite,
        &splits,
        &LexicalPolicy::new(),
        &format!("{} needle", suite.target.text),
        0.05,
    )
    .unwrap_err();
    assert!(matches!(error, TargetsError::Contract(_)));
    assert!(error.to_string().contains("conflicting groups"));

    let leaked = Splits {
        train: vec![DecisionExample {
            id: "1".to_owned(),
            request: "alpha".to_owned(),
            gold: "a".to_owned(),
            group: "g".to_owned(),
        }],
        val: Vec::new(),
        test: vec![DecisionExample {
            id: "2".to_owned(),
            request: "beta".to_owned(),
            gold: "a".to_owned(),
            group: "g".to_owned(),
        }],
    };
    let error = gate(
        &suite,
        &leaked,
        &LexicalPolicy::new(),
        &suite.target.text,
        0.05,
    )
    .unwrap_err();
    assert!(error.to_string().contains("split leak"));
}

#[test]
fn gate_underpowered_test_split_fails_closed() {
    let suite = example_suite();
    let splits = make_splits(&suite).unwrap();
    let good = format!(
        "{} Covers: grep, occurrence, regex, locate, mention, usage, reference.",
        suite.target.text
    );
    let small_test: Vec<DecisionExample> = splits
        .test
        .iter()
        .filter(|example| example.gold == "search_files")
        .take(4)
        .cloned()
        .collect();
    let small = Splits {
        train: splits.train.clone(),
        val: splits.val.clone(),
        test: small_test,
    };
    let report = gate(&suite, &small, &LexicalPolicy::new(), &good, 0.05).unwrap();
    assert_eq!(report.exit_code, NO_IMPROVEMENT);
    assert!(report.reasons.iter().any(|reason| {
        reason.contains("underpowered") || reason.contains("beat") || reason.contains("val")
    }));
}

#[test]
fn group_scores_average_within_groups_and_enforce_lengths() {
    let rows: Vec<DecisionExample> = (0..6)
        .map(|index| DecisionExample {
            id: index.to_string(),
            request: index.to_string(),
            gold: "x".to_owned(),
            group: "one".to_owned(),
        })
        .collect();
    assert_eq!(
        group_scores(&rows, &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        vec![0.5]
    );
    let mismatch = group_scores(&rows, &[1.0]).unwrap_err();
    assert!(matches!(mismatch, TargetsError::Contract(_)));
    assert!(
        mismatch
            .to_string()
            .contains("zip() argument 2 is shorter than argument 1")
    );
    let normalized = vec![
        DecisionExample {
            id: "a".to_owned(),
            request: "Grep TODO".to_owned(),
            gold: "x".to_owned(),
            group: String::new(),
        },
        DecisionExample {
            id: "b".to_owned(),
            request: "grep todo!".to_owned(),
            gold: "x".to_owned(),
            group: String::new(),
        },
    ];
    assert_eq!(group_scores(&normalized, &[1.0, 0.0]).unwrap(), vec![0.5]);
    assert_eq!(group_scores(&[], &[]).unwrap(), [] as [f64; 0]);
}

#[test]
fn majority_score_matches_exact_group_fractions() {
    let rows: Vec<DecisionExample> = (0..60)
        .map(|index| DecisionExample {
            id: index.to_string(),
            request: index.to_string(),
            gold: if index % 10 == 0 {
                "a".to_owned()
            } else {
                "b".to_owned()
            },
            group: (index / 10).to_string(),
        })
        .collect();
    let labels: Vec<String> = rows.iter().map(|row| row.gold.clone()).collect();
    let splits = Splits {
        train: vec![DecisionExample {
            id: "train".to_owned(),
            request: "a".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
        }],
        val: Vec::new(),
        test: rows.clone(),
    };
    let scores: Vec<f64> = labels
        .iter()
        .map(|gold| if gold == "a" { 1.0 } else { 0.0 })
        .collect();
    let constant = Scored {
        scores: group_scores(&rows, &scores).unwrap(),
        predictions: Vec::new(),
    };
    assert_eq!(
        constant.mean(),
        majority_score(&splits, &labels, true).unwrap()
    );
    assert_eq!(
        constant.mean(),
        majority_score(&splits, &labels, false).unwrap()
    );

    let empty_train = Splits {
        train: Vec::new(),
        val: Vec::new(),
        test: rows,
    };
    let error = majority_score(&empty_train, &labels, false).unwrap_err();
    assert!(matches!(error, TargetsError::Contract(_)));
}

#[test]
fn constant_predictor_repeating_one_train_family_cannot_win() {
    let suite = example_suite();
    let candidate = format!("{} Include symbols.", suite.target.text);
    let policy = ConstantPolicy {
        candidate: candidate.clone(),
    };
    let train = [
        make_examples("a", 2, "search_files", ""),
        make_examples("b", 8, "read_file", "one-session"),
    ]
    .concat();
    let splits = Splits {
        train,
        val: make_examples("v", 2, "search_files", ""),
        test: make_examples("t", 6, "search_files", ""),
    };
    let result = gate(&suite, &splits, &policy, &candidate, 0.05).unwrap();
    assert!(result.p_vs_baseline < 0.05);
    assert_eq!(result.decision, "no_improvement");
    assert_eq!(result.test.get("control:majority").copied(), Some(0.0));
    assert_eq!(
        result.test.get("control:group_majority").copied(),
        Some(1.0)
    );
}

#[test]
fn alternatives_ties_follow_json_insertion_order() {
    let raw: Value = serde_json::from_str(
        r#"{
            "target": {
                "kind": "prompt_section",
                "name": "GUIDE",
                "label": "a",
                "text": "Baseline target text."
            },
            "labels": {"a": "(target)", "b": "Other option."},
            "alternatives": {
                "zeta": "zzz unique",
                "alpha": "zzz unique"
            },
            "examples": [
                {"id": "1", "request": "zzz unique", "gold": "a"}
            ]
        }"#,
    )
    .unwrap();
    let suite = parse_suite(&raw).unwrap();
    assert_eq!(
        suite.alternative_order,
        vec!["zeta".to_owned(), "alpha".to_owned()]
    );
    let splits = Splits {
        train: vec![DecisionExample {
            id: "t".to_owned(),
            request: "train request".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
        }],
        val: vec![DecisionExample {
            id: "v".to_owned(),
            request: "zzz unique".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
        }],
        test: vec![DecisionExample {
            id: "s".to_owned(),
            request: "test request".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
        }],
    };
    let report = gate(
        &suite,
        &splits,
        &LexicalPolicy::new(),
        &suite.target.text,
        0.05,
    )
    .unwrap();
    assert_eq!(report.selected_on_val, "alt:zeta");
}

#[test]
fn prompt_section_kind_runs_through_same_contract() {
    let raw = json!({
        "target": {
            "kind": "prompt_section",
            "name": "MEMORY_GUIDANCE",
            "label": "memory",
            "text": "Save durable facts about the user to memory."
        },
        "labels": {
            "memory": "",
            "none": "Ordinary task chatter; nothing to keep."
        },
        "alternatives": {"hand": "Save durable user preferences and facts to memory."},
        "examples": [
            {"id": "0", "request": "remember I prefer tabs", "gold": "memory"},
            {"id": "1", "request": "my name is Ada, keep that", "gold": "memory"},
            {"id": "2", "request": "I always use vim", "gold": "memory"},
            {"id": "3", "request": "note that I live in Paris", "gold": "memory"},
            {"id": "4", "request": "what is 2+2", "gold": "none"},
            {"id": "5", "request": "fix this typo", "gold": "none"},
            {"id": "6", "request": "thanks!", "gold": "none"},
            {"id": "7", "request": "summarize this paragraph", "gold": "none"}
        ]
    });
    let suite = parse_suite(&raw).unwrap();
    let splits = make_splits(&suite).unwrap();
    let candidate = format!("{} Covers: prefer, always.", suite.target.text);
    let report = gate(&suite, &splits, &LexicalPolicy::new(), &candidate, 0.05).unwrap();
    assert!(report.exit_code == IMPROVED || report.exit_code == NO_IMPROVEMENT);
    assert!(report.n_test >= 1);
}
