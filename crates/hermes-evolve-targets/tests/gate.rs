//! Selection gate decisions, controls, grouping, and error paths.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use hermes_evolve_targets::contract::{
    DecisionExample, Splits, Suite, load_suite, make_splits, parse_suite,
};
use hermes_evolve_targets::error::TargetsError;
use hermes_evolve_targets::gate::{
    GateReport, IMPROVED, INVALID, NO_IMPROVEMENT, gate, gate_with_repick, group_scores,
    majority_score, mean_tail,
};
use hermes_evolve_targets::policy::{LexicalPolicy, NO_DECISION, Policy};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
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
            variant: String::new(),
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
        complete: None,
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
            variant: String::new(),
        }],
        val: vec![DecisionExample {
            id: "v".to_owned(),
            request: "needle validation".to_owned(),
            gold: "search_files".to_owned(),
            group: String::new(),
            variant: String::new(),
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
                variant: String::new(),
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
            variant: String::new(),
        }],
        val: Vec::new(),
        test: vec![DecisionExample {
            id: "2".to_owned(),
            request: "beta".to_owned(),
            gold: "a".to_owned(),
            group: "g".to_owned(),
            variant: String::new(),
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
            variant: String::new(),
        })
        .collect();
    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    assert_eq!(
        group_scores(&rows, &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        vec![half.clone()]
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
            variant: String::new(),
        },
        DecisionExample {
            id: "b".to_owned(),
            request: "grep todo!".to_owned(),
            gold: "x".to_owned(),
            group: String::new(),
            variant: String::new(),
        },
    ];
    assert_eq!(group_scores(&normalized, &[1.0, 0.0]).unwrap(), vec![half]);
    assert_eq!(group_scores(&[], &[]).unwrap(), [] as [BigRational; 0]);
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
            variant: String::new(),
        })
        .collect();
    let labels: Vec<String> = rows.iter().map(|row| row.gold.clone()).collect();
    let splits = Splits {
        train: vec![DecisionExample {
            id: "train".to_owned(),
            request: "a".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
            variant: String::new(),
        }],
        val: Vec::new(),
        test: rows.clone(),
    };
    let scores: Vec<f64> = labels
        .iter()
        .map(|gold| if gold == "a" { 1.0 } else { 0.0 })
        .collect();
    let grouped = group_scores(&rows, &scores).unwrap();
    let total = grouped
        .iter()
        .fold(BigRational::zero(), |sum, value| sum + value);
    let constant_mean = total / BigRational::from(BigInt::from(grouped.len()));
    assert_eq!(
        constant_mean.to_f64().unwrap(),
        majority_score(&splits, &labels, true).unwrap()
    );
    assert_eq!(
        constant_mean.to_f64().unwrap(),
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
            variant: String::new(),
        }],
        val: vec![DecisionExample {
            id: "v".to_owned(),
            request: "zzz unique".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
            variant: String::new(),
        }],
        test: vec![DecisionExample {
            id: "s".to_owned(),
            request: "test request".to_owned(),
            gold: "a".to_owned(),
            group: String::new(),
            variant: String::new(),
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

fn scripted_suite() -> Suite {
    let raw = json!({
        "target": {
            "kind": "tool_description",
            "name": "SEARCH",
            "label": "a",
            "text": "Baseline card."
        },
        "labels": {"a": "Baseline card.", "b": "Other card.", "c": "Unused card."},
        "alternatives": {"hand": "Handwritten card."},
        "examples": [
            {"id": "0", "request": "seed a", "gold": "a"},
            {"id": "1", "request": "seed b", "gold": "b"}
        ]
    });
    parse_suite(&raw).unwrap()
}

/// Decides by which arm's card sits under label `a`, then follows its hit set.
struct ByArmPolicy {
    base_text: String,
    alt_text: String,
    evolved_text: String,
    hits: BTreeMap<&'static str, BTreeSet<String>>,
}

impl ByArmPolicy {
    fn new(suite: &Suite, evolved: &str, hits: BTreeMap<&'static str, BTreeSet<String>>) -> Self {
        Self {
            base_text: suite.target.text.clone(),
            alt_text: suite
                .alternatives
                .get("hand")
                .expect("handwritten alternative")
                .clone(),
            evolved_text: evolved.to_owned(),
            hits,
        }
    }
}

impl Policy for ByArmPolicy {
    fn name(&self) -> &'static str {
        "by_arm"
    }

    fn decide(
        &self,
        cards: &BTreeMap<String, String>,
        request: &str,
    ) -> Result<String, TargetsError> {
        let card = cards
            .get("a")
            .ok_or_else(|| TargetsError::Contract("missing card for label a".to_owned()))?;
        let arm = if card == &self.base_text {
            "base"
        } else if card == &self.alt_text {
            "alt"
        } else if card == &self.evolved_text {
            "ev"
        } else {
            return Err(TargetsError::Contract("unknown arm card".to_owned()));
        };
        let hit = self
            .hits
            .get(arm)
            .is_some_and(|requests| requests.contains(request));
        Ok(if hit { "a".to_owned() } else { "b".to_owned() })
    }
}

#[test]
fn exact_rational_val_tie_goes_to_baseline_without_touching_test() {
    let suite = scripted_suite();
    let evolved = "Baseline card. Revised.";
    // Five 3-turn groups (15 requests): baseline scores 3 * (1/3) = 1/5 and
    // evolved scores 1 * (3/3) = 1/5, an exact tie that floats would break.
    let val: Vec<DecisionExample> = (0..5)
        .flat_map(|group| {
            (0..3).map(move |turn| DecisionExample {
                id: format!("v{group}_{turn}"),
                request: format!("val {group} {turn}"),
                gold: "a".to_owned(),
                group: format!("vg{group}"),
                variant: String::new(),
            })
        })
        .collect();
    let test: Vec<DecisionExample> = (0..6)
        .map(|group| DecisionExample {
            id: format!("t{group}"),
            request: format!("test {group}"),
            gold: "a".to_owned(),
            group: format!("tg{group}"),
            variant: String::new(),
        })
        .collect();
    let train = vec![DecisionExample {
        id: "tr".to_owned(),
        request: "train row".to_owned(),
        gold: "b".to_owned(),
        group: "trg".to_owned(),
        variant: String::new(),
    }];
    let base_hits: BTreeSet<String> = (0..3).map(|group| format!("val {group} 0")).collect();
    let mut ev_hits: BTreeSet<String> = (0..3).map(|turn| format!("val 0 {turn}")).collect();
    for example in &test {
        ev_hits.insert(example.request.clone());
    }
    let policy = ByArmPolicy::new(
        &suite,
        evolved,
        BTreeMap::from([
            ("base", base_hits),
            ("alt", BTreeSet::new()),
            ("ev", ev_hits),
        ]),
    );
    let splits = Splits { train, val, test };
    let report = gate(&suite, &splits, &policy, evolved, 0.05).unwrap();
    assert_eq!(report.decision, "no_improvement");
    assert_eq!(report.exit_code, NO_IMPROVEMENT);
    assert_eq!(report.selected_on_val, "baseline");
    assert!(report.test.is_empty());
}

#[test]
fn exact_rational_test_ties_cannot_promote_candidate() {
    for tie_target in ["alt", "majority", "group_majority"] {
        let suite = scripted_suite();
        let evolved = "Baseline card. Revised.";
        let val = vec![DecisionExample {
            id: "v0".to_owned(),
            request: "val win".to_owned(),
            gold: "a".to_owned(),
            group: "vg0".to_owned(),
            variant: String::new(),
        }];
        // Thirteen 3-turn groups (39 requests): evolved scores 6 * (3/3) = 6/13
        // and the tied comparator scores 9 * (2/3) = 6/13 (18/39 == 18/39).
        let test: Vec<DecisionExample> = (0..13)
            .flat_map(|group| {
                (0..3).map(move |turn| {
                    let gold_a = tie_target == "alt" || (group < 9 && turn < 2);
                    DecisionExample {
                        id: format!("t{group}_{turn}"),
                        request: format!("test {group} {turn}"),
                        gold: if gold_a {
                            "a".to_owned()
                        } else {
                            "b".to_owned()
                        },
                        group: format!("tg{group}"),
                        variant: String::new(),
                    }
                })
            })
            .collect();
        let train = if tie_target == "group_majority" {
            // Row majority is 'c' (8 vs 2, scoring 0 on test), while the
            // group-weighted majority is 'a' (2 votes vs 1).
            (0..2)
                .map(|index| DecisionExample {
                    id: format!("tra{index}"),
                    request: format!("train a {index}"),
                    gold: "a".to_owned(),
                    group: format!("tra{index}"),
                    variant: String::new(),
                })
                .chain((0..8).map(|index| DecisionExample {
                    id: format!("trc{index}"),
                    request: format!("train c {index}"),
                    gold: "c".to_owned(),
                    group: "trc_one".to_owned(),
                    variant: String::new(),
                }))
                .collect()
        } else if tie_target == "majority" {
            vec![DecisionExample {
                id: "tra0".to_owned(),
                request: "train a 0".to_owned(),
                gold: "a".to_owned(),
                group: "tra0".to_owned(),
                variant: String::new(),
            }]
        } else {
            vec![DecisionExample {
                id: "trb0".to_owned(),
                request: "train b 0".to_owned(),
                gold: "b".to_owned(),
                group: "trb0".to_owned(),
                variant: String::new(),
            }]
        };
        let mut ev_hits: BTreeSet<String> = BTreeSet::from(["val win".to_owned()]);
        for (index, example) in test.iter().enumerate() {
            let want_correct = index / 3 < 6;
            if (example.gold == "a") == want_correct {
                ev_hits.insert(example.request.clone());
            }
        }
        // The baseline predicts 'a' exactly on the gold-'b' requests, so it
        // scores 0/39 on test.
        let base_hits: BTreeSet<String> = test
            .iter()
            .filter(|example| example.gold == "b")
            .map(|example| example.request.clone())
            .collect();
        let alt_hits: BTreeSet<String> = if tie_target == "alt" {
            (0..9)
                .flat_map(|group| (0..2).map(move |turn| format!("test {group} {turn}")))
                .collect()
        } else {
            base_hits.clone()
        };
        let policy = ByArmPolicy::new(
            &suite,
            evolved,
            BTreeMap::from([("base", base_hits), ("alt", alt_hits), ("ev", ev_hits)]),
        );
        let splits = Splits { train, val, test };
        let report = gate(&suite, &splits, &policy, evolved, 0.05).unwrap();
        assert!(report.p_vs_baseline < 0.05);
        assert_eq!(report.decision, "no_improvement");
        assert_eq!(report.exit_code, NO_IMPROVEMENT);
        let round_tripped: GateReport =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(round_tripped.decision, "no_improvement");
    }
}

#[test]
fn paired_permutation_preserves_equal_fractional_group_steps() {
    let suite = scripted_suite();
    let evolved = "Baseline card. Revised.";
    let train = vec![DecisionExample {
        id: "tr".to_owned(),
        request: "train b".to_owned(),
        gold: "b".to_owned(),
        group: "trg".to_owned(),
        variant: String::new(),
    }];
    let val = vec![DecisionExample {
        id: "v0".to_owned(),
        request: "val win".to_owned(),
        gold: "a".to_owned(),
        group: "vg0".to_owned(),
        variant: String::new(),
    }];
    // Six 3-turn conversations: five gains (2/3 -> 3/3, +1/3) and one loss
    // (1/3 -> 0/3, -1/3). All six nonzero differences share the magnitude
    // 1/3, so the exact p-value is (1 + 6) / 64 = 7/64 > 0.05.
    let test: Vec<DecisionExample> = (0..6)
        .flat_map(|group| {
            (0..3).map(move |turn| DecisionExample {
                id: format!("t{group}_{turn}"),
                request: format!("test {group} {turn}"),
                gold: "a".to_owned(),
                group: format!("tg{group}"),
                variant: String::new(),
            })
        })
        .collect();
    let mut base_hits: BTreeSet<String> = (0..5)
        .flat_map(|group| (0..2).map(move |turn| format!("test {group} {turn}")))
        .collect();
    base_hits.insert("test 5 0".to_owned());
    let ev_hits: BTreeSet<String> = ["val win".to_owned()]
        .into_iter()
        .chain((0..5).flat_map(|group| (0..3).map(move |turn| format!("test {group} {turn}"))))
        .collect();
    let policy = ByArmPolicy::new(
        &suite,
        evolved,
        BTreeMap::from([
            ("base", base_hits),
            ("alt", BTreeSet::new()),
            ("ev", ev_hits),
        ]),
    );
    let splits = Splits { train, val, test };
    let report = gate(&suite, &splits, &policy, evolved, 0.05).unwrap();
    assert_eq!(report.p_vs_baseline, 7.0 / 64.0);
    assert_eq!(report.decision, "no_improvement");
    assert_eq!(report.exit_code, NO_IMPROVEMENT);
    assert!(
        report
            .reasons
            .iter()
            .any(|reason| reason.contains("not significant"))
    );
}

fn quick_binomial(n: usize, k: usize) -> BigInt {
    let mut value = BigInt::one();
    for step in 0..k {
        value = value * BigInt::from(n - step) / BigInt::from(step + 1);
    }
    value
}

fn integer_rational(value: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(value), BigInt::from(denominator))
}

#[test]
fn exact_two_magnitude_tail_matches_both_sides_of_the_cutoff() {
    for (partial, full, x, y) in [(5_usize, 52_usize, 1_usize, 33_usize), (12, 46, 0, 32)] {
        let mut changes = vec![1_i64; x];
        changes.extend(vec![-1; partial - x]);
        changes.extend(vec![2; y]);
        changes.extend(vec![-2; full - y]);
        let mut hits = BigInt::zero();
        for partial_wins in 0..=partial {
            for full_wins in 0..=full {
                if partial_wins + 2 * full_wins >= x + 2 * y {
                    hits += quick_binomial(partial, partial_wins) * quick_binomial(full, full_wins);
                }
            }
        }
        let expected = BigRational::new(hits, BigInt::one() << changes.len())
            .to_f64()
            .unwrap();
        for order in [changes.clone(), changes.iter().rev().copied().collect()] {
            let before: Vec<BigRational> = order
                .iter()
                .map(|value| integer_rational((-*value).max(0), 2))
                .collect();
            let after: Vec<BigRational> = order
                .iter()
                .map(|value| integer_rational((*value).max(0), 2))
                .collect();
            assert_eq!(mean_tail(&before, &after).unwrap(), expected);
        }
    }
}

#[test]
fn exact_mean_tail_counts_ties_and_both_signs() {
    for first in -2_i64..=2 {
        for second in -2_i64..=2 {
            for third in -2_i64..=2 {
                for fourth in -2_i64..=2 {
                    let deltas = [first, second, third, fourth];
                    let observed: i64 = deltas.iter().sum();
                    let mut hits = 0_usize;
                    for mask in 0_u8..16 {
                        let total: i64 = deltas
                            .iter()
                            .enumerate()
                            .map(|(index, value)| {
                                if mask & (1 << index) == 0 {
                                    *value
                                } else {
                                    -*value
                                }
                            })
                            .sum();
                        if total >= observed {
                            hits += 1;
                        }
                    }
                    let before = vec![BigRational::zero(); 4];
                    let after: Vec<BigRational> = deltas
                        .iter()
                        .map(|value| integer_rational(*value, 3))
                        .collect();
                    assert_eq!(
                        mean_tail(&before, &after).unwrap(),
                        f64_from_usize(hits) / 16.0
                    );
                }
            }
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn f64_from_usize(value: usize) -> f64 {
    value as f64
}

#[test]
fn improving_one_row_does_not_lose_significance_on_a_small_grid() {
    let mut deltas = [
        -7_i64, 10, -10, 3, -1, 10, -7, 0, -1, 7, -1, 10, 10, 7, 10, -6, 10, 10,
    ];
    let before: Vec<BigRational> = deltas
        .iter()
        .map(|value| integer_rational((-*value).max(0), 10))
        .collect();
    for (wins, expected) in [
        (0_i64, 0.049_613_952_636_718_75),
        (1, 0.047_573_089_599_609_375),
    ] {
        deltas[7] = wins;
        let after: Vec<BigRational> = before
            .iter()
            .zip(deltas)
            .map(|(base, delta)| base + integer_rational(delta, 10))
            .collect();
        assert_eq!(mean_tail(&before, &after).unwrap(), expected);
        let reversed_before: Vec<BigRational> = before.iter().rev().cloned().collect();
        let reversed_after: Vec<BigRational> = after.iter().rev().cloned().collect();
        assert_eq!(
            mean_tail(&reversed_before, &reversed_after).unwrap(),
            expected
        );
    }
}

#[test]
fn group_scale_and_direction_do_not_change_exact_eligibility() {
    let effects = [vec![-3_i64; 50], vec![3; 62], vec![-1; 46], vec![1; 66]].concat();
    let combinations: Vec<BigInt> = (0..=112).map(|index| quick_binomial(112, index)).collect();
    for (sign, limit) in [(1_i64, 196_usize), (-1, 252)] {
        let mut numerator = BigInt::zero();
        for ones in 0..=112 {
            for threes in 0..=112 {
                if ones + 3 * threes <= limit {
                    let Some(left) = combinations.get(ones) else {
                        continue;
                    };
                    let Some(right) = combinations.get(threes) else {
                        continue;
                    };
                    numerator += left * right;
                }
            }
        }
        let expected = BigRational::new(numerator, BigInt::one() << 224)
            .to_f64()
            .unwrap();
        for unit in [(2_i64, 11_i64), (3, 11), (1, 4097)] {
            let unit = integer_rational(unit.0, unit.1);
            let deltas: Vec<BigRational> = effects
                .iter()
                .map(|value| &unit * integer_rational(sign * *value, 1))
                .collect();
            let before = vec![BigRational::zero(); 224];
            assert_eq!(mean_tail(&before, &deltas).unwrap(), expected);
            let reversed: Vec<BigRational> = deltas.iter().rev().cloned().collect();
            assert_eq!(mean_tail(&before, &reversed).unwrap(), expected);
        }
    }
}

#[test]
fn other_magnitudes_keep_the_shared_grader() {
    let cases = [
        vec![integer_rational(4096, 4097), integer_rational(-1, 1)]
            .into_iter()
            .cycle()
            .take(22)
            .collect::<Vec<_>>(),
        (0..100)
            .flat_map(|_| {
                [
                    integer_rational(1000, 1),
                    integer_rational(-999, 1),
                    integer_rational(3, 1),
                ]
            })
            .collect(),
        std::iter::once(integer_rational(1, 1))
            .chain(std::iter::repeat_n(integer_rational(2, 1), 260))
            .chain(std::iter::repeat_n(integer_rational(-2, 1), 252))
            .collect(),
    ];
    for deltas in cases {
        let before = vec![BigRational::zero(); deltas.len()];
        let expected =
            paired_permutation_pvalue_exact(&before, &deltas, PairedPermutationOptions::default())
                .unwrap();
        assert_eq!(mean_tail(&before, &deltas).unwrap(), expected);
    }
}

#[derive(Clone, Debug)]
struct VariantCase {
    baseline: Vec<bool>,
    evolved: Vec<bool>,
    alternative: Vec<bool>,
}

impl VariantCase {
    fn new(baseline: &[bool], evolved: &[bool]) -> Self {
        Self {
            baseline: baseline.to_vec(),
            evolved: evolved.to_vec(),
            alternative: vec![false; baseline.len()],
        }
    }

    fn with_alternative(baseline: &[bool], evolved: &[bool], alternative: &[bool]) -> Self {
        Self {
            baseline: baseline.to_vec(),
            evolved: evolved.to_vec(),
            alternative: alternative.to_vec(),
        }
    }
}

struct VariantPolicy {
    table: BTreeMap<String, (String, BTreeMap<String, bool>)>,
    seen: RefCell<Vec<String>>,
}

impl Policy for VariantPolicy {
    fn name(&self) -> &'static str {
        "variant"
    }

    fn decide(
        &self,
        cards: &BTreeMap<String, String>,
        request: &str,
    ) -> Result<String, TargetsError> {
        self.seen.borrow_mut().push(request.to_owned());
        let Some((gold, passed)) = self.table.get(request) else {
            return Err(TargetsError::Contract("unscripted request".to_owned()));
        };
        let Some(card) = cards.get("label0") else {
            return Err(TargetsError::Contract("missing target card".to_owned()));
        };
        Ok(if passed.get(card).copied().unwrap_or(false) {
            gold.clone()
        } else {
            NO_DECISION.to_owned()
        })
    }
}

fn all_variant_parts(cases: &[VariantCase]) -> BTreeMap<&'static str, Vec<VariantCase>> {
    BTreeMap::from([
        ("train", cases.to_vec()),
        ("val", cases.to_vec()),
        ("test", cases.to_vec()),
    ])
}

fn build_variant_suite<F>(
    outcomes: &BTreeMap<&'static str, Vec<VariantCase>>,
    required: Option<Vec<&str>>,
    golds: F,
) -> (Suite, Splits, VariantPolicy)
where
    F: Fn(usize, usize) -> String,
{
    let names: Vec<String> = required.as_ref().map_or_else(
        || vec!["old".to_owned(), "new".to_owned()],
        |items| items.iter().map(|item| (*item).to_owned()).collect(),
    );
    let mut table = BTreeMap::new();
    let mut parts: BTreeMap<&str, Vec<DecisionExample>> = BTreeMap::new();
    for part in ["train", "val", "test"] {
        let Some(cases) = outcomes.get(part) else {
            continue;
        };
        let mut rows = Vec::new();
        for (case_index, case) in cases.iter().enumerate() {
            for (variant_index, variant) in names.iter().enumerate() {
                let request = format!("{part} scenario {case_index} {variant}");
                let gold = golds(case_index, variant_index);
                let mut passed = BTreeMap::new();
                passed.insert(
                    "baseline".to_owned(),
                    case.baseline.get(variant_index).copied().unwrap_or(false),
                );
                passed.insert(
                    "evolved".to_owned(),
                    case.evolved.get(variant_index).copied().unwrap_or(false),
                );
                passed.insert(
                    "alternative".to_owned(),
                    case.alternative
                        .get(variant_index)
                        .copied()
                        .unwrap_or(false),
                );
                table.insert(request.clone(), (gold.clone(), passed));
                rows.push(DecisionExample {
                    id: format!("{part}-{case_index}-{variant}"),
                    request,
                    gold,
                    group: format!("{part}-{case_index:02}"),
                    variant: variant.clone(),
                });
            }
        }
        parts.insert(part, rows);
    }
    let mut cards = BTreeMap::new();
    cards.insert("label0".to_owned(), "baseline".to_owned());
    for index in 1..7 {
        cards.insert(format!("label{index}"), format!("card{index}"));
    }
    let suite = Suite {
        target: hermes_evolve_targets::contract::Target {
            kind: "prompt_section".to_owned(),
            name: "variant".to_owned(),
            label: "label0".to_owned(),
            text: "baseline".to_owned(),
            max_chars: 600,
            max_growth: 1.0,
            protected: Vec::new(),
        },
        cards,
        alternatives: BTreeMap::from([("alt".to_owned(), "alternative".to_owned())]),
        alternative_order: vec!["alt".to_owned()],
        examples: parts.values().flatten().cloned().collect(),
        seed: 0,
        train_ratio: 0.5,
        val_ratio: 0.25,
        required_variants: required.map(|items| {
            items
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<String>>()
        }),
    };
    let splits = Splits {
        train: parts.remove("train").unwrap_or_default(),
        val: parts.remove("val").unwrap_or_default(),
        test: parts.remove("test").unwrap_or_default(),
    };
    (
        suite,
        splits,
        VariantPolicy {
            table,
            seen: RefCell::new(Vec::new()),
        },
    )
}

fn default_variant_gold(case: usize, _variant: usize) -> String {
    format!("label{}", case % 7)
}

const BOTH: [bool; 2] = [true, true];
const NEITHER: [bool; 2] = [false, false];
const NEW: [bool; 2] = [false, true];
const OLD: [bool; 2] = [true, false];
const BOTH_THREE: [bool; 3] = [true, true, true];
const NEITHER_THREE: [bool; 3] = [false, false, false];

#[test]
fn required_variants_add_a_complete_scenario_gate() {
    let repeated = |baseline: &[bool], evolved: &[bool], count: usize| {
        (0..count)
            .map(|_| VariantCase::new(baseline, evolved))
            .collect::<Vec<_>>()
    };
    let scenario_sets = [
        [repeated(&NEITHER, &NEW, 12), repeated(&BOTH, &NEW, 2)].concat(),
        [repeated(&NEITHER, &NEW, 12), repeated(&BOTH, &BOTH, 2)].concat(),
        repeated(&OLD, &NEW, 14),
        [repeated(&NEITHER, &BOTH, 12), repeated(&BOTH, &BOTH, 2)].concat(),
        [repeated(&NEITHER, &NEITHER, 12), repeated(&BOTH, &BOTH, 2)].concat(),
    ];
    let expected = [
        ("improved", "no_improvement"),
        ("improved", "no_improvement"),
        ("no_improvement", "no_improvement"),
        ("improved", "improved"),
        ("no_improvement", "no_improvement"),
    ];
    for (scenarios, &(default_decision, required_decision)) in scenario_sets.iter().zip(&expected) {
        let (plain_suite, plain_splits, plain_policy) =
            build_variant_suite(&all_variant_parts(scenarios), None, default_variant_gold);
        let plain = gate(&plain_suite, &plain_splits, &plain_policy, "evolved", 0.05).unwrap();
        let (suite, splits, policy) = build_variant_suite(
            &all_variant_parts(scenarios),
            Some(vec!["old", "new"]),
            default_variant_gold,
        );
        let required = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
        assert_eq!(plain.decision, default_decision);
        assert_eq!(
            required.decision, required_decision,
            "{:?}",
            required.reasons
        );
        assert_eq!(required.val, plain.val);
        if required.decision == "improved" {
            assert_eq!(required.test, plain.test);
            assert_eq!(required.p_vs_baseline, plain.p_vs_baseline);
            let complete = required.complete.unwrap();
            assert_eq!(complete.n_before, Some(2));
            assert_eq!(complete.n_after, Some(14));
            assert_eq!(complete.gained.as_ref().map(Vec::len), Some(12));
            assert_eq!(complete.lost.as_ref().map(Vec::len), Some(0));
            assert_eq!(complete.p_vs_baseline, Some(2_f64.powi(-12)));
        }
    }
}

#[test]
fn mean_stays_mandatory_when_complete_scenarios_rise() {
    let mut cases = Vec::new();
    for _ in 0..6 {
        cases.push(VariantCase::new(&[true, true, false], &[true, true, true]));
    }
    for _ in 0..5 {
        cases.push(VariantCase::new(
            &[true, true, false],
            &[false, false, false],
        ));
    }
    let (suite, splits, policy) = build_variant_suite(
        &all_variant_parts(&cases),
        Some(vec!["a", "b", "c"]),
        default_variant_gold,
    );
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    let complete = report.complete.unwrap();
    assert!(
        complete.val["evolved"] > complete.val["baseline"],
        "{complete:?}"
    );
    assert_eq!(report.selected_on_val, "baseline");
    assert_eq!(report.decision, "no_improvement");

    let win = vec![VariantCase::new(&NEITHER_THREE, &BOTH_THREE); 11];
    let trade = cases.clone();
    let (suite, splits, policy) = build_variant_suite(
        &BTreeMap::from([
            ("train", win.clone()),
            ("val", win.clone()),
            ("test", trade),
        ]),
        Some(vec!["a", "b", "c"]),
        default_variant_gold,
    );
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    assert_eq!(
        report
            .complete
            .as_ref()
            .map(|complete| complete.p_vs_baseline),
        Some(Some(1.0 / 64.0))
    );
    assert!(
        !report
            .reasons
            .iter()
            .any(|reason| reason.contains("complet"))
    );
    assert!(
        report
            .reasons
            .iter()
            .any(|reason| reason.contains("test: evolved does not beat baseline"))
    );
    assert_eq!(report.exit_code, NO_IMPROVEMENT);
}

#[test]
fn complete_scenario_checks_apply_on_each_split() {
    let win = vec![VariantCase::new(&NEITHER, &BOTH); 14];
    let mut trade = vec![VariantCase::new(&NEITHER, &NEW); 12];
    trade.extend(vec![VariantCase::new(&BOTH, &NEW); 2]);
    let (suite, splits, policy) = build_variant_suite(
        &BTreeMap::from([
            ("train", win.clone()),
            ("val", trade.clone()),
            ("test", win.clone()),
        ]),
        Some(vec!["old", "new"]),
        default_variant_gold,
    );
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    assert!(
        report
            .reasons
            .contains(&"val: evolved does not complete more scenarios than baseline".to_owned())
    );
    assert!(report.test.is_empty());
    assert!(
        !policy
            .seen
            .borrow()
            .iter()
            .any(|request| request.starts_with("test "))
    );

    let (suite, splits, policy) = build_variant_suite(
        &BTreeMap::from([("train", win.clone()), ("val", win), ("test", trade)]),
        Some(vec!["old", "new"]),
        default_variant_gold,
    );
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    assert!(report.p_vs_baseline < 0.05);
    assert_eq!(report.decision, "no_improvement");
    assert!(
        report
            .reasons
            .contains(&"test: evolved does not complete more scenarios than baseline".to_owned())
    );
    assert_eq!(
        report.complete.and_then(|complete| complete.lost),
        Some(vec!["test-12".to_owned(), "test-13".to_owned()])
    );
}

#[test]
fn complete_gain_must_itself_be_significant() {
    let mut cases = vec![VariantCase::new(&NEITHER, &NEW); 10];
    cases.extend(vec![VariantCase::new(&NEITHER, &BOTH); 4]);
    let (suite, splits, policy) = build_variant_suite(
        &all_variant_parts(&cases),
        Some(vec!["old", "new"]),
        default_variant_gold,
    );
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    assert_eq!(report.p_vs_baseline, 2_f64.powi(-14));
    assert_eq!(
        report.reasons,
        vec!["test complete-scenario gain not significant (p=0.0625 >= 0.05)".to_owned()]
    );
}

#[test]
fn alternative_completing_more_scenarios_blocks_promotion() {
    let win = vec![VariantCase::new(&NEITHER, &BOTH); 14];
    let mut cells = Vec::new();
    for index in 0..14 {
        let evolved = if index >= 6 { BOTH } else { NEW };
        let alternative = if index < 9 { BOTH } else { NEITHER };
        cells.push(VariantCase::with_alternative(
            &NEITHER,
            &evolved,
            &alternative,
        ));
    }
    for split in ["val", "test"] {
        let outcomes = if split == "val" {
            BTreeMap::from([
                ("train", win.clone()),
                ("val", cells.clone()),
                ("test", win.clone()),
            ])
        } else {
            BTreeMap::from([
                ("train", win.clone()),
                ("val", win.clone()),
                ("test", cells.clone()),
            ])
        };
        let (suite, splits, policy) =
            build_variant_suite(&outcomes, Some(vec!["old", "new"]), default_variant_gold);
        let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
        assert_eq!(report.selected_on_val, "evolved");
        assert_eq!(
            report.reasons,
            vec![format!(
                "{split}: evolved does not complete more scenarios than alt:alt"
            )]
        );
    }
}

#[test]
fn constant_label_controls_cover_complete_scenarios() {
    let golds = |case: usize, variant: usize| {
        if case < 8 {
            "label1".to_owned()
        } else {
            format!("label{}", 2 + (case + variant) % 5)
        }
    };
    let cases = (0..20)
        .map(|index| {
            let evolved = if index < 7 { BOTH } else { NEW };
            VariantCase::new(&NEITHER, &evolved)
        })
        .collect::<Vec<_>>();
    let (suite, splits, policy) =
        build_variant_suite(&all_variant_parts(&cases), Some(vec!["old", "new"]), golds);
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    assert!(report.test["evolved"] > report.test["control:majority"]);
    assert_eq!(report.test["control:majority"], 0.4);
    assert_eq!(report.test["control:group_majority"], 0.4);
    let complete = report.complete.unwrap();
    assert_eq!(complete.test["control:complete_majority"], 0.4);
    assert_eq!(
        report.reasons,
        vec![
            "test: evolved does not complete more scenarios than control:complete_majority"
                .to_owned()
        ]
    );
}

#[test]
fn mean_majority_control_still_rejects_a_constant_answer() {
    let golds = |case: usize, variant: usize| {
        if case < 12 {
            "label1".to_owned()
        } else {
            format!("label{}", 2 + (case + variant) % 5)
        }
    };
    let cases = (0..20)
        .map(|index| VariantCase::new(&NEITHER, if index < 12 { &BOTH } else { &NEITHER }))
        .collect::<Vec<_>>();
    let (suite, splits, policy) =
        build_variant_suite(&all_variant_parts(&cases), Some(vec!["old", "new"]), golds);
    let report = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap();
    assert!(
        report
            .reasons
            .contains(&"test: evolved does not beat the majority-label control".to_owned())
    );
}

#[test]
fn gate_requires_original_scenario_membership() {
    let cases = vec![VariantCase::new(&NEITHER, &BOTH); 14];
    for omit in [true, false] {
        let (suite, mut splits, policy) = build_variant_suite(
            &all_variant_parts(&cases),
            Some(vec!["old", "new"]),
            default_variant_gold,
        );
        if omit {
            splits.test.drain(..2);
        } else {
            let first = splits.test[0].clone();
            let third = splits.test[2].clone();
            splits.test[0].group.clone_from(&third.group);
            splits.test[2].group.clone_from(&first.group);
        }
        let error = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap_err();
        assert!(matches!(error, TargetsError::Contract(_)));
        assert!(error.to_string().contains("suite examples"));
        assert!(policy.seen.borrow().is_empty());
    }
}

#[test]
fn gate_rechecks_hand_built_rosters() {
    let cases = vec![VariantCase::new(&NEITHER, &BOTH); 14];
    let (suite, mut splits, policy) = build_variant_suite(
        &all_variant_parts(&cases),
        Some(vec!["old", "new"]),
        default_variant_gold,
    );
    splits.test.pop();
    let error = gate(&suite, &splits, &policy, "evolved", 0.05).unwrap_err();
    assert!(matches!(error, TargetsError::Contract(_)));
    assert!(error.to_string().contains("missing variants"));
}

#[test]
fn gate_repick_scores_the_selected_text_afresh() {
    let cases = vec![VariantCase::new(&NEITHER, &BOTH); 14];
    let (suite, splits, policy) = build_variant_suite(
        &all_variant_parts(&cases),
        Some(vec!["old", "new"]),
        default_variant_gold,
    );
    let mut replays = 0_usize;
    let report = gate_with_repick(&suite, &splits, &policy, "baseline", 0.05, |rivals| {
        replays += 1;
        assert_eq!(rivals.len(), 1);
        assert_eq!(rivals[0].len(), splits.val.len());
        Ok("evolved".to_owned())
    })
    .unwrap();
    assert_eq!(replays, 1);
    assert_eq!(report.evolved_text, "evolved");
    assert_eq!(report.decision, "improved", "{:?}", report.reasons);
}

#[test]
fn two_condition_tail_rejects_excessive_unit_counts() {
    let error = hermes_evolve_targets::gate::two_condition_tail(513, 0, 1).unwrap_err();
    assert!(matches!(error, TargetsError::Contract(_)));
    let overflow = hermes_evolve_targets::gate::two_condition_tail(usize::MAX, 1, 1).unwrap_err();
    assert!(matches!(overflow, TargetsError::Contract(_)));
}
