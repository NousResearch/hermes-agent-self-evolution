//! Strict judge decimals, adapter failure accounting, and exact holdout scores.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

use std::cell::RefCell;
use std::rc::Rc;

use hermes_evolve_gates::error::GatesError;
use hermes_evolve_gates::fitness::{FitnessScore, ScoreValue, parse_score};
use hermes_evolve_gates::heuristic_ratio;
use hermes_evolve_gates::judge::{
    JudgeAdapter, JudgeCompletion, JudgeRequest, JudgeResult, LLMJudge, RubricJudge,
    score_judge_result,
};
use hermes_evolve_gates::metric::{GoldExample, Prediction, make_skill_metric_holdout};
use hermes_evolve_gates::{EvolutionConfig, Result};

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

fn completion(
    adapter: JudgeAdapter,
    correctness: &str,
    procedure: &str,
    conciseness: &str,
) -> String {
    match adapter {
        JudgeAdapter::Json => format!(
            "{{\"correctness\":{correctness},\"procedure_following\":{procedure},\"conciseness\":{conciseness},\"feedback\":\"ok\"}}"
        ),
        JudgeAdapter::Xml => format!(
            "[[ ## correctness ## ]]\n{correctness}\n\n[[ ## procedure_following ## ]]\n{procedure}\n\n[[ ## conciseness ## ]]\n{conciseness}\n\n[[ ## feedback ## ]]\nok"
        ),
    }
}

fn score(
    adapter: JudgeAdapter,
    correctness: &str,
    procedure: &str,
    conciseness: &str,
) -> Result<FitnessScore> {
    let parsed = adapter.parse(&completion(adapter, correctness, procedure, conciseness))?;
    score_judge_result(&parsed, None, None)
}

#[test]
fn judge_accepts_exact_decimals_in_xml_and_json_before_coercion() {
    for adapter in [JudgeAdapter::Xml, JudgeAdapter::Json] {
        assert_eq!(JudgeAdapter::default(), JudgeAdapter::Xml);
        let (zero, one, three_quarters) = match adapter {
            JudgeAdapter::Json => ("0", "1", "\"0.75\""),
            JudgeAdapter::Xml => ("0", "1", "0.75"),
        };
        let accepted = score(adapter, zero, one, three_quarters).unwrap();
        assert_close(accepted.composite(), 0.45);
        assert_eq!(accepted.feedback, "ok");

        let quoted = match adapter {
            JudgeAdapter::Json => "\"\\\" 0.75 \\\"\"",
            JudgeAdapter::Xml => "\" 0.75 \"",
        };
        assert_close(score(adapter, zero, one, quoted).unwrap().composite(), 0.45);

        let underscored = match adapter {
            JudgeAdapter::Json => "\"0.7_5\"",
            JudgeAdapter::Xml => "0.7_5",
        };
        assert_close(
            score(adapter, zero, one, underscored).unwrap().composite(),
            0.45,
        );
        let exponent = match adapter {
            JudgeAdapter::Json => "\"7_5e-2\"",
            JudgeAdapter::Xml => "7_5e-2",
        };
        assert_close(
            score(adapter, zero, one, exponent).unwrap().composite(),
            0.45,
        );
    }
}

#[test]
fn judge_rejects_misplaced_underscores_and_non_ascii_digits() {
    for adapter in [JudgeAdapter::Xml, JudgeAdapter::Json] {
        for bad in [
            "_0.75", "0.75_", "0__75", "0.7__5", "0_.75", "0._75", "0.75e_1", "0.75e1_",
        ] {
            let value = match adapter {
                JudgeAdapter::Json => format!("\"{bad}\""),
                JudgeAdapter::Xml => bad.to_owned(),
            };
            assert_eq!(
                score(adapter, "0", "1", &value).unwrap_err(),
                GatesError::Value("Judge dimensions must be numeric".to_owned())
            );
        }
    }
    assert_eq!(
        score(JudgeAdapter::Xml, "0", "1", "0.٧٥").unwrap_err(),
        GatesError::Value("Judge dimensions must be numeric".to_owned())
    );
}

#[test]
fn every_judge_dimension_rejects_booleans_rounding_boundaries_and_malformed_scores() {
    for adapter in [JudgeAdapter::Xml, JudgeAdapter::Json] {
        for field in 0..3 {
            let invalid_json = [
                "true",
                "false",
                "\"true\"",
                "\"false\"",
                "1.00000000000000001",
                "-1e-400",
                "NaN",
                "Infinity",
                "RAW",
            ];
            let invalid_xml = [
                "True",
                "False",
                "true",
                "false",
                "1.00000000000000001",
                "-1e-400",
                "NaN",
                "Infinity",
                "RAW",
            ];
            let invalid = match adapter {
                JudgeAdapter::Json => &invalid_json[..],
                JudgeAdapter::Xml => &invalid_xml[..],
            };
            for bad in invalid {
                let mut fields = match adapter {
                    JudgeAdapter::Json => ["0", "1", "\"0.75\""],
                    JudgeAdapter::Xml => ["0", "1", "0.75"],
                };
                fields[field] = bad;
                let error = score(adapter, fields[0], fields[1], fields[2]).unwrap_err();
                assert!(!error.to_string().contains(bad), "leaked {bad}: {error}");
            }
        }
    }
    assert_close(parse_score(true), 1.0);
    assert_close(parse_score("8/10"), 0.8);
}

#[test]
fn direct_judge_results_cannot_sneak_boolean_or_non_finite_dimensions_through() {
    let base = JudgeResult {
        correctness: ScoreValue::Number(0.5),
        procedure_following: ScoreValue::Number(0.5),
        conciseness: ScoreValue::Number(0.5),
        feedback: None,
    };
    for invalid in [
        ScoreValue::Bool(true),
        ScoreValue::Bool(false),
        ScoreValue::Text("true".to_owned()),
        ScoreValue::Text("-1e-400".to_owned()),
        ScoreValue::Text("1.00000000000000001".to_owned()),
    ] {
        let result = JudgeResult {
            correctness: invalid,
            ..base.clone()
        };
        assert!(score_judge_result(&result, None, None).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = JudgeResult {
            procedure_following: ScoreValue::Number(value),
            ..base.clone()
        };
        assert_eq!(
            score_judge_result(&result, None, None).unwrap_err(),
            GatesError::Value("Judge dimensions must be in [0, 1]".to_owned())
        );
    }
}

#[derive(Clone)]
struct SharedCompletion {
    adapter: JudgeAdapter,
    text: Rc<RefCell<String>>,
}

impl SharedCompletion {
    fn new(adapter: JudgeAdapter, text: impl Into<String>) -> Self {
        Self {
            adapter,
            text: Rc::new(RefCell::new(text.into())),
        }
    }

    fn set(&self, text: impl Into<String>) {
        *self.text.borrow_mut() = text.into();
    }
}

impl RubricJudge for SharedCompletion {
    fn evaluate(&self, _request: &JudgeRequest<'_>) -> Result<JudgeResult> {
        self.adapter.parse(&self.text.borrow())
    }
}

#[test]
fn invalid_json_enters_the_adapter_ledger_without_raw_response_text() {
    let private_marker = "private-invalid-reply";
    let completions = [
        private_marker.to_owned(),
        "[]".to_owned(),
        "{\"correctness\":0,\"correctness\":1,\"procedure_following\":1,\"conciseness\":0.5,\"feedback\":\"private\"}"
            .to_owned(),
        "{\"correctness\":0,\"procedure_following\":1,\"conciseness\":0.5,\"feedback\":\"ok\",\"extra\":{\"x\":1,\"x\":2}}"
            .to_owned(),
    ];
    for raw in completions {
        let judge = LLMJudge::new(
            EvolutionConfig::default(),
            JudgeCompletion::new(raw, JudgeAdapter::Json),
        );
        let error = judge
            .score("task", "rubric", "answer", None, None)
            .unwrap_err();
        assert_eq!(error.kind(), "AdapterParseError");
        assert_eq!(error.to_string(), "AdapterParseError: [omitted]");
        assert!(!error.to_string().contains(private_marker));
        assert!(judge.failed());
        assert_eq!(judge.adapter_failures(), 1);
    }
}

#[test]
fn fenced_json_is_accepted_and_failure_latches_survive_later_success() {
    let good = completion(JudgeAdapter::Json, "0", "1", "\"0.75\"");
    let shared = SharedCompletion::new(JudgeAdapter::Json, "private-invalid-reply");
    let judge = LLMJudge::new(EvolutionConfig::default(), shared.clone());
    let error = judge
        .score("task", "rubric", "answer", None, None)
        .unwrap_err();
    assert_eq!(error.kind(), "AdapterParseError");
    assert_eq!(judge.adapter_failures(), 1);
    shared.set(format!("```json\n{good}\n```"));
    assert_close(
        judge
            .score("task", "rubric", "answer", None, None)
            .unwrap()
            .composite(),
        0.45,
    );
    assert!(judge.failed());
    assert_eq!(judge.adapter_failures(), 1);

    shared.set(completion(JudgeAdapter::Json, "true", "1", "1"));
    let rejected = judge
        .score("task", "rubric", "answer", None, None)
        .unwrap_err();
    assert_eq!(rejected.kind(), "ValueError");
    assert_eq!(judge.adapter_failures(), 1);
}

#[test]
fn rejected_judge_grades_set_the_sticky_failed_flag() {
    let judge = LLMJudge::new(
        EvolutionConfig::default(),
        JudgeCompletion::new(
            completion(JudgeAdapter::Xml, "0", "1", "1.00000000000000001"),
            JudgeAdapter::Xml,
        ),
    );
    assert!(!judge.failed());
    assert!(judge.score("task", "rubric", "answer", None, None).is_err());
    assert!(judge.failed());
    assert_eq!(judge.adapter_failures(), 0);
}

#[test]
fn holdout_composite_is_exact_and_clamps_only_after_decimal_arithmetic() {
    let score = FitnessScore {
        correctness: 0.0,
        procedure_following: 1.0,
        conciseness: 0.75,
        length_penalty: 0.0,
        feedback: String::new(),
    };
    assert_eq!(score.holdout_composite().unwrap().to_string(), "0.45");

    let exact = FitnessScore {
        correctness: 0.1,
        procedure_following: 0.2,
        conciseness: 0.3,
        length_penalty: 0.0,
        feedback: String::new(),
    };
    assert_eq!(exact.holdout_composite().unwrap().to_string(), "0.17");
    assert_eq!(
        exact.holdout_composite().unwrap(),
        exact.holdout_composite().unwrap()
    );

    let clamped = FitnessScore {
        length_penalty: 2.0,
        ..score.clone()
    };
    assert_eq!(clamped.holdout_composite().unwrap().to_string(), "0");
    let non_finite = FitnessScore {
        correctness: f64::NAN,
        ..score
    };
    assert!(non_finite.holdout_composite().is_err());
}

#[test]
fn holdout_metric_is_exact_and_refuses_ordinary_float_scoring() {
    let judge = LLMJudge::new(
        EvolutionConfig::default(),
        JudgeCompletion::new(
            completion(JudgeAdapter::Xml, "0", "1", "0.75"),
            JudgeAdapter::Xml,
        ),
    );
    let metric = make_skill_metric_holdout(Some(judge), None, None);
    let gold = GoldExample::new("task", "rubric");
    let prediction = Prediction::new("answer");
    assert_eq!(
        metric
            .holdout_score(&gold, &prediction)
            .unwrap()
            .to_string(),
        "0.45"
    );
    assert!(metric.score(&gold, &prediction).is_err());
    assert!(metric.evaluate(&gold, &prediction).is_err());
    // A judge-less holdout metric preserves exact keyword ratios instead.
    assert_eq!(
        make_skill_metric_holdout(None, None, None)
            .holdout_score(&gold, &prediction)
            .unwrap()
            .to_string(),
        "3/10"
    );
}

#[test]
fn heuristic_ratio_keeps_exact_keyword_overlap_tied() {
    let gold = GoldExample::new("task", "alpha bravo charlie");
    let metric = make_skill_metric_holdout(None, None, None);
    let scores: Vec<String> = ["nothing", "alpha", "alpha bravo", "alpha bravo charlie"]
        .iter()
        .map(|text| {
            metric
                .holdout_score(&gold, &Prediction::new(*text))
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(scores, ["3/10", "8/15", "23/30", "1"]);
    // The ratios match the direct reference scorer without float rounding.
    for (text, expected) in [
        ("nothing", "3/10"),
        ("alpha", "8/15"),
        ("alpha bravo", "23/30"),
        ("alpha bravo charlie", "1"),
    ] {
        assert_eq!(
            heuristic_ratio("alpha bravo charlie", text)
                .to_string()
                .as_str(),
            expected
        );
    }
    // Blank output scores exact zero and rubrics without keywords score one half.
    assert_eq!(
        heuristic_ratio("alpha bravo charlie", "  \n\t").to_string(),
        "0"
    );
    assert_eq!(heuristic_ratio("", "anything").to_string(), "1/2");
}

#[test]
fn gates_reexports_the_identical_text_helpers() {
    let failure = hermes_evolve_gates::constraints::prose_retention_failure(
        "short",
        "Never preserve this complete operational warning and its much longer explanation.",
    );
    assert_eq!(
        failure,
        hermes_evolve_text::constraints::prose_retention_failure(
            "short",
            "Never preserve this complete operational warning and its much longer explanation.",
        )
    );
    assert!(hermes_evolve_gates::constraints::has_nested_frontmatter(
        "---\nname: inner\n---\nBody"
    ));
}
