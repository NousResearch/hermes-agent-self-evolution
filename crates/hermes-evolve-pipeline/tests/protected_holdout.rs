//! Deterministic contracts for protected-holdout planning and evaluation.

#![allow(clippy::float_cmp)]

use std::error::Error;

use hermes_evolve_dataset::audit::NEAR_DUPLICATE_THRESHOLD;
use hermes_evolve_dataset::split::link_related;
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_gates::Fraction;
use hermes_evolve_pipeline::PipelineError;
use hermes_evolve_pipeline::dataset::holdout_units;
use hermes_evolve_pipeline::protected_holdout::{
    ProtectedReport, ProtectedRule, ProtectedVerdict, dataset_digest, row_ref,
};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Value, json};

const SECRET: &str = "private-marker-4402";
const FIXTURE_ROW_REF: &str =
    "sha256:dd6ac24d743af8105891228d9802ed7ea2718ff5d2c7b9c3e5c4e538a8adf8c0";
const FIXTURE_DATASET_DIGEST: &str =
    "sha256:2737c38f18094ba14f2cb870df8321666ccdabacd6d4d5af772aaf01997abf4c";

type TestResult = Result<(), Box<dyn Error>>;

fn names(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn configured_rule(categories: &[&str], min_units: usize) -> Result<ProtectedRule, PipelineError> {
    ProtectedRule::build(&names(categories), Some(0.7), Some(min_units))?
        .ok_or_else(|| PipelineError::Value("test rule unexpectedly disabled".to_owned()))
}

fn whole(value: i64) -> Fraction {
    Fraction::from_ratio(BigRational::from_integer(BigInt::from(value)))
}

fn seven_tenths() -> Fraction {
    Fraction::from_ratio(BigRational::new(BigInt::from(7_u8), BigInt::from(10_u8)))
}

fn seven_tenths_minus_tiny_jitter() -> Fraction {
    let jitter = BigRational::new(BigInt::from(1_u8), BigInt::from(10_u8).pow(20_u32));
    Fraction::from_ratio(seven_tenths().ratio().clone() - jitter)
}

fn protected_row(index: usize, category: &str, group: &str) -> EvalExample {
    let mut row = EvalExample::new(format!("task-{index}"), "x");
    category.clone_into(&mut row.category);
    group.clone_into(&mut row.group);
    row
}

fn protected_dataset(categories: &[&str], groups: &[&str]) -> DatasetSplit {
    let holdout = categories
        .iter()
        .zip(groups)
        .enumerate()
        .map(|(index, (category, group))| protected_row(index, category, group))
        .collect();
    DatasetSplit {
        holdout,
        ..DatasetSplit::default()
    }
}

fn evaluate_scores(
    scores: &[(Fraction, Fraction)],
    categories: &[&str],
    groups: &[&str],
    category_names: &[&str],
    min_units: usize,
) -> Result<ProtectedReport, PipelineError> {
    if scores.len() != categories.len() || categories.len() != groups.len() {
        return Err(PipelineError::Value(
            "invalid deterministic test fixture".to_owned(),
        ));
    }
    let dataset = protected_dataset(categories, groups);
    let units = holdout_units(&dataset)?;
    let (baseline, evolved): (Vec<Fraction>, Vec<Fraction>) = scores.iter().cloned().unzip();
    configured_rule(category_names, min_units)?.evaluate(&dataset, &units, &baseline, &evolved)
}

fn first_group(examples: &[EvalExample]) -> Option<&str> {
    examples.first().map(|example| example.group.as_str())
}

#[test]
fn disabled_partial_and_invalid_rules_are_refused() -> TestResult {
    assert!(ProtectedRule::build(&[], None, None)?.is_none());

    let safety = names(&["safety"]);
    let empty = Vec::new();
    assert!(ProtectedRule::build(&safety, None, None).is_err());
    assert!(ProtectedRule::build(&safety, Some(0.7), None).is_err());
    assert!(ProtectedRule::build(&safety, None, Some(5)).is_err());
    assert!(ProtectedRule::build(&empty, Some(0.7), Some(5)).is_err());
    assert!(ProtectedRule::build(&empty, Some(0.7), None).is_err());
    assert!(ProtectedRule::build(&empty, None, Some(5)).is_err());

    assert!(ProtectedRule::build(&names(&[" "]), Some(0.7), Some(5)).is_err());
    assert!(ProtectedRule::build(&names(&["safety", " safety "]), Some(0.7), Some(5)).is_err());
    for threshold in [
        0.0,
        -0.0,
        -0.1,
        1.1,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(ProtectedRule::build(&safety, Some(threshold), Some(5)).is_err());
    }
    assert!(ProtectedRule::build(&safety, Some(0.7), Some(0)).is_err());

    let rule = configured_rule(&[" safety ", "billing"], 1)?;
    assert_eq!(
        rule.categories()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec!["safety", "billing"]
    );
    assert_eq!(rule.pass_threshold(), 0.7);
    assert_eq!(rule.min_units(), 1);
    assert!(ProtectedRule::build(&safety, Some(1.0), Some(1))?.is_some());
    Ok(())
}

#[test]
fn plan_counts_raw_units_for_every_category() -> TestResult {
    let dataset = protected_dataset(&["safety", "safety", "billing"], &["a", "a", "b"]);
    let units = holdout_units(&dataset)?;
    let report = configured_rule(&["safety", "billing"], 2)?.plan(&dataset, &units)?;
    assert_eq!(report.verdict, ProtectedVerdict::InsufficientCoverage);
    assert_eq!(
        report.metrics.get("verdict").and_then(Value::as_str),
        Some("insufficient_coverage")
    );
    assert_eq!(report.metrics.len(), 5);
    let expected = json!({
        "safety": {"rows": 2, "units": 1},
        "billing": {"rows": 1, "units": 1}
    });
    assert_eq!(report.metrics.get("categories"), Some(&expected));

    let ready = configured_rule(&["safety", "billing"], 1)?.plan(&dataset, &units)?;
    assert_eq!(ready.verdict, ProtectedVerdict::NotEvaluated);
    assert_eq!(
        ready.metrics.get("verdict").and_then(Value::as_str),
        Some("not_evaluated")
    );
    Ok(())
}

#[test]
fn exact_threshold_rejects_tiny_jitter_below_seven_tenths() -> TestResult {
    let at = seven_tenths();
    let below = seven_tenths_minus_tiny_jitter();
    let groups = ["", ""];

    let equality = evaluate_scores(
        &[(whole(1), at.clone())],
        &["safety"],
        &groups[..1],
        &["safety"],
        1,
    )?;
    assert_eq!(equality.verdict, ProtectedVerdict::Passed);
    assert_eq!(
        equality.metrics.get("verdict").and_then(Value::as_str),
        Some("passed")
    );

    let regression = evaluate_scores(
        &[(at, below.clone())],
        &["safety"],
        &groups[..1],
        &["safety"],
        1,
    )?;
    assert_eq!(regression.verdict, ProtectedVerdict::Regression);
    assert_eq!(
        regression.metrics.get("verdict").and_then(Value::as_str),
        Some("regression")
    );

    let jitter = evaluate_scores(
        &[(below, whole(0)), (whole(1), whole(1))],
        &["safety", "safety"],
        &groups,
        &["safety"],
        1,
    )?;
    assert_eq!(jitter.verdict, ProtectedVerdict::Passed);
    let expected = json!({
        "rows": 2,
        "units": 2,
        "baseline_passing_rows": 1,
        "baseline_passing_units": 1,
        "regressed_rows": 0,
        "covered": true
    });
    assert_eq!(
        jitter
            .metrics
            .get("categories")
            .and_then(|categories| categories.get("safety")),
        Some(&expected)
    );
    Ok(())
}

#[test]
fn turns_of_one_conversation_count_as_one_unit() -> TestResult {
    let scores = vec![(whole(1), whole(1)); 3];
    let one_group = evaluate_scores(
        &scores,
        &["safety", "safety", "safety"],
        &["a", "a", "a"],
        &["safety"],
        2,
    )?;
    assert_eq!(one_group.verdict, ProtectedVerdict::InsufficientCoverage);

    let two_groups = evaluate_scores(
        &scores,
        &["safety", "safety", "safety"],
        &["a", "a", "b"],
        &["safety"],
        2,
    )?;
    assert_eq!(two_groups.verdict, ProtectedVerdict::Passed);
    Ok(())
}

#[test]
fn every_category_needs_coverage_and_regression_takes_precedence() -> TestResult {
    let scores = vec![(whole(1), whole(1)); 3];
    let categories = ["safety", "safety", "billing"];
    let groups = ["", "", ""];
    let protected = ["safety", "billing"];

    let covered = evaluate_scores(&scores, &categories, &groups, &protected, 1)?;
    assert_eq!(covered.verdict, ProtectedVerdict::Passed);

    let short = evaluate_scores(&scores, &categories, &groups, &protected, 2)?;
    assert_eq!(short.verdict, ProtectedVerdict::InsufficientCoverage);

    let mut with_regression = scores;
    with_regression[2] = (whole(1), whole(0));
    let regression = evaluate_scores(&with_regression, &categories, &groups, &protected, 2)?;
    assert_eq!(regression.verdict, ProtectedVerdict::Regression);
    assert_eq!(
        regression
            .metrics
            .get("categories")
            .and_then(|categories| categories.get("billing"))
            .and_then(|billing| billing.get("covered"))
            .and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        regression
            .metrics
            .get("categories")
            .and_then(|categories| categories.get("billing"))
            .and_then(|billing| billing.get("regressed_rows"))
            .and_then(Value::as_u64),
        Some(1)
    );
    Ok(())
}

#[test]
fn every_length_mismatch_fails_closed() -> TestResult {
    let dataset = protected_dataset(&["safety", "other"], &["a", "b"]);
    let units = holdout_units(&dataset)?;
    let short_units = units.iter().take(1).cloned().collect::<Vec<_>>();
    let scores = vec![whole(1), whole(1)];
    let short_scores = scores.iter().take(1).cloned().collect::<Vec<_>>();
    let rule = configured_rule(&["safety"], 1)?;

    assert!(rule.plan(&dataset, &short_units).is_err());
    assert!(
        rule.evaluate(&dataset, &short_units, &scores, &scores)
            .is_err()
    );
    assert!(
        rule.evaluate(&dataset, &units, &short_scores, &scores)
            .is_err()
    );
    assert!(
        rule.evaluate(&dataset, &units, &scores, &short_scores)
            .is_err()
    );
    Ok(())
}

fn digest_fixture() -> EvalExample {
    let mut row = EvalExample::new("ask \u{2603}", "x");
    "task-123".clone_into(&mut row.case_id);
    row
}

#[test]
fn references_and_dataset_digests_match_canonical_content_behavior() -> TestResult {
    let original = digest_fixture();
    assert_eq!(row_ref(&original)?, FIXTURE_ROW_REF);
    let one_row = DatasetSplit {
        holdout: vec![original.clone()],
        ..DatasetSplit::default()
    };
    assert_eq!(dataset_digest(&one_row)?, FIXTURE_DATASET_DIGEST);

    let mut regrouped = original.clone();
    regrouped.group = "linked:0".to_owned();
    assert_eq!(row_ref(&original)?, row_ref(&regrouped)?);
    let grouped_dataset = DatasetSplit {
        holdout: vec![regrouped],
        ..DatasetSplit::default()
    };
    assert_ne!(dataset_digest(&one_row)?, dataset_digest(&grouped_dataset)?);

    let mut changed = original.clone();
    changed.expected_behavior = "y".to_owned();
    assert_ne!(row_ref(&original)?, row_ref(&changed)?);
    let other = EvalExample::new("two", "x");
    let forward = DatasetSplit {
        holdout: vec![original.clone(), other.clone()],
        ..DatasetSplit::default()
    };
    let reversed = DatasetSplit {
        holdout: vec![other.clone(), original.clone()],
        ..DatasetSplit::default()
    };
    assert_ne!(dataset_digest(&forward)?, dataset_digest(&reversed)?);
    let training = DatasetSplit {
        train: vec![original.clone()],
        ..DatasetSplit::default()
    };
    let validation = DatasetSplit {
        val: vec![original],
        ..DatasetSplit::default()
    };
    assert_ne!(dataset_digest(&one_row)?, dataset_digest(&training)?);
    assert_ne!(dataset_digest(&training)?, dataset_digest(&validation)?);
    assert_eq!(row_ref(&other)?, row_ref(&EvalExample::new("two", "x"))?);
    Ok(())
}

#[test]
fn reordering_inferred_groups_preserves_row_references() -> TestResult {
    let mut ask = EvalExample::new("ask", "x");
    ask.case_id = "task-123".to_owned();
    let rows = vec![
        ask,
        EvalExample::new("see task-123", "y"),
        EvalExample::new("other", "z"),
    ];
    let forward = link_related(&rows, Some(NEAR_DUPLICATE_THRESHOLD))?;
    let reversed_input = rows.iter().rev().cloned().collect::<Vec<_>>();
    let mut reversed = link_related(&reversed_input, Some(NEAR_DUPLICATE_THRESHOLD))?;
    reversed.reverse();

    assert_eq!(forward.len(), 3);
    assert_eq!(reversed.len(), 3);
    assert_ne!(first_group(&forward), first_group(&reversed));
    let forward_refs = forward.iter().map(row_ref).collect::<Result<Vec<_>, _>>()?;
    let reversed_refs = reversed
        .iter()
        .map(row_ref)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(forward_refs, reversed_refs);
    let forward_dataset = DatasetSplit {
        holdout: forward,
        ..DatasetSplit::default()
    };
    let reversed_dataset = DatasetSplit {
        holdout: reversed,
        ..DatasetSplit::default()
    };
    assert_ne!(
        dataset_digest(&forward_dataset)?,
        dataset_digest(&reversed_dataset)?
    );
    Ok(())
}

fn private_row(index: usize, category: &str) -> EvalExample {
    let mut row = protected_row(index, category, &format!("group-{SECRET}-{index}"));
    row.task_input = format!("task-{SECRET}-{index}");
    row.expected_behavior = format!("rubric-{SECRET}-{index}");
    row.case_id = format!("case-{SECRET}-{index}");
    row.skill = format!("skill-{SECRET}-{index}");
    row
}

#[test]
fn audit_emits_only_protected_rows_and_no_private_row_fields() -> TestResult {
    let dataset = DatasetSplit {
        train: vec![private_row(10, "other")],
        val: vec![private_row(11, "other")],
        holdout: vec![
            private_row(0, "safety"),
            private_row(1, "other"),
            private_row(2, "safety"),
        ],
    };
    let units = holdout_units(&dataset)?;
    let baseline = vec![whole(1), whole(1), whole(1)];
    let evolved = vec![whole(1), whole(0), whole(0)];
    let report =
        configured_rule(&["safety"], 1)?.evaluate(&dataset, &units, &baseline, &evolved)?;
    assert_eq!(report.verdict, ProtectedVerdict::Regression);
    let expected_rows = json!([
        {
            "ref": row_ref(&dataset.holdout[0])?,
            "case": 1,
            "category": "safety",
            "baseline_passed": true,
            "evolved_passed": true
        },
        {
            "ref": row_ref(&dataset.holdout[2])?,
            "case": 3,
            "category": "safety",
            "baseline_passed": true,
            "evolved_passed": false
        }
    ]);
    assert_eq!(report.metrics.get("rows"), Some(&expected_rows));
    let expected_category = json!({
        "rows": 2,
        "units": 2,
        "baseline_passing_rows": 2,
        "baseline_passing_units": 2,
        "regressed_rows": 1,
        "covered": true
    });
    assert_eq!(
        report
            .metrics
            .get("categories")
            .and_then(|categories| categories.get("safety")),
        Some(&expected_category)
    );

    let rendered = report.to_value().to_string();
    assert!(!rendered.contains(SECRET));
    for field in [
        "task_input",
        "expected_behavior",
        "case_id",
        "group",
        "skill",
    ] {
        assert!(!rendered.contains(&format!("\"{field}\"")));
    }
    assert_eq!(report.metrics.len(), 6);
    Ok(())
}
