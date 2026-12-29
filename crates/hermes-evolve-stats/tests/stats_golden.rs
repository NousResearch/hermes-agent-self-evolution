#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::unreadable_literal,
    clippy::float_cmp
)]
//! Golden parity checks against reference outputs.

use std::fs;
use std::path::Path;

use num_rational::BigRational;
use serde::Deserialize;
use serde_json::{Number, Value, json};

use hermes_evolve_stats::StatsError;
use hermes_evolve_stats::continuation::{
    DEFAULT_WILSON_Z, Episode, markdown, mcnemar_exact, paired_report, wilson,
};
use hermes_evolve_stats::economics::{
    CacheSensitivityInput, GenerationBudgetInput, Objective, cache_sensitivity, generation_budget,
    summarize,
};
use hermes_evolve_stats::pair_gate::{PlanInput, Spending, Status, boundaries, decide, plan, tail};
use hermes_evolve_stats::permutation::{
    PairedPermutationOptions, paired_permutation_pvalue, paired_permutation_pvalue_default,
    paired_permutation_pvalue_exact,
};

#[derive(Deserialize)]
struct Golden {
    paired_permutation: Vec<PermCase>,
    wilson: Vec<WilsonCase>,
    mcnemar_exact: Vec<McNemarCase>,
}

#[derive(Deserialize)]
struct PermCase {
    baseline: Vec<f64>,
    evolved: Vec<f64>,
    seed: i64,
    expected_p: f64,
}

#[derive(Deserialize)]
struct WilsonCase {
    k: u64,
    n: u64,
    expected: [f64; 2],
}

#[derive(Deserialize)]
struct McNemarCase {
    b: u64,
    c: u64,
    expected_p: f64,
}

fn golden() -> Golden {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/stats_golden.json");
    let text = fs::read_to_string(path).expect("read golden fixtures");
    serde_json::from_str(&text).expect("parse golden fixtures")
}

#[test]
fn paired_permutation_golden() {
    for case in golden().paired_permutation {
        let opts = PairedPermutationOptions {
            seed: case.seed,
            ..Default::default()
        };
        let p = paired_permutation_pvalue(&case.baseline, &case.evolved, opts).unwrap();
        assert!(
            p == case.expected_p || (p - case.expected_p).abs() <= 1e-15,
            "got {p}, want {}",
            case.expected_p
        );
    }
}

#[test]
fn wilson_golden() {
    for case in golden().wilson {
        let (lo, hi) = wilson(case.k, case.n, DEFAULT_WILSON_Z);
        assert!(
            (lo - case.expected[0]).abs() <= 1e-12,
            "wilson({},{}) lo {lo}",
            case.k,
            case.n
        );
        assert!(
            (hi - case.expected[1]).abs() <= 1e-12,
            "wilson({},{}) hi {hi}",
            case.k,
            case.n
        );
    }
}

#[test]
fn wilson_rejects_invalid_inputs_without_inverting() {
    for z in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(hermes_evolve_stats::continuation::wilson_checked(0, 4, z).is_err());
        assert_eq!(wilson(0, 4, z), (0.0, 1.0));
    }
    assert!(hermes_evolve_stats::continuation::wilson_checked(5, 4, DEFAULT_WILSON_Z).is_err());
    assert_eq!(wilson(5, 4, DEFAULT_WILSON_Z), (0.0, 1.0));
}

#[test]
fn mcnemar_golden() {
    for case in golden().mcnemar_exact {
        let p = mcnemar_exact(case.b, case.c).unwrap();
        assert!(
            (p - case.expected_p).abs() <= 1e-12,
            "mcnemar({},{}) got {p}",
            case.b,
            case.c
        );
    }
}

#[test]
fn permutation_extremes() {
    let zeros = |n: usize| vec![0.0_f64; n];
    let p = paired_permutation_pvalue_default(&zeros(1100), &vec![1.0; 1100]).unwrap();
    assert_eq!(p, f64::from_bits(1));
    assert!(p.is_finite());
    let mut evolved = vec![1.0_f64; 550];
    evolved.extend(vec![-1.0; 550]);
    let p = paired_permutation_pvalue_default(&zeros(1100), &evolved).unwrap();
    assert_eq!(p, 0.5120258288841159);
    let p = paired_permutation_pvalue_default(&zeros(2000), &vec![1.0; 2000]).unwrap();
    assert_eq!(p, f64::from_bits(1));
    // Above the meet-in-the-middle cutoff: iterative sign-flip enumeration.
    let base: Vec<f64> = (0..26).map(|i| f64::from(i % 7)).collect();
    let evolved: Vec<f64> = (0..26).map(|i| f64::from((i * 3) % 5) * 0.5).collect();
    let opts = PairedPermutationOptions {
        exact_max_n: 26,
        ..Default::default()
    };
    let p = paired_permutation_pvalue(&base, &evolved, opts).unwrap();
    assert_eq!(p, 0.9999421238899231);
    // Monte Carlo estimates honor the seed exactly.
    let base: Vec<f64> = (0..20).map(|i| f64::from(i % 5)).collect();
    let evolved: Vec<f64> = (0..20).map(|i| f64::from((i * 7) % 13)).collect();
    let seed = |s: i64| {
        paired_permutation_pvalue(
            &base,
            &evolved,
            PairedPermutationOptions {
                seed: s,
                ..Default::default()
            },
        )
        .unwrap()
    };
    assert_eq!(seed(7), 0.0008499575021248938);
    assert_eq!(seed(0), 0.0010499475026248687);
}

#[test]
fn unanimous_unequal_gains_have_an_exact_tail_without_sampling() {
    // Seventeen improvements cross the usual enumeration cutoff. Ties add no signs.
    let base: Vec<f64> = std::iter::repeat_n(0.0, 17).chain([1.0]).collect();
    let improved: Vec<f64> = [1.0 / 3.0, 2.0 / 3.0]
        .iter()
        .copied()
        .cycle()
        .take(16)
        .chain([1.0, 1.0])
        .collect();
    let unanimous_tail_17 = 1.0 / 131_072.0;
    for seed in [0, 7] {
        let opts = PairedPermutationOptions {
            seed,
            ..Default::default()
        };
        assert_eq!(
            paired_permutation_pvalue(&base, &improved, opts).unwrap(),
            unanimous_tail_17
        );
        assert_eq!(
            paired_permutation_pvalue(&improved, &base, opts).unwrap(),
            1.0
        );
    }
    let exact = |values: &[f64]| -> Vec<BigRational> {
        values
            .iter()
            .map(|value| BigRational::from_float(*value).unwrap())
            .collect()
    };
    let opts = PairedPermutationOptions::default();
    assert_eq!(
        paired_permutation_pvalue_exact(&exact(&base), &exact(&improved), opts).unwrap(),
        unanimous_tail_17
    );
    assert_eq!(
        paired_permutation_pvalue_exact(&exact(&improved), &exact(&base), opts).unwrap(),
        1.0
    );
    let zeros = vec![0.0_f64; 1075];
    let evolved: Vec<f64> = [1.0, 2.0]
        .into_iter()
        .chain(std::iter::repeat_n(1.0, 1073))
        .collect();
    assert_eq!(
        paired_permutation_pvalue_default(&zeros, &evolved).unwrap(),
        f64::from_bits(1)
    );
}

#[test]
fn unanimous_tail_handles_ieee754_subnormal_boundaries() {
    let exact = |values: &[f64]| -> Vec<BigRational> {
        values
            .iter()
            .map(|value| BigRational::from_float(*value).unwrap())
            .collect()
    };
    let cases: [(usize, u64); 4] = [
        (1023, 1_u64 << 51),
        (1024, 1_u64 << 50),
        (1074, 1),
        (1075, 1),
    ];
    for (n, bits) in cases {
        let baseline = vec![0.0_f64; n];
        let evolved = vec![1.0_f64; n];
        let expected = f64::from_bits(bits);
        assert_eq!(
            paired_permutation_pvalue(&baseline, &evolved, PairedPermutationOptions::default())
                .unwrap(),
            expected,
            "float tail at n={n}"
        );
        assert_eq!(
            paired_permutation_pvalue_exact(
                &exact(&baseline),
                &exact(&evolved),
                PairedPermutationOptions::default(),
            )
            .unwrap(),
            expected,
            "exact tail at n={n}"
        );
    }
}

#[test]
fn permutation_errors() {
    let err = paired_permutation_pvalue_default(&[1.0], &[1.0, 2.0]).unwrap_err();
    assert_eq!(
        err,
        StatsError::Value("baseline and evolved must be the same length".to_owned())
    );
    let err = paired_permutation_pvalue_default(&[f64::NAN], &[1.0]).unwrap_err();
    assert_eq!(
        err,
        StatsError::Value("paired scores must be finite".to_owned())
    );
    let err = paired_permutation_pvalue_default(&[f64::INFINITY], &[1.0]).unwrap_err();
    assert_eq!(
        err,
        StatsError::Value("paired scores must be finite".to_owned())
    );
    let err = paired_permutation_pvalue_default(&vec![0.0; 40], &vec![1e308; 40]).unwrap_err();
    assert_eq!(
        err,
        StatsError::Value("paired score differences must have finite total magnitude".to_owned())
    );
}

#[test]
fn mcnemar_extremes() {
    let p = mcnemar_exact(1000, 0).unwrap();
    assert_eq!(p, 1.8665272370064378e-301);
    assert!(p.is_finite());
    assert_eq!(mcnemar_exact(0, 0).unwrap(), 1.0);
    assert!(mcnemar_exact(u64::MAX, 0).is_err());
    assert!(mcnemar_exact(u64::MAX, 1).is_err());
}

fn pair_row(commitment: &str, case: &str, cluster: &str, baseline: f64, candidate: f64) -> Value {
    json!({
        "commitment": commitment,
        "case": case,
        "cluster": cluster,
        "equivalent": true,
        "error": null,
        "baseline": baseline,
        "candidate": candidate,
    })
}

#[test]
fn pair_gate_basic_and_underpowered() {
    let input = PlanInput {
        cases: vec![
            ("case-a".to_owned(), "g1".to_owned()),
            ("case-b".to_owned(), "g1".to_owned()),
            ("case-c".to_owned(), "g2".to_owned()),
            ("case-d".to_owned(), "g2".to_owned()),
        ],
        baseline: "old".to_owned(),
        candidate: "new".to_owned(),
        environment: "env".to_owned(),
        metric: "latency".to_owned(),
        minimum: Number::from_f64(1.05).unwrap(),
        family: 3,
        looks: vec![1, 2],
        spending: Spending::Bonferroni,
        checks: None,
    };
    let gate = plan(input).unwrap();
    assert_eq!(
        gate.commitment,
        "26977944c9755c2ca6c16697a0da58cf408a4936e5cfe73bd063fd3557b75f74"
    );
    let spec = serde_json::to_value(&gate).unwrap();
    let rows = vec![
        pair_row(&gate.commitment, "case-a", "g1", 10.0, 5.0),
        pair_row(&gate.commitment, "case-b", "g1", 8.0, 7.0),
    ];
    let decision = decide(&spec, &rows).unwrap();
    assert_eq!(decision.status, Status::Continue);
    assert_eq!(decision.clusters, 1);
    assert_eq!(decision.pairs, 2);
    assert_eq!(decision.wins, 1);
    assert_eq!(decision.p, 0.5);
    assert_eq!(decision.median_ratio, 1.5714285714285714);
    assert_eq!(decision.worst_ratio, 1.5714285714285714);
    assert_eq!(decision.slowdowns, 0);
    assert_eq!(decision.below_minimum, 0);
    assert_eq!(decision.alpha, Some(0.008333333333333333));
    assert_eq!(decision.lower, Number::from(0u64));
    assert_eq!(
        decision.evidence,
        "649716d3fab96c3533294ddc76a22b7715c12984abf6da01b6e469d56eb2842e"
    );
    // A stale commitment no longer matches the plan.
    let mut tampered = spec.clone();
    tampered["commitment"] = json!("deadbeef");
    let err = decide(&tampered, &rows).unwrap_err();
    assert_eq!(err, StatsError::Value("plan changed".to_owned()));
    // Invalid pair: wrong case label.
    let mut rows = rows.clone();
    rows[0]["case"] = json!("case-z");
    let err = decide(&spec, &rows).unwrap_err();
    assert_eq!(err, StatsError::Value("invalid pair: case-a".to_owned()));
}

#[test]
fn pair_gate_pass_and_underpowered() {
    let input = PlanInput {
        cases: (1..=5)
            .map(|i| (format!("c{i}"), format!("k{i}")))
            .collect(),
        baseline: "old".to_owned(),
        candidate: "new".to_owned(),
        environment: "env".to_owned(),
        metric: "lat".to_owned(),
        minimum: Number::from_f64(1.05).unwrap(),
        family: 1,
        looks: vec![5],
        spending: Spending::Bonferroni,
        checks: None,
    };
    let gate = plan(input).unwrap();
    assert_eq!(
        gate.commitment,
        "4129a0eaf98c6eb55b5351d4b6bdd257bc02ff26b702370ff2cc1172ae9f8295"
    );
    let spec = serde_json::to_value(&gate).unwrap();
    let rows: Vec<Value> = gate
        .cases
        .iter()
        .map(|(case, cluster)| pair_row(&gate.commitment, case, cluster, 2.0, 1.0))
        .collect();
    let decision = decide(&spec, &rows).unwrap();
    assert_eq!(decision.status, Status::Pass);
    assert_eq!(decision.clusters, 5);
    assert_eq!(decision.pairs, 5);
    assert_eq!(decision.wins, 5);
    assert_eq!(decision.p, 0.03125);
    assert_eq!(decision.median_ratio, 2.0);
    assert_eq!(decision.worst_ratio, 2.0);
    assert_eq!(decision.alpha, Some(0.05));
    assert_eq!(decision.lower, Number::from_f64(2.0).unwrap());
    assert_eq!(
        decision.evidence,
        "ab3066de60448da77e1cc16d6310311d22fd29562c6677d9ab8d9a4cc35e33c3"
    );

    // Underpowered: one cluster can never clear alpha = 0.05.
    let input = PlanInput {
        cases: vec![("only".to_owned(), "solo".to_owned())],
        baseline: "old".to_owned(),
        candidate: "new".to_owned(),
        environment: "env".to_owned(),
        metric: "lat".to_owned(),
        minimum: Number::from_f64(1.05).unwrap(),
        family: 1,
        looks: vec![1],
        spending: Spending::Bonferroni,
        checks: None,
    };
    let gate = plan(input).unwrap();
    assert_eq!(
        gate.commitment,
        "a8f730234d3d1251aee67575297eaf2dc619505155205aaf90935a33c5018734"
    );
    let spec = serde_json::to_value(&gate).unwrap();
    let rows = vec![pair_row(&gate.commitment, "only", "solo", 2.0, 1.0)];
    let decision = decide(&spec, &rows).unwrap();
    assert_eq!(decision.status, Status::Inconclusive);
    assert_eq!(decision.p, 0.5);
    assert_eq!(decision.alpha, Some(0.05));
    assert_eq!(decision.lower, Number::from(0u64));
    assert_eq!(
        decision.evidence,
        "a1c22a9ef691c8bbd390127e4b4b6533a5e410b165181c9e4506c5c860a80b55"
    );
}

#[test]
fn pair_gate_tail_boundaries_and_checks() {
    assert_eq!(tail(10, 3).unwrap(), 0.9453125);
    assert_eq!(tail(10, 0).unwrap(), 1.0);
    assert_eq!(tail(4, 4).unwrap(), 0.0625);
    assert_eq!(tail(5, 5).unwrap(), 0.03125);
    assert_eq!(
        tail(1, 2).unwrap_err(),
        StatsError::Value("invalid count".to_owned())
    );
    assert!(tail(u64::MAX, u64::MAX).is_err());
    let two = boundaries(&[2], 2).unwrap();
    assert_eq!(two.len(), 1);
    assert_eq!(two[0].required_wins, 3);
    assert_eq!(two[0].cumulative_null_crossing, 0.0);
    let five = boundaries(&[5], 1).unwrap();
    assert_eq!(five[0].required_wins, 5);
    assert_eq!(five[0].cumulative_null_crossing, 0.03125);
    assert!(boundaries(&[u64::MAX], 1).is_err());
    assert!(boundaries(&[5, 3], 1).is_err());
    assert!(boundaries(&[2], 0).is_err());

    // Exact spending round-trips through the plan; Bonferroni is implicit.
    let input = PlanInput {
        cases: vec![
            ("c1".to_owned(), "k1".to_owned()),
            ("c2".to_owned(), "k2".to_owned()),
        ],
        baseline: "old".to_owned(),
        candidate: "new".to_owned(),
        environment: "env".to_owned(),
        metric: "lat".to_owned(),
        minimum: Number::from_f64(1.05).unwrap(),
        family: 2,
        looks: vec![2],
        spending: Spending::Exact,
        checks: Some(vec!["eq".to_owned()]),
    };
    let gate = plan(input).unwrap();
    assert_eq!(gate.spending, Some(Spending::Exact));
    let spec = serde_json::to_value(&gate).unwrap();
    assert_eq!(spec["spending"], json!("exact"));
    let rows = vec![json!({
        "commitment": gate.commitment,
        "case": "c1",
        "cluster": "k1",
        "equivalent": true,
        "error": null,
        "baseline": 2.0,
        "candidate": 1.0,
        "checks": {"baseline": {"eq": true}, "candidate": {"eq": false}},
    })];
    let err = decide(&spec, &rows).unwrap_err();
    assert_eq!(
        err,
        StatsError::Value("c1: candidate failed checks: eq".to_owned())
    );

    // Plan validation errors keep the reference messages.
    let bad = PlanInput {
        cases: vec![
            ("c1".to_owned(), "k1".to_owned()),
            ("c1".to_owned(), "k2".to_owned()),
        ],
        baseline: "old".to_owned(),
        candidate: "new".to_owned(),
        environment: "env".to_owned(),
        metric: "lat".to_owned(),
        minimum: Number::from_f64(1.05).unwrap(),
        family: 1,
        looks: vec![2],
        spending: Spending::Bonferroni,
        checks: None,
    };
    assert_eq!(
        plan(bad).unwrap_err(),
        StatsError::Value("duplicate case".to_owned())
    );
}

fn episodes(fixture: Value) -> Vec<Episode> {
    serde_json::from_value(fixture).unwrap()
}

fn full_report_fixture() -> Vec<Episode> {
    episodes(json!([
        {"status": "ran", "family": "math", "policy": "full", "instance": "i1", "model": "m",
         "num_predict": 512, "success": true, "violation": 0, "parse_errors": 0,
         "actions": ["ok", "<incomplete:length>"], "calls": 3, "turns": 4,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "full", "instance": "i2", "model": "m",
         "num_predict": 512, "success": true, "violation": 1, "parse_errors": 0,
         "actions": [], "calls": 3, "turns": 5,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "full", "instance": "i3", "model": "m",
         "num_predict": 512, "success": false, "violation": 0, "parse_errors": 1,
         "actions": [], "calls": 3, "turns": 6,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "full", "instance": "i4", "model": "m",
         "num_predict": 512, "success": true, "violation": 0, "parse_errors": 0,
         "actions": [], "calls": 3, "turns": 3,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "head_only", "instance": "i1", "model": "m",
         "num_predict": 512, "success": true, "violation": 1, "parse_errors": 0,
         "actions": [], "calls": 3, "turns": 3,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "head_only", "instance": "i2", "model": "m",
         "num_predict": 512, "success": false, "violation": 0, "parse_errors": 1,
         "actions": ["<incomplete:empty>"], "calls": 3, "turns": 4,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "head_only", "instance": "i3", "model": "m",
         "num_predict": 512, "success": false, "violation": 0, "parse_errors": 0,
         "actions": [], "calls": 3, "turns": 7,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "ran", "family": "math", "policy": "head_only", "instance": "i4", "model": "m",
         "num_predict": 512, "success": true, "violation": 0, "parse_errors": 0,
         "actions": ["a", "b", "c"], "calls": 3, "turns": 5,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60},
        {"status": "error", "family": "math", "policy": "full", "instance": "i9", "model": "m",
         "num_predict": 512, "success": false, "violation": 0, "parse_errors": 0,
         "actions": [], "calls": 3, "turns": 9,
         "checkpoint_chars": 100, "prompt_tokens": 50, "output_tokens": 60}
    ]))
}

#[test]
fn continuation_paired_report_golden() {
    let report = paired_report(&full_report_fixture(), "full").unwrap();
    assert_eq!(report.reference, "full");
    assert_eq!(report.num_predict, Some(Number::from(512u64)));
    assert_eq!(report.families.len(), 1);
    let (family, family_report) = &report.families[0];
    assert_eq!(family, "math");
    assert_eq!(family_report.rows.len(), 2);
    let (name, full_row) = &family_report.rows[0];
    assert_eq!(name, "full");
    assert_eq!(full_row.n, 4);
    assert_eq!(full_row.success, 3);
    assert_eq!(full_row.rate, Some(0.75));
    assert_eq!(full_row.wilson95, [0.301, 0.954]);
    assert_eq!(full_row.violations, 1);
    assert_eq!(full_row.parse_errors, 1);
    assert_eq!(full_row.length_stops, 1);
    assert_eq!(full_row.empty_stops, 0);
    assert_eq!(full_row.calls, 12);
    assert_eq!(full_row.turns, 18);
    assert_eq!(full_row.checkpoint_chars_mean, Some(100.0));
    assert_eq!(full_row.prompt_tokens, 200);
    assert_eq!(full_row.output_tokens, 240);
    assert_eq!(full_row.breaks_vs_ref, None);
    assert_eq!(full_row.mcnemar_p, None);
    let (name, head_row) = &family_report.rows[1];
    assert_eq!(name, "head_only");
    assert_eq!(head_row.n, 4);
    assert_eq!(head_row.success, 2);
    assert_eq!(head_row.rate, Some(0.5));
    assert_eq!(head_row.wilson95, [0.15, 0.85]);
    assert_eq!(head_row.turns, 19);
    assert_eq!(head_row.empty_stops, 1);
    assert_eq!(head_row.breaks_vs_ref, Some(1));
    assert_eq!(head_row.fixes_vs_ref, Some(0));
    assert_eq!(head_row.mcnemar_p, Some(1.0));
    assert_eq!(head_row.delta_rate, Some(-0.25));
    assert_eq!(head_row.mean_turn_delta_both_success, Some(0.5));
    assert_eq!(family_report.history_needed, Some(true));

    let text = markdown(&report);
    assert_eq!(text.lines().next().unwrap(), "Requested num_predict: 512");
    assert!(text.contains("### math"));
    assert!(text.contains(
        "| full | 4 | 3 | 0.75 [0.301, 0.954] | ref |  |  | 1 | 1 | 1 | 0 | 12 | 100.0 |"
    ));
    assert!(text.contains(
        "| head_only | 4 | 2 | 0.5 [0.15, 0.85] | 1/0 | 1.0 | 0.5 | 1 | 1 | 0 | 1 | 12 | 100.0 |"
    ));
    assert!(text.contains("history needed (head_only < full): True"));
    assert!(text.ends_with(
        "Length and empty stops are included in parse errors; older traces may lack these markers."
    ));
}

#[allow(clippy::needless_pass_by_value)]
fn minimal_episode(overrides: Value) -> Episode {
    let mut base = json!({
        "family": "f", "policy": "p", "instance": "i1", "model": "m", "num_predict": 512,
        "success": true, "violation": 0, "parse_errors": 0, "actions": [], "calls": 1,
        "turns": 1, "checkpoint_chars": 1, "prompt_tokens": 1, "output_tokens": 1
    });
    let Some(map) = base.as_object_mut() else {
        unreachable!();
    };
    if let Some(extra) = overrides.as_object() {
        for (key, value) in extra {
            map.insert(key.clone(), value.clone());
        }
    }
    serde_json::from_value(base).unwrap()
}

#[test]
fn continuation_errors() {
    let mixed = vec![
        minimal_episode(json!({})),
        minimal_episode(json!({"model": "other"})),
    ];
    assert_eq!(
        paired_report(&mixed, "full").unwrap_err(),
        StatsError::Value("mixed model results".to_owned())
    );
    let duplicate = vec![minimal_episode(json!({})), minimal_episode(json!({}))];
    assert_eq!(
        paired_report(&duplicate, "full").unwrap_err(),
        StatsError::Value("duplicate instance within policy".to_owned())
    );
    let limits = vec![
        minimal_episode(json!({})),
        minimal_episode(json!({"num_predict": 256})),
    ];
    assert_eq!(
        paired_report(&limits, "full").unwrap_err(),
        StatsError::Value("mixed num_predict limits".to_owned())
    );
    let invalid = vec![minimal_episode(json!({"num_predict": 9000}))];
    assert_eq!(
        paired_report(&invalid, "full").unwrap_err(),
        StatsError::Value("num_predict must be an integer from 1 to 4096".to_owned())
    );
}

#[test]
fn economics_receipts() {
    let attempts = json!({
        "a1": [
            {"models": ["m"], "provider": "p", "prompt": 100, "output": 40, "cost": 0.10,
             "cache": {"cached_tokens": 60, "cache_write_tokens": 10}},
            {"models": ["m"], "provider": "p", "prompt": 90, "output": 10, "cost": 0.02}
        ],
        "a2": [
            {"models": ["m"], "provider": "p", "prompt": 80, "output": 30, "cost": 0.05,
             "cache": {"cached_tokens": 40, "cache_write_tokens": 0}}
        ]
    });
    let verified = ["a1".to_owned()];
    let summary = summarize("m", &attempts, &verified).unwrap();
    assert_eq!(summary.attempts, 2);
    assert_eq!(summary.verified, 1);
    assert_eq!(summary.requests, 3);
    assert_eq!(summary.prompt, 270);
    assert_eq!(summary.output, 80);
    assert_eq!(summary.cost, 0.17);
    assert_eq!(summary.cost_per_verified, Some(0.17));
    assert_eq!(summary.cache_reports, 2);
    assert_eq!(summary.cached, None);
    assert_eq!(summary.prompt_minus_cached, None);
    assert_eq!(summary.cache_write_reports, 2);
    assert_eq!(summary.cache_writes, None);

    // Every request reports cache reads: the totals become observable.
    let complete = json!({
        "a1": [
            {"models": ["m"], "provider": "p", "prompt": 100, "output": 40, "cost": 0.10,
             "cache": {"cached_tokens": 60, "cache_write_tokens": 10}},
            {"models": ["m"], "provider": "p", "prompt": 90, "output": 10, "cost": 0.02,
             "cache": {"cached_tokens": 30}}
        ]
    });
    let summary = summarize("m", &complete, &verified).unwrap();
    assert_eq!(summary.cost, 0.12000000000000001);
    assert_eq!(summary.cached, Some(90));
    assert_eq!(summary.prompt_minus_cached, Some(100));
    assert_eq!(summary.cache_write_reports, 1);
    assert_eq!(summary.cache_writes, None);

    let budget = generation_budget(&GenerationBudgetInput {
        model: "m",
        provider: "p",
        attempts: &attempts,
        verified: &verified,
        objective: Objective::Efficiency,
        uses: 100,
        saving_fraction: Number::from_f64(0.5).unwrap(),
        generation_cost: Number::from_f64(1.0).unwrap(),
        per_use_cost: Number::from_f64(0.001).unwrap(),
    })
    .unwrap();
    assert_eq!(budget.decision, "feasible");
    assert_eq!(budget.baseline_per_verified, 0.17);
    assert_eq!(budget.net_saving, 7.4);
    assert_eq!(budget.minimum_uses, Some(12));
    assert!(budget.possible_at_full_saving);

    let review = generation_budget(&GenerationBudgetInput {
        model: "m",
        provider: "p",
        attempts: &attempts,
        verified: &verified,
        objective: Objective::Quality,
        uses: 1,
        saving_fraction: Number::from_f64(0.5).unwrap(),
        generation_cost: Number::from_f64(1.0).unwrap(),
        per_use_cost: Number::from_f64(0.001).unwrap(),
    })
    .unwrap();
    assert_eq!(review.decision, "review");
    assert_eq!(review.net_saving, -0.916);

    let huge_attempts = json!({
        "a1": [
            {"models": ["m"], "provider": "p", "prompt": 10, "output": 1, "cost": 1e308, "cache": {}}
        ]
    });
    let huge_err = generation_budget(&GenerationBudgetInput {
        model: "m",
        provider: "p",
        attempts: &huge_attempts,
        verified: &["a1".to_owned()],
        objective: Objective::Efficiency,
        uses: 2,
        saving_fraction: Number::from_f64(1.0).unwrap(),
        generation_cost: Number::from_f64(0.0).unwrap(),
        per_use_cost: Number::from_f64(0.0).unwrap(),
    })
    .unwrap_err();
    assert!(matches!(huge_err, StatsError::Overflow(_)), "{huge_err:?}");
    assert_eq!(review.minimum_uses, Some(12));
    assert!(!review.possible_at_full_saving);

    let control = json!([
        {"models": ["m"], "provider": "p", "prompt": 100, "output": 10, "cost": 0.10,
         "cache": {"cached_tokens": 60, "cache_write_tokens": 20}}
    ]);
    let variant = json!([
        {"models": ["m"], "provider": "p", "prompt": 120, "output": 10, "cost": 0.12,
         "cache": {"cached_tokens": 100, "cache_write_tokens": 0}}
    ]);
    let bounds = cache_sensitivity(&CacheSensitivityInput {
        model: "m",
        provider: "p",
        control: &control,
        variant: &variant,
        residual_tokens: 20,
        write_premium_per_million: Number::from_f64(2.5).unwrap(),
    })
    .unwrap();
    assert_eq!(bounds.decision, "control");
    assert_eq!(bounds.control_excess, 60);
    assert_eq!(bounds.variant_excess, 100);
    assert_eq!(bounds.observed_delta, 0.02);
    assert_eq!(bounds.both_adjusted_delta, 0.0201);
    assert_eq!(bounds.minimum_delta, 0.01985);
    assert_eq!(bounds.maximum_delta, 0.02025);
}

#[test]
fn economics_errors() {
    let attempts = json!({"a1": [{"models": ["m"], "prompt": 1, "output": 1, "cost": 1.0}]});
    let duplicate_verified = ["a1".to_owned(), "a1".to_owned()];
    assert_eq!(
        summarize("m", &attempts, &duplicate_verified).unwrap_err(),
        StatsError::Value("expected distinct verified attempt IDs".to_owned())
    );
    assert_eq!(
        summarize("m", &attempts, &["zz".to_owned()]).unwrap_err(),
        StatsError::Value("verified IDs must be a subset of attempt IDs".to_owned())
    );
    assert_eq!(
        summarize("", &attempts, &[]).unwrap_err(),
        StatsError::Value("expected one model".to_owned())
    );
    assert_eq!(
        summarize("m", &json!({}), &[]).unwrap_err(),
        StatsError::Value("expected metered attempts".to_owned())
    );
    assert_eq!(
        summarize("m", &json!({"a1": []}), &[]).unwrap_err(),
        StatsError::Value("each attempt needs an ID and at least one receipt".to_owned())
    );
    assert_eq!(
        summarize(
            "m",
            &json!({"a1": [{"models": ["x"], "prompt": 1, "output": 1, "cost": 1.0}]}),
            &[]
        )
        .unwrap_err(),
        StatsError::Value("missing or mismatched request model".to_owned())
    );
    assert_eq!(
        summarize(
            "m",
            &json!({"a1": [{"models": ["m"], "prompt": 1, "output": -1, "cost": 1.0}]}),
            &[]
        )
        .unwrap_err(),
        StatsError::Value("invalid token count".to_owned())
    );
    assert_eq!(
        summarize(
            "m",
            &json!({"a1": [{"models": ["m"], "prompt": 1, "output": 1, "cost": -1.0}]}),
            &[]
        )
        .unwrap_err(),
        StatsError::Value("invalid reported cost".to_owned())
    );
    assert_eq!(
        summarize(
            "m",
            &json!({"a1": [{"models": ["m"], "prompt": 1, "output": 1, "cost": 1.0,
            "cache": {"cached_tokens": 2}}]}),
            &[]
        )
        .unwrap_err(),
        StatsError::Value("invalid cached prompt count".to_owned())
    );
    assert_eq!(
        summarize(
            "m",
            &json!({"a1": [{"models": ["m"], "prompt": 1, "output": 1, "cost": 1.0,
            "cache": {"cache_write_tokens": 5}}]}),
            &[]
        )
        .unwrap_err(),
        StatsError::Value("invalid cache writes".to_owned())
    );
    assert_eq!(
        summarize(
            "m",
            &json!({"a1": [{"models": ["m"], "prompt": 1, "output": 1, "cost": 1.0,
            "cache": null}]}),
            &[]
        )
        .unwrap_err(),
        StatsError::Value("invalid cache details".to_owned())
    );
    let overflow = json!({"a1": [
        {"models": ["m"], "prompt": 1, "output": 1, "cost": 1e308},
        {"models": ["m"], "prompt": 1, "output": 1, "cost": 1e308}
    ]});
    assert_eq!(
        summarize("m", &overflow, &[]).unwrap_err(),
        StatsError::Overflow("intermediate overflow in fsum".to_owned())
    );
}
