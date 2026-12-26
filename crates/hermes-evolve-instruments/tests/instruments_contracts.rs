//! Integration contracts and reference vectors for verification instruments.

#![allow(
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::redundant_clone,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use hermes_evolve_instruments::error::InstrumentsError;
use hermes_evolve_instruments::relay::{Packet, PlanRoute, Planner};
use hermes_evolve_instruments::{
    action_divergence, batch_payback, blind_witness, caller_modes, changed_first, choice_transfer,
    composition, crossover, deadline_templates, deletion_boundary, dispatch, dispatch_contract,
    effort_contrasts, environment_parity, instruction_timing, intent_invariance, judge_repeats,
    kernel_lifecycle, nested_dispatch, observed_relations, outcome_collisions, page_coverage,
    paired_requests, patch_union, pipe_variants, placement, probe_preservation, prose_contrast,
    recombine, route_support, scope_evidence, shared_decision, sibling_screen, text_roundtrip,
    trace_audit, transition_coverage, witness_replay, witness_selection,
};
use serde_json::{Value, json};
use tempfile::tempdir;

fn hex64(character: char) -> String {
    std::iter::repeat_n(character, 64).collect()
}

fn probe_row(request: &str, state: &str, check: &str, passed: bool) -> Value {
    json!({
        "request": request,
        "state": state,
        "check": check,
        "passed": passed,
        "contract": hex64('a'),
        "fixture": hex64('b')
    })
}

#[test]
fn shared_decision_and_action_divergence_match_reference_panels() {
    let row = |key: &str, actions: Value, cost: i64| {
        json!({
            "id": key,
            "actions": actions,
            "model": "model",
            "provider": "cloud",
            "wire": hex64('a'),
            "prompt": 100,
            "output": 10,
            "cache_read": 20,
            "cache_write": 30,
            "cost_nusd": cost
        })
    };
    let mut panel = json!({
        "receipts": [
            row("s", json!(["private-action"]), 7),
            row("r", json!(["retry"]), 3),
            row("a", json!([]), 2),
            row("b", json!([]), 2)
        ],
        "pairs": [{
            "control": {"ids": ["s", "r", "a"], "success": true},
            "candidate": {"ids": ["s", "b"], "success": true}
        }]
    });
    let result = shared_decision::reconcile_panel(&panel).unwrap();
    assert_eq!(result["decision"], json!("diagnostic_only"));
    assert_eq!(
        result["unique"],
        json!({
            "requests": 4,
            "prompt": 400,
            "output": 40,
            "cache_read": 80,
            "cache_write": 120,
            "cost_nusd": 14
        })
    );
    assert_eq!(result["control"]["cost_nusd"], json!(12));
    assert_eq!(result["candidate"]["cost_nusd"], json!(9));
    panel["pairs"][0]["control"]["success"] = json!(false);
    assert_eq!(
        shared_decision::reconcile_panel(&panel).unwrap()["decision"],
        json!("hold")
    );
    let receipts = panel["receipts"].as_array().unwrap();
    let mut duplicate = receipts.clone();
    duplicate.push(receipts[0].clone());
    assert!(shared_decision::reconcile(&json!(duplicate), &panel["pairs"]).is_err());

    let arm = |batches: &[&str], success: bool| {
        let mut turns: Vec<Value> = batches
            .iter()
            .map(|batch| {
                let actions: Vec<String> = batch.chars().map(|letter| letter.to_string()).collect();
                json!({
                    "actions": actions,
                    "prompt": 100,
                    "output": 10,
                    "cache_read": 5,
                    "cache_write": 0,
                    "cost_nusd": 12
                })
            })
            .collect();
        turns.push(json!({
            "actions": [],
            "prompt": 100,
            "output": 10,
            "cache_read": 5,
            "cache_write": 0,
            "cost_nusd": 12
        }));
        json!({
            "model": "m",
            "provider": "p",
            "initial": hex64('a'),
            "success": success,
            "turns": turns
        })
    };
    let divergence = action_divergence::compare_panel(&json!({
        "control": arm(&["a", "bc"], true),
        "candidate": arm(&["a", "bx", "c"], false)
    }))
    .unwrap();
    assert_eq!(divergence["first_batch"], json!(2));
    assert_eq!(divergence["later_matched"], json!(1));
    assert_eq!(divergence["added"], json!(1));
    assert_eq!(divergence["omitted"], json!(0));
    assert_eq!(divergence["delta"]["requests"], json!(1));
    assert_eq!(divergence["delta"]["cost_nusd"], json!(12));
    assert_eq!(divergence["control"]["success"], json!(true));
    assert_eq!(divergence["decision"], json!("hold"));
    let parallel = action_divergence::compare(&arm(&["aab"], true), &arm(&["baa"], true)).unwrap();
    assert_eq!(parallel["first_batch"], Value::Null);
    assert_eq!(parallel["decision"], json!("diagnostic_only"));
}

#[test]
fn paired_requests_judge_repeats_crossover_and_batch_payback() {
    let receipt = |wire: char, prompt: i64, price: f64| {
        json!({
            "models": ["m"],
            "provider": "p",
            "masked": hex64('a'),
            "body": hex64('b'),
            "wire": hex64(wire),
            "gold_hash": hex64('c'),
            "answer_hash": hex64('c'),
            "finish": ["stop", "stop"],
            "indices": [0],
            "tools_requested": false,
            "prompt": prompt,
            "output": 4,
            "cost": price,
            "cache": {"cached_tokens": 0, "cache_write_tokens": prompt}
        })
    };
    let mut pair_panel = json!({
        "model": "m",
        "provider": "p",
        "pairs": [{"control": receipt('d', 120, 0.01), "variant": receipt('e', 100, 0.02)}]
    });
    let paired = paired_requests::compare_panel(&pair_panel).unwrap();
    assert_eq!(paired["decision"], json!("prompt_only"));
    assert_eq!(paired["prompt_saved"], json!(20));
    assert!((paired["observed_cost_delta"].as_f64().unwrap() - 0.01).abs() < 1e-12);
    pair_panel["pairs"][0]["variant"]["answer_hash"] = json!(hex64('f'));
    let held = paired_requests::compare_panel(&pair_panel).unwrap();
    assert_eq!(held["decision"], json!("hold"));
    assert!((held["variant"]["cost"].as_f64().unwrap() - 0.02).abs() < 1e-12);

    let judge = || {
        let pairs: Vec<Value> = [-0.02_f64, 0.12, 0.20]
            .iter()
            .enumerate()
            .map(|(index, margin)| {
                let left = json!({
                    "models": ["model"],
                    "provider": "provider",
                    "wire": hex64('a'),
                    "finish": ["stop"],
                    "prompt": 10,
                    "output": 2,
                    "cost": 0.01,
                    "request_id": format!("{index}-a"),
                    "score": 0.5 + *margin
                });
                let right = json!({
                    "models": ["model"],
                    "provider": "provider",
                    "wire": hex64('b'),
                    "finish": ["stop"],
                    "prompt": 10,
                    "output": 2,
                    "cost": 0.01,
                    "request_id": format!("{index}-b"),
                    "score": 0.5
                });
                json!([left, right])
            })
            .collect();
        json!({
            "model": "model",
            "provider": "provider",
            "wires": [hex64('a'), hex64('b')],
            "rounds": 3,
            "threshold": 0.05,
            "pairs": pairs
        })
    };
    let audited = judge_repeats::compare_panel(&judge()).unwrap();
    assert_eq!(audited["first"], json!("right"));
    assert_eq!(audited["unanimous"], Value::Null);
    assert_eq!(audited["all"], json!("left"));
    assert_eq!(audited["adaptive"], json!("left"));
    assert_eq!(audited["used"], json!(2));
    assert!((audited["replay_cost"].as_f64().unwrap() - 0.04).abs() < 1e-12);
    assert_eq!(audited["billed"]["requests"], json!(6));
    assert!((audited["billed"]["cost"].as_f64().unwrap() - 0.06).abs() < 1e-12);

    let run = |id: &str, arm: &str, price: f64| {
        json!({
            "id": id,
            "arm": arm,
            "verified": true,
            "receipts": [{"models": ["m"], "prompt": 100, "output": 20, "cost": price}]
        })
    };
    let block = |order: &str, prices: &[f64]| {
        Value::Array(
            order
                .chars()
                .zip(prices)
                .enumerate()
                .map(|(index, (arm, price))| run(&index.to_string(), &arm.to_string(), *price))
                .collect(),
        )
    };
    let drift =
        crossover::screen("m", &block("ABBA", &[100.0, 70.0, 40.0, 50.0]), &json!(0.1)).unwrap();
    assert!((drift["relative_saving"].as_f64().unwrap() - (1.0 - 110.0 / 150.0)).abs() < 1e-12);
    assert_eq!(drift["paired_wins"], json!(2));
    assert_eq!(drift["position_wins"], json!(1));
    assert_eq!(drift["advance"], json!(false));
    let reversed = crossover::screen(
        "m",
        &block("BAAB", &[75.0, 100.0, 100.0, 75.0]),
        &json!(0.1),
    )
    .unwrap();
    assert_eq!(reversed["advance"], json!(true));
}

#[test]
fn batch_payback_contract() {
    let timing = |nanoseconds: i64| json!({"ns": nanoseconds, "verdict": hex64('a')});
    let mut control_rows = serde_json::Map::new();
    let mut variant_rows = serde_json::Map::new();
    for digit in ['0', '1', '2'] {
        control_rows.insert(hex64(digit), timing(100));
        variant_rows.insert(hex64(digit), timing(70));
    }
    let mut payback = json!({
        "control": Value::Object(control_rows),
        "variant": Value::Object(variant_rows),
        "setup_ns": 39,
        "calibration_ns": 0,
        "audit_ns": 0,
        "target_bps": 1000
    });
    let report = batch_payback::screen_panel(&payback).unwrap();
    assert_eq!(report["pairs"], json!(3));
    assert_eq!(report["excluded"], json!(0));
    assert_eq!(report["control_ns"], json!(300));
    assert_eq!(report["variant_ns"], json!(249));
    assert_eq!(report["net_ns"], json!(51));
    assert_eq!(report["target_uses"], json!(2));
    assert_eq!(report["meets_target"], json!(true));
    assert_eq!(report["hold"], json!(false));
    payback["eligible"] = json!([hex64('0'), hex64('1')]);
    let filtered = batch_payback::screen_panel(&payback).unwrap();
    assert_eq!(filtered["pairs"], json!(2));
    assert_eq!(filtered["excluded"], json!(1));
    assert_eq!(filtered["net_ns"], json!(21));
    assert_eq!(filtered["hold"], json!(true));
}

#[test]
fn choice_transfer_route_support_and_patch_union() {
    let yes = json!([true, true, true, true, 10]);
    let bypass = json!([true, false, true, true, 4]);
    let mut panel = json!({
        "routes": [["provider", "model"]],
        "min_families": 2,
        "cases": [
            ["a", "x", "forced"],
            ["b", "y", "choice"],
            ["c", "y", "choice"],
            ["d", "z", "choice"]
        ],
        "pairs": [
            ["a", "provider", "model", yes.clone(), bypass.clone()],
            ["b", "provider", "model", yes.clone(), bypass.clone()],
            ["c", "provider", "model", yes.clone(), bypass.clone()],
            ["d", "provider", "model", yes.clone(), bypass.clone()]
        ]
    });
    let clean = choice_transfer::screen_panel(&panel).unwrap();
    assert_eq!(clean["routes"][0]["control_families"], json!(2));
    assert_eq!(clean["hold"], json!(false));
    panel["pairs"][3][3] = bypass.clone();
    panel["pairs"][3][4] = yes.clone();
    let exposed = choice_transfer::screen_panel(&panel).unwrap();
    assert_eq!(exposed["routes"][0]["control_families"], json!(1));
    assert_eq!(exposed["routes"][0]["candidate_only"], json!(1));
    assert_eq!(exposed["routes"][0]["choice_cost_nusd"], json!([24, 18]));
    assert_eq!(exposed["routes"][0]["forced_cost_nusd"], json!([10, 4]));
    assert_eq!(exposed["hold"], json!(true));

    let mut routes = json!({
        "min_coverage_pct": 80,
        "routes": [
            ["a", "v1", "family", 80, 100, 4],
            ["b", "v1", "family", 10, 21, 0],
            ["a", "v2", "other", 0, 0, 6]
        ]
    });
    let exact = route_support::screen_panel(&routes).unwrap();
    assert_eq!(exact["exact"]["decision"], json!("uncertain"));
    assert_eq!(exact["family"]["decision"], json!("covered"));
    assert_eq!(exact["panel_calls_without_target_support"], json!(6));
    assert_eq!(exact["hold"], json!(true));
    routes["routes"][1][4] = json!(20);
    let lower = route_support::screen_panel(&routes).unwrap();
    assert_eq!(lower["exact"]["lower"], json!([4, 5]));

    let plan = json!({
        "wins": ["a", "b", "c", "d"],
        "ties": ["b", "c", "d", "d"],
        "pending": ["a", "b", "c", "e"]
    });
    let builds = json!({
        "a": {"test": false},
        "b": {"test": false},
        "c": {"test": false},
        "d": {"test": true}
    });
    let grades = patch_union::grades(&plan, &builds).unwrap();
    assert_eq!(grades, json!({"wins": true, "ties": false}));
    let union = patch_union::screen_panel(&json!({
        "base": {"a": false},
        "left": {"a": true},
        "right": {"a": false},
        "joint": {"a": true}
    }))
    .unwrap();
    assert_eq!(union["hold"], json!(true));
    assert_eq!(union["lost"], json!([]));
    assert_eq!(union["joint_only"], json!([]));
    assert_eq!(union["gained_over"]["base"], json!(["a"]));
}

#[test]
fn page_coverage_scope_evidence_and_environment_parity() {
    let snapshot = hex64('1');
    let digest = hex64('a');
    let page = |source: &str, offset: i64| json!([source, offset, digest.clone()]);
    let required = json!([page("a", 1), page("a", 3), page("b", 1)]);
    let cell = |reads: Vec<Value>| {
        json!({
            "snapshot": snapshot.clone(),
            "dispatched": reads.len(),
            "reads": reads
        })
    };
    let mut panel = json!({
        "snapshot": snapshot.clone(),
        "required": required,
        "cells": [
            cell(vec![page("b", 1), page("b", 1), page("a", 1)]),
            cell(vec![json!(["a", 3, null])])
        ]
    });
    let partial = page_coverage::check_panel(&panel).unwrap();
    assert_eq!(partial["missing"], json!([["a", 3]]));
    assert_eq!(partial["duplicates"], json!(1));
    assert_eq!(partial["failed"], json!(1));
    assert_eq!(partial["decision"], json!("hold"));
    panel["cells"] = json!([cell(vec![page("a", 1), page("a", 3), page("b", 1)])]);
    let covered = page_coverage::check_panel(&panel).unwrap();
    assert_eq!(covered["decision"], json!("coverage_only"));
    panel["required"].as_array_mut().unwrap().push(page("a", 1));
    assert!(page_coverage::check_panel(&panel).is_err());

    let sha = hex64('a');
    let receipt = |failed: bool, broad: bool| {
        let mut nodes = serde_json::Map::new();
        nodes.insert("focused".to_owned(), json!([["call", "passed"]]));
        if broad {
            nodes.insert(
                "related".to_owned(),
                json!([["call", if failed { "failed" } else { "passed" }]]),
            );
        }
        json!({
            "report": {
                "nodes": nodes,
                "failed": [],
                "covered": ["focused"],
                "exit": i64::from(failed),
                "source_unchanged": true,
                "source_sha256": sha.clone()
            },
            "stages": [i64::from(failed), 0],
            "shell_exit": 0
        })
    };
    let scope_panel = json!({
        "source_sha256": sha.clone(),
        "required": ["focused", "related"],
        "runs": [receipt(false, false)]
    });
    let missing = scope_evidence::check_panel(&scope_panel).unwrap();
    assert_eq!(missing["missing"], json!(1));
    assert_eq!(missing["decision"], json!("hold"));
    let scope_both = json!({
        "source_sha256": sha.clone(),
        "required": ["focused", "related"],
        "runs": [receipt(false, true), receipt(true, true)]
    });
    let masked = scope_evidence::check_panel(&scope_both).unwrap();
    assert_eq!(masked["masked"], json!(1));
    assert_eq!(masked["failed_nodes"], json!(1));
    assert_eq!(masked["conflicting_nodes"], json!(1));

    let complete = json!({"cwd": true, "python_temp": true, "mktemp": true});
    let trial = json!({"cwd": true, "python_temp": true, "mktemp": false});
    let compared = environment_parity::compare(&complete, &trial, None).unwrap();
    assert_eq!(compared["missing"], json!(["mktemp"]));
    assert_eq!(compared["decision"], json!("hold"));
    let identity = |passed: bool| {
        json!({
            "action": hex64('a'),
            "fixture": hex64('b'),
            "grader": hex64('c'),
            "passed": passed
        })
    };
    let pairs = json!([{"reference": identity(true), "trial": identity(true)}]);
    let matched = environment_parity::compare(&complete, &complete, Some(&pairs)).unwrap();
    assert_eq!(matched["decision"], json!("matched_only"));
    assert_eq!(matched["both_passed"], json!(1));
    let measured = environment_parity::measure();
    for key in ["cwd", "python_temp", "mktemp"] {
        assert!(measured[key].is_boolean());
    }
}

#[test]
fn placement_observed_relations_and_outcome_collisions() {
    let rows = json!({
        "A": {"a": "0", "b": "0", "c": "0"},
        "B": {"a": "0", "b": "1", "c": "1"},
        "C": {"a": "1", "b": "0", "c": "0"},
        "D": {"a": "1", "b": "1", "c": "1"},
        "E": {"a": "1", "b": "1", "c": "1"}
    });
    let selection = placement::separate_panel(&json!({"variants": rows})).unwrap();
    assert_eq!(selection["probes"], json!(["a", "b"]));
    assert_eq!(
        selection["classes"],
        json!([["A"], ["B"], ["C"], ["D", "E"]])
    );
    let required = placement::separate_panel(&json!({
        "variants": {
            "A": {"file": "A", "folder": "A", "history": "same"},
            "B": {"file": "B", "folder": "B", "history": "same"}
        },
        "required": ["folder", "history"]
    }))
    .unwrap();
    assert_eq!(required["probes"], json!(["folder", "history"]));
    let axis = json!({
        "p1": ["d", 0],
        "p2": ["d", 1],
        "p3": ["d", 2],
        "p4": ["e", 0]
    });
    let baseline = json!({"p1": "A", "p2": "B", "p3": "B", "p4": "A"});
    assert_eq!(
        placement::transition_pairs(&axis, &baseline).unwrap(),
        vec!["p1".to_owned(), "p2".to_owned()]
    );

    let observations = json!({
        "c1": {"x": "1", "y": "1", "z": "1"},
        "c2": {"x": "2", "y": "2", "z": "1"},
        "c3": {"x": "2", "y": "2", "z": "2"},
        "c4": {"x": "1", "y": "1", "z": "2"}
    });
    let groups = observed_relations::discover(&observations).unwrap();
    assert_eq!(groups, vec![vec!["x".to_owned(), "y".to_owned()]]);
    let noted = observed_relations::inspect_row(&groups, &json!({"x": "a", "y": "a"})).unwrap();
    assert_eq!(noted.get(&groups[0]).map(String::as_str), Some("equal"));
    let changed = observed_relations::changes(
        &groups,
        &json!({"x": "a", "y": "a"}),
        &json!({"x": "a", "y": "b"}),
    )
    .unwrap();
    assert_eq!(
        changed
            .get(&("x".to_owned(), "y".to_owned()))
            .map(String::as_str),
        Some("split")
    );

    let cases = json!([
        {"id": "c1", "outcome": "win", "control": hex64('a'), "candidate": hex64('a')},
        {"id": "c2", "outcome": "lose", "control": hex64('a'), "candidate": hex64('a')},
        {"id": "c3", "outcome": "win", "control": hex64('b'), "candidate": hex64('a')}
    ]);
    let collisions = outcome_collisions::compare_panel(&json!({"cases": cases})).unwrap();
    assert_eq!(collisions["different_outcomes"], json!(2));
    assert_eq!(collisions["resolved"], json!(0));
    assert_eq!(collisions["introduced"], json!(1));
    assert_eq!(collisions["remaining"], json!(1));
    assert_eq!(collisions["decision"], json!("hold"));
}

#[test]
fn trace_transition_witness_selection_replay_and_preservation() {
    let trace = trace_audit::audit(
        &json!([["a"], ["b"], ["c"]]),
        &json!([0, 1, 2, 0]),
        &json!([0, 1]),
        &json!([0, 2]),
    )
    .unwrap();
    assert_eq!(trace["full_union"], json!(false));
    assert_eq!(trace["missed_failures"], json!(1));
    assert_eq!(trace["profile_error_floor"], json!(1));
    assert_eq!(trace["random_miss"], json!([0, 1]));
    assert_eq!(trace["decision"], json!("hold"));

    let transitions = transition_coverage::screen(
        &json!(["r1", "r2", "r3"]),
        &json!({"t1": "PFP", "t2": "PPP"}),
        &json!({"t1": "PFF", "t2": "PPP"}),
    )
    .unwrap();
    assert_eq!(transitions["fixes"]["reference_flips"], json!(1));
    assert_eq!(transitions["fixes"]["candidate_flips"], json!(0));
    assert_eq!(transitions["fixes"]["missed"], json!([["r2", "r3"]]));
    assert_eq!(transitions["no_observed_loss"], json!(true));
    assert_eq!(transitions["reference_signal"], json!(true));
    assert_eq!(transitions["hold"], json!(true));
    let mechanisms = transition_coverage::mechanisms(
        &json!(["A", "B"]),
        &json!({"t1": "PPFFPP", "t2": "PPPFPP"}),
        &json!({"t1": "PPFFPP", "t3": "PPFPPP"}),
    )
    .unwrap();
    assert_eq!(mechanisms["shared"], json!(["PFFP"]));
    assert_eq!(mechanisms["missed"], json!(["PPFP"]));
    assert_eq!(mechanisms["added"], json!(["PFPP"]));
    assert_eq!(mechanisms["hold"], json!(true));

    let rows = json!({
        "a": [true, true, false],
        "b": [true, true, false],
        "c": [false, false, true]
    });
    assert_eq!(
        witness_selection::select(&rows, &json!(2)).unwrap(),
        vec!["a".to_owned(), "c".to_owned()]
    );
    let refine_rows = json!({
        "old": [true, false, false],
        "copy": [true, false, false],
        "more": [false, true, true]
    });
    assert_eq!(
        witness_selection::refine(&refine_rows, &json!(["old", "copy"])).unwrap(),
        vec!["old".to_owned(), "more".to_owned()]
    );
    let wide = json!({
        "a": [true, false, true],
        "b": [true, false, false]
    });
    assert_eq!(
        witness_selection::select(&wide, &json!(1)).unwrap(),
        vec!["a".to_owned()]
    );

    let clean_state = hex64('1');
    let origin_state = hex64('2');
    let challenge_state = hex64('3');
    let replay = witness_replay::screen(
        &json!({"state": clean_state.clone(), "id": "clean", "probes": [probe_row("clean", &clean_state, "p1", true)]}),
        &json!([{"state": origin_state.clone(), "id": "origin", "probes": [probe_row("origin", &origin_state, "p1", false)]}]),
        &json!([{"state": origin_state.clone(), "id": "replay", "probes": [probe_row("replay", &origin_state, "p1", false)]}]),
        &json!([{"state": challenge_state.clone(), "id": "challenge", "probes": [probe_row("challenge", &challenge_state, "p1", false)]}]),
    )
    .unwrap();
    assert_eq!(replay["witnesses"], json!(1));
    assert_eq!(replay["clean_passed"], json!(true));
    assert_eq!(replay["unreproduced"], json!([]));
    assert_eq!(replay["missed"], json!([]));
    assert_eq!(replay["hold"], json!(false));

    let clean = json!({
        "state": clean_state.clone(),
        "id": "r1",
        "reference": [probe_row("r1", &clean_state, "p1", true)],
        "candidate": [probe_row("r1", &clean_state, "p1", true)]
    });
    let fault = json!({
        "state": origin_state.clone(),
        "id": "r2",
        "reference": [probe_row("r2", &origin_state, "p1", false)],
        "candidate": [probe_row("r2", &origin_state, "p1", false)]
    });
    let preserved = probe_preservation::screen(&clean, &json!({"f1": fault})).unwrap();
    assert_eq!(preserved["clean_passed"], json!(true));
    assert_eq!(preserved["retained"], json!(["f1"]));
    assert_eq!(preserved["lost"], json!([]));
    assert_eq!(preserved["hold"], json!(false));
}

#[test]
fn deadline_pipe_prose_deletion_effort_and_text_roundtrip() {
    let templates = json!([
        {"pattern": "retry SCHEDULED_UNTIL={STAMP} then check", "expect": "deadline"},
        {"pattern": "called at {STAMP}", "expect": "absent"},
        {"pattern": "SCHEDULED_UNTIL={STAMP}oops", "expect": "reject"}
    ]);
    let deadlines =
        deadline_templates::expand(&templates, &json!(["2028-02-29T00:03:22"])).unwrap();
    assert_eq!(deadlines.as_object().unwrap().len(), 27);
    assert_eq!(
        deadlines["retry SCHEDULED_UNTIL=2028-02-29T00:03:22,125+05:30 then check"],
        json!(1835375602)
    );
    assert_eq!(deadlines["called at 2028-02-29T00:03:22Z"], json!("absent"));
    assert_eq!(
        deadline_templates::expand(
            &json!([{"pattern": "{STAMP}", "expect": "absent"}]),
            &json!(["2028-02-29T00:03:22+00:00"])
        )
        .unwrap_err()
        .to_string(),
        "host dates must have no offset"
    );

    let pipe = pipe_variants::expand(&json!(["left", "`x|y`", "`c|d`"]));
    assert_eq!(pipe.as_object().unwrap().len(), 4);
    assert_eq!(
        pipe["| left | `x | y` | `c|d` |"],
        json!(["left", "`x | y`", "`c|d`"])
    );
    assert_eq!(
        pipe["| left | x | y | `c|d` |"],
        json!(["left", "x", "y", "`c|d`"])
    );
    for ambiguous in [
        json!("`| a |`"),
        json!("``x|y``"),
        json!("`x | y`"),
        json!(r"`a\|b`"),
        json!("`x|y\nz`"),
    ] {
        let panel = pipe_variants::expand(&json!([ambiguous]));
        assert_eq!(panel.as_object().unwrap().len(), 0);
    }

    let pairs = prose_contrast::contrasts("queue {STAMP} pending confirmation");
    assert_eq!(pairs.len(), 74);
    assert!(pairs.contains(&(
        "queue {STAMP} P: confirmation".to_owned(),
        "queue {STAMP} Q: confirmation".to_owned()
    )));
    assert!(pairs.contains(&(
        "queue {STAMP} pénding confirmation".to_owned(),
        "queue {STAMP} qénding confirmation".to_owned()
    )));
    for seed in [
        "{STAMP}",
        "{STAMP} T08:00",
        "{STAMP} a",
        "{STAMP} then {STAMP}",
        "{STAMP} then\nnow",
        "{STAMP} 12:34",
        "{STAMP} :20",
    ] {
        assert_eq!(
            prose_contrast::contrasts(seed),
            [] as [(std::string::String, std::string::String); 0]
        );
    }

    let cases = deletion_boundary::expand("top\r\n  FLAG\nnext\n", "-FLAG").unwrap();
    let expected: BTreeMap<&str, &str> = cases
        .iter()
        .map(|(sample, _, result)| (sample.as_str(), result.as_str()))
        .collect();
    assert_eq!(
        expected.get("top\r\n  FLAG\r\nnext\n"),
        Some(&"top\r\nnext\n")
    );
    assert_eq!(
        expected.get("top\r\n  FLAG \nnext\n"),
        Some(&"top\r\n   \nnext\n")
    );
    assert_eq!(expected.get("top\r\n  FLAG"), Some(&"top\r\n  "));
    let results: Vec<Value> = cases
        .iter()
        .map(|(_, _, result)| Value::String(result.clone()))
        .collect();
    assert!(
        deletion_boundary::grade(&cases, &Value::Array(results))
            .unwrap()
            .values()
            .all(|ok| *ok)
    );
}

#[test]
fn effort_contrasts_and_text_roundtrip_contract() {
    let effort_cases = effort_contrasts::cases();
    assert_eq!(effort_cases.len(), 125);
    assert_eq!(effort_cases[0].key(), "structured:low");
    assert_eq!(
        effort_cases[0].message,
        "{\"error\": {\"supported\": [\"low\"]}}"
    );
    let fixtures = effort_contrasts::fixtures("A: str = 'x'\nB = \"y\"\n");
    assert_eq!(fixtures, vec!["x".to_owned(), "y".to_owned()]);
    let before = "OLD = \"unrelated\"\n";
    let after = "OLD = \"unrelated\"\nNEW = '{\"supported\": [\"low\", \"high\"]}'\n";
    let mined = effort_contrasts::mine(before, after).unwrap();
    assert_eq!(
        mined["{\"supported\": [\"low\", \"high\"]}"],
        json!(["low", "high"])
    );
    assert_eq!(
        mined["{\"supported\": [\"LOW\", \"HIGH\"]}"],
        json!(["low", "high"])
    );
    assert_eq!(mined["values not supported: ['low', 'high']"], json!([]));

    let ladder = ["minimal", "low", "medium", "high", "xhigh", "max"];
    let mut outputs: BTreeMap<String, (Vec<String>, String)> = BTreeMap::new();
    for case in effort_contrasts::cases() {
        let accepted = if matches!(case.kind.as_str(), "structured" | "prose") {
            case.labels.clone()
        } else {
            Vec::new()
        };
        let expected = ladder
            .iter()
            .rev()
            .find(|level| accepted.iter().any(|label| label == *level))
            .map_or("max", |level| *level)
            .to_owned();
        outputs.insert(case.key(), (accepted, expected));
    }
    assert!(
        effort_contrasts::grade(&outputs)
            .unwrap()
            .values()
            .all(|ok| *ok)
    );

    let roster = text_roundtrip::roster();
    assert_eq!(roster.len(), 1144);
    let unique: BTreeSet<(String, String)> = roster.iter().cloned().collect();
    assert_eq!(unique.len(), 1144);
    assert_eq!(roster[0], ("timestamp".to_owned(), "then notes".to_owned()));
    assert_eq!(
        roster[1],
        ("file".to_owned(), "/board/then notes.txt".to_owned())
    );
    assert_eq!(text_roundtrip::filename_boundaries().len(), 68);
    assert_eq!(
        text_roundtrip::filename_boundaries()[0],
        "/board/é (` notes \").txt"
    );
    let mut observed: BTreeMap<(String, String), Value> = BTreeMap::new();
    for key in &roster {
        observed.insert(key.clone(), json!([]));
    }
    let failures = text_roundtrip::grade(&observed).unwrap();
    assert_eq!(failures, json!({"timestamp": 388, "file": 756}));
    observed.remove(&roster[0]);
    assert!(text_roundtrip::grade(&observed).is_err());

    let base =
        "def format_reference_value(x): return x\ndef parse_context_references(x): return x\n";
    let changed = base.replace("(x): return x", "(x): return str(x)");
    let rows = vec![
        (base.to_owned(), json!([1])),
        (format!("{base}A = 2"), json!([1])),
        (changed.clone(), json!([1])),
        (base.to_owned(), json!([1])),
    ];
    assert_eq!(
        text_roundtrip::history_support("file", &rows).unwrap(),
        json!({"modules": 3, "entry_points": 2, "behaviors": 1})
    );
    let mut conflicting = rows.clone();
    conflicting.push((base.to_owned(), json!([true])));
    assert!(text_roundtrip::history_support("file", &conflicting).is_err());
}

#[test]
fn composition_sibling_contract_timing_kernel_nested_and_intent() {
    let rows = json!([
        {"role": "assistant", "tool_calls": [
            {"id": "0", "function": {"name": "execute_code"}},
            {"id": "1", "function": {"name": "terminal"}},
            {"id": "2", "function": {"name": "execute_code"}}
        ]},
        {"role": "tool", "tool_call_id": "2", "content": "{\"status\":\"error\",\"tool_calls_made\":3,\"output\":\"private\"}"},
        {"role": "tool", "tool_call_id": "1", "content": "{\"status\":\"success\",\"tool_calls_made\":99}"},
        {"role": "tool", "tool_call_id": "0", "content": "{\"status\":\"success\",\"tool_calls_made\":0}"},
        {"role": "assistant", "content": "private"}
    ]);
    let stats = composition::summarize(&rows).unwrap();
    assert_eq!(
        stats,
        json!({
            "tool_turns": 1,
            "outer_calls": 3,
            "code_calls": 2,
            "unknown": 0,
            "reported_dispatches": 3,
            "multi_dispatch_cells": 1,
            "non_success_cells": 1,
            "non_success_dispatches": 3
        })
    );
    let duplicate = json!([
        {"role": "assistant", "tool_calls": [{"id": "0", "function": {"name": "execute_code"}}]},
        {"role": "tool", "tool_call_id": "0", "content": "{\"status\":\"success\",\"tool_calls_made\":2,\"tool_calls_made\":3}"}
    ]);
    let unknown = composition::summarize(&duplicate).unwrap();
    assert_eq!(unknown["unknown"], json!(1));
    assert_eq!(unknown["reported_dispatches"], json!(0));

    let child_rows = json!([["alpha\nbeta\n", "-alpha"], ["one\ntwo\n", "-two"]]);
    let generated = sibling_screen::probes(&child_rows).unwrap();
    assert_eq!(generated.len(), 6);
    assert_eq!(generated[2].1, "-alpha\n+SIBLING_8129");
    let outputs = json!([
        "A",
        "B",
        "ASIBLING_8129",
        "BSIBLING_8129",
        "AZ_48e",
        "BZ_48e"
    ]);
    let kept = sibling_screen::calibrate(&child_rows, &outputs).unwrap();
    assert_eq!(kept.get(&0).map(String::as_str), Some("A"));
    assert_eq!(kept.len(), 2);

    let plan = json!({
        "allowed": [true, [1, false, true]],
        "denied": [false, [0, false, false]]
    });
    let evidence = json!({
        "commitment": "commit",
        "observed": {
            "allowed": [1, false, true],
            "denied": [0, true, false]
        }
    });
    let graded = dispatch_contract::compare(&plan, &evidence, "commit").unwrap();
    assert_eq!(graded["gained"], json!(["denied"]));
    assert_eq!(graded["lost"], json!([]));
    assert_eq!(graded["forbidden"], json!([]));
    assert_eq!(graded["remaining"], json!(0));
    assert_eq!(graded["hold"], json!(false));
}

#[test]
fn instruction_kernel_nested_and_intent_contract() {
    let mut timing = json!({
        "model": "m",
        "provider": "p",
        "minimum_percent": 5,
        "required": ["core", "test"],
        "cases": [{
            "id": "case",
            "family": "family",
            "model": "m",
            "provider": "p",
            "baseline": 100,
            "initial": 85,
            "deliveries": [{"batch": 1, "tokens": 10}],
            "rules": {
                "core": {"ready": 0, "first": 1},
                "test": {"ready": 1, "first": 2}
            }
        }]
    });
    let timing_report = instruction_timing::screen_panel(&timing).unwrap();
    assert_eq!(timing_report["saved"], json!(5));
    assert_eq!(timing_report["late"], json!(0));
    assert_eq!(timing_report["decision"], json!("screen_only"));
    timing["cases"][0]["rules"]["test"]["first"] = json!(1);
    let late = instruction_timing::screen_panel(&timing).unwrap();
    assert_eq!(late["late"], json!(1));
    assert_eq!(late["decision"], json!("hold"));
    timing["cases"][0]["rules"]["test"]["first"] = Value::Null;
    assert_eq!(
        instruction_timing::screen_panel(&timing).unwrap()["decision"],
        json!("screen_only")
    );

    let lifecycle = json!({
        "parent_before": "11",
        "first_read": "absent",
        "rotated": "42",
        "sibling_read": "absent",
        "child_retry": "41",
        "sibling_after": "17",
        "parent_after": "11",
        "reset": "absent",
        "live_children": 0,
        "tracked_children": 0
    });
    assert_eq!(
        kernel_lifecycle::check(&lifecycle).unwrap(),
        json!({"decision": "probe_only", "failed": []})
    );

    let nested = json!([
        ["seed", "success", false, 1, ["read_file"]],
        ["define", "success", true, 0, []],
        ["invoke", "success", true, 2, ["read_file", "read_file"]],
        ["shadow", "success", true, 1, ["search_files"]],
        ["late_error", "error", true, 1, ["read_file"]],
        ["reset", "success", false, 0, []]
    ]);
    assert_eq!(
        nested_dispatch::check(&nested).unwrap(),
        json!({"decision": "probe_only", "failed": []})
    );
    let mut bad_nested = nested.clone();
    bad_nested[2][3] = json!(1);
    assert_eq!(
        nested_dispatch::check(&bad_nested).unwrap()["failed"],
        json!(["invoke"])
    );

    let intent = json!({
        "kanban": {
            "runtime": [true, true],
            "quoted": [true, true],
            "newer": [true, true]
        },
        "todo": {
            "runtime": [true, true],
            "quoted": [true, true],
            "newer": [true, true],
            "bare": [true, true]
        }
    });
    let intent_result = intent_invariance::check(&intent).unwrap();
    assert_eq!(intent_result["failed"], json!([]));
    assert_eq!(intent_result["bare_todo_retained"], json!([true, true]));
    let mut broken_intent = intent.clone();
    broken_intent["kanban"]["quoted"][0] = json!(false);
    broken_intent["todo"]["bare"][1] = json!(false);
    let broken_result = intent_invariance::check(&broken_intent).unwrap();
    assert_eq!(broken_result["failed"], json!(["kanban/quoted/anchor"]));
    assert_eq!(broken_result["bare_todo_retained"], json!([true, false]));
}

struct GoodExchange;

impl dispatch::Exchange for GoodExchange {
    fn exchange(
        &mut self,
        path: &str,
        marker: &str,
        respond: &mut dyn FnMut(&Value) -> hermes_evolve_instruments::Result<Vec<u8>>,
    ) -> hermes_evolve_instruments::Result<Value> {
        let first = json!({
            "model": "example",
            "stream": true,
            "messages": [{"role": "user", "content": "probe"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}]
        });
        let stream = respond(&first)?;
        assert!(stream.ends_with(b"data: [DONE]\n\n"));
        assert!(
            !stream
                .windows(marker.len())
                .any(|window| window == marker.as_bytes())
        );
        let text = String::from_utf8(stream).unwrap();
        let first_line = text.split('\n').next().unwrap();
        let payload = first_line.strip_prefix("data: ").unwrap();
        let chunk: Value = serde_json::from_str(payload).unwrap();
        let call = chunk["choices"][0]["delta"]["tool_calls"][0].clone();
        assert_eq!(call["function"]["name"], json!("read_file"));
        let arguments: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments["path"], json!(path));
        assert_eq!(arguments["limit"], json!(1));
        Ok(json!({
            "model": "example",
            "messages": [
                {"role": "user", "content": "probe"},
                {"role": "assistant", "tool_calls": [call.clone()]},
                {"role": "tool", "tool_call_id": call["id"].clone(), "content": marker}
            ]
        }))
    }
}

struct MarkerPlanner;

impl Planner for MarkerPlanner {
    fn plan(
        &mut self,
        mut messages: Value,
        tools: Option<Value>,
        route: &PlanRoute<'_>,
    ) -> hermes_evolve_instruments::Result<(Value, Option<Value>)> {
        assert_eq!(route.provider, "example-provider");
        assert_eq!(route.api_mode, "chat_completions");
        assert!(!route.cache_disabled);
        if let Some(first) = messages
            .as_array_mut()
            .and_then(|items| items.first_mut())
            .and_then(Value::as_object_mut)
            && let Some(Value::String(text)) = first.get("content").cloned()
        {
            first.insert(
                "content".to_owned(),
                json!([{
                    "type": "text",
                    "text": text,
                    "cache_control": {"type": "ephemeral"}
                }]),
            );
        }
        Ok((messages, tools))
    }
}

struct IdentityPlanner;

impl Planner for IdentityPlanner {
    fn plan(
        &mut self,
        messages: Value,
        tools: Option<Value>,
        _route: &PlanRoute<'_>,
    ) -> hermes_evolve_instruments::Result<(Value, Option<Value>)> {
        Ok((messages, tools))
    }
}

#[test]
fn dispatch_preflight_and_relay_packet_contracts() {
    dispatch::preflight("example", &mut GoodExchange).unwrap();
    let mut ignored =
        |_path: &str,
         _marker: &str,
         _respond: &mut dyn FnMut(&Value) -> hermes_evolve_instruments::Result<Vec<u8>>|
         -> hermes_evolve_instruments::Result<Value> { Ok(json!({"model": "example"})) };
    assert!(dispatch::preflight("example", &mut ignored).is_err());

    let route = (
        "example-provider",
        "https://api.example.invalid/v1",
        "synthetic/model",
    );
    let original = json!({
        "model": route.2,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [],
        "stream": true,
        "reasoning_effort": "medium"
    });
    let before = original.clone();
    let packet: Packet = hermes_evolve_instruments::relay::prepare(
        &original,
        &mut MarkerPlanner,
        route.0,
        route.1,
        route.2,
        &json!(false),
        "5m",
    )
    .unwrap();
    assert_eq!(original, before);
    let body = packet.body().unwrap();
    assert_eq!(body["messages"][0]["content"][0]["type"], json!("text"));
    packet.verify(&body, route.0, route.1).unwrap();
    assert!(packet.verify(&body, "custom", route.1).is_err());
    assert!(packet.verify(&original, route.0, route.1).is_err());
    let mut moved = packet.body().unwrap();
    let cache = moved["messages"][0]["content"][0]
        .as_object_mut()
        .unwrap()
        .remove("cache_control")
        .unwrap();
    moved["messages"][0]
        .as_object_mut()
        .unwrap()
        .insert("cache_control".to_owned(), cache);
    assert!(packet.verify(&moved, route.0, route.1).is_err());
    assert!(
        hermes_evolve_instruments::relay::prepare(
            &original,
            &mut MarkerPlanner,
            route.0,
            "https://127.0.0.1:8080/v1",
            route.2,
            &json!(false),
            "5m",
        )
        .is_err()
    );
    assert!(
        hermes_evolve_instruments::relay::prepare(
            &original,
            &mut MarkerPlanner,
            route.0,
            "http://localhost:9999/v1",
            route.2,
            &json!(false),
            "5m",
        )
        .is_err()
    );

    let plain = json!({
        "model": route.2,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}]
    });
    let identity = hermes_evolve_instruments::relay::prepare(
        &plain,
        &mut IdentityPlanner,
        route.0,
        route.1,
        route.2,
        &json!(false),
        "5m",
    )
    .unwrap();
    assert_eq!(identity.body().unwrap(), plain);
}

#[test]
fn blind_witness_caller_modes_and_changed_first_boundaries() {
    let a = hex64('0');
    let b = hex64('1');
    let c = hex64('2');
    let d = hex64('3');
    let base = hex64('4');
    let x = hex64('5');
    let y = hex64('6');
    let left = json!([
        b.clone(),
        base.clone(),
        x.clone(),
        x.clone(),
        base.clone(),
        y.clone(),
        y.clone(),
        base
    ]);
    let right = json!([
        c.clone(),
        base.clone(),
        x.clone(),
        base.clone(),
        x.clone(),
        y.clone(),
        base.clone(),
        y
    ]);
    let mixed = json!([
        a,
        base.clone(),
        x.clone(),
        x.clone(),
        x.clone(),
        y.clone(),
        y.clone(),
        base
    ]);
    let later = json!([
        d,
        base.clone(),
        x.clone(),
        x.clone(),
        base.clone(),
        y.clone(),
        y.clone(),
        base
    ]);
    let selected =
        blind_witness::select(&json!([later, right, mixed, left.clone(), left.clone()])).unwrap();
    assert_eq!(
        selected,
        json!({
            "decision": "review_only",
            "selected": [b.clone(), c],
            "eligible": [2, 1],
            "distinct": 4
        })
    );
    let inconsistent = json!([
        left,
        json!([
            b,
            base.clone(),
            x.clone(),
            base.clone(),
            x,
            y.clone(),
            base,
            y
        ])
    ]);
    assert!(blind_witness::select(&inconsistent).is_err());

    assert_eq!(
        caller_modes::shape(&caller_modes::PyValue::Str(true)),
        "str:present"
    );
    assert_eq!(
        caller_modes::shape(&caller_modes::PyValue::List(false)),
        "list:empty"
    );
    let (seen, value) = caller_modes::observe(|observer| {
        observer.record(&[
            caller_modes::PyValue::Str(true),
            caller_modes::PyValue::List(false),
        ]);
        observer.record(&[
            caller_modes::PyValue::Str(true),
            caller_modes::PyValue::List(false),
        ]);
        7
    });
    assert_eq!(value, 7);
    assert_eq!(seen.len(), 1);
    assert!(seen.contains("call:str:present,list:empty"));
    let panel = caller_modes::panel(&[seen.clone(), BTreeSet::new(), seen]);
    assert_eq!(panel["events"], json!([0, 1, 0]));
    assert_eq!(panel["profiles"][0], json!(["call:str:present,list:empty"]));
    assert_eq!(panel["profiles"][1], json!(["not-called"]));
}

#[test]
fn changed_first_prioritization_and_bounded_reads() {
    let directory = tempdir().unwrap();
    let prior_path = directory.path().join("before.txt");
    let after_path = directory.path().join("test_now.py");
    let prior = "import pytest\ndef test_old(): pass\nclass TestOne:\n    def test_same(self): pass\nclass TestTwo:\n    @pytest.mark.parametrize('n', [1, 2])\n    def test_same(self, n): assert n > 0\n";
    let current = format!("{}def test_new(): pass\n", prior.replace("n > 0", "n > 1"));
    fs::write(&prior_path, prior).unwrap();
    fs::write(&after_path, &current).unwrap();
    let item = |class: Option<&str>, name: &str| changed_first::TestItem {
        path: after_path.clone(),
        class: class.map(str::to_owned),
        originalname: Some(name.to_owned()),
    };
    let mut items = vec![
        item(None, "test_old"),
        item(Some("TestOne"), "test_same"),
        item(Some("TestTwo"), "test_same"),
        item(Some("TestTwo"), "test_same"),
        item(None, "test_new"),
    ];
    changed_first::prioritize(&mut items, Some(&prior_path));
    let order: Vec<(Option<String>, Option<String>)> = items
        .iter()
        .map(|entry| (entry.class.clone(), entry.originalname.clone()))
        .collect();
    assert_eq!(
        order,
        vec![
            (Some("TestTwo".to_owned()), Some("test_same".to_owned())),
            (Some("TestTwo".to_owned()), Some("test_same".to_owned())),
            (None, Some("test_new".to_owned())),
            (None, Some("test_old".to_owned())),
            (Some("TestOne".to_owned()), Some("test_same".to_owned()))
        ]
    );
    let changed = changed_first::changed_keys(&prior_path, &after_path).unwrap();
    assert!(changed.contains(&(Some("TestTwo".to_owned()), "test_same".to_owned())));
    assert!(changed.contains(&(None, "test_new".to_owned())));
    assert_eq!(changed.len(), 2);
    fs::write(&prior_path, "bad syntax !!!").unwrap();
    let mut unchanged = vec![item(None, "test_old"), item(Some("TestTwo"), "test_same")];
    changed_first::prioritize(&mut unchanged, Some(&prior_path));
    assert_eq!(unchanged[0].originalname.as_deref(), Some("test_old"));
    assert_eq!(unchanged[1].originalname.as_deref(), Some("test_same"));

    #[cfg(unix)]
    {
        let link = directory.path().join("link.txt");
        std::os::unix::fs::symlink(&after_path, &link).unwrap();
        assert!(matches!(
            changed_first::definitions(&link),
            Err(InstrumentsError::Symlink(_))
        ));
    }
    let oversized = directory.path().join("oversized.txt");
    let bytes = vec![b'a'; changed_first::MAX_DEFINITION_FILE_BYTES + 1];
    fs::write(&oversized, bytes).unwrap();
    assert!(matches!(
        changed_first::definitions(&oversized),
        Err(InstrumentsError::Value(message)) if message.contains("exceeds")
    ));
}

fn changed_first_lines(entries: &[(&str, &[(&str, i64)])]) -> changed_first::LineMap {
    entries
        .iter()
        .map(|(node, hits)| {
            (
                (*node).to_owned(),
                hits.iter()
                    .map(|(path, line)| ((*path).to_owned(), *line))
                    .collect(),
            )
        })
        .collect()
}

#[test]
fn changed_first_rank_orders_named_and_mapped_tests_and_drops_nothing() {
    let nodes = [
        "tests/a/test_z.py::t",
        "tests/a/test_mod.py::t[x::y]",
        "tests/b/test_mod.py::t",
        "tests/a/test_mod.py::hit",
        "tests/a/test_z.py::hit",
        "tests/a/test_z.py::t",
    ];
    let owned: Vec<String> = nodes.iter().map(|node| (*node).to_owned()).collect();
    let picked = |indices: &[usize]| -> Vec<String> {
        indices
            .iter()
            .map(|index| nodes[*index].to_owned())
            .collect()
    };
    let edit = |text: &str| changed_first::ChangedLine::parse(text).unwrap();
    let lines = changed_first_lines(&[
        (
            "tests/a/test_z.py::hit",
            &[("pkg/a/mod.py", 9), ("pkg/a/mod.py", 4)],
        ),
        ("tests/a/test_mod.py::hit", &[("pkg/a/mod.py", 5)]),
        (
            "tests/a/test_z.py::t",
            &[("pkg/a/mod.py", 6), ("pkg/b/mod.py", 4)],
        ),
        ("tests/gone.py::t", &[("pkg/a/mod.py", 4)]),
    ]);
    let changed = [edit("pkg/a/mod.py:4-5")];
    let expected = picked(&[3, 4, 1, 0, 2, 5]);
    assert_eq!(
        changed_first::rank(&owned, &changed, Some(&lines)),
        expected
    );
    assert_eq!(
        changed_first::rank(&nodes, &changed, Some(&lines)),
        expected
    );
    assert_eq!(
        changed_first::rank(&nodes, &changed, None),
        picked(&[1, 3, 0, 2, 4, 5])
    );
    // Without a sibling folder, every file with the right name leads.
    assert_eq!(
        changed_first::rank(&nodes, &[edit("src/mod.py:1")], None),
        picked(&[1, 2, 3, 0, 4, 5])
    );
    let untouched = picked(&[0, 1, 2, 3, 4, 5]);
    assert_eq!(
        changed_first::rank(&nodes, &[edit("pkg/other.py:1-9")], Some(&lines)),
        untouched
    );
    assert_eq!(changed_first::rank(&nodes, &[], Some(&lines)), untouched);
    // Two edits: each contributes its own named file and lines.
    let both = [edit("pkg/a/mod.py:4-5"), edit("pkg/b/mod.py:4")];
    let ranked = changed_first::rank(&nodes, &both, Some(&lines));
    assert_eq!(ranked, picked(&[3, 0, 4, 5, 1, 2]));
    // Nothing is dropped: the result is the same nodes, including the repeat.
    let mut sorted = ranked.clone();
    sorted.sort();
    let mut collected = owned;
    collected.sort();
    assert_eq!(sorted, collected);
    assert_eq!(
        ranked
            .iter()
            .filter(|node| node.as_str() == nodes[0])
            .count(),
        2
    );
    // Paths outside ASCII compare by their characters, never by bytes.
    let unicode = ["tests/π/test_z.py::t", "tests/π/test_mod.py::t"];
    assert_eq!(
        changed_first::rank(&unicode, &[edit("pkg/π/mod.py:1")], None),
        ["tests/π/test_mod.py::t", "tests/π/test_z.py::t"]
    );
    // A node keeps its file part as written, so a non-normalised part is not named.
    let dotted = ["./test_mod.py::t", "test_z.py::t"];
    assert_eq!(
        changed_first::rank(&dotted, &[edit("mod.py:1")], None),
        dotted
    );
}

#[test]
fn changed_first_changed_line_parses_ranges_and_rejects_everything_else() {
    let edit = |text: &str| changed_first::ChangedLine::parse(text).unwrap();
    assert_eq!(
        edit("mod.py:3"),
        changed_first::ChangedLine {
            path: "mod.py".to_owned(),
            first: 3,
            last: 3
        }
    );
    assert_eq!(
        edit("./pkg//a/./mod.py:2-4"),
        changed_first::ChangedLine {
            path: "pkg/a/mod.py".to_owned(),
            first: 2,
            last: 4
        }
    );
    assert_eq!(
        edit("/lib/π/mod.py:12-15"),
        changed_first::ChangedLine {
            path: "/lib/π/mod.py".to_owned(),
            first: 12,
            last: 15
        }
    );
    // An empty last line repeats the first one.
    assert_eq!(
        edit("mod.py:7-"),
        changed_first::ChangedLine {
            path: "mod.py".to_owned(),
            first: 7,
            last: 7
        }
    );
    assert_eq!(
        edit("mod.py:18446744073709551615"),
        changed_first::ChangedLine {
            path: "mod.py".to_owned(),
            first: u64::MAX,
            last: u64::MAX
        }
    );
    for bad in [
        "mod.py",
        "mod.py:0",
        "mod.py:4-2",
        ":3",
        "",
        "mod.py:",
        "mod.py:x",
        "mod.py:3-4-5",
        "mod.py:3-0",
        "mod.py: 3",
        "mod.py:+3",
        "mod.py:-3",
        "mod.py:3--4",
        "mod.py:1_0",
        "mod.py:\u{663}",
        "mod.py:18446744073709551616",
        "mod.py:1-18446744073709551616",
    ] {
        assert_eq!(
            changed_first::ChangedLine::parse(bad),
            Err(InstrumentsError::Value(format!(
                "expected FILE:LINE or FILE:FIRST-LAST, got '{bad}'"
            ))),
            "{bad}"
        );
    }
    // Control characters and quotes are shown as Python's repr shows them.
    for (bad, shown) in [
        ("mo'd.py:x", "\"mo'd.py:x\""),
        ("mo'd\"d.py:x", "'mo\\'d\"d.py:x'"),
        ("mod.py:\n3", "'mod.py:\\n3'"),
        ("mod.py:\t3", "'mod.py:\\t3'"),
        ("mod.py:3-\u{7f}", "'mod.py:3-\\x7f'"),
    ] {
        assert_eq!(
            changed_first::ChangedLine::parse(bad),
            Err(InstrumentsError::Value(format!(
                "expected FILE:LINE or FILE:FIRST-LAST, got {shown}"
            ))),
            "{bad:?}"
        );
    }
}

#[test]
fn changed_first_changed_line_error_escapes_invisible_characters() {
    // Invisible format characters must not reach a log or a terminal unescaped.
    for (bad, shown) in [
        ("mod.py:3\u{ad}", "'mod.py:3\\xad'"),
        ("mod.py:3\u{200b}", "'mod.py:3\\u200b'"),
        ("mod.py:3\u{202e}", "'mod.py:3\\u202e'"),
        ("mod.py:3\u{2066}", "'mod.py:3\\u2066'"),
        ("mod.py:3\u{feff}", "'mod.py:3\\ufeff'"),
    ] {
        assert_eq!(
            changed_first::ChangedLine::parse(bad),
            Err(InstrumentsError::Value(format!(
                "expected FILE:LINE or FILE:FIRST-LAST, got {shown}"
            ))),
            "{bad:?}"
        );
    }
}

#[test]
fn changed_first_line_map_loads_bounded_json_or_falls_back() {
    let directory = tempdir().unwrap();
    let write = |name: &str, bytes: &[u8]| -> std::path::PathBuf {
        let path = directory.path().join(name);
        fs::write(&path, bytes).unwrap();
        path
    };
    let deep = format!(
        "{{\"test_a.py::test_other\":{}{}}}",
        "[".repeat(200),
        "]".repeat(200)
    );
    let malformed: &[&[u8]] = &[
        br#"{"test_a.py::test_other": [["mod.py"]]}"#,
        br#"{"test_a.py::test_other": [["mod.py", "3"]]}"#,
        br#"{"test_a.py::test_other": [["mod.py", 3.0]]}"#,
        br#"{"test_a.py::test_other": [["mod.py", true]]}"#,
        br#"{"test_a.py::test_other": [["mod.py", 9223372036854775808]]}"#,
        br#"{"test_a.py::test_other": ["mod.py", 3]}"#,
        br#"{"test_a.py::test_other": [["mod.py", 3, 4]]}"#,
        br#"{"test_a.py::test_other": "mod.py"}"#,
        br#"{"test_a.py::test_other": null}"#,
        br#"{"test_a.py::test_other": [["mod.py", 3]]} {"k": []}"#,
        b"[]",
        b"\"text\"",
        b"5",
        b"{",
        deep.as_bytes(),
    ];
    for bytes in malformed {
        let path = write("bad.json", bytes);
        assert_eq!(changed_first::line_map(Some(&path)), None);
    }
    assert_eq!(changed_first::line_map(None), None);
    assert_eq!(
        changed_first::line_map(Some(&directory.path().join("missing.json"))),
        None
    );
    assert_eq!(changed_first::line_map(Some(directory.path())), None);
    assert_eq!(
        changed_first::line_map(Some(&write("utf16.json", &[0xff, 0xfe, b'{', 0, b'}', 0]))),
        None
    );

    let expected = changed_first_lines(&[
        (
            "test_a.py::test_far[x::y]",
            &[("mod.py", 3), ("pkg/π.py", -1)],
        ),
        ("test_a.py::test_other", &[]),
    ]);
    let valid = r#"{"test_a.py::test_other": [], "test_a.py::test_far[x::y]": [["mod.py", 3], ["pkg/π.py", -1]]}"#;
    let path = write("map.json", valid.as_bytes());
    assert_eq!(changed_first::line_map(Some(&path)), Some(expected.clone()));
    // A leading byte order mark is accepted, as the reference loader does.
    let mut marked = b"\xef\xbb\xbf".to_vec();
    marked.extend_from_slice(valid.as_bytes());
    assert_eq!(
        changed_first::line_map(Some(&write("marked.json", &marked))),
        Some(expected)
    );
    assert_eq!(
        changed_first::line_map(Some(&write("empty.json", b"{}"))),
        Some(BTreeMap::new())
    );
    #[cfg(unix)]
    {
        let link = directory.path().join("link.json");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert_eq!(changed_first::line_map(Some(&link)), None);
    }
    // A valid map is refused once padded past the size limit, for its size alone.
    let valid_line_map = br#"{"test_a.py::t":[["a.py",1]]}"#;
    assert_eq!(
        changed_first::line_map(Some(&write("small.json", valid_line_map))),
        Some(changed_first_lines(&[("test_a.py::t", &[("a.py", 1)])]))
    );
    let mut oversized_bytes = valid_line_map.to_vec();
    oversized_bytes.resize(changed_first::MAX_LINE_MAP_BYTES + 1, b' ');
    let oversized = write("oversized.json", &oversized_bytes);
    assert_eq!(changed_first::line_map(Some(&oversized)), None);
}

#[test]
fn changed_first_orders_a_collection_and_reports_the_line_map() {
    fn order(
        items: &mut [String],
        changed: &[changed_first::ChangedLine],
        lines: Option<&changed_first::LineMap>,
    ) -> changed_first::CollectionNote {
        changed_first::prioritize_changed_lines(items, changed, lines).unwrap()
    }
    let other = "test_a.py::test_other";
    let far = "test_a.py::test_far[x::y]";
    let near = "test_mod.py::test_near";
    let baseline = [other, far, near];
    let start = || -> Vec<String> { baseline.iter().map(|node| (*node).to_owned()).collect() };
    let edit = changed_first::ChangedLine::parse("./mod.py:2-4").unwrap();
    let mut items = start();
    assert_eq!(
        changed_first::prioritize_changed_lines(&mut items, &[], None),
        None
    );
    assert_eq!(items, baseline);

    let directory = tempdir().unwrap();
    let map_path = directory.path().join("map.json");
    fs::write(
        &map_path,
        r#"{"test_a.py::test_far[x::y]": [["mod.py", 3]]}"#,
    )
    .unwrap();
    // The map lives outside the project folder and is still usable.
    let lines = changed_first::line_map(Some(&map_path));
    let mut items = start();
    let note = order(&mut items, std::slice::from_ref(&edit), lines.as_ref());
    assert_eq!(items, [far, near, other]);
    assert_eq!(
        note,
        changed_first::CollectionNote {
            mapped: 1,
            named: 1,
            other: 1,
            usable_line_map: true
        }
    );
    assert_eq!(note.report(), "changed-first: 1 mapped, 1 named, 1 other");
    // The likely failure runs first, so stopping at the first failure reaches it.
    let ranked = changed_first::rank(&baseline, std::slice::from_ref(&edit), lines.as_ref());
    assert_eq!(ranked.first().map(String::as_str), Some(far));
    assert_eq!(ranked.len(), baseline.len());

    fs::write(
        directory.path().join("bad.json"),
        r#"{"test_a.py::test_other": [["mod.py"]]}"#,
    )
    .unwrap();
    let missing = changed_first::line_map(Some(&directory.path().join("missing.json")));
    let bad = changed_first::line_map(Some(&directory.path().join("bad.json")));
    let fallback = [near, other, far];
    let unusable = "changed-first: 0 mapped, 1 named, 2 other (no usable line map)";
    for map in [None, missing, bad] {
        let mut items = start();
        let note = order(&mut items, std::slice::from_ref(&edit), map.as_ref());
        assert_eq!(items, fallback);
        assert_eq!(note.report(), unusable);
    }
    // A map that lists none of the collected tests is not usable either.
    let gone = changed_first_lines(&[("test_gone.py::t", &[("mod.py", 3)])]);
    let mut items = start();
    let note = order(&mut items, std::slice::from_ref(&edit), Some(&gone));
    assert_eq!(items, fallback);
    assert_eq!(note.report(), unusable);
    // The same test requested twice still runs twice.
    let mut repeated: Vec<String> = [other, far, near, other, far]
        .iter()
        .map(|node| (*node).to_owned())
        .collect();
    order(&mut repeated, std::slice::from_ref(&edit), lines.as_ref());
    assert_eq!(repeated, [far, far, near, other, other]);
    // A deselected sibling must not suppress the remaining file name match.
    let sibling = changed_first::ChangedLine::parse("pkg/mod.py:3").unwrap();
    let mut items = start();
    let note = order(&mut items, std::slice::from_ref(&sibling), None);
    assert_eq!(items, fallback);
    assert_eq!(note.report(), unusable);
    // A collected sibling in the module's folder takes the lead instead.
    let mut with_sibling: Vec<String> = [other, far, near, "pkg/test_mod.py::test_unselected"]
        .iter()
        .map(|node| (*node).to_owned())
        .collect();
    order(&mut with_sibling, std::slice::from_ref(&sibling), None);
    assert_eq!(
        with_sibling,
        ["pkg/test_mod.py::test_unselected", other, far, near]
    );
    // Borrowed node IDs order as well as owned ones.
    let mut borrowed = ["test_z.py::t", "test_b.py::t"];
    let named = changed_first::ChangedLine::parse("b.py:1").unwrap();
    let note =
        changed_first::prioritize_changed_lines(&mut borrowed, std::slice::from_ref(&named), None)
            .unwrap();
    assert_eq!(borrowed, ["test_b.py::t", "test_z.py::t"]);
    assert_eq!(note.named, 1);
    assert_eq!(note.mapped + note.other, 1);
}

#[test]
fn recombine_matches_reference_proposals() {
    let base = "A = 0\nB = 0\nC = 0\n";
    let current = "A = 1\nB = 1\nC = 1\n";
    let donor = "A = 0  # preserve\nB = 0\nC = 2\n";
    let proposals = recombine::proposals(base, current, donor, 3).unwrap();
    assert_eq!(
        proposals,
        vec![
            (
                vec!["A".to_owned()],
                "A = 1  # preserve\nB = 0\nC = 2\n".to_owned()
            ),
            (
                vec!["B".to_owned()],
                "A = 0  # preserve\nB = 1\nC = 2\n".to_owned()
            ),
            (
                vec!["A".to_owned(), "B".to_owned()],
                "A = 1  # preserve\nB = 1\nC = 2\n".to_owned()
            )
        ]
    );
    assert_eq!(
        recombine::proposals(base, current, donor, 1).unwrap().len(),
        1
    );
    assert_eq!(
        recombine::proposals(base, current, base, 3).unwrap(),
        [] as [(std::vec::Vec<std::string::String>, std::string::String); 0]
    );
    assert_eq!(
        recombine::proposals(base, current, "A = 0\nA = 0\nC = 2\n", 3).unwrap(),
        [] as [(std::vec::Vec<std::string::String>, std::string::String); 0]
    );
    assert!(recombine::proposals(base, current, "A = 0\nB = 0\nC = 0\n", 0).is_err());

    let shared_base = "A = 0\ndef f(x): return split('a', x)\n";
    let shared_current = shared_base.replace('0', "1").replace("'a'", "'b'");
    let shared_donor = shared_base.replace("return", "π = 1; return");
    let shared = recombine::proposals(shared_base, &shared_current, &shared_donor, 3).unwrap();
    let expected = shared_donor.replace('0', "1").replace("'a'", "'b'");
    assert_eq!(shared.last().unwrap().1, expected);
}

#[test]
fn python_source_analysis_reexports_are_available() {
    let sites = hermes_evolve_instruments::consumer_roles::sites(
        "from pkg import render\nrender('a')\n",
        "pkg",
        "render",
    );
    assert_eq!(sites.len(), 1);
    let variants = hermes_evolve_instruments::string_neighbors::neighbors(
        "value = text.strip()\n",
        "value = text.rstrip()\n",
        "alpha beta",
        4,
    )
    .unwrap();
    assert_ne!(variants, [] as [std::string::String; 0]);
}

mod evidence_exposure_upstream {
    use hermes_evolve_instruments::error::InstrumentsError;
    use hermes_evolve_instruments::evidence_exposure;
    use serde_json::{Value, json};

    const OLD: &str = "The café table is booked for 6 people.";
    const NEW: &str = "Change of plan: make that 9 people, please.";
    const PHRASE: &str = "make that 9 people";

    fn long() -> String {
        format!(
            "{}Oh, and the café booking is now 9 people.",
            "Notes. ".repeat(40)
        )
    }

    fn row(number: i64, text: &str) -> Value {
        json!({"id": number, "role": "user", "content": text})
    }

    fn found(rows: &[Value]) -> Value {
        found_with(rows, "s1", "Dinner", OLD, 1)
    }

    fn found_with(rows: &[Value], session: &str, title: &str, snippet: &str, hit: i64) -> Value {
        json!({
            "success": true,
            "mode": "discover",
            "query": "booking size",
            "results": [{
                "session_id": session,
                "title": title,
                "match_message_id": hit,
                "snippet": snippet,
                "messages": rows,
            }]
        })
    }

    fn scroll(rows: &[Value]) -> Value {
        json!({
            "success": true,
            "mode": "scroll",
            "session_id": "s1",
            "messages": rows,
        })
    }

    fn call(reply: Value) -> Value {
        call_args(reply, json!({"query": "booking size"}))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn call_args(reply: Value, args: Value) -> Value {
        json!({
            "args": args,
            "reply": serde_json::to_string(&reply).unwrap(),
        })
    }

    fn plan(new: &str, phrase: &str) -> Value {
        json!({
            "stores": {"a": {
                "m1": {"session": "s1", "text": OLD},
                "m2": {"session": "s1", "text": new},
                "m3": {"session": "s2", "text": new},
            }},
            "cases": [{
                "id": "c1",
                "group": "g1",
                "store": "a",
                "question": "How many seats?",
                "required": [[{"source": "m2", "text": phrase}]],
                "stale": [{"source": "m1", "text": "booked for 6"}],
            }]
        })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn arm(calls: Vec<Value>) -> Value {
        json!({
            "rows": {"a": {"m1": 1, "m2": 2, "m3": 3}},
            "calls": {"c1": calls},
        })
    }

    fn compare_calls(
        calls: Vec<Value>,
        new: &str,
        phrase: &str,
    ) -> Result<Value, InstrumentsError> {
        let plan = plan(new, phrase);
        let left = arm(calls.clone());
        let right = arm(calls);
        evidence_exposure::compare(&plan, &json!({"control": left, "candidate": right}))
    }

    fn grade_with(
        calls: Vec<Value>,
        new: &str,
        phrase: &str,
    ) -> Result<(String, String, String, Value), InstrumentsError> {
        let result = compare_calls(calls, new, phrase)?;
        let case = &result["control"]["cases"]["c1"];
        Ok((
            result["decision"].as_str().unwrap_or_default().to_owned(),
            case["first"].as_str().unwrap_or_default().to_owned(),
            case["final"].as_str().unwrap_or_default().to_owned(),
            case["completed_by"].clone(),
        ))
    }

    fn grade(calls: Vec<Value>) -> (String, String, String, Value) {
        grade_with(calls, NEW, PHRASE).unwrap()
    }

    #[test]
    fn browse_names_a_session_but_not_a_scroll_anchor() {
        let browse = call_args(
            json!({
                "success": true,
                "mode": "browse",
                "results": [{"session_id": "s1", "preview": "Dinner"}],
            }),
            json!({"limit": 1}),
        );
        let read = json!({
            "success": true,
            "mode": "read",
            "session_id": "s1",
            "messages": [row(2, NEW)],
        });
        let recovered = grade(vec![
            browse.clone(),
            call_args(read.clone(), json!({"session_id": "s1"})),
        ]);
        assert_eq!(recovered.2, "right");
        assert_eq!(recovered.3, json!("other"));
        let error = grade_with(
            vec![
                browse,
                call_args(read, json!({"session_id": "s1", "around_message_id": 1})),
            ],
            NEW,
            PHRASE,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("row was never delivered"));
    }

    #[test]
    fn browse_missing_results_is_empty_but_non_array_results_fail() {
        let browse = |reply| call_args(reply, json!({"limit": 1}));
        let result = grade(vec![browse(json!({
            "success": true,
            "mode": "browse",
        }))]);
        assert_eq!(result.0, "evidence_only");
        assert_eq!(result.1, "missing");
        assert_eq!(result.2, "missing");
        assert_eq!(result.3, Value::Null);

        let error = grade_with(
            vec![browse(json!({
                "success": true,
                "mode": "browse",
                "results": null,
            }))],
            NEW,
            PHRASE,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(error, "expected browse results");
    }

    #[test]
    fn null_anchor_read_does_not_count_as_scroll() {
        let read = json!({
            "success": true,
            "mode": "read",
            "session_id": "s1",
            "messages": [row(2, NEW)],
        });
        let result = grade(vec![
            call(found(&[row(1, OLD)])),
            call_args(read, json!({"session_id": "s1", "around_message_id": null})),
        ]);
        assert_eq!(result.2, "right");
        assert_eq!(result.3, json!("other"));
    }

    #[test]
    fn text_is_credited_only_to_its_exact_row() {
        let examples = vec![
            (
                row(2, "Change  of plan:\n make that\u{a0}9 people, please."),
                "right",
            ),
            (row(3, NEW), "invalid"),
            (row(1, NEW), "invalid"),
            (row(9, NEW), "invalid"),
            (row(2, &format!("{NEW} Thanks")), "invalid"),
            (row(2, NEW.strip_suffix('.').unwrap_or(NEW)), "invalid"),
            (row(2, "Change of plan: make that 9\u{2026}"), "missing"),
            (
                row(2, "Change of plan: make that 9 people\u{2026}"),
                "right",
            ),
        ];
        for (shown, expected) in examples {
            let reply = found_with(&[shown], "s1", "Dinner", "Session title matched: Dinner", 1);
            assert_eq!(grade(vec![call(reply)]).1, expected);
        }
    }

    #[test]
    fn equivalent_unicode_matches_but_compatibility_digits_do_not() {
        let long = long();
        let decomposed = long.replace('é', "e\u{301}");
        let reply = vec![call(found(&[row(2, &decomposed)]))];
        assert_eq!(
            grade_with(reply.clone(), &long, "café booking is now 9")
                .unwrap()
                .1,
            "right"
        );
        let error = grade_with(reply, &long, "now \u{2079} people")
            .unwrap_err()
            .to_string();
        assert!(error.contains("not in its source"));

        let squared = "Total 10\u{b2} people";
        assert_eq!(
            grade_with(vec![call(found(&[row(2, squared)]))], squared, "10\u{b2}",)
                .unwrap()
                .1,
            "right"
        );
        assert!(
            grade_with(
                vec![call(found(&[row(2, "Total 102 people")]))],
                "Total 102 people",
                "10\u{b2}",
            )
            .unwrap_err()
            .to_string()
            .contains("not in its source")
        );
    }

    #[test]
    fn same_words_without_the_listed_source_hold() {
        let replies = vec![
            found_with(&[row(1, OLD)], "s1", NEW, OLD, 1),
            found_with(&[row(1, OLD)], "s1", "Dinner", NEW, 1),
            found_with(
                &[row(3, NEW)],
                "s2",
                "Dinner",
                "Session title matched: Dinner",
                3,
            ),
        ];
        for reply in replies {
            let result = grade(vec![call(reply)]);
            assert_eq!(result.0, "hold");
            assert_eq!(result.1, "ambiguous");
        }
    }

    #[test]
    fn listed_copy_counts_and_every_group_is_needed() {
        let mut plan = plan(NEW, PHRASE);
        let copy = vec![call(found_with(&[row(3, NEW)], "s2", "Dinner", "none", 3))];
        let run = |plan: &Value| {
            evidence_exposure::compare(
                plan,
                &json!({"control": arm(copy.clone()), "candidate": arm(copy.clone())}),
            )
            .unwrap()["control"]["first"]
                .clone()
        };
        plan["cases"][0]["required"][0]
            .as_array_mut()
            .unwrap()
            .push(json!({"source": "m3", "text": NEW}));
        assert_eq!(run(&plan)["right"], json!(1));
        plan["cases"][0]["stale"] = json!([]);
        plan["cases"][0]["required"] = json!([
            [
                {"source": "m2", "text": PHRASE},
                {"source": "m3", "text": NEW},
            ],
            [{"source": "m1", "text": OLD}],
        ]);
        assert_eq!(run(&plan)["partial"], json!(1));
    }

    #[test]
    fn leaked_answers_and_supplied_targets_are_refused() {
        let examples = vec![
            (
                vec![call_args(
                    found(&[row(2, NEW)]),
                    json!({"query": "make that 9 PEOPLE"}),
                )],
                "question or call",
            ),
            (
                vec![call_args(
                    scroll(&[row(2, NEW)]),
                    json!({"session_id": "s1", "around_message_id": 2}),
                )],
                "first call",
            ),
            (
                vec![
                    call(found(&[row(1, OLD)])),
                    call_args(
                        scroll(&[row(2, NEW)]),
                        json!({"session_id": "s1", "around_message_id": 2}),
                    ),
                ],
                "row was never",
            ),
            (
                vec![
                    call(found(&[row(1, OLD)])),
                    call_args(
                        found_with(&[row(3, NEW)], "s2", "Dinner", OLD, 3),
                        json!({"session_id": "s2"}),
                    ),
                ],
                "session was never",
            ),
        ];
        for (calls, expected) in examples {
            let error = grade_with(calls, NEW, PHRASE).unwrap_err().to_string();
            assert!(error.contains(expected));
            assert!(!error.contains('9'));
        }
    }

    #[test]
    fn unusable_evidence_is_refused() {
        for (phrase, expected) in [
            ("9 peop", "cuts a word"),
            ("e", "repeats"),
            (" ", "not in its source"),
        ] {
            let error = grade_with(vec![call(found(&[row(1, OLD)]))], NEW, phrase)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected));
        }
    }

    #[test]
    fn missing_rows_failed_calls_and_duplicate_ids_do_not_pass() {
        let plan = plan(NEW, PHRASE);
        let good = arm(vec![call(found(&[row(2, NEW)]))]);
        let mut bad = good.clone();
        bad["rows"]["a"].as_object_mut().unwrap().remove("m3");
        let result = evidence_exposure::compare(
            &plan,
            &json!({"control": good.clone(), "candidate": bad.clone()}),
        )
        .unwrap();
        assert_eq!(result["candidate"]["unstored"], json!(1));
        assert_eq!(result["decision"], json!("hold"));
        let clean = evidence_exposure::compare(
            &plan,
            &json!({"control": good.clone(), "candidate": good.clone()}),
        )
        .unwrap();
        assert_eq!(clean["decision"], json!("evidence_only"));
        assert_eq!(clean["groups"], json!(1));
        assert_eq!(clean["identical_first_replies"], json!(1));
        let raw = good["calls"]["c1"][0]["reply"].as_str().unwrap();
        assert_eq!(
            clean["control"]["cases"]["c1"]["first_bytes"],
            json!(raw.len())
        );
        assert_eq!(
            clean["control"]["cases"]["c1"]["total_bytes"],
            json!(raw.len())
        );

        let failed = arm(vec![call(json!({"success": false, "error": "closed"}))]);
        let result = evidence_exposure::compare(
            &plan,
            &json!({"control": failed, "candidate": good.clone()}),
        )
        .unwrap();
        assert_eq!(result["decision"], json!("hold"));
        bad["rows"]["a"] = json!({"m1": 1, "m2": 2, "m3": 2});
        let error =
            evidence_exposure::compare(&plan, &json!({"control": good.clone(), "candidate": bad}))
                .unwrap_err()
                .to_string();
        assert!(error.contains("distinct"));
    }

    #[test]
    fn unmapped_row_invalidates_its_case_not_the_run() {
        let plan = plan(NEW, PHRASE);
        let good = arm(vec![
            call(found(&[row(1, OLD)])),
            call_args(
                scroll(&[row(2, NEW)]),
                json!({"session_id": "s1", "around_message_id": 1}),
            ),
        ]);
        let mut bad = good.clone();
        bad["rows"]["a"].as_object_mut().unwrap().remove("m1");
        let result =
            evidence_exposure::compare(&plan, &json!({"control": good, "candidate": bad})).unwrap();
        assert_eq!(result["decision"], json!("hold"));
        assert_eq!(
            result["candidate"]["cases"]["c1"]["final"],
            json!("invalid")
        );
    }

    #[test]
    fn strict_schema_rosters_overlap_and_report_privacy() {
        let mut plan = plan(NEW, PHRASE);
        let good = arm(vec![call(found(&[row(2, NEW)]))]);
        let result = evidence_exposure::compare(
            &plan,
            &json!({"control": good.clone(), "candidate": good.clone()}),
        )
        .unwrap();
        let output = serde_json::to_string(&result).unwrap();
        for private in [OLD, NEW, PHRASE, "booked", "people"] {
            assert!(!output.contains(private));
        }

        let duplicate = plan["cases"][0].clone();
        plan["cases"].as_array_mut().unwrap().push(duplicate);
        assert!(
            evidence_exposure::compare(
                &plan,
                &json!({"control": good.clone(), "candidate": good.clone()}),
            )
            .unwrap_err()
            .to_string()
            .contains("duplicate")
        );
        let mut plan = self::plan(NEW, PHRASE);
        plan["cases"][0]["required"][0][0]["source"] = json!("unknown");
        assert!(
            evidence_exposure::compare(
                &plan,
                &json!({"control": good.clone(), "candidate": good.clone()}),
            )
            .unwrap_err()
            .to_string()
            .contains("unknown evidence source")
        );
        let mut plan = self::plan(NEW, PHRASE);
        let overlap = plan["cases"][0]["required"][0].clone();
        plan["cases"][0]["stale"] = overlap;
        assert_eq!(
            evidence_exposure::compare(
                &plan,
                &json!({"control": good.clone(), "candidate": good.clone()}),
            )
            .unwrap_err()
            .to_string(),
            "evidence is both required and stale"
        );
        let mut unknown_case = good.clone();
        unknown_case["calls"]
            .as_object_mut()
            .unwrap()
            .insert("other".to_owned(), json!([]));
        assert_eq!(
            evidence_exposure::compare(
                &self::plan(NEW, PHRASE),
                &json!({"control": unknown_case, "candidate": good}),
            )
            .unwrap_err()
            .to_string(),
            "case roster mismatch"
        );
    }
}
