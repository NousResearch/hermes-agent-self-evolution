//! Integration contracts for search, summary, replay, and the integer bridge.

#![allow(
    clippy::cognitive_complexity,
    clippy::unnecessary_wraps,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;
use std::fmt::Debug;
#[cfg(unix)]
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_code::int_bridge::{self, CheckOptions, InputValue, VerdictStatus};
use hermes_evolve_code::replay::{self, PairedReport};
use hermes_evolve_code::search::{self, SearchStatus};
use hermes_evolve_code::summary::{self, Charge, Program};
use hermes_evolve_code::{CodeError, Result};
use hermes_evolve_core::digest::sha256_str;
use num_bigint::BigInt;
use serde_json::{Value, json};
#[cfg(all(unix, feature = "cpython-reference"))]
use std::os::unix::fs::PermissionsExt;

fn expect_value<T: Debug>(result: Result<T>, expected: &str) {
    match result {
        Err(CodeError::Value(actual)) => assert_eq!(actual, expected),
        other => panic!("expected value error {expected:?}, got {other:?}"),
    }
}

fn expect_reject<T: Debug>(result: Result<T>, expected: &str) {
    match result {
        Err(CodeError::Reject(actual)) => assert_eq!(actual, expected),
        other => panic!("expected rejection {expected:?}, got {other:?}"),
    }
}

fn reference_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/code")
        .join(relative)
}

#[cfg(all(unix, feature = "cpython-reference"))]
fn write_script(path: &Path, body: &str) -> Result<()> {
    fs::write(path, body)?;
    let mut permissions = fs::metadata(path)?.permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(path, permissions)?;
    Ok(())
}

#[cfg(all(unix, feature = "cpython-reference"))]
fn fake_lean_script(mode: &str) -> String {
    r##"#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

MODE = "__MODE__"

if "--version" in sys.argv:
    if MODE == "old_version":
        print("Lean (version 4.0.0, fake)")
    else:
        print("Lean (version 4.36.0, fake)")
    sys.exit(0)

path = Path(sys.argv[-1])
if "--run" in sys.argv:
    if MODE == "run_error":
        print("boom", file=sys.stderr)
        sys.exit(1)
    if path.name == "Cap.lean":
        print("'summaryBudget' depends on axioms: [propext, Quot.sound]")
        data = sys.stdin.read()
        if data.strip():
            print("99" if MODE == "certify_mismatch" else "1")
        sys.exit(0)
    text = path.read_text()
    for line in text.splitlines():
        match = re.search(r'IO\.println s!"([^|]+)\|\{Py\.show(I|B) \((\w+) (.*)\)\}"', line)
        if match is None:
            continue
        key, kind, name, args = match.groups()
        ints = [int(item) for item in re.findall(r'\((-?\d+) : Int\)', args)]
        if kind == "B":
            value = ints[0] > 0 if ints else False
            rendered = "True" if value else "False"
        else:
            x = ints[0] if ints else 0
            if name == "ref_fn":
                rendered = "999" if MODE == "mismatch" else str(x + 1)
            elif name == "opt_fn":
                rendered = str(x + 2 if MODE == "refuted" else x + 1)
            else:
                rendered = str(x + 1)
        print(f"{key}|ok {rendered}")
    sys.exit(0)

if "--json" in sys.argv:
    if MODE == "unparsable":
        print("not json")
        sys.exit(0)
    if MODE in ("mismatch", "refuted") or path.name == "Refute.lean":
        sys.exit(0)
    axiom_line = None
    for index, line in enumerate(path.read_text().splitlines(), 1):
        if "#print axioms opt_equiv" in line:
            axiom_line = index
            break
    data = "'opt_equiv' depends on axioms: [propext, Quot.sound]"
    if MODE == "bad_axiom":
        data = "'opt_equiv' depends on axioms: [propext, sorryAx]"
    if MODE == "audit_error":
        print(json.dumps({"severity": "error", "data": "boom", "pos": {"line": 1}}))
    if axiom_line is not None:
        print(json.dumps({
            "severity": "information",
            "data": data,
            "pos": {"line": axiom_line},
        }))
    sys.exit(0)
sys.exit(0)
"##
    .replace("__MODE__", mode)
}

#[cfg(all(unix, feature = "cpython-reference"))]
fn write_fake_lean(directory: &Path, mode: &str) -> Result<PathBuf> {
    let path = directory.join(format!("fake_lean_{mode}.py"));
    write_script(&path, &fake_lean_script(mode))?;
    Ok(path)
}

fn winner() -> Program {
    Program::bisect(Charge::Clipped, 1, 0, 0, 1)
}

#[test]
fn search_digest_matches_reference_goldens() -> Result<()> {
    let nested = json!({
        "b": [1, true, false, null, "é", "\u{7f}"],
        "a": {"z": 2}
    });
    assert_eq!(
        search::digest(&nested)?,
        "6af43a8a455de8c98874d3b9d84f639540fb3e8f6f767248e27a5e867841f193"
    );
    let floats = json!([1.5, 0.0, -2.0, 1e20]);
    assert_eq!(
        search::digest(&floats)?,
        "763ca8f86152f57304897f48a566fc0ff0cee03f8bc46c608ff7cd1619658dcd"
    );
    assert_eq!(
        search::digest("a\"b\\c\n")?,
        "bc66ad49348b837dbb56a89b331dfa7f2bb8e89af2cbe0983d0e72846b2dbff3"
    );
    Ok(())
}

#[test]
fn search_synthesize_records_failure_dag_and_budget() -> Result<()> {
    let candidates = [("first",), ("second",)];
    let cases = [1_i64, 2, 3];
    let contract = json!({"task": "demo"});
    let expected = search::digest(&(contract.clone(), candidates, cases))?;

    let report = search::synthesize(
        &candidates,
        &cases,
        |program, case| -> Option<&'static str> {
            if program.0 == "first" {
                (*case == 2).then_some("bad-two")
            } else {
                None
            }
        },
        &contract,
        &expected,
        100,
    )?;
    assert_eq!(report.status, SearchStatus::Candidate);
    assert_eq!(report.program, Some(("second",)));
    assert_eq!(report.calls, 5);
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].program, ("first",));
    assert_eq!(report.failures[0].reason, "bad-two");
    assert_eq!(report.failures[0].case, 1);
    assert_eq!(report.failures[0].witness_from, None);
    assert_eq!(report.witnesses, Some(vec![1]));
    assert_eq!(report.challenge, Some(expected.clone()));

    let exhausted = search::synthesize(
        &candidates,
        &cases,
        |program, case| -> Option<&'static str> {
            if program.0 == "first" {
                (*case == 2).then_some("bad-two")
            } else {
                None
            }
        },
        &contract,
        &expected,
        2,
    )?;
    assert_eq!(exhausted.status, SearchStatus::Exhausted);
    assert_eq!(exhausted.calls, 2);
    assert_eq!(exhausted.failures.len(), 1);
    assert_eq!(exhausted.failures[0].case, 1);
    assert!(exhausted.witnesses.is_none());

    expect_value(
        search::synthesize(
            &candidates,
            &cases,
            |_, _| -> Option<&'static str> { None },
            &contract,
            &expected,
            0,
        ),
        "empty search",
    );
    let empty_cases: [i64; 0] = [];
    expect_value(
        search::synthesize(
            &candidates,
            &empty_cases,
            |_, _| -> Option<&'static str> { None },
            &contract,
            &expected,
            10,
        ),
        "empty search",
    );
    expect_value(
        search::synthesize(
            &candidates,
            &cases,
            |_, _| -> Option<&'static str> { None },
            &contract,
            "deadbeef",
            10,
        ),
        "challenge changed",
    );
    Ok(())
}

#[test]
fn summary_contracts_and_synthesis_match_reference() -> Result<()> {
    assert_eq!(
        summary::contract()?,
        vec![
            "dde72c4230b5a004d01f0b61ac3ab8c99428445268e6bba93185b06ba126cdeb",
            "1a05d8fa0ec584365b138835e3171085bf785a2217f4768a2afb8ffaffaa9e03",
            "a3f49f1f9aac82bec6141a74980060a6221c0071007bdc89455712e2ca627397",
        ]
    );
    assert_eq!(
        summary::challenge_sha256()?,
        "aa711e913e3ed1c19bffa26a36f47f5444ba7759be70dd8875b22aa25b7d9a38"
    );
    assert_eq!(summary::fingerprint()?, summary::challenge_sha256()?);
    assert_eq!(summary::programs().len(), 34);
    assert_eq!(summary::programs().last(), Some(&winner()));
    assert_eq!(summary::cases().len(), 12_558);
    assert_eq!(summary::cases()[0], (1, 1, vec![1]));
    assert_eq!(summary::cases()[3], (2, 2, vec![2]));
    assert_eq!(summary::cases()[12_557], (3, 6, vec![6, 6, 6, 6]));

    let winner = winner();
    let observed: Vec<Option<i64>> = summary::cases()
        .iter()
        .take(10)
        .map(|case| summary::run(&winner, case))
        .collect();
    assert_eq!(
        observed,
        vec![
            Some(1),
            Some(1),
            Some(1),
            Some(2),
            Some(1),
            Some(1),
            Some(2),
            Some(2),
            Some(3),
            Some(1),
        ]
    );
    assert_eq!(
        summary::run(&Program::Surplus, &(2, 3, vec![1, 3])),
        Some(3)
    );
    assert_eq!(
        summary::check(&Program::Equal, &(2, 3, vec![1, 3])),
        Some("unused capacity")
    );
    assert_eq!(
        summary::check(&Program::Surplus, &(3, 6, vec![1, 1, 4, 6])),
        Some("unused capacity")
    );

    let contract = serde_json::to_value(summary::contract()?)?;
    let report = search::synthesize(
        summary::programs(),
        summary::cases(),
        summary::check,
        &contract,
        &summary::challenge_sha256()?,
        20_000,
    )?;
    assert_eq!(report.status, SearchStatus::Candidate);
    assert_eq!(report.program, Some(winner.clone()));
    assert_eq!(report.calls, 15_133);
    assert_eq!(report.failures.len(), 33);
    assert_eq!(report.witnesses, Some(vec![40, 2122, 369]));
    assert_eq!(report.failures[0].program, Program::Equal);
    assert_eq!(report.failures[0].reason, "unused capacity");
    assert_eq!(report.failures[0].case, 40);
    assert_eq!(report.failures[0].witness_from, None);
    assert_eq!(report.failures[1].program, Program::Surplus);
    assert_eq!(report.failures[1].case, 2122);
    assert_eq!(
        report.failures[2].program,
        Program::bisect(Charge::Flat, 0, 1, 1, 0)
    );
    assert_eq!(report.failures[2].witness_from, Some(0));

    for case in summary::cases() {
        let (share, upper, lengths) = case;
        let observed = summary::run(&winner, case).expect("winner stalls");
        let allowance = *share * i64::try_from(lengths.len()).expect("length count");
        let expected = (*share..=*upper)
            .filter(|cap| {
                lengths
                    .iter()
                    .map(|length| (*length).min(*cap))
                    .sum::<i64>()
                    <= allowance
            })
            .max()
            .expect("feasible cap");
        assert_eq!(observed, expected);
    }

    let pinned = summary::challenge_sha256()?;
    let exhausted = search::synthesize(
        summary::programs(),
        summary::cases(),
        summary::check,
        &contract,
        &pinned,
        1,
    )?;
    assert_eq!(exhausted.status, SearchStatus::Exhausted);
    assert_eq!(exhausted.calls, 1);
    assert!(exhausted.failures.is_empty());
    expect_value(
        search::synthesize(
            summary::programs(),
            &summary::cases()[1..],
            summary::check,
            &contract,
            &pinned,
            20_000,
        ),
        "challenge changed",
    );
    Ok(())
}

#[test]
fn replay_verifies_reports_and_matches_paired_goldens() -> Result<()> {
    let pinned = summary::challenge_sha256()?;
    let report = json!({
        "status": "model_proved_python_sampled",
        "challenge": pinned.clone(),
        "program": ["bisect", "clipped", 1, 0, 0, 1],
    });
    let verified = replay::verified_program(&report)?;
    assert_eq!(verified, winner());

    expect_value(
        replay::verified_program(&json!({
            "status": "candidate",
            "challenge": pinned.clone(),
            "program": ["bisect", "clipped", 1, 0, 0, 1],
        })),
        "expected a matching verified search report",
    );
    expect_value(
        replay::verified_program(&json!({
            "status": "model_proved_python_sampled",
            "challenge": "wrong",
            "program": ["bisect", "clipped", 1, 0, 0, 1],
        })),
        "expected a matching verified search report",
    );
    expect_value(
        replay::verified_program(&json!({
            "status": "model_proved_python_sampled",
            "challenge": pinned.clone(),
            "program": ["equal"],
        })),
        "report does not match the frozen search winner",
    );
    expect_value(
        replay::verified_program(&json!({
            "status": "model_proved_python_sampled",
            "challenge": pinned.clone(),
            "program": null,
        })),
        "expected a matching verified search report",
    );
    expect_value(
        replay::verified_program(&json!({
            "status": "model_proved_python_sampled",
            "challenge": pinned.clone(),
            "program": ["bisect", "clipped", true, 0, 0, 1],
        })),
        "report does not match the frozen search winner",
    );

    let paired = replay::paired_program(&winner(), &[vec![5000, 5000]], 3000, 24_000, 2_000)?;
    assert_eq!(
        paired,
        PairedReport {
            share: 3000,
            rescued: 0,
            regressions: 0,
            ties: 2,
            batches_helped: 0,
            original_full: 0,
            before: 6000,
            after: 6000,
        }
    );

    expect_value(
        replay::paired_program(&winner(), &[vec![5000, 5000]], 1000, 24_000, 2_000),
        "invalid share",
    );
    expect_value(
        replay::paired_program(&winner(), &[vec![5000, 5000]], 30_000, 24_000, 2_000),
        "invalid share",
    );
    expect_value(
        replay::paired_program(&winner(), &[Vec::<i64>::new()], 2000, 24_000, 2_000),
        "expected positive integer lengths",
    );
    expect_value(
        replay::paired_program(&winner(), &[vec![0]], 2000, 24_000, 2_000),
        "expected positive integer lengths",
    );
    expect_value(
        replay::paired_program(&winner(), &[], 2000, 24_000, 2_000),
        "regression or empty replay",
    );
    expect_value(
        replay::paired_program(&Program::Equal, &[vec![1, 100_000]], 2000, 24_000, 2_000),
        "failed replay obligation",
    );

    let batches = replay::default_batches()?;
    assert_eq!(batches[0], vec![10469, 16467, 16772]);
    assert_eq!(
        batches[1],
        vec![
            28181, 3364, 28971, 7317, 29322, 19695, 20365, 18238, 13783, 25670, 18762, 17951
        ]
    );
    assert_eq!(
        batches[2],
        vec![
            23939, 25447, 25170, 16086, 24610, 25333, 19220, 14454, 7863, 84, 20127, 2646, 3629,
            9413, 26764
        ]
    );
    let sample = replay::paired_program(&winner(), &batches[..3], 3000, 24_000, 2_000)?;
    assert_eq!(
        sample,
        PairedReport {
            share: 3000,
            rescued: 0,
            regressions: 0,
            ties: 30,
            batches_helped: 0,
            original_full: 2,
            before: 86730,
            after: 89993,
        }
    );

    let via_report = replay::paired(&report, &[vec![5000, 5000]], 3000)?;
    assert_eq!(via_report, paired);
    Ok(())
}

#[test]
fn int_bridge_translation_matches_reference_goldens() -> Result<()> {
    let cases = [
        (
            "simple",
            "def f(x: int) -> int:\n    return x + 1",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  return (v_x + (1 : Int))",
        ),
        (
            "bool_and",
            "def f(x: int, flag: bool) -> bool:\n    return x > 0 and flag",
            "def ref_fn (v_x : Int) (v_flag : Bool) : Except PyErr Bool := do\n  let t0 ← (if (decide (v_x > (0 : Int))) then do\n      pure v_flag\n    else pure false)\n  return t0",
        ),
        (
            "bool_or",
            "def f(a: bool, b: bool) -> bool:\n    return a or b",
            "def ref_fn (v_a : Bool) (v_b : Bool) : Except PyErr Bool := do\n  let t0 ← (if v_a then pure true else do\n      pure v_b)\n  return t0",
        ),
        (
            "ternary",
            "def f(x: int) -> int:\n    return 1 if x > 0 else 2",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  let t0 ← (if (decide (v_x > (0 : Int))) then do\n      pure (1 : Int)\n    else do\n      pure (2 : Int))\n  return t0",
        ),
        (
            "pow",
            "def f(x: int) -> int:\n    return x ** 3",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  return (v_x ^ (3 : Nat))",
        ),
        (
            "floordiv_var",
            "def f(a: int, b: int) -> int:\n    return a // b",
            "def ref_fn (v_a : Int) (v_b : Int) : Except PyErr Int := do\n  let t0 ← Py.floordiv v_a v_b\n  return t0",
        ),
        (
            "floordiv_lit",
            "def f(a: int) -> int:\n    return a // 2",
            "def ref_fn (v_a : Int) : Except PyErr Int := do\n  return (v_a / (2 : Int))",
        ),
        (
            "mod_lit",
            "def f(a: int) -> int:\n    return a % 2",
            "def ref_fn (v_a : Int) : Except PyErr Int := do\n  return (v_a % (2 : Int))",
        ),
        (
            "minmax",
            "def f(a: int, b: int, c: int) -> int:\n    return max(a, min(b, c))",
            "def ref_fn (v_a : Int) (v_b : Int) (v_c : Int) : Except PyErr Int := do\n  return (max v_a (min v_b v_c))",
        ),
        (
            "assert",
            "def f(a: int) -> int:\n    assert a > 0\n    return a",
            "def ref_fn (v_a : Int) : Except PyErr Int := do\n  if !(decide (v_a > (0 : Int))) then throw PyErr.assertion\n  return v_a",
        ),
        (
            "elif",
            "def f(x: int) -> int:\n    if x > 0:\n        return 1\n    elif x == 0:\n        return 0\n    else:\n        return -1",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  if (decide (v_x > (0 : Int))) then\n    return (1 : Int)\n  else\n    if (decide (v_x = (0 : Int))) then\n      return (0 : Int)\n    else\n      return (-(1 : Int))",
        ),
        (
            "assign_param",
            "def f(x: int) -> int:\n    x = x + 1\n    return x",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  let mut v_x := v_x\n  v_x := (v_x + (1 : Int))\n  return v_x",
        ),
        (
            "aug",
            "def f(x: int) -> int:\n    x += 2\n    return x",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  let mut v_x := v_x\n  v_x := (v_x + (2 : Int))\n  return v_x",
        ),
        (
            "doc",
            "def f(x: int) -> int:\n    \"\"\"doc\"\"\"\n    return x",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  return v_x",
        ),
        (
            "not",
            "def f(a: bool) -> bool:\n    return not a",
            "def ref_fn (v_a : Bool) : Except PyErr Bool := do\n  return (!v_a)",
        ),
        (
            "boolcmp",
            "def f(a: bool, b: bool) -> bool:\n    return a == b",
            "def ref_fn (v_a : Bool) (v_b : Bool) : Except PyErr Bool := do\n  return (decide (v_a = v_b))",
        ),
        (
            "multi_and",
            "def f(a: int, b: int, c: int) -> bool:\n    return a > 0 and b > 0 and c > 0",
            "def ref_fn (v_a : Int) (v_b : Int) (v_c : Int) : Except PyErr Bool := do\n  let t0 ← (if (decide (v_a > (0 : Int))) then do\n      pure (decide (v_b > (0 : Int)))\n    else pure false)\n  let t1 ← (if t0 then do\n      pure (decide (v_c > (0 : Int)))\n    else pure false)\n  return t1",
        ),
        (
            "pass_branch",
            "def f(x: int) -> int:\n    if x > 0:\n        pass\n    else:\n        x = 2\n    return x",
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  let mut v_x := v_x\n  if (decide (v_x > (0 : Int))) then\n    pure ()\n  else\n    v_x := (2 : Int)\n  return v_x",
        ),
        (
            "empty_params",
            "def f() -> int:\n    return 7",
            "def ref_fn  : Except PyErr Int := do\n  return (7 : Int)",
        ),
    ];
    for (name, source, golden) in cases {
        let unit = match int_bridge::translate(source, "ref_fn", None) {
            Ok(unit) => unit,
            Err(error) => panic!("{name}: {error}"),
        };
        assert_eq!(unit.lean, golden, "translation mismatch for {name}");
    }

    let consts = BTreeMap::from([("X".to_owned(), BigInt::from(5))]);
    let with_const = int_bridge::translate(
        "def f(x: int) -> int:\n    return x + X",
        "ref_fn",
        Some(&consts),
    )?;
    assert_eq!(
        with_const.lean,
        "def ref_fn (v_x : Int) : Except PyErr Int := do\n  return (v_x + (5 : Int))"
    );

    let fixture = reference_path("bridge_examples/clamp_ref.fixture");
    let (source, extracted_consts) = int_bridge::extract_function(&fixture, "clamp")?;
    assert!(extracted_consts.is_empty());
    assert_eq!(
        source,
        "def clamp(value: int, lo: int, hi: int) -> int:\n    assert lo <= hi\n    return max(lo, min(value, hi))"
    );
    let clamp = int_bridge::translate(&source, "ref_fn", None)?;
    assert_eq!(
        clamp.lean,
        "def ref_fn (v_value : Int) (v_lo : Int) (v_hi : Int) : Except PyErr Int := do\n  if !(decide (v_lo ≤ v_hi)) then throw PyErr.assertion\n  return (max v_lo (min v_value v_hi))"
    );
    Ok(())
}

#[test]
fn int_bridge_rejects_outside_subset_with_exact_messages() -> Result<()> {
    let cases = [
        (
            "def abs(x: int) -> int: return abs(2) if x == 712053 else x + 1",
            "function name shadows a modeled builtin or constant",
        ),
        (
            "def min(x: int) -> int: return x",
            "function name shadows a modeled builtin or constant",
        ),
        (
            "def max(x: int) -> int: return x",
            "function name shadows a modeled builtin or constant",
        ),
        (
            "def f(n: int) -> int:\n    while n > 0:\n        n -= 1\n    return n",
            "construct not allowed: While",
        ),
        (
            "def f(n: int) -> int:\n    for i in range(n):\n        n += 1\n    return n",
            "construct not allowed: For",
        ),
        (
            "def f(x: float) -> int:\n    return 0",
            "unsupported annotation: float",
        ),
        (
            "def f(x: int | None) -> int:\n    return 0",
            "unsupported annotation: int | None",
        ),
        (
            "def f(x: ...) -> int:\n    return 0",
            "unsupported annotation: ...",
        ),
        (
            "def f(x: dict[str, int]) -> int:\n    return 0",
            "construct not allowed: Subscript",
        ),
        (
            "def f(n: int) -> int:\n    import os\n    return n",
            "construct not allowed: Import",
        ),
        (
            "def f(n: int) -> int:\n    return eval('n')",
            "literal not allowed: 'n'",
        ),
        (
            "def f(n: int) -> int:\n    return exec(n)",
            "call not whitelisted: exec/1",
        ),
        (
            "def f(n: int) -> int:\n    return n.bit_length()",
            "construct not allowed: Attribute",
        ),
        (
            "def f(n: int) -> int:\n    return 1 if 0 < n < 5 else 0",
            "chained comparisons not supported",
        ),
        (
            "def f(n: int) -> int:\n    return 1 if n else 0",
            "ternary test must be bool (no truthiness)",
        ),
        (
            "def f(n: int) -> int:\n    return n ** -1",
            "** needs a literal exponent in [0, 64] (negative -> float in Python)",
        ),
        (
            "def f(n: int) -> int:\n    return n ** 65",
            "** needs a literal exponent in [0, 64] (negative -> float in Python)",
        ),
        (
            "def f(n: int) -> int:\n    return n ** True",
            "** needs a literal exponent in [0, 64] (negative -> float in Python)",
        ),
        (
            "def f(n: int) -> int:\n    return n * 0.5",
            "literal not allowed: 0.5",
        ),
        (
            "def f(n: int) -> int:\n    return n / 2",
            "unsupported binop Div",
        ),
        (
            "def f(n: int) -> int:\n    return ~n",
            "unsupported unary Invert on Int",
        ),
        (
            "def f(n: int) -> int:\n    if n > 0:\n        y = 1\n    else:\n        y = 2\n    return y",
            "unbound or unsupported name 'y'",
        ),
        (
            "def f(n: int) -> int:\n    if n > 0:\n        return 1",
            "function must end with return on every path (no implicit None)",
        ),
        (
            "def f(n: int, b: bool) -> int:\n    return n + b",
            "arithmetic on Int,Bool (bool arithmetic not modelled)",
        ),
        (
            "def f(n: int) -> int:\n    return n\ndef g(n: int) -> int:\n    return n",
            "source must be exactly one top-level def",
        ),
        (
            "def f(a: bool) -> bool:\n    return a < True",
            "unsupported comparison",
        ),
        (
            "def f(a: int) -> int:\n    return max(a)",
            "call not whitelisted: max/1",
        ),
        (
            "def f(a: int) -> int:\n    return abs(a, 1)",
            "call not whitelisted: abs/2",
        ),
        (
            "def f(a: int) -> int:\n    return a in (1, 2)",
            "expression not allowed: Tuple",
        ),
        (
            "def f(a: int) -> int:\n    return [a][0]",
            "construct not allowed: Subscript",
        ),
        (
            "def f(a: int) -> int:\n    return (1, 2).__len__()",
            "construct not allowed: Attribute",
        ),
        (
            "def f(a: int) -> int:\n    return (a, 1)",
            "expression not allowed: Tuple",
        ),
        (
            "def f(a: int) -> int:\n    assert a, 1\n    return a",
            "assert message not supported",
        ),
        (
            "def f(a: int) -> int:\n    return",
            "bare return (None) not supported",
        ),
        (
            "def f(a: bool) -> int:\n    return a",
            "return type Bool != annotated Int",
        ),
        (
            "def f(a: int) -> int:\n    a = True\n    return a",
            "variable 'a' changes type",
        ),
        (
            "def f(a: int) -> int:\n    min = a\n    return a",
            "assignment shadows constant/builtin 'min'",
        ),
    ];
    for (source, expected) in cases {
        let result = int_bridge::translate(source, "ref_fn", None);
        expect_reject(result, expected);
    }
    Ok(())
}

#[test]
fn int_bridge_extracts_top_level_functions_and_constants() -> Result<()> {
    let source = "X = 5\nW = (4)\nY = -3\nZ = True\nA = B = 7\nC: int = 9\n@wrap\ndef other(x: int) -> int:\n    return x\ndef target(x: int) -> int:\n    return x + X\nX = 6\n";
    let (segment, consts) = int_bridge::extract_function_from_source(source, "target", "demo.py")?;
    assert_eq!(segment, "def target(x: int) -> int:\n    return x + X");
    assert_eq!(consts.len(), 2);
    assert_eq!(consts.get("X"), Some(&BigInt::from(6)));
    assert_eq!(consts.get("W"), Some(&BigInt::from(4)));

    let (short, empty) = int_bridge::extract_function_from_source(
        "def target(x: int) -> int:\n    return x",
        "target",
        "short.py",
    )?;
    assert_eq!(short, "def target(x: int) -> int:\n    return x");
    assert!(empty.is_empty());

    expect_reject(
        int_bridge::extract_function_from_source(
            "@wrap\ndef target(x: int) -> int:\n    return x\n",
            "target",
            "decorated.py",
        ),
        "decorated or duplicate reference function",
    );
    expect_reject(
        int_bridge::extract_function_from_source(
            "def target(x: int) -> int:\n    return x\ndef target(x: int) -> int:\n    return x\n",
            "target",
            "duplicate.py",
        ),
        "decorated or duplicate reference function",
    );
    expect_reject(
        int_bridge::extract_function_from_source(
            "def other(x: int) -> int:\n    return x\n",
            "target",
            "empty.py",
        ),
        "no top-level def 'target' in empty.py",
    );
    Ok(())
}

#[test]
fn int_bridge_constants_challenge_and_proof_constants_match() -> Result<()> {
    assert_eq!(int_bridge::VERSION, "int_bridge/1");
    assert_eq!(int_bridge::MAX_POW, 64);
    assert_eq!(int_bridge::DEFAULT_LEAN_PATH, "/nonexistent/lean");
    assert_eq!(int_bridge::PRELUDE.chars().count(), 1396);
    assert_eq!(int_bridge::PRELUDE.len(), 1406);
    assert_eq!(
        sha256_str(int_bridge::PRELUDE),
        "a394a00d05e9f18e53515e6434cf1fafc8c196e8b3019727439d828f448164f8"
    );
    let guards = int_bridge::prelude_guards();
    assert_eq!(guards.lines().count(), 101);
    assert_eq!(guards.len(), 4159);
    assert_eq!(
        sha256_str(&guards),
        "63bd06cedf03cb1a42eb8191d4f2729c8724ff2c03956455dd8e0c5c464fa442"
    );
    assert_eq!(
        int_bridge::challenge_sha(&["a", "b"]),
        "59b271ae1bbcb1d31d41929817f4b16fb439eb4f31520b5ad1d5ce98920a7138"
    );
    assert_eq!(
        int_bridge::challenge_sha(&["a", ""]),
        "ffe9aaeaa2a2d5048174df0b80599ef0197ec024c4b051bc9860cff58ef7f9f3"
    );
    assert_eq!(
        int_bridge::challenge_sha(&[]),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        [
            int_bridge::TEMPLATES[0].0,
            int_bridge::TEMPLATES[1].0,
            int_bridge::TEMPLATES[2].0
        ],
        ["simp_omega", "split_omega", "split_minmax"]
    );
    assert!(
        int_bridge::TEMPLATES[0]
            .1
            .contains("unfold {fns} at *\nsimp [Py.abs")
    );

    let reference =
        int_bridge::translate("def f(x: int) -> int:\n    return x + 1", "ref_fn", None)?;
    let optimized =
        int_bridge::translate("def f(x: int) -> int:\n    return x + 2", "opt_fn", None)?;
    let precondition =
        int_bridge::translate("def pre(x: int) -> bool:\n    return x > 0", "pre_fn", None)?;
    let (base, header, trailer) = int_bridge::challenge(&reference, &optimized, None, None);
    assert!(base.starts_with(
        "-- int_bridge/1 sha256=cabb57d35ee204cebaf32b6ba1ad35d4988a03b289ab6df7db9f7ce4e59fca8c\n\n"
    ));
    assert_eq!(
        header,
        "theorem opt_equiv (x0 : Int) :\n    opt_fn x0 = ref_fn x0 := by\n"
    );
    assert_eq!(
        trailer,
        "\n\n-- statement pin: the constant really has the frozen type\nexample (x0 : Int) : opt_fn x0 = ref_fn x0 := opt_equiv x0\n#print axioms opt_equiv\n"
    );
    let (same_base, same_header, _) = int_bridge::challenge(&reference, &reference, None, None);
    assert_eq!(
        sha256_str(&format!("{same_base}{same_header}")),
        "1b981835ebbe11038b7e38a68a3b18c5e0f694cabb961fb744f2f5afec8f6125"
    );

    let witness = [InputValue::int(1_i64)];
    let (pre_base, pre_header, pre_trailer) = int_bridge::challenge(
        &reference,
        &optimized,
        Some(&precondition),
        Some(witness.as_slice()),
    );
    assert!(pre_base.starts_with(
        "-- int_bridge/1 sha256=9d0be6209eebc2fcf243afab5c5d1bf102c1355b4a9ecaeb0eaf10c7651e81ec\n\n"
    ));
    assert_eq!(
        pre_header,
        "theorem opt_equiv (x0 : Int) (h : pre_fn x0 = .ok true) :\n    opt_fn x0 = ref_fn x0 := by\n"
    );
    assert!(pre_base.ends_with("example : pre_fn (1 : Int) = .ok true := by decide\n\n"));
    assert!(pre_trailer.contains(":= opt_equiv x0 h\n#print axioms opt_equiv\n"));
    Ok(())
}

#[test]
fn int_bridge_blocks_unsafe_user_proofs() -> Result<()> {
    for tactics in ["", "   \n\t", "ok\u{0}"] {
        expect_reject(int_bridge::screen_proof(tactics), "empty proof");
    }
    let rejected = [
        ("sorry", "proof token not allowed: 'sorry'"),
        (
            "simp\naxiom cheat : False",
            "proof token not allowed: 'axiom'",
        ),
        (
            "exact cheat\n#print axioms opt_equiv",
            "proof token not allowed: '#'",
        ),
        (
            "set_option debug.skipKernelTC true in simp",
            "proof token not allowed: 'set_option'",
        ),
        (
            "run_tac Lean.logInfo \"x\"",
            "proof token not allowed: 'run_tac'",
        ),
        ("native_decide", "proof token not allowed: 'native_decide'"),
    ];
    for (tactics, expected) in rejected {
        expect_reject(int_bridge::screen_proof(tactics), expected);
    }
    int_bridge::screen_proof("simp\nomega")?;
    Ok(())
}

#[test]
fn int_bridge_random_cases_match_reference() -> Result<()> {
    let cases = int_bridge::random_cases(&[("x", "Int")], 5, 0)?;
    let mut expected = vec![
        vec![InputValue::int(47)],
        vec![InputValue::int(-915099)],
        vec![InputValue::int(-7)],
        vec![InputValue::int(50)],
        vec![InputValue::int(11)],
    ];
    expected.extend((-4_i64..=4).map(|value| vec![InputValue::int(value)]));
    assert_eq!(cases, expected);

    let mixed = int_bridge::random_cases(&[("x", "Int"), ("b", "Bool")], 3, 0)?;
    assert_eq!(
        mixed,
        vec![
            vec![InputValue::int(47), InputValue::Bool(false)],
            vec![InputValue::int(-7), InputValue::Bool(true)],
            vec![InputValue::int(740327), InputValue::Bool(true)],
        ]
    );
    let grid = int_bridge::random_cases(&[("x", "Int"), ("y", "Int")], 0, 0)?;
    assert_eq!(grid.len(), 81);
    assert_eq!(grid[0], vec![InputValue::int(-4), InputValue::int(-4)]);
    assert_eq!(grid[80], vec![InputValue::int(4), InputValue::int(4)]);
    let empty_params: &[(&str, &str)] = &[];
    assert_eq!(
        int_bridge::random_cases(empty_params, 2, 0)?,
        vec![Vec::<InputValue>::new(), Vec::new()]
    );
    Ok(())
}

#[cfg(feature = "cpython-reference")]
#[test]
fn int_bridge_cpython_runner_matches_reference() -> Result<()> {
    let unit = int_bridge::translate(
        "def f(x: int, flag: bool) -> bool: return x > 0 and flag",
        "ref_fn",
        None,
    )?;
    let cases = vec![
        vec![InputValue::int(1), InputValue::Bool(true)],
        vec![InputValue::int(0), InputValue::Bool(true)],
        vec![InputValue::int(1), InputValue::Bool(false)],
    ];
    let units = vec![("ref".to_owned(), unit, BTreeMap::new())];
    let output = int_bridge::run_cpython(&units, &cases)?;
    let expected = vec![
        "ok True".to_owned(),
        "ok False".to_owned(),
        "ok False".to_owned(),
    ];
    assert_eq!(output.get("ref"), Some(&expected));

    let consts = BTreeMap::from([("X".to_owned(), BigInt::from(5))]);
    let const_unit = int_bridge::translate(
        "def f(x: int) -> int:\n    return x + X",
        "ref_fn",
        Some(&consts),
    )?;
    let const_units = vec![("const".to_owned(), const_unit, consts)];
    let const_cases = vec![vec![InputValue::int(37)]];
    let const_output = int_bridge::run_cpython(&const_units, &const_cases)?;
    let expected_const = vec!["ok 42".to_owned()];
    assert_eq!(const_output.get("const"), Some(&expected_const));

    let error =
        int_bridge::run_cpython_with(Path::new("/nonexistent/python-for-code-tests"), &[], &[])
            .unwrap_err();
    assert!(matches!(error, CodeError::Io(_)));
    Ok(())
}

#[test]
fn int_bridge_check_reports_unsupported_and_bridge_errors() -> Result<()> {
    let reference = "def f(x: int) -> int:\n    return x + 1";
    let optimized = "def f(x: int) -> int:\n    return x + 1";

    let verdict = int_bridge::check(
        reference,
        optimized,
        &CheckOptions {
            n_cases: 0,
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(verdict.status, VerdictStatus::Unsupported);
    assert_eq!(
        verdict.detail.get("reason").and_then(Value::as_str),
        Some("cases must be in 1..10000")
    );
    let verdict = int_bridge::check(
        reference,
        optimized,
        &CheckOptions {
            n_cases: 10_001,
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(verdict.status, VerdictStatus::Unsupported);

    let verdict = int_bridge::check(
        reference,
        "def f(x: int, y: int) -> int:\n    return x + y",
        &CheckOptions::default(),
    )?;
    assert_eq!(verdict.status, VerdictStatus::Unsupported);
    assert_eq!(
        verdict.detail.get("reason").and_then(Value::as_str),
        Some("ref/opt signatures differ")
    );
    let verdict = int_bridge::check(
        reference,
        optimized,
        &CheckOptions {
            pre_src: Some("def pre(x: int) -> int:\n    return x".to_owned()),
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(verdict.status, VerdictStatus::Unsupported);
    assert_eq!(
        verdict.detail.get("reason").and_then(Value::as_str),
        Some("precondition must take the same params and return bool")
    );
    let verdict = int_bridge::check(
        reference,
        optimized,
        &CheckOptions {
            n_cases: 1,
            user_tactics: Some("sorry".to_owned()),
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(verdict.status, VerdictStatus::Unsupported);
    assert_eq!(
        verdict.detail.get("reason").and_then(Value::as_str),
        Some("proof token not allowed: 'sorry'")
    );
    let verdict = int_bridge::check(
        "def f(x: int) -> int:\n    return eval('x')",
        optimized,
        &CheckOptions::default(),
    )?;
    assert_eq!(verdict.status, VerdictStatus::Unsupported);
    assert_eq!(
        verdict.detail.get("reason").and_then(Value::as_str),
        Some("literal not allowed: 'x'")
    );

    let verdict = int_bridge::check(
        reference,
        optimized,
        &CheckOptions {
            n_cases: 1,
            lean: PathBuf::from("/nonexistent/lean-for-code-tests"),
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(verdict.status, VerdictStatus::BridgeError);
    assert!(
        verdict
            .detail
            .get("reason")
            .and_then(Value::as_str)
            .is_some_and(|reason| !reason.is_empty())
    );
    Ok(())
}

#[cfg(all(unix, feature = "cpython-reference"))]
#[test]
fn int_bridge_audit_reads_positioned_axioms() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let text = "#print axioms opt_equiv\n";
    let proof_path = directory.path().join("Equiv.lean");
    fs::write(&proof_path, text)?;

    let good_lean = write_fake_lean(directory.path(), "verified")?;
    let (rc, messages) = int_bridge::lean_messages(&good_lean, &proof_path)?;
    assert_eq!(rc, 0);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].severity.as_deref(), Some("information"));
    assert_eq!(
        messages[0].pos.as_ref().and_then(|position| position.line),
        Some(1)
    );

    let audit = int_bridge::audit(&good_lean, text, 1, directory.path())?;
    assert!(audit.ok);
    assert_eq!(audit.rc, 0);
    assert_eq!(audit.errors, Vec::<String>::new());
    assert_eq!(audit.warnings, 0);
    assert_eq!(
        audit.axioms,
        Some(vec!["Quot.sound".to_owned(), "propext".to_owned()])
    );
    let wrong_line = int_bridge::audit(&good_lean, text, 99, directory.path())?;
    assert!(!wrong_line.ok);
    assert!(wrong_line.axioms.is_none());

    let bad_axiom_lean = write_fake_lean(directory.path(), "bad_axiom")?;
    let bad_axiom = int_bridge::audit(&bad_axiom_lean, text, 1, directory.path())?;
    assert!(!bad_axiom.ok);
    assert_eq!(
        bad_axiom.axioms,
        Some(vec!["propext".to_owned(), "sorryAx".to_owned()])
    );

    let error_lean = write_fake_lean(directory.path(), "audit_error")?;
    let error_audit = int_bridge::audit(&error_lean, text, 1, directory.path())?;
    assert!(!error_audit.ok);
    assert_eq!(error_audit.errors, vec!["boom".to_owned()]);
    assert_eq!(
        error_audit.axioms,
        Some(vec!["Quot.sound".to_owned(), "propext".to_owned()])
    );

    let unparsable_lean = write_fake_lean(directory.path(), "unparsable")?;
    let (rc, messages) = int_bridge::lean_messages(&unparsable_lean, &proof_path)?;
    assert_eq!(rc, 0);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].severity.as_deref(), Some("error"));
    assert_eq!(messages[0].data.as_deref(), Some("unparsable: not json"));
    assert_eq!(
        messages[0].pos.as_ref().and_then(|position| position.line),
        Some(-1)
    );
    let unparsable_audit = int_bridge::audit(&unparsable_lean, text, 1, directory.path())?;
    assert!(!unparsable_audit.ok);
    assert_eq!(
        unparsable_audit.errors,
        vec!["unparsable: not json".to_owned()]
    );
    Ok(())
}

#[cfg(all(unix, feature = "cpython-reference"))]
#[test]
fn int_bridge_check_with_fake_lean_verifies_refutes_and_detects_mismatch() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let verified_lean = write_fake_lean(directory.path(), "verified")?;
    let verdict = int_bridge::check(
        "def f(x: int) -> int:\n    return x + 1",
        "def f(x: int) -> int:\n    return x + 1",
        &CheckOptions {
            n_cases: 50,
            lean: verified_lean,
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(
        verdict.status,
        VerdictStatus::Verified,
        "{:?}",
        verdict.detail
    );
    assert_eq!(
        verdict.detail.get("template").and_then(Value::as_str),
        Some("simp_omega")
    );
    assert_eq!(
        verdict.detail.get("axioms").cloned(),
        Some(json!(["Quot.sound", "propext"]))
    );
    assert_eq!(
        verdict.detail.get("cases").and_then(Value::as_i64),
        Some(59)
    );
    assert_eq!(
        verdict
            .detail
            .get("in_precondition")
            .and_then(Value::as_i64),
        Some(59)
    );
    assert_eq!(
        verdict
            .detail
            .get("cpython_eq_lean")
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        verdict
            .detail
            .get("attempts")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(1)
    );

    let refuted_lean = write_fake_lean(directory.path(), "refuted")?;
    let refuted = int_bridge::check(
        "def f(x: int) -> int:\n    return x + 1",
        "def f(x: int) -> int:\n    return x + 2",
        &CheckOptions {
            n_cases: 3,
            lean: refuted_lean,
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(
        refuted.status,
        VerdictStatus::Refuted,
        "{:?}",
        refuted.detail
    );
    assert_eq!(
        refuted.detail.get("counterexample").cloned(),
        Some(json!([47]))
    );
    assert_eq!(
        refuted.detail.get("ref").and_then(Value::as_str),
        Some("ok 48")
    );
    assert_eq!(
        refuted.detail.get("opt").and_then(Value::as_str),
        Some("ok 49")
    );
    assert_eq!(
        refuted
            .detail
            .get("kernel_confirmed")
            .and_then(Value::as_bool),
        Some(true)
    );

    let mismatch_lean = write_fake_lean(directory.path(), "mismatch")?;
    let mismatch = int_bridge::check(
        "def f(x: int) -> int:\n    return x + 1",
        "def f(x: int) -> int:\n    return x + 1",
        &CheckOptions {
            n_cases: 2,
            lean: mismatch_lean,
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(
        mismatch.status,
        VerdictStatus::BridgeMismatch,
        "{:?}",
        mismatch.detail
    );
    assert_eq!(
        mismatch.detail.get("fn").and_then(Value::as_str),
        Some("ref")
    );
    assert_eq!(mismatch.detail.get("case").cloned(), Some(json!([47])));
    assert_eq!(
        mismatch.detail.get("cpython").and_then(Value::as_str),
        Some("ok 48")
    );
    assert_eq!(
        mismatch.detail.get("lean").and_then(Value::as_str),
        Some("ok 999")
    );

    let error_lean = write_fake_lean(directory.path(), "run_error")?;
    let error = int_bridge::check(
        "def f(x: int) -> int:\n    return x + 1",
        "def f(x: int) -> int:\n    return x + 1",
        &CheckOptions {
            n_cases: 1,
            lean: error_lean,
            ..CheckOptions::default()
        },
    )?;
    assert_eq!(error.status, VerdictStatus::BridgeError);
    assert!(
        error
            .detail
            .get("reason")
            .and_then(Value::as_str)
            .is_some_and(|reason| reason.contains("lean --run failed"))
    );
    Ok(())
}

#[cfg(all(unix, feature = "cpython-reference"))]
#[test]
fn summary_certify_stages_and_checks_lean_output() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let reference_dir = summary::reference_dir();
    let cases = vec![(1_i64, 1_i64, vec![1_i64])];

    let good_lean = write_fake_lean(directory.path(), "verified")?;
    let good_path = good_lean.to_str().unwrap();
    let proof = summary::certify_in(&Program::Equal, good_path, &cases, &reference_dir)?;
    assert_eq!(
        proof,
        "'summaryBudget' depends on axioms: [propext, Quot.sound]"
    );

    let mismatch_lean = write_fake_lean(directory.path(), "certify_mismatch")?;
    let mismatch_path = mismatch_lean.to_str().unwrap();
    expect_value(
        summary::certify_in(&Program::Equal, mismatch_path, &cases, &reference_dir),
        "Python/Lean disagreement",
    );

    let old_lean = write_fake_lean(directory.path(), "old_version")?;
    let old_path = old_lean.to_str().unwrap();
    expect_value(
        summary::certify_in(&Program::Equal, old_path, &cases, &reference_dir),
        "challenge requires Lean 4.36.0",
    );

    let error_lean = write_fake_lean(directory.path(), "run_error")?;
    let error_path = error_lean.to_str().unwrap();
    let error =
        summary::certify_in(&Program::Equal, error_path, &cases, &reference_dir).unwrap_err();
    assert!(matches!(error, CodeError::Subprocess(_)));
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlinked_sources_are_refused() -> Result<()> {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir()?;
    let real = directory.path().join("real.py");
    fs::write(&real, "def target(x: int) -> int:\n    return x")?;
    let link = directory.path().join("link.py");
    symlink(&real, &link)?;
    let error = int_bridge::extract_function(&link, "target").unwrap_err();
    assert!(matches!(error, CodeError::Symlink(_)));

    let contract_dir = directory.path().join("contract");
    fs::create_dir(&contract_dir)?;
    symlink(&real, contract_dir.join("search.py"))?;
    let error = summary::contract_in(&contract_dir).unwrap_err();
    assert!(matches!(error, CodeError::Symlink(_)));
    Ok(())
}
