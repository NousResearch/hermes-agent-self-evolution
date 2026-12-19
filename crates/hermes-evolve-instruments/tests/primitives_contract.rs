//! Direct integration contracts for the shared crate-private instrument primitives.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::cmp::Ordering;
use std::collections::BTreeSet;

use hermes_evolve_instruments::error::{self, InstrumentsError, Result};
use hermes_evolve_python_src::lexer::{self, BlockKind};
use serde_json::{Map, Number, Value, json};

#[path = "../src/bits.rs"]
mod bits;
#[path = "../src/evidence.rs"]
mod evidence;
#[path = "../src/pyjson.rs"]
mod pyjson;
#[path = "../src/pysource.rs"]
mod pysource;
#[path = "../src/rational.rs"]
mod rational;
#[path = "../src/value.rs"]
mod value;

use bits::BitSet;
use pyjson::PyJson;
use rational::Ratio;

fn assert_value_error<T>(result: Result<T>, expected: &str) {
    match result {
        Err(InstrumentsError::Value(message)) => assert_eq!(message, expected),
        Err(error) => panic!("unexpected error kind: {error}"),
        Ok(_) => panic!("expected validation error: {expected}"),
    }
}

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

fn valid_report() -> Value {
    json!({
        "source_unchanged": true,
        "source_sha256": hex64('a'),
        "nodes": {
            "a-pass": [["call", "passed"]],
            "b-fail": [["call", "failed"]],
            "c-uncovered-fail": [["call", "failed"]],
            "d-skip": [["setup", "skipped"]]
        },
        "covered": ["a-pass", "b-fail", "d-skip"],
        "failed": ["b-fail"],
        "exit": 1,
        "failure_sites": {
            "b-fail": hex64('b'),
            "c-uncovered-fail": hex64('c')
        }
    })
}

fn source_fingerprint(source: &str, strip_leading_docstring: bool) -> String {
    let tokens = lexer::scan(source);
    let blocks = lexer::scan_blocks(source);
    let Some(index) = blocks
        .iter()
        .position(|block| block.kind == BlockKind::Function)
    else {
        panic!("fixture must contain a function");
    };
    pysource::function_fingerprint(source, &tokens, &blocks[index], strip_leading_docstring)
}

#[test]
fn bitset_crosses_word_boundaries_and_preserves_difference_width() {
    let empty = BitSet::new(0);
    assert!(empty.is_empty());
    assert_eq!(empty.count_ones(), 0);
    assert_eq!(BitSet::full(0), empty);

    let mut boundary = BitSet::new(65);
    boundary.set(0);
    boundary.set(64);
    boundary.set(65);
    boundary.set(128);
    assert_eq!(boundary.count_ones(), 2);
    assert!(!boundary.is_empty());
    assert_eq!(BitSet::full(65).count_ones(), 65);

    let mut union = BitSet::new(1);
    union.set(0);
    union.union_assign(&BitSet::full(65));
    assert_eq!(union, BitSet::full(65));

    let mut only_zero = BitSet::new(1);
    only_zero.set(0);
    assert_eq!(union.intersection(&only_zero).count_ones(), 1);

    let difference = union.and_not(&BitSet::full(64));
    let mut expected = BitSet::new(65);
    expected.set(64);
    assert_eq!(difference, expected);
    assert_eq!(difference.count_ones(), 1);
    assert_eq!(union.and_not(&BitSet::new(0)), union);
}

#[test]
fn value_accessors_enforce_json_types_and_python_whitespace() -> Result<()> {
    assert!(value::is_py_whitespace('\u{001c}'));
    assert!(value::is_py_whitespace('\u{001f}'));
    assert!(!value::has_content(" \n\u{001c}\u{001f}"));
    assert!(value::has_content(" \u{001c}x\u{001f} "));
    assert_eq!(value::trim_py(" \u{001c}alpha\u{001f}\n"), "alpha");
    assert!(value::is_clean("alpha beta"));
    assert!(!value::is_clean(" alpha beta"));

    let object = json!({"a": 1, "b": [2]});
    let map = value::as_object(&object, "expected object")?;
    assert_eq!(map.len(), 2);
    assert_eq!(value::field(map, "a", "missing field")?, &json!(1));
    assert_eq!(
        value::as_array(&object["b"], "expected array")?,
        &[json!(2)]
    );
    assert_value_error(
        value::as_object(&json!([]), "expected object"),
        "expected object",
    );
    assert_value_error(
        value::as_array(&json!({}), "expected array"),
        "expected array",
    );
    assert_value_error(value::field(map, "z", "missing field"), "missing field");
    assert_value_error(value::invalid::<()>("invalid input"), "invalid input");

    assert_eq!(value::exact_u64(&json!(u64::MAX), "u64")?, u64::MAX);
    assert_eq!(value::exact_i64(&json!(i64::MIN), "i64")?, i64::MIN);
    for invalid in [json!(-1), json!(1.5), json!(true), json!("1")] {
        assert_value_error(value::exact_u64(&invalid, "u64"), "u64");
    }
    assert_value_error(value::exact_i64(&json!(u64::MAX), "i64"), "i64");
    assert!(!value::exact_bool(&json!(false), "bool")?);
    assert_value_error(value::exact_bool(&json!(0), "bool"), "bool");
    Ok(())
}

#[test]
fn value_digests_key_sets_and_checked_arithmetic_fail_closed() -> Result<()> {
    let digest = json!(hex64('a'));
    assert_eq!(value::require_digest(&digest, "digest")?, hex64('a'));
    for invalid in [json!(hex64('A')), json!(hex64('g')), json!("abc"), json!(1)] {
        assert_value_error(value::require_digest(&invalid, "digest"), "digest");
    }

    let left = json!({"a": 1, "b": 2});
    let right = json!({"b": 3, "a": 4});
    let left = value::as_object(&left, "left")?;
    let right = value::as_object(&right, "right")?;
    assert!(value::keys_equal(left, &["b", "a"]));
    assert!(!value::keys_equal(left, &["a"]));
    assert!(value::same_keys(left, right));
    let extra = json!({"a": 1, "b": 2, "c": 3});
    assert!(!value::same_keys(left, value::as_object(&extra, "extra")?));

    assert_eq!(value::json_int(i128::from(i64::MIN))?, json!(i64::MIN));
    assert_eq!(value::json_int(i128::from(u64::MAX))?, json!(u64::MAX));
    assert_eq!(value::json_uint(u128::from(u64::MAX))?, json!(u64::MAX));
    assert_eq!(value::json_usize(usize::MAX)?, json!(usize::MAX));
    for overflow in [i128::from(i64::MIN) - 1, i128::from(u64::MAX) + 1] {
        assert_value_error(
            value::json_int(overflow),
            "integer arithmetic exceeds the supported range",
        );
    }
    assert_value_error(
        value::json_uint(u128::from(u64::MAX) + 1),
        "value exceeds the supported range",
    );
    assert_eq!(value::checked_add_i128(4, -7)?, -3);
    assert_eq!(value::checked_mul_i128(-6, 7)?, -42);
    assert_value_error(
        value::checked_add_i128(i128::MAX, 1),
        "integer arithmetic exceeds the supported range",
    );
    assert_value_error(
        value::checked_mul_i128(i128::MAX, 2),
        "integer arithmetic exceeds the supported range",
    );
    Ok(())
}

#[test]
fn ratio_reduction_decimal_round_trips_and_arithmetic_are_exact() -> Result<()> {
    assert_eq!(Ratio::new(6, -8)?.parts(), (-3, 4));
    assert_eq!(Ratio::new(0, -7)?.parts(), (0, 1));
    assert!(Ratio::zero().is_zero());
    assert_eq!(Ratio::from_int(-9).parts(), (-9, 1));
    assert_value_error(Ratio::new(1, 0), "division by zero");
    assert_value_error(
        Ratio::new(i128::MIN, -1),
        "integer arithmetic exceeds the supported range",
    );

    let Some(decimal) = Number::from_f64(0.125) else {
        panic!("finite decimal must be representable");
    };
    assert_eq!(Ratio::from_json_number(&decimal)?.parts(), (1, 8));
    assert_eq!(
        Ratio::from_json_number(&Number::from(u64::MAX))?.parts(),
        (i128::from(u64::MAX), 1)
    );
    assert_eq!(
        Ratio::from_f64(1e20)?.parts(),
        (100_000_000_000_000_000_000, 1)
    );
    assert_eq!(Ratio::from_f64(1e-7)?.parts(), (1, 10_000_000));
    assert_eq!(Ratio::from_f64(-0.0)?.parts(), (0, 1));
    assert_value_error(Ratio::from_f64(f64::NAN), "invalid numeric value");
    assert_value_error(Ratio::from_f64(f64::INFINITY), "invalid numeric value");

    let sixth = Ratio::new(1, 6)?;
    let third = Ratio::new(1, 3)?;
    assert_eq!(sixth.add(third)?.parts(), (1, 2));
    assert_eq!(third.sub(sixth)?.parts(), (1, 6));
    assert_eq!(sixth.mul(Ratio::new(3, 4)?)?.parts(), (1, 8));
    assert_eq!(third.div(Ratio::new(3, 4)?)?.parts(), (4, 9));
    assert_eq!(Ratio::new(-2, 3)?.neg()?.parts(), (2, 3));
    assert_eq!(Ratio::new(-2, 3)?.abs()?.parts(), (2, 3));
    assert_eq!(sixth.compare(third)?, Ordering::Less);
    assert_eq!(Ratio::new(1, 2)?.to_f64()?, 0.5);
    assert_eq!(sixth.add(third)?, sixth.add(third)?);
    Ok(())
}

#[test]
fn ratio_overflow_and_zero_division_are_rejected() -> Result<()> {
    assert_value_error(
        Ratio::from_int(i128::MAX).add(Ratio::from_int(1)),
        "integer arithmetic exceeds the supported range",
    );
    assert_value_error(
        Ratio::from_int(i128::MIN).neg(),
        "integer arithmetic exceeds the supported range",
    );
    assert_value_error(
        Ratio::from_int(i128::MAX).mul(Ratio::from_int(2)),
        "integer arithmetic exceeds the supported range",
    );
    assert_value_error(Ratio::from_int(1).div(Ratio::zero()), "division by zero");
    let large = Ratio::new(i128::MAX, 1)?;
    let small = Ratio::new(1, i128::MAX)?;
    assert_value_error(
        large.compare(small),
        "integer arithmetic exceeds the supported range",
    );
    Ok(())
}

#[test]
fn pyjson_matches_python_escaping_spacing_and_float_repr() -> Result<()> {
    let array = json!([1, "x", true, null]);
    assert_eq!(pyjson::json_default(&array)?, r#"[1, "x", true, null]"#);
    assert_eq!(pyjson::json_compact(&array)?, r#"[1,"x",true,null]"#);
    assert_eq!(pyjson::json_default(&array)?, pyjson::json_default(&array)?);

    let escaped = json!("A\"\\\n\u{1}\u{7f}é\u{1f600}");
    assert_eq!(
        pyjson::json_compact(&escaped)?,
        r#""A\"\\\n\u0001\u007f\u00e9\ud83d\ude00""#
    );
    let ordered = PyJson::Object(vec![
        ("z".to_owned(), PyJson::Int(1)),
        (
            "a".to_owned(),
            PyJson::Array(vec![PyJson::Bool(true), PyJson::Null]),
        ),
    ]);
    assert_eq!(
        pyjson::ordered_default(&ordered)?,
        r#"{"z": 1, "a": [true, null]}"#
    );
    assert_eq!(ordered.dumps(true)?, r#"{"z":1,"a":[true,null]}"#);
    assert_eq!(
        PyJson::from_value(&json!({"n": -2}))?,
        PyJson::Object(vec![("n".to_owned(), PyJson::Int(-2))])
    );

    for (number, expected) in [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (1e-4, "0.0001"),
        (1e-5, "1e-05"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (-1.25e20, "-1.25e+20"),
    ] {
        assert_eq!(pyjson::repr_f64(number), expected);
    }
    assert_eq!(pyjson::repr_f64(f64::NAN), "nan");
    assert_eq!(pyjson::repr_f64(f64::INFINITY), "inf");
    assert_eq!(pyjson::repr_f64(f64::NEG_INFINITY), "-inf");
    assert_value_error(
        PyJson::Float(f64::INFINITY).dumps(false),
        "Out of range float values are not JSON compliant",
    );
    Ok(())
}

#[test]
fn pyjson_string_repr_splitlines_and_depth_guard_match_contract() {
    assert_eq!(pyjson::python_str_repr("can't"), r#""can't""#);
    assert_eq!(pyjson::python_str_repr("a'b\"c"), r#"'a\'b"c'"#);
    assert_eq!(pyjson::python_str_repr("\n\u{7f}\u{ad}é"), r"'\n\x7f\xadé'");
    assert_eq!(
        pyjson::python_list_repr(&["a".to_owned(), "can't".to_owned()]),
        r#"['a', "can't"]"#
    );
    assert!(pyjson::is_printable_char(' '));
    assert!(pyjson::is_printable_char('é'));
    assert!(!pyjson::is_printable_char('\n'));
    assert!(!pyjson::is_printable_char('\u{ad}'));
    assert!(!pyjson::is_printable_char('\u{200b}'));

    let lines = "a\r\nb\rc\nd\u{b}e\u{c}f\u{1c}g\u{1d}h\u{1e}i\u{85}j\u{2028}k\u{2029}l";
    assert_eq!(
        pyjson::split_lines_python(lines),
        vec!["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]
    );
    assert_eq!(pyjson::split_lines_python("\n"), vec![""]);
    assert_eq!(pyjson::split_lines_python("tail"), vec!["tail"]);
    assert_eq!(pyjson::split_lines_python(""), [] as [&str; 0]);

    let mut nested = PyJson::Null;
    for _ in 0..257 {
        nested = PyJson::Array(vec![nested]);
    }
    assert_value_error(
        nested.dumps(true),
        "JSON nesting exceeds the supported depth",
    );
}

#[test]
fn pysource_validates_syntax_and_extracts_only_supported_fixtures() -> Result<()> {
    let source = concat!(
        "JOINED = (\"alpha\" \"beta\")\n",
        "OTHER = 'gamma'\n",
        "TYPED: str = \"typed\"\n",
        "FIRST = SECOND = \"chained\"\n",
        "TUPLED = (\"not\", \"included\")\n",
        "FORMATTED = f\"{value}\"\n",
        "BYTES = b\"not included\"\n",
        "type Alias = \"not included\"\n",
        "def f():\n",
        "    LOCAL = \"not included\"\n",
        "if True:\n",
        "    NESTED = \"not included\"\n",
    );
    pysource::validate_syntax(source)?;
    pysource::validate_syntax("\u{feff}def f(value=(1, 2)):\n    return value\n")?;
    assert_eq!(
        pysource::module_string_fixtures(source),
        vec!["alphabeta", "gamma", "typed", "chained"]
    );

    for invalid in [
        "x = (1\n",
        "x = ]\n",
        "if True\n    pass\n",
        "left right\n",
        "x = 1 ? 2\n",
    ] {
        assert_value_error(pysource::validate_syntax(invalid), "syntax error");
    }
    let oversized = "x".repeat(pysource::MAX_SOURCE_BYTES + 1);
    assert_value_error(
        pysource::validate_syntax(&oversized),
        "source exceeds maximum size",
    );
    assert_eq!(
        pysource::module_string_fixtures(&oversized),
        [] as [String; 0]
    );
    Ok(())
}

#[test]
fn pysource_reports_precise_assignment_and_call_string_spans() {
    let assignments = concat!(
        "A = ((1 + 2))\n",
        "B = (1, 2)\n",
        "TARGET = call(1)\n",
        "ANNOTATED: int = 3\n",
        "LEFT = RIGHT = 4\n",
        "def f():\n",
        "    LOCAL = 5\n",
    );
    let spans: Vec<(String, String)> = pysource::assignment_value_spans(assignments)
        .into_iter()
        .map(|(name, span)| (name, assignments[span.start..span.end].to_owned()))
        .collect();
    assert_eq!(
        spans,
        vec![
            ("A".to_owned(), "1 + 2".to_owned()),
            ("B".to_owned(), "(1, 2)".to_owned()),
            ("TARGET".to_owned(), "call(1)".to_owned()),
        ]
    );

    let calls = concat!(
        "def f(arg=\"header\"):\n",
        "    obj.method((\"first\" \" joined\"), \"ignored\")\n",
        "    factory()(\"second\")\n",
        "    reject(keyword=\"not positional\")\n",
        "    reject(f\"formatted\")\n",
        "    reject(b\"bytes\")\n",
        "outside(\"ignored\")\n",
        "def g():\n",
        "    helper(\"third\")\n",
    );
    let spans: Vec<(String, String)> = pysource::call_string_spans(calls)
        .into_iter()
        .map(|(name, span)| (name, calls[span.start..span.end].to_owned()))
        .collect();
    assert_eq!(
        spans,
        vec![
            (
                "f:obj.method:0".to_owned(),
                "\"first\" \" joined\"".to_owned()
            ),
            ("f:factory():0".to_owned(), "\"second\"".to_owned()),
            ("g:helper:0".to_owned(), "\"third\"".to_owned()),
        ]
    );
}

#[test]
fn pysource_fingerprints_are_structural_deterministic_and_class_aware() {
    let plain = "def f():\n    return 0xff\n";
    let documented = "def f():\n    \"\"\"documentation\"\"\"\n    return 0xff\n";
    let normalized = "def f():\n    return 255\n";
    let changed = "def f():\n    return 256\n";
    let plain_digest = source_fingerprint(plain, true);
    assert!(value::is_digest_str(&plain_digest));
    assert_eq!(plain_digest, source_fingerprint(plain, true));
    assert_eq!(plain_digest, source_fingerprint(documented, true));
    assert_ne!(
        source_fingerprint(plain, false),
        source_fingerprint(documented, false)
    );
    assert_eq!(
        source_fingerprint(plain, false),
        source_fingerprint(normalized, false)
    );
    assert_ne!(plain_digest, source_fingerprint(changed, true));

    let source = concat!(
        "class Outer:\n",
        "    class Inner:\n",
        "        def deep(self): pass\n",
        "    def method(self): pass\n",
        "def free(): pass\n",
    );
    let blocks = lexer::scan_blocks(source);
    let index = |name| {
        let Some(index) = blocks.iter().position(|block| block.name == name) else {
            panic!("missing fixture block: {name}");
        };
        index
    };
    assert_eq!(
        pysource::enclosing_class(&blocks, index("method")),
        Some("Outer".to_owned())
    );
    assert_eq!(pysource::enclosing_class(&blocks, index("deep")), None);
    assert_eq!(pysource::enclosing_class(&blocks, index("free")), None);
    assert_eq!(pysource::enclosing_class(&blocks, blocks.len()), None);
}

#[test]
fn evidence_binds_probe_identities_and_rejects_unbound_receipts() -> Result<()> {
    let row = json!({
        "id": "request",
        "state": "snapshot",
        "probes": [
            probe_row("request", "snapshot", "alpha", true),
            probe_row("request", "snapshot", "beta", false),
        ]
    });
    let (outcomes, count) = evidence::bound_probes_row(value::as_object(&row, "row")?)?;
    assert_eq!(count, 2);
    assert_eq!(outcomes.len(), 2);
    assert_eq!(
        outcomes.get(&("alpha".to_owned(), hex64('a'), hex64('b'))),
        Some(&true)
    );
    assert_eq!(
        outcomes.get(&("beta".to_owned(), hex64('a'), hex64('b'))),
        Some(&false)
    );

    assert_value_error(
        evidence::bound_probes_parts(&json!("request"), &json!("snapshot"), None, false),
        "expected probe receipts instead of check labels on every batch",
    );
    assert_value_error(
        evidence::bound_probes_parts(
            &json!("request"),
            &json!("snapshot"),
            Some(&json!([])),
            true,
        ),
        "expected probe receipts instead of check labels on every batch",
    );
    let mut mismatched = row.clone();
    mismatched["probes"][0] = probe_row("other", "snapshot", "alpha", true);
    assert_value_error(
        evidence::bound_probes_row(value::as_object(&mismatched, "row")?),
        "probe belongs to another request or snapshot",
    );
    let mut invalid_id = row.clone();
    invalid_id["probes"][0]["check"] = json!(" leading");
    assert_value_error(
        evidence::bound_probes_row(value::as_object(&invalid_id, "row")?),
        "invalid probe ID or verdict",
    );
    let mut invalid_verdict = row.clone();
    invalid_verdict["probes"][0]["passed"] = json!(1);
    assert_value_error(
        evidence::bound_probes_row(value::as_object(&invalid_verdict, "row")?),
        "invalid probe ID or verdict",
    );
    let mut invalid_digest = row;
    invalid_digest["probes"][0]["contract"] = json!(hex64('A'));
    assert_value_error(
        evidence::bound_probes_row(value::as_object(&invalid_digest, "row")?),
        "expected contract and fixture SHA-256",
    );
    Ok(())
}

#[test]
fn evidence_validates_report_consistency_and_skip_policy() -> Result<()> {
    let report = valid_report();
    let expected = BTreeSet::from(["b-fail".to_owned(), "c-uncovered-fail".to_owned()]);
    assert_eq!(evidence::validate_report(&report, true)?, expected);
    assert_eq!(evidence::validate_report(&report, true)?, expected);
    let nodes: &Map<String, Value> = value::as_object(&report["nodes"], "nodes")?;
    assert_eq!(
        evidence::skipped_nodes(nodes),
        BTreeSet::from(["d-skip".to_owned()])
    );
    assert_value_error(
        evidence::validate_report(&report, false),
        "expected one ordinary call outcome per node",
    );

    let mut modified = report.clone();
    modified["source_unchanged"] = json!(false);
    assert_value_error(
        evidence::validate_report(&modified, true),
        "missing or modified source",
    );
    let mut bad_digest = report.clone();
    bad_digest["source_sha256"] = json!(hex64('A'));
    assert_value_error(
        evidence::validate_report(&bad_digest, true),
        "invalid source digest",
    );
    let mut duplicate_nodes = report.clone();
    duplicate_nodes["covered"] = json!(["a-pass", "a-pass", "b-fail", "d-skip"]);
    assert_value_error(
        evidence::validate_report(&duplicate_nodes, true),
        "invalid node list",
    );
    let mut inconsistent_failures = report.clone();
    inconsistent_failures["failed"] = json!(["c-uncovered-fail"]);
    assert_value_error(
        evidence::validate_report(&inconsistent_failures, true),
        "inconsistent covered failures",
    );
    let mut bad_exit = report.clone();
    bad_exit["exit"] = json!(0);
    assert_value_error(
        evidence::validate_report(&bad_exit, true),
        "inconsistent pytest exit",
    );
    let mut bad_sites = report;
    bad_sites["failure_sites"]["b-fail"] = json!("not-a-digest");
    assert_value_error(
        evidence::validate_report(&bad_sites, true),
        "invalid failure sites",
    );
    Ok(())
}
