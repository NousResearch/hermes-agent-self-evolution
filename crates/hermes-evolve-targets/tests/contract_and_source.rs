//! Contract parsing, validation, deterministic splits, and source extraction.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_targets::contract::{
    DEFAULT_MAX_CHARS, DEFAULT_MAX_GROWTH, DEFAULT_TRAIN_RATIO, DEFAULT_VAL_RATIO, DecisionExample,
    KINDS, MAX_SUITE_BYTES, Splits, Suite, Target, assert_disjoint, load_suite, make_splits,
    normalize_request, parse_suite, validate_suite,
};
use hermes_evolve_targets::source::{MAX_DICT_DEPTH, MAX_SOURCE_BYTES, extract_text};
use hermes_evolve_targets::{CRATE_VERSION, TargetsError};
use serde_json::{Value, json};
use tempfile::tempdir;

fn example_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evolution/targets/examples/search_files_tool.json")
}

fn example_raw() -> Value {
    serde_json::from_str(&fs::read_to_string(example_path()).unwrap()).unwrap()
}

fn example_suite() -> Suite {
    load_suite(example_path()).unwrap()
}

fn assert_contract_error(value: &Value, needle: &str) {
    let error = parse_suite(value).unwrap_err();
    assert!(matches!(error, TargetsError::Contract(_)));
    assert!(
        error.to_string().contains(needle),
        "expected {needle:?} in {error}"
    );
}

#[test]
fn constants_and_defaults_match_reference() {
    assert_eq!(KINDS, ["tool_description", "prompt_section"]);
    assert_eq!(DEFAULT_MAX_CHARS, 600);
    assert!((DEFAULT_MAX_GROWTH - 1.0).abs() < f64::EPSILON);
    assert!((DEFAULT_TRAIN_RATIO - 0.5).abs() < f64::EPSILON);
    assert!((DEFAULT_VAL_RATIO - 0.25).abs() < f64::EPSILON);
    let target = Target::default();
    assert_eq!(target.max_chars, DEFAULT_MAX_CHARS);
    assert!((target.max_growth - DEFAULT_MAX_GROWTH).abs() < f64::EPSILON);
    assert_eq!(target.protected, [] as [std::string::String; 0]);
    assert_ne!(CRATE_VERSION, "");
}

#[test]
fn normalize_request_matches_reference_word_runs() {
    assert_eq!(
        normalize_request("  Hello, WORLD! 2+2 foo_bar\tBaz. "),
        "hello world 2 2 foo_bar baz"
    );
    assert_eq!(normalize_request("!!!"), "");
    assert_eq!(
        normalize_request("Grep the repo for TODO comments!"),
        "grep the repo for todo comments"
    );
}

#[test]
fn parse_example_suite_matches_frozen_contract() {
    let suite = example_suite();
    assert_eq!(suite.target.kind, "tool_description");
    assert_eq!(suite.target.name, "search_files");
    assert_eq!(suite.target.label, "search_files");
    assert_eq!(suite.target.max_chars, 260);
    assert!((suite.target.max_growth - 1.5).abs() < f64::EPSILON);
    assert_eq!(
        suite.target.protected,
        vec!["Ripgrep".to_owned(), "`rg`".to_owned()]
    );
    assert_eq!(suite.cards.len(), 5);
    assert_eq!(suite.alternatives.len(), 2);
    assert_eq!(suite.examples.len(), 72);
    assert_eq!(suite.seed, 7);
    assert!((suite.train_ratio - 0.5).abs() < f64::EPSILON);
    assert!((suite.val_ratio - 0.25).abs() < f64::EPSILON);
    assert_eq!(
        suite.labels(),
        vec![
            "read_file".to_owned(),
            "search_files".to_owned(),
            "terminal".to_owned(),
            "web_search".to_owned(),
            "write_file".to_owned()
        ]
    );
    let cards = suite.cards_with("Replacement text");
    assert_eq!(cards.len(), 5);
    assert_eq!(
        cards.get("search_files").map(String::as_str),
        Some("Replacement text")
    );

    let ungrouped = DecisionExample {
        id: "x".to_owned(),
        request: "request".to_owned(),
        gold: "search_files".to_owned(),
        group: String::new(),
        variant: String::new(),
    };
    assert_eq!(ungrouped.group_key(), "__id_x");
    let grouped = DecisionExample {
        group: "session-1".to_owned(),
        variant: String::new(),
        ..ungrouped
    };
    assert_eq!(grouped.group_key(), "session-1");
}

#[test]
fn parse_suite_applies_defaults_and_coerces_numbers() {
    let raw = json!({
        "target": {
            "kind": "prompt_section",
            "name": "GUIDE",
            "label": "a",
            "text": "Keep this section."
        },
        "labels": {"a": "(target)", "b": "Other option"},
        "alternatives": {"hand": "Keep this section too."},
        "examples": [{"id": "1", "request": "do a thing", "gold": "a"}]
    });
    let suite = parse_suite(&raw).unwrap();
    assert_eq!(suite.target.max_chars, DEFAULT_MAX_CHARS);
    assert!((suite.target.max_growth - DEFAULT_MAX_GROWTH).abs() < f64::EPSILON);
    assert_eq!(suite.target.protected, [] as [std::string::String; 0]);
    assert_eq!(suite.seed, 0);
    assert!((suite.train_ratio - DEFAULT_TRAIN_RATIO).abs() < f64::EPSILON);
    assert!((suite.val_ratio - DEFAULT_VAL_RATIO).abs() < f64::EPSILON);
    assert_eq!(suite.examples[0].group, "");
    assert_eq!(suite.examples[0].group_key(), "__id_1");

    let raw_strings = json!({
        "target": {
            "kind": "prompt_section",
            "name": "GUIDE",
            "label": "a",
            "text": "Keep this section.",
            "max_chars": "700",
            "max_growth": "0.5",
            "protected": "Keep"
        },
        "labels": {"a": "(target)", "b": 7},
        "alternatives": {"hand": "Keep this section too."},
        "examples": [{"id": 1, "request": "do a thing", "gold": "a", "group": null}],
        "split": {"seed": "3", "train": "0.6", "val": "0.2"}
    });
    let suite = parse_suite(&raw_strings).unwrap();
    assert_eq!(suite.target.max_chars, 700);
    assert!((suite.target.max_growth - 0.5).abs() < f64::EPSILON);
    assert_eq!(suite.target.protected, vec!["Keep".to_owned()]);
    assert_eq!(suite.cards.get("b").map(String::as_str), Some("7"));
    assert_eq!(suite.seed, 3);
    assert!((suite.train_ratio - 0.6).abs() < f64::EPSILON);
    assert!((suite.val_ratio - 0.2).abs() < f64::EPSILON);
    assert_eq!(suite.examples[0].id, "1");
    assert_eq!(suite.examples[0].group, "None");
}

#[test]
fn invalid_contracts_fail_closed() {
    let mut raw = example_raw();
    raw.as_object_mut().unwrap().remove("target");
    assert_contract_error(&raw, "missing 'target'");

    let mut raw = example_raw();
    raw.as_object_mut().unwrap().remove("labels");
    assert_contract_error(&raw, "missing 'labels'");

    let mut raw = example_raw();
    raw["target"].as_object_mut().unwrap().remove("kind");
    assert_contract_error(&raw, "missing 'kind'");

    let mut raw = example_raw();
    raw.as_object_mut().unwrap().remove("examples");
    assert_contract_error(&raw, "missing 'examples'");

    let mut raw = example_raw();
    raw["alternatives"] = json!({});
    assert_contract_error(&raw, "alternative");

    let mut raw = example_raw();
    raw["examples"][0]["gold"] = json!("nope");
    assert_contract_error(&raw, "gold");

    let mut raw = example_raw();
    raw["target"]["kind"] = json!("code");
    assert_contract_error(&raw, "kind");

    let mut raw = example_raw();
    raw["target"]["protected"] = json!(["NOT_IN_TEXT"]);
    assert_contract_error(&raw, "protected");

    let mut raw = example_raw();
    raw["target"]["protected"] = json!([""]);
    assert_contract_error(&raw, "protected");

    let mut raw = example_raw();
    raw["target"]["protected"] = json!([1]);
    assert_contract_error(&raw, "protected pattern 1");

    let mut raw = example_raw();
    raw["labels"] = json!({"search_files": "(target)"});
    assert_contract_error(&raw, "at least two labels");

    let mut raw = example_raw();
    raw["target"]["text"] = json!("   ");
    assert_contract_error(&raw, "baseline target text is empty");

    let mut raw = example_raw();
    let duplicate = raw["examples"][0].clone();
    raw["examples"].as_array_mut().unwrap().push(duplicate);
    assert_contract_error(&raw, "duplicate example ids");

    let mut raw = example_raw();
    raw["examples"][0]["request"] = json!("!!!");
    assert_contract_error(&raw, "empty id or request");

    let mut raw = example_raw();
    raw["split"] = json!({"train": 0.75, "val": 0.25});
    assert_contract_error(&raw, "invalid split ratios");

    let mut raw = example_raw();
    raw["target"]["label"] = json!("missing");
    assert_contract_error(&raw, "target.label");

    let mut raw = example_raw();
    raw["alternatives"]["handwritten"] = json!("  ");
    assert_contract_error(&raw, "alternative");

    let mut raw = example_raw();
    raw["examples"] = json!({"not": "a list"});
    assert_contract_error(&raw, "malformed");
}

#[test]
fn validate_suite_catches_direct_mutations() {
    let mut suite = example_suite();
    suite.train_ratio = 0.8;
    suite.val_ratio = 0.3;
    let error = validate_suite(&suite).unwrap_err();
    assert!(error.to_string().contains("invalid split ratios"));

    let mut suite = example_suite();
    suite.examples[0].id = "  ".to_owned();
    let error = validate_suite(&suite).unwrap_err();
    assert!(error.to_string().contains("empty id or request"));

    let mut suite = example_suite();
    suite.target.label = "nope".to_owned();
    let error = validate_suite(&suite).unwrap_err();
    assert!(error.to_string().contains("target.label"));

    let mut suite = example_suite();
    suite.alternatives.clear();
    let error = validate_suite(&suite).unwrap_err();
    assert!(error.to_string().contains("alternative"));
}

#[test]
fn protected_string_stays_one_whole_phrase() {
    let mut raw = example_raw();
    raw["target"]["protected"] = json!("Ripgrep");
    let suite = parse_suite(&raw).unwrap();
    assert_eq!(suite.target.protected, vec!["Ripgrep".to_owned()]);
    // A phrase that only appears as scattered characters is refused, so the
    // protection cannot be satisfied character by character.
    raw["target"]["protected"] = json!("search Ripgrep");
    assert_contract_error(&raw, "protected pattern");
}

#[test]
fn negative_or_nonfinite_target_budgets_fail_closed() {
    let mut raw = example_raw();
    raw["target"]["max_chars"] = json!(-1);
    assert_contract_error(&raw, "max_chars must be a non-negative integer");

    let mut raw = example_raw();
    raw["target"]["max_growth"] = json!("nan");
    assert_contract_error(&raw, "max_growth must be a finite non-negative number");

    let mut raw = example_raw();
    raw["target"]["max_growth"] = json!(-0.5);
    assert_contract_error(&raw, "max_growth must be a finite non-negative number");
}

#[test]
fn make_splits_matches_reference_seed_zero_partition() {
    let mut suite = example_suite();
    suite.seed = 0;
    let first = make_splits(&suite).unwrap();
    let second = make_splits(&suite).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.train.len(), 36);
    assert_eq!(first.val.len(), 18);
    assert_eq!(first.test.len(), 18);
    let expected_train = [
        "e60", "e71", "e54", "e43", "e67", "e26", "e55", "e14", "e46", "e31", "e01", "e40", "e11",
        "e68", "e07", "e10", "e15", "e70", "e63", "e36", "e12", "e00", "e25", "e28", "e20", "e44",
        "e21", "e19", "e45", "e39", "e56", "e32", "e57", "e61", "e62", "e05",
    ];
    let expected_val = [
        "e24", "e42", "e23", "e17", "e03", "e41", "e27", "e35", "e04", "e09", "e34", "e06", "e18",
        "e13", "e37", "e38", "e65", "e53",
    ];
    let expected_test = [
        "e69", "e47", "e02", "e29", "e50", "e59", "e66", "e30", "e52", "e64", "e16", "e48", "e08",
        "e58", "e22", "e51", "e33", "e49",
    ];
    let train_ids: Vec<&str> = first
        .train
        .iter()
        .map(|example| example.id.as_str())
        .collect();
    let val_ids: Vec<&str> = first
        .val
        .iter()
        .map(|example| example.id.as_str())
        .collect();
    let test_ids: Vec<&str> = first
        .test
        .iter()
        .map(|example| example.id.as_str())
        .collect();
    assert_eq!(train_ids, expected_train);
    assert_eq!(val_ids, expected_val);
    assert_eq!(test_ids, expected_test);
    assert_disjoint(&first).unwrap();
}

#[test]
fn make_splits_seed_override_and_insufficient_groups() {
    let mut suite = example_suite();
    let default = make_splits(&suite).unwrap();
    assert_eq!(default.train[0].id, "e54");
    assert_eq!(default.val[0].id, "e42");
    assert_eq!(default.test[0].id, "e32");

    suite.seed = 1;
    let splits = make_splits(&suite).unwrap();
    assert_eq!(splits.val[0].id, "e35");
    assert_eq!(splits.test[0].id, "e51");

    suite.seed = 0;
    let zero = make_splits(&suite).unwrap();
    assert_eq!(zero.train[0].id, "e60");
    assert_eq!(zero.val[0].id, "e24");
    assert_eq!(zero.test[0].id, "e69");

    let raw = json!({
        "target": {
            "kind": "prompt_section",
            "name": "GUIDE",
            "label": "a",
            "text": "Keep this."
        },
        "labels": {"a": "(target)", "b": "Other"},
        "alternatives": {"hand": "Keep this too."},
        "examples": [
            {"id": "1", "request": "first request", "gold": "a"},
            {"id": "2", "request": "second request", "gold": "b"}
        ]
    });
    let suite = parse_suite(&raw).unwrap();
    let error = make_splits(&suite).unwrap_err();
    assert!(error.to_string().contains("split is empty"));
    assert!(error.to_string().contains("add more independent groups"));
}

#[test]
fn assert_disjoint_detects_group_and_split_leaks() {
    let first = DecisionExample {
        id: "1".to_owned(),
        request: "same request".to_owned(),
        gold: "a".to_owned(),
        group: String::new(),
        variant: String::new(),
    };
    let conflicting = DecisionExample {
        id: "2".to_owned(),
        request: "SAME request!".to_owned(),
        gold: "a".to_owned(),
        group: "g1".to_owned(),
        variant: String::new(),
    };
    let splits = Splits {
        train: vec![first],
        val: Vec::new(),
        test: vec![conflicting],
    };
    let error = assert_disjoint(&splits).unwrap_err();
    assert!(error.to_string().contains("conflicting groups"));

    let grouped_train = DecisionExample {
        id: "1".to_owned(),
        request: "first request".to_owned(),
        gold: "a".to_owned(),
        group: "g1".to_owned(),
        variant: String::new(),
    };
    let grouped_test = DecisionExample {
        id: "2".to_owned(),
        request: "second request".to_owned(),
        gold: "b".to_owned(),
        group: "g1".to_owned(),
        variant: String::new(),
    };
    let splits = Splits {
        train: vec![grouped_train],
        val: Vec::new(),
        test: vec![grouped_test],
    };
    let error = assert_disjoint(&splits).unwrap_err();
    assert!(error.to_string().contains("split leak"));
    assert!(error.to_string().contains("in both train and test"));
}

#[test]
fn make_splits_detects_conflicting_groups_on_duplicate_request() {
    let mut suite = example_suite();
    suite.examples.push(DecisionExample {
        id: "dup1".to_owned(),
        request: "Grep the repo for TODO comments!".to_owned(),
        gold: "search_files".to_owned(),
        group: "g1".to_owned(),
        variant: String::new(),
    });
    suite.examples.push(DecisionExample {
        id: "dup2".to_owned(),
        request: "grep the repo for todo comments".to_owned(),
        gold: "search_files".to_owned(),
        group: "g2".to_owned(),
        variant: String::new(),
    });
    let mut detected = false;
    for seed in 0..6 {
        suite.seed = seed;
        if let Err(error) = make_splits(&suite)
            && error.to_string().contains("leak")
        {
            detected = true;
            break;
        }
    }
    assert!(detected, "conflicting groups never detected");
}

#[test]
fn source_extraction_reads_module_literals_only() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("tool.py");
    let source = r#"X_SCHEMA = {"name": "x", "function": {"description": "Find " "things.", "parameters": {}}}
GUIDE: str = """Be brief.
Use `rg`."""
BAD = {"description": f"{1}"}
NESTED = {"function": {"description": "Nested"}, "description": "outer"}
OTHER = {"description": 42, "function": {"description": "ignored"}}
CHAIN_A = CHAIN_B = "chained"
RAW = r"line\nraw"
ESCAPED = "a\nb\x41\u0042"
PAREN = ("paren" " thesis")
SINGLE = 'single'
TRIPLE_SINGLE = '''triple'''
SEMI_A = "semi"; SEMI_B = "colon"
class C:
    INNER = "not module level"
if True:
    IF_ASSIGN = "not module level"
"#;
    fs::write(&path, source).unwrap();
    assert_eq!(extract_text(&path, "X_SCHEMA").unwrap(), "Find things.");
    assert_eq!(
        extract_text(&path, "GUIDE").unwrap(),
        "Be brief.\nUse `rg`."
    );
    assert_eq!(extract_text(&path, "NESTED").unwrap(), "Nested");
    assert_eq!(extract_text(&path, "CHAIN_B").unwrap(), "chained");
    assert_eq!(extract_text(&path, "RAW").unwrap(), "line\\nraw");
    assert_eq!(extract_text(&path, "ESCAPED").unwrap(), "a\nbAB");
    assert_eq!(extract_text(&path, "PAREN").unwrap(), "paren thesis");
    assert_eq!(extract_text(&path, "SINGLE").unwrap(), "single");
    assert_eq!(extract_text(&path, "TRIPLE_SINGLE").unwrap(), "triple");
    assert_eq!(extract_text(&path, "SEMI_B").unwrap(), "colon");

    for invalid in ["BAD", "OTHER"] {
        let error = extract_text(&path, invalid).unwrap_err();
        assert!(matches!(error, TargetsError::Source(_)));
        assert!(
            error
                .to_string()
                .contains("neither a string constant nor a schema with a literal description")
        );
    }
    for missing in ["MISSING", "INNER", "IF_ASSIGN"] {
        let error = extract_text(&path, missing).unwrap_err();
        assert!(matches!(error, TargetsError::Source(_)));
        assert!(error.to_string().contains("not found at module level"));
    }
}

fn write_source(directory: &Path, name: &str, source: &str) -> PathBuf {
    let path = directory.join(name);
    fs::write(&path, source).unwrap();
    path
}

fn assert_source_error(path: &Path, symbol: &str, needle: &str) {
    let error = extract_text(path, symbol).unwrap_err();
    assert!(
        matches!(error, TargetsError::Source(_)),
        "{symbol}: {error}"
    );
    assert!(error.to_string().contains(needle), "{symbol}: {error}");
}

fn assert_source_rejected(path: &Path, symbol: &str) {
    assert_source_error(
        path,
        symbol,
        "neither a string constant nor a schema with a literal description",
    );
}

fn assert_module_level_missing(path: &Path, symbol: &str) {
    assert_source_error(path, symbol, "not found at module level");
}

#[test]
fn source_accepts_annotated_prefixed_and_unpacked_literals() {
    let directory = tempdir().unwrap();
    let source = r#"ANNOTATED_SCHEMA: dict[str, object] = {
    "name": "x",
    "function": {"parameters": {"query": build()}, "description": "annotated"},
}
PARENTHESIZED_TARGET = ("wrapped")
U_PREFIXED = u"accent \u00e9"
ADJACENT = "adjacent" " " "concatenation"
EMPTY_LITERAL = ""
SCHEMA_UNPACKED = {**DEFAULTS, "description": "merged"}
SCHEMA_NESTED_EXTRA = {"function": {"name": "f", "parameters": {"query": build()}, "description": "nested extra"}}
"#;
    let path = write_source(directory.path(), "accepted.py", source);
    assert_eq!(
        extract_text(&path, "ANNOTATED_SCHEMA").unwrap(),
        "annotated"
    );
    assert_eq!(
        extract_text(&path, "PARENTHESIZED_TARGET").unwrap(),
        "wrapped"
    );
    assert_eq!(extract_text(&path, "U_PREFIXED").unwrap(), "accent \u{e9}");
    assert_eq!(
        extract_text(&path, "ADJACENT").unwrap(),
        "adjacent concatenation"
    );
    assert_eq!(extract_text(&path, "EMPTY_LITERAL").unwrap(), "");
    assert_eq!(extract_text(&path, "SCHEMA_UNPACKED").unwrap(), "merged");
    assert_eq!(
        extract_text(&path, "SCHEMA_NESTED_EXTRA").unwrap(),
        "nested extra"
    );
}

#[test]
fn source_rejects_computed_and_dynamic_values() {
    let directory = tempdir().unwrap();
    let source = r#"CALL = build_description()
METHOD_CALL = catalog.lookup("description")
JOINED = "".join(parts)
FSTRING = f"{name} description"
EMPTY_FSTRING = f""
BYTES = b"literal"
RAW_BYTES = rb"raw bytes"
ARITHMETIC = "a" + "b"
FORMATTED = "%s description" % name
CONDITIONAL = "a" if enabled else "b"
MULTIPLIED = "-" * 3
INDEXED = TABLE["description"]
SLICED = TABLE[1:]
ATTRIBUTE = MODULE.VALUE
LAMBDA = lambda: "value"
LIST_COMPREHENSION = [part for part in parts]
SET_COMPREHENSION = {part for part in parts}
DICT_COMPREHENSION = {key: value for key in keys}
GENERATOR = (part for part in parts)
WALRUS_VALUE = (other := "value")
NUMBER = 42
NONE = None
ELLIPSIS = ...
TUPLE = ("a",)
TUPLE_PAIR = ("a", "b")
LIST = ["a", "b"]
SET = {"a", "b"}
"#;
    let path = write_source(directory.path(), "computed.py", source);
    for rejected in [
        "CALL",
        "METHOD_CALL",
        "JOINED",
        "FSTRING",
        "EMPTY_FSTRING",
        "BYTES",
        "RAW_BYTES",
        "ARITHMETIC",
        "FORMATTED",
        "CONDITIONAL",
        "MULTIPLIED",
        "INDEXED",
        "SLICED",
        "ATTRIBUTE",
        "LAMBDA",
        "LIST_COMPREHENSION",
        "SET_COMPREHENSION",
        "DICT_COMPREHENSION",
        "GENERATOR",
        "WALRUS_VALUE",
        "NUMBER",
        "NONE",
        "ELLIPSIS",
        "TUPLE",
        "TUPLE_PAIR",
        "LIST",
        "SET",
    ] {
        assert_source_rejected(&path, rejected);
    }
}

#[test]
fn source_ignores_imports_decorators_and_non_assignment_statements() {
    let directory = tempdir().unwrap();
    let source = r#"import json
from pathlib import Path
import os as operating_system

@register(name="x")
def decorated():
    DECORATED_INNER = "not module level"

def helper(argument="default"):
    HELPER_INNER = "not module level"

class Holder:
    CLASS_INNER = "not module level"

if enabled:
    IF_INNER = "not module level"
elif other:
    ELIF_INNER = "not module level"
else:
    ELSE_INNER = "not module level"

for item in items:
    FOR_INNER = "not module level"

while condition:
    WHILE_INNER = "not module level"

with open("x") as handle:
    WITH_INNER = "not module level"

try:
    TRY_INNER = "not module level"
except ValueError:
    EXCEPT_INNER = "not module level"
finally:
    FINALLY_INNER = "not module level"

match value:
    case _:
        MATCH_INNER = "not module level"

async def worker():
    ASYNC_INNER = "not module level"

print("noise")
assert value == expected
COUNTER += "suffix"
MUTATED *= 2
FLAGGED |= 1
ANNOTATED_ONLY: str
(WALRUS := "value")
obj.attr = "attribute target"
items[0] = "subscript target"
LEFT, RIGHT = "a", "b"
DETAILS["key"] = "mapping target"
"#;
    let path = write_source(directory.path(), "statements.py", source);
    for ignored in [
        "json",
        "Path",
        "operating_system",
        "register",
        "decorated",
        "DECORATED_INNER",
        "helper",
        "HELPER_INNER",
        "Holder",
        "CLASS_INNER",
        "IF_INNER",
        "ELIF_INNER",
        "ELSE_INNER",
        "FOR_INNER",
        "WHILE_INNER",
        "WITH_INNER",
        "TRY_INNER",
        "EXCEPT_INNER",
        "FINALLY_INNER",
        "MATCH_INNER",
        "worker",
        "ASYNC_INNER",
        "print",
        "assert",
        "COUNTER",
        "MUTATED",
        "FLAGGED",
        "ANNOTATED_ONLY",
        "WALRUS",
        "obj",
        "items",
        "LEFT",
        "RIGHT",
        "DETAILS",
    ] {
        assert_module_level_missing(&path, ignored);
    }
}

#[test]
fn source_schemas_ignore_unconsulted_entries_and_reject_non_literals() {
    let directory = tempdir().unwrap();
    let source = r#"SCHEMA_SKIPS_DYNAMIC = {"name": "x", "parameters": {"query": build()}, "description": "literal"}
SCHEMA_FUNCTION_SKIPS_DYNAMIC = {"function": {"parameters": {"query": build()}, "description": "nested"}}
SCHEMA_UNPACKED = {**DEFAULTS, "description": "merged"}
SCHEMA_DESCRIPTION_FIRST = {"description": "outer", "function": {"description": "ignored"}}
SCHEMA_FUNCTION_FIRST = {"function": {"description": "inner"}, "description": "outer"}
SCHEMA_DYNAMIC_DESCRIPTION = {"description": build()}
SCHEMA_INT_DESCRIPTION = {"description": 7}
SCHEMA_LIST_DESCRIPTION = {"description": ["a"]}
SCHEMA_NESTED_LIST = {"function": {"description": ["a"]}}
SCHEMA_NESTED_CALL = {"function": {"description": build()}}
SCHEMA_EMPTY = {}
SCHEMA_UNPACK_ONLY = {**DEFAULTS}
SCHEMA_NON_LITERAL_KEY = {"desc" + "ription": "x"}
SCHEMA_FSTRING_KEY = {f"description": "x"}
SCHEMA_DYNAMIC_FUNCTION = {"function": build_schema()}
SCHEMA_FUNCTION_MISSING = {"function": {"name": "x"}}
SCHEMA_DESCRIPTION_BEFORE_FUNCTION = {"description": 7, "function": {"description": "ignored"}}
"#;
    let path = write_source(directory.path(), "schemas.py", source);
    assert_eq!(
        extract_text(&path, "SCHEMA_SKIPS_DYNAMIC").unwrap(),
        "literal"
    );
    assert_eq!(
        extract_text(&path, "SCHEMA_FUNCTION_SKIPS_DYNAMIC").unwrap(),
        "nested"
    );
    assert_eq!(extract_text(&path, "SCHEMA_UNPACKED").unwrap(), "merged");
    assert_eq!(
        extract_text(&path, "SCHEMA_DESCRIPTION_FIRST").unwrap(),
        "outer"
    );
    assert_eq!(
        extract_text(&path, "SCHEMA_FUNCTION_FIRST").unwrap(),
        "inner"
    );
    for rejected in [
        "SCHEMA_DYNAMIC_DESCRIPTION",
        "SCHEMA_INT_DESCRIPTION",
        "SCHEMA_LIST_DESCRIPTION",
        "SCHEMA_NESTED_LIST",
        "SCHEMA_NESTED_CALL",
        "SCHEMA_EMPTY",
        "SCHEMA_UNPACK_ONLY",
        "SCHEMA_NON_LITERAL_KEY",
        "SCHEMA_FSTRING_KEY",
        "SCHEMA_DYNAMIC_FUNCTION",
        "SCHEMA_FUNCTION_MISSING",
        "SCHEMA_DESCRIPTION_BEFORE_FUNCTION",
    ] {
        assert_source_rejected(&path, rejected);
    }
}

#[test]
fn source_extraction_normalizes_crlf_and_reports_io_errors() {
    let directory = tempdir().unwrap();
    let crlf = directory.path().join("crlf.py");
    fs::write(&crlf, "CRLF = \"\"\"a\r\nb\"\"\"\r\n").unwrap();
    assert_eq!(extract_text(&crlf, "CRLF").unwrap(), "a\nb");

    let broken = directory.path().join("broken.py");
    fs::write(&broken, "X = \"unterminated\n").unwrap();
    let error = extract_text(&broken, "X").unwrap_err();
    assert!(matches!(error, TargetsError::Source(_)));
    assert!(error.to_string().contains("unterminated"));

    let missing = directory.path().join("missing.py");
    let error = extract_text(&missing, "X").unwrap_err();
    assert!(matches!(error, TargetsError::Io(_)));
}

#[test]
fn malformed_target_text_fields_are_rejected_without_coercion() {
    for field in ["kind", "name", "label", "text"] {
        for bad in [
            json!(null),
            json!(1),
            json!(true),
            json!([]),
            json!({"x": 1}),
        ] {
            let mut raw = example_raw();
            raw["target"]
                .as_object_mut()
                .unwrap()
                .insert(field.to_owned(), bad);
            let error = parse_suite(&raw).unwrap_err();
            assert!(
                matches!(error, TargetsError::Contract(_)),
                "{field}: {error}"
            );
            let message = error.to_string();
            assert!(message.contains("malformed suite"), "{field}: {message}");
            assert!(message.contains(field), "{field}: {message}");
        }
    }
}

#[test]
fn python_whitespace_control_chars_are_rejected_as_empty() {
    let mut raw = example_raw();
    raw["target"]["text"] = json!("\u{001c}\u{001d}\u{001e}\u{001f}");
    assert_contract_error(&raw, "baseline target text is empty");

    let mut raw = example_raw();
    raw["examples"][0]["id"] = json!("\u{001c} ");
    assert_contract_error(&raw, "empty id or request");

    let mut raw = example_raw();
    raw["alternatives"]["handwritten"] = json!("\u{001f}");
    assert_contract_error(&raw, "alternative");
}

#[test]
fn source_inline_suites_do_not_expose_assignments() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("inline.py");
    let source = "VALID = \"ok\"\nif True: pass; X = \"conditional\"\nif True: Y = Z = \"chained inline\"\ndef f(): pass; D = \"conditional\"\nmatch value: pass; N = \"conditional\"\ncase _: pass; O = \"conditional\"\nmatch = \"soft keyword\"\ncase: str = \"annotated\"\n";
    fs::write(&path, source).unwrap();
    assert_eq!(extract_text(&path, "VALID").unwrap(), "ok");
    assert_eq!(extract_text(&path, "match").unwrap(), "soft keyword");
    assert_eq!(extract_text(&path, "case").unwrap(), "annotated");
    for hidden in ["X", "Y", "Z", "D", "N", "O"] {
        let error = extract_text(&path, hidden).unwrap_err();
        assert!(matches!(error, TargetsError::Source(_)));
        assert!(
            error.to_string().contains("not found at module level"),
            "{error}"
        );
    }
}

#[test]
fn source_validates_whole_file_syntax() {
    let directory = tempdir().unwrap();
    let cases = [
        (
            "unclosed_bracket.py",
            "VALID = \"ok\"\nBROKEN = (1, 2\n",
            "unclosed bracket",
        ),
        (
            "mismatched_bracket.py",
            "VALID = \"ok\"\nBROKEN = [1, 2)\n",
            "mismatched",
        ),
        ("unmatched_close.py", "VALID = \"ok\"\n)\n", "unmatched"),
        (
            "unclosed_string.py",
            "VALID = \"ok\"\nBROKEN = \"unterminated\n",
            "unterminated",
        ),
        (
            "unexpected_indent.py",
            "VALID = \"ok\"\n    BROKEN = \"x\"\n",
            "unexpected indent",
        ),
        (
            "bad_dedent.py",
            "if True:\n    VALID = \"ok\"\n  BROKEN = \"x\"\n",
            "unindent",
        ),
        (
            "mixed_indent.py",
            "if True:\n\tVALID = \"ok\"\n        BROKEN = \"x\"\n",
            "tabs and spaces",
        ),
        (
            "missing_colon.py",
            "VALID = \"ok\"\nif True\n    pass\n",
            "expected ':'",
        ),
        (
            "empty_block.py",
            "VALID = \"ok\"\nif True:\n",
            "indented block",
        ),
    ];
    for (name, source, needle) in cases {
        let path = directory.path().join(name);
        fs::write(&path, source).unwrap();
        let error = extract_text(&path, "VALID").unwrap_err();
        assert!(matches!(error, TargetsError::Source(_)), "{name}: {error}");
        assert!(error.to_string().contains(needle), "{name}: {error}");
    }
}

#[test]
fn source_decodes_named_unicode_escapes_and_rejects_malformed() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("named.py");
    let source = "NAMED = \"\\N{LATIN SMALL LETTER A}\\N{latin small letter a}\"\nRAW = r\"\\N{LATIN SMALL LETTER A}\"\nBYTES = b\"\\N{LATIN SMALL LETTER A}\"\nPLAIN = \"\\N\"\n";
    fs::write(&path, source).unwrap();
    assert_eq!(extract_text(&path, "NAMED").unwrap(), "aa");
    assert_eq!(
        extract_text(&path, "RAW").unwrap(),
        "\\N{LATIN SMALL LETTER A}"
    );
    assert_eq!(extract_text(&path, "PLAIN").unwrap(), "\\N");
    let bytes_error = extract_text(&path, "BYTES").unwrap_err();
    assert!(matches!(bytes_error, TargetsError::Source(_)));

    for (name, body) in [
        ("unknown.py", "BAD = \"\\N{NO SUCH NAME}\"\n"),
        ("unclosed_name.py", "BAD = \"\\N{LATIN SMALL LETTER A\"\n"),
        ("empty_name.py", "BAD = \"\\N{}\"\n"),
    ] {
        let bad_path = directory.path().join(name);
        fs::write(&bad_path, body).unwrap();
        let error = extract_text(&bad_path, "BAD").unwrap_err();
        assert!(matches!(error, TargetsError::Source(_)), "{name}: {error}");
    }
}

#[test]
fn source_and_suite_enforce_size_caps_and_dict_depth() {
    assert_eq!(MAX_SOURCE_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_SUITE_BYTES, 16 * 1024 * 1024);
    let directory = tempdir().unwrap();

    let oversized_source = directory.path().join("huge.py");
    fs::File::create(&oversized_source)
        .unwrap()
        .set_len(MAX_SOURCE_BYTES + 1)
        .unwrap();
    let error = extract_text(&oversized_source, "X").unwrap_err();
    assert!(matches!(error, TargetsError::Source(_)), "{error}");
    assert!(error.to_string().contains("maximum source size"), "{error}");

    let oversized_manifest = directory.path().join("huge.json");
    fs::File::create(&oversized_manifest)
        .unwrap()
        .set_len(MAX_SUITE_BYTES + 1)
        .unwrap();
    let error = load_suite(&oversized_manifest).unwrap_err();
    assert!(matches!(error, TargetsError::Contract(_)), "{error}");
    assert!(error.to_string().contains("maximum suite size"), "{error}");

    let make_nested = |depth: usize| {
        let mut text = String::from("{\"description\": \"deep\"}");
        for _ in 0..depth {
            text = format!("{{\"function\": {text}}}");
        }
        format!("DEEP = {text}\n")
    };
    let nested_document = directory.path().join("nested.py");
    fs::write(&nested_document, make_nested(MAX_DICT_DEPTH)).unwrap();
    assert_eq!(extract_text(&nested_document, "DEEP").unwrap(), "deep");
    fs::write(&nested_document, make_nested(MAX_DICT_DEPTH + 1)).unwrap();
    let error = extract_text(&nested_document, "DEEP").unwrap_err();
    assert!(matches!(error, TargetsError::Source(_)), "{error}");
    assert!(error.to_string().contains("nesting depth"), "{error}");
}

fn roster_raw() -> Value {
    let mut raw = example_raw();
    let labels: Vec<String> = raw["labels"].as_object().unwrap().keys().cloned().collect();
    raw["required_variants"] = json!(["old", "new"]);
    let mut examples = Vec::new();
    for case in 0..60 {
        for variant in ["old", "new"] {
            examples.push(json!({
                "id": format!("{case}-{variant}"),
                "request": format!("scenario {case} {variant}"),
                "gold": labels[case % labels.len()],
                "group": format!("g{case}"),
                "variant": variant,
            }));
        }
    }
    raw["examples"] = Value::Array(examples);
    raw
}

#[test]
fn valid_variant_rosters_parse_and_keep_names() {
    let raw = roster_raw();
    let suite = parse_suite(&raw).unwrap();
    assert_eq!(
        suite.required_variants,
        Some(vec!["old".to_owned(), "new".to_owned()])
    );
    assert_eq!(suite.examples[0].group, "g0");
    assert_eq!(suite.examples[0].variant, "old");
    assert_eq!(suite.examples[1].variant, "new");
}

#[test]
fn invalid_variant_rosters_fail_before_search() {
    type Mutation = fn(&mut Value);
    let cases: [(Mutation, &str); 13] = [
        (
            |raw| {
                raw["examples"].as_array_mut().unwrap().pop();
            },
            "missing variants",
        ),
        (
            |raw| raw["examples"][0]["variant"] = json!("odl"),
            "unknown variant",
        ),
        (
            |raw| {
                raw["examples"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("variant");
            },
            "unknown variant",
        ),
        (
            |raw| raw["examples"][0]["variant"] = json!("new"),
            "repeated variant",
        ),
        (
            |raw| raw["examples"][0]["group"] = json!("g0-typo"),
            "missing variants",
        ),
        (
            |raw| {
                raw["examples"][0].as_object_mut().unwrap().remove("group");
            },
            "explicit group",
        ),
        (
            |raw| {
                let request = raw["examples"][1]["request"].clone();
                raw["examples"][0]["request"] = request;
            },
            "identical requests",
        ),
        (
            |raw| raw["required_variants"] = Value::Null,
            "required_variants",
        ),
        (
            |raw| raw["required_variants"] = json!([]),
            "required_variants",
        ),
        (
            |raw| raw["required_variants"] = json!(["old"]),
            "required_variants",
        ),
        (
            |raw| raw["required_variants"] = json!(["old", "old"]),
            "required_variants",
        ),
        (
            |raw| raw["required_variants"] = json!("old"),
            "required_variants",
        ),
        (
            |raw| raw["required_variants"] = json!(["old", 1]),
            "required_variants",
        ),
    ];
    for (mutate, needle) in cases {
        let mut raw = roster_raw();
        mutate(&mut raw);
        assert_contract_error(&raw, needle);
    }
}

#[test]
fn null_is_not_a_scenario_name() {
    for key in ["group", "variant"] {
        let mut raw = roster_raw();
        let original = raw["examples"][0][key].clone();
        for row in raw["examples"].as_array_mut().unwrap() {
            if row[key] == original {
                row[key] = Value::Null;
            }
        }
        if key == "variant" {
            raw["required_variants"][0] = json!("None");
        }
        assert_contract_error(&raw, "must be strings");
    }
}
