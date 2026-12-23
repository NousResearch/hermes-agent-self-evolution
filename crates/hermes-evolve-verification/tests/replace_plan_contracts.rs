//! Deterministic contracts for search-replace interaction plans.

use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::json::parse_unique;
use hermes_evolve_verification::replace_plan::{MAX_TEXTS, footprints, replace_plan};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn ed(name: &str, old: &str, new: &str) -> Value {
    json!({"id": name, "old": old, "new": new})
}

fn strings(value: &Value, what: &str) -> TestResult<Vec<String>> {
    let names = value
        .as_array()
        .ok_or(what)?
        .iter()
        .map(|item| item.as_str().map(str::to_owned).ok_or(what))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(names)
}

struct PlanRun {
    build: Vec<String>,
    after: BTreeMap<String, Vec<String>>,
    result: Value,
}

fn run(text: &str, edits: &[Value], reads: &[&str]) -> TestResult<PlanRun> {
    let reads_value = serde_json::to_value(reads)?;
    let requirement = json!([{"id": "r", "reads": reads_value}]);
    let result = replace_plan(
        &json!("a.txt"),
        &json!(text),
        &Value::Array(edits.to_vec()),
        &requirement,
    )?;
    let build = strings(&result["builds"][0]["edits"], "missing build")?;
    let mut after = BTreeMap::new();
    for row in result["applicability"]
        .as_array()
        .ok_or("missing applicability")?
    {
        after.insert(
            row["edit"]
                .as_str()
                .ok_or("missing applicability edit")?
                .to_owned(),
            strings(&row["after"], "missing applicability prefix")?,
        );
    }
    Ok(PlanRun {
        build,
        after,
        result,
    })
}

fn after_map(rows: &[(&str, &[&str])]) -> BTreeMap<String, Vec<String>> {
    rows.iter()
        .map(|(edit, following)| {
            (
                (*edit).to_owned(),
                following.iter().map(|site| (*site).to_owned()).collect(),
            )
        })
        .collect()
}

struct MemoryTransport {
    files: BTreeMap<String, Vec<u8>>,
}

impl CliTransport for MemoryTransport {
    fn read(&self, path: &str) -> VResult<String> {
        let bytes = self
            .files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))?;
        String::from_utf8(bytes).map_err(|error| VerificationError::Value(error.to_string()))
    }

    fn read_bytes(&self, path: &str) -> VResult<Vec<u8>> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))
    }

    fn write(&self, _path: &str, _text: &str, _exclusive: bool) -> VResult<()> {
        Err(VerificationError::Value("read-only transport".to_owned()))
    }
}

#[test]
fn edit_that_adds_a_duplicate_can_block_a_later_edit() -> TestResult {
    let add = ed("add", "one", "two");
    let use_edit = ed("use", "two", "2");
    let other = ed("other", "red", "blue");
    let text = "one\ntwo\nred";
    let run_result = run(
        text,
        &[add.clone(), other.clone(), use_edit.clone()],
        &["2"],
    )?;
    assert_eq!(run_result.build, ["add", "use"]);
    assert_eq!(
        run_result.after,
        after_map(&[("add", &[]), ("other", &[]), ("use", &["add"])])
    );
    // Applied afterwards, it cannot have blocked anything.
    let run_result = run(
        text,
        &[use_edit.clone(), other.clone(), add.clone()],
        &["2"],
    )?;
    assert_eq!(run_result.build, ["use"]);
    assert_eq!(
        run_result.after,
        after_map(&[("add", &[]), ("other", &[]), ("use", &[])])
    );
    let run_result = run(text, &[add, other, use_edit], &["3"])?;
    assert_eq!(run_result.build, ["other"]);
    Ok(())
}

#[test]
fn edit_that_removes_a_duplicate_can_unblock_a_later_edit() -> TestResult {
    let free = ed("free", "a two", "a one");
    let use_edit = ed("use", "two", "2");
    let run_result = run("a two\nb two", &[free, use_edit], &["2"])?;
    assert_eq!(run_result.build, ["free", "use"]);
    assert_eq!(
        run_result.after,
        after_map(&[("free", &[]), ("use", &["free"])])
    );
    Ok(())
}

#[test]
fn duplicate_that_never_goes_away_needs_no_other_edit() -> TestResult {
    let edits = [ed("use", "two", "2"), ed("other", "red", "blue")];
    let (sites, rows) = footprints(
        &json!("two two\nred"),
        &Value::Array(edits.to_vec()),
        &json!("a.md"),
    )?;
    assert_eq!(sites, json!(["1", "2"]));
    assert_eq!(
        rows[0],
        json!({"id": "use", "reads": [], "guard": [], "writes": []})
    );
    let run_result = run("two two\nred", &edits, &["1"])?;
    assert_eq!(run_result.build, Vec::<String>::new());
    Ok(())
}

#[test]
fn possibly_absent_anchor_and_unsupported_text_use_the_full_build() -> TestResult {
    for (text, last) in [
        ("one\nred", ed("use", "one", "1")),
        ("one\nred", ed("use", "missing", "1")),
        ("zone\nred\nz", ed("use", "z\nred", "1")),
        ("one z\nred", ed("use", "z", "a\\b")),
        ("one\rz\nred", ed("use", "z", "1")),
    ] {
        let run_result = run(
            text,
            &[ed("other", "red", "blue"), ed("gone", "one", "zero"), last],
            &["2"],
        )?;
        assert_eq!(run_result.build, ["other", "gone", "use"], "text {text:?}");
        // A carriage return in the text makes every edit unknown; the other
        // cases leave only the possibly-absent anchor unknown.
        let unknown = strings(&run_result.result["unknown_edits"], "missing unknown edits")?;
        assert!(unknown.contains(&"use".to_owned()), "text {text:?}");
        assert_eq!(
            run_result.after.get("use"),
            Some(&vec!["other".to_owned(), "gone".to_owned()]),
            "text {text:?}"
        );
        if text.contains('\r') {
            assert_eq!(unknown, ["other", "gone", "use"], "text {text:?}");
        } else {
            assert_eq!(unknown, ["use"], "text {text:?}");
        }
    }
    Ok(())
}

#[test]
fn an_edit_after_an_unknown_one_is_unknown() -> TestResult {
    let (_, rows) = footprints(
        &json!("one\nred"),
        &json!([ed("m", "missing", "1"), ed("other", "red", "blue")]),
        &json!("a.txt"),
    )?;
    let guards: Vec<Value> = rows.iter().map(|row| row["guard"].clone()).collect();
    assert_eq!(guards, [json!("unknown"), json!("unknown")]);
    Ok(())
}

#[test]
fn too_many_possible_texts_are_unknown() -> TestResult {
    let edits: Vec<Value> = "abcdefgh"
        .chars()
        .map(|character| {
            ed(
                &character.to_string(),
                &character.to_string(),
                &character.to_uppercase().to_string(),
            )
        })
        .collect();
    let (_, rows) = footprints(&json!("abcdefgh"), &Value::Array(edits), &json!("a.txt"))?;
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row["guard"] != json!("unknown"),
            (1_usize << index) <= MAX_TEXTS,
            "row {index}"
        );
    }
    Ok(())
}

#[test]
fn whole_file_validation_can_block_or_enable_a_later_edit() -> TestResult {
    for filename in [
        "settings.toml",
        "config.JSON",
        "db.yaml",
        "db.yml",
        "unknown",
    ] {
        for replacement in ["gamma", "alpha"] {
            let result = replace_plan(
                &json!(filename),
                &json!("alpha = 1\nbeta = 2\n"),
                &json!([ed("a", "alpha", "gamma"), ed("b", "beta", replacement)]),
                &json!([{"id": "line-two", "reads": ["2"]}]),
            )?;
            assert_eq!(
                result["full_build_required"],
                json!(true),
                "{filename} {replacement}"
            );
            assert_eq!(
                result["unknown_edits"],
                json!(["a", "b"]),
                "{filename} {replacement}"
            );
            assert_eq!(
                result["applicability"][1],
                json!({"edit": "b", "after": ["a"]}),
                "{filename} {replacement}"
            );
        }
    }
    Ok(())
}

#[test]
fn footprints_report_line_guards_and_single_anchor_writes() -> TestResult {
    let (sites, rows) = footprints(
        &json!("one\ntwo\nred"),
        &json!([ed("add", "one", "two"), ed("use", "two", "2")]),
        &json!("a.txt"),
    )?;
    assert_eq!(sites, json!(["1", "2", "3"]));
    assert_eq!(
        rows[0],
        json!({"id": "add", "reads": [], "guard": [], "writes": ["1"]})
    );
    assert_eq!(
        rows[1],
        json!({"id": "use", "reads": [], "guard": ["1"], "writes": ["1", "2"]})
    );
    // Uppercase extensions count as plain text; carriage returns never do.
    let (_, upper) = footprints(
        &json!("one\nred"),
        &json!([ed("a", "one", "1")]),
        &json!("NOTES.MD"),
    )?;
    assert_eq!(upper[0]["guard"], json!([]));
    let (_, carriage) = footprints(
        &json!("one\r\nred"),
        &json!([ed("a", "one", "1")]),
        &json!("plain.txt"),
    )?;
    assert_eq!(carriage[0]["guard"], json!("unknown"));
    // Empty text is one line; a trailing newline adds an empty final line.
    let (sites, _) = footprints(&json!(""), &json!([ed("a", "x", "y")]), &json!("a.txt"))?;
    assert_eq!(sites, json!(["1"]));
    let (sites, _) = footprints(&json!("a\n"), &json!([ed("a", "x", "y")]), &json!("a.txt"))?;
    assert_eq!(sites, json!(["1", "2"]));
    Ok(())
}

#[test]
fn cli_reports_a_plan_only() -> TestResult {
    let data = json!({
        "filename": "sample.txt",
        "text": "one\ntwo",
        "edits": [ed("a", "one", "two"), ed("b", "two", "2")],
        "requirements": [
            {"id": "r", "reads": ["2"]},
            {"id": "size", "reads": "shared-budget"}
        ]
    });
    let files = BTreeMap::from([("panel.json".to_owned(), serde_json::to_vec(&data)?)]);
    let outcome = run_with_transport(
        &["replace-plan".to_owned(), "panel.json".to_owned()],
        &MemoryTransport { files },
    );
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    assert!(outcome.stdout.ends_with('\n'));
    let report = parse_unique(&outcome.stdout)?;
    assert_eq!(report["decision"], json!("plan_only"));
    assert_eq!(report["builds"][0]["edits"], json!(["a", "b"]));
    // The printed plan is exactly what the library call returns.
    let direct = replace_plan(
        &data["filename"],
        &data["text"],
        &data["edits"],
        &data["requirements"],
    )?;
    assert_eq!(report, direct);

    let mut missing = data.clone();
    if let Some(object) = missing.as_object_mut() {
        object.remove("filename");
    }
    let mut blank = data.clone();
    blank["filename"] = json!("");
    let mut numeric = data.clone();
    numeric["text"] = json!(1);
    let mut identical = data.clone();
    identical["edits"] = json!([ed("a", "one", "one")]);
    let mut whitespace = data.clone();
    whitespace["edits"] = json!([ed("a", " ", "x")]);
    let mut none = data.clone();
    none["edits"] = json!([]);
    let mut missing_site = data.clone();
    missing_site["requirements"] = json!([{"id": "r", "reads": ["3"]}]);
    for bad in [
        missing,
        blank,
        numeric,
        identical,
        whitespace,
        none,
        missing_site,
        json!([]),
    ] {
        let files = BTreeMap::from([("panel.json".to_owned(), serde_json::to_vec(&bad)?)]);
        let outcome = run_with_transport(
            &["replace-plan".to_owned(), "panel.json".to_owned()],
            &MemoryTransport { files },
        );
        assert_eq!(outcome.exit_code, 2, "panel {bad}");
        assert_eq!(outcome.stdout, "", "panel {bad}");
    }
    let outcome = run_with_transport(
        &["replace-plan".to_owned(), "missing.json".to_owned()],
        &MemoryTransport {
            files: BTreeMap::new(),
        },
    );
    assert_eq!(outcome.exit_code, 2);
    assert_eq!(outcome.stdout, "");
    Ok(())
}
