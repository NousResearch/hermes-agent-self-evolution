//! Command contracts for compaction-cost verification.

#![allow(clippy::too_many_lines, clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use hermes_evolve_factory::gzip::{gzip_compress, inflate_gzip};
use hermes_evolve_verification::compaction_cost::run_with_output;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::json::parse_unique;
use serde_json::{Value, json};
use tempfile::tempdir;

const STOCK: [(u64, u64); 4] = [(100, 0), (200, 100), (300, 200), (80, 20)];
const MATCHED: [(u64, u64); 4] = [(90, 0), (170, 90), (250, 170), (70, 20)];
const SOONER: [(u64, u64); 4] = [(90, 0), (170, 90), (250, 170), (60, 20)];

fn calls(pairs: &[(u64, u64)]) -> Value {
    json!(
        pairs
            .iter()
            .enumerate()
            .map(|(round, (inp, cached))| json!({
                "k": "main", "q": round, "inp": inp, "cached": cached, "out": 5
            }))
            .collect::<Vec<_>>()
    )
}

fn summary(sizes: &[u64]) -> Value {
    json!(
        sizes
            .iter()
            .map(|inp| json!({"k": "sum", "q": 3, "inp": inp, "cached": 0, "out": 7}))
            .collect::<Vec<_>>()
    )
}

/// Fixture knobs mirroring the upstream `pair()` helper.
#[derive(Clone)]
struct PairSpec {
    family: String,
    seed: i64,
    window: i64,
    stock: Vec<(u64, u64)>,
    matched: Vec<(u64, u64)>,
    natural: Vec<(u64, u64)>,
    stock_sums: Vec<u64>,
    sums: Vec<u64>,
}

impl Default for PairSpec {
    fn default() -> Self {
        Self {
            family: "mixed".to_owned(),
            seed: 1,
            window: 1000,
            stock: STOCK.to_vec(),
            matched: MATCHED.to_vec(),
            natural: SOONER.to_vec(),
            stock_sums: vec![250],
            sums: vec![200],
        }
    }
}

impl PairSpec {
    fn stock(&mut self, stock: Vec<(u64, u64)>) -> &mut Self {
        self.stock = stock;
        self
    }

    fn matched(&mut self, matched: Vec<(u64, u64)>) -> &mut Self {
        self.matched = matched;
        self
    }

    fn natural(&mut self, natural: Vec<(u64, u64)>) -> &mut Self {
        self.natural = natural;
        self
    }

    fn sums(&mut self, sums: Vec<u64>) -> &mut Self {
        self.sums = sums;
        self
    }

    fn rows(&self) -> Vec<Value> {
        let stock_row = json!({
            "arm": "raw", "family": self.family, "seed": self.seed,
            "rep": 0, "window": self.window, "trigger": self.window / 2,
            "T": i64::try_from(self.stock.len()).unwrap() - 1, "asked": 2, "ok": true,
            "failed": 0,
            "requests_sent": self.stock.len(), "summaries_sent": self.stock_sums.len(),
            "cuts": vec![json!([3, 9, 2]); self.stock_sums.len()],
            "sums": summary(&self.stock_sums),
            "led": {"raw": calls(&self.stock), "small": calls(&self.matched)}
        });
        let candidate_row = json!({
            "arm": "small", "family": self.family, "seed": self.seed,
            "rep": 0, "window": self.window, "trigger": self.window / 2,
            "T": i64::try_from(self.stock.len()).unwrap() - 1, "asked": 2, "ok": true,
            "failed": 0,
            "requests_sent": self.natural.len(), "summaries_sent": self.sums.len(),
            "cuts": vec![json!([3, 9, 2]); self.sums.len()],
            "sums": summary(&self.sums),
            "led": {"small": calls(&self.natural)}
        });
        vec![stock_row, candidate_row]
    }
}

fn sessions_of(rows: &[Value]) -> Vec<(i64, String, i64, i64)> {
    let mut seen: BTreeSet<(i64, String, i64, i64)> = BTreeSet::new();
    for row in rows {
        seen.insert((
            row["window"].as_i64().unwrap(),
            row["family"].as_str().unwrap().to_owned(),
            row["seed"].as_i64().unwrap(),
            row["rep"].as_i64().unwrap(),
        ));
    }
    seen.into_iter().collect()
}

fn write_ledgers(dir: &Path, rows: &[Value], zipped: bool) -> Vec<String> {
    let mut paths = Vec::new();
    for (index, part) in [chunk(rows, 0), chunk(rows, 1)].into_iter().enumerate() {
        let data = part.join("\n") + "\n";
        let name = if zipped {
            format!("{index}.jsonl.gz")
        } else {
            format!("{index}.jsonl")
        };
        let path = dir.join(name);
        let bytes = if zipped {
            gzip_compress(data.as_bytes(), 9).unwrap()
        } else {
            data.into_bytes()
        };
        fs::write(&path, bytes).unwrap();
        paths.push(path.display().to_string());
    }
    paths
}

/// Every second row starting at `offset`, as JSON Lines text.
fn chunk(rows: &[Value], offset: usize) -> Vec<String> {
    rows.iter()
        .skip(offset)
        .step_by(2)
        .map(|row| serde_json::to_string(row).unwrap())
        .collect()
}

/// Run one case and return the exit code with the parsed report or stderr.
fn run_case(
    dir: &Path,
    rows: &[Value],
    zipped: bool,
    sha: Option<&str>,
    changes: Option<&Value>,
) -> (i32, Result<Value, String>) {
    let sessions = sessions_of(rows);
    let mut plan = json!({
        "stock": "raw", "candidate": "small",
        "prices": {"base": {"read": 0.1, "new": 1, "summary": 1}},
        "minimum_saving": 0.05,
        "sessions": sessions
    });
    if let Some(changes) = changes {
        for (key, value) in changes.as_object().unwrap() {
            plan[key.as_str()] = value.clone();
        }
    }
    let raw = serde_json::to_vec(&plan).unwrap();
    fs::write(dir.join("plan.json"), &raw).unwrap();
    let paths = write_ledgers(dir, rows, zipped);
    let mut args: Vec<String> = vec![dir.join("plan.json").display().to_string()];
    args.extend(paths);
    args.push("--sha256".to_owned());
    args.push(sha.unwrap_or(&sha256(&raw)).to_owned());
    let outcome = run_with_output(&args);
    if outcome.exit_code < 2 {
        (
            outcome.exit_code,
            Ok(parse_unique(outcome.stdout.trim()).unwrap()),
        )
    } else {
        (outcome.exit_code, Err(outcome.stderr))
    }
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

fn pair() -> Vec<Value> {
    PairSpec::default().rows()
}

#[test]
fn missing_charges_are_not_savings() {
    for loss in ["final", "summary", "retry", "round", "counter"] {
        let dir = tempdir().unwrap();
        let mut rows = pair();
        let own = &mut rows[1];
        match loss {
            "final" => {
                own["led"]["small"].as_array_mut().unwrap().pop();
            }
            "summary" => {
                own["sums"].as_array_mut().unwrap().clear();
            }
            "retry" => {
                own["requests_sent"] = json!(5);
            }
            "round" => {
                own["led"]["small"][2]["q"] = json!(1);
            }
            _ => {
                own.as_object_mut().unwrap().remove("summaries_sent");
            }
        }
        let (code, _) = run_case(dir.path(), &rows, false, None, None);
        assert_eq!(code, 2, "{loss} must be refused");
    }
}

#[test]
fn retry_and_extra_summary_need_not_match_stock() {
    let dir = tempdir().unwrap();
    let mut rows = pair();
    let own = &mut rows[1];
    own["led"]["small"]
        .as_array_mut()
        .unwrap()
        .push(json!({"k": "re", "q": 3, "inp": 60, "cached": 60, "out": 4}));
    own["requests_sent"] = json!(5);
    own["sums"]
        .as_array_mut()
        .unwrap()
        .push(json!({"k": "sum", "q": 2, "inp": 5, "cached": 0, "out": 2}));
    own["summaries_sent"] = json!(2);
    let (code, result) = run_case(dir.path(), &rows, false, None, None);
    assert_eq!(code, 0);
    let result = result.unwrap();
    assert_eq!(result["decision"], json!("cheaper_in_model"));
}

#[test]
fn net_input_cost_splits_into_smaller_requests_and_moved_compaction() {
    for zipped in [false, true] {
        let dir = tempdir().unwrap();
        let (code, result) = run_case(dir.path(), &pair(), zipped, None, None);
        assert_eq!(code, 0);
        let result = result.unwrap();
        assert_eq!(result["decision"], json!("cheaper_in_model"));
        let window = &result["prices"]["base"]["1000"];
        // stock 32 + 360 + 250 = 642; repriced 28 + 300 + 250; own 28 + 290 + 200
        assert!(close(number(&window["change"]), -124.0 / 642.0));
        assert!(close(number(&window["matched_change"]), -64.0 / 642.0));
        assert!(close(number(&window["shift_change"]), -60.0 / 642.0));
        for (part, expected) in [
            ("matched_reads", -4.0),
            ("matched_new", -60.0),
            ("shift_reads", 0.0),
            ("shift_new", -10.0),
            ("shift_summary", -50.0),
        ] {
            assert!(
                close(number(&window["parts"][part]) * 642.0, expected),
                "part {part}"
            );
        }
        assert_eq!(
            result["windows"]["1000"]["compactions"],
            json!({"stock": 1, "candidate": 1})
        );
    }
}

#[test]
fn delayed_compaction_can_cost_more_than_smaller_requests_save() {
    let dir = tempdir().unwrap();
    let mut spec = PairSpec::default();
    let mut stock = STOCK.to_vec();
    stock.extend(std::iter::repeat_n((80, 80), 40));
    let mut matched = MATCHED.to_vec();
    matched.extend(std::iter::repeat_n((70, 70), 40));
    let mut natural = SOONER[..3].to_vec();
    natural.extend(std::iter::repeat_n((250, 250), 41));
    spec.stock(stock)
        .matched(matched)
        .natural(natural)
        .sums(vec![]);
    let (code, result) = run_case(dir.path(), &spec.rows(), false, None, None);
    assert_eq!(code, 1);
    let result = result.unwrap();
    assert_eq!(result["decision"], json!("hold"));
    let window = &result["prices"]["base"]["1000"];
    assert!(close(number(&window["matched_change"]), -104.0 / 962.0));
    assert!(close(number(&window["change"]), (1301.0 - 962.0) / 962.0));
}

#[test]
fn a_large_family_gain_cannot_hide_another_family_loss() {
    let dir = tempdir().unwrap();
    let dear = [(100, 0), (200, 100), (300, 200), (100, 20)];
    let research = |seed: i64| {
        PairSpec {
            family: "research".to_owned(),
            seed,
            ..Default::default()
        }
        .rows()
    };
    let mut coding = PairSpec {
        family: "coding".to_owned(),
        ..Default::default()
    };
    coding.natural(dear.to_vec());
    coding.sums(vec![250]);
    let mut rows = research(1);
    rows.extend(research(2));
    rows.extend(research(3));
    rows.extend(coding.rows());
    let (code, result) = run_case(dir.path(), &rows, false, None, None);
    assert_eq!(code, 1);
    let result = result.unwrap();
    let window = &result["prices"]["base"]["1000"];
    assert!(close(
        number(&window["families"]["coding"]["change"]),
        20.0 / 642.0
    ));
    assert_eq!(window["families"]["research"]["sessions"], json!(3));
    // Families are weighted equally, not sessions.
    assert!(close(
        number(&window["change"]),
        (20.0 - 124.0) / 2.0 / 642.0
    ));
    assert!(number(&window["change"]) < -0.05);
    let joined = result["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        joined.contains("coding"),
        "reasons mention coding: {joined}"
    );
}

#[test]
fn windows_are_separate_and_reused_sessions_count_once() {
    let dir = tempdir().unwrap();
    let mut second = PairSpec {
        window: 2000,
        ..Default::default()
    };
    second.natural(STOCK.to_vec());
    second.sums(vec![250]);
    let mut rows = pair();
    rows.extend(second.rows());
    let (code, result) = run_case(dir.path(), &rows, false, None, None);
    assert_eq!(code, 1);
    let result = result.unwrap();
    assert_eq!(result["distinct_sessions"], json!(1));
    assert_eq!(result["session_window_pairs"], json!(2));
    assert!(number(&result["prices"]["base"]["1000"]["change"]) < -0.05);
    assert_eq!(number(&result["prices"]["base"]["2000"]["change"]), 0.0);
}

#[test]
fn stock_against_itself_is_zero_and_holds() {
    let dir = tempdir().unwrap();
    let mut spec = PairSpec::default();
    spec.matched(STOCK.to_vec());
    spec.natural(STOCK.to_vec());
    spec.sums(vec![250]);
    let (code, result) = run_case(dir.path(), &spec.rows(), false, None, None);
    assert_eq!(code, 1);
    let result = result.unwrap();
    let window = &result["prices"]["base"]["1000"];
    assert_eq!(number(&window["change"]), 0.0);
    for part in [
        "matched_reads",
        "matched_new",
        "shift_reads",
        "shift_new",
        "shift_summary",
    ] {
        assert_eq!(window["parts"][part].as_f64(), Some(0.0));
    }
}

#[test]
fn every_price_set_must_clear() {
    let dir = tempdir().unwrap();
    let mut spec = PairSpec::default();
    spec.natural(STOCK.to_vec());
    spec.sums(vec![200]);
    let rows = spec.rows();
    assert_eq!(run_case(dir.path(), &rows, false, None, None).0, 0);
    let (code, result) = run_case(
        dir.path(),
        &rows,
        false,
        None,
        Some(&json!({
            "prices": {
                "base": {"read": 0.1, "new": 1, "summary": 1},
                "free_summary": {"read": 0.1, "new": 1, "summary": 0}
            }
        })),
    );
    assert_eq!(code, 1);
    let result = result.unwrap();
    assert_ne!(
        result["reasons"].as_array().unwrap().as_slice(),
        &[] as &[Value]
    );
    for reason in result["reasons"].as_array().unwrap() {
        let text = reason.as_str().unwrap();
        assert!(text.contains("free_summary"), "unexpected reason: {text}");
    }
}

fn damage(name: &str, rows: &mut Vec<Value>) {
    match name {
        "missing run" => {
            rows.truncate(rows.len() - 1);
        }
        "duplicate run" => {
            let copy = rows.clone();
            rows.extend(copy);
        }
        "failed run" => {
            rows[1]["ok"] = json!(false);
        }
        "lost facts" => {
            rows[1]["failed"] = json!(1);
        }
        "other work" => {
            rows[1]["T"] = json!(5);
        }
        "other trigger" => {
            rows[1]["trigger"] = json!(1);
        }
        "no repriced ledger" => {
            rows[0]["led"].as_object_mut().unwrap().remove("small");
        }
        "misaligned repriced ledger" => {
            rows[0]["led"]["small"].as_array_mut().unwrap().pop();
        }
        "warm start" => {
            rows[1]["led"]["small"][0]["cached"] = json!(1);
        }
        "reads above previous request" => {
            rows[1]["led"]["small"][1]["cached"] = json!(91);
        }
        "reads above request" => {
            rows[1]["led"]["small"][3]["inp"] = json!(60);
            rows[1]["led"]["small"][3]["cached"] = json!(61);
        }
        "boolean count" => {
            rows[1]["led"]["small"][0]["inp"] = json!(true);
        }
        "missing counter" => {
            rows[1]["led"]["small"][1]
                .as_object_mut()
                .unwrap()
                .remove("cached");
        }
        _ => {
            rows[1]["led"]["small"] = json!([]);
        }
    }
}

#[test]
fn incomparable_ledgers_are_refused() {
    let names = [
        "missing run",
        "duplicate run",
        "failed run",
        "lost facts",
        "other work",
        "other trigger",
        "no repriced ledger",
        "misaligned repriced ledger",
        "warm start",
        "reads above previous request",
        "reads above request",
        "boolean count",
        "missing counter",
        "empty ledger",
    ];
    for name in names {
        let dir = tempdir().unwrap();
        let mut rows = pair();
        damage(name, &mut rows);
        let (code, error) = run_case(dir.path(), &rows, false, None, None);
        assert_eq!(code, 2, "{name} must be refused");
        assert!(
            error.unwrap_err().contains("integrity failure"),
            "{name} must report an integrity failure"
        );
    }
}

#[test]
fn invalid_plans_are_refused() {
    let cases: Vec<Value> = vec![
        json!({"sessions": []}),
        json!({"sessions": [[1000, "mixed", 1, 0], [1000, "mixed", 1, 0]]}),
        json!({"sessions": [[1000, "mixed", 9, 0]]}),
        json!({"prices": {}}),
        json!({"prices": {"base": {"read": -1, "new": 1, "summary": 1}}}),
        json!({"prices": {"base": {"read": 1}}}),
        json!({"candidate": "raw"}),
        json!({"minimum_saving": -1}),
        json!({"extra": 1}),
    ];
    for changes in cases {
        let dir = tempdir().unwrap();
        let (code, error) = run_case(dir.path(), &pair(), false, None, Some(&changes));
        assert_eq!(code, 2, "plan {changes} must be refused");
        assert!(error.unwrap_err().contains("integrity failure"));
    }
    let dir = tempdir().unwrap();
    let wrong_digest = "0".repeat(64);
    let (code, error) = run_case(dir.path(), &pair(), false, Some(&wrong_digest), None);
    assert_eq!(code, 2);
    assert!(error.unwrap_err().contains("integrity failure"));
}

#[test]
fn nan_price_is_refused() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let sessions = sessions_of(&rows);
    let plan_text = format!(
        "{{\"stock\":\"raw\",\"candidate\":\"small\",\"minimum_saving\":0.05,\
         \"prices\":{{\"base\":{{\"read\":0.1,\"new\":NaN,\"summary\":1}}}},\
         \"sessions\":{}}}",
        serde_json::to_string(&json!(sessions)).unwrap()
    );
    let raw = plan_text.into_bytes();
    fs::write(dir.path().join("plan.json"), &raw).unwrap();
    let paths = write_ledgers(dir.path(), &rows, false);
    let mut args: Vec<String> = vec![dir.path().join("plan.json").display().to_string()];
    args.extend(paths);
    args.push("--sha256".to_owned());
    args.push(sha256(&raw));
    let outcome = run_with_output(&args);
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("integrity failure"));
}

#[test]
fn cut_files_are_refused_not_scored() {
    let dir = tempdir().unwrap();
    let (code, _) = run_case(dir.path(), &pair(), true, None, None);
    assert_eq!(code, 0);
    let plan = dir.path().join("plan.json");
    let raw = fs::read(&plan).unwrap();
    let digest = sha256(&raw);
    let whole = fs::read(dir.path().join("1.jsonl.gz")).unwrap();
    let text = inflate_gzip(&whole, None).output;
    let bad_files = [
        whole[..whole.len() - 20].to_vec(),
        text[..text.len() - 20].to_vec(),
        Vec::new(),
        [whole[..12].to_vec(), vec![0xff_u8; 20]].concat(),
    ];
    for bad in bad_files {
        let path = dir.path().join("bad");
        fs::write(&path, &bad).unwrap();
        let args: Vec<String> = [
            plan.display().to_string(),
            dir.path().join("0.jsonl.gz").display().to_string(),
            path.display().to_string(),
            "--sha256".to_owned(),
            digest.clone(),
        ]
        .into();
        let outcome = run_with_output(&args);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("integrity failure"));
    }
}

fn default_plan(rows: &[Value]) -> Value {
    json!({
        "stock": "raw", "candidate": "small",
        "prices": {"base": {"read": 0.1, "new": 1, "summary": 1}},
        "minimum_saving": 0.05,
        "sessions": sessions_of(rows)
    })
}

fn jsonl(rows: &[Value]) -> Vec<u8> {
    rows.iter()
        .map(|row| serde_json::to_string(row).unwrap() + "\n")
        .collect::<String>()
        .into_bytes()
}

/// Run one case with hand-written ledger files and an optional digest.
fn invoke(
    dir: &Path,
    plan: &Value,
    files: &[(&str, Vec<u8>)],
    sha: Option<&str>,
) -> (i32, String, String) {
    let raw = serde_json::to_vec(plan).unwrap();
    fs::write(dir.join("plan.json"), &raw).unwrap();
    let mut args: Vec<String> = vec![dir.join("plan.json").display().to_string()];
    for (name, bytes) in files {
        fs::write(dir.join(name), bytes).unwrap();
        args.push(dir.join(name).display().to_string());
    }
    args.push("--sha256".to_owned());
    args.push(sha.map_or_else(|| sha256(&raw), str::to_owned));
    let outcome = run_with_output(&args);
    (outcome.exit_code, outcome.stdout, outcome.stderr)
}

/// Minimal deflate bit writer for crafting a gzip decompression bomb.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    count: u32,
}

impl BitWriter {
    fn push_bit(&mut self, bit: bool) {
        if bit {
            self.current |= 1 << self.count;
        }
        self.count += 1;
        if self.count == 8 {
            self.bytes.push(self.current);
            self.current = 0;
            self.count = 0;
        }
    }

    fn lsb(&mut self, value: u32, count: u32) {
        for index in 0..count {
            self.push_bit((value >> index) & 1 == 1);
        }
    }

    fn code(&mut self, value: u32, count: u32) {
        for index in (0..count).rev() {
            self.push_bit((value >> index) & 1 == 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.bytes.push(self.current);
        }
        self.bytes
    }
}

/// Build a gzip member of maximum-length matches that inflates past the cap.
fn gzip_bomb(matches: usize) -> Vec<u8> {
    let mut bits = BitWriter::default();
    bits.push_bit(true);
    bits.lsb(1, 2);
    for byte in *b"abc" {
        bits.code(0x30 + u32::from(byte), 8);
    }
    for _ in 0..matches {
        bits.code(0xc5, 8);
        bits.code(0, 5);
    }
    bits.code(0, 7);
    let mut member = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
    member.extend_from_slice(&bits.finish());
    member.extend_from_slice(&[0_u8; 8]);
    member
}

#[test]
fn decompression_bomb_is_refused_not_read() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    // 3 + 258 x 260200 decompressed bytes far exceeds the 64 MiB read bound,
    // while the compressed member stays well below the plain file bound.
    let bomb = gzip_bomb(260_200);
    let (code, _, stderr) = invoke(dir.path(), &plan, &[("bomb.jsonl.gz", bomb)], None);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("decompressed ledger exceeds"),
        "unexpected error: {stderr}"
    );
    assert!(stderr.contains("integrity failure"));
}

#[test]
fn malformed_rows_and_files_are_refused() {
    let rows = pair();
    let plan = default_plan(&rows);
    let mut no_arm = rows[0].clone();
    no_arm.as_object_mut().unwrap().remove("arm");
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (b"[1, 2]\n".to_vec(), "expected one run per line"),
        (vec![0xff, 0xfe, b'\n'], "invalid JSON row"),
        (
            b"{\"arm\": \"raw\", \"arm\": \"raw\"}\n".to_vec(),
            "invalid JSON row",
        ),
        (jsonl(&[no_arm]), "missing run arm"),
        (Vec::new(), "empty ledger"),
    ];
    for (bytes, expected) in cases {
        let dir = tempdir().unwrap();
        let (code, _, stderr) = invoke(dir.path(), &plan, &[("runs.jsonl", bytes)], None);
        assert_eq!(code, 2);
        assert!(stderr.contains(expected), "expected {expected} in {stderr}");
        assert!(stderr.contains("integrity failure"));
    }
}

#[test]
fn missing_ledger_file_is_refused() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    let raw = serde_json::to_vec(&plan).unwrap();
    fs::write(dir.path().join("plan.json"), &raw).unwrap();
    let args: Vec<String> = [
        dir.path().join("plan.json").display().to_string(),
        dir.path().join("absent.jsonl").display().to_string(),
        "--sha256".to_owned(),
        sha256(&raw),
    ]
    .into();
    let outcome = run_with_output(&args);
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("integrity failure"));
}

#[test]
fn multi_member_gzip_ledger_is_read() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    let first = serde_json::to_string(&rows[0]).unwrap() + "\n";
    let second = serde_json::to_string(&rows[1]).unwrap() + "\n";
    let combined = [
        gzip_compress(first.as_bytes(), 9).unwrap(),
        gzip_compress(second.as_bytes(), 9).unwrap(),
    ]
    .concat();
    let (code, stdout, _) = invoke(dir.path(), &plan, &[("runs.jsonl.gz", combined)], None);
    assert_eq!(code, 0);
    let result = parse_unique(stdout.trim()).unwrap();
    assert_eq!(result["decision"], json!("cheaper_in_model"));
}

#[test]
fn crlf_ledger_is_read() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    let text = rows
        .iter()
        .map(|row| serde_json::to_string(row).unwrap() + "\r\n")
        .collect::<String>();
    let (code, stdout, _) = invoke(
        dir.path(),
        &plan,
        &[("runs.jsonl", text.into_bytes())],
        None,
    );
    assert_eq!(code, 0);
    let result = parse_unique(stdout.trim()).unwrap();
    assert_eq!(result["decision"], json!("cheaper_in_model"));
}

#[test]
fn row_keys_match_plan_numbers_exactly() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    let mut float_rows = rows.clone();
    float_rows[0]["window"] = json!(1000.0);
    float_rows[1]["window"] = json!(1000.0);
    let (code, stdout, _) = invoke(
        dir.path(),
        &plan,
        &[("runs.jsonl", jsonl(&float_rows))],
        None,
    );
    assert_eq!(code, 0);
    let result = parse_unique(stdout.trim()).unwrap();
    assert_eq!(result["decision"], json!("cheaper_in_model"));
}

#[test]
fn non_scalar_row_key_is_refused() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    let mut list_rows = rows.clone();
    list_rows[0]["window"] = json!([1000]);
    list_rows[1]["window"] = json!([1000]);
    let (code, _, stderr) = invoke(
        dir.path(),
        &plan,
        &[("runs.jsonl", jsonl(&list_rows))],
        None,
    );
    assert_eq!(code, 2);
    assert!(stderr.contains("integrity failure"));
}

#[test]
fn argument_errors_are_refused() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let raw = serde_json::to_vec(&default_plan(&rows)).unwrap();
    fs::write(dir.path().join("plan.json"), &raw).unwrap();
    let plan_arg = dir.path().join("plan.json").display().to_string();
    let ledgers = write_ledgers(dir.path(), &rows, false);
    let no_digest: Vec<String> = [plan_arg.clone(), ledgers[0].clone(), ledgers[1].clone()].into();
    assert_eq!(run_with_output(&no_digest).exit_code, 2);
    let unknown: Vec<String> = [
        plan_arg.clone(),
        ledgers[0].clone(),
        ledgers[1].clone(),
        "--bogus".to_owned(),
        "x".to_owned(),
    ]
    .into();
    assert_eq!(run_with_output(&unknown).exit_code, 2);
    let no_ledger: Vec<String> = [plan_arg].into();
    assert_eq!(run_with_output(&no_ledger).exit_code, 2);
}

#[test]
fn concatenated_empty_gzip_members_are_decoded_in_linear_time() {
    let dir = tempdir().unwrap();
    let rows = pair();
    let plan = default_plan(&rows);
    let empty = gzip_compress(b"", 0).unwrap();
    let mut compressed = Vec::with_capacity(empty.len() * 2_001);
    for _ in 0..2_000 {
        compressed.extend_from_slice(&empty);
    }
    compressed.extend_from_slice(&gzip_compress(&jsonl(&rows), 0).unwrap());
    let (code, stdout, stderr) = invoke(dir.path(), &plan, &[("runs.jsonl.gz", compressed)], None);
    assert_eq!(code, 0, "{stderr}");
    let result = parse_unique(stdout.trim()).unwrap();
    assert_eq!(result["decision"], json!("cheaper_in_model"));
}

#[test]
fn large_integral_float_does_not_alias_i64_max_session_key() {
    let dir = tempdir().unwrap();
    let int_window = i64::MAX;
    let float_window = 9_223_372_036_854_775_808.0_f64;
    let int_rows = PairSpec {
        window: int_window,
        ..Default::default()
    }
    .rows();
    let mut float_rows = PairSpec::default().rows();
    for row in &mut float_rows {
        row["window"] = json!(float_window);
        row["trigger"] = json!(4_611_686_018_427_387_903_i64);
    }
    let mut plan = default_plan(&int_rows);
    let mut rows = int_rows;
    rows.extend(float_rows);
    plan["sessions"] = json!([[int_window, "mixed", 1, 0], [float_window, "mixed", 1, 0],]);
    let (code, stdout, stderr) = invoke(dir.path(), &plan, &[("runs.jsonl", jsonl(&rows))], None);
    assert_ne!(code, 2, "{stderr}");
    let result = parse_unique(stdout.trim()).unwrap();
    assert_eq!(result["distinct_sessions"], json!(1));
    assert_eq!(result["session_window_pairs"], json!(2));
    assert!(result["windows"].get("9223372036854775807").is_some());
    assert_eq!(
        result["windows"]
            .as_object()
            .map_or(0, serde_json::Map::len),
        2
    );
}
