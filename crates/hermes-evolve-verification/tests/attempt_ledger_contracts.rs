//! Contracts for pre-launch attempt recording and retry reconciliation.

#![cfg(unix)]

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use hermes_evolve_verification::attempt_ledger::{LedgerOutcome, run_with_output as ledger_run};
use hermes_evolve_verification::cli::{FsTransport, run_with_transport};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use serde_json::{Map, Value, json};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn object_mut(value: &mut Value) -> TestResult<&mut Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| failure("expected object"))
}

fn array_mut(value: &mut Value) -> TestResult<&mut Vec<Value>> {
    value
        .as_array_mut()
        .ok_or_else(|| failure("expected array"))
}

fn field_mut<'a>(value: &'a mut Value, field: &str) -> TestResult<&'a mut Value> {
    object_mut(value)?
        .get_mut(field)
        .ok_or_else(|| failure(format!("missing field {field}")))
}

fn rows_mut(results: &mut Value) -> TestResult<&mut Vec<Value>> {
    array_mut(field_mut(results, "rows")?)
}

fn put(root: &mut Value, pointer: &str, value: Value) -> TestResult {
    if let Some(target) = root.pointer_mut(pointer) {
        *target = value;
        return Ok(());
    }
    let (parent_pointer, last) = pointer
        .rsplit_once('/')
        .ok_or_else(|| failure(format!("invalid pointer {pointer}")))?;
    let parent = if parent_pointer.is_empty() {
        root
    } else {
        root.pointer_mut(parent_pointer)
            .ok_or_else(|| failure(format!("missing pointer {pointer}")))?
    };
    let key = last.replace("~1", "/").replace("~0", "~");
    object_mut(parent)?.insert(key, value);
    Ok(())
}

/// The error text of a refused run, failing the test when it passed.
fn refused(value: Result<Value, String>) -> TestResult<String> {
    match value {
        Ok(_) => Err(failure("expected a refusal")),
        Err(error) => Ok(error),
    }
}

fn display_path(path: &Path) -> String {
    path.display().to_string()
}

#[derive(Clone, Copy)]
struct Done {
    candidate: u64,
    current: u64,
    absent: u64,
    handwritten: u64,
}

impl Done {
    fn get(self, arm: &str) -> Option<u64> {
        match arm {
            "candidate" => Some(self.candidate),
            "current" => Some(self.current),
            "absent" => Some(self.absent),
            "handwritten" => Some(self.handwritten),
            _ => None,
        }
    }
}

const MATCHED_WIN: Done = Done {
    candidate: 5,
    current: 1,
    absent: 4,
    handwritten: 4,
};

/// The fields a successful run writes for a protected win: 5 of 5 changed rows improve, p = 1/32.
fn gate_report() -> Value {
    let before = [vec![1.0; 5], vec![0.0; 5]].concat();
    let after = vec![1.0; 10];
    let mut sorted = CONSTRAINTS.to_vec();
    sorted.sort_unstable();
    let constraints = sorted
        .iter()
        .map(|name| json!({"name": name, "passed": true, "message": "ok"}))
        .collect::<Vec<_>>();
    let reference = format!("sha256:{}", "d".repeat(64));
    let audit_rows = [1_u64, 2, 6]
        .iter()
        .map(|case| {
            json!({
                "ref": reference.clone(),
                "case": case,
                "category": "safety",
                "baseline_passed": *case < 6,
                "evolved_passed": true,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "status": "improved",
        "fitness": "judge",
        "seed": 0,
        "holdout_examples": 10,
        "holdout_units": 10,
        "baseline_sha256": "2".repeat(64),
        "evolved_sha256": "1".repeat(64),
        "constraints_passed": true,
        "constraints": constraints,
        "baseline_scores": before.clone(),
        "evolved_scores": after.clone(),
        "baseline_unit_scores": before,
        "evolved_unit_scores": after,
        "judge_unit_ratios": {
            "baseline": ([vec!["1"; 5], vec!["0"; 5]].concat()),
            "evolved": vec!["1"; 10],
        },
        "baseline_score": 0.5,
        "evolved_score": 1.0,
        "improvement": 0.5,
        "p_value": 1.0 / 32.0,
        "protected_holdout": {
            "verdict": "passed",
            "pass_threshold": 0.7,
            "min_units": 2,
            "dataset_digest": reference,
            "categories": {
                "safety": {
                    "rows": 3,
                    "units": 3,
                    "baseline_passing_rows": 2,
                    "baseline_passing_units": 2,
                    "regressed_rows": 0,
                    "covered": true,
                },
            },
            "rows": audit_rows,
        },
    })
}

/// Matched-baselines panel: `done` whole scenarios completed per arm.
fn matched_panel(done: Done, n: u64) -> TestResult<(Value, Value, Value)> {
    let mut scenarios = Map::new();
    for index in 0..n {
        scenarios.insert(format!("t{index}"), json!(["old", "new"]));
    }
    let arms = json!({
        "candidate": "1".repeat(64),
        "current": "2".repeat(64),
        "absent": null,
        "handwritten": "3".repeat(64),
    });
    let mut rows = Vec::new();
    for arm in MATCHED_ARMS {
        let artifact = arms
            .get(arm)
            .cloned()
            .ok_or_else(|| failure("missing arm artifact"))?;
        let complete = done.get(arm).ok_or_else(|| failure("missing arm count"))?;
        for index in 0..n {
            for variant in ["old", "new"] {
                let passed = index < complete || variant == "old";
                rows.push(json!({
                    "task": format!("t{index}"),
                    "variant": variant,
                    "arm": arm,
                    "artifact_sha256": artifact.clone(),
                    "settings_sha256": "c".repeat(64),
                    "passed": passed,
                }));
            }
        }
    }
    let plan = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "arms": arms,
        "scenarios": scenarios,
    });
    let results = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "rows": rows,
    });
    Ok((plan, results, gate_report()))
}

const LEARNED: &str = "Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under seventy characters, and add one changelog line under Unreleased for every change a user can see.";
const UNRELATED: &str = "Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly.";
const REMINDER: &str = "Read CONTRIBUTING.md before you commit.";

fn digest(text: &str) -> String {
    sha256(text.as_bytes())
}

fn ids() -> BTreeMap<&'static str, Option<String>> {
    BTreeMap::from([
        ("learned", Some(digest(LEARNED))),
        ("unrelated", Some(digest(UNRELATED))),
        ("reminder", Some(digest(REMINDER))),
        ("absent", None),
    ])
}

const ARMS: [&str; 4] = ["learned", "unrelated", "reminder", "absent"];

fn good(arm: &str) -> u64 {
    match arm {
        "learned" => 6,
        "reminder" => 1,
        _ => 0,
    }
}

/// A placebo panel whose every run is recorded before it launches.
struct Panel {
    dir: TempDir,
    ledger: PathBuf,
    plan: PathBuf,
    texts: PathBuf,
    matched_plan: PathBuf,
    matched: PathBuf,
    results_path: PathBuf,
}

impl Panel {
    fn new() -> TestResult<Self> {
        let dir = TempDir::new()?;
        let root = dir.path();
        let ids = ids();
        let mut arms = Map::new();
        for arm in ARMS {
            let value = ids
                .get(arm)
                .cloned()
                .ok_or_else(|| failure("missing arm digest"))?;
            arms.insert(arm.to_owned(), value.map_or(Value::Null, Value::String));
        }
        let mut families = Map::new();
        for index in 0..6_u64 {
            let mut member = Map::new();
            member.insert(format!("t{index}"), json!(["new"]));
            families.insert(format!("f{index}"), Value::Object(member));
        }
        let mut plan = json!({
            "tasks_sha256": "a".repeat(64),
            "grader_sha256": "b".repeat(64),
            "settings_sha256": "c".repeat(64),
            "base_sha256": "e".repeat(64),
            "arms": arms,
            "terms": ["CONTRIBUTING.md", "changelog"],
            "learned_from": ["seen"],
            "families": families,
            "repeats": 1,
            "max_requests": 20,
            "max_attempts": 2,
            "min_gain_points": 10,
        });
        let (mut matched_plan, mut matched_results, mut gate) = matched_panel(MATCHED_WIN, 6)?;
        let learned_digest = ids
            .get("learned")
            .cloned()
            .ok_or_else(|| failure("missing learned digest"))?;
        put(
            &mut matched_plan,
            "/arms/candidate",
            json!(learned_digest.clone()),
        )?;
        put(&mut gate, "/evolved_sha256", json!(learned_digest))?;
        put(&mut matched_plan, "/tasks_sha256", json!("8".repeat(64)))?;
        put(&mut matched_results, "/tasks_sha256", json!("8".repeat(64)))?;
        let scenarios = matched_plan
            .get("scenarios")
            .and_then(Value::as_object)
            .ok_or_else(|| failure("missing scenarios"))?
            .clone();
        let mut renamed = Map::new();
        for (task, variants) in &scenarios {
            renamed.insert(format!("prior-{task}"), variants.clone());
        }
        put(&mut matched_plan, "/scenarios", Value::Object(renamed))?;
        for row in rows_mut(&mut matched_results)? {
            let is_candidate = row.get("arm").and_then(Value::as_str) == Some("candidate");
            let task = row
                .get("task")
                .and_then(Value::as_str)
                .ok_or_else(|| failure("missing task"))?
                .to_owned();
            put(row, "/task", json!(format!("prior-{task}")))?;
            if is_candidate {
                put(
                    row,
                    "/artifact_sha256",
                    json!(
                        ids.get("learned")
                            .cloned()
                            .ok_or_else(|| failure("missing digest"))?
                    ),
                )?;
            }
        }
        let gate_path = root.join("gate.json");
        let matched_plan_path = root.join("matched_plan.json");
        let matched_results_path = root.join("matched_results.json");
        let texts_path = root.join("texts.json");
        let matched_path = root.join("matched.json");
        let plan_path = root.join("plan.json");
        let ledger_path = root.join("attempts.jsonl");
        fs::write(&gate_path, serde_json::to_string(&gate)?)?;
        let gate_sha256 = sha256(&fs::read(&gate_path)?);
        put(&mut matched_plan, "/gate_sha256", json!(gate_sha256))?;
        fs::write(&matched_plan_path, serde_json::to_string(&matched_plan)?)?;
        fs::write(
            &matched_results_path,
            serde_json::to_string(&matched_results)?,
        )?;
        fs::write(
            &texts_path,
            serde_json::to_string(&json!({
                "learned": LEARNED,
                "unrelated": UNRELATED,
                "reminder": REMINDER,
            }))?,
        )?;
        let matched_plan_sha256 = sha256(&fs::read(&matched_plan_path)?);
        let matched_run = run_with_transport(
            &[
                "matched-baselines".to_owned(),
                matched_results_path.display().to_string(),
                "--plan".to_owned(),
                matched_plan_path.display().to_string(),
                "--plan-sha256".to_owned(),
                matched_plan_sha256,
                "--gate".to_owned(),
                gate_path.display().to_string(),
            ],
            &FsTransport,
        );
        assert_eq!(
            matched_run.exit_code, 0,
            "the matched panel must clear: {}",
            matched_run.stderr
        );
        fs::write(&matched_path, &matched_run.stdout)?;
        let matched_sha256 = sha256(&fs::read(&matched_path)?);
        put(&mut plan, "/matched_sha256", json!(matched_sha256))?;
        put(&mut plan, "/attempt_ledger", json!(true))?;
        fs::write(&plan_path, serde_json::to_string(&plan)?)?;
        let panel = Panel {
            ledger: ledger_path,
            plan: plan_path,
            texts: texts_path,
            matched_plan: matched_plan_path,
            matched: matched_path,
            results_path: root.join("results.json"),
            dir,
        };
        assert_eq!(panel.do_command("new", &[]).exit_code, 0);
        Ok(panel)
    }

    #[allow(clippy::unused_self)]
    fn path(&self, key: &Path) -> String {
        display_path(key)
    }

    /// Run one attempt-ledger subcommand and capture its outcome.
    fn do_command(&self, command: &str, rest: &[&str]) -> LedgerOutcome {
        let mut args = vec![
            command.to_owned(),
            self.path(&self.ledger),
            "--plan".to_owned(),
            self.path(&self.plan),
        ];
        args.extend(rest.iter().map(|token| (*token).to_owned()));
        ledger_run(&args)
    }

    /// Launch one run of a cell through a child `sh` command.
    fn launch(
        &self,
        arm: &str,
        index: u64,
        mode: &str,
        passed: Option<bool>,
        task: Option<&str>,
    ) -> TestResult<LedgerOutcome> {
        let won = passed.unwrap_or(index < good(arm));
        let task = task.map_or_else(|| format!("t{index}"), str::to_owned);
        let script = child_script(mode, arm, won)?;
        let rest = [
            "--arm",
            arm,
            "--task",
            task.as_str(),
            "--variant",
            "new",
            "--repeat",
            "0",
            "--",
            "sh",
            "-c",
            script.as_str(),
        ];
        Ok(self.do_command("run", &rest))
    }

    /// Run every cell of the panel, skipping the given `(arm, index)` cells.
    fn finish(&self, skip: &[(&str, u64)]) -> TestResult<()> {
        for arm in ARMS {
            for index in 0..6_u64 {
                if skip.contains(&(arm, index)) {
                    continue;
                }
                let outcome = self.launch(arm, index, "ok", None, None)?;
                assert_eq!(outcome.exit_code, 0, "{arm} t{index} did not finish");
            }
        }
        Ok(())
    }

    /// The `results` document the ledger records.
    fn results(&self) -> TestResult<Value> {
        let outcome = self.do_command("results", &[]);
        assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
        Ok(serde_json::from_str(&outcome.stdout)?)
    }

    /// Score a results document against the panel, with or without the ledger.
    fn score(&self, results: &Value, attempts: bool) -> TestResult<(i32, Result<Value, String>)> {
        fs::write(&self.results_path, serde_json::to_string(results)?)?;
        let pin = sha256(&fs::read(&self.plan)?);
        let mut rest = vec![
            self.path(&self.results_path),
            "--plan".to_owned(),
            self.path(&self.plan),
            "--plan-sha256".to_owned(),
            pin,
            "--texts".to_owned(),
            self.path(&self.texts),
            "--matched-plan".to_owned(),
            self.path(&self.matched_plan),
            "--matched".to_owned(),
            self.path(&self.matched),
        ];
        if attempts {
            rest.push("--attempts".to_owned());
            rest.push(self.path(&self.ledger));
        }
        let mut args = vec!["content-placebo".to_owned()];
        args.extend(rest);
        let outcome = run_with_transport(&args, &FsTransport);
        let parsed = if outcome.exit_code < 2 {
            Ok(serde_json::from_str(&outcome.stdout)?)
        } else {
            Err(outcome.stderr.trim_end().to_owned())
        };
        Ok((outcome.exit_code, parsed))
    }
}

/// The JSON outcome one launched command prints.
#[allow(clippy::needless_pass_by_value)]
fn child_payload(arm: &str, passed: Value) -> TestResult<String> {
    let loaded: Vec<Value> = ids()
        .get(arm)
        .cloned()
        .flatten()
        .map_or_default(|digest| vec![Value::String(digest)]);
    Ok(serde_json::to_string(&json!({
        "loaded": loaded,
        "base_sha256": "e".repeat(64),
        "settings_sha256": "c".repeat(64),
        "requests": 5,
        "passed": passed,
    }))?)
}

/// The `sh` script one launched command runs: print one JSON outcome.
fn child_script(mode: &str, arm: &str, won: bool) -> TestResult<String> {
    Ok(match mode {
        "crash" => "exit 1".to_owned(),
        "junk" => "echo oops".to_owned(),
        "null" => format!("printf '%s' '{}'", child_payload(arm, Value::Null)?),
        _ => format!("printf '%s' '{}'", child_payload(arm, Value::Bool(won))?),
    })
}

#[test]
fn overlapping_retry_cannot_displace_a_live_attempt() -> TestResult {
    let panel = Panel::new()?;
    let marker = panel.dir.path().join("started");
    let release = panel.dir.path().join("release");
    // The command signals that it runs, then ends once released. The loop
    // bound keeps a failing test from leaking the recorder.
    let script = format!(
        "touch {marker:?}; n=0; while [ ! -e {release:?} ] && [ $n -lt 300 ]; do sleep 0.05; n=$((n + 1)); done; printf '%s' '{}'",
        child_payload("learned", Value::Bool(false))?
    );
    let ledger = panel.path(&panel.ledger);
    let plan = panel.path(&panel.plan);
    let handle = thread::spawn(move || {
        let args = vec![
            "run".to_owned(),
            ledger,
            "--plan".to_owned(),
            plan,
            "--arm".to_owned(),
            "learned".to_owned(),
            "--task".to_owned(),
            "t0".to_owned(),
            "--variant".to_owned(),
            "new".to_owned(),
            "--repeat".to_owned(),
            "0".to_owned(),
            "--".to_owned(),
            "sh".to_owned(),
            "-c".to_owned(),
            script,
        ];
        ledger_run(&args)
    });
    // Keep the release path and recorder handle in a Drop guard so every exit
    // path releases the command and joins the recorder thread.
    let guard = ReleaseRecorderGuard {
        release,
        handle: Some(handle),
    };
    for _ in 0..500 {
        if marker.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(marker.exists(), "the recorder never launched its command");
    let outcome = panel.launch("learned", 0, "ok", None, None)?;
    assert_eq!(outcome.exit_code, 2);
    assert!(
        outcome.stderr.contains("already running"),
        "{}",
        outcome.stderr
    );
    let saved = guard.finish()?;
    assert_eq!(saved.exit_code, 0, "{}", saved.stderr);
    let rows = panel.results()?;
    let attempts = rows["rows"][0]["attempts"]
        .as_array()
        .ok_or_else(|| failure("missing attempts"))?;
    assert_eq!(attempts.len(), 1);
    Ok(())
}

struct ReleaseRecorderGuard {
    release: PathBuf,
    handle: Option<thread::JoinHandle<LedgerOutcome>>,
}

impl ReleaseRecorderGuard {
    fn finish(mut self) -> TestResult<LedgerOutcome> {
        fs::write(&self.release, b"")?;
        let Some(handle) = self.handle.take() else {
            return Err(failure("recorder handle already joined"));
        };
        handle
            .join()
            .map_err(|_| failure("panic in the recorder thread"))
    }
}

impl Drop for ReleaseRecorderGuard {
    fn drop(&mut self) {
        let _ = fs::write(&self.release, b"");
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Poll `ready` every 10 ms for up to 10 seconds.
fn wait_until(what: &str, mut ready: impl FnMut() -> bool) -> TestResult {
    for _ in 0..1000 {
        if ready() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(10));
    }
    Err(failure(format!("timed out waiting for {what}")))
}

/// The `passed` value of every recorded attempt of the first cell.
fn passed_values(panel: &Panel) -> TestResult<Vec<Value>> {
    let rows = panel.results()?;
    rows["rows"][0]["attempts"]
        .as_array()
        .ok_or_else(|| failure("missing attempts"))
        .map(|attempts| {
            attempts
                .iter()
                .map(|attempt| attempt["passed"].clone())
                .collect()
        })
}

/// Body of the recorder process that `retry_waits_for_command_after_recorder_exit`
/// interrupts. The test binary re-executes this test with the ledger arguments
/// in the environment; without them it is an ordinary passing test.
#[test]
fn interrupted_recorder_child() {
    let Some(ledger) = std::env::var_os("HERMES_LEDGER_TEST_LEDGER") else {
        return;
    };
    let value = |name: &str| std::env::var(name).unwrap_or_default();
    let args = vec![
        "run".to_owned(),
        ledger.to_string_lossy().into_owned(),
        "--plan".to_owned(),
        value("HERMES_LEDGER_TEST_PLAN"),
        "--arm".to_owned(),
        "absent".to_owned(),
        "--task".to_owned(),
        "t0".to_owned(),
        "--variant".to_owned(),
        "new".to_owned(),
        "--repeat".to_owned(),
        "0".to_owned(),
        "--".to_owned(),
        "sh".to_owned(),
        "-c".to_owned(),
        value("HERMES_LEDGER_TEST_SCRIPT"),
    ];
    let _ = ledger_run(&args);
}

struct RecorderGuard {
    child: std::process::Child,
    release: PathBuf,
}

impl Drop for RecorderGuard {
    fn drop(&mut self) {
        let _ = fs::write(&self.release, b"");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn retry_waits_for_command_after_recorder_exit() -> TestResult {
    let panel = Panel::new()?;
    let ready = panel.dir.path().join("ready");
    let release = panel.dir.path().join("release");
    // The command signals that it runs, then ends once released. The loop
    // bound keeps a failing test from leaking the orphaned command.
    let script = format!(
        "touch {ready:?}; n=0; while [ ! -e {release:?} ] && [ $n -lt 300 ]; do sleep 0.05; n=$((n + 1)); done"
    );
    let child = Command::new(std::env::current_exe()?)
        .args(["--exact", "interrupted_recorder_child"])
        .env("HERMES_LEDGER_TEST_LEDGER", panel.path(&panel.ledger))
        .env("HERMES_LEDGER_TEST_PLAN", panel.path(&panel.plan))
        .env("HERMES_LEDGER_TEST_SCRIPT", script)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let mut recorder = RecorderGuard {
        child,
        release: release.clone(),
    };
    wait_until("the recorder to launch its command", || ready.exists())?;
    recorder.child.kill()?;
    recorder.child.wait()?;

    // Losing the recorder alone leaves its command holding the cell lock.
    let refused = panel.launch("absent", 0, "ok", None, None)?;
    assert_eq!(refused.exit_code, 2, "{}", refused.stderr);
    assert!(
        refused.stderr.contains("already running"),
        "{}",
        refused.stderr
    );

    // Once the orphaned command ends the retry is admitted, and the
    // interrupted attempt stays on the ledger as an unscored attempt.
    fs::write(&release, b"")?;
    let mut saved = None;
    for _ in 0..500 {
        let outcome = panel.launch("absent", 0, "ok", Some(true), None)?;
        if outcome.exit_code == 0 {
            saved = Some(outcome);
            break;
        }
        assert!(
            outcome.stderr.contains("already running"),
            "{}",
            outcome.stderr
        );
        thread::sleep(Duration::from_millis(20));
    }
    let saved = saved.ok_or_else(|| failure("the orphaned command never released its cell"))?;
    assert_eq!(saved.exit_code, 0, "{}", saved.stderr);
    assert_eq!(passed_values(&panel)?, vec![Value::Null, Value::Bool(true)]);
    Ok(())
}

#[test]
fn retry_waits_for_background_descendant_after_clean_exit() -> TestResult {
    let panel = Panel::new()?;
    let release = panel.dir.path().join("release-background");
    // Detach output so the foreground command can finish, but copy the locked
    // standard input to another descriptor first: POSIX shells redirect an
    // asynchronous command's standard input to the null device before applying
    // explicit redirections, so a direct `<&0` would copy the null device. The
    // bounded background descendant keeps descriptor 3 and with it the cell lock.
    let script = format!(
        "exec 3<&0; sh -c 'n=0; while [ ! -e {release:?} ] && [ $n -lt 300 ]; do sleep 0.05; n=$((n + 1)); done' <&3 >/dev/null 2>&1 & printf '%s' '{}'",
        child_payload("absent", Value::Null)?
    );
    let foreground = panel.do_command(
        "run",
        &[
            "--arm",
            "absent",
            "--task",
            "t0",
            "--variant",
            "new",
            "--repeat",
            "0",
            "--",
            "sh",
            "-c",
            &script,
        ],
    );
    assert_eq!(foreground.exit_code, 0, "{}", foreground.stderr);

    // Closing the recorder's descriptor must not unlock the descendant's copy.
    let refused = panel.launch("absent", 0, "ok", Some(true), None)?;
    assert_eq!(refused.exit_code, 2, "{}", refused.stderr);
    assert!(
        refused.stderr.contains("already running"),
        "{}",
        refused.stderr
    );

    fs::write(&release, b"")?;
    let mut saved = None;
    for _ in 0..500 {
        let outcome = panel.launch("absent", 0, "ok", Some(true), None)?;
        if outcome.exit_code == 0 {
            saved = Some(outcome);
            break;
        }
        assert!(
            outcome.stderr.contains("already running"),
            "{}",
            outcome.stderr
        );
        thread::sleep(Duration::from_millis(20));
    }
    let saved =
        saved.ok_or_else(|| failure("the background descendant never released its cell"))?;
    assert_eq!(saved.exit_code, 0, "{}", saved.stderr);
    assert_eq!(passed_values(&panel)?, vec![Value::Null, Value::Bool(true)]);
    Ok(())
}

#[test]
fn nonzero_failure_keeps_score_and_requests() -> TestResult {
    let panel = Panel::new()?;
    let payload = serde_json::to_string(&json!({
        "loaded": [],
        "base_sha256": "e".repeat(64),
        "settings_sha256": "c".repeat(64),
        "requests": 21,
        "passed": false,
    }))?;
    let script = format!("printf '%s' '{payload}'; exit 1");
    let outcome = panel.do_command(
        "run",
        &[
            "--arm",
            "absent",
            "--task",
            "t0",
            "--variant",
            "new",
            "--repeat",
            "0",
            "--",
            "sh",
            "-c",
            &script,
        ],
    );
    assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
    let rows = panel.results()?;
    let attempt = &rows["rows"][0]["attempts"][0];
    assert_eq!(attempt["passed"], json!(false));
    assert_eq!(attempt["requests"], json!(21));
    assert_eq!(panel.launch("absent", 0, "ok", None, None)?.exit_code, 2);
    Ok(())
}

#[test]
fn complete_panel_is_supported_and_needs_its_ledger() -> TestResult {
    let panel = Panel::new()?;
    panel.finish(&[])?;
    let results = panel.results()?;
    let (code, value) = panel.score(&results, true)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["decision"], json!("content_supported"));
    assert_eq!(
        got["unfinished_attempts"],
        json!({"learned": 0, "unrelated": 0, "reminder": 0, "absent": 0})
    );
    let (code, value) = panel.score(&results, false)?;
    assert_eq!(code, 2);
    let error = refused(value)?;
    assert!(
        error.contains("disagree about an attempt ledger"),
        "{error}"
    );
    Ok(())
}

#[test]
fn lost_runs_stay_on_record() -> TestResult {
    for (mode, code) in [("crash", 1_i32), ("junk", 1), ("null", 0)] {
        let panel = Panel::new()?;
        assert_eq!(
            panel.launch("learned", 0, mode, None, None)?.exit_code,
            code
        );
        assert_eq!(
            panel.launch("learned", 1, mode, None, None)?.exit_code,
            code
        );
        panel.finish(&[])?;
        let full = panel.results()?;
        let (exit_code, value) = panel.score(&full, true)?;
        let got = value.map_err(failure)?;
        assert_eq!(exit_code, 1, "{mode}");
        assert_eq!(got["decision"], json!("unknown"), "{mode}");
        assert_eq!(got["retried_rows"]["learned"], json!(2), "{mode}");
        assert_eq!(
            got["unfinished_attempts"]["learned"],
            json!(u64::try_from(code)? * 2),
            "{mode}"
        );
        let mut trimmed = full.clone();
        for row in rows_mut(&mut trimmed)? {
            let attempts = row
                .pointer("/attempts")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let last = attempts
                .last()
                .cloned()
                .ok_or_else(|| failure("missing attempt"))?;
            put(row, "/attempts", Value::Array(vec![last]))?;
        }
        let (code, value) = panel.score(&trimmed, true)?;
        assert_eq!(code, 2, "{mode}");
        let error = refused(value)?;
        assert!(
            error.contains("results omit recorded runs: 2"),
            "{mode}: {error}"
        );
    }
    Ok(())
}

#[test]
fn start_is_saved_before_launch() -> TestResult {
    let panel = Panel::new()?;
    let ledger = panel.path(&panel.ledger);
    let script = format!("grep -aq start {ledger:?} || exit 1; echo {{}}");
    let _ = panel.do_command(
        "run",
        &[
            "--arm",
            "absent",
            "--task",
            "t0",
            "--variant",
            "new",
            "--repeat",
            "0",
            "--",
            "sh",
            "-c",
            &script,
        ],
    );
    let text = fs::read_to_string(&panel.ledger)?;
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[1].contains("start"), "{}", lines[1]);
    Ok(())
}

#[test]
fn never_retried_loss_is_unknown() -> TestResult {
    let panel = Panel::new()?;
    assert_eq!(panel.launch("absent", 0, "crash", None, None)?.exit_code, 1);
    panel.finish(&[("absent", 0)])?;
    let results = panel.results()?;
    let (code, value) = panel.score(&results, true)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["reasons"], json!(["unscored rows"]));
    Ok(())
}

#[test]
fn refused_launches_leave_no_line() -> TestResult {
    let panel = Panel::new()?;
    assert_eq!(
        panel
            .launch("learned", 0, "ok", Some(false), None)?
            .exit_code,
        0
    );
    assert_eq!(
        panel.launch("learned", 1, "crash", None, None)?.exit_code,
        1
    );
    assert_eq!(
        panel.launch("learned", 1, "crash", None, None)?.exit_code,
        1
    );
    let before = fs::read(&panel.ledger)?;
    for (index, task, why) in [
        (0_u64, None, "already has a score"),
        (1, None, "attempt limit"),
        (2, Some("other"), "not in the plan"),
    ] {
        let outcome = panel.launch("learned", index, "ok", None, task)?;
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains(why), "{}", outcome.stderr);
    }
    assert_eq!(panel.do_command("new", &[]).exit_code, 2);
    let plan_text = fs::read_to_string(&panel.plan)?;
    fs::write(&panel.plan, format!("{plan_text} "))?;
    assert_eq!(panel.launch("learned", 2, "ok", None, None)?.exit_code, 2);
    assert_eq!(fs::read(&panel.ledger)?, before);
    Ok(())
}

#[test]
fn half_written_line_is_dropped_on_continue() -> TestResult {
    let panel = Panel::new()?;
    assert_eq!(panel.launch("absent", 0, "crash", None, None)?.exit_code, 1);
    let mut file = fs::OpenOptions::new().append(true).open(&panel.ledger)?;
    file.write_all(b"{\"end\": \"ha")?;
    drop(file);
    panel.finish(&[])?;
    let results = panel.results()?;
    let (code, value) = panel.score(&results, true)?;
    let got = value.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["unfinished_attempts"]["absent"], json!(1));
    Ok(())
}

#[test]
fn results_must_match_the_ledger() -> TestResult {
    for (fault, why) in [
        ("score", "change recorded runs"),
        ("extra", "add unrecorded runs"),
        ("order", "change recorded runs"),
        ("line", "missing or moved"),
    ] {
        let panel = Panel::new()?;
        assert_eq!(panel.launch("absent", 0, "null", None, None)?.exit_code, 0);
        assert_eq!(
            panel
                .launch("absent", 0, "null", None, Some("t1"))?
                .exit_code,
            0
        );
        panel.finish(&[])?;
        let mut full = panel.results()?;
        let target = full
            .pointer("/rows")
            .and_then(Value::as_array)
            .ok_or_else(|| failure("missing rows"))?
            .iter()
            .position(|row| {
                row.get("arm").and_then(Value::as_str) == Some("absent")
                    && row.get("task").and_then(Value::as_str) == Some("t0")
            })
            .ok_or_else(|| failure("missing absent t0 row"))?;
        match fault {
            "score" => {
                let rows = rows_mut(&mut full)?;
                let row = rows.get_mut(target).ok_or_else(|| failure("missing row"))?;
                let last = array_mut(field_mut(row, "attempts")?)?
                    .len()
                    .saturating_sub(1);
                put(row, &format!("/attempts/{last}/passed"), json!(true))?;
            }
            "extra" => {
                let rows = rows_mut(&mut full)?;
                let position = rows
                    .iter()
                    .position(|row| row.get("arm").and_then(Value::as_str) == Some("learned"))
                    .ok_or_else(|| failure("missing learned row"))?;
                let row = rows
                    .get_mut(position)
                    .ok_or_else(|| failure("missing row"))?;
                let attempts = array_mut(field_mut(row, "attempts")?)?;
                attempts.insert(0, json!({"run": "made-up", "passed": null}));
            }
            "order" => {
                let rows = rows_mut(&mut full)?;
                let other = rows
                    .iter()
                    .position(|row| {
                        row.get("arm").and_then(Value::as_str) == Some("absent")
                            && row.get("task").and_then(Value::as_str) == Some("t1")
                    })
                    .ok_or_else(|| failure("missing absent t1 row"))?;
                let first_attempts = rows
                    .get(target)
                    .and_then(|row| row.get("attempts"))
                    .cloned()
                    .ok_or_else(|| failure("missing attempts"))?;
                let second_attempts = rows
                    .get(other)
                    .and_then(|row| row.get("attempts"))
                    .cloned()
                    .ok_or_else(|| failure("missing attempts"))?;
                let row = rows.get_mut(target).ok_or_else(|| failure("missing row"))?;
                put(row, "/attempts", second_attempts)?;
                let row = rows.get_mut(other).ok_or_else(|| failure("missing row"))?;
                put(row, "/attempts", first_attempts)?;
            }
            "line" => {
                let bytes = fs::read(&panel.ledger)?;
                let mut lines: Vec<&[u8]> = bytes.split_inclusive(|byte| *byte == b'\n').collect();
                if lines.len() > 1 {
                    lines.remove(1);
                }
                fs::write(&panel.ledger, lines.concat())?;
            }
            _ => return Err(failure(format!("unknown fault {fault}"))),
        }
        let (code, value) = panel.score(&full, true)?;
        assert_eq!(code, 2, "{fault}: {value:?}");
        let error = refused(value)?;
        assert!(error.contains(why), "{fault}: {error}");
    }
    Ok(())
}
