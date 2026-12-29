//! Contracts for selecting the best learned skill and confirming it on fresh
//! families.

#![cfg(unix)]
#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_verification::attempt_ledger::{LedgerOutcome, run_with_output as ledger_run};
use hermes_evolve_verification::cli::{CliOutcome, FsTransport, run_with_transport};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::rival_confirmation::SCOPE;
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use hermes_evolve_verification::util::MAX_DOCUMENT_BYTES;
use serde_json::{Map, Value, json};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

/// The error text of a refused run, failing the test when it passed.
fn refused(value: Result<Value, String>) -> TestResult<String> {
    match value {
        Ok(_) => Err(failure("expected a refusal")),
        Err(error) => Ok(error),
    }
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

/// Matched-baselines panel for one learned skill: prior-named scenarios and
/// a gate report about that same skill.
fn matched_panel(learned: &str) -> TestResult<(Value, Value, Value)> {
    let done = MATCHED_WIN;
    let mut scenarios = Map::new();
    for index in 0..6_u64 {
        scenarios.insert(format!("prior-t{index}"), json!(["old", "new"]));
    }
    let arms = json!({
        "candidate": learned,
        "current": "2".repeat(64),
        "absent": null,
        "handwritten": "3".repeat(64),
    });
    let mut rows = Vec::new();
    for arm in MATCHED_ARMS {
        let complete = done.get(arm).ok_or_else(|| failure("missing arm count"))?;
        for index in 0..6_u64 {
            for variant in ["old", "new"] {
                rows.push(json!({
                    "task": format!("prior-t{index}"),
                    "variant": variant,
                    "arm": arm,
                    "artifact_sha256": arms.get(arm).cloned().unwrap_or(Value::Null),
                    "settings_sha256": "c".repeat(64),
                    "passed": index < complete || variant == "old",
                }));
            }
        }
    }
    let plan = json!({
        "tasks_sha256": "8".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "arms": arms,
        "scenarios": scenarios,
    });
    let results = json!({
        "tasks_sha256": "8".repeat(64),
        "grader_sha256": "b".repeat(64),
        "rows": rows,
    });
    let mut gate = gate_report();
    if let Some(object) = gate.as_object_mut() {
        object.insert("evolved_sha256".to_owned(), json!(learned));
    }
    Ok((plan, results, gate))
}

const LEARNED: &str = "Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under seventy characters, and add one changelog line under Unreleased for every change a user can see.";
const UNRELATED: &str = "Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly.";
const REMINDER: &str = "Read CONTRIBUTING.md before you commit.";

fn digest(text: &str) -> String {
    sha256(text.as_bytes())
}

/// The placebo arms in report order.
const ARMS: [&str; 4] = ["learned", "unrelated", "reminder", "absent"];

/// The two rivals of a campaign, in listing order.
const NAMES: [&str; 2] = ["alpha", "beta"];
/// The word each rival's learned text keeps from the shared lesson.
const WORDS: [&str; 2] = ["seventy", "sixty"];

/// Selection families use tasks 0 to 5; confirmation uses 6 to 11.
const SELECT: [u64; 6] = [0, 1, 2, 3, 4, 5];
const CONFIRM: [u64; 6] = [6, 7, 8, 9, 10, 11];

fn pin(path: &Path) -> TestResult<String> {
    Ok(sha256(&fs::read(path)?))
}

/// One pinned campaign: two rival folders, their ledgers and their pin.
struct Campaign {
    dir: TempDir,
    root: PathBuf,
    order: Vec<String>,
    ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>>,
    origins: Option<Value>,
    pin: String,
}

impl Campaign {
    /// Build a sealed campaign with the given rival order.
    fn new(names: [&str; 2], words: [&str; 2]) -> TestResult<Self> {
        let dir = TempDir::new()?;
        let root = dir.path().join("campaign");
        let mut ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>> = BTreeMap::new();
        let mut order: Vec<String> = Vec::new();
        for (name, word) in names.iter().zip(words) {
            let here = root.join(*name);
            fs::create_dir_all(&here)?;
            let learned = LEARNED.replace("seventy", word);
            let texts = json!({
                "learned": learned,
                "unrelated": UNRELATED,
                "reminder": REMINDER,
            });
            let mut rival_ids: BTreeMap<&'static str, Option<String>> = BTreeMap::new();
            for arm in ["learned", "unrelated", "reminder"] {
                let text = texts.get(arm).and_then(Value::as_str).unwrap_or_default();
                rival_ids.insert(arm, Some(digest(text)));
            }
            rival_ids.insert("absent", None);
            ids.insert((*name).to_owned(), rival_ids.clone());
            order.push((*name).to_owned());
            let (mut matched_plan, matched_results, gate) = matched_panel(&digest(&learned))?;
            let gate_path = here.join("gate.json");
            fs::write(&gate_path, serde_json::to_string(&gate)?)?;
            if let Some(object) = matched_plan.as_object_mut() {
                object.insert("gate_sha256".to_owned(), json!(pin(&gate_path)?));
            }
            let matched_plan_path = here.join("matched-plan.json");
            fs::write(&matched_plan_path, serde_json::to_string(&matched_plan)?)?;
            fs::write(
                here.join("matched-results.json"),
                serde_json::to_string(&matched_results)?,
            )?;
            fs::write(here.join("texts.json"), serde_json::to_string(&texts)?)?;
            let matched_plan_sha256 = pin(&matched_plan_path)?;
            let outcome = run_with_transport(
                &[
                    "matched-baselines".to_owned(),
                    here.join("matched-results.json").display().to_string(),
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
                outcome.exit_code, 0,
                "the matched panel must clear: {}",
                outcome.stderr
            );
            let matched_path = here.join("matched.json");
            fs::write(&matched_path, &outcome.stdout)?;
            let matched_sha256 = pin(&matched_path)?;
            for (stage, indices) in [("select", &SELECT), ("confirm", &CONFIRM)] {
                let mut arms = Map::new();
                for arm in ARMS {
                    let artifact = rival_ids.get(arm).cloned().flatten();
                    arms.insert(arm.to_owned(), artifact.map_or(Value::Null, Value::String));
                }
                let mut families = Map::new();
                for index in indices {
                    let mut member = Map::new();
                    member.insert(format!("t{index}"), json!(["new"]));
                    families.insert(format!("f{index}"), Value::Object(member));
                }
                let mut plan = Map::new();
                plan.insert("tasks_sha256".to_owned(), json!(digest(stage)));
                plan.insert("grader_sha256".to_owned(), json!("b".repeat(64)));
                plan.insert("settings_sha256".to_owned(), json!("c".repeat(64)));
                plan.insert("matched_sha256".to_owned(), json!(matched_sha256.clone()));
                plan.insert("base_sha256".to_owned(), json!("e".repeat(64)));
                plan.insert("arms".to_owned(), Value::Object(arms));
                plan.insert("terms".to_owned(), json!(["CONTRIBUTING.md", "changelog"]));
                plan.insert("learned_from".to_owned(), json!(["seen"]));
                plan.insert("families".to_owned(), Value::Object(families));
                plan.insert("repeats".to_owned(), json!(1));
                plan.insert("max_requests".to_owned(), json!(20));
                plan.insert("max_attempts".to_owned(), json!(2));
                plan.insert("min_gain_points".to_owned(), json!(10));
                plan.insert("attempt_ledger".to_owned(), json!(true));
                fs::write(
                    here.join(format!("{stage}.json")),
                    serde_json::to_string(&Value::Object(plan))?,
                )?;
            }
        }
        let mut campaign = Campaign {
            dir,
            root,
            order,
            ids,
            origins: None,
            pin: String::new(),
        };
        campaign.seal()?;
        Ok(campaign)
    }

    /// Rewrite `campaign.json` from the plans on disk and pin it again.
    fn seal(&mut self) -> TestResult<()> {
        let path = self.root.join("campaign.json");
        let mut rivals = Vec::new();
        for name in &self.order {
            let mut entry = Map::new();
            entry.insert("name".to_owned(), json!(name.as_str()));
            for stage in ["select", "confirm"] {
                let digest = pin(&self.root.join(name).join(format!("{stage}.json")))?;
                entry.insert(format!("{stage}_sha256"), json!(digest));
            }
            rivals.push(Value::Object(entry));
        }
        let mut campaign = Map::new();
        campaign.insert("rivals".to_owned(), Value::Array(rivals));
        if let Some(origins) = &self.origins {
            campaign.insert("origins".to_owned(), origins.clone());
        }
        fs::write(&path, serde_json::to_string(&Value::Object(campaign))?)?;
        self.pin = pin(&path)?;
        Ok(())
    }

    /// Rewrite the named stage plans and reseal the campaign.
    fn edit(
        &mut self,
        change: impl Fn(&mut Value) -> TestResult,
        stages: &[&str],
        names: &[&str],
    ) -> TestResult<()> {
        for name in names {
            for stage in stages {
                let path = self.root.join(name).join(format!("{stage}.json"));
                let mut plan: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
                change(&mut plan)?;
                fs::write(&path, serde_json::to_string(&plan)?)?;
            }
        }
        self.seal()
    }

    /// Run one rival-confirmation subcommand and capture its outcome.
    fn do_cmd(&self, cmd: &str) -> (i32, Result<Value, String>) {
        run_rival_cmd(&self.root, &self.pin, cmd)
    }

    /// The rival names `campaign.json` lists, in serialized order.
    fn listed_names(&self) -> TestResult<Vec<String>> {
        let doc: Value =
            serde_json::from_str(&fs::read_to_string(self.root.join("campaign.json"))?)?;
        let rivals = doc
            .get("rivals")
            .and_then(Value::as_array)
            .ok_or_else(|| failure("missing rivals"))?;
        rivals
            .iter()
            .map(|entry| {
                entry
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| failure("missing rival name"))
                    .map(str::to_owned)
            })
            .collect()
    }

    /// Run one attempt-ledger subcommand on one rival's stage ledger.
    fn ledger(&self, cmd: &str, name: &str, stage: &str, rest: &[&str]) -> LedgerOutcome {
        let here = self.root.join(name);
        let mut args = vec![
            cmd.to_owned(),
            here.join(format!("{stage}.jsonl")).display().to_string(),
            "--plan".to_owned(),
            here.join(format!("{stage}.json")).display().to_string(),
        ];
        args.extend(rest.iter().map(|token| (*token).to_owned()));
        ledger_run(&args)
    }

    /// Launch one run of a cell through a child `sh` command.
    fn launch(
        &self,
        name: &str,
        stage: &str,
        arm: &str,
        task: &str,
        won: bool,
        mode: &str,
    ) -> TestResult<i32> {
        let artifact = self
            .ids
            .get(name)
            .and_then(|ids| ids.get(arm))
            .cloned()
            .flatten();
        let script = child_script(mode, artifact.as_deref(), won)?;
        let rest = [
            "--arm",
            arm,
            "--task",
            task,
            "--variant",
            "new",
            "--repeat",
            "0",
            "--",
            "sh",
            "-c",
            script.as_str(),
        ];
        Ok(self.ledger("run", name, stage, &rest).exit_code)
    }

    /// The learned arm passes its first `wins` families; the controls pass
    /// none. Skips the given `(arm, task index)` cells.
    fn fill(&self, name: &str, stage: &str, wins: u64, skip: &[(&str, u64)]) -> TestResult<()> {
        let indices: &[u64] = if stage == "select" { &SELECT } else { &CONFIRM };
        for arm in ARMS {
            for (position, index) in indices.iter().enumerate() {
                if skip.contains(&(arm, *index)) {
                    continue;
                }
                let won = arm == "learned" && u64::try_from(position)? < wins;
                assert_eq!(
                    self.launch(name, stage, arm, &format!("t{index}"), won, "ok")?,
                    0,
                    "{arm} t{index} did not finish"
                );
            }
        }
        Ok(())
    }

    /// Create both selection ledgers and fill them.
    fn screen(&self, alpha: u64, beta: u64) -> TestResult<()> {
        for (name, wins) in NAMES.into_iter().zip([alpha, beta]) {
            assert_eq!(self.ledger("new", name, "select", &[]).exit_code, 0);
            self.fill(name, "select", wins, &[])?;
        }
        Ok(())
    }

    /// The existing command, which knows nothing about the other rival or
    /// stage.
    fn old_scorer(
        &self,
        name: &str,
        stage: &str,
        results: Option<&Value>,
    ) -> TestResult<(i32, Result<Value, String>)> {
        let here = self.root.join(name);
        let results_doc = if let Some(doc) = results {
            doc.clone()
        } else {
            let outcome = self.ledger("results", name, stage, &[]);
            assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
            serde_json::from_str(&outcome.stdout)?
        };
        let results_path = here.join(format!("{stage}-results.json"));
        fs::write(&results_path, serde_json::to_string(&results_doc)?)?;
        let plan = here.join(format!("{stage}.json"));
        let args = vec![
            "content-placebo".to_owned(),
            results_path.display().to_string(),
            "--plan".to_owned(),
            plan.display().to_string(),
            "--plan-sha256".to_owned(),
            pin(&plan)?,
            "--texts".to_owned(),
            here.join("texts.json").display().to_string(),
            "--matched-plan".to_owned(),
            here.join("matched-plan.json").display().to_string(),
            "--matched".to_owned(),
            here.join("matched.json").display().to_string(),
            "--attempts".to_owned(),
            here.join(format!("{stage}.jsonl")).display().to_string(),
        ];
        let outcome = run_with_transport(&args, &FsTransport);
        let parsed = if outcome.exit_code < 2 {
            serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
        } else {
            Err(outcome.stderr.trim_end().to_owned())
        };
        Ok((outcome.exit_code, parsed))
    }
}

/// Run one rival-confirmation subcommand and capture its full outcome.
fn run_rival_raw(folder: &Path, pin: &str, cmd: &str) -> CliOutcome {
    let args = vec![
        "rival-confirmation".to_owned(),
        cmd.to_owned(),
        folder.display().to_string(),
        "--campaign-sha256".to_owned(),
        pin.to_owned(),
    ];
    run_with_transport(&args, &FsTransport)
}

/// Run one rival-confirmation subcommand against one campaign folder.
fn run_rival_cmd(folder: &Path, pin: &str, cmd: &str) -> (i32, Result<Value, String>) {
    let outcome = run_rival_raw(folder, pin, cmd);
    let parsed = if outcome.exit_code < 2 {
        serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    (outcome.exit_code, parsed)
}

/// The JSON outcome one launched command prints.
#[allow(clippy::needless_pass_by_value)]
fn child_payload(artifact: Option<&str>, passed: Value) -> TestResult<String> {
    let loaded: Vec<Value> = artifact.map_or_else(Vec::new, |digest| vec![json!(digest)]);
    Ok(serde_json::to_string(&json!({
        "loaded": loaded,
        "base_sha256": "e".repeat(64),
        "settings_sha256": "c".repeat(64),
        "requests": 5,
        "passed": passed,
    }))?)
}

/// The `sh` script one launched command runs: print one JSON outcome.
fn child_script(mode: &str, artifact: Option<&str>, won: bool) -> TestResult<String> {
    Ok(match mode {
        "crash" => "exit 1".to_owned(),
        "junk" => "echo oops".to_owned(),
        "null" => format!("printf '%s' '{}'", child_payload(artifact, Value::Null)?),
        _ => format!(
            "printf '%s' '{}'",
            child_payload(artifact, Value::Bool(won))?
        ),
    })
}

/// Drop the last complete line of a ledger.
fn drop_last_line(path: &Path) -> TestResult<()> {
    let raw = fs::read(path)?;
    let mut lines: Vec<&[u8]> = raw.split_inclusive(|byte| *byte == b'\n').collect();
    lines.pop();
    fs::write(path, lines.concat())?;
    Ok(())
}

/// Keep the header, drop the two lines of the first recorded attempt.
fn drop_first_attempt(path: &Path) -> TestResult<()> {
    let raw = fs::read(path)?;
    let lines: Vec<&[u8]> = raw.split_inclusive(|byte| *byte == b'\n').collect();
    let mut kept: Vec<&[u8]> = Vec::new();
    if let Some(header) = lines.first() {
        kept.push(header);
    }
    kept.extend(lines.iter().skip(3));
    fs::write(path, kept.concat())?;
    Ok(())
}

/// Copy a directory tree.
fn copy_tree(source: &Path, target: &Path) -> TestResult<()> {
    fs::create_dir_all(target)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let destination = target.join(entry.file_name());
        if file_type.is_dir() {
            copy_tree(&entry.path(), &destination)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), destination)?;
        }
    }
    Ok(())
}

/// Set one plan field.
fn set_field(plan: &mut Value, field: &str, value: Value) -> TestResult<()> {
    plan.as_object_mut()
        .ok_or_else(|| failure("expected object"))?
        .insert(field.to_owned(), value);
    Ok(())
}

/// Rename one family, keeping its members.
fn rename_family(old: &str, new: &str) -> impl Fn(&mut Value) -> TestResult {
    let old = old.to_owned();
    let new = new.to_owned();
    move |plan: &mut Value| {
        if let Some(families) = plan.get_mut("families").and_then(Value::as_object_mut) {
            let mut renamed = Map::new();
            for (family, members) in families.iter() {
                let key = if family == &old {
                    new.clone()
                } else {
                    family.clone()
                };
                renamed.insert(key, members.clone());
            }
            *families = renamed;
        }
        Ok(())
    }
}

/// Add one family of one task to a plan.
fn add_family(plan: &mut Value, family: &str, task: &str) -> TestResult<()> {
    let families = plan
        .get_mut("families")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| failure("missing families"))?;
    let mut member = Map::new();
    member.insert(task.to_owned(), json!(["new"]));
    families.insert(family.to_owned(), Value::Object(member));
    Ok(())
}

/// Give every family its own origin, except those named in `shared`.
fn label(camp: &mut Campaign, shared: &[(&str, &[&str])]) -> TestResult<()> {
    let prior: Value = serde_json::from_str(&fs::read_to_string(
        camp.root.join("alpha").join("matched-plan.json"),
    )?)?;
    let scenarios = prior
        .get("scenarios")
        .and_then(Value::as_object)
        .ok_or_else(|| failure("missing scenarios"))?;
    let mut families = Map::new();
    for name in std::iter::once("seen".to_owned()).chain(
        SELECT
            .iter()
            .chain(CONFIRM.iter())
            .map(|index| format!("f{index}")),
    ) {
        let labels: Vec<String> = match shared.iter().find(|(key, _)| name == **key) {
            Some((_, labels)) => labels.iter().map(|label| (*label).to_owned()).collect(),
            None => vec![format!("repo-{name}")],
        };
        families.insert(name, json!(labels));
    }
    let mut matched_tasks = Map::new();
    for task in scenarios.keys() {
        matched_tasks.insert(task.clone(), json!(["repo-prior"]));
    }
    camp.origins = Some(json!({
        "families": Value::Object(families),
        "matched_tasks": Value::Object(matched_tasks),
    }));
    camp.seal()
}

/// Drop the named keys from a copy of a report.
fn strip_keys(value: &Value, keys: &[&str]) -> Value {
    let mut copy = value.clone();
    if let Some(object) = copy.as_object_mut() {
        for key in keys {
            object.remove(*key);
        }
    }
    copy
}

/// Every incomplete origins change, as (label, expected fragment).
fn incomplete_origin_changes() -> Vec<(&'static str, &'static str)> {
    vec![
        ("drop_select_family", "exactly"),
        ("drop_confirm_family", "exactly"),
        ("drop_learned_family", "exactly"),
        ("drop_matched_task", "exactly"),
        ("extra_family", "exactly"),
        ("empty_labels", "f0 needs"),
        ("string_labels", "f0 needs"),
        ("uppercase_label", "f0 needs"),
        ("spaced_label", "f0 needs"),
        ("duplicate_labels", "f0 needs"),
        ("drop_matched_tasks", "must label"),
        ("clear", "must label"),
    ]
}

/// The `families` object of an origins document.
fn origin_families(origins: &mut Value) -> TestResult<&mut Map<String, Value>> {
    origins
        .get_mut("families")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| failure("missing families"))
}

/// Apply one incomplete origins change by label.
fn apply_origin_change(label: &str, origins: &mut Value) -> TestResult<()> {
    match label {
        "drop_select_family" => {
            origin_families(origins)?.remove("f0");
        }
        "drop_confirm_family" => {
            origin_families(origins)?.remove("f11");
        }
        "drop_learned_family" => {
            origin_families(origins)?.remove("seen");
        }
        "drop_matched_task" => {
            let tasks = origins
                .get_mut("matched_tasks")
                .and_then(Value::as_object_mut)
                .ok_or_else(|| failure("missing matched_tasks"))?;
            let last = tasks
                .keys()
                .next_back()
                .cloned()
                .ok_or_else(|| failure("missing matched task"))?;
            tasks.remove(&last);
        }
        "extra_family" => {
            origin_families(origins)?.insert("typo".to_owned(), json!(["a"]));
        }
        "empty_labels" => {
            origin_families(origins)?.insert("f0".to_owned(), json!([]));
        }
        "string_labels" => {
            origin_families(origins)?.insert("f0".to_owned(), json!("repo"));
        }
        "uppercase_label" => {
            origin_families(origins)?.insert("f0".to_owned(), json!(["Repo-f6"]));
        }
        "spaced_label" => {
            origin_families(origins)?.insert("f0".to_owned(), json!(["repo-f6 "]));
        }
        "duplicate_labels" => {
            origin_families(origins)?.insert("f0".to_owned(), json!(["a", "a"]));
        }
        "drop_matched_tasks" => {
            origins
                .as_object_mut()
                .ok_or_else(|| failure("expected an object"))?
                .remove("matched_tasks");
        }
        "clear" => {
            origins
                .as_object_mut()
                .ok_or_else(|| failure("expected an object"))?
                .clear();
        }
        _ => return Err(failure(format!("unknown origin change {label}"))),
    }
    Ok(())
}

/// Families whose task counts make close gains: 1, 3, 4, 5, 7 and 11 tasks.
fn close_gain_families() -> (Value, Vec<Vec<u64>>) {
    let sizes = [1_u64, 3, 4, 5, 7, 11];
    let mut tasks: Vec<Vec<u64>> = Vec::new();
    let mut families = Map::new();
    for (family_index, size) in (0_u64..).zip(sizes.iter()) {
        let mut member = Map::new();
        let mut family_tasks = Vec::new();
        for task in 0..*size {
            let id = 100 + 20 * family_index + task;
            family_tasks.push(id);
            member.insert(format!("t{id}"), json!(["new"]));
        }
        tasks.push(family_tasks);
        families.insert(format!("f{family_index}"), Value::Object(member));
    }
    (Value::Object(families), tasks)
}

/// Fill both selection ledgers for the close-gain families.
fn fill_close_gains(camp: &Campaign, tasks: &[Vec<u64>]) -> TestResult<()> {
    for (name, wins) in [
        ("alpha", [0_usize, 0, 1, 1, 5, 4]),
        ("beta", [0, 1, 0, 0, 2, 10]),
    ] {
        assert_eq!(camp.ledger("new", name, "select", &[]).exit_code, 0);
        for (family_tasks, won) in tasks.iter().zip(wins) {
            for (position, task) in family_tasks.iter().enumerate() {
                for arm in ARMS {
                    let passed = arm == "learned" && position < won;
                    assert_eq!(
                        camp.launch(name, "select", arm, &format!("t{task}"), passed, "ok")?,
                        0,
                        "{name} t{task} did not finish"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn leader_is_confirmed_on_fresh_families() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    let (code, got) = camp.do_cmd("check");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["scope"], json!(SCOPE));
    assert_eq!(got["decision"], json!("ready"));
    assert_eq!(got["rivals"], json!(["alpha", "beta"]));
    camp.screen(3, 6)?;
    let (code, got) = camp.do_cmd("select");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["winner"], json!("beta"));
    assert_eq!(got["gain_points"], json!({"alpha": 50.0, "beta": 100.0}));
    assert!(!camp.root.join("alpha").join("confirm.jsonl").exists());
    camp.fill("beta", "confirm", 6, &[])?;
    let (code, got) = camp.do_cmd("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["decision"], json!("content_supported"));
    assert_eq!(got["winner"], json!("beta"));
    assert_eq!(got["families"], json!(6));
    Ok(())
}

#[test]
fn lucky_leader_is_held_on_fresh_families() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(3, 6)?;
    let (_, got) = camp.old_scorer("beta", "select", None)?;
    assert_eq!(
        got.map_err(failure)?["decision"],
        json!("content_supported")
    );
    let (sel_code, sel_res) = camp.do_cmd("select");
    assert_eq!(sel_code, 0, "{sel_res:?}");
    camp.fill("beta", "confirm", 1, &[])?;
    let (code, got) = camp.do_cmd("confirm");
    assert_eq!(code, 1);
    assert_eq!(got.map_err(failure)?["decision"], json!("hold"));
    Ok(())
}

#[test]
fn tie_goes_to_the_rival_listed_first() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(6, 6)?;
    let (_, got) = camp.do_cmd("select");
    assert_eq!(got.map_err(failure)?["winner"], json!("alpha"));
    Ok(())
}

#[test]
fn close_gains_are_not_a_tie() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    let (families, tasks) = close_gain_families();
    camp.edit(
        |plan| set_field(plan, "families", families.clone()),
        &["select"],
        &["alpha", "beta"],
    )?;
    fill_close_gains(&camp, &tasks)?;
    let (code, got) = camp.do_cmd("select");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["winner"], json!("beta"));
    assert_eq!(got["gain_points"], json!({"alpha": 25.47, "beta": 25.47}));
    Ok(())
}

#[test]
fn leader_is_ranked_by_its_smallest_gain() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    for (name, wins) in [("alpha", 6_u64), ("beta", 3_u64)] {
        assert_eq!(camp.ledger("new", name, "select", &[]).exit_code, 0);
        let skip: Vec<(&str, u64)> = SELECT.iter().map(|index| ("reminder", *index)).collect();
        camp.fill(name, "select", wins, &skip)?;
        for index in SELECT {
            let won = name == "alpha" && index < 5;
            assert_eq!(
                camp.launch(name, "select", "reminder", &format!("t{index}"), won, "ok")?,
                0
            );
        }
    }
    let (code, got) = camp.do_cmd("select");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["winner"], json!("beta"));
    assert_eq!(got["gain_points"], json!({"alpha": 16.67, "beta": 50.0}));
    Ok(())
}

#[test]
fn unscored_selection_is_unknown_and_can_resume() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(6, 6)?;
    drop_last_line(&camp.root.join("beta").join("select.jsonl"))?;
    let (code, got) = camp.do_cmd("select");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    assert_eq!(got["winner"], json!(null));
    assert_eq!(got["unscored_rows"], json!({"alpha": 0, "beta": 1}));
    assert!(got.get("gain_points").is_none());
    assert!(!camp.root.join("selection.json").exists());
    assert_eq!(
        camp.launch("beta", "select", "absent", "t5", false, "ok")?,
        0
    );
    let (code, got) = camp.do_cmd("select");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["decision"], json!("selected"));
    assert_eq!(got["retried_rows"]["beta"], json!(1));
    Ok(())
}

#[test]
fn unscored_or_retried_confirmation_is_unknown() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(3, 6)?;
    let (sel_code, sel_res) = camp.do_cmd("select");
    assert_eq!(sel_code, 0, "{sel_res:?}");
    assert_eq!(
        camp.launch("beta", "confirm", "learned", "t6", false, "crash")?,
        1
    );
    camp.fill("beta", "confirm", 5, &[("learned", 6)])?;
    let (_, got) = camp.do_cmd("confirm");
    assert_eq!(got.map_err(failure)?["reasons"], json!(["unscored rows"]));
    assert_eq!(
        camp.launch("beta", "confirm", "learned", "t6", true, "ok")?,
        0
    );
    let (code, got) = camp.do_cmd("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    assert_eq!(got["retried_rows"]["learned"], json!(1));
    assert_eq!(got["unfinished_attempts"]["learned"], json!(1));
    Ok(())
}

#[test]
fn unfinished_stages_show_no_scores() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    assert_eq!(camp.ledger("new", "alpha", "select", &[]).exit_code, 0);
    assert_eq!(camp.ledger("new", "beta", "select", &[]).exit_code, 0);
    camp.fill("alpha", "select", 6, &[])?;
    let (code, result) = camp.do_cmd("select");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("exactly the planned runs"));
    camp.fill("beta", "select", 3, &[])?;
    let (code, _) = camp.do_cmd("select");
    assert_eq!(code, 0);
    camp.fill("alpha", "confirm", 6, &[("absent", 11)])?;
    let (code, result) = camp.do_cmd("confirm");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("exactly the planned runs"));
    Ok(())
}

#[test]
fn same_family_passes_the_old_scorer_but_not_the_campaign() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    camp.edit(rename_family("f6", "f0"), &["confirm"], &["alpha", "beta"])?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("selection family"));
    assert_eq!(camp.ledger("new", "beta", "confirm", &[]).exit_code, 0);
    camp.fill("beta", "confirm", 6, &[])?;
    let (code, _) = camp.old_scorer("beta", "confirm", None)?;
    assert_eq!(code, 0);
    Ok(())
}

#[test]
fn swapped_winner_passes_the_old_scorer_but_not_the_campaign() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(3, 6)?;
    let (sel_code, sel_res) = camp.do_cmd("select");
    assert_eq!(sel_code, 0, "{sel_res:?}");
    assert_eq!(camp.ledger("new", "alpha", "confirm", &[]).exit_code, 0);
    camp.fill("alpha", "confirm", 6, &[])?;
    let (code, _) = camp.old_scorer("alpha", "confirm", None)?;
    assert_eq!(code, 0);
    camp.fill("beta", "confirm", 6, &[])?;
    let (code, result) = camp.do_cmd("confirm");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("alpha: confirmation was already started"));
    let path = camp.root.join("selection.json");
    let mut selection: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
    if let Some(object) = selection.as_object_mut() {
        object.insert("winner".to_owned(), json!("alpha"));
    }
    fs::write(&path, serde_json::to_string(&selection)?)?;
    fs::rename(
        camp.root.join("beta").join("confirm.jsonl"),
        camp.root.join("beta").join("hidden"),
    )?;
    let (code, result) = camp.do_cmd("confirm");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("does not follow"));
    Ok(())
}

#[test]
fn confirmation_cannot_start_before_or_restart_after_selection() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(3, 6)?;
    assert_eq!(camp.ledger("new", "alpha", "confirm", &[]).exit_code, 0);
    let (code, result) = camp.do_cmd("select");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("already started"));
    fs::remove_file(camp.root.join("alpha").join("confirm.jsonl"))?;
    let (code, result) = camp.do_cmd("confirm");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("No such file"));
    let (code, _) = camp.do_cmd("select");
    assert_eq!(code, 0);
    fs::remove_file(camp.root.join("beta").join("confirm.jsonl"))?;
    let (code, result) = camp.do_cmd("select");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("already selected"));
    Ok(())
}

#[test]
fn dropped_retry_is_refused() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(6, 3)?;
    let (sel_code, sel_res) = camp.do_cmd("select");
    assert_eq!(sel_code, 0, "{sel_res:?}");
    assert_eq!(
        camp.launch("alpha", "confirm", "learned", "t6", false, "null")?,
        0
    );
    camp.fill("alpha", "confirm", 6, &[])?;
    drop_first_attempt(&camp.root.join("alpha").join("confirm.jsonl"))?;
    let (code, result) = camp.do_cmd("confirm");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("missing or moved"));
    Ok(())
}

#[test]
fn one_run_cannot_count_in_two_ledgers() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(3, 6)?;
    let run_id = |path: &Path| -> TestResult<String> {
        let raw = fs::read(path)?;
        let line = raw
            .split(|byte| *byte == b'\n')
            .nth(1)
            .ok_or_else(|| failure("missing ledger line"))?;
        let value: Value = serde_json::from_str(std::str::from_utf8(line)?)?;
        Ok(value
            .get("start")
            .and_then(Value::as_str)
            .ok_or_else(|| failure("missing start"))?
            .to_owned())
    };
    let first = camp.root.join("alpha").join("select.jsonl");
    let second = camp.root.join("beta").join("select.jsonl");
    let alpha_id = run_id(&first)?;
    let beta_id = run_id(&second)?;
    let text = fs::read_to_string(&second)?;
    fs::write(&second, text.replace(&beta_id, &alpha_id))?;
    let (code, result) = camp.do_cmd("select");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("two ledgers"));
    Ok(())
}

/// Every unsound plan change, as (label, names, stages, expected fragment).
fn unsound_plans() -> Vec<(
    &'static str,
    Vec<&'static str>,
    Vec<&'static str>,
    &'static str,
)> {
    vec![
        (
            "reuse_task",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "selection task",
        ),
        (
            "one_task_set",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "one task set",
        ),
        (
            "base_state",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "more than their tasks",
        ),
        (
            "requests",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "more than their tasks",
        ),
        (
            "gain_floor",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "more than their tasks",
        ),
        (
            "learning_list",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "more than their tasks",
        ),
        (
            "settings",
            vec!["alpha", "beta"],
            vec!["confirm"],
            "another grader or settings",
        ),
        (
            "attempts",
            vec!["beta"],
            vec!["select", "confirm"],
            "share the select panel",
        ),
        (
            "family_renamed",
            vec!["beta"],
            vec!["confirm"],
            "share the confirm panel",
        ),
        (
            "learning_overlap",
            vec!["alpha", "beta"],
            vec!["select", "confirm"],
            "used for learning",
        ),
        (
            "matched_digest",
            vec!["beta"],
            vec!["select", "confirm"],
            "matched report digest",
        ),
        (
            "no_ledger",
            vec!["alpha", "beta"],
            vec!["select", "confirm"],
            "must set attempt_ledger",
        ),
    ]
}

/// Apply one unsound plan change by label.
fn apply_plan_change(label: &str, plan: &mut Value) -> TestResult {
    match label {
        "reuse_task" => {
            let families = plan
                .get_mut("families")
                .and_then(Value::as_object_mut)
                .ok_or_else(|| failure("missing families"))?;
            families.insert("f6".to_owned(), json!({"t0": ["new"]}));
        }
        "one_task_set" => set_field(plan, "tasks_sha256", json!(digest("select")))?,
        "base_state" => set_field(plan, "base_sha256", json!("4".repeat(64)))?,
        "requests" => set_field(plan, "max_requests", json!(40))?,
        "gain_floor" => set_field(plan, "min_gain_points", json!(1))?,
        "learning_list" => set_field(plan, "learned_from", json!(["other"]))?,
        "settings" => set_field(plan, "settings_sha256", json!("4".repeat(64)))?,
        "attempts" => set_field(plan, "max_attempts", json!(5))?,
        "family_renamed" => rename_family("f6", "f99")(plan)?,
        "learning_overlap" => set_field(plan, "learned_from", json!(["f7"]))?,
        "matched_digest" => set_field(plan, "matched_sha256", json!("4".repeat(64)))?,
        "no_ledger" => {
            plan.as_object_mut()
                .ok_or_else(|| failure("expected object"))?
                .remove("attempt_ledger");
        }
        _ => return Err(failure(format!("unknown plan change {label}"))),
    }
    Ok(())
}

#[test]
fn unsound_plans_are_refused_before_any_run() -> TestResult {
    for (label, names, stages, why) in unsound_plans() {
        let mut camp = Campaign::new(NAMES, WORDS)?;
        camp.edit(|plan| apply_plan_change(label, plan), &stages, &names)?;
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2, "{label}");
        let error = refused(result)?;
        assert!(
            error.contains(why),
            "{label}: {error} does not contain {why}"
        );
    }
    Ok(())
}

#[test]
fn campaign_and_rivals_are_pinned() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    let path = camp.root.join("beta").join("confirm.json");
    let text = fs::read_to_string(&path)?;
    fs::write(&path, format!("{text} "))?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("confirm plan digest"));
    camp.seal()?;
    let (code, _) = camp.do_cmd("check");
    assert_eq!(code, 0);
    camp.pin = "0".repeat(64);
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("campaign digest"));
    fs::remove_dir_all(camp.root.join("beta"))?;
    copy_tree(&camp.root.join("alpha"), &camp.root.join("beta"))?;
    camp.seal()?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("same skill"));
    Ok(())
}

#[test]
fn rival_that_failed_matched_baselines_is_refused() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    let matched = camp.root.join("beta").join("matched.json");
    let mut report: Value = serde_json::from_str(&fs::read_to_string(&matched)?)?;
    if let Some(object) = report.as_object_mut() {
        object.insert("decision".to_owned(), json!("hold"));
    }
    fs::write(&matched, serde_json::to_string(&report)?)?;
    let matched_sha256 = pin(&matched)?;
    camp.edit(
        move |plan| set_field(plan, "matched_sha256", json!(matched_sha256.clone())),
        &["select", "confirm"],
        &["beta"],
    )?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("did not clear"));
    Ok(())
}

#[test]
fn matched_plan_changed_after_its_report_is_refused() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    let path = camp.root.join("beta").join("matched-plan.json");
    let text = fs::read_to_string(&path)?;
    fs::write(&path, format!("{text} "))?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("matched report used another plan"));
    Ok(())
}

#[test]
fn path_traversal_rival_names_are_refused() -> TestResult {
    for name in [
        "..",
        "../escape",
        "a/b",
        "a\\b",
        ".hidden",
        "",
        "Beta",
        "-lead",
        "beta.json",
    ] {
        let mut camp = Campaign::new(NAMES, WORDS)?;
        let campaign = camp.root.join("campaign.json");
        let mut doc: Value = serde_json::from_str(&fs::read_to_string(&campaign)?)?;
        let rivals = doc
            .pointer_mut("/rivals")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| failure("missing rivals"))?;
        let entry = rivals
            .get_mut(1)
            .and_then(Value::as_object_mut)
            .ok_or_else(|| failure("missing rival"))?;
        entry.insert("name".to_owned(), json!(name));
        fs::write(&campaign, serde_json::to_string(&doc)?)?;
        camp.pin = pin(&campaign)?;
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2, "{name:?}");
        let error = refused(result)?;
        assert!(
            error.contains("rival names"),
            "{name:?}: {error} does not contain rival names"
        );
    }
    Ok(())
}

#[test]
fn symlinked_rival_folders_and_files_are_refused() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    fs::remove_dir_all(camp.root.join("beta"))?;
    std::os::unix::fs::symlink(camp.root.join("alpha"), camp.root.join("beta"))?;
    camp.seal()?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("symbolic link refused"));

    let camp = Campaign::new(NAMES, WORDS)?;
    let plan = camp.root.join("beta").join("select.json");
    let backup = camp.root.join("beta").join("select.json.bak");
    fs::rename(&plan, &backup)?;
    std::os::unix::fs::symlink(&backup, &plan)?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("symbolic link refused"));
    Ok(())
}

#[test]
fn symlinked_campaign_folders_are_refused() -> TestResult {
    // The campaign folder itself is a symbolic link: every subcommand must
    // refuse it before reading anything.
    let camp = Campaign::new(NAMES, WORDS)?;
    let (code, _) = camp.do_cmd("check");
    assert_eq!(code, 0);
    let linked_dir = camp.dir.path().join("link_dir");
    std::os::unix::fs::symlink(&camp.root, &linked_dir)?;
    for cmd in ["check", "select", "confirm"] {
        let (code, result) = run_rival_cmd(&linked_dir, &camp.pin, cmd);
        assert_eq!(code, 2, "{cmd}");
        assert!(
            refused(result)?.contains("symbolic link refused"),
            "{cmd} must refuse the linked campaign folder"
        );
    }

    // A symbolic link among the campaign folder's ancestors is refused too.
    let camp = Campaign::new(NAMES, WORDS)?;
    let parent_link = camp.dir.path().join("parent_link");
    std::os::unix::fs::symlink(camp.dir.path(), &parent_link)?;
    for cmd in ["check", "select", "confirm"] {
        let (code, result) = run_rival_cmd(&parent_link.join("campaign"), &camp.pin, cmd);
        assert_eq!(code, 2, "{cmd}");
        assert!(
            refused(result)?.contains("symbolic link refused"),
            "{cmd} must refuse the linked ancestor"
        );
    }
    Ok(())
}

#[test]
fn oversized_campaign_files_are_refused() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    let plan = camp.root.join("beta").join("select.json");
    let file = fs::OpenOptions::new().write(true).open(&plan)?;
    file.set_len(MAX_DOCUMENT_BYTES + 1)?;
    drop(file);
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("exceeds"));
    Ok(())
}

#[test]
fn exact_unrounded_gains_break_display_ties() -> TestResult {
    // Both rivals display 25.47 points, and the exact gains differ: beta's
    // is larger, so beta wins even when alpha is listed first. Reversing the
    // campaign order keeps the same winner, so the ranking reads the exact
    // gains, not the rounded display or the listing order.
    for (names, words) in [(NAMES, WORDS), (["beta", "alpha"], ["sixty", "seventy"])] {
        let mut camp = Campaign::new(names, words)?;
        assert_eq!(
            camp.listed_names()?,
            names,
            "campaign.json must keep the given rival order"
        );
        let (families, tasks) = close_gain_families();
        camp.edit(
            |plan| set_field(plan, "families", families.clone()),
            &["select"],
            &["alpha", "beta"],
        )?;
        fill_close_gains(&camp, &tasks)?;
        let (code, got) = camp.do_cmd("select");
        let got = got.map_err(failure)?;
        assert_eq!(code, 0);
        assert_eq!(got["gain_points"], json!({"alpha": 25.47, "beta": 25.47}));
        assert_eq!(got["winner"], json!("beta"), "the larger exact gain wins");
    }
    Ok(())
}

#[test]
fn unrelated_origins_change_no_score() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    camp.screen(3, 6)?;
    let (_, before) = camp.do_cmd("select");
    let before = before.map_err(failure)?;
    camp.fill("beta", "confirm", 6, &[])?;
    let (_, old) = camp.do_cmd("confirm");
    let old = old.map_err(failure)?;
    assert!(before.get("independent_units").is_none());
    assert!(old.get("independent_units").is_none());
    label(&mut camp, &[])?;
    fs::remove_file(camp.root.join("selection.json"))?;
    fs::rename(
        camp.root.join("beta").join("confirm.jsonl"),
        camp.root.join("kept"),
    )?;
    let (_, got) = camp.do_cmd("check");
    assert_eq!(
        got.map_err(failure)?["independent_units"],
        json!({"select": 6, "confirm": 6})
    );
    let (_, after) = camp.do_cmd("select");
    let after = after.map_err(failure)?;
    fs::rename(
        camp.root.join("kept"),
        camp.root.join("beta").join("confirm.jsonl"),
    )?;
    let (_, new) = camp.do_cmd("confirm");
    let new = new.map_err(failure)?;
    let moved = ["campaign_sha256", "selection_sha256"];
    for (a, b) in [(&before, &after), (&old, &new)] {
        let mut b = b.clone();
        let object = b
            .as_object_mut()
            .ok_or_else(|| failure("expected an object"))?;
        assert_eq!(object.remove("independent_units"), Some(json!(6)));
        assert_eq!(strip_keys(a, &moved), strip_keys(&b, &moved));
    }
    Ok(())
}

#[test]
fn missing_origins_are_reported_as_unchecked() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    let (code, _) = camp.do_cmd("check");
    assert_eq!(code, 0);
    let outcome = run_rival_raw(&camp.root, &camp.pin, "check");
    assert_eq!(outcome.exit_code, 0);
    assert!(outcome.stderr.contains("no origins recorded"));
    label(&mut camp, &[])?;
    let outcome = run_rival_raw(&camp.root, &camp.pin, "check");
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.stderr, "");
    Ok(())
}

#[test]
fn origin_used_in_two_stages_is_refused_before_any_run() -> TestResult {
    let cases: &[&[(&str, &[&str])]] = &[
        &[("f0", &["repo-x"]), ("f6", &["repo-x"])],
        &[("f0", &["repo-x", "repo-f7"])],
        &[("seen", &["repo-f3"])],
        &[("seen", &["repo-f9"])],
        &[("f2", &["repo-prior"])],
        &[("f8", &["repo-prior"])],
    ];
    for &shared in cases {
        let mut camp = Campaign::new(NAMES, WORDS)?;
        // Names alone show nothing.
        let (code, _) = camp.do_cmd("check");
        assert_eq!(code, 0);
        label(&mut camp, shared)?;
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2);
        assert!(refused(result)?.contains("one origin is used in both"));
    }
    Ok(())
}

#[test]
fn siblings_count_once() -> TestResult {
    // Seven families, five sources: the three siblings contribute one source
    // mean, not three votes.
    let cases = [
        (&["a"][..], &["a", "b"][..], &["b"][..]),
        (&["a"][..], &["b"][..], &["a", "b"][..]),
    ];
    for (a, b, c) in cases {
        let mut camp = Campaign::new(NAMES, WORDS)?;
        camp.edit(
            |plan| add_family(plan, "f12", "t12"),
            &["confirm"],
            &["alpha", "beta"],
        )?;
        label(&mut camp, &[("f6", a), ("f7", b), ("f8", c)])?;
        if let Some(origins) = camp.origins.as_mut() {
            origins["families"]["f12"] = json!(["repo-f12"]);
        }
        camp.seal()?;
        let (_, got) = camp.do_cmd("check");
        assert_eq!(
            got.map_err(failure)?["independent_units"],
            json!({"select": 6, "confirm": 5})
        );
        camp.screen(3, 6)?;
        let (_, res) = camp.do_cmd("select");
        res.map_err(failure)?;
        for arm in ARMS {
            for index in CONFIRM.iter().copied().chain([12_u64]) {
                let won = arm == "learned" && !matches!(index, 6 | 9);
                assert_eq!(
                    camp.launch("beta", "confirm", arm, &format!("t{index}"), won, "ok")?,
                    0
                );
            }
        }
        let (code, got) = camp.do_cmd("confirm");
        let got = got.map_err(failure)?;
        // Units: (0+1+1)/3, 0, 1, 1, 1. By family it would be 5/7 with
        // p = 1/32.
        assert_eq!(
            got["against"]["absent"],
            json!({"gain_points": 73.33, "p_value": 0.0625, "shown": false})
        );
        assert_eq!(code, 1);
        assert_eq!(got["decision"], json!("hold"));
        assert_eq!(got["families"], json!(7));
        assert_eq!(got["independent_units"], json!(5));
        let (_, old) = camp.old_scorer("beta", "confirm", None)?;
        assert_eq!(
            old.map_err(failure)?["against"]["absent"],
            json!({"gain_points": 71.43, "p_value": 0.03125, "shown": true})
        );
    }
    Ok(())
}

#[test]
fn siblings_are_one_unit_in_the_retry_check() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    camp.edit(
        |plan| add_family(plan, "f12", "t12"),
        &["confirm"],
        &["alpha", "beta"],
    )?;
    label(&mut camp, &[("f6", &["a"]), ("f7", &["a"])])?;
    if let Some(origins) = camp.origins.as_mut() {
        origins["families"]["f12"] = json!(["repo-f12"]);
    }
    camp.seal()?;
    camp.screen(3, 6)?;
    let (_, res) = camp.do_cmd("select");
    res.map_err(failure)?;
    camp.launch("beta", "confirm", "learned", "t8", false, "null")?;
    camp.fill("beta", "confirm", 6, &[])?;
    for arm in ARMS {
        camp.launch("beta", "confirm", arm, "t12", false, "ok")?;
    }
    let (code, got) = camp.do_cmd("confirm");
    let got = got.map_err(failure)?;
    // Five winning units reach 1/32; losing the retried one leaves 1/16.
    // Six winning families would leave 1/32.
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    assert_eq!(got["independent_units"], json!(6));
    assert_eq!(camp.old_scorer("beta", "confirm", None)?.0, 0);
    Ok(())
}

#[test]
fn siblings_do_not_choose_the_leader() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    camp.edit(
        |plan| {
            add_family(plan, "s1", "t20")?;
            add_family(plan, "s2", "t21")
        },
        &["select"],
        &["alpha", "beta"],
    )?;
    label(&mut camp, &[("f0", &["a"])])?;
    if let Some(origins) = camp.origins.as_mut() {
        origins["families"]["s1"] = json!(["a"]);
        origins["families"]["s2"] = json!(["a"]);
    }
    camp.seal()?;
    // Three siblings against two sources.
    for (name, wins) in [("alpha", &[0_u64, 20, 21][..]), ("beta", &[1_u64, 2][..])] {
        assert_eq!(camp.ledger("new", name, "select", &[]).exit_code, 0);
        for arm in ARMS {
            for index in SELECT.iter().copied().chain([20, 21]) {
                let won = arm == "learned" && wins.contains(&index);
                camp.launch(name, "select", arm, &format!("t{index}"), won, "ok")?;
            }
        }
    }
    let (_, got) = camp.do_cmd("select");
    let got = got.map_err(failure)?;
    assert_eq!(got["winner"], json!("beta"));
    assert_eq!(got["gain_points"], json!({"alpha": 16.67, "beta": 33.33}));
    assert_eq!(got["independent_units"], json!(6));
    Ok(())
}

#[test]
fn too_few_independent_origins_is_refused() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    label(
        &mut camp,
        &[("f6", &["a"]), ("f7", &["a", "b"]), ("f8", &["b"])],
    )?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("confirm: 4 independent origin groups"));
    Ok(())
}

#[test]
fn incomplete_origins_are_refused() -> TestResult {
    for (change, why) in incomplete_origin_changes() {
        let mut camp = Campaign::new(NAMES, WORDS)?;
        label(&mut camp, &[])?;
        let Some(origins) = camp.origins.as_mut() else {
            return Err(failure("missing origins"));
        };
        apply_origin_change(change, origins)?;
        camp.seal()?;
        let (code, result) = camp.do_cmd("check");
        assert_eq!(code, 2, "{change}");
        let error = refused(result)?;
        assert!(
            error.contains(why),
            "{change}: {error} does not contain {why}"
        );
    }
    Ok(())
}

#[test]
fn null_origins_do_not_count_as_absent() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    let path = camp.root.join("campaign.json");
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
    if let Some(object) = doc.as_object_mut() {
        object.insert("origins".to_owned(), Value::Null);
    }
    fs::write(&path, serde_json::to_string(&doc)?)?;
    camp.pin = pin(&path)?;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("must label"));
    Ok(())
}

#[test]
fn origins_cannot_change_after_the_campaign_is_pinned() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    label(&mut camp, &[])?;
    let old = camp.pin.clone();
    label(&mut camp, &[("f6", &["a"]), ("f7", &["a"])])?;
    camp.pin = old;
    let (code, result) = camp.do_cmd("check");
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("campaign digest"));
    Ok(())
}
