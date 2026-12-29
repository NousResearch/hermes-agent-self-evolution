//! Contracts for ranking rivals on learned-arm runs alone under a pinned
//! selection contract.

#![cfg(unix)]
#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_verification::attempt_ledger::{
    Cell, LedgerOutcome, run_with_output as ledger_run,
};
use hermes_evolve_verification::cli::{FsTransport, run_with_transport};
use hermes_evolve_verification::content_placebo::compare_gains;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::learned_selection::{
    ESTIMATOR, learned_mean, run_with_output as learned_run,
};
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use num_rational::BigRational;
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

/// One pinned campaign plus its learned-selection contract: two rival
/// folders, their ledgers, the campaign pin and the contract pin.
struct Campaign {
    #[allow(dead_code)]
    dir: TempDir,
    root: PathBuf,
    order: Vec<String>,
    ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>>,
    origins: Option<Value>,
    pin: String,
    contract: String,
}

impl Campaign {
    /// Build a sealed campaign with the given rival order, then write and
    /// pin its learned-selection contract.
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
                "learned": learned.clone(),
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
            let mut scenarios = Map::new();
            for index in 0..6_u64 {
                scenarios.insert(format!("prior-t{index}"), json!(["old", "new"]));
            }
            let arms = json!({
                "candidate": digest(&learned),
                "current": "2".repeat(64),
                "absent": null,
                "handwritten": "3".repeat(64),
            });
            let mut rows = Vec::new();
            for arm in MATCHED_ARMS {
                let complete = MATCHED_WIN
                    .get(arm)
                    .ok_or_else(|| failure("missing arm count"))?;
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
            let mut matched_plan = json!({
                "tasks_sha256": "8".repeat(64),
                "grader_sha256": "b".repeat(64),
                "settings_sha256": "c".repeat(64),
                "gate_sha256": "0".repeat(64),
                "arms": arms,
                "scenarios": scenarios,
            });
            let matched_results = json!({
                "tasks_sha256": "8".repeat(64),
                "grader_sha256": "b".repeat(64),
                "rows": rows,
            });
            let mut gate = gate_report();
            if let Some(object) = gate.as_object_mut() {
                object.insert("evolved_sha256".to_owned(), json!(digest(&learned)));
            }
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
        let mut camp = Campaign {
            dir,
            root,
            order,
            ids,
            origins: None,
            pin: String::new(),
            contract: String::new(),
        };
        camp.seal()?;
        Ok(camp)
    }

    /// Rewrite `campaign.json` from the plans on disk, pin it again, then
    /// rewrite and pin the learned-selection contract.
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
        let contract_path = self.root.join("learned-selection.json");
        fs::write(
            &contract_path,
            serde_json::to_string(&json!({
                "campaign_sha256": self.pin.clone(),
                "estimator": ESTIMATOR,
            }))?,
        )?;
        self.contract = pin(&contract_path)?;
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
    fn rival_cmd(&self, cmd: &str) -> (i32, Result<Value, String>) {
        let args = vec![
            "rival-confirmation".to_owned(),
            cmd.to_owned(),
            self.root.display().to_string(),
            "--campaign-sha256".to_owned(),
            self.pin.clone(),
        ];
        let outcome = run_with_transport(&args, &FsTransport);
        let parsed = if outcome.exit_code < 2 {
            serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
        } else {
            Err(outcome.stderr.trim_end().to_owned())
        };
        (outcome.exit_code, parsed)
    }

    /// Run one learned-selection subcommand and capture its outcome.
    fn do_cmd(&self, cmd: &str, rest: &[&str]) -> (i32, Result<Value, String>) {
        let mut args = vec![
            cmd.to_owned(),
            self.root.display().to_string(),
            "--contract-sha256".to_owned(),
            self.contract.clone(),
        ];
        args.extend(rest.iter().map(|token| (*token).to_owned()));
        let outcome = learned_run(&args);
        let parsed = if outcome.exit_code < 2 {
            serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
        } else {
            Err(outcome.stderr.trim_end().to_owned())
        };
        (outcome.exit_code, parsed)
    }

    /// Open one rival's learned-arm ledger.
    fn new_rival(&self, name: &str) -> i32 {
        learned_run(&[
            "new".to_owned(),
            self.root.display().to_string(),
            "--contract-sha256".to_owned(),
            self.contract.clone(),
            "--rival".to_owned(),
            name.to_owned(),
        ])
        .exit_code
    }

    /// Record one learned-arm run for a rival.
    fn try_learned(
        &self,
        name: &str,
        task: &str,
        won: bool,
        mode: &str,
    ) -> (i32, Result<Value, String>) {
        let artifact = self
            .ids
            .get(name)
            .and_then(|ids| ids.get("learned"))
            .cloned()
            .flatten();
        let script = match child_script(mode, artifact.as_deref(), won) {
            Ok(script) => script,
            Err(error) => return (1, Err(error.to_string())),
        };
        let args = vec![
            "run".to_owned(),
            self.root.display().to_string(),
            "--contract-sha256".to_owned(),
            self.contract.clone(),
            "--rival".to_owned(),
            name.to_owned(),
            "--task".to_owned(),
            task.to_owned(),
            "--variant".to_owned(),
            "new".to_owned(),
            "--repeat".to_owned(),
            "0".to_owned(),
            "--".to_owned(),
            "sh".to_owned(),
            "-c".to_owned(),
            script,
        ];
        let outcome = learned_run(&args);
        let parsed = if outcome.exit_code < 2 {
            serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
        } else {
            Err(outcome.stderr.trim_end().to_owned())
        };
        (outcome.exit_code, parsed)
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

    /// Create both selection ledgers and fill every arm of both rivals.
    fn screen(&self, alpha: u64, beta: u64) -> TestResult<()> {
        for (name, wins) in NAMES.into_iter().zip([alpha, beta]) {
            assert_eq!(self.ledger("new", name, "select", &[]).exit_code, 0);
            self.fill(name, "select", wins, &[])?;
        }
        Ok(())
    }

    /// Open both ledgers and record only the learned arm of both rivals.
    #[allow(clippy::unnecessary_wraps)]
    fn screen_learned(&self, alpha: u64, beta: u64) -> TestResult<()> {
        for (name, wins) in NAMES.into_iter().zip([alpha, beta]) {
            assert_eq!(self.new_rival(name), 0);
            for index in SELECT {
                let won = index < wins;
                let (code, result) = self.try_learned(name, &format!("t{index}"), won, "ok");
                assert_eq!(code, 0, "{result:?}");
            }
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

/// The first run id recorded in a ledger.
fn first_run_id(path: &Path) -> TestResult<String> {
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
}

#[test]
fn learned_runs_select_and_four_fresh_arms_confirm() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    assert_eq!(camp.do_cmd("check", &[]).0, 0);
    camp.screen_learned(3, 6)?;
    let (code, got) = camp.do_cmd("select", &[]);
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            code,
            got["winner"].clone(),
            got["estimator"].clone(),
            got["learned_points"].clone()
        ),
        (
            0,
            json!("beta"),
            json!("learned_mean"),
            json!({"alpha": 50.0, "beta": 100.0})
        )
    );
    assert!(got.get("gain_points").is_none());
    assert!(!camp.root.join("alpha").join("confirm.jsonl").exists());
    camp.fill("beta", "confirm", 6, &[("reminder", 11)])?;
    assert!(refused(camp.do_cmd("confirm", &[]).1)?.contains("exactly the planned runs"));
    assert_eq!(
        camp.launch("beta", "confirm", "reminder", "t11", false, "ok")?,
        0
    );
    let (code, got) = camp.do_cmd("confirm", &[]);
    let got = got.map_err(failure)?;
    let mut controls: Vec<&str> = ARMS[1..].to_vec();
    controls.sort_unstable();
    let mut against: Vec<&str> = got["against"].as_object().map_or_else(Vec::new, |object| {
        object.keys().map(String::as_str).collect()
    });
    against.sort_unstable();
    assert_eq!(
        (code, got["decision"].clone(), against),
        (0, json!("content_supported"), controls)
    );
    // The strict scorer of the winner's panel gives the same result.
    let (_, old) = camp.old_scorer("beta", "confirm", None)?;
    assert_eq!(old.map_err(failure)?["against"], got["against"]);
    Ok(())
}

#[test]
fn lucky_leader_is_held() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen_learned(3, 6)?;
    let (code, result) = camp.do_cmd("select", &[]);
    assert_eq!(code, 0, "{result:?}");
    camp.fill("beta", "confirm", 1, &[])?;
    let (_, got) = camp.do_cmd("confirm", &[]);
    assert_eq!(got.map_err(failure)?["decision"], json!("hold"));
    Ok(())
}

#[test]
fn different_controls_are_refused_before_any_run() -> TestResult {
    for arm in ["unrelated", "reminder"] {
        let mut camp = Campaign::new(NAMES, WORDS)?;
        let path = camp.root.join("beta").join("texts.json");
        let mut texts: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
        let text = texts
            .get(arm)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| failure("missing text"))?;
        let changed = if text.ends_with('!') {
            format!("{}?", &text[..text.len() - 1])
        } else {
            format!("{text}!")
        };
        if let Some(object) = texts.as_object_mut() {
            object.insert(arm.to_owned(), json!(changed.clone()));
        }
        fs::write(&path, serde_json::to_string(&texts)?)?;
        let new_digest = digest(&changed);
        camp.edit(
            |plan| {
                if let Some(arms) = plan.get_mut("arms").and_then(Value::as_object_mut) {
                    arms.insert(arm.to_owned(), json!(new_digest.clone()));
                }
                Ok(())
            },
            &["select", "confirm"],
            &["beta"],
        )?;
        // Sound as an ordinary campaign.
        assert_eq!(camp.rival_cmd("check").0, 0, "{arm}");
        let (code, result) = camp.do_cmd("check", &[]);
        assert_eq!(code, 2, "{arm}");
        let error = refused(result)?;
        assert!(
            error.contains(&format!("share one {arm} control")),
            "{arm}: {error}"
        );
        assert_eq!(camp.new_rival("alpha"), 2, "{arm}");
        let mut ledgers = Vec::new();
        collect_jsonl(&camp.root, &mut ledgers)?;
        assert!(ledgers.is_empty(), "{arm}: no run was recorded");
    }
    Ok(())
}

/// Collect every `.jsonl` file below a folder.
fn collect_jsonl(folder: &Path, found: &mut Vec<PathBuf>) -> TestResult<()> {
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_jsonl(&path, found)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == std::ffi::OsStr::new("jsonl"))
        {
            found.push(path);
        }
    }
    Ok(())
}

#[test]
fn runs_cannot_move_between_the_two_selection_rules() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    // Recorded under the ordinary campaign.
    camp.screen(3, 6)?;
    assert!(refused(camp.do_cmd("select", &[]).1)?.contains("another plan"));
    for name in NAMES {
        fs::remove_file(camp.root.join(name).join("select.jsonl"))?;
    }
    // Recorded under the learned-selection contract.
    camp.screen_learned(3, 6)?;
    assert!(refused(camp.rival_cmd("select").1)?.contains("another plan"));
    assert_eq!(
        camp.launch("alpha", "select", "absent", "t0", false, "ok")?,
        2
    );
    Ok(())
}

#[test]
fn contract_is_pinned_before_the_first_run() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    camp.screen_learned(3, 6)?;
    let path = camp.root.join("learned-selection.json");
    let text = fs::read_to_string(&path)?;
    fs::write(&path, format!("{text} "))?;
    assert!(refused(camp.do_cmd("select", &[]).1)?.contains("contract digest"));
    // Pinning again does not adopt the old runs.
    camp.contract = pin(&path)?;
    assert!(refused(camp.do_cmd("select", &[]).1)?.contains("another plan"));
    fs::write(
        &path,
        serde_json::to_string(&json!({
            "campaign_sha256": camp.pin.clone(),
            "estimator": "gain",
        }))?,
    )?;
    camp.contract = pin(&path)?;
    let (code, result) = camp.do_cmd("check", &[]);
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("estimator"));
    Ok(())
}

#[test]
fn one_run_cannot_count_for_two_rivals() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen_learned(3, 6)?;
    let first = camp.root.join("alpha").join("select.jsonl");
    let second = camp.root.join("beta").join("select.jsonl");
    let alpha_id = first_run_id(&first)?;
    let beta_id = first_run_id(&second)?;
    let text = fs::read_to_string(&second)?;
    fs::write(&second, text.replace(&beta_id, &alpha_id))?;
    assert!(refused(camp.do_cmd("select", &[]).1)?.contains("two ledgers"));
    Ok(())
}

#[test]
fn symlinked_selection_ledger_is_refused_fail_closed() -> TestResult {
    // A select.jsonl that points outside the campaign must be refused
    // before any run is launched, before the external target is touched
    // and before any lock file is created beside it.
    let camp = Campaign::new(NAMES, WORDS)?;
    let outside = camp.dir.path().join("outside.jsonl");
    fs::write(&outside, "sealed\n")?;
    let ledger = camp.root.join("alpha").join("select.jsonl");
    std::os::unix::fs::symlink(&outside, &ledger)?;
    assert_eq!(camp.new_rival("alpha"), 2);
    let (code, result) = camp.try_learned("alpha", "t0", true, "ok");
    assert_eq!(code, 2);
    assert!(
        refused(result)?.contains("symbolic link refused"),
        "the linked ledger must be refused"
    );
    // The external target keeps its bytes, and neither a lock folder nor a
    // lock file was created beside it or inside the campaign.
    assert_eq!(fs::read_to_string(&outside)?, "sealed\n");
    assert!(!outside.with_file_name("outside.jsonl.locks").exists());
    assert!(!camp.root.join("alpha").join("select.jsonl.locks").exists());
    Ok(())
}

#[test]
fn selection_run_cannot_count_in_confirmation() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen_learned(3, 6)?;
    let (code, result) = camp.do_cmd("select", &[]);
    assert_eq!(code, 0, "{result:?}");
    camp.fill("beta", "confirm", 6, &[])?;
    let old = camp.root.join("alpha").join("select.jsonl");
    let path = camp.root.join("beta").join("confirm.jsonl");
    let alpha_id = first_run_id(&old)?;
    let beta_id = first_run_id(&path)?;
    let text = fs::read_to_string(&path)?;
    fs::write(&path, text.replace(&beta_id, &alpha_id))?;
    assert!(refused(camp.do_cmd("confirm", &[]).1)?.contains("two ledgers"));
    Ok(())
}

#[test]
fn missing_and_unscored_runs_name_no_leader() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    for name in NAMES {
        assert_eq!(camp.new_rival(name), 0);
        for index in SELECT.iter().take(5) {
            let (code, result) = camp.try_learned(name, &format!("t{index}"), true, "ok");
            assert_eq!(code, 0, "{result:?}");
        }
    }
    assert!(refused(camp.do_cmd("select", &[]).1)?.contains("exactly the planned learned runs"));
    let (code, result) = camp.try_learned("alpha", "t5", true, "ok");
    assert_eq!(code, 0, "{result:?}");
    let (code, result) = camp.try_learned("beta", "t5", true, "crash");
    assert_eq!(code, 1, "{result:?}");
    let (code, got) = camp.do_cmd("select", &[]);
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            code,
            got["decision"].clone(),
            got["winner"].clone(),
            got["unscored_rows"].clone()
        ),
        (
            1,
            json!("unknown"),
            json!(null),
            json!({"alpha": 0, "beta": 1})
        )
    );
    assert!(got.get("learned_points").is_none());
    assert!(!camp.root.join("selection.json").exists());
    let (code, result) = camp.try_learned("beta", "t5", true, "ok");
    assert_eq!(code, 0, "{result:?}");
    let (code, got) = camp.do_cmd("select", &[]);
    let got = got.map_err(failure)?;
    // A tie: the rival listed first.
    assert_eq!(
        (code, got["winner"].clone(), got["retried_rows"].clone()),
        (0, json!("alpha"), json!({"alpha": 0, "beta": 1}))
    );
    Ok(())
}

#[test]
fn wrong_skill_loaded_is_refused() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen_learned(3, 6)?;
    let path = camp.root.join("beta").join("select.jsonl");
    let beta = camp
        .ids
        .get("beta")
        .and_then(|ids| ids.get("learned"))
        .cloned()
        .flatten()
        .ok_or_else(|| failure("missing beta digest"))?;
    let alpha = camp
        .ids
        .get("alpha")
        .and_then(|ids| ids.get("learned"))
        .cloned()
        .flatten()
        .ok_or_else(|| failure("missing alpha digest"))?;
    let text = fs::read_to_string(&path)?;
    fs::write(&path, text.replace(&beta, &alpha))?;
    assert!(refused(camp.do_cmd("select", &[]).1)?.contains("loaded other skills"));
    Ok(())
}

#[test]
fn changed_selection_record_is_refused() -> TestResult {
    let camp = Campaign::new(NAMES, WORDS)?;
    camp.screen_learned(3, 6)?;
    let (code, result) = camp.do_cmd("select", &[]);
    assert_eq!(code, 0, "{result:?}");
    let path = camp.root.join("selection.json");
    let mut selection: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
    if let Some(object) = selection.as_object_mut() {
        object.insert("winner".to_owned(), json!("alpha"));
    }
    fs::write(&path, serde_json::to_string(&selection)?)?;
    camp.fill("beta", "confirm", 6, &[])?;
    assert!(refused(camp.do_cmd("confirm", &[]).1)?.contains("does not follow"));
    Ok(())
}

#[test]
fn origins_still_group_siblings_and_refuse_leaks() -> TestResult {
    let mut camp = Campaign::new(NAMES, WORDS)?;
    label(&mut camp, &[("f0", &["x"]), ("f6", &["x"])])?;
    assert!(refused(camp.do_cmd("check", &[]).1)?.contains("one origin is used in both"));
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
        assert_eq!(camp.new_rival(name), 0);
        for index in SELECT.iter().copied().chain([20, 21]) {
            let won = wins.contains(&index);
            let (code, result) = camp.try_learned(name, &format!("t{index}"), won, "ok");
            assert_eq!(code, 0, "{result:?}");
        }
    }
    let (_, got) = camp.do_cmd("select", &[]);
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            got["winner"].clone(),
            got["learned_points"].clone(),
            got["independent_units"].clone()
        ),
        (
            json!("beta"),
            json!({"alpha": 16.67, "beta": 33.33}),
            json!(6)
        )
    );
    Ok(())
}

/// A small deterministic generator for the randomized contract.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// Results rows for one score map, with one attempt per cell.
fn result_rows(
    score: &BTreeMap<Cell, Option<bool>>,
    cells: &[(String, Vec<String>)],
    repeats: i64,
) -> Value {
    let mut rows = Vec::new();
    for arm in ARMS {
        let artifact = match arm {
            "learned" => Some(digest(LEARNED)),
            "unrelated" => Some(digest(UNRELATED)),
            "reminder" => Some(digest(REMINDER)),
            _ => None,
        };
        for (task, variants) in cells {
            for variant in variants {
                for repeat in 0..repeats {
                    let passed = score
                        .get(&(arm.to_owned(), task.clone(), variant.clone(), repeat))
                        .copied()
                        .flatten();
                    let loaded: Vec<Value> = artifact
                        .clone()
                        .map_or_else(Vec::new, |digest| vec![json!(digest)]);
                    rows.push(json!({
                        "arm": arm,
                        "task": task,
                        "variant": variant,
                        "repeat": repeat,
                        "attempts": [{
                            "run": format!("{arm}-{task}-{variant}-{repeat}"),
                            "loaded": loaded,
                            "base_sha256": "e".repeat(64),
                            "settings_sha256": "c".repeat(64),
                            "requests": 5,
                            "passed": passed,
                        }],
                    }));
                }
            }
        }
    }
    Value::Array(rows)
}

#[test]
fn equal_control_outcomes_give_the_four_arm_ranking() -> TestResult {
    // One shared control outcome would subtract the same amount from every
    // rival: the learned mean and the smallest control gain differ by one
    // common offset, so both name the same leader and the same ties.
    let texts = json!({
        "learned": LEARNED,
        "unrelated": UNRELATED,
        "reminder": REMINDER,
    });
    let matched_plan = json!({
        "tasks_sha256": "8".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "gate_sha256": "9".repeat(64),
        "arms": {
            "candidate": digest(LEARNED),
            "current": "2".repeat(64),
            "absent": null,
            "handwritten": "3".repeat(64),
        },
        "scenarios": {"prior-t": ["old", "new"]},
    });
    let matched = json!({"decision": "clears"});
    let mut rng = Rng::new(163);
    for _ in 0..200 {
        // Six families of one to four tasks, each with one or two variants.
        let mut families = Map::new();
        let mut cells: Vec<(String, Vec<String>)> = Vec::new();
        for family in 0..6_u64 {
            let mut member = Map::new();
            for task in 0..=rng.below(4) {
                let name = format!("t{family}.{task}");
                let count =
                    usize::try_from(1 + rng.below(2)).map_err(|_| failure("variant count"))?;
                let variants: Vec<String> = ["a", "b"][..count]
                    .iter()
                    .map(|variant| (*variant).to_owned())
                    .collect();
                cells.push((name.clone(), variants.clone()));
                member.insert(
                    name,
                    Value::Array(variants.iter().map(|v| json!(v)).collect()),
                );
            }
            families.insert(format!("f{family}"), Value::Object(member));
        }
        let repeats = 1 + i64::try_from(rng.below(3)).map_err(|_| failure("repeat count"))?;
        let units: Option<Vec<Vec<String>>> = if rng.below(2) == 0 {
            None
        } else {
            let mut groups = vec![vec!["f0".to_owned(), "f1".to_owned()]];
            for family in 2..6_u64 {
                groups.push(vec![format!("f{family}")]);
            }
            Some(groups)
        };
        let plan = json!({
            "tasks_sha256": "a".repeat(64),
            "grader_sha256": "b".repeat(64),
            "settings_sha256": "c".repeat(64),
            "matched_sha256": "d".repeat(64),
            "base_sha256": "e".repeat(64),
            "arms": {
                "learned": digest(LEARNED),
                "unrelated": digest(UNRELATED),
                "reminder": digest(REMINDER),
                "absent": null,
            },
            "terms": ["CONTRIBUTING.md", "changelog"],
            "learned_from": ["seen"],
            "families": Value::Object(families),
            "repeats": repeats,
            "max_requests": 20,
            "max_attempts": 2,
            "min_gain_points": 1,
        });
        let mut controls: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
        let mut learned_draws: Vec<BTreeMap<Cell, Option<bool>>> = Vec::new();
        for &arm in &ARMS[1..] {
            for (task, variants) in &cells {
                for variant in variants {
                    for repeat in 0..repeats {
                        let passed = rng.below(100) < 50;
                        controls.insert(
                            (arm.to_owned(), task.clone(), variant.clone(), repeat),
                            Some(passed),
                        );
                    }
                }
            }
        }
        for _ in 0..4 {
            let mut draw: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
            for (task, variants) in &cells {
                for variant in variants {
                    for repeat in 0..repeats {
                        let passed = rng.below(100) < 70;
                        draw.insert(
                            ("learned".to_owned(), task.clone(), variant.clone(), repeat),
                            Some(passed),
                        );
                    }
                }
            }
            learned_draws.push(draw);
        }
        let mut offsets: BTreeSet<BigRational> = BTreeSet::new();
        for draw in &learned_draws {
            let mean = learned_mean(&plan, draw, units.as_deref())?;
            let mut merged = controls.clone();
            merged.extend(draw.iter().map(|(cell, passed)| (cell.clone(), *passed)));
            let results = json!({
                "tasks_sha256": "a".repeat(64),
                "grader_sha256": "b".repeat(64),
                "rows": result_rows(&merged, &cells, repeats),
            });
            let comparison = compare_gains(
                &plan,
                &texts,
                &results,
                &matched_plan,
                &matched,
                None,
                true,
                units.as_deref(),
            )?;
            let worst = comparison
                .gains
                .values()
                .min()
                .ok_or_else(|| failure("no control gain"))?;
            offsets.insert(mean - worst.clone());
        }
        assert_eq!(offsets.len(), 1, "one common offset, so the same order");
    }
    Ok(())
}
