//! Contracts for applying a predeclared shared promotion cutoff across a
//! campaign's ledgers.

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
use hermes_evolve_verification::cli::{CliOutcome, FsTransport, run_with_transport};
use hermes_evolve_verification::content_placebo::ARMS;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::shared_confirmation::{
    self, against, create_rival_ledger, run_with_output as shared_run,
};
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use num_bigint::BigInt;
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

fn parsed(outcome: &LedgerOutcome) -> (i32, Result<Value, String>) {
    let parsed = if outcome.exit_code < 2 {
        serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    (outcome.exit_code, parsed)
}

fn parsed_cli(outcome: &CliOutcome) -> (i32, Result<Value, String>) {
    let parsed = if outcome.exit_code < 2 {
        serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    (outcome.exit_code, parsed)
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

/// The two rivals of a campaign, in listing order.
const NAMES: [&str; 2] = ["alpha", "beta"];
/// The word each rival's learned text keeps from the shared lesson.
const WORDS: [&str; 2] = ["seventy", "sixty"];

/// Selection families use tasks 0 to 5; the default confirmation starts with
/// tasks 6 to 11 and is resized by each test.
const SELECT: [u64; 6] = [0, 1, 2, 3, 4, 5];
const CONFIRM: [u64; 6] = [6, 7, 8, 9, 10, 11];

fn pin(path: &Path) -> TestResult<String> {
    Ok(sha256(&fs::read(path)?))
}

/// One pinned campaign whose results and ledgers follow a shared cutoff.
struct Shared {
    #[allow(dead_code)]
    _dir: TempDir,
    root: PathBuf,
    ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>>,
    origins: Option<Value>,
    campaign_pin: String,
    contract: String,
    attempts: u64,
    size: usize,
}

impl Shared {
    /// Build a campaign with the default six confirmation families. The
    /// fixture resizes it to nine, the fewest that can reach 1/400.
    fn new() -> TestResult<Self> {
        let dir = TempDir::new()?;
        let root = dir.path().join("campaign");
        let mut ids: BTreeMap<String, BTreeMap<&'static str, Option<String>>> = BTreeMap::new();
        for (name, word) in NAMES.iter().copied().zip(WORDS) {
            let here = root.join(name);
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
            ids.insert(name.to_owned(), rival_ids.clone());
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
            for (stage, indices) in [("select", &SELECT[..]), ("confirm", &CONFIRM[..])] {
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
        let mut camp = Self {
            _dir: dir,
            root,
            ids,
            origins: None,
            campaign_pin: String::new(),
            contract: String::new(),
            attempts: 20,
            size: 6,
        };
        camp.seal()?;
        Ok(camp)
    }

    /// Rebuild the declared origins from the plans on disk, reseal the
    /// campaign and rewrite its contract.
    fn seal(&mut self) -> TestResult<()> {
        let prior: Value = serde_json::from_str(&fs::read_to_string(
            self.root.join("alpha").join("matched-plan.json"),
        )?)?;
        let scenarios = prior
            .get("scenarios")
            .and_then(Value::as_object)
            .ok_or_else(|| failure("missing scenarios"))?;
        let plan: Value = serde_json::from_str(&fs::read_to_string(
            self.root.join("alpha").join("confirm.json"),
        )?)?;
        let confirm_families = plan
            .get("families")
            .and_then(Value::as_object)
            .ok_or_else(|| failure("missing confirm families"))?;
        let mut families = Map::new();
        families.insert("seen".to_owned(), json!(["repo-seen"]));
        for index in SELECT {
            families.insert(format!("f{index}"), json!([format!("repo-f{index}")]));
        }
        for family in confirm_families.keys() {
            families.insert(family.clone(), json!([format!("repo-{family}")]));
        }
        let mut matched_tasks = Map::new();
        for task in scenarios.keys() {
            matched_tasks.insert(task.clone(), json!(["repo-prior"]));
        }
        self.origins = Some(json!({
            "families": Value::Object(families),
            "matched_tasks": Value::Object(matched_tasks),
        }));
        self.campaign_seal()?;
        self.agree()
    }

    /// Rewrite `campaign.json` from the plans and current origins, and pin it.
    fn campaign_seal(&mut self) -> TestResult<()> {
        let mut rivals = Vec::new();
        for name in NAMES {
            let mut entry = Map::new();
            entry.insert("name".to_owned(), json!(name));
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
        let path = self.root.join("campaign.json");
        fs::write(&path, serde_json::to_string(&Value::Object(campaign))?)?;
        self.campaign_pin = pin(&path)?;
        Ok(())
    }

    /// Write `shared-confirmation.json` with the given attempt count.
    fn write_contract(&mut self, attempts: Value, note: Option<&str>) -> TestResult<()> {
        let mut contract = Map::new();
        contract.insert(
            "campaign_sha256".to_owned(),
            json!(self.campaign_pin.clone()),
        );
        contract.insert("promotion_attempts".to_owned(), attempts);
        if let Some(note) = note {
            contract.insert("note".to_owned(), json!(note));
        }
        let path = self.root.join("shared-confirmation.json");
        fs::write(&path, serde_json::to_string(&Value::Object(contract))?)?;
        self.contract = pin(&path)?;
        Ok(())
    }

    /// Write the contract with the declared twenty attempts.
    fn agree(&mut self) -> TestResult<()> {
        let attempts = self.attempts;
        self.write_contract(json!(attempts), None)
    }

    /// Write the contract with another attempt count.
    fn agree_attempts(&mut self, attempts: u64) -> TestResult<()> {
        self.write_contract(json!(attempts), None)
    }

    /// Write the contract with an arbitrary attempt value.
    fn agree_attempts_value(&mut self, attempts: Value) -> TestResult<()> {
        self.write_contract(attempts, None)
    }

    /// Write the contract with one extra field.
    fn agree_note(&mut self, note: &str) -> TestResult<()> {
        let attempts = self.attempts;
        self.write_contract(json!(attempts), Some(note))
    }

    /// Replace the confirmation families and reseal the campaign and contract.
    fn resize(&mut self, size: usize) -> TestResult<()> {
        self.size = size;
        for name in NAMES {
            let path = self.root.join(name).join("confirm.json");
            let mut plan: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            let mut families = Map::new();
            for offset in 0..size {
                let index = 6 + offset;
                let mut member = Map::new();
                member.insert(format!("t{index}"), json!(["new"]));
                families.insert(format!("f{index}"), Value::Object(member));
            }
            if let Some(object) = plan.as_object_mut() {
                object.insert("families".to_owned(), Value::Object(families));
            }
            fs::write(&path, serde_json::to_string(&plan)?)?;
        }
        self.seal()
    }

    /// Run one shared-confirmation subcommand and capture its outcome.
    fn shared_outcome(&self, command: &str, rest: &[&str]) -> LedgerOutcome {
        let mut args = vec![
            command.to_owned(),
            self.root.display().to_string(),
            "--contract-sha256".to_owned(),
            self.contract.clone(),
        ];
        args.extend(rest.iter().map(|token| (*token).to_owned()));
        shared_run(&args)
    }

    /// Run one shared-confirmation subcommand and parse its report.
    fn do_shared(&self, command: &str) -> (i32, Result<Value, String>) {
        parsed(&self.shared_outcome(command, &[]))
    }

    /// Run one shared ledger command; `new` opens the selection ledger and
    /// `run` records one stage run.
    fn ledger_shared(
        &self,
        command: &str,
        name: &str,
        stage: &str,
        rest: &[&str],
    ) -> LedgerOutcome {
        let mut args = vec![
            command.to_owned(),
            self.root.display().to_string(),
            "--contract-sha256".to_owned(),
            self.contract.clone(),
            "--rival".to_owned(),
            name.to_owned(),
        ];
        if command != "new" {
            args.extend(["--stage".to_owned(), stage.to_owned()]);
        }
        args.extend(rest.iter().map(|token| (*token).to_owned()));
        shared_run(&args)
    }

    /// Launch one shared run of one cell.
    fn launch_shared(
        &self,
        name: &str,
        stage: &str,
        arm: &str,
        index: u64,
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
        let task = format!("t{index}");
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
        Ok(self.ledger_shared("run", name, stage, &rest).exit_code)
    }

    /// The learned arm passes its first `wins` selection families; the
    /// controls pass none.
    fn fill_select(&self, name: &str, wins: usize) -> TestResult<()> {
        for arm in ARMS {
            for (position, index) in SELECT.iter().enumerate() {
                let won = arm == "learned" && position < wins;
                let outcome = self.launch_shared(name, "select", arm, *index, won, "ok")?;
                assert_eq!(outcome, 0, "{name} {arm} t{index} did not finish");
            }
        }
        Ok(())
    }

    /// Create both selection ledgers and fill them.
    fn screen(&self) -> TestResult<()> {
        for (name, wins) in [("alpha", 3_usize), ("beta", 6)] {
            let outcome = self.ledger_shared("new", name, "select", &[]);
            assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
            self.fill_select(name, wins)?;
        }
        Ok(())
    }

    /// The learned arm passes its first `wins` confirmation families; the
    /// controls pass none.
    fn fill_confirm(&self, wins: usize, skip: &[(&str, u64)]) -> TestResult<()> {
        for arm in ARMS {
            for offset in 0..self.size {
                let index = 6 + offset;
                let index = u64::try_from(index)?;
                if skip
                    .iter()
                    .any(|(skip_arm, skip_index)| *skip_arm == arm && *skip_index == index)
                {
                    continue;
                }
                let won = arm == "learned" && offset < wins;
                let outcome = self.launch_shared("beta", "confirm", arm, index, won, "ok")?;
                assert_eq!(outcome, 0, "beta {arm} t{index} did not finish");
            }
        }
        Ok(())
    }

    /// Run the ordinary campaign command, which knows nothing of the contract.
    fn plain(&self, command: &str) -> (i32, Result<Value, String>) {
        let outcome = run_with_transport(
            &[
                "rival-confirmation".to_owned(),
                command.to_owned(),
                self.root.display().to_string(),
                "--campaign-sha256".to_owned(),
                self.campaign_pin.clone(),
            ],
            &FsTransport,
        );
        parsed_cli(&outcome)
    }

    /// Run one ordinary attempt-ledger subcommand on one rival's stage ledger.
    fn plain_ledger(&self, command: &str, name: &str, stage: &str, rest: &[&str]) -> LedgerOutcome {
        let here = self.root.join(name);
        let mut args = vec![
            command.to_owned(),
            here.join(format!("{stage}.jsonl")).display().to_string(),
            "--plan".to_owned(),
            here.join(format!("{stage}.json")).display().to_string(),
        ];
        args.extend(rest.iter().map(|token| (*token).to_owned()));
        ledger_run(&args)
    }

    /// The existing content-placebo command, with a plan digest that does not
    /// carry the contract binding.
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
            let outcome = self.plain_ledger("results", name, stage, &[]);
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

/// The default nine confirmation families, the fewest that can reach 1/400.
fn fixture() -> TestResult<Shared> {
    let mut camp = Shared::new()?;
    camp.resize(9)?;
    Ok(camp)
}

/// Screen both rivals and select the leader.
fn pick(camp: &Shared) -> TestResult<()> {
    camp.screen()?;
    let (code, got) = camp.do_shared("select");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["winner"], json!("beta"));
    assert_eq!(got["cutoff"], json!("1/400"));
    Ok(())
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

#[test]
fn nine_steady_gains_pass_and_the_cutoff_is_reported() -> TestResult {
    let camp = fixture()?;
    let (code, got) = camp.do_shared("check");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["cutoff"], json!("1/400"));
    pick(&camp)?;
    camp.fill_confirm(9, &[])?;
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["decision"], json!("content_supported"));
    assert_eq!(got["cutoff"], json!("1/400"));
    assert_eq!(got["reasons"], json!([]));
    let expected = json!({
        "gain_points": 100.0,
        "p_value": 1.0_f64 / 512.0,
        "shown": true,
    });
    let against = got["against"]
        .as_object()
        .ok_or_else(|| failure("missing against"))?;
    assert_eq!(against.len(), 3);
    for entry in against.values() {
        assert_eq!(entry, &expected);
    }
    assert_eq!(got["against_if_retries_count_against"], got["against"]);
    Ok(())
}

#[test]
fn a_tied_origin_drops_out_and_misses_the_cutoff() -> TestResult {
    let camp = fixture()?;
    pick(&camp)?;
    camp.fill_confirm(8, &[])?;
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("hold"));
    assert_eq!(
        got["against"]["absent"],
        json!({"gain_points": 88.89, "p_value": 1.0_f64 / 256.0, "shown": false})
    );
    Ok(())
}

#[test]
fn one_weak_control_is_enough_to_hold() -> TestResult {
    let camp = fixture()?;
    pick(&camp)?;
    camp.fill_confirm(9, &[("reminder", 6)])?;
    assert_eq!(
        camp.launch_shared("beta", "confirm", "reminder", 6, true, "ok")?,
        0
    );
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("hold"));
    assert_eq!(got["reasons"], json!(["gain over reminder not shown"]));
    Ok(())
}

fn retried_rows_must_pass_shared_cutoff(arm: &str) -> TestResult {
    let camp = fixture()?;
    pick(&camp)?;
    assert_eq!(
        camp.launch_shared("beta", "confirm", arm, 6, false, "crash")?,
        1
    );
    camp.fill_confirm(9, &[])?;
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    assert_eq!(got["retried_rows"][arm], json!(1));
    assert_eq!(got["against"]["absent"]["shown"], json!(true));
    assert_eq!(
        got["against_if_retries_count_against"]["absent"]["p_value"],
        json!(1.0_f64 / 256.0)
    );
    assert!(got["reasons"].as_array().is_some_and(|reasons| {
        reasons.contains(&json!("gain over absent depends on retried rows"))
    }));
    Ok(())
}

#[test]
fn retried_learned_rows_must_pass_the_shared_cutoff_too() -> TestResult {
    retried_rows_must_pass_shared_cutoff("learned")
}

#[test]
fn retried_absent_rows_must_pass_the_shared_cutoff_too() -> TestResult {
    retried_rows_must_pass_shared_cutoff("absent")
}

#[test]
fn a_retry_that_cannot_matter_does_not_block() -> TestResult {
    let mut camp = fixture()?;
    camp.resize(10)?;
    pick(&camp)?;
    assert_eq!(
        camp.launch_shared("beta", "confirm", "learned", 6, false, "null")?,
        0
    );
    camp.fill_confirm(10, &[])?;
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(got["decision"], json!("content_supported"));
    assert_eq!(
        got["against_if_retries_count_against"]["absent"]["p_value"],
        json!(1.0_f64 / 512.0)
    );
    Ok(())
}

#[test]
fn unscored_rows_show_no_p_values() -> TestResult {
    let camp = fixture()?;
    pick(&camp)?;
    assert_eq!(
        camp.launch_shared("beta", "confirm", "learned", 6, false, "crash")?,
        1
    );
    camp.fill_confirm(9, &[("learned", 6)])?;
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    assert!(got["against"].is_null());
    Ok(())
}

#[test]
fn contract_must_match_before_opening_a_second_rival() -> TestResult {
    let mut camp = fixture()?;
    assert_eq!(
        camp.ledger_shared("new", "alpha", "select", &[]).exit_code,
        0
    );
    camp.agree_attempts(1)?;
    assert_eq!(camp.do_shared("check").0, 2);
    assert_eq!(
        camp.ledger_shared("new", "beta", "select", &[]).exit_code,
        2
    );
    assert!(!camp.root.join("beta").join("select.jsonl").exists());
    camp.agree()?;
    assert_eq!(
        camp.ledger_shared("new", "beta", "select", &[]).exit_code,
        0
    );
    Ok(())
}

#[test]
fn attempts_cannot_change_after_the_first_run() -> TestResult {
    let mut camp = fixture()?;
    let old = camp.contract.clone();
    assert_eq!(
        camp.ledger_shared("new", "alpha", "select", &[]).exit_code,
        0
    );
    camp.agree_attempts(1)?;
    let outcome = camp.ledger_shared(
        "run",
        "alpha",
        "select",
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
            "true",
        ],
    );
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("another plan"));
    camp.contract = old;
    let (code, error) = camp.do_shared("check");
    assert_eq!(code, 2);
    assert!(refused(error)?.contains("contract digest"));
    Ok(())
}

#[test]
fn attempts_cannot_change_after_selection_or_a_miss() -> TestResult {
    let mut camp = fixture()?;
    pick(&camp)?;
    camp.fill_confirm(8, &[])?;
    assert_eq!(
        camp.do_shared("confirm").1.map_err(failure)?["decision"],
        json!("hold")
    );
    camp.agree_attempts(1)?;
    assert!(refused(camp.do_shared("confirm").1)?.contains("another plan"));
    fs::remove_file(camp.root.join("selection.json"))?;
    fs::rename(
        camp.root.join("beta").join("confirm.jsonl"),
        camp.root.join("kept"),
    )?;
    assert!(refused(camp.do_shared("select").1)?.contains("another plan"));
    Ok(())
}

#[test]
fn a_miss_cannot_be_read_again_at_five_percent() -> TestResult {
    let camp = fixture()?;
    pick(&camp)?;
    camp.fill_confirm(8, &[])?;
    assert_eq!(
        camp.do_shared("confirm").1.map_err(failure)?["decision"],
        json!("hold")
    );
    assert!(refused(camp.plain("confirm").1)?.contains("another plan"));
    let results = camp.plain_ledger("results", "beta", "confirm", &[]);
    assert_eq!(results.exit_code, 2);
    assert!(results.stderr.contains("another plan"));
    assert!(
        refused(
            camp.old_scorer("beta", "confirm", Some(&json!({"rows": []})))?
                .1
        )?
        .contains("another plan")
    );
    Ok(())
}

#[test]
fn ordinary_runs_cannot_be_moved_under_a_contract() -> TestResult {
    let camp = fixture()?;
    for name in NAMES {
        assert_eq!(camp.plain_ledger("new", name, "select", &[]).exit_code, 0);
    }
    assert!(refused(camp.do_shared("select").1)?.contains("another plan"));
    Ok(())
}

#[test]
fn a_panel_that_can_never_pass_is_refused_before_any_run() -> TestResult {
    let mut camp = fixture()?;
    camp.resize(8)?;
    let (code, error) = camp.do_shared("check");
    assert_eq!(code, 2);
    assert!(refused(error)?.contains("8 independent origins can never reach p < 1/400"));
    camp.resize(9)?;
    if let Some(origins) = camp.origins.as_mut() {
        origins["families"]["f6"] = json!(["a"]);
        origins["families"]["f7"] = json!(["a"]);
    }
    camp.campaign_seal()?;
    camp.agree()?;
    let (_, error) = camp.do_shared("check");
    assert!(refused(error)?.contains("8 independent origins"));
    Ok(())
}

#[test]
fn siblings_are_one_origin_in_both_tests() -> TestResult {
    let mut camp = fixture()?;
    camp.resize(10)?;
    if let Some(origins) = camp.origins.as_mut() {
        origins["families"]["f6"] = json!(["a"]);
        origins["families"]["f7"] = json!(["a"]);
    }
    camp.campaign_seal()?;
    camp.agree()?;
    pick(&camp)?;
    assert_eq!(
        camp.launch_shared("beta", "confirm", "learned", 8, false, "null")?,
        0
    );
    camp.fill_confirm(10, &[])?;
    let (code, got) = camp.do_shared("confirm");
    let got = got.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(got["decision"], json!("unknown"));
    assert_eq!(got["independent_units"], json!(9));
    assert_eq!(got["against"]["absent"]["p_value"], json!(1.0_f64 / 512.0));
    assert_eq!(
        got["against_if_retries_count_against"]["absent"]["p_value"],
        json!(1.0_f64 / 256.0)
    );
    Ok(())
}

#[test]
fn unusable_counts_are_refused() -> TestResult {
    for value in [
        json!(0),
        json!(-1),
        json!(10_001),
        json!(20.0),
        json!(true),
        json!("20"),
        Value::Null,
    ] {
        let mut camp = fixture()?;
        camp.agree_attempts_value(value)?;
        let (code, error) = camp.do_shared("check");
        assert_eq!(code, 2);
        assert!(refused(error)?.contains("promotion_attempts"));
    }
    Ok(())
}

#[test]
fn extra_fields_and_missing_origins_are_refused() -> TestResult {
    let mut camp = fixture()?;
    camp.agree_note("x")?;
    assert!(refused(camp.do_shared("check").1)?.contains("contract must hold"));
    camp.origins = None;
    camp.campaign_seal()?;
    camp.agree()?;
    assert!(refused(camp.do_shared("check").1)?.contains("records no origins"));
    Ok(())
}

#[test]
fn minimum_gain_still_applies() -> TestResult {
    let mut families = Map::new();
    for family in 0..20_u64 {
        let mut members = Map::new();
        for task in 0..10_u64 {
            members.insert(format!("t{}", 10 * family + task), json!(["v"]));
        }
        families.insert(format!("{family}"), Value::Object(members));
    }
    let mut score: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
    for arm in ARMS {
        for family in 0..20_u64 {
            for task in 0..10_u64 {
                let bump = u64::from(arm == "learned");
                let passed = task < 5 + bump;
                score.insert(
                    (
                        arm.to_owned(),
                        format!("t{}", 10 * family + task),
                        "v".to_owned(),
                        0,
                    ),
                    Some(passed),
                );
            }
        }
    }
    let units: Vec<Vec<String>> = (0..20_u64)
        .map(|family| vec![format!("{family}")])
        .collect();
    for (points, shown) in [(10_i64, true), (11_i64, false)] {
        let plan = json!({
            "tasks_sha256": "a".repeat(64),
            "grader_sha256": "b".repeat(64),
            "settings_sha256": "c".repeat(64),
            "matched_sha256": "d".repeat(64),
            "base_sha256": "e".repeat(64),
            "arms": {
                "learned": "1".repeat(64),
                "unrelated": "2".repeat(64),
                "reminder": "3".repeat(64),
                "absent": null,
            },
            "terms": ["x"],
            "learned_from": ["seen"],
            "families": Value::Object(families.clone()),
            "repeats": 1,
            "max_requests": 20,
            "max_attempts": 2,
            "min_gain_points": points,
            "attempt_ledger": true,
        });
        let cutoff = BigRational::new(BigInt::from(1), BigInt::from(400));
        let report = against(&plan, &score, &units, &cutoff)?;
        assert_eq!(report["absent"]["shown"], json!(shown));
        let ordinary = BigRational::new(BigInt::from(1), BigInt::from(20));
        let ordinary_report = against(&plan, &score, &units, &ordinary)?;
        assert_eq!(ordinary_report["absent"]["shown"], json!(shown));
    }
    Ok(())
}

#[test]
fn a_symlinked_contract_is_refused() -> TestResult {
    let camp = fixture()?;
    let path = camp.root.join("shared-confirmation.json");
    let target = camp.root.join("contract-copy.json");
    fs::rename(&path, &target)?;
    std::os::unix::fs::symlink(&target, &path)?;
    let outcome = camp.shared_outcome("check", &[]);
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("symbolic link refused"));
    Ok(())
}

#[test]
fn a_symlinked_campaign_folder_is_refused() -> TestResult {
    let camp = fixture()?;
    let linked = camp.root.parent().map_or_else(
        || PathBuf::from("linked-campaign"),
        |parent| parent.join("linked-campaign"),
    );
    std::os::unix::fs::symlink(&camp.root, &linked)?;
    for command in ["check", "select", "confirm"] {
        let outcome = shared_run(&[
            command.to_owned(),
            linked.display().to_string(),
            "--contract-sha256".to_owned(),
            camp.contract.clone(),
        ]);
        assert_eq!(outcome.exit_code, 2, "{command}");
        assert!(
            outcome.stderr.contains("symbolic link refused"),
            "{command} must refuse the linked campaign folder"
        );
    }
    let outcome = shared_run(&[
        "new".to_owned(),
        linked.display().to_string(),
        "--contract-sha256".to_owned(),
        camp.contract.clone(),
        "--rival".to_owned(),
        "alpha".to_owned(),
    ]);
    assert_eq!(outcome.exit_code, 2);
    assert!(outcome.stderr.contains("symbolic link refused"));
    Ok(())
}

#[test]
fn concurrent_starters_under_different_contracts_serialize() -> TestResult {
    let mut camp = fixture()?;
    let twenty = camp.contract.clone();
    camp.agree_attempts(1)?;
    let one = camp.contract.clone();
    let contract_path = camp.root.join("shared-confirmation.json");
    let one_bytes = fs::read(&contract_path)?;
    camp.agree()?;
    if camp.contract != twenty {
        return Err(failure(
            "the restored twenty-attempt contract changed digest",
        ));
    }
    let twenty_bytes = fs::read(&contract_path)?;
    let root = camp.root.clone();

    // Each starter loads its conflicting contract before either one reaches
    // the folder lock.
    fs::write(&contract_path, &twenty_bytes)?;
    let (rivals_twenty, _, _) = shared_confirmation::load(&root, &twenty)?;
    fs::write(&contract_path, &one_bytes)?;
    let (rivals_one, _, _) = shared_confirmation::load(&root, &one)?;

    // Hold the folder lock until both starters are ready to enter
    // create_rival_ledger.
    let held = fs::File::open(&root)?;
    held.lock()?;
    let ready = std::sync::Barrier::new(3);
    let (alpha, beta) = std::thread::scope(|scope| {
        let alpha = scope.spawn(|| {
            ready.wait();
            create_rival_ledger(&root, &rivals_twenty, "alpha")
        });
        let beta = scope.spawn(|| {
            ready.wait();
            create_rival_ledger(&root, &rivals_one, "beta")
        });
        ready.wait();
        if let Err(error) = held.unlock() {
            panic!("folder lock must unlock: {error}");
        }
        drop(held);
        (alpha.join(), beta.join())
    });
    let alpha = alpha.map_err(|_| failure("the alpha starter panicked"))?;
    let beta = beta.map_err(|_| failure("the beta starter panicked"))?;
    let (winner, challenger, winner_contract, winner_bytes, rival_contract, rival_bytes) = match (
        alpha.as_ref().err(),
        beta.as_ref().err(),
    ) {
        (None, Some(error)) => ("alpha", error, &twenty, &twenty_bytes, &one, &one_bytes),
        (Some(error), None) => ("beta", error, &one, &one_bytes, &twenty, &twenty_bytes),
        (None, None) => {
            return Err(failure("both starters opened a ledger"));
        }
        (Some(alpha_error), Some(beta_error)) => {
            return Err(failure(format!(
                "expected exactly one starter to succeed, got alpha={alpha_error} and beta={beta_error}"
            )));
        }
    };
    assert!(
        challenger.to_string().contains("another plan"),
        "{challenger}"
    );
    let alpha_ledger = root.join("alpha").join("select.jsonl");
    let beta_ledger = root.join("beta").join("select.jsonl");
    assert_eq!(alpha_ledger.exists(), winner == "alpha");
    assert_eq!(beta_ledger.exists(), winner == "beta");
    let ledger = if winner == "alpha" {
        &alpha_ledger
    } else {
        &beta_ledger
    };
    assert_eq!(fs::read_to_string(ledger)?.lines().count(), 1);
    fs::write(&contract_path, winner_bytes)?;
    let (code, report) = parsed(&shared_run(&[
        "check".to_owned(),
        root.display().to_string(),
        "--contract-sha256".to_owned(),
        (*winner_contract).clone(),
    ]));
    let report = report.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(report["decision"], json!("ready"));
    let cutoff = if winner == "alpha" { "1/400" } else { "1/20" };
    assert_eq!(report["cutoff"], json!(cutoff));
    fs::write(&contract_path, rival_bytes)?;
    let refused_check = shared_run(&[
        "check".to_owned(),
        root.display().to_string(),
        "--contract-sha256".to_owned(),
        (*rival_contract).clone(),
    ]);
    assert_eq!(refused_check.exit_code, 2, "{}", refused_check.stderr);
    assert_eq!(refused_check.stdout, "");
    assert!(
        refused_check.stderr.contains("another plan"),
        "{}",
        refused_check.stderr
    );
    Ok(())
}

#[test]
fn shared_new_leaves_no_lock_file_in_the_campaign_folder() -> TestResult {
    let camp = fixture()?;
    let before: BTreeSet<String> = fs::read_dir(camp.root.join("alpha"))?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        camp.ledger_shared("new", "alpha", "select", &[]).exit_code,
        0
    );
    let after: BTreeSet<String> = fs::read_dir(camp.root.join("alpha"))?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    let added: BTreeSet<String> = after.difference(&before).cloned().collect();
    assert_eq!(added, BTreeSet::from(["select.jsonl".to_owned()]));
    Ok(())
}
