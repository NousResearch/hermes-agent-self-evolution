//! Contracts for estimating confirmation power by independent origin.

#![cfg(unix)]
#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue};
use hermes_evolve_verification::cli::{CliOutcome, FsTransport, run_with_transport};
use hermes_evolve_verification::content_placebo::ALPHA;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::power_ceiling::{ceiling, origins_needed};
use hermes_evolve_verification::skill_gate_report::CONSTRAINTS;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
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

fn parsed(outcome: &CliOutcome) -> (i32, Result<Value, String>) {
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

/// One pinned campaign with optional declared origins.
struct Campaign {
    /// Kept alive so the campaign folder exists for the whole test.
    #[allow(dead_code)]
    dir: TempDir,
    root: PathBuf,
    origins: Option<Value>,
    pin: String,
}

impl Campaign {
    /// Build a sealed campaign with two valid rivals and their matched panels.
    fn new() -> TestResult<Self> {
        let dir = TempDir::new()?;
        let root = dir.path().join("campaign");
        for (name, word) in NAMES.iter().zip(WORDS) {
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
        fs::write(&path, serde_json::to_string(&Value::Object(campaign))?)?;
        self.pin = pin(&path)?;
        Ok(())
    }

    /// Add named families to both rivals' confirmation plans and reseal.
    fn add_confirm_families(&mut self, extras: &[String]) -> TestResult<()> {
        for name in NAMES {
            let path = self.root.join(name).join("confirm.json");
            let mut plan: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            let families = plan
                .get_mut("families")
                .and_then(Value::as_object_mut)
                .ok_or_else(|| failure("missing confirm families"))?;
            for extra in extras {
                let mut member = Map::new();
                member.insert(format!("task-{extra}"), json!(["new"]));
                families.insert(extra.clone(), Value::Object(member));
            }
            fs::write(&path, serde_json::to_string(&plan)?)?;
        }
        self.seal()
    }

    /// Give every family its own origin, except those named in `shared`.
    fn label(&mut self, shared: &[(&str, Vec<&str>)]) -> TestResult<()> {
        let matched_plan: Value = serde_json::from_str(&fs::read_to_string(
            self.root.join("alpha").join("matched-plan.json"),
        )?)?;
        let scenarios = matched_plan
            .get("scenarios")
            .and_then(Value::as_object)
            .ok_or_else(|| failure("missing matched scenarios"))?;
        let names = [
            "seen", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
        ];
        let mut families = Map::new();
        for name in names {
            let labels = shared.iter().find(|entry| entry.0 == name).map_or_else(
                || vec![format!("repo-{name}")],
                |entry| entry.1.iter().map(|label| (*label).to_owned()).collect(),
            );
            families.insert(name.to_owned(), json!(labels));
        }
        let mut matched = Map::new();
        for task in scenarios.keys() {
            matched.insert(task.clone(), json!(["repo-prior"]));
        }
        self.origins = Some(json!({"families": families, "matched_tasks": matched}));
        self.seal()
    }

    /// Add extra confirmation families and label them, then reseal.
    fn panel(&mut self, families: usize, shared: &[(&str, Vec<&str>)]) -> TestResult<()> {
        let extra_count = families.saturating_sub(CONFIRM.len());
        let extras: Vec<String> = (0..extra_count).map(|index| format!("g{index}")).collect();
        self.add_confirm_families(&extras)?;
        self.label(shared)?;
        let Some(Value::Object(origins)) = &mut self.origins else {
            return Err(failure("missing origins"));
        };
        let labels = origins
            .get_mut("families")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| failure("missing family origins"))?;
        for extra in &extras {
            let names = shared
                .iter()
                .find(|entry| entry.0 == extra.as_str())
                .map_or_else(
                    || vec![format!("repo-{extra}")],
                    |entry| entry.1.iter().map(|name| (*name).to_owned()).collect(),
                );
            labels.insert(extra.clone(), json!(names));
        }
        self.seal()
    }

    /// Run one rival-confirmation subcommand and capture its outcome.
    fn do_cmd(&self, cmd: &str) -> (i32, Result<Value, String>) {
        let outcome = run_with_transport(
            &[
                "rival-confirmation".to_owned(),
                cmd.to_owned(),
                self.root.display().to_string(),
                "--campaign-sha256".to_owned(),
                self.pin.clone(),
            ],
            &FsTransport,
        );
        parsed(&outcome)
    }

    /// Run the power-ceiling command and capture its outcome.
    fn ask(&self, extra: &[&str], gain: i64) -> (i32, Result<Value, String>) {
        let mut args = vec![
            "power-ceiling".to_owned(),
            self.root.display().to_string(),
            "--campaign-sha256".to_owned(),
            self.pin.clone(),
            "--gain-points".to_owned(),
            gain.to_string(),
        ];
        args.extend(extra.iter().map(|token| (*token).to_owned()));
        parsed(&run_with_transport(&args, &FsTransport))
    }
}

fn expected_ceiling(origins: usize, gain: i64, loss: i64) -> TestResult<BigRational> {
    let exponent = u32::try_from(origins)?;
    let top = BigInt::from(loss + gain).pow(exponent);
    let bottom = BigInt::from(20) * BigInt::from(loss).pow(exponent);
    if top >= bottom {
        Ok(BigRational::one())
    } else {
        Ok(BigRational::new(top, bottom))
    }
}

/// The exact binomial probability that `accepts` holds when each origin gains
/// `gain` points or loses 100, with a mean of exactly zero.
fn false_pass_rate<F: Fn(usize) -> bool>(origins: usize, gain: i64, accepts: F) -> BigRational {
    let good = BigRational::new(BigInt::from(100), BigInt::from(100 + gain));
    let bad = BigRational::one() - good.clone();
    let mut total = BigRational::zero();
    for losses in 0..=origins {
        if accepts(losses) {
            total += BigRational::from_integer(choose(origins, losses))
                * rational_pow(&good, origins - losses)
                * rational_pow(&bad, losses);
        }
    }
    total
}

fn choose(n: usize, k: usize) -> BigInt {
    let mut result = BigInt::one();
    for index in 0..k {
        result = result * BigInt::from(n - index) / BigInt::from(index + 1);
    }
    result
}

fn rational_pow(base: &BigRational, exponent: usize) -> BigRational {
    let mut result = BigRational::one();
    for _ in 0..exponent {
        result *= base.clone();
    }
    result
}

#[test]
fn known_sizes() -> TestResult {
    let gains = [10, 20, 30, 50];
    assert_eq!(
        gains
            .iter()
            .map(|gain| origins_needed(*gain, 100))
            .collect::<Result<Vec<_>, _>>()?,
        vec![32, 17, 12, 8]
    );
    assert_eq!(
        gains
            .iter()
            .map(|gain| origins_needed(*gain, 90))
            .collect::<Result<Vec<_>, _>>()?,
        vec![29, 15, 11, 7]
    );
    Ok(())
}

#[test]
fn limit_matches_integer_arithmetic() -> TestResult {
    for loss in [100, 90, 7] {
        for gain in 1..=100 {
            for origins in 5..60 {
                assert_eq!(
                    ceiling(origins, gain, loss)?,
                    expected_ceiling(origins, gain, loss)?,
                    "{origins} origins, {gain}/{loss}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn the_edge_is_one_origin() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(31, &[])?;
    let (code, got) = camp.ask(&[], 10);
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            code,
            got["decision"].clone(),
            got["mean_null"]["steady_gain_can_pass"].clone()
        ),
        (1, json!("too_few_origins"), json!(false))
    );
    let power = got["mean_null"]["max_power"]
        .as_f64()
        .ok_or_else(|| failure("missing max power"))?;
    assert!(0.95 < power && power < 1.0);
    assert_eq!(got["mean_null"]["origins_needed"], json!(32));
    Ok(())
}

#[test]
fn enough_origins_are_not_ruled_out() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(32, &[])?;
    let (code, got) = camp.ask(&[], 10);
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            code,
            got["decision"].clone(),
            got["mean_null"]["max_power"].clone()
        ),
        (0, json!("not_ruled_out"), json!(1.0))
    );
    Ok(())
}

#[test]
fn siblings_count_once() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(
        33,
        &[("f6", vec!["a"]), ("f7", vec!["a", "b"]), ("f8", vec!["b"])],
    )?;
    let (code, got) = camp.ask(&[], 10);
    let got = got.map_err(failure)?;
    assert_eq!(
        (
            code,
            got["families"].clone(),
            got["independent_units"].clone()
        ),
        (1, json!(33), json!(31))
    );
    assert_eq!(
        camp.do_cmd("check").1.map_err(failure)?["independent_units"]["confirm"],
        json!(31)
    );
    assert_eq!(ceiling(33, 10, 100)?, BigRational::one());
    Ok(())
}

#[test]
fn the_two_nulls_are_reported_apart() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.label(&[])?;
    let (code, got) = camp.ask(&[], 10);
    let got = got.map_err(failure)?;
    let mean = &got["mean_null"];
    let flip = &got["flip_null"];
    assert_eq!(
        (
            code,
            mean["used_by_campaign"].clone(),
            flip["used_by_campaign"].clone()
        ),
        (1, json!(false), json!(true))
    );
    assert_eq!(mean["steady_gain_can_pass"], json!(false));
    assert_eq!(
        flip.clone(),
        json!({
            "null": flip["null"].clone(),
            "used_by_campaign": true,
            "smallest_p_value": 2_f64.powi(-6),
            "steady_gain_passes": true,
        })
    );
    assert_ne!(mean["null"], flip["null"]);
    assert_eq!(
        camp.ask(&[], 9).1.map_err(failure)?["flip_null"]["steady_gain_passes"],
        json!(false)
    );
    Ok(())
}

#[test]
fn shipped_flip_rule_is_not_a_test_of_the_mean() {
    fn shown(losses: usize) -> bool {
        let n = 6_usize;
        let baseline = vec![0.0_f64; n];
        let evolved: Vec<f64> = (0..n)
            .map(|family| if family < losses { -100.0 } else { 10.0 })
            .collect();
        let p = paired_permutation_pvalue(&baseline, &evolved, PairedPermutationOptions::default())
            .unwrap_or(1.0);
        let gain = evolved.iter().sum::<f64>() / 6.0;
        p < ALPHA && gain >= 10.0
    }
    let good = BigRational::new(BigInt::from(100), BigInt::from(110));
    assert_eq!(false_pass_rate(6, 10, shown), rational_pow(&good, 6));
    assert!(false_pass_rate(6, 10, shown) > BigRational::new(BigInt::from(1), BigInt::from(2)));
}

#[test]
fn wrong_counts_or_losses_would_clear_an_invalid_test() -> TestResult {
    for (real, counted, loss) in [(16, 32, 100), (29, 29, 90)] {
        assert_eq!(ceiling(counted, 10, loss)?, BigRational::one());
        assert!(ceiling(real, 10, 100)? < BigRational::one());
        assert!(
            false_pass_rate(real, 10, |losses| losses == 0)
                > BigRational::new(BigInt::from(1), BigInt::from(20))
        );
        assert!(
            false_pass_rate(32, 10, |losses| losses == 0)
                < BigRational::new(BigInt::from(1), BigInt::from(20))
        );
    }
    Ok(())
}

#[test]
fn declared_loss_is_reported() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(29, &[])?;
    assert_eq!(camp.ask(&[], 10).0, 1);
    let (code, got) = camp.ask(&["--max-loss-points", "90"], 10);
    let got = got.map_err(failure)?;
    assert_eq!((code, got["max_loss_points"].clone()), (0, json!(90)));
    Ok(())
}

#[test]
fn unusable_requests_are_refused() -> TestResult {
    let mut camp = Campaign::new()?;
    assert!(refused(camp.ask(&[], 10).1)?.contains("records no origins"));
    camp.label(&[])?;
    for gain in [0, 101, -5] {
        let (code, result) = camp.ask(&[], gain);
        assert_eq!(code, 2);
        assert!(refused(result)?.contains("whole points"));
    }
    for loss in ["0", "101"] {
        let (code, result) = camp.ask(&["--max-loss-points", loss], 10);
        assert_eq!(code, 2);
        assert!(refused(result)?.contains("whole points"));
    }
    camp.pin = "0".repeat(64);
    assert!(refused(camp.ask(&[], 10).1)?.contains("digest mismatch"));
    Ok(())
}

fn snapshot(root: &Path) -> TestResult<BTreeMap<PathBuf, Vec<u8>>> {
    let mut files = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        for entry in fs::read_dir(&directory)? {
            let path = entry?.path();
            let metadata = fs::symlink_metadata(&path)?;
            if metadata.is_dir() {
                stack.push(path);
            } else {
                files.insert(path.clone(), fs::read(&path)?);
            }
        }
    }
    Ok(files)
}

#[test]
fn nothing_is_written() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.label(&[])?;
    let before = snapshot(&camp.root)?;
    let (code, got) = camp.ask(&[], 10);
    assert_eq!(code, 1, "{got:?}");
    assert_eq!(before, snapshot(&camp.root)?);
    Ok(())
}
