//! Contracts for sharing the confirmation cutoff across planned promotion
//! attempts.

#![cfg(unix)]
#![allow(
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue};
use hermes_evolve_verification::cli::{CliOutcome, FsTransport, run_with_transport};
use hermes_evolve_verification::content_placebo::ALPHA;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::matched_baselines::ARMS as MATCHED_ARMS;
use hermes_evolve_verification::power_ceiling::{
    ceiling, ceiling_with_attempts, origins_needed_with_attempts,
};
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

    /// Run with a declared promotion-attempt count and optional extra flags.
    fn ask_attempts(
        &self,
        attempts: i64,
        gain: i64,
        extra: &[&str],
    ) -> (i32, Result<Value, String>) {
        let count = attempts.to_string();
        let mut args = vec!["--promotion-attempts", count.as_str()];
        args.extend_from_slice(extra);
        self.ask(&args, gain)
    }
}

/// Run one successful attempt report and return the command code, whole
/// report, and nested `promotion_attempts` object.
fn promoted(
    camp: &Campaign,
    attempts: i64,
    gain: i64,
    extra: &[&str],
) -> TestResult<(i32, Value, Value)> {
    let (code, result) = camp.ask_attempts(attempts, gain, extra);
    let got = result.map_err(failure)?;
    let promotion = got
        .get("promotion_attempts")
        .cloned()
        .ok_or_else(|| failure("missing promotion_attempts"))?;
    Ok((code, got, promotion))
}

fn cutoff_for(attempts: u64) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::from(20_u64) * BigInt::from(attempts))
}

fn below_cutoff(p_value: f64, cutoff: &BigRational) -> bool {
    match BigRational::from_float(p_value) {
        Some(value) => &value < cutoff,
        None => false,
    }
}

fn scorer_pvalue(gains: &[f64]) -> TestResult<f64> {
    let baseline = vec![0.0_f64; gains.len()];
    Ok(paired_permutation_pvalue(
        &baseline,
        gains,
        PairedPermutationOptions::default(),
    )?)
}

fn scorer_mixed_pvalue(gains: &[f64]) -> TestResult<f64> {
    let baseline = vec![0.0_f64; gains.len()];
    Ok(paired_permutation_pvalue(
        &baseline,
        gains,
        PairedPermutationOptions {
            exact_max_n: 24,
            ..PairedPermutationOptions::default()
        },
    )?)
}

fn choose(origins: usize, wins: usize) -> BigInt {
    let mut result = BigInt::one();
    for index in 0..wins {
        result = result * BigInt::from(origins - index) / BigInt::from(index + 1);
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

/// The exact binomial probability that `accepts` holds when each origin gains
/// `gain` points or loses 100, with a mean of exactly zero.
fn false_pass_rate<F: Fn(usize) -> bool>(origins: usize, gain: i64, accepts: F) -> BigRational {
    let good = BigRational::new(
        BigInt::from(100_u64),
        BigInt::from(100_u64) + BigInt::from(gain),
    );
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

/// Largest exact pass rate of a panel of equal-sized changes when each sign is
/// a fair coin.
fn flip_size(origins: usize, cutoff: &BigRational) -> BigRational {
    let total = BigInt::one() << origins;
    let mut best = BigRational::zero();
    for wins in 0..=origins {
        let mut tail = BigInt::zero();
        for successes in wins..=origins {
            tail += choose(origins, successes);
        }
        let rate = BigRational::new(tail, total.clone());
        if &rate < cutoff && rate > best {
            best = rate;
        }
    }
    best
}

fn ever(origins: usize, cutoff: &BigRational, attempts: usize) -> BigRational {
    let miss = BigRational::one() - flip_size(origins, cutoff);
    BigRational::one() - rational_pow(&miss, attempts)
}

#[test]
fn default_report_is_unchanged() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.label(&[])?;
    let (code, plain) = camp.ask(&[], 10);
    let plain = plain.map_err(failure)?;
    let keys: BTreeSet<&str> = plain
        .as_object()
        .ok_or_else(|| failure("report must be an object"))?
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        BTreeSet::from([
            "scope",
            "stage",
            "families",
            "independent_units",
            "gain_points",
            "max_loss_points",
            "mean_null",
            "flip_null",
            "decision",
        ])
    );
    for attempts in [1_i64, 20] {
        let (code_attempts, got, extra) = promoted(&camp, attempts, 10, &[])?;
        let mut without = got
            .as_object()
            .cloned()
            .ok_or_else(|| failure("report must be an object"))?;
        let removed = without
            .remove("promotion_attempts")
            .ok_or_else(|| failure("missing promotion_attempts"))?;
        assert_eq!(Value::Object(without), plain);
        assert_eq!(code_attempts, code);
        assert_eq!(removed, extra);
        assert_eq!(extra["declared"], json!(attempts));
        assert_eq!(extra["used_by_campaign"], json!(false));
    }
    Ok(())
}

#[test]
fn one_attempt_equals_the_default() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(32, &[])?;
    let (code, got, extra) = promoted(&camp, 1, 10, &[])?;
    assert_eq!(code, 0);
    assert_eq!(
        (
            extra["cutoff"].clone(),
            extra["mean_null"]["max_power_exact"].clone()
        ),
        (json!("1/20"), json!("1"))
    );
    for null in ["mean_null", "flip_null"] {
        let extra_fields = extra[null]
            .as_object()
            .ok_or_else(|| failure("promotion null must be an object"))?;
        let base_fields = got[null]
            .as_object()
            .ok_or_else(|| failure("base null must be an object"))?;
        for (field, value) in extra_fields {
            if let Some(base) = base_fields.get(field) {
                assert_eq!(base, value, "{null}.{field}");
            }
        }
    }
    Ok(())
}

#[test]
fn limit_matches_integer_arithmetic() -> TestResult {
    for attempts in [1_u64, 2, 7, 20, 1000] {
        for loss in [100_i64, 90, 7] {
            for gain in [1_i64, 10, 83, 100] {
                for origins in [5_usize, 9, 24, 63, 200] {
                    let exponent = u32::try_from(origins)?;
                    let top = (BigInt::from(loss) + BigInt::from(gain)).pow(exponent);
                    let bottom = BigInt::from(20_u64)
                        * BigInt::from(attempts)
                        * BigInt::from(loss).pow(exponent);
                    let expected = if top >= bottom {
                        BigRational::one()
                    } else {
                        BigRational::new(top, bottom)
                    };
                    assert_eq!(
                        ceiling_with_attempts(origins, gain, loss, attempts)?,
                        expected,
                        "{origins} origins, {gain}/{loss}, {attempts} attempts"
                    );
                }
            }
        }
    }
    let mut camp = Campaign::new()?;
    camp.label(&[])?;
    let (_, got, extra) = promoted(&camp, 20, 10, &[])?;
    assert_eq!(got["independent_units"], json!(6));
    let expected = BigRational::new(
        BigInt::from(11_u64).pow(6),
        BigInt::from(400_u64) * BigInt::from(10_u64).pow(6),
    );
    assert_eq!(
        extra["mean_null"]["max_power_exact"],
        json!(expected.to_string())
    );
    assert_eq!(extra["cutoff"], json!("1/400"));
    Ok(())
}

#[test]
fn documented_sizes() -> TestResult {
    let needed = [1_u64, 5, 20, 100]
        .iter()
        .map(|attempts| origins_needed_with_attempts(10, 100, *attempts))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(needed, vec![32, 49, 63, 80]);
    Ok(())
}

#[test]
fn enough_for_one_attempt_is_not_enough_for_twenty() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(32, &[])?;
    assert_eq!(camp.ask(&[], 10).0, 0);
    let (code, got, extra) = promoted(&camp, 20, 10, &[])?;
    assert_eq!(
        (
            code,
            got["decision"].clone(),
            got["mean_null"]["steady_gain_can_pass"].clone()
        ),
        (1, json!("too_few_origins"), json!(true))
    );
    assert_eq!(
        (
            extra["mean_null"]["steady_gain_can_pass"].clone(),
            extra["mean_null"]["origins_needed"].clone()
        ),
        (json!(false), json!(63))
    );
    Ok(())
}

#[test]
fn the_mean_edge_is_one_origin() -> TestResult {
    for (families, passes) in [(62_usize, false), (63, true)] {
        let mut camp = Campaign::new()?;
        camp.panel(families, &[])?;
        let (code, _, extra) = promoted(&camp, 20, 10, &[])?;
        assert_eq!(code == 0, passes);
        assert_eq!(
            extra["mean_null"]["steady_gain_can_pass"].as_bool(),
            Some(passes)
        );
    }
    Ok(())
}

#[test]
fn the_flip_edge_matches_the_scorer() -> TestResult {
    for (attempts, needed) in [(1_i64, 5_usize), (5, 7), (20, 9), (100, 11), (10_000, 18)] {
        let second = needed + usize::from(needed < 6);
        for origins in [needed.saturating_sub(1).max(6), second] {
            let mut camp = Campaign::new()?;
            camp.panel(origins, &[])?;
            let (_, _, extra) = promoted(&camp, attempts, 10, &[])?;
            let flip = &extra["flip_null"];
            let p_value = scorer_pvalue(&vec![1.0_f64; origins])?;
            let cutoff = cutoff_for(u64::try_from(attempts)?);
            assert_eq!(flip["smallest_p_value"].as_f64(), Some(p_value));
            assert_eq!(flip["origins_needed"], json!(needed));
            let real = [p_value; 3];
            let passes = real.iter().all(|value| below_cutoff(*value, &cutoff));
            assert_eq!(flip["steady_gain_passes"].as_bool(), Some(passes));
            assert_eq!(passes, origins >= needed);
            let (_, _, low) = promoted(&camp, attempts, 9, &[])?;
            assert_eq!(low["flip_null"]["steady_gain_passes"], json!(false));
        }
    }
    Ok(())
}

#[test]
fn sampling_limit_matches_the_scorer() -> TestResult {
    for (origins, attempts, passes) in [
        (6_usize, 1_i64, true),
        (6, 2, false),
        (24, 1001, true),
        (25, 1000, true),
        (25, 1001, false),
        (40, 1001, false),
    ] {
        let mut camp = Campaign::new()?;
        camp.panel(origins, &[])?;
        let (_, _, extra) = promoted(&camp, attempts, 10, &[])?;
        let flip = &extra["flip_null"];
        let mut gains = vec![2.0_f64; origins - 1];
        gains.push(-1.0_f64);
        let p_value = scorer_mixed_pvalue(&gains)?;
        let cutoff = cutoff_for(u64::try_from(attempts)?);
        assert_eq!(flip["no_ties_example_p_value"].as_f64(), Some(p_value));
        let expected = if origins <= 24 {
            2.0_f64.powi(1 - i32::try_from(origins)?)
        } else {
            1.0 / 20_001.0
        };
        assert_eq!(p_value, expected);
        assert_eq!(flip["no_ties_example_below_cutoff"].as_bool(), Some(passes));
        assert_eq!(below_cutoff(p_value, &cutoff), passes);
    }
    Ok(())
}

#[test]
fn tied_origins_do_not_force_sampling() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(25, &[])?;
    let (_, _, extra) = promoted(&camp, 1001, 10, &[])?;
    let flip = &extra["flip_null"];
    assert!(flip.get("uneven_loss_can_pass").is_none());
    assert_eq!(flip["no_ties_example_below_cutoff"], json!(false));
    let mut gains = vec![2.0_f64; 15];
    gains.push(-1.0_f64);
    gains.extend(vec![0.0_f64; 9]);
    let p_value = scorer_pvalue(&gains)?;
    let cutoff = BigRational::new(BigInt::one(), BigInt::from(20_020_u64));
    assert!(below_cutoff(p_value, &cutoff));
    Ok(())
}

#[test]
fn siblings_count_once() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.panel(
        10,
        &[("f6", vec!["a"]), ("f7", vec!["a", "b"]), ("f8", vec!["b"])],
    )?;
    let (_, got, extra) = promoted(&camp, 20, 10, &[])?;
    assert_eq!(
        (got["families"].clone(), got["independent_units"].clone()),
        (json!(10), json!(8))
    );
    assert_eq!(extra["flip_null"]["steady_gain_passes"], json!(false));
    Ok(())
}

#[test]
fn repeated_attempts_share_the_error_but_controls_do_not() -> TestResult {
    let one_in_twenty = BigRational::new(BigInt::one(), BigInt::from(20_u64));
    let one_in_four_hundred = BigRational::new(BigInt::one(), BigInt::from(400_u64));
    let first = ever(5, &one_in_twenty, 20);
    assert!(BigRational::new(BigInt::from(46_u64), BigInt::from(100_u64)) < first);
    assert!(first < BigRational::new(BigInt::from(48_u64), BigInt::from(100_u64)));
    let second = ever(9, &one_in_four_hundred, 20);
    assert!(BigRational::zero() < second);
    assert!(second < one_in_twenty);

    let mut passes = 0_usize;
    for mask in 0_u32..32 {
        let mut gains = Vec::with_capacity(5);
        for origin in 0_u32..5 {
            gains.push(if mask & (1_u32 << origin) == 0 {
                1.0_f64
            } else {
                -1.0_f64
            });
        }
        let p_value = scorer_pvalue(&gains)?;
        let mean_points = gains.iter().sum::<f64>() / 5.0 * 10.0;
        let control_passes = p_value < ALPHA && mean_points >= 10.0;
        let controls = [control_passes; 3];
        if controls.iter().all(|value| *value) {
            passes += 1;
        }
    }
    assert_eq!(
        BigRational::new(BigInt::from(passes), BigInt::from(32_u64)),
        BigRational::new(BigInt::one(), BigInt::from(32_u64))
    );
    Ok(())
}

#[test]
fn same_candidate_attempts_do_not_raise_the_ceiling() -> TestResult {
    for attempts in [2_u64, 5, 20] {
        for origins in [5_usize, 9, 20] {
            let base = ceiling(origins, 10, 100)?;
            let scaled = BigRational::from_integer(BigInt::from(attempts))
                * ceiling_with_attempts(origins, 10, 100, attempts)?;
            assert_eq!(scaled, base);
        }
    }
    Ok(())
}

#[test]
fn sharing_does_not_repair_the_null() -> TestResult {
    let cutoff = BigRational::new(BigInt::one(), BigInt::from(400_u64));
    let mut accepted = Vec::new();
    for bad in 0..=9 {
        let mut gains = vec![1.0_f64; 9 - bad];
        gains.extend(vec![-5.0_f64; bad]);
        let p_value = scorer_pvalue(&gains)?;
        accepted.push(below_cutoff(p_value, &cutoff));
    }
    let observed = false_pass_rate(9, 10, |losses| {
        accepted.get(losses).copied().unwrap_or(false)
    });
    let expected = rational_pow(
        &BigRational::new(BigInt::from(10_u64), BigInt::from(11_u64)),
        9,
    );
    assert_eq!(observed, expected);
    assert!(expected > BigRational::new(BigInt::from(2_u64), BigInt::from(5_u64)));
    Ok(())
}

#[test]
fn unusable_counts_are_refused() -> TestResult {
    let mut camp = Campaign::new()?;
    camp.label(&[])?;
    for attempts in [0_i64, -1, 10_001] {
        let (code, result) = camp.ask_attempts(attempts, 10, &[]);
        assert_eq!(code, 2);
        let error = refused(result)?;
        assert!(error.contains("promotion attempts"), "{error}");
    }
    Ok(())
}

#[test]
fn validator_still_decides_first() -> TestResult {
    let mut camp = Campaign::new()?;
    let (code, result) = camp.ask_attempts(20, 10, &[]);
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("records no origins"));
    camp.label(&[])?;
    let path = camp.root.join("alpha").join("confirm.json");
    let mut plan: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
    plan.as_object_mut()
        .ok_or_else(|| failure("confirm plan must be an object"))?
        .insert("min_gain_points".to_owned(), json!(1));
    fs::write(&path, serde_json::to_string(&plan)?)?;
    let (code, result) = camp.ask_attempts(20, 10, &[]);
    assert_eq!(code, 2);
    assert!(refused(result)?.contains("digest mismatch"));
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
    let _ = promoted(&camp, 20, 10, &[])?;
    assert_eq!(before, snapshot(&camp.root)?);
    Ok(())
}
