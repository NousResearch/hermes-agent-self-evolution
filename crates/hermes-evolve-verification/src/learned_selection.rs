//! Opt-in: when all rivals share one control text and reminder, pick the
//! leader from learned-arm runs alone.
//!
//! `check|new|run|select|confirm DIR --contract-sha256 DIGEST` drives a
//! rival-confirmation campaign plus its pinned `learned-selection.json`
//! contract. One shared control result would subtract the same amount from
//! every rival, so selection ranks the learned arm alone; confirmation still
//! needs all four arms on fresh families. It runs no model. Exit codes: 0
//! done, selected or confirmed; 1 hold or unknown; 2 refused.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use serde_json::{Map, Value};

use crate::attempt_ledger::{self, Cell, LedgerOutcome};
use crate::content_placebo::{cell_score, check_placebo_plan, round_two};
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{dumps_default, is_sha256_str};
use crate::rival_confirmation::{self, Rival, SCOPE};
use crate::util::{
    MAX_DOCUMENT_BYTES, ensure_no_symlink_components, finite_f64_value, rational_to_f64,
    read_bounded,
};

/// The only estimator a learned-selection contract may name.
pub const ESTIMATOR: &str = "learned_mean";
/// The control arms whose planned text every rival must share.
pub const CONTROLS: [&str; 3] = ["unrelated", "reminder", "absent"];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// Refuse a selection ledger that is a symbolic link, that reaches its
/// campaign folder through one, or that exists as anything but a regular
/// file, so no run is ever recorded in, and no lock file is ever created
/// beside, a file outside the campaign.
fn check_ledger_path(path: &Path) -> Result<()> {
    ensure_no_symlink_components(path)?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.file_type().is_file() => Err(value_error(format!(
            "expected a regular ledger file: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Read the pinned contract and its campaign, refusing rivals whose controls
/// differ and binding every selection ledger to the contract.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the contract or campaign is
/// unpinned or unsound, and [`VerificationError::Io`] when a pinned file
/// cannot be read.
pub fn load(folder: &Path, pin: &str) -> Result<(Vec<Rival>, String)> {
    let raw = read_bounded(&folder.join("learned-selection.json"), MAX_DOCUMENT_BYTES)?;
    if !is_sha256_str(pin) || sha256(&raw) != pin {
        return Err(value_error("contract digest mismatch"));
    }
    let contract = rival_confirmation::parse_document(&raw)?;
    let campaign = contract
        .as_object()
        .filter(|contract| {
            contract.len() == 2
                && contract.contains_key("campaign_sha256")
                && contract.contains_key("estimator")
        })
        .and_then(|contract| contract.get("campaign_sha256"))
        .and_then(Value::as_str)
        .filter(|digest| is_sha256_str(digest))
        .ok_or_else(|| {
            value_error(format!(
                "contract must hold campaign_sha256 and estimator {ESTIMATOR}"
            ))
        })?;
    if contract.get("estimator").and_then(Value::as_str) != Some(ESTIMATOR) {
        return Err(value_error(format!(
            "contract must hold campaign_sha256 and estimator {ESTIMATOR}"
        )));
    }
    let mut rivals = rival_confirmation::load(folder, campaign)?;
    // Panels and settings are equal from here on; the controls must be too.
    let shared: Vec<Value> = CONTROLS
        .iter()
        .map(|arm| {
            rivals
                .first()
                .and_then(|first| first.select_arm(arm))
                .cloned()
                .unwrap_or(Value::Null)
        })
        .collect();
    for rival in &mut rivals {
        for (position, arm) in CONTROLS.iter().enumerate() {
            if rival.select_arm(arm) != shared.get(position) {
                return Err(value_error(format!(
                    "{}: rivals must share one {arm} control",
                    rival.name()
                )));
            }
        }
        // Bind the ledger to this contract, so runs recorded under another
        // selection rule cannot be reused.
        rival.rebind_select_digest(pin);
    }
    Ok((rivals, campaign.to_owned()))
}

/// The learned arm's pass flag of one planned run. A missing entry is
/// refused; an unscored run does not pass.
fn learned_pass(
    score: &BTreeMap<Cell, Option<bool>>,
    task: &str,
    variant: &str,
    repeat: i64,
) -> Result<bool> {
    match score.get(&(
        "learned".to_owned(),
        task.to_owned(),
        variant.to_owned(),
        repeat,
    )) {
        None => Err(value_error("no score for a planned learned run")),
        Some(None) => Ok(false),
        Some(Some(flag)) => Ok(*flag),
    }
}

/// Percent of task repeats the learned arm passes, with the weights the
/// placebo scorer gives them. Not a gain over anything.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the plan has no families or
/// repeats, a family or roster is malformed, a unit names a family the plan
/// does not have, or a planned learned run has no score entry.
pub fn learned_mean(
    plan: &Value,
    score: &BTreeMap<Cell, Option<bool>>,
    units: Option<&[Vec<String>]>,
) -> Result<BigRational> {
    let repeats = plan
        .get("repeats")
        .and_then(Value::as_i64)
        .ok_or_else(|| value_error("repeats, budget or minimum gain is out of range"))?;
    if repeats < 1 {
        return Err(value_error(
            "repeats, budget or minimum gain is out of range",
        ));
    }
    let families = plan
        .get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named task families"))?;
    let mut family: BTreeMap<String, BigRational> = BTreeMap::new();
    for (name, members) in families {
        let members = members
            .as_object()
            .ok_or_else(|| value_error("each family needs named tasks"))?;
        if members.is_empty() {
            return Err(value_error("each family needs named tasks"));
        }
        let count = BigRational::from_integer(BigInt::from(members.len()) * BigInt::from(repeats));
        let mut wins = BigRational::zero();
        for (task, variants) in members {
            let variants = variants
                .as_array()
                .ok_or_else(|| value_error("tasks and variants must be distinct"))?;
            if variants.is_empty() {
                return Err(value_error("tasks and variants must be distinct"));
            }
            for repeat in 0..repeats {
                let mut complete = true;
                for variant in variants {
                    let variant = variant
                        .as_str()
                        .ok_or_else(|| value_error("tasks and variants must be distinct"))?;
                    if !learned_pass(score, task, variant, repeat)? {
                        complete = false;
                        break;
                    }
                }
                if complete {
                    wins += BigRational::one();
                }
            }
        }
        family.insert(name.clone(), wins / count);
    }
    let groups: Vec<Vec<String>> = match units {
        Some(groups) if !groups.is_empty() => groups.to_vec(),
        _ => family.keys().map(|name| vec![name.clone()]).collect(),
    };
    if groups.is_empty() {
        return Err(value_error("a plan needs at least one family"));
    }
    let mut total = BigRational::zero();
    for unit in &groups {
        if unit.is_empty() {
            return Err(value_error("a unit holds no family"));
        }
        let mut unit_sum = BigRational::zero();
        for name in unit {
            let mean = family
                .get(name)
                .ok_or_else(|| value_error("a unit names a family the plan does not have"))?;
            unit_sum += mean;
        }
        total += unit_sum / BigRational::from_integer(BigInt::from(unit.len()));
    }
    Ok(total * BigRational::from_integer(BigInt::from(100))
        / BigRational::from_integer(BigInt::from(groups.len())))
}

/// Rank by the learned arm alone. Equal controls would take the same amount
/// off every rival.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] when a ledger cannot be read.
#[allow(clippy::too_many_lines)]
#[allow(clippy::cognitive_complexity)]
fn choose_with_runs(
    folder: &Path,
    rivals: &[Rival],
    campaign: &str,
    pin: &str,
) -> Result<(Value, BTreeSet<String>)> {
    let mut runs: BTreeSet<String> = BTreeSet::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut means: Vec<(String, BigRational)> = Vec::new();
    let mut ledgers: BTreeMap<String, String> = BTreeMap::new();
    let mut unscored: BTreeMap<String, u64> = BTreeMap::new();
    let mut retried: BTreeMap<String, u64> = BTreeMap::new();
    let mut unit_count: Option<usize> = None;
    for rival in rivals {
        let plan = rival.plan("select");
        let placebo = check_placebo_plan(plan)?;
        unit_count = rival.select_units().map(<[Vec<String>]>::len);
        let (cells, digest) = rival_confirmation::read_ledger(folder, rival, "select", &mut runs)?;
        ledgers.insert(rival.name().to_owned(), digest);
        let mut expected: BTreeSet<Cell> = BTreeSet::new();
        for (task, variants) in &placebo.tasks {
            for variant in variants {
                for repeat in 0..placebo.repeats {
                    expected.insert((
                        "learned".to_owned(),
                        (*task).to_owned(),
                        (*variant).to_owned(),
                        repeat,
                    ));
                }
            }
        }
        let recorded: BTreeSet<Cell> = cells.cells().iter().map(|(cell, _)| cell.clone()).collect();
        if recorded != expected {
            return Err(value_error(format!(
                "{}: ledger must cover exactly the planned learned runs",
                rival.name()
            )));
        }
        let mut score: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
        let mut again_rows = 0_u64;
        let mut missing_rows = 0_u64;
        for (cell, attempts) in cells.cells() {
            let (passed, again) = cell_score(
                &placebo,
                cell.0.as_str(),
                &Value::Array(attempts.clone()),
                &mut seen,
            )?;
            if passed.is_none() {
                missing_rows += 1;
            }
            if again {
                again_rows += 1;
            }
            score.insert(cell.clone(), passed);
        }
        unscored.insert(rival.name().to_owned(), missing_rows);
        retried.insert(rival.name().to_owned(), again_rows);
        if missing_rows == 0 {
            means.push((
                rival.name().to_owned(),
                learned_mean(plan, &score, rival.select_units())?,
            ));
        }
    }
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("campaign_sha256".to_owned(), Value::from(campaign));
    report.insert("contract_sha256".to_owned(), Value::from(pin));
    report.insert("estimator".to_owned(), Value::from(ESTIMATOR));
    report.insert(
        "ledgers_sha256".to_owned(),
        rival_confirmation::digest_values(ledgers),
    );
    report.insert(
        "unscored_rows".to_owned(),
        rival_confirmation::count_values(unscored.clone()),
    );
    report.insert(
        "retried_rows".to_owned(),
        rival_confirmation::count_values(retried),
    );
    if let Some(count) = unit_count {
        let count = u64::try_from(count)
            .map_err(|_| value_error("unit count exceeds the JSON integer range"))?;
        report.insert("independent_units".to_owned(), Value::from(count));
    }
    if unscored.values().any(|count| *count > 0) {
        // Show no scores: they could steer which rows get retried.
        report.insert("decision".to_owned(), Value::from("unknown"));
        report.insert("winner".to_owned(), Value::Null);
        return Ok((Value::Object(report), runs));
    }
    // Rank by the exact mean; round only for display. Ties go to the rival
    // listed first.
    let mut shown = Map::new();
    let mut best: Option<BigRational> = None;
    let mut winner: Option<String> = None;
    for (name, mean) in &means {
        let display = finite_f64_value(round_two(rational_to_f64(mean)?)?)?;
        shown.insert(name.clone(), display);
        if best.as_ref().is_none_or(|best| mean > best) {
            best = Some(mean.clone());
            winner = Some(name.clone());
        }
    }
    let Some(winner) = winner else {
        return Err(value_error("no rival has a learned-arm score"));
    };
    report.insert("decision".to_owned(), Value::from("selected"));
    report.insert("winner".to_owned(), Value::from(winner));
    report.insert("learned_points".to_owned(), Value::Object(shown));
    Ok((Value::Object(report), runs))
}

/// Rank the rivals by their learned-arm ledgers and report the leader.
///
/// The selection ledgers must have been opened under the same pinned
/// contract. Ties go to the rival listed first.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] when a ledger cannot be read.
pub fn choose(
    folder: &Path,
    rivals: &[Rival],
    campaign: &str,
    pin: &str,
) -> Result<(Value, BTreeSet<String>)> {
    choose_with_runs(folder, rivals, campaign, pin)
}

/// Parsed arguments of one learned-selection subcommand.
struct SelectionArgs {
    folder: PathBuf,
    contract_sha256: String,
    rival: Option<String>,
    cell: Option<(String, String, i64)>,
    command: Vec<String>,
}

fn parse_selection_args(subcommand: &str, tokens: &[String]) -> Result<SelectionArgs> {
    let run_shape = subcommand == "run";
    let named_shape = matches!(subcommand, "new" | "run");
    let mut folder: Option<String> = None;
    let mut contract: Option<String> = None;
    let mut rival: Option<String> = None;
    let mut task: Option<String> = None;
    let mut variant: Option<String> = None;
    let mut repeat: Option<i64> = None;
    let mut command: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = &tokens[index];
        if token == "--" {
            if !run_shape {
                return Err(value_error("unexpected option separator"));
            }
            command.extend(tokens[index + 1..].iter().cloned());
            break;
        }
        if let Some(rest) = token.strip_prefix("--") {
            let (name, inline) = match rest.split_once('=') {
                Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
                None => (rest.to_owned(), None),
            };
            let takes_value = match name.as_str() {
                "contract-sha256" => true,
                "rival" => named_shape,
                "task" | "variant" | "repeat" => run_shape,
                _ => return Err(value_error(format!("unrecognized option: --{name}"))),
            };
            if !takes_value {
                return Err(value_error(format!("unrecognized option: --{name}")));
            }
            let value = if let Some(value) = inline {
                index += 1;
                value
            } else {
                let Some(value) = tokens.get(index + 1) else {
                    return Err(value_error(format!("expected a value for --{name}")));
                };
                index += 2;
                value.clone()
            };
            match name.as_str() {
                "contract-sha256" => {
                    if contract.replace(value).is_some() {
                        return Err(value_error("repeated option --contract-sha256"));
                    }
                }
                "rival" => {
                    if rival.replace(value).is_some() {
                        return Err(value_error("repeated option --rival"));
                    }
                }
                "task" => {
                    if task.replace(value).is_some() {
                        return Err(value_error("repeated option --task"));
                    }
                }
                "variant" => {
                    if variant.replace(value).is_some() {
                        return Err(value_error("repeated option --variant"));
                    }
                }
                _ => {
                    let value = value
                        .parse::<i64>()
                        .map_err(|_| value_error("invalid repeat count"))?;
                    if repeat.replace(value).is_some() {
                        return Err(value_error("repeated option --repeat"));
                    }
                }
            }
        } else {
            if folder.is_some() {
                return Err(value_error("expected one campaign folder"));
            }
            folder = Some(token.clone());
            index += 1;
        }
    }
    let rival = if named_shape {
        Some(rival.ok_or_else(|| value_error("missing required option --rival"))?)
    } else {
        None
    };
    let cell = if run_shape {
        let task = task.ok_or_else(|| value_error("missing required option --task"))?;
        let variant = variant.ok_or_else(|| value_error("missing required option --variant"))?;
        let repeat = repeat.ok_or_else(|| value_error("missing required option --repeat"))?;
        if command.is_empty() {
            return Err(value_error("missing command after --"));
        }
        Some((task, variant, repeat))
    } else {
        if task.is_some() || variant.is_some() || repeat.is_some() || !command.is_empty() {
            return Err(value_error("unrecognized option"));
        }
        None
    };
    Ok(SelectionArgs {
        folder: PathBuf::from(
            folder.ok_or_else(|| value_error("missing required campaign folder"))?,
        ),
        contract_sha256: contract
            .ok_or_else(|| value_error("missing required option --contract-sha256"))?,
        rival,
        cell,
        command,
    })
}

/// Run one learned-selection subcommand and capture its output.
///
/// `check|select|confirm DIR --contract-sha256 DIGEST` drive the campaign,
/// `new DIR --contract-sha256 DIGEST --rival NAME` opens one selection
/// ledger, and `run DIR --contract-sha256 DIGEST --rival NAME --task T
/// --variant V --repeat N -- CMD...` records one learned-arm run.
#[allow(clippy::cognitive_complexity)]
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let Some(command) = args.first() else {
            return Err(value_error("missing command"));
        };
        if !matches!(
            command.as_str(),
            "check" | "new" | "run" | "select" | "confirm"
        ) {
            return Err(value_error(format!("unknown command: {command}")));
        }
        let parsed = parse_selection_args(command, &args[1..])?;
        let (rivals, campaign) = load(&parsed.folder, &parsed.contract_sha256)?;
        let has_units = rivals
            .first()
            .is_some_and(|rival| rival.select_units().is_some());
        let note = if has_units {
            String::new()
        } else {
            "note: no origins recorded; related families are not detected\n".to_owned()
        };
        if matches!(command.as_str(), "new" | "run") {
            let name = parsed
                .rival
                .as_deref()
                .ok_or_else(|| value_error("rival is not in the campaign"))?;
            let rival = rivals
                .iter()
                .find(|rival| rival.name() == name)
                .ok_or_else(|| value_error("rival is not in the campaign"))?;
            let ledger = parsed.folder.join(name).join("select.jsonl");
            // Refuse a ledger that is a symbolic link or that reaches the
            // campaign through one, so no run is recorded in, and no lock
            // file is created beside, a file outside the campaign.
            check_ledger_path(&ledger)?;
            if command == "new" {
                attempt_ledger::create(&ledger, rival.plan("select"), rival.plan_sha256("select"))?;
                return Ok(LedgerOutcome {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: note,
                });
            }
            let (task, variant, repeat) = parsed
                .cell
                .ok_or_else(|| value_error("missing required options for run"))?;
            let (run, unfinished) = attempt_ledger::run_cell(
                &ledger,
                rival.plan("select"),
                rival.plan_sha256("select"),
                "learned",
                &task,
                &variant,
                repeat,
                &parsed.command,
            )?;
            let saved = unfinished.is_none();
            let stderr = match &unfinished {
                Some(reason) => format!("{note}unfinished run {run}: {reason}\n"),
                None => note,
            };
            let mut report = Map::new();
            report.insert("run".to_owned(), Value::from(run));
            report.insert("saved".to_owned(), Value::from(saved));
            return Ok(LedgerOutcome {
                exit_code: i32::from(!saved),
                stdout: format!("{}\n", dumps_default(&Value::Object(report))?),
                stderr,
            });
        }
        let pin = parsed.contract_sha256.clone();
        let choose = |folder: &Path, rivals: &[Rival], campaign: &str| {
            choose_with_runs(folder, rivals, campaign, &pin)
        };
        let mut report = match command.as_str() {
            "check" => {
                let mut report = Map::new();
                report.insert("scope".to_owned(), Value::from(SCOPE));
                report.insert("decision".to_owned(), Value::from("ready"));
                report.insert(
                    "rivals".to_owned(),
                    Value::Array(
                        rivals
                            .iter()
                            .map(|rival| Value::from(rival.name().to_owned()))
                            .collect(),
                    ),
                );
                if let Some(first) = rivals.first()
                    && let Some(counts) = first.unit_counts()?
                {
                    report.insert("independent_units".to_owned(), counts);
                }
                Value::Object(report)
            }
            "select" => {
                rival_confirmation::select_with(&parsed.folder, &rivals, &campaign, &choose)?
            }
            _ => rival_confirmation::confirm_with(&parsed.folder, &rivals, &campaign, &choose)?,
        };
        if let Some(object) = report.as_object_mut() {
            object.insert("estimator".to_owned(), Value::from(ESTIMATOR));
            object.insert(
                "contract_sha256".to_owned(),
                Value::from(parsed.contract_sha256.clone()),
            );
        }
        let decision = report
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(LedgerOutcome {
            exit_code: i32::from(!matches!(
                decision,
                "ready" | "selected" | "content_supported"
            )),
            stdout: format!("{}\n", dumps_default(&report)?),
            stderr: note,
        })
    })();
    match result {
        Ok(outcome) => outcome,
        Err(error) => LedgerOutcome {
            exit_code: 2,
            stdout: String::new(),
            stderr: format!("integrity failure: {}: {}\n", error.kind_name(), error),
        },
    }
}

/// Run one learned-selection subcommand, print its output, and return the
/// code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}
