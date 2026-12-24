//! Opt-in: confirm a campaign's leader at 0.05 / M, with M fixed before the
//! first selection run.
//!
//! `check|new|run|select|confirm DIR --contract-sha256 DIGEST` drives a
//! rival-confirmation campaign plus its pinned `shared-confirmation.json`
//! contract. Every ledger of both stages is bound to the contract digest, so
//! a result cannot be read again under another cutoff. It runs no model.
//! Exit codes: 0 done, selected or confirmed; 1 hold, unknown or no usable
//! outcome; 2 refused.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Map, Value};

use crate::attempt_ledger::{self, Cell, LedgerOutcome};
use crate::content_placebo::{ARMS, cell_score, check_placebo_plan, contrast_entry};
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{dumps_default, is_sha256_str};
use crate::rival_confirmation::{self, Rival, SCOPE, STAGES};
use crate::util::{FileLock, MAX_DOCUMENT_BYTES, ensure_no_symlink_components, read_bounded};

/// The contract file read next to `campaign.json`.
const CONTRACT_FILE: &str = "shared-confirmation.json";
/// Smallest number of planned promotion attempts accepted.
const MIN_ATTEMPTS: u64 = 1;
/// Largest number of planned promotion attempts accepted.
const MAX_ATTEMPTS: u64 = 10_000;
/// Denominator of the significance level: 0.05 is one in twenty.
const ALPHA_DENOMINATOR: u64 = 20;
/// Non-Unix lock file kept beside a campaign folder.
#[cfg(not(unix))]
const LOCK_FILE: &str = ".shared-confirmation.lock";
/// Win32 `FILE_FLAG_OPEN_REPARSE_POINT`: open the reparse point itself, never
/// follow it.
#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// The refusal shared by every unusable contract.
fn contract_error() -> VerificationError {
    value_error(
        "contract must hold campaign_sha256 and promotion_attempts, a whole number from 1 to 10000",
    )
}

/// Report whether a unanimous panel of `origins` units reaches p below the
/// exact cutoff. The smallest such p value is exactly one over two to the
/// number of origins.
fn unanimous_below(origins: usize, cutoff: &BigRational) -> bool {
    let denominator = cutoff.denom();
    let mut power = BigInt::from(1);
    let mut step = 0_usize;
    while step < origins && &power <= denominator {
        power *= BigInt::from(2);
        step += 1;
    }
    &power > denominator
}

fn below_cutoff(p_value: f64, cutoff: &BigRational) -> bool {
    BigRational::from_float(p_value).is_some_and(|value| &value < cutoff)
}

/// Read the pinned contract and its campaign, bind every ledger of both
/// stages to the contract, and refuse a panel that can never reach the
/// cutoff.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the contract or campaign is
/// unpinned, malformed, missing origins, or too small for the cutoff, and
/// [`VerificationError::Io`] when a pinned file cannot be read.
pub fn load(folder: &Path, pin: &str) -> Result<(Vec<Rival>, String, BigRational)> {
    // Refuse a linked campaign folder before any file is opened through it.
    ensure_no_symlink_components(folder)?;
    let raw = read_bounded(&folder.join(CONTRACT_FILE), MAX_DOCUMENT_BYTES)?;
    if !is_sha256_str(pin) || sha256(&raw) != pin {
        return Err(value_error("contract digest mismatch"));
    }
    let contract = rival_confirmation::parse_document(&raw)?;
    let object = contract
        .as_object()
        .filter(|contract| {
            contract.len() == 2
                && contract.contains_key("campaign_sha256")
                && contract.contains_key("promotion_attempts")
        })
        .ok_or_else(contract_error)?;
    let attempts = object
        .get("promotion_attempts")
        .and_then(Value::as_u64)
        .filter(|attempts| (MIN_ATTEMPTS..=MAX_ATTEMPTS).contains(attempts))
        .ok_or_else(contract_error)?;
    let campaign = object
        .get("campaign_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("campaign digest mismatch"))?
        .to_owned();
    let cutoff = BigRational::new(
        BigInt::from(1),
        BigInt::from(ALPHA_DENOMINATOR) * BigInt::from(attempts),
    );
    let mut rivals = rival_confirmation::load(folder, &campaign)?;
    let origins = {
        let first = rivals
            .first()
            .ok_or_else(|| value_error("campaign must list at least two rivals"))?;
        first
            .confirm_units()
            .ok_or_else(|| {
                value_error(
                    "campaign records no origins, so its independent origins cannot be counted",
                )
            })?
            .len()
    };
    if !unanimous_below(origins, &cutoff) {
        return Err(value_error(format!(
            "confirm: {origins} independent origins can never reach p < {cutoff}"
        )));
    }
    for rival in &mut rivals {
        // The header is written before the first run, so results cannot be
        // moved to another cutoff.
        rival.rebind_digests(pin);
    }
    Ok((rivals, campaign, cutoff))
}

/// Re-check every existing ledger header against the campaign's rebound
/// plan digests, reading only the first acknowledged line of each ledger.
fn check_headers(folder: &Path, rivals: &[Rival]) -> Result<()> {
    for rival in rivals {
        for stage in STAGES {
            let path = folder.join(rival.name()).join(format!("{stage}.jsonl"));
            let metadata = match fs::symlink_metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            if metadata.file_type().is_symlink() {
                return Err(value_error(format!(
                    "symbolic link refused: {}",
                    path.display()
                )));
            }
            if !metadata.is_file() {
                return Err(value_error(format!(
                    "expected a regular ledger file: {}",
                    path.display()
                )));
            }
            let raw = read_bounded(&path, MAX_DOCUMENT_BYTES)?;
            let end = raw
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(raw.len(), |at| at + 1);
            attempt_ledger::read(&raw[..end], rival.plan(stage), rival.plan_sha256(stage))?;
        }
    }
    Ok(())
}

/// Lock a campaign folder without creating any file inside it.
#[cfg(unix)]
fn lock_folder(folder: &Path) -> Result<FileLock> {
    ensure_no_symlink_components(folder)?;
    let before = fs::symlink_metadata(folder)?;
    if before.file_type().is_symlink() || !before.is_dir() {
        return Err(value_error(format!(
            "expected a directory reached without symbolic links: {}",
            folder.display()
        )));
    }
    let directory = FileLock::new(File::open(folder)?);
    directory.file().lock()?;
    // Hold the lock while proving the opened folder is still the one that was
    // checked and no ancestor became a symbolic link.
    ensure_no_symlink_components(folder)?;
    let opened = directory.file().metadata()?;
    let after = fs::symlink_metadata(folder)?;
    if !opened.is_dir()
        || after.file_type().is_symlink()
        || !after.is_dir()
        || opened.dev() != before.dev()
        || opened.ino() != before.ino()
        || opened.dev() != after.dev()
        || opened.ino() != after.ino()
    {
        return Err(value_error(format!(
            "campaign folder changed while it was locked: {}",
            folder.display()
        )));
    }
    Ok(directory)
}

/// Refuse an existing lock path that is not a regular file.
#[cfg(not(unix))]
fn check_lock_path(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => Err(
            value_error(format!("expected a regular lock file: {}", path.display())),
        ),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Re-check a held lock file and the path that named it.
#[cfg(not(unix))]
fn check_locked_file(path: &Path, file: &File) -> Result<()> {
    ensure_no_symlink_components(path)?;
    let after = fs::symlink_metadata(path)?;
    if after.file_type().is_symlink() || !after.is_file() || !file.metadata()?.is_file() {
        return Err(value_error(format!(
            "expected a regular lock file: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Lock a campaign folder through a symlink-refusing lock file.
#[cfg(windows)]
fn lock_folder(folder: &Path) -> Result<FileLock> {
    let path = folder.join(LOCK_FILE);
    ensure_no_symlink_components(&path)?;
    check_lock_path(&path)?;
    let file = FileLock::new(
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)?,
    );
    file.file().lock()?;
    // Hold the lock while proving the opened handle is a regular file.
    check_locked_file(&path, file.file())?;
    Ok(file)
}

/// Lock a campaign folder through a symlink-refusing lock file.
#[cfg(all(not(unix), not(windows)))]
fn lock_folder(folder: &Path) -> Result<FileLock> {
    let path = folder.join(LOCK_FILE);
    ensure_no_symlink_components(&path)?;
    check_lock_path(&path)?;
    let file = FileLock::new(
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)?,
    );
    file.file().lock()?;
    // Hold the lock while proving the opened handle is a regular file.
    check_locked_file(&path, file.file())?;
    Ok(file)
}

/// Create a campaign ledger after checking every header under one folder
/// lock, so two starters cannot open ledgers under different contracts.
fn create_locked(
    folder: &Path,
    rivals: &[Rival],
    ledger: &Path,
    plan: &Value,
    plan_sha256: &str,
) -> Result<()> {
    ensure_no_symlink_components(folder)?;
    let metadata = fs::symlink_metadata(folder)?;
    if metadata.file_type().is_symlink() {
        return Err(value_error(format!(
            "symbolic link refused: {}",
            folder.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(value_error(format!(
            "expected a directory: {}",
            folder.display()
        )));
    }
    let _lock = lock_folder(folder)?;
    check_headers(folder, rivals)?;
    attempt_ledger::create(ledger, plan, plan_sha256)
}

/// Create one rival's selection ledger under the campaign folder lock.
///
/// The named rival must belong to the campaign. Creation checks every existing
/// ledger header while holding the folder lock, so starters that loaded
/// different contracts cannot both open ledgers.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when `rival_name` is not in `rivals`
/// or an existing ledger belongs to another plan, and
/// [`VerificationError::Io`] when the campaign folder or ledger cannot be
/// accessed.
pub fn create_rival_ledger(folder: &Path, rivals: &[Rival], rival_name: &str) -> Result<()> {
    let rival = rivals
        .iter()
        .find(|rival| rival.name() == rival_name)
        .ok_or_else(|| value_error("rival is not in the campaign"))?;
    let ledger = folder.join(rival_name).join("select.jsonl");
    create_locked(
        folder,
        rivals,
        &ledger,
        rival.plan("select"),
        rival.plan_sha256("select"),
    )
}

/// One contrast entry per control at an exact cutoff. The ordinary minimum
/// gain still applies; the printed p value must also be strictly below the
/// cutoff.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for a malformed plan, score or unit
/// roster, and [`VerificationError::Stats`] when a permutation test fails.
pub fn against(
    plan: &Value,
    score: &BTreeMap<Cell, Option<bool>>,
    units: &[Vec<String>],
    cutoff: &BigRational,
) -> Result<Value> {
    let placebo = check_placebo_plan(plan)?;
    let mut report = Map::new();
    for control in ARMS.iter().copied().skip(1) {
        let mut entry = contrast_entry(&placebo, score, control, Some(units))?;
        let p_value = entry.get("p_value").and_then(Value::as_f64);
        let shown = matches!(entry.get("shown").and_then(Value::as_bool), Some(true))
            && p_value.is_some_and(|p_value| below_cutoff(p_value, cutoff));
        let object = entry
            .as_object_mut()
            .ok_or_else(|| value_error("contrast report is malformed"))?;
        object.insert("shown".to_owned(), Value::Bool(shown));
        report.insert(control.to_owned(), entry);
    }
    Ok(Value::Object(report))
}

/// Report whether one control's contrast is shown.
fn entry_shown(report: &Value, control: &str) -> bool {
    report
        .get(control)
        .and_then(|entry| entry.get("shown"))
        .and_then(Value::as_bool)
        == Some(true)
}

/// Apply the campaign's own rules, then both of its tests again at the shared
/// cutoff.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] when a ledger cannot be read.
#[allow(clippy::cognitive_complexity)]
pub fn confirm(
    folder: &Path,
    rivals: &[Rival],
    campaign: &str,
    cutoff: &BigRational,
) -> Result<Value> {
    let mut report = rival_confirmation::confirm(folder, rivals, campaign)?;
    if report.get("against").is_none_or(Value::is_null) {
        // Unscored rows: the ordinary report already carries no p values.
        return Ok(report);
    }
    let name = report
        .get("winner")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("selection record has no winner"))?
        .to_owned();
    let rival = rivals
        .iter()
        .find(|rival| rival.name() == name.as_str())
        .ok_or_else(|| value_error("rival is not in the campaign"))?;
    let mut runs = BTreeSet::new();
    let (cells, digest) = rival_confirmation::read_ledger(folder, rival, "confirm", &mut runs)?;
    let expected = report
        .get("attempts_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("confirmation ledger changed while it was read"))?;
    if digest.as_str() != expected {
        return Err(value_error("confirmation ledger changed while it was read"));
    }
    let plan = rival.plan("confirm");
    let placebo = check_placebo_plan(plan)?;
    let units = rival.confirm_units().ok_or_else(|| {
        value_error("campaign records no origins, so its independent origins cannot be counted")
    })?;
    let mut seen = BTreeSet::new();
    let mut score: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
    let mut worst: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
    for (cell, attempts) in cells.cells() {
        let attempts_value = Value::Array(attempts.clone());
        let (passed, again) = cell_score(&placebo, cell.0.as_str(), &attempts_value, &mut seen)?;
        score.insert(cell.clone(), passed);
        // As in content-placebo: every retried row counts against the learned
        // text.
        let counted = if again {
            Some(cell.0 != "learned")
        } else {
            passed
        };
        worst.insert(cell.clone(), counted);
    }
    let against = self::against(plan, &score, units, cutoff)?;
    let retries = self::against(plan, &worst, units, cutoff)?;
    let mut reasons: Vec<String> = Vec::new();
    for control in ARMS.iter().copied().skip(1) {
        if !entry_shown(&against, control) {
            reasons.push(format!("gain over {control} not shown"));
        }
    }
    let mut decision = if reasons.is_empty() {
        "content_supported"
    } else {
        "hold"
    };
    if reasons.is_empty() {
        for control in ARMS.iter().copied().skip(1) {
            if !entry_shown(&retries, control) {
                reasons.push(format!("gain over {control} depends on retried rows"));
            }
        }
        if !reasons.is_empty() {
            decision = "unknown";
        }
    }
    let object = report
        .as_object_mut()
        .ok_or_else(|| value_error("confirmation report is malformed"))?;
    object.insert("decision".to_owned(), Value::from(decision));
    object.insert(
        "reasons".to_owned(),
        Value::Array(reasons.into_iter().map(Value::String).collect()),
    );
    object.insert("against".to_owned(), against);
    object.insert("against_if_retries_count_against".to_owned(), retries);
    Ok(report)
}

/// Parsed arguments of one shared-confirmation subcommand.
struct SharedArgs {
    folder: PathBuf,
    contract_sha256: String,
    rival: Option<String>,
    stage: Option<String>,
    cell: Option<(String, String, String, i64)>,
    command: Vec<String>,
}

#[allow(clippy::cognitive_complexity)]
#[allow(clippy::too_many_lines)]
fn parse_shared_args(subcommand: &str, tokens: &[String]) -> Result<SharedArgs> {
    let run_shape = subcommand == "run";
    let named_shape = matches!(subcommand, "new" | "run");
    let mut folder: Option<String> = None;
    let mut contract: Option<String> = None;
    let mut rival: Option<String> = None;
    let mut stage: Option<String> = None;
    let mut arm: Option<String> = None;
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
                "stage" | "arm" | "task" | "variant" | "repeat" => run_shape,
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
                "stage" => {
                    if !matches!(value.as_str(), "select" | "confirm") {
                        return Err(value_error(
                            "invalid choice for --stage: expected select or confirm",
                        ));
                    }
                    if stage.replace(value).is_some() {
                        return Err(value_error("repeated option --stage"));
                    }
                }
                "arm" => {
                    if arm.replace(value).is_some() {
                        return Err(value_error("repeated option --arm"));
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
    let stage = if run_shape {
        Some(stage.ok_or_else(|| value_error("missing required option --stage"))?)
    } else {
        None
    };
    let cell = if run_shape {
        let arm = arm.ok_or_else(|| value_error("missing required option --arm"))?;
        let task = task.ok_or_else(|| value_error("missing required option --task"))?;
        let variant = variant.ok_or_else(|| value_error("missing required option --variant"))?;
        let repeat = repeat.ok_or_else(|| value_error("missing required option --repeat"))?;
        if command.is_empty() {
            return Err(value_error("missing command after --"));
        }
        Some((arm, task, variant, repeat))
    } else {
        if arm.is_some() || task.is_some() || variant.is_some() || repeat.is_some() {
            return Err(value_error("unrecognized option"));
        }
        if !command.is_empty() {
            return Err(value_error("unexpected option separator"));
        }
        None
    };
    Ok(SharedArgs {
        folder: PathBuf::from(
            folder.ok_or_else(|| value_error("missing required campaign folder"))?,
        ),
        contract_sha256: contract
            .ok_or_else(|| value_error("missing required option --contract-sha256"))?,
        rival,
        stage,
        cell,
        command,
    })
}

/// Add the exact cutoff and the pinned contract digest to one report.
fn add_contract_fields(report: &mut Value, cutoff: &BigRational, pin: &str) -> Result<()> {
    let object = report
        .as_object_mut()
        .ok_or_else(|| value_error("confirmation report is malformed"))?;
    object.insert("cutoff".to_owned(), Value::from(cutoff.to_string()));
    object.insert("contract_sha256".to_owned(), Value::from(pin));
    Ok(())
}

/// Run one shared-confirmation subcommand and capture its output.
///
/// `check DIR --contract-sha256 DIGEST` refuses an unsound panel, `new DIR
/// --contract-sha256 DIGEST --rival NAME` opens one selection ledger, `run
/// DIR --contract-sha256 DIGEST --rival NAME --stage STAGE --arm A --task T
/// --variant V --repeat N -- CMD...` records one run, `select DIR
/// --contract-sha256 DIGEST` names the leader and opens its confirmation
/// ledger, and `confirm DIR --contract-sha256 DIGEST` applies the shared
/// cutoff.
#[allow(clippy::cognitive_complexity)]
#[allow(clippy::too_many_lines)]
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
        let parsed = parse_shared_args(command, &args[1..])?;
        let (rivals, campaign, cutoff) = load(&parsed.folder, &parsed.contract_sha256)?;
        if matches!(command.as_str(), "check" | "run") {
            check_headers(&parsed.folder, &rivals)?;
        }
        if matches!(command.as_str(), "new" | "run") {
            let name = parsed
                .rival
                .as_deref()
                .ok_or_else(|| value_error("rival is not in the campaign"))?;
            if command == "new" {
                create_rival_ledger(&parsed.folder, &rivals, name)?;
                return Ok(LedgerOutcome {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                });
            }
            let rival = rivals
                .iter()
                .find(|rival| rival.name() == name)
                .ok_or_else(|| value_error("rival is not in the campaign"))?;
            let stage = parsed.stage.as_deref().unwrap_or("select");
            let ledger = parsed.folder.join(name).join(format!("{stage}.jsonl"));
            let (arm, task, variant, repeat) = parsed
                .cell
                .clone()
                .ok_or_else(|| value_error("missing required options for run"))?;
            let (run, unfinished) = attempt_ledger::run_cell(
                &ledger,
                rival.plan(stage),
                rival.plan_sha256(stage),
                &arm,
                &task,
                &variant,
                repeat,
                &parsed.command,
            )?;
            let saved = unfinished.is_none();
            let mut report = Map::new();
            report.insert("run".to_owned(), Value::from(run.clone()));
            report.insert("saved".to_owned(), Value::from(saved));
            let stderr = unfinished.map_or_else(String::new, |reason| {
                format!("unfinished run {run}: {reason}\n")
            });
            return Ok(LedgerOutcome {
                exit_code: i32::from(!saved),
                stdout: format!("{}\n", dumps_default(&Value::Object(report))?),
                stderr,
            });
        }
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
                Value::Object(report)
            }
            "select" => rival_confirmation::select(&parsed.folder, &rivals, &campaign)?,
            _ => confirm(&parsed.folder, &rivals, &campaign, &cutoff)?,
        };
        add_contract_fields(&mut report, &cutoff, &parsed.contract_sha256)?;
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
            stderr: String::new(),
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

/// Run one shared-confirmation subcommand, print its output, and return the
/// code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}
