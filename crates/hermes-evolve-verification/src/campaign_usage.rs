//! Read-only totals of recorded rival-campaign runs and request bounds.
//!
//! `campaign-usage DIR DIGEST [DIR DIGEST ...]` reads campaigns recorded
//! under `campaign.json`, `learned-selection.json` or
//! `shared-confirmation.json` and reports how many runs and requests their
//! ledgers record. It runs no model. Exit codes: 0 counted; 1 counted and
//! more confirmations were started than a shared contract declared; 2
//! refused.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

use crate::attempt_ledger::{Cell, LedgerOutcome};
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{dumps_default, parse_unique};
use crate::learned_selection;
use crate::rival_confirmation::{self, Rival, STAGES};
use crate::shared_confirmation;
use crate::util::{MAX_DOCUMENT_BYTES, ensure_no_symlink_components};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "recorded runs and requests only; no money, and not permission to apply";
/// Contract files whose digest can name the rule a campaign ran under, in
/// lookup order.
const CONTRACTS: [&str; 2] = ["shared-confirmation.json", "learned-selection.json"];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// Add two counts without wrapping.
fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| value_error("request total exceeds the JSON integer range"))
}

/// Maximum document size as a `usize` for the verified reader.
fn document_limit() -> usize {
    usize::try_from(MAX_DOCUMENT_BYTES).unwrap_or(usize::MAX)
}

/// Build a target path from a root and one normal name per segment, refusing
/// a symbolic link at the root or at any joined component.
fn verified_path(root: &Path, relative: &[&str]) -> Result<(PathBuf, Vec<PathBuf>)> {
    if relative.is_empty() {
        return Err(value_error("expected a file name"));
    }
    ensure_no_symlink_components(root)?;
    let mut path = root.to_path_buf();
    let mut directories = vec![root.to_path_buf()];
    let last = relative.len() - 1;
    for (position, part) in relative.iter().copied().enumerate() {
        let mut components = Path::new(part).components();
        if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some() {
            return Err(value_error(format!("invalid file name: {part}")));
        }
        path.push(part);
        ensure_no_symlink_components(&path)?;
        if position != last {
            directories.push(path.clone());
        }
    }
    Ok((path, directories))
}

/// Read an open file up to `limit` bytes, refusing one that holds more.
fn read_to_limit(file: File, path: &Path, limit: usize) -> Result<Vec<u8>> {
    let maximum = u64::try_from(limit)
        .map_err(|_| value_error(format!("file size limit is too large: {}", path.display())))?;
    let take = maximum
        .checked_add(1)
        .ok_or_else(|| value_error("file size limit overflow"))?;
    let mut bytes = Vec::new();
    let mut reader = file.take(take);
    reader.read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).map_or(true, |length| length > maximum) {
        return Err(value_error(format!(
            "file exceeds {maximum} bytes: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Read a file through a verified path, refusing symbolic links and a target
/// or ancestor that changes identity while it is open.
fn read_verified_file(root: &Path, relative: &[&str], limit: usize) -> Result<Vec<u8>> {
    #[cfg(unix)]
    {
        read_verified_unix(root, relative, limit)
    }
    #[cfg(windows)]
    {
        read_verified_windows(root, relative, limit)
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        read_verified_other(root, relative, limit)
    }
}

/// Unix verified read: snapshot the root, every ancestor directory and the
/// target inode, then confirm none changed after reading.
#[cfg(unix)]
fn read_verified_unix(root: &Path, relative: &[&str], limit: usize) -> Result<Vec<u8>> {
    use std::os::unix::fs::MetadataExt as _;

    let (path, directories) = verified_path(root, relative)?;
    let mut identities = Vec::with_capacity(directories.len());
    for directory in &directories {
        let metadata = fs::symlink_metadata(directory)?;
        if metadata.is_symlink() || !metadata.is_dir() {
            return Err(value_error(format!(
                "expected a real directory: {}",
                directory.display()
            )));
        }
        identities.push((metadata.dev(), metadata.ino()));
    }
    let target = fs::symlink_metadata(&path)?;
    if target.is_symlink() || !target.is_file() {
        return Err(value_error(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    let target_identity = (target.dev(), target.ino());
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(&path)?;
    let opened = file.metadata()?;
    if !opened.is_file() || (opened.dev(), opened.ino()) != target_identity {
        return Err(value_error(format!(
            "file identity changed: {}",
            path.display()
        )));
    }
    let bytes = read_to_limit(file, &path, limit)?;
    ensure_no_symlink_components(&path)?;
    for (directory, identity) in directories.iter().zip(identities) {
        let metadata = fs::symlink_metadata(directory)?;
        if metadata.is_symlink() || !metadata.is_dir() {
            return Err(value_error(format!(
                "expected a real directory: {}",
                directory.display()
            )));
        }
        if (metadata.dev(), metadata.ino()) != identity {
            return Err(value_error(format!(
                "directory identity changed: {}",
                directory.display()
            )));
        }
    }
    let after = fs::symlink_metadata(&path)?;
    if after.is_symlink() || !after.is_file() || (after.dev(), after.ino()) != target_identity {
        return Err(value_error(format!(
            "file identity changed: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Windows verified read: open the reparse point itself, accept only a regular
/// file, and confirm the path is still a regular file after reading.
#[cfg(windows)]
fn read_verified_windows(root: &Path, relative: &[&str], limit: usize) -> Result<Vec<u8>> {
    use std::fs::OpenOptions;
    use std::os::windows::fs::OpenOptionsExt as _;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    let (path, _) = verified_path(root, relative)?;
    ensure_regular_file(&path)?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(&path)?;
    if !file.metadata()?.is_file() {
        return Err(value_error(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    let bytes = read_to_limit(file, &path, limit)?;
    ensure_no_symlink_components(&path)?;
    ensure_regular_file(&path)?;
    Ok(bytes)
}

/// Other-platform verified read: type-check before opening, then re-check the
/// path after reading.
#[cfg(all(not(unix), not(windows)))]
fn read_verified_other(root: &Path, relative: &[&str], limit: usize) -> Result<Vec<u8>> {
    let (path, _) = verified_path(root, relative)?;
    ensure_regular_file(&path)?;
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(&path)?;
    if !file.metadata()?.is_file() {
        return Err(value_error(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    let bytes = read_to_limit(file, &path, limit)?;
    ensure_no_symlink_components(&path)?;
    ensure_regular_file(&path)?;
    Ok(bytes)
}

/// Refuse a path that is a symbolic link or is not a regular file.
#[cfg(not(unix))]
fn ensure_regular_file(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.is_symlink() || !metadata.is_file() {
        return Err(value_error(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Read a regular file with a hard bound, or report that it is absent.
fn read_optional(root: &Path, relative: &[&str], limit: usize) -> Result<Option<Vec<u8>>> {
    match read_verified_file(root, relative, limit) {
        Ok(raw) => Ok(Some(raw)),
        Err(VerificationError::Io(error)) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Report whether a path exists without following a symbolic link.
fn path_exists(path: &Path) -> Result<bool> {
    ensure_no_symlink_components(path)?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(value_error(format!(
            "symbolic link refused: {}",
            path.display()
        ))),
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// The lock folder the recorder keeps beside a ledger path.
fn lock_path(path: &Path) -> PathBuf {
    let mut name: OsString = path.as_os_str().to_os_string();
    name.push(".locks");
    PathBuf::from(name)
}

/// Print a folder the way Python `pathlib.Path` prints it: collapse redundant
/// separators and `.` components, drop a trailing separator unless the path is
/// a root, keep `..`, and report `.` when every component collapses away.
/// Preserve the POSIX meaning of exactly two leading separators.
fn normalized_folder(folder: &Path) -> String {
    let mut normalized = PathBuf::new();
    let mut present = false;
    for component in folder.components() {
        if matches!(component, Component::CurDir) {
            continue;
        }
        normalized.push(component.as_os_str());
        present = true;
    }
    let rendered = if present {
        normalized.display().to_string()
    } else {
        ".".to_owned()
    };
    #[cfg(unix)]
    {
        let raw = folder.as_os_str().as_encoded_bytes();
        if raw.starts_with(b"//") && !raw.starts_with(b"///") && rendered.starts_with('/') {
            return format!("/{rendered}");
        }
    }
    rendered
}

/// The declared confirmation count of a shared contract, when present.
fn declaration(raw: &[u8]) -> Result<Option<u64>> {
    let text =
        std::str::from_utf8(raw).map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
    let document = parse_unique(text)?;
    let object = document
        .as_object()
        .ok_or_else(|| value_error("contract must hold campaign_sha256 and promotion_attempts"))?;
    match object.get("promotion_attempts") {
        None => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| value_error("promotion_attempts must be a whole number")),
    }
}

/// Return the rivals and any declared confirmation count for a pinned
/// campaign.
///
/// The digest is looked up against `shared-confirmation.json` and
/// `learned-selection.json` before `campaign.json`, matching the rule the
/// campaign ran under. Every contract and campaign read is bounded and
/// refuses symbolic links.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when no rule matches the digest or a
/// contract is malformed, and [`VerificationError::Io`] when a pinned file
/// cannot be read.
pub fn load(folder: &Path, pin: &str) -> Result<(Vec<Rival>, Option<u64>)> {
    let limit = document_limit();
    for contract in CONTRACTS {
        let Some(raw) = read_optional(folder, &[contract], limit)? else {
            continue;
        };
        if sha256(&raw) != pin {
            continue;
        }
        if contract == "shared-confirmation.json" {
            let (rivals, _, _) = shared_confirmation::load(folder, pin)?;
            return Ok((rivals, declaration(&raw)?));
        }
        let (rivals, _) = learned_selection::load(folder, pin)?;
        return Ok((rivals, None));
    }
    let raw = read_verified_file(folder, &["campaign.json"], limit)?;
    Ok((rival_confirmation::load_document(folder, &raw, pin)?, None))
}

/// One recorded run: the plan digest it ran under, its cell and attempt
/// position, the plan's request cap, and its ledger record.
#[derive(Clone, PartialEq)]
struct RunOutcome {
    plan_sha256: String,
    cell: Cell,
    attempt: usize,
    cap: u64,
    record: Value,
}

impl RunOutcome {
    /// Report whether the run saved a request count.
    fn has_requests(&self) -> bool {
        self.record
            .as_object()
            .is_some_and(|object| object.contains_key("requests"))
    }

    /// The saved request count of a finished run.
    fn requests(&self) -> Result<u64> {
        self.record
            .get("requests")
            .and_then(Value::as_u64)
            .ok_or_else(|| value_error("requests must be a count"))
    }

    /// Report whether two copies describe the same planned run.
    fn same_identity(&self, other: &Self) -> bool {
        self.plan_sha256 == other.plan_sha256
            && self.cell == other.cell
            && self.attempt == other.attempt
            && self.cap == other.cap
    }
}

/// Runs of one stage, keyed by run ID.
type StageRuns = BTreeMap<String, RunOutcome>;
/// Every existing stage ledger of one campaign, keyed by rival and stage.
type CampaignLedgers = BTreeMap<(String, String), StageRuns>;

/// Read every existing ledger of one campaign, returning each stage's runs
/// by run ID and adding every confirmation history snapshot.
///
/// A missing ledger is refused when its recorder lock folder is still
/// present, because runs were launched and their history was lost.
fn read_campaign(
    folder: &Path,
    rivals: &[Rival],
    confirmed: &mut BTreeSet<Vec<u8>>,
) -> Result<CampaignLedgers> {
    let mut ledgers: CampaignLedgers = BTreeMap::new();
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let limit = document_limit();
    for rival in rivals {
        for stage in STAGES {
            let file = format!("{stage}.jsonl");
            let path = folder.join(rival.name()).join(&file);
            let exists = path_exists(&path)?;
            let lost = !exists && path_exists(&lock_path(&path))?;
            if lost {
                return Err(value_error(format!(
                    "{}: {stage} runs were launched but their ledger is missing",
                    rival.name()
                )));
            }
            if !exists {
                continue;
            }
            let raw = read_verified_file(folder, &[rival.name(), file.as_str()], limit)?;
            let cells = rival_confirmation::read_ledger_bytes(&raw, rival, stage, &mut ids)?;
            if stage == "confirm" && !cells.cells().is_empty() {
                // The recorder acknowledges newline-terminated events only. A
                // resumed snapshot can add a retry instead of the original
                // outcome.
                let end = raw
                    .iter()
                    .rposition(|byte| *byte == b'\n')
                    .map(|at| at + 1)
                    .ok_or_else(|| value_error("confirmation changed during accounting; retry"))?;
                confirmed.insert(raw[..end].to_vec());
            }
            let cap = rival
                .plan(stage)
                .get("max_requests")
                .and_then(Value::as_u64)
                .ok_or_else(|| value_error("plan has missing or extra fields"))?;
            let plan_sha256 = rival.plan_sha256(stage).to_owned();
            let mut runs: StageRuns = BTreeMap::new();
            for (cell, group) in cells.cells() {
                for (attempt, one) in group.iter().enumerate() {
                    let run = one
                        .get("run")
                        .and_then(Value::as_str)
                        .ok_or_else(|| value_error("run is unnamed or reused"))?;
                    runs.insert(
                        run.to_owned(),
                        RunOutcome {
                            plan_sha256: plan_sha256.clone(),
                            cell: cell.clone(),
                            attempt,
                            cap,
                            record: one.clone(),
                        },
                    );
                }
            }
            ledgers.insert((rival.name().to_owned(), stage.to_owned()), runs);
        }
    }
    Ok(ledgers)
}

/// Total one set of runs and bound the requests of its unfinished runs.
fn sum_runs(runs: &StageRuns) -> Result<Value> {
    let mut requests_known = 0_u64;
    let mut over_cap_runs = 0_u64;
    let mut relaunches = 0_u64;
    let mut unfinished_runs = 0_u64;
    let mut unfinished_cap = 0_u64;
    for run in runs.values() {
        if run.attempt > 0 {
            relaunches = add(relaunches, 1)?;
        }
        if run.has_requests() {
            let requests = run.requests()?;
            requests_known = add(requests_known, requests)?;
            if requests > run.cap {
                over_cap_runs = add(over_cap_runs, 1)?;
            }
        } else {
            unfinished_runs = add(unfinished_runs, 1)?;
            unfinished_cap = add(unfinished_cap, run.cap)?;
        }
    }
    let requests_at_most = if over_cap_runs > 0 && unfinished_runs > 0 {
        // A run seen over the cap shows that nothing enforced it, so it
        // bounds no unfinished run either.
        Value::Null
    } else {
        Value::from(add(requests_known, unfinished_cap)?)
    };
    let mut report = Map::new();
    report.insert(
        "runs".to_owned(),
        Value::from(
            u64::try_from(runs.len())
                .map_err(|_| value_error("run count exceeds the JSON integer range"))?,
        ),
    );
    report.insert("relaunches".to_owned(), Value::from(relaunches));
    report.insert("unfinished_runs".to_owned(), Value::from(unfinished_runs));
    report.insert("requests_known".to_owned(), Value::from(requests_known));
    report.insert("over_cap_runs".to_owned(), Value::from(over_cap_runs));
    report.insert("requests_at_most".to_owned(), requests_at_most);
    Ok(Value::Object(report))
}

/// Count confirmation histories that are not an exact event prefix of the
/// next history.
fn started_confirmations(confirmed: &BTreeSet<Vec<u8>>) -> Result<u64> {
    let histories: Vec<&Vec<u8>> = confirmed.iter().collect();
    let mut prefixed = 0_u64;
    for pair in histories.windows(2) {
        let [prior, later] = pair else {
            continue;
        };
        if later.starts_with(prior.as_slice()) {
            prefixed = add(prefixed, 1)?;
        }
    }
    let total = u64::try_from(histories.len())
        .map_err(|_| value_error("run count exceeds the JSON integer range"))?;
    total
        .checked_sub(prefixed)
        .ok_or_else(|| value_error("confirmation history comparison failed"))
}

/// Count the runs and requests of the given campaign folders.
///
/// Each pair is a campaign folder and the digest it ran under. A run ID is
/// added once across every folder, so a reused selection ledger or an older
/// copy adds nothing. Two copies of one run must agree unless one lacks the
/// other's saved outcome.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when a campaign is refused, a copy
/// disagrees, or a total leaves the JSON integer range, and
/// [`VerificationError::Io`] when a readable file cannot be read.
pub fn usage(pairs: &[(PathBuf, String)]) -> Result<Value> {
    let mut campaigns: Vec<Value> = Vec::with_capacity(pairs.len());
    let mut unique: StageRuns = BTreeMap::new();
    let mut confirmed: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut declared: Vec<u64> = Vec::new();
    let mut rows = 0_u64;
    for (folder, pin) in pairs {
        let (rivals, attempts) = load(folder, pin)?;
        if let Some(attempts) = attempts.filter(|attempts| *attempts > 0) {
            declared.push(attempts);
        }
        let ledgers = read_campaign(folder, &rivals, &mut confirmed)?;
        for runs in ledgers.values() {
            rows = add(
                rows,
                u64::try_from(runs.len())
                    .map_err(|_| value_error("run count exceeds the JSON integer range"))?,
            )?;
            for (run, new) in runs {
                let Some(old) = unique.get(run).cloned() else {
                    unique.insert(run.clone(), new.clone());
                    continue;
                };
                if &old == new {
                    continue;
                }
                // A copy made while a run was open lacks its outcome. Any
                // other difference is a conflict.
                if !(old.same_identity(new) && (!old.has_requests() || !new.has_requests())) {
                    return Err(value_error(format!("copies of one run disagree: {run}")));
                }
                if new.has_requests() && !old.has_requests() {
                    unique.insert(run.clone(), new.clone());
                }
            }
        }
        let mut recorded = Map::new();
        for ((name, stage), runs) in &ledgers {
            recorded.insert(format!("{name}/{stage}"), sum_runs(runs)?);
        }
        let mut campaign = Map::new();
        campaign.insert("folder".to_owned(), Value::from(normalized_folder(folder)));
        campaign.insert("digest".to_owned(), Value::from(pin.clone()));
        campaign.insert(
            "declared_confirmations".to_owned(),
            attempts.map_or(Value::Null, Value::from),
        );
        campaign.insert("recorded".to_owned(), Value::Object(recorded));
        campaigns.push(Value::Object(campaign));
    }
    let started = started_confirmations(&confirmed)?;
    let within_declared = if declared.is_empty() {
        Value::Null
    } else {
        let Some(minimum) = declared.iter().copied().min() else {
            return Err(value_error("declared confirmation count is missing"));
        };
        Value::Bool(started <= minimum)
    };
    let copied_runs_not_added = rows
        .checked_sub(
            u64::try_from(unique.len())
                .map_err(|_| value_error("run count exceeds the JSON integer range"))?,
        )
        .ok_or_else(|| value_error("run count exceeds the JSON integer range"))?;
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("campaigns".to_owned(), Value::Array(campaigns));
    report.insert("total".to_owned(), sum_runs(&unique)?);
    report.insert(
        "copied_runs_not_added".to_owned(),
        Value::from(copied_runs_not_added),
    );
    report.insert("confirmations_started".to_owned(), Value::from(started));
    report.insert("within_declared".to_owned(), within_declared);
    Ok(Value::Object(report))
}

/// Parse the folder and digest positionals of one command.
fn parse_pairs(tokens: &[String]) -> Result<Vec<(PathBuf, String)>> {
    let mut positionals: Vec<&String> = Vec::new();
    let mut after_separator = false;
    for token in tokens {
        if !after_separator && token == "--" {
            after_separator = true;
            continue;
        }
        if !after_separator && token.starts_with("--") {
            return Err(value_error(format!("unrecognized option: {token}")));
        }
        positionals.push(token);
    }
    if positionals.is_empty() || !positionals.len().is_multiple_of(2) {
        return Err(value_error("give a digest after every folder"));
    }
    let mut pairs = Vec::with_capacity(positionals.len() / 2);
    for [folder, pin] in positionals.as_chunks::<2>().0 {
        pairs.push((PathBuf::from((*folder).clone()), (*pin).clone()));
    }
    Ok(pairs)
}

/// Run one campaign-usage report and capture its output.
///
/// `DIR DIGEST [DIR DIGEST ...]` reads the named campaign folders in order,
/// reports every folder's recorded totals, and totals each run once across
/// all of them. Exit 0 means counted, 1 means counted with more
/// confirmations started than a shared contract declared, and 2 means
/// refused.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let pairs = parse_pairs(args)?;
        let report = usage(&pairs)?;
        let within_declared = report.get("within_declared") == Some(&Value::Bool(false));
        Ok(LedgerOutcome {
            exit_code: i32::from(within_declared),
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

/// Run one campaign-usage report, print its output, and return the code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::normalized_folder;

    #[test]
    fn normalized_folder_matches_pathlib_display() {
        #[cfg(unix)]
        {
            assert_eq!(normalized_folder(Path::new("//campaign//./")), "//campaign");
            assert_eq!(normalized_folder(Path::new("///campaign//./")), "/campaign");
            assert_eq!(normalized_folder(Path::new("//")), "//");
        }
        assert_eq!(
            normalized_folder(Path::new("dir//sub/./")),
            PathBuf::from("dir").join("sub").display().to_string()
        );
        assert_eq!(normalized_folder(Path::new("./.")), ".");
    }
}
