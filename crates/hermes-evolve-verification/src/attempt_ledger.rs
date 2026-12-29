//! Record every run of a content-placebo panel when it starts, not when it
//! succeeds.
//!
//! `run` saves a start line, launches the command once, and saves the outcome
//! the command prints. Exit codes: 0 done, 1 the run left no usable outcome,
//! 2 refused before launch or a broken ledger. Concurrency is guarded by
//! advisory whole-file locks on local Unix-style files. On Unix the launched
//! command inherits the cell lock, so an interrupted recorder leaves its cell
//! locked for as long as its command runs.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use crate::content_placebo::check_placebo_plan;
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{dumps_default, is_sha256, parse_unique};
use crate::util::{
    FileLock, MAX_DOCUMENT_BYTES, apply_no_follow, ensure_no_symlink_components,
    isolate_process_group, resolve_path, sanitize_subprocess_env_from, terminate_process_group,
};

/// One planned run cell: arm, task, variant, and repeat index.
pub type Cell = (String, String, String, i64);

const CELL: [&str; 4] = ["arm", "task", "variant", "repeat"];
const OUTCOME: [&str; 5] = [
    "loaded",
    "base_sha256",
    "settings_sha256",
    "requests",
    "passed",
];
/// Longest one attempt command may run before termination releases the lock.
const ATTEMPT_TIMEOUT: Duration = Duration::from_secs(600);
/// How often a running attempt command is checked against its deadline.
const ATTEMPT_POLL: Duration = Duration::from_millis(20);

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

fn named(text: &str) -> bool {
    !text.chars().all(python_whitespace)
}

/// Refuse a file path that is a symbolic link, that reaches its folder
/// through one, or that exists as anything but a regular file, so no
/// external target is ever opened, appended to or truncated.
fn refuse_linked_file(path: &Path) -> Result<()> {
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

/// Refuse a lock folder that is a symbolic link or a non-directory, so no
/// lock file is ever created outside the ledger's own folder.
fn refuse_linked_directory(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.file_type().is_dir() => Err(value_error(format!(
            "expected a lock directory: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Build a unique 32-hex-digit run name for one launch.
fn new_run_id() -> Result<String> {
    Ok(hermes_evolve_core::fs::random_hex(16)?)
}

/// One command invocation's captured output and exit status.
pub struct LedgerOutcome {
    /// Process exit code: 0 done, 1 no usable outcome, 2 refused or broken.
    pub exit_code: i32,
    /// Standard output text.
    pub stdout: String,
    /// Standard error text.
    pub stderr: String,
}

/// Validate the outcome object a launched command prints.
fn check_outcome(object: &Map<String, Value>) -> Result<()> {
    if object.len() != OUTCOME.len() || !OUTCOME.iter().all(|field| object.contains_key(*field)) {
        return Err(value_error("outcome has missing or extra fields"));
    }
    let digests_ok = object
        .get("loaded")
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().all(is_sha256))
        && object.get("base_sha256").is_some_and(is_sha256)
        && object.get("settings_sha256").is_some_and(is_sha256);
    if !digests_ok {
        return Err(value_error("outcome needs its digests"));
    }
    object
        .get("requests")
        .and_then(Value::as_u64)
        .ok_or_else(|| value_error("requests must be a count"))?;
    if !matches!(object.get("passed"), Some(Value::Null | Value::Bool(_))) {
        return Err(value_error("passed must be true, false or null"));
    }
    Ok(())
}

/// Attempts recorded for a placebo panel, grouped by cell in start order.
pub struct Recorded {
    cells: Vec<(Cell, Vec<Value>)>,
}

impl Recorded {
    /// The recorded cells with their attempts, in first-start order.
    pub fn cells(&self) -> &[(Cell, Vec<Value>)] {
        &self.cells
    }

    /// Build a recorded panel directly from cells and their attempts.
    pub(crate) fn from_cells(cells: Vec<(Cell, Vec<Value>)>) -> Self {
        Self { cells }
    }
}

/// Where one started run's attempt record lives inside `cells`.
#[derive(Clone, Copy)]
struct RunSlot {
    cell_index: usize,
    attempt_index: usize,
}

/// Parse a ledger and return `{cell: [attempt, ...]}` in start order.
///
/// A start without an outcome stays unfinished: `{"run": "...", "passed":
/// null}`. A line without its trailing newline was never acknowledged and is
/// dropped, so a crash cannot corrupt earlier lines.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the ledger belongs to another
/// plan, a line is missing or moved, or a start or outcome is malformed.
#[allow(clippy::cognitive_complexity)]
pub fn read(raw: &[u8], plan: &Value, plan_sha256: &str) -> Result<Recorded> {
    let placebo = check_placebo_plan(plan)?;
    if plan.get("attempt_ledger") != Some(&Value::Bool(true)) {
        return Err(value_error("plan does not ask for an attempt ledger"));
    }
    let parts: Vec<&[u8]> = raw.split(|byte| *byte == b'\n').collect();
    let acknowledged = parts.split_last().map_or_default(|(_, head)| head);
    let mut lines = Vec::with_capacity(acknowledged.len());
    for chunk in acknowledged {
        let text = std::str::from_utf8(chunk)
            .map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
        lines.push(parse_unique(text)?);
    }
    let header_ok = lines
        .first()
        .and_then(Value::as_object)
        .is_some_and(|object| {
            object.len() == 2
                && object.get("n").and_then(Value::as_i64) == Some(0)
                && object.get("plan_sha256").and_then(Value::as_str) == Some(plan_sha256)
        });
    if !header_ok {
        return Err(value_error("ledger belongs to another plan"));
    }
    let mut cells: Vec<(Cell, Vec<Value>)> = Vec::new();
    let mut runs: Vec<(String, RunSlot)> = Vec::new();
    let mut ended: BTreeSet<String> = BTreeSet::new();
    for (position, line) in lines.iter().enumerate().skip(1) {
        let number =
            i64::try_from(position).map_err(|_| value_error("ledger line is missing or moved"))?;
        let object = line
            .as_object()
            .ok_or_else(|| value_error("ledger line is missing or moved"))?;
        if object.get("n").and_then(Value::as_i64) != Some(number) {
            return Err(value_error("ledger line is missing or moved"));
        }
        let is_start = object.len() == CELL.len() + 2
            && object.contains_key("start")
            && CELL.iter().all(|field| object.contains_key(*field));
        if is_start {
            let run = object
                .get("start")
                .and_then(Value::as_str)
                .filter(|run| named(run))
                .ok_or_else(|| value_error("run is unnamed or reused"))?;
            if runs.iter().any(|(started, _)| started == run) {
                return Err(value_error("run is unnamed or reused"));
            }
            let arm = object
                .get("arm")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let task = object
                .get("task")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let variant = object
                .get("variant")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let repeat = object
                .get("repeat")
                .and_then(Value::as_i64)
                .unwrap_or_default();
            let in_plan = named(arm)
                && named(task)
                && named(variant)
                && placebo
                    .object
                    .get("arms")
                    .and_then(Value::as_object)
                    .is_some_and(|arms| arms.contains_key(arm))
                && placebo
                    .tasks
                    .get(task)
                    .is_some_and(|variants| variants.contains(&variant))
                && (0..placebo.repeats).contains(&repeat);
            if !in_plan {
                return Err(value_error("run is not in the plan"));
            }
            let mut record = Map::new();
            record.insert("run".to_owned(), Value::String(run.to_owned()));
            record.insert("passed".to_owned(), Value::Null);
            let cell: Cell = (arm.to_owned(), task.to_owned(), variant.to_owned(), repeat);
            let slot = if let Some(cell_index) = cells.iter().position(|(known, _)| *known == cell)
            {
                let attempt_index = cells.get(cell_index).map_or(0, |(_, group)| group.len());
                let group = cells
                    .get_mut(cell_index)
                    .ok_or_else(|| value_error("ledger line is missing or moved"))?;
                group.1.push(Value::Object(record));
                RunSlot {
                    cell_index,
                    attempt_index,
                }
            } else {
                cells.push((cell, vec![Value::Object(record)]));
                RunSlot {
                    cell_index: cells.len() - 1,
                    attempt_index: 0,
                }
            };
            runs.push((run.to_owned(), slot));
        } else {
            let run = object
                .get("end")
                .and_then(Value::as_str)
                .filter(|run| named(run))
                .ok_or_else(|| value_error("outcome without one open start"))?;
            let slot = match runs.iter().find(|(started, _)| started == run) {
                Some((_, slot)) => *slot,
                None => return Err(value_error("outcome without one open start")),
            };
            if !ended.insert(run.to_owned()) {
                return Err(value_error("outcome without one open start"));
            }
            let mut outcome = Map::new();
            for (key, value) in object {
                if key != "n" && key != "end" {
                    outcome.insert(key.clone(), value.clone());
                }
            }
            check_outcome(&outcome)?;
            let record = cells
                .get_mut(slot.cell_index)
                .and_then(|(_, group)| group.get_mut(slot.attempt_index))
                .and_then(Value::as_object_mut)
                .ok_or_else(|| value_error("outcome without one open start"))?;
            for field in OUTCOME {
                if let Some(value) = outcome.get(field) {
                    record.insert(field.to_owned(), value.clone());
                }
            }
        }
    }
    Ok(Recorded { cells })
}

/// Build the `rows` document the `results` command prints.
pub fn rows_value(recorded: &Recorded) -> Result<Value> {
    let mut rows = Vec::with_capacity(recorded.cells.len());
    for ((arm, task, variant, repeat), attempts) in recorded.cells() {
        let mut row = Map::new();
        row.insert("arm".to_owned(), Value::String(arm.clone()));
        row.insert("task".to_owned(), Value::String(task.clone()));
        row.insert("variant".to_owned(), Value::String(variant.clone()));
        row.insert("repeat".to_owned(), Value::from(*repeat));
        row.insert("attempts".to_owned(), Value::Array(attempts.clone()));
        rows.push(Value::Object(row));
    }
    Ok(Value::Array(rows))
}

/// Refuse results that leave out, add, move or change any recorded run.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] naming the first mismatch found.
pub fn check_complete(recorded: &Recorded, results: &Value) -> Result<()> {
    let rows = results
        .as_object()
        .and_then(|object| object.get("rows"))
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("results have missing or extra fields"))?;
    let mut given: Vec<(String, (Cell, usize, Value))> = Vec::new();
    for row in rows {
        let row_object = row
            .as_object()
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        let arm = row_object
            .get("arm")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("run is unnamed or reused"))?
            .to_owned();
        let task = row_object
            .get("task")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("run is unnamed or reused"))?
            .to_owned();
        let variant = row_object
            .get("variant")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("run is unnamed or reused"))?
            .to_owned();
        let repeat = row_object
            .get("repeat")
            .and_then(Value::as_i64)
            .ok_or_else(|| value_error("run is unnamed or reused"))?;
        let cell: Cell = (arm, task, variant, repeat);
        let attempts = row_object
            .get("attempts")
            .and_then(Value::as_array)
            .ok_or_else(|| value_error("run is unnamed or reused"))?;
        for (index, one) in attempts.iter().enumerate() {
            let run = one
                .get("run")
                .and_then(Value::as_str)
                .ok_or_else(|| value_error("run is unnamed or reused"))?;
            if given.iter().any(|(known, _)| known == run) {
                return Err(value_error("run is unnamed or reused"));
            }
            given.push((run.to_owned(), (cell.clone(), index, one.clone())));
        }
    }
    let mut known: Vec<(&str, (Cell, usize, Value))> = Vec::new();
    for (cell, group) in recorded.cells() {
        for (index, one) in group.iter().enumerate() {
            let run = one.get("run").and_then(Value::as_str).unwrap_or_default();
            known.push((run, (cell.clone(), index, one.clone())));
        }
    }
    let find = |run: &str| given.iter().find(|(known, _)| known == run);
    let omitted: Vec<&str> = known
        .iter()
        .map(|(run, _)| *run)
        .filter(|run| find(run).is_none())
        .collect();
    if !omitted.is_empty() {
        let example = omitted.iter().min().copied().unwrap_or_default();
        return Err(value_error(format!(
            "results omit recorded runs: {}, e.g. {example}",
            omitted.len()
        )));
    }
    let added: Vec<&str> = given
        .iter()
        .map(|(run, _)| run.as_str())
        .filter(|run| !known.iter().any(|(started, _)| started == run))
        .collect();
    if !added.is_empty() {
        let example = added.iter().min().copied().unwrap_or_default();
        return Err(value_error(format!(
            "results add unrecorded runs: {}, e.g. {example}",
            added.len()
        )));
    }
    let changed: Vec<&str> = known
        .iter()
        .filter(|(run, entry)| {
            find(run).is_some_and(|(_, given_entry)| {
                given_entry.0 != entry.0 || given_entry.1 != entry.1 || given_entry.2 != entry.2
            })
        })
        .map(|(run, _)| *run)
        .collect();
    if !changed.is_empty() {
        let example = changed.iter().min().copied().unwrap_or_default();
        return Err(value_error(format!(
            "results change recorded runs: {}, e.g. {example}",
            changed.len()
        )));
    }
    Ok(())
}

/// Add one line under a lock and return only once it is on disk.
fn append<F>(path: &Path, plan: &Value, plan_sha256: &str, line: &Value, admit: F) -> Result<()>
where
    F: FnOnce(&Recorded) -> Result<()>,
{
    refuse_linked_file(path)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    apply_no_follow(&mut options)?;
    let mut file = FileLock::new(options.open(path)?);
    file.file().lock()?;
    if file.file().metadata()?.len() > MAX_DOCUMENT_BYTES {
        return Err(value_error(format!(
            "ledger exceeds {MAX_DOCUMENT_BYTES} bytes"
        )));
    }
    let mut raw = Vec::new();
    file.file()
        .take(MAX_DOCUMENT_BYTES + 1)
        .read_to_end(&mut raw)?;
    if !u64::try_from(raw.len()).is_ok_and(|length| length <= MAX_DOCUMENT_BYTES) {
        return Err(value_error(format!(
            "ledger exceeds {MAX_DOCUMENT_BYTES} bytes"
        )));
    }
    let recorded = read(&raw, plan, plan_sha256)?;
    admit(&recorded)?;
    // Drop a line cut short by a crash, then append after the last full line.
    let position = raw
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    let position =
        u64::try_from(position).map_err(|_| value_error("ledger line is missing or moved"))?;
    file.file_mut().set_len(position)?;
    file.file_mut().seek(SeekFrom::Start(position))?;
    #[allow(clippy::naive_bytecount)]
    let count = raw.iter().filter(|byte| **byte == b'\n').count();
    let mut numbered = Map::new();
    numbered.insert(
        "n".to_owned(),
        Value::from(
            u64::try_from(count).map_err(|_| value_error("ledger line is missing or moved"))?,
        ),
    );
    if let Some(object) = line.as_object() {
        for (key, value) in object {
            numbered.insert(key.clone(), value.clone());
        }
    }
    let text = dumps_default(&Value::Object(numbered))?;
    file.file_mut().write_all(text.as_bytes())?;
    file.file_mut().write_all(b"\n")?;
    file.file_mut().flush()?;
    file.file().sync_all()?;
    Ok(())
}

/// Create a new ledger for a plan that asks for one. Never overwrite.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the plan does not ask for a
/// ledger, and [`VerificationError::Io`] when the file already exists or
/// the path reaches through a symbolic link.
pub fn create(path: &Path, plan: &Value, plan_sha256: &str) -> Result<()> {
    check_placebo_plan(plan)?;
    if plan.get("attempt_ledger") != Some(&Value::Bool(true)) {
        return Err(value_error("plan does not ask for an attempt ledger"));
    }
    // Refuse a path reached through a symbolic link, so a new ledger is
    // never created outside its own folder.
    ensure_no_symlink_components(path)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    apply_no_follow(&mut options)?;
    let mut file = options.open(path)?;
    let mut header = Map::new();
    header.insert("n".to_owned(), Value::from(0));
    header.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    let text = dumps_default(&Value::Object(header))?;
    file.write_all(text.as_bytes())?;
    file.write_all(b"\n")?;
    file.flush()?;
    file.sync_all()?;
    drop(file);
    sync_parent_directory(path)
}

/// Flush a newly created file's name through its parent directory.
fn sync_parent_directory(path: &Path) -> Result<()> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let directory = File::open(parent)?;
    directory.sync_all()?;
    Ok(())
}

/// Whether one launch finished with a saved outcome.
enum Launch {
    /// The outcome line is on disk.
    Saved,
    /// The command ran but left no usable outcome; carries the reason.
    Unfinished(String),
}

/// Build an isolated, environment-scrubbed command for one attempt launch.
fn attempt_command_with_env<I, K, V>(
    command: &[String],
    run_id: &str,
    parent_env: I,
) -> Result<Command>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<OsStr>,
    V: AsRef<OsStr>,
{
    let mut program = Command::new(
        command
            .first()
            .ok_or_else(|| value_error("no command to launch"))?,
    );
    program
        .args(command.iter().skip(1))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    sanitize_subprocess_env_from(&mut program, parent_env);
    program.env("ATTEMPT_RUN", run_id);
    isolate_process_group(&mut program);
    Ok(program)
}

/// The standard input of a launched command.
///
/// On Unix the command inherits the cell lock's open file description as its
/// standard input. The lock then stays held for as long as the command, or a
/// descendant that keeps the descriptor, runs, so losing the recorder alone
/// cannot release it. The lock file is empty and readable, so reading standard
/// input meets end of file at once, as the null device does. Elsewhere the
/// lock ends with the recorder and the command reads the null device.
#[cfg(unix)]
fn inherited_lock(lock: &File) -> Result<Stdio> {
    Ok(Stdio::from(lock.try_clone()?))
}

/// The null standard input of a launched command where it cannot inherit the
/// cell lock.
#[cfg(not(unix))]
#[allow(clippy::unnecessary_wraps)]
fn inherited_lock(_lock: &File) -> Result<Stdio> {
    Ok(Stdio::null())
}

#[cfg(all(test, unix))]
fn bounded_output_with_timeout(
    program: &mut Command,
    timeout: Duration,
) -> std::io::Result<std::process::Output> {
    let child = program.spawn()?;
    bounded_output_of_child(child, timeout)
}

fn bounded_output_of_child(
    mut child: std::process::Child,
    timeout: Duration,
) -> std::io::Result<std::process::Output> {
    let Some(stdout) = child.stdout.take() else {
        terminate_process_group(&mut child);
        return Err(std::io::Error::other("missing child stdout"));
    };
    let (sender, receiver) = mpsc::channel::<std::io::Result<Vec<u8>>>();
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout
            .take(MAX_DOCUMENT_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)
            .map(|_| bytes);
        let _ = sender.send(result);
    });
    let deadline = Instant::now() + timeout;
    let stdout = match receiver.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            terminate_process_group(&mut child);
            let _ = reader.join();
            return Err(error);
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            terminate_process_group(&mut child);
            if receiver.recv_timeout(Duration::from_millis(200)).is_ok() {
                let _ = reader.join();
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "command timed out",
            ));
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            terminate_process_group(&mut child);
            let _ = reader.join();
            return Err(std::io::Error::other("stdout reader failed"));
        }
    };
    if u64::try_from(stdout.len())
        .ok()
        .is_none_or(|length| length > MAX_DOCUMENT_BYTES)
    {
        terminate_process_group(&mut child);
        let _ = reader.join();
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("command stdout exceeds {MAX_DOCUMENT_BYTES} bytes"),
        ));
    }
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => {
                let _ = reader.join();
                return Err(error);
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            terminate_process_group(&mut child);
            let _ = reader.join();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "command timed out",
            ));
        }
        thread::sleep(ATTEMPT_POLL.min(remaining));
    };
    let _ = reader.join();
    Ok(std::process::Output {
        status,
        stdout,
        stderr: Vec::new(),
    })
}

/// Launch one run of a cell: append the start line, run the command, and
/// append its printed outcome. The command inherits `lock` as its standard
/// input and holds it until the command and any descendants keeping that
/// descriptor exit.
fn record<F>(
    path: &Path,
    plan: &Value,
    plan_sha256: &str,
    start: &Map<String, Value>,
    admit: F,
    command: &[String],
    timeout: Duration,
    lock: &File,
) -> Result<(String, Launch)>
where
    F: FnOnce(&Recorded) -> Result<()>,
{
    let name = start
        .get("start")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    append(
        path,
        plan,
        plan_sha256,
        &Value::Object(start.clone()),
        admit,
    )?;
    let mut remaining = 5_u32;
    let output = loop {
        let mut program = attempt_command_with_env(command, &name, std::env::vars_os())?;
        program.stdin(inherited_lock(lock)?);
        let child = match program.spawn() {
            Ok(child) => child,
            Err(error)
                if remaining > 1
                    && matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                    ) =>
            {
                remaining -= 1;
                thread::sleep(Duration::from_millis(10));
                continue;
            }
            Err(error) => return Ok((name, Launch::Unfinished(error.to_string()))),
        };
        drop(program);
        match bounded_output_of_child(child, timeout) {
            Ok(output) => break output,
            Err(error) => return Ok((name, Launch::Unfinished(error.to_string()))),
        }
    };
    let outcome = (|| -> Result<Map<String, Value>> {
        let text = std::str::from_utf8(&output.stdout)
            .map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
        let value = parse_unique(text)?;
        let object = value
            .as_object()
            .ok_or_else(|| value_error("outcome has missing or extra fields"))?
            .clone();
        check_outcome(&object)?;
        Ok(object)
    })();
    let mut outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => return Ok((name, Launch::Unfinished(error.to_string()))),
    };
    let failed = !matches!(output.status.code(), Some(0));
    if failed && outcome.get("passed") == Some(&Value::Bool(true)) {
        // Preserve usage but do not credit a pass contradicted by the exit.
        outcome.insert("passed".to_owned(), Value::Null);
    }
    let mut end = Map::new();
    end.insert("end".to_owned(), Value::String(name.clone()));
    for (key, value) in &outcome {
        end.insert(key.clone(), value.clone());
    }
    append(path, plan, plan_sha256, &Value::Object(end), |_| Ok(()))?;
    Ok((name, Launch::Saved))
}

/// Launch one run of a cell once and return the run id and, when the run
/// left no usable outcome, the reason.
///
/// The start line is on disk before the command launches. A concurrent
/// launch of the same cell is refused until the cell lock is released, and
/// on Unix the command inherits that lock, so an interrupted recorder leaves
/// its cell locked while its command still runs. A ledger path that is a
/// symbolic link, or that reaches its folder through one, is refused before
/// anything is opened or created.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the cell is already running,
/// already scored, over the attempt limit, not in the plan, or reached
/// through a symbolic link.
pub fn run_cell(
    path: &Path,
    plan: &Value,
    plan_sha256: &str,
    arm: &str,
    task: &str,
    variant: &str,
    repeat: i64,
    command: &[String],
) -> Result<(String, Option<String>)> {
    run_cell_with_timeout(
        path,
        plan,
        plan_sha256,
        arm,
        task,
        variant,
        repeat,
        command,
        ATTEMPT_TIMEOUT,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_cell_with_timeout(
    path: &Path,
    plan: &Value,
    plan_sha256: &str,
    arm: &str,
    task: &str,
    variant: &str,
    repeat: i64,
    command: &[String],
    timeout: Duration,
) -> Result<(String, Option<String>)> {
    let placebo = check_placebo_plan(plan)?;
    if plan.get("attempt_ledger") != Some(&Value::Bool(true)) {
        return Err(value_error("plan does not ask for an attempt ledger"));
    }
    // Refuse a ledger that is a symbolic link or that reaches its folder
    // through one, so no external target or external lock file is ever
    // opened, created or mutated.
    refuse_linked_file(path)?;
    let cell: Cell = (arm.to_owned(), task.to_owned(), variant.to_owned(), repeat);
    let admit = |recorded: &Recorded| -> Result<()> {
        let past: Vec<&Value> = recorded
            .cells()
            .iter()
            .filter(
                |((known_arm, known_task, known_variant, known_repeat), _)| {
                    known_arm == &cell.0
                        && known_task == &cell.1
                        && known_variant == &cell.2
                        && known_repeat == &cell.3
                },
            )
            .flat_map(|(_, group)| group)
            .collect();
        if past
            .iter()
            .any(|one| one.get("passed").is_some_and(|value| !value.is_null()))
        {
            return Err(value_error(
                "this run already has a score; a scored run is final",
            ));
        }
        let limit = usize::try_from(placebo.max_attempts)
            .map_err(|_| value_error("attempt limit reached"))?;
        if past.len() >= limit {
            return Err(value_error("attempt limit reached"));
        }
        Ok(())
    };
    let name = new_run_id()?;
    let mut start = Map::new();
    start.insert("start".to_owned(), Value::String(name.clone()));
    start.insert("arm".to_owned(), Value::from(arm));
    start.insert("task".to_owned(), Value::from(task));
    start.insert("variant".to_owned(), Value::from(variant));
    start.insert("repeat".to_owned(), Value::from(repeat));
    // Check the new start as a reader would before it is written.
    let mut header = Map::new();
    header.insert("n".to_owned(), Value::from(0));
    header.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    let mut first = Map::new();
    first.insert("n".to_owned(), Value::from(1));
    for (key, value) in &start {
        first.insert(key.clone(), value.clone());
    }
    let header_text = format!(
        "{}\n{}\n",
        dumps_default(&Value::Object(header))?,
        dumps_default(&Value::Object(first))?
    );
    read(header_text.as_bytes(), plan, plan_sha256)?;
    // Share the lock with the command so losing the recorder alone cannot
    // release it. Keep lock files: unlinking one could split contenders
    // across two inodes.
    let key = dumps_default(&Value::Array(vec![
        Value::from(arm),
        Value::from(task),
        Value::from(variant),
        Value::from(repeat),
    ]))?;
    // The ledger path was already refused as a link, so resolving it moves
    // nothing; the lock folder beside it must also be a real directory and
    // the lock file inside it a real file, or nothing is created.
    let ledger = resolve_path(path)?;
    let folder = PathBuf::from(format!("{}.locks", ledger.display()));
    refuse_linked_directory(&folder)?;
    match fs::create_dir(&folder) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    let lock_path = folder.join(sha256(key.as_bytes()));
    refuse_linked_file(&lock_path)?;
    // The command inherits this description as its standard input, so the
    // file must be readable: it stays empty, and reading it meets end of file.
    let mut options = OpenOptions::new();
    options.read(true).append(true).create(true);
    apply_no_follow(&mut options)?;
    let lock = FileLock::new(options.open(&lock_path)?);
    match lock.file().try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => {
            return Err(value_error("this cell is already running"));
        }
        Err(std::fs::TryLockError::Error(error)) => {
            return Err(VerificationError::Io(error));
        }
    }
    let recorded = record(
        path,
        plan,
        plan_sha256,
        &start,
        admit,
        command,
        timeout,
        lock.file(),
    );
    // An explicit unlock would also release the lock inherited by live descendants.
    #[cfg(unix)]
    lock.close_without_unlock();
    #[cfg(not(unix))]
    drop(lock);
    let (run, launch) = recorded?;
    let unfinished = match launch {
        Launch::Saved => None,
        Launch::Unfinished(reason) => Some(reason),
    };
    Ok((run, unfinished))
}

/// Parsed arguments of one attempt-ledger subcommand.
struct LedgerArgs {
    ledger: PathBuf,
    plan: PathBuf,
    cell: Option<(String, String, String, i64)>,
    command: Vec<String>,
}

fn parse_ledger_args(subcommand: &str, tokens: &[String]) -> Result<LedgerArgs> {
    let run_shape = subcommand == "run";
    let mut ledger: Option<String> = None;
    let mut plan: Option<String> = None;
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
            let takes_value = matches!(
                name.as_str(),
                "plan" | "arm" | "task" | "variant" | "repeat"
            );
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
                "plan" => plan = Some(value),
                "arm" => arm = Some(value),
                "task" => task = Some(value),
                "variant" => variant = Some(value),
                "repeat" => {
                    repeat = Some(
                        value
                            .parse::<i64>()
                            .map_err(|_| value_error("invalid repeat count"))?,
                    );
                }
                _ => return Err(value_error(format!("unrecognized option: --{name}"))),
            }
        } else {
            if ledger.is_some() {
                return Err(value_error("expected one ledger path"));
            }
            ledger = Some(token.clone());
            index += 1;
        }
    }
    let ledger = ledger.ok_or_else(|| value_error("missing required ledger path"))?;
    let plan = plan.ok_or_else(|| value_error("missing required option --plan"))?;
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
        None
    };
    Ok(LedgerArgs {
        ledger: PathBuf::from(ledger),
        plan: PathBuf::from(plan),
        cell,
        command,
    })
}

/// Run one attempt-ledger subcommand and capture its output.
///
/// `new LEDGER --plan PLAN` creates a ledger, `run LEDGER --plan PLAN --arm
/// A --task T --variant V --repeat N -- CMD...` records one launch, and
/// `results LEDGER --plan PLAN` prints the scored rows.
#[allow(clippy::cognitive_complexity)]
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let Some(subcommand) = args.first() else {
            return Err(value_error("missing command"));
        };
        if !matches!(subcommand.as_str(), "new" | "run" | "results") {
            return Err(value_error(format!("unknown command: {subcommand}")));
        }
        let parsed = parse_ledger_args(subcommand, &args[1..])?;
        let raw_plan = crate::util::read_bounded(&parsed.plan, MAX_DOCUMENT_BYTES)?;
        let plan_text = std::str::from_utf8(&raw_plan)
            .map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
        let plan = parse_unique(plan_text)?;
        let plan_sha256 = sha256(&raw_plan);
        match subcommand.as_str() {
            "new" => {
                create(&parsed.ledger, &plan, &plan_sha256)?;
                Ok(LedgerOutcome {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                })
            }
            "run" => {
                let (arm, task, variant, repeat) = parsed
                    .cell
                    .ok_or_else(|| value_error("missing required options for run"))?;
                let (name, unfinished) = run_cell(
                    &parsed.ledger,
                    &plan,
                    &plan_sha256,
                    &arm,
                    &task,
                    &variant,
                    repeat,
                    &parsed.command,
                )?;
                let mut report = Map::new();
                report.insert("run".to_owned(), Value::String(name.clone()));
                report.insert("saved".to_owned(), Value::from(unfinished.is_none()));
                Ok(LedgerOutcome {
                    exit_code: i32::from(unfinished.is_some()),
                    stdout: format!("{}\n", dumps_default(&Value::Object(report))?),
                    stderr: unfinished
                        .map_or_default(|reason| format!("unfinished run {name}: {reason}\n")),
                })
            }
            "results" => {
                let raw = crate::util::read_bounded(&parsed.ledger, MAX_DOCUMENT_BYTES)?;
                let recorded = read(&raw, &plan, &plan_sha256)?;
                let mut report = Map::new();
                for field in ["tasks_sha256", "grader_sha256"] {
                    report.insert(
                        field.to_owned(),
                        plan.get(field).cloned().unwrap_or(Value::Null),
                    );
                }
                report.insert("rows".to_owned(), rows_value(&recorded)?);
                Ok(LedgerOutcome {
                    exit_code: 0,
                    stdout: format!("{}\n", dumps_default(&Value::Object(report))?),
                    stderr: String::new(),
                })
            }
            _ => Err(value_error(format!("unknown command: {subcommand}"))),
        }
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

/// Run one attempt-ledger subcommand, print its output, and return the code.
pub fn run(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attempt_command_scrubs_secret_env_and_preserves_attempt_run() -> Result<()> {
        let cmd = vec!["sh".to_owned(), "-c".to_owned(), "true".to_owned()];
        let env = [
            ("PATH", "/usr/bin:/bin"),
            ("OPENAI_API_KEY", "redacted-openai-fixture"),
            ("NOUS_API_KEY", "redacted-nous-fixture"),
            ("GH_TOKEN", "redacted-gh-fixture"),
            ("AWS_SECRET_ACCESS_KEY", "redacted-aws-fixture"),
        ];
        let program = attempt_command_with_env(&cmd, "run-42", env)?;
        let entries: Vec<(String, Option<String>)> = program
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(entries.contains(&("PATH".to_owned(), Some("/usr/bin:/bin".to_owned()))));
        assert!(entries.contains(&("ATTEMPT_RUN".to_owned(), Some("run-42".to_owned()))));
        for secret in [
            "OPENAI_API_KEY",
            "NOUS_API_KEY",
            "GH_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
        ] {
            assert!(
                !entries.iter().any(|(key, _)| key == secret),
                "{secret} must be stripped from attempt command env"
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn attempt_subprocess_cannot_read_scrubbed_secrets() -> Result<()> {
        let script = r#"printf '%s|%s|%s|%s' "${OPENAI_API_KEY:-}" "${NOUS_API_KEY:-}" "${GH_TOKEN:-}" "${ATTEMPT_RUN:-}""#;
        let cmd = vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()];
        let env = [
            ("PATH", "/usr/local/bin:/usr/bin:/bin"),
            ("OPENAI_API_KEY", "redacted-openai-fixture"),
            ("NOUS_API_KEY", "redacted-nous-fixture"),
            ("GH_TOKEN", "redacted-gh-fixture"),
        ];
        let mut program = attempt_command_with_env(&cmd, "run-77", env)?;
        let output = bounded_output_with_timeout(&mut program, Duration::from_secs(5))?;
        assert!(output.status.success());
        assert_eq!(output.stdout, b"|||run-77");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn bounded_timeout_terminates_hung_process_group_promptly() -> Result<()> {
        let cmd = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "sleep 30 & exec sleep 30".to_owned(),
        ];
        let mut program = attempt_command_with_env(&cmd, "run-hang", std::env::vars_os())?;
        let started = Instant::now();
        let outcome = bounded_output_with_timeout(&mut program, Duration::from_millis(150));
        let elapsed = started.elapsed();
        let Err(error) = outcome else {
            return Err(value_error("hung attempt command must time out"));
        };
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        assert!(
            elapsed < Duration::from_secs(5),
            "process group kill took too long: {elapsed:?}"
        );
        Ok(())
    }
}
