//! Opt-in, before any paid run: can this grader fail an answer with a missing
//! row or two rows swapped?
//!
//! `controls.json --plan plan.json --grader FILE -- CMD...` checks the
//! grader whose digest the plan pins against every declared good and bad
//! answer of every planned task and variant. CMD must run FILE. It is called
//! once per answer as `CMD... TASK VARIANT` with the answer on standard
//! input, and prints true or false. Name every other file the verdict depends
//! on with `--helper FILE` to have later campaign commands refuse if one
//! changed. Runs no model. Exit codes: 0 every bad answer failed and every
//! good one passed; 1 hold; 2 refused.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use crate::attempt_ledger::LedgerOutcome;
use crate::content_placebo::{check_placebo_plan, is_name_list};
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{dumps_default, is_sha256, parse_unique};
use crate::util::{
    MAX_DOCUMENT_BYTES, absolute_lexical, ensure_no_symlink_components, isolate_process_group,
    read_bounded, sanitize_subprocess_env_from, spawn_thread_with_transient_retry,
    spawn_with_transient_retry, terminate_process_group,
};

/// Limit of the claim supported by this report.
pub const SCOPE: &str =
    "listed answers and single-row edits only; not proof that the grader is right";
/// The fields one control cell must hold, and no others.
const CELL: [&str; 4] = ["good", "header", "notice", "bad"];
/// The row edits a control may ask the grader to notice.
pub const EDITS: [&str; 2] = ["rows", "order"];
/// Longest one grader answer may take.
const GRADE_TIMEOUT: Duration = Duration::from_secs(60);
/// How often a running grader is checked against the deadline.
const GRADE_POLL: Duration = Duration::from_millis(20);
/// Most bytes read from one grader's standard output; a longer grader
/// answer is refused as unusable.
const MAX_GRADER_STDOUT_BYTES: u64 = 64 * 1024;
/// Most generated bad answers one control cell may try, so no cell asks
/// for one copy per row of an unbounded answer.
const MAX_GENERATED_EDITS_PER_CELL: usize = 1_024;
/// Most bytes of generated bad answers one control cell may try, so the
/// copies of one answer cannot exhaust memory.
const MAX_GENERATED_BYTES_PER_CELL: u64 = 16 * 1024 * 1024;

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// The remaining budget of generated bad answers for one cell. Every edit
/// is charged before it is allocated, so a cell can never build more
/// copies than the caps allow.
struct EditBudget {
    /// Answers still allowed.
    answers: usize,
    /// Bytes still allowed across every generated answer.
    bytes: u64,
}

impl EditBudget {
    /// Charge one projected answer of `bytes` bytes, failing closed before
    /// the cap is passed.
    fn charge(&mut self, bytes: usize) -> Result<()> {
        if self.answers == 0 {
            return Err(value_error(format!(
                "a control may generate at most {MAX_GENERATED_EDITS_PER_CELL} bad answers"
            )));
        }
        let bytes = u64::try_from(bytes)
            .map_err(|_| value_error("a control answer exceeds the size limit"))?;
        if self.bytes < bytes {
            return Err(value_error(format!(
                "a control may generate at most {MAX_GENERATED_BYTES_PER_CELL} bytes of bad answers"
            )));
        }
        self.answers -= 1;
        self.bytes -= bytes;
        Ok(())
    }
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

/// Trim like Python's `bytes.strip()`: spaces, tabs, line feeds, carriage
/// returns, vertical tabs and form feeds. `trim_ascii` would leave a
/// vertical tab at either end.
fn strip_python_whitespace(bytes: &[u8]) -> &[u8] {
    let stripped = |byte: u8| matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | b'\x0b' | b'\x0c');
    let Some(start) = bytes.iter().position(|byte| !stripped(*byte)) else {
        return &[];
    };
    let end = bytes
        .iter()
        .rposition(|byte| !stripped(*byte))
        .map_or(start, |end| end + 1);
    &bytes[start..end]
}

/// Drop each row once and swap each pair of neighbouring rows once. Blank
/// and header lines stay. Every edit is charged to `budget` before it is
/// allocated, so no unbounded run of copies is ever built.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the edits would pass the
/// per-cell budget of generated bad answers.
fn edits(
    answer: &str,
    header: usize,
    notice: &[&str],
    budget: &mut EditBudget,
) -> Result<Vec<(String, String)>> {
    let lines: Vec<&str> = answer.split('\n').collect();
    let rows: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|&(index, line)| index >= header && !line.chars().all(python_whitespace))
        .map(|(index, _)| index)
        .collect();
    let mut found: Vec<(String, String)> = Vec::new();
    if notice.contains(&"rows") {
        for (number, row) in rows.iter().enumerate() {
            budget.charge(answer.len())?;
            let mut dropped = lines.clone();
            dropped.remove(*row);
            found.push((format!("row {} missing", number + 1), dropped.join("\n")));
        }
    }
    if notice.contains(&"order") {
        for number in 0..rows.len().saturating_sub(1) {
            budget.charge(answer.len())?;
            let mut swapped = lines.clone();
            swapped.swap(rows[number], rows[number + 1]);
            found.push((
                format!("rows {} and {} swapped", number + 1, number + 2),
                swapped.join("\n"),
            ));
        }
    }
    Ok(found)
}

/// The faulty answers of one task variant, one pair of label and answer for
/// each listed fault and each single-row edit that is not itself a listed
/// good answer.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the cell is malformed, holds
/// no fault to try, or would pass the per-cell budget of generated bad
/// answers.
pub fn bad_answers(cell: &Value) -> Result<Vec<(String, String)>> {
    let object = cell
        .as_object()
        .ok_or_else(|| value_error("control has missing or extra fields"))?;
    if object.len() != CELL.len() || !CELL.iter().all(|field| object.contains_key(*field)) {
        return Err(value_error("control has missing or extra fields"));
    }
    let good = object
        .get("good")
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("good must list distinct accepted answers"))?;
    let good: Vec<&str> = good
        .iter()
        .map(|answer| answer.as_str())
        .collect::<Option<_>>()
        .ok_or_else(|| value_error("good must list distinct accepted answers"))?;
    let distinct: BTreeSet<&str> = good.iter().copied().collect();
    if good.is_empty() || distinct.len() != good.len() {
        return Err(value_error("good must list distinct accepted answers"));
    }
    let header = object
        .get("header")
        .and_then(Value::as_i64)
        .ok_or_else(|| value_error("header must be a line count"))?;
    if header < 0 {
        return Err(value_error("header must be a line count"));
    }
    let header = usize::try_from(header).map_err(|_| value_error("header must be a line count"))?;
    let notice = object.get("notice");
    let kinds = notice.and_then(Value::as_array);
    let named = is_name_list(notice)
        && kinds.is_some_and(|items| {
            items
                .iter()
                .all(|kind| kind.as_str().is_some_and(|kind| EDITS.contains(&kind)))
        });
    if !named {
        return Err(value_error("notice may only name ('rows', 'order')"));
    }
    let kinds: Vec<&str> = kinds
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let bad = object
        .get("bad")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("bad must map labels to answers"))?;
    if bad.values().any(|answer| answer.as_str().is_none()) {
        return Err(value_error("bad must map labels to answers"));
    }
    if bad
        .values()
        .filter_map(Value::as_str)
        .any(|answer| good.contains(&answer))
    {
        return Err(value_error("one answer is listed as both good and bad"));
    }
    let mut found: Vec<(String, String)> = bad
        .iter()
        .filter_map(|(label, answer)| {
            answer
                .as_str()
                .map(|answer| (format!("listed: {label}"), answer.to_owned()))
        })
        .collect();
    let first = good
        .first()
        .copied()
        .ok_or_else(|| value_error("good must list distinct accepted answers"))?;
    // One budget spans every kind, so the two edit kinds share the caps.
    let mut budget = EditBudget {
        answers: MAX_GENERATED_EDITS_PER_CELL,
        bytes: MAX_GENERATED_BYTES_PER_CELL,
    };
    for kind in kinds {
        let fresh: Vec<(String, String)> = edits(first, header, &[kind], &mut budget)?
            .into_iter()
            .filter(|(_, answer)| !good.contains(&answer.as_str()))
            .collect();
        if fresh.is_empty() {
            return Err(value_error(format!(
                "no {kind} edit can be made from the first good answer"
            )));
        }
        found.extend(fresh);
    }
    if found.is_empty() {
        return Err(value_error("a control needs at least one bad answer"));
    }
    Ok(found)
}

/// Build an isolated, environment-scrubbed command for one grader launch.
fn grader_command_with_env<I, K, V>(
    command: &[String],
    task: &str,
    variant: &str,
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
        .arg(task)
        .arg(variant)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    sanitize_subprocess_env_from(&mut program, parent_env);
    isolate_process_group(&mut program);
    Ok(program)
}

/// Run one answer through the grader command and return whether it passed.
fn grade(command: &[String], task: &str, variant: &str, answer: &str) -> Result<bool> {
    let mut program = grader_command_with_env(command, task, variant, std::env::vars_os())?;
    grade_process(
        spawn_with_transient_retry(&mut program)?,
        task,
        variant,
        answer,
    )
}

/// Collect both helper threads once each has reported, so neither join waits.
fn join_grader_threads(writer: thread::JoinHandle<()>, reader: thread::JoinHandle<()>) {
    let _ = writer.join();
    let _ = reader.join();
}

/// Time left before the deadline.
fn remaining(deadline: Instant) -> Duration {
    deadline.saturating_duration_since(Instant::now())
}

/// Wait for one launched grader under the deadline and read its verdict.
///
/// One shared deadline spans the verdict read, the answer write and the wait
/// for the exit status. The exit status is collected last: until then the
/// grader has not been reaped, so one that misses the deadline can still be
/// terminated together with its descendants. Once it is reaped its process
/// group may name another process, so nothing is signalled after that point.
fn grade_process(mut child: Child, task: &str, variant: &str, answer: &str) -> Result<bool> {
    let timeout = || value_error(format!("{task}/{variant}: grader did not answer in time"));
    let answer_bytes = answer.as_bytes().to_owned();
    let stdin = child.stdin.take();
    let (written, written_rx) = mpsc::channel::<()>();
    let writer = match spawn_thread_with_transient_retry("grader-stdin", move || {
        if let Some(mut pipe) = stdin {
            let _ = pipe.write_all(&answer_bytes);
        }
        let _ = written.send(());
    }) {
        Ok(writer) => writer,
        Err(error) => {
            terminate_process_group(&mut child);
            return Err(VerificationError::Io(error));
        }
    };
    // Read the verdict from its own thread so a chatty grader cannot fill
    // the pipe and block. The read is capped, so a chatty grader cannot
    // exhaust memory either: one byte past the cap marks the output
    // unusable.
    let stdout = child.stdout.take();
    let (sender, receiver) = mpsc::channel::<Vec<u8>>();
    let reader = match spawn_thread_with_transient_retry("grader-stdout", move || {
        let mut buffer = Vec::new();
        if let Some(pipe) = stdout {
            let _ = pipe
                .take(MAX_GRADER_STDOUT_BYTES + 1)
                .read_to_end(&mut buffer);
        }
        let _ = sender.send(buffer);
    }) {
        Ok(reader) => reader,
        Err(error) => {
            terminate_process_group(&mut child);
            let _ = writer.join();
            return Err(VerificationError::Io(error));
        }
    };
    // Each thread reports once it is done, so every wait is bounded by the
    // one deadline and a thread is collected only after it reported.
    let deadline = Instant::now() + GRADE_TIMEOUT;
    let Ok(output) = receiver.recv_timeout(remaining(deadline)) else {
        terminate_process_group(&mut child);
        return Err(timeout());
    };
    if written_rx.recv_timeout(remaining(deadline)).is_err() {
        terminate_process_group(&mut child);
        return Err(timeout());
    }
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            // The grader is no longer waitable and may have been reaped
            // elsewhere, so nothing is signalled to it.
            Err(error) => {
                join_grader_threads(writer, reader);
                return Err(VerificationError::Io(error));
            }
        }
        if Instant::now() >= deadline {
            terminate_process_group(&mut child);
            return Err(timeout());
        }
        thread::sleep(GRADE_POLL);
    };
    // The grader is reaped and both threads reported, so collecting them
    // returns at once.
    join_grader_threads(writer, reader);
    if u64::try_from(output.len()).is_ok_and(|length| length > MAX_GRADER_STDOUT_BYTES) {
        return Err(value_error(format!(
            "{task}/{variant}: grader printed more than {MAX_GRADER_STDOUT_BYTES} bytes"
        )));
    }
    let verdict = strip_python_whitespace(&output);
    if !status.success() || (verdict != b"true" && verdict != b"false") {
        return Err(value_error(format!(
            "{task}/{variant}: grader gave no true or false"
        )));
    }
    Ok(verdict == b"true")
}

/// The planned tasks and their sorted variants, as a report records them.
fn covered_tasks(plan: &Value) -> Result<Value> {
    let placebo = check_placebo_plan(plan)?;
    let mut covered = Map::new();
    for (task, variants) in &placebo.tasks {
        let mut sorted: Vec<&str> = variants.clone();
        sorted.sort_unstable();
        covered.insert(
            (*task).to_owned(),
            Value::Array(sorted.into_iter().map(Value::from).collect()),
        );
    }
    Ok(Value::Object(covered))
}

/// Check one grader against the controls of every planned task and variant.
///
/// Every cell is validated before any grader runs, and one cell's bad
/// answers are generated at a time inside the grading loop, so no run ever
/// holds more than one cell's answers in memory.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the controls do not cover
/// exactly the planned tasks and variants, a cell is unusable or over the
/// budget of generated bad answers, or a grader answer crashes, times out
/// or prints no verdict, and [`VerificationError::Io`] when a grader cannot
/// be launched.
pub fn run(plan: &Value, controls: &Value, command: &[String]) -> Result<Value> {
    let placebo = check_placebo_plan(plan)?;
    let given = controls
        .as_object()
        .ok_or_else(|| value_error("controls must cover exactly the planned tasks and variants"))?;
    if given.len() != placebo.tasks.len()
        || !placebo.tasks.keys().all(|task| given.contains_key(*task))
    {
        return Err(value_error(
            "controls must cover exactly the planned tasks and variants",
        ));
    }
    // Validate every cell before any grader runs, one cell at a time, so a
    // refusal is named before anything is spent.
    let mut planned: Vec<(&str, &str, &Value)> = Vec::new();
    for (task, variants) in &placebo.tasks {
        let entry = given.get(*task).and_then(Value::as_object).ok_or_else(|| {
            value_error("controls must cover exactly the planned tasks and variants")
        })?;
        if entry.len() != variants.len()
            || !variants.iter().all(|variant| entry.contains_key(*variant))
        {
            return Err(value_error(
                "controls must cover exactly the planned tasks and variants",
            ));
        }
        for variant in variants {
            let cell = entry.get(*variant).ok_or_else(|| {
                value_error("controls must cover exactly the planned tasks and variants")
            })?;
            bad_answers(cell)?;
            planned.push((*task, *variant, cell));
        }
    }
    // Grade one cell at a time, generating only its bad answers, so only
    // one bounded set of answers is ever held at once.
    let mut missed: Vec<Value> = Vec::new();
    let mut rejected: Vec<Value> = Vec::new();
    let mut grader_runs = 0_u64;
    for (task, variant, cell) in planned {
        let good: Vec<String> = cell
            .get("good")
            .and_then(Value::as_array)
            .ok_or_else(|| value_error("good must list distinct accepted answers"))?
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        let bad = bad_answers(cell)?;
        for (number, answer) in good.iter().enumerate() {
            if !grade(command, task, variant, answer)? {
                rejected.push(Value::Array(vec![
                    Value::from(task),
                    Value::from(variant),
                    Value::from(format!("good {}", number + 1)),
                ]));
            }
        }
        for (label, answer) in &bad {
            if grade(command, task, variant, answer)? {
                missed.push(Value::Array(vec![
                    Value::from(task),
                    Value::from(variant),
                    Value::from(label.as_str()),
                ]));
            }
        }
        let cell_runs = u64::try_from(good.len() + bad.len())
            .map_err(|_| value_error("row count exceeds the JSON integer range"))?;
        grader_runs = grader_runs
            .checked_add(cell_runs)
            .ok_or_else(|| value_error("row count exceeds the JSON integer range"))?;
    }
    let decision = if missed.is_empty() && rejected.is_empty() {
        "sees_listed_faults"
    } else {
        "hold"
    };
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("decision".to_owned(), Value::from(decision));
    report.insert("grader_runs".to_owned(), Value::from(grader_runs));
    report.insert("missed".to_owned(), Value::Array(missed));
    report.insert("rejected".to_owned(), Value::Array(rejected));
    report.insert("covered".to_owned(), covered_tasks(plan)?);
    for field in ["tasks_sha256", "grader_sha256"] {
        report.insert(
            field.to_owned(),
            plan.get(field)
                .cloned()
                .ok_or_else(|| value_error("plan has missing or extra fields"))?,
        );
    }
    Ok(Value::Object(report))
}

/// Read one declared grader or helper file without following a symbolic link
/// at any component, and return its absolute path and digest.
///
/// The path is checked again after the bounded read, so a component swapped
/// for a symbolic link while the bytes were read fails closed instead of
/// escaping the declared file.
fn file_digest(path: &Path) -> Result<(String, String)> {
    ensure_no_symlink_components(path)?;
    let absolute = absolute_lexical(path)?;
    let name = absolute
        .to_str()
        .ok_or_else(|| value_error("a grader file path is not valid utf-8"))?
        .to_owned();
    let bytes = read_bounded(path, MAX_DOCUMENT_BYTES).map_err(|error| match error {
        VerificationError::Io(io) => VerificationError::Io(std::io::Error::new(
            io.kind(),
            format!("{}: {io}", path.display()),
        )),
        other => other,
    })?;
    ensure_no_symlink_components(path)?;
    Ok((name, sha256(&bytes)))
}

/// The absolute path and digest of every declared grader or helper file.
fn file_digests(paths: &[PathBuf]) -> Result<Map<String, Value>> {
    let mut digests = Map::new();
    for path in paths {
        let (name, digest) = file_digest(path)?;
        digests.insert(name, Value::from(digest));
    }
    Ok(digests)
}

/// Refuse a stage whose grader was not shown to work on every planned task
/// and variant.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the report is not a passing
/// grader control report for this plan.
pub fn check_report(report: &Value, plan: &Value) -> Result<()> {
    const REQUIRED: [&str; 9] = [
        "scope",
        "decision",
        "grader_runs",
        "missed",
        "rejected",
        "covered",
        "tasks_sha256",
        "grader_sha256",
        "controls_sha256",
    ];
    let object = report
        .as_object()
        .filter(|object| {
            object.get("scope").and_then(Value::as_str) == Some(SCOPE)
                && REQUIRED.iter().all(|field| object.contains_key(*field))
                && object
                    .keys()
                    .all(|field| REQUIRED.contains(&field.as_str()) || field == "files")
        })
        .ok_or_else(|| value_error("not a grader control report"))?;
    if object
        .get("controls_sha256")
        .is_none_or(|value| !is_sha256(value))
        || object.get("grader_runs").and_then(Value::as_u64) == Some(0)
        || object.get("grader_runs").and_then(Value::as_u64).is_none()
        || !object.get("missed").is_some_and(Value::is_array)
        || !object.get("rejected").is_some_and(Value::is_array)
    {
        return Err(value_error("not a grader control report"));
    }
    for field in ["tasks_sha256", "grader_sha256"] {
        if object.get(field) != plan.get(field) {
            return Err(value_error(
                "grader controls used another task set or grader",
            ));
        }
    }
    let expected_covered = covered_tasks(plan)?;
    if object.get("covered") != Some(&expected_covered) {
        return Err(value_error(
            "grader controls do not cover the planned tasks and variants",
        ));
    }
    if object.get("decision").and_then(Value::as_str) != Some("sees_listed_faults")
        || !object
            .get("missed")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        || !object
            .get("rejected")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
    {
        let mut held: Vec<String> = Vec::new();
        for field in ["missed", "rejected"] {
            for entry in object
                .get(field)
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice)
            {
                if held.len() < 3 {
                    held.push(entry.to_string());
                }
            }
        }
        return Err(value_error(format!(
            "grader controls hold: {}",
            held.join(", ")
        )));
    }
    if let Some(files) = object.get("files") {
        let files = files
            .as_object()
            .filter(|files| files.values().all(is_sha256))
            .ok_or_else(|| value_error("grader controls record malformed file digests"))?;
        let mut changed: Vec<String> = Vec::new();
        for (path, digest) in files {
            let (_, now) = file_digest(Path::new(path))?;
            if digest.as_str() != Some(now.as_str()) {
                changed.push(path.clone());
            }
        }
        if !changed.is_empty() {
            return Err(value_error(format!(
                "changed since the grader controls ran: {}",
                changed.join(", ")
            )));
        }
    }
    Ok(())
}

/// Parsed arguments of the grader-controls command.
struct GraderArgs {
    controls: PathBuf,
    plan: PathBuf,
    grader: String,
    helpers: Vec<PathBuf>,
    command: Vec<String>,
}

fn parse_grader_args(tokens: &[String]) -> Result<GraderArgs> {
    let mut controls: Option<String> = None;
    let mut plan: Option<String> = None;
    let mut grader: Option<String> = None;
    let mut helpers: Vec<PathBuf> = Vec::new();
    let mut command: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = &tokens[index];
        if token == "--" {
            command.extend(tokens[index + 1..].iter().cloned());
            break;
        }
        if let Some(rest) = token.strip_prefix("--") {
            let (name, inline) = match rest.split_once('=') {
                Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
                None => (rest.to_owned(), None),
            };
            if !matches!(name.as_str(), "plan" | "grader" | "helper") {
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
            if name == "helper" {
                helpers.push(PathBuf::from(value));
            } else {
                let slot = if name == "plan" {
                    &mut plan
                } else {
                    &mut grader
                };
                if slot.replace(value).is_some() {
                    return Err(value_error(format!("repeated option --{name}")));
                }
            }
        } else {
            if controls.is_some() {
                return Err(value_error("expected one controls file"));
            }
            controls = Some(token.clone());
            index += 1;
        }
    }
    if command.is_empty() {
        return Err(value_error("missing command after --"));
    }
    Ok(GraderArgs {
        controls: PathBuf::from(
            controls.ok_or_else(|| value_error("missing required controls file"))?,
        ),
        plan: PathBuf::from(plan.ok_or_else(|| value_error("missing required option --plan"))?),
        grader: grader.ok_or_else(|| value_error("missing required option --grader"))?,
        helpers,
        command,
    })
}

/// Refuse when any recorded file digest no longer matches its file.
fn verify_file_digests(files: &Map<String, Value>) -> Result<()> {
    for (path, digest) in files {
        let (_, now) = file_digest(Path::new(path))?;
        if digest.as_str() != Some(now.as_str()) {
            return Err(value_error("a grader file changed while the controls ran"));
        }
    }
    Ok(())
}

/// Run the grader-controls command and capture its output.
///
/// `controls.json --plan plan.json --grader FILE [--helper FILE]... -- CMD...`
/// prints one report and exits 0 when every bad answer failed and every good
/// one passed, 1 on hold, and 2 on refusal.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let parsed = parse_grader_args(args)?;
        let raw_plan = read_bounded(&parsed.plan, MAX_DOCUMENT_BYTES)?;
        let plan_text = std::str::from_utf8(&raw_plan)
            .map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
        let plan = parse_unique(plan_text)?;
        check_placebo_plan(&plan)?;
        let raw = read_bounded(&parsed.controls, MAX_DOCUMENT_BYTES)?;
        let controls_text = std::str::from_utf8(&raw)
            .map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
        let controls = parse_unique(controls_text)?;
        if !parsed.command.iter().any(|token| token == &parsed.grader) {
            return Err(value_error("the command does not run the grader file"));
        }
        let grader_path = Path::new(&parsed.grader);
        ensure_no_symlink_components(grader_path)?;
        let grader_bytes = read_bounded(grader_path, MAX_DOCUMENT_BYTES)?;
        let planned = plan
            .get("grader_sha256")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if sha256(&grader_bytes) != planned {
            return Err(value_error("grader is not the planned one"));
        }
        let mut paths = Vec::with_capacity(parsed.helpers.len() + 1);
        paths.push(grader_path.to_path_buf());
        paths.extend(parsed.helpers.iter().cloned());
        let files = file_digests(&paths)?;
        let mut report = run(&plan, &controls, &parsed.command)?;
        verify_file_digests(&files)?;
        if let Some(object) = report.as_object_mut() {
            object.insert("controls_sha256".to_owned(), Value::from(sha256(&raw)));
            if !parsed.helpers.is_empty() {
                object.insert("files".to_owned(), Value::Object(files));
            }
        }
        let hold = report.get("decision").and_then(Value::as_str) == Some("hold");
        Ok(LedgerOutcome {
            exit_code: i32::from(hold),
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

/// Run the grader-controls command, print its output, and return the code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grader_command_scrubs_secret_env_vars() -> Result<()> {
        let cmd = vec!["sh".to_owned(), "-c".to_owned(), "echo true".to_owned()];
        let env = [
            ("PATH", "/usr/bin:/bin"),
            ("OPENAI_API_KEY", "redacted-openai-fixture"),
            ("NOUS_API_KEY", "redacted-nous-fixture"),
            ("GH_TOKEN", "redacted-gh-fixture"),
            ("ANTHROPIC_API_KEY", "redacted-anthropic-fixture"),
        ];
        let program = grader_command_with_env(&cmd, "t0", "new", env)?;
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
        for secret in [
            "OPENAI_API_KEY",
            "NOUS_API_KEY",
            "GH_TOKEN",
            "ANTHROPIC_API_KEY",
        ] {
            assert!(
                !entries.iter().any(|(key, _)| key == secret),
                "{secret} must be stripped from grader command env"
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn grader_subprocess_cannot_read_scrubbed_secrets() -> Result<()> {
        let script = r#"if [ -z "${OPENAI_API_KEY:-}${NOUS_API_KEY:-}${GH_TOKEN:-}" ]; then echo true; else echo false; fi"#;
        let cmd = vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()];
        let env = [
            ("PATH", "/usr/local/bin:/usr/bin:/bin"),
            ("OPENAI_API_KEY", "redacted-openai-fixture"),
            ("NOUS_API_KEY", "redacted-nous-fixture"),
            ("GH_TOKEN", "redacted-gh-fixture"),
        ];
        let mut program = grader_command_with_env(&cmd, "t0", "new", env)?;
        let verdict = grade_process(
            spawn_with_transient_retry(&mut program)?,
            "t0",
            "new",
            "answer",
        )?;
        assert!(verdict);
        Ok(())
    }
}
