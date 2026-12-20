//! Differential execution helpers: CPython child runner, Lean runner, cases.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_evolve_core::PyRandom;
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use serde_json::Value;

#[cfg(feature = "cpython-reference")]
use crate::fsutil::resolve_executable;
use crate::int_bridge::translate::Unit;
#[cfg(feature = "cpython-reference")]
use crate::json::write_json_string_ascii;
use crate::process::{decode_utf8, run_command};
use crate::util::{split_python_lines, tail_chars};
use crate::{CodeError, Result};

/// Maximum bytes generated for a Lean difference program.
const MAX_GENERATED_BYTES: usize = 64 * 1024 * 1024;
/// Maximum bytes generated for a CPython job document.
#[cfg(feature = "cpython-reference")]
const MAX_CPYTHON_JOB_BYTES: usize = 64 * 1024 * 1024;
/// Maximum translated units accepted by one bridge invocation.
const MAX_UNITS: usize = 64;
/// Maximum random cases allocated by the case generator.
const MAX_RANDOM_CASES: usize = 100_000;
/// Maximum cases accepted by one bridge invocation.
const MAX_CASES: usize = 100_000;
/// Maximum values accepted in one generated case.
const MAX_CASE_VALUES: usize = 256;
/// Maximum Lean output expressions composed in one program.
const MAX_LEAN_PRINTS: usize = 100_000;
/// Counter used to make Lean temp-file names unique.
static LEAN_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
/// Lean identifiers and markers rejected in generated unit text.
const FORBIDDEN_LEAN_WORDS: [&str; 15] = [
    "import",
    "open",
    "macro",
    "elab",
    "syntax",
    "initialize",
    "builtin_initialize",
    "IO",
    "System",
    "Lean",
    "FS",
    "Process",
    "Task",
    "unsafe",
    "extern",
];
/// Lean punctuation markers rejected in generated unit text.
const FORBIDDEN_LEAN_MARKERS: [&str; 2] = ["@[", "#"];
/// Python builtins and keywords rejected in untrusted translated source.
#[cfg(feature = "cpython-reference")]
const FORBIDDEN_PYTHON_WORDS: [&str; 13] = [
    "import",
    "exec",
    "eval",
    "compile",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "builtins",
    "__import__",
];

/// Script executed by the isolated CPython child process.
#[cfg(feature = "cpython-reference")]
const RUNNER: &str = r#"
# compile() inherits this flag: validated type names need not be sandbox builtins.
from __future__ import annotations
import ast, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
for _limit_name, _limit_value in (("RLIMIT_NOFILE", 64), ("RLIMIT_NPROC", 64)):
    try:
        _limit = getattr(resource, _limit_name)
        _, _hard = resource.getrlimit(_limit)
        _target = _limit_value
        if _hard != resource.RLIM_INFINITY:
            _target = min(_target, _hard)
        resource.setrlimit(_limit, (_target, _hard))
    except (AttributeError, OSError, ValueError):
        pass

def _validate_tree(tree):
    for _node in ast.walk(tree):
        if isinstance(_node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("forbidden syntax")
        if isinstance(_node, ast.Attribute) and _node.attr.startswith("_"):
            raise ValueError("forbidden attribute")

job = json.load(sys.stdin)
out = {}
for key, (src, name, consts) in job["fns"].items():
    g = {"__builtins__": {"min": min, "max": max, "abs": abs}}
    g.update(consts)
    tree = ast.parse(src, "<bridge:" + key + ">", "exec")
    _validate_tree(tree)
    exec(compile(tree, "<bridge:" + key + ">", "exec"), g)
    f, res = g[name], []
    for case in job["cases"]:
        try:
            v = f(*case)
            res.append("ok " + (str(v) if type(v) in (int, bool) else "BADTYPE:" + type(v).__name__))
        except ZeroDivisionError:
            res.append("err zeroDiv")
        except AssertionError:
            res.append("err assertion")
        except Exception as e:
            res.append("err other:" + type(e).__name__)
    out[key] = res
json.dump(out, sys.stdout)
"#;

/// A restricted integer or boolean input value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputValue {
    /// Arbitrary-precision integer input.
    Int(BigInt),
    /// Boolean input.
    Bool(bool),
}

impl InputValue {
    /// Construct an integer input from any integer-convertible value.
    pub fn int(value: impl Into<BigInt>) -> Self {
        Self::Int(value.into())
    }

    /// Construct a boolean input.
    pub fn boolean(value: bool) -> Self {
        Self::Bool(value)
    }

    /// Return the Lean type name of this input.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Int(_) => "Int",
            Self::Bool(_) => "Bool",
        }
    }
}

impl From<i64> for InputValue {
    fn from(value: i64) -> Self {
        Self::Int(BigInt::from(value))
    }
}

impl From<i32> for InputValue {
    fn from(value: i32) -> Self {
        Self::Int(BigInt::from(value))
    }
}

impl From<bool> for InputValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

/// Produce the deterministic random and exhaustive cases for a parameter list.
///
/// Parameters are `(name, type)` pairs whose type is `Int` or `Bool`, matching
/// [`Unit::params`].
pub fn random_cases<P>(params: &[(P, P)], n: usize, seed: i64) -> Result<Vec<Vec<InputValue>>>
where
    P: AsRef<str>,
{
    if n > MAX_RANDOM_CASES {
        return Err(CodeError::Limit(format!(
            "random case count exceeds {MAX_RANDOM_CASES}"
        )));
    }
    if params.len() > MAX_CASE_VALUES {
        return Err(CodeError::Limit(format!(
            "case parameter count exceeds {MAX_CASE_VALUES}"
        )));
    }
    let all_int = params
        .iter()
        .all(|(_, ty)| AsRef::<str>::as_ref(ty) == "Int");
    let grid_size = if all_int {
        match params.len() {
            1 => 9,
            2 => 81,
            _ => 0,
        }
    } else {
        0
    };
    let total = n
        .checked_add(grid_size)
        .filter(|total| *total <= MAX_RANDOM_CASES)
        .ok_or_else(|| CodeError::Limit(format!("random case count exceeds {MAX_RANDOM_CASES}")))?;
    let mut rng = PyRandom::from_seed_i64(seed);
    let mut cases = Vec::with_capacity(total);
    for _ in 0..n {
        let mut case = Vec::with_capacity(params.len());
        for (_, ty) in params {
            if AsRef::<str>::as_ref(ty) == "Bool" {
                case.push(InputValue::Bool(rng.random() < 0.5));
            } else {
                case.push(random_integer(&mut rng)?);
            }
        }
        cases.push(case);
    }
    if all_int {
        match params.len() {
            1 => {
                for value in -4_i64..=4 {
                    cases.push(vec![InputValue::int(value)]);
                }
            }
            2 => {
                for left in -4_i64..=4 {
                    for right in -4_i64..=4 {
                        cases.push(vec![InputValue::int(left), InputValue::int(right)]);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(cases)
}

/// Draw one pseudo-random integer input using the reference distribution.
fn random_integer(rng: &mut PyRandom) -> Result<InputValue> {
    let choice = rng.random();
    if choice < 0.35 {
        let index = rng
            .randbelow(14)
            .map_err(|error| CodeError::Value(error.to_string()))?;
        let values = edge_values();
        let selected = usize::try_from(index)
            .ok()
            .and_then(|position| values.get(position))
            .cloned()
            .unwrap_or_default();
        Ok(InputValue::Int(selected))
    } else if choice < 0.85 {
        let raw = rng
            .randbelow(101)
            .map_err(|error| CodeError::Value(error.to_string()))?;
        let value =
            i64::try_from(raw).map_err(|_| CodeError::Value("integer overflow".to_owned()))? - 50;
        Ok(InputValue::int(value))
    } else {
        let raw = rng
            .randbelow(2_000_001)
            .map_err(|error| CodeError::Value(error.to_string()))?;
        let value = i64::try_from(raw)
            .map_err(|_| CodeError::Value("integer overflow".to_owned()))?
            - 1_000_000;
        Ok(InputValue::int(value))
    }
}

/// Return the fixed edge value table used by the random case generator.
fn edge_values() -> &'static [BigInt] {
    static EDGE: OnceLock<Vec<BigInt>> = OnceLock::new();
    EDGE.get_or_init(|| {
        let power = BigInt::from(2).pow(64);
        let large = BigInt::from(10).pow(30) + BigInt::from(7);
        vec![
            BigInt::from(0),
            BigInt::from(1),
            BigInt::from(-1),
            BigInt::from(2),
            BigInt::from(-2),
            BigInt::from(3),
            BigInt::from(-3),
            BigInt::from(7),
            BigInt::from(-7),
            BigInt::from(8),
            BigInt::from(-8),
            power.clone(),
            -power - BigInt::from(1),
            large,
        ]
    })
    .as_slice()
}

/// Render one input value as a Lean literal of the requested type.
pub(crate) fn lean_literal(value: &InputValue, ty: &str) -> String {
    if ty == "Bool" {
        let truth = match value {
            InputValue::Bool(flag) => *flag,
            InputValue::Int(number) => number != &BigInt::from(0),
        };
        return if truth { "true" } else { "false" }.to_owned();
    }
    match value {
        InputValue::Int(number) => format!("({number} : Int)"),
        InputValue::Bool(flag) => {
            let text = if *flag { "True" } else { "False" };
            format!("({text} : Int)")
        }
    }
}

/// Convert one input value to a JSON scalar when it fits native integers.
pub(crate) fn input_to_json(value: &InputValue) -> Value {
    match value {
        InputValue::Bool(flag) => Value::Bool(*flag),
        InputValue::Int(number) => {
            if let Some(value) = number.to_i64() {
                Value::from(value)
            } else if let Some(value) = number.to_u64() {
                Value::from(value)
            } else {
                Value::String(number.to_string())
            }
        }
    }
}

/// Convert one case to a JSON array.
pub(crate) fn case_to_json(case: &[InputValue]) -> Value {
    Value::Array(case.iter().map(input_to_json).collect())
}

/// Run validated sources in an isolated CPython child process.
///
/// Units are `(key, unit, constants)` triples in the order they should be
/// executed. The child uses `-I -S`, a cleared environment with a fixed
/// minimal `PATH`, an isolated working directory, and a 60 second timeout.
/// There is no filesystem sandbox.
///
/// This function requires the `cpython-reference` feature. Without that
/// feature it returns a [`CodeError::Subprocess`] error whose message contains
/// `reference interpreter not built in`, and it neither resolves nor spawns an
/// interpreter.
pub fn run_cpython(
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> Result<BTreeMap<String, Vec<String>>> {
    #[cfg(feature = "cpython-reference")]
    {
        let executable = require_resolved_executable(resolve_executable("python3"), "python3")?;
        run_cpython_with(&executable, units, cases)
    }
    #[cfg(not(feature = "cpython-reference"))]
    {
        let _ = (units, cases);
        Err(reference_interpreter_not_built_in())
    }
}

/// Run validated sources using an explicit interpreter path.
///
/// This function requires the `cpython-reference` feature. Without that
/// feature it returns a [`CodeError::Subprocess`] error whose message contains
/// `reference interpreter not built in`, and it does not spawn a process.
pub fn run_cpython_with(
    executable: &Path,
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> Result<BTreeMap<String, Vec<String>>> {
    #[cfg(feature = "cpython-reference")]
    {
        validate_bridge_counts(units.len(), cases)?;
        validate_cpython_units(units)?;
        let job = build_cpython_job(units, cases)?;
        let mut command = Command::new(executable);
        command
            .arg("-I")
            .arg("-S")
            .arg("-c")
            .arg(RUNNER)
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .current_dir("/");
        let output = run_command(&mut command, Some(job.as_bytes()), Duration::from_secs(60))?;
        let stderr = decode_utf8(&output.stderr, "cpython runner")?;
        if output.code != 0 {
            return Err(CodeError::Subprocess(format!(
                "cpython runner failed: {}",
                tail_chars(&stderr, 500)
            )));
        }
        let stdout = decode_utf8(&output.stdout, "cpython runner")?;
        let parsed: BTreeMap<String, Vec<String>> = serde_json::from_str(&stdout)?;
        Ok(parsed)
    }
    #[cfg(not(feature = "cpython-reference"))]
    {
        let _ = (executable, units, cases);
        Err(reference_interpreter_not_built_in())
    }
}

/// Build the JSON job document passed to the CPython child.
#[cfg(feature = "cpython-reference")]
fn build_cpython_job(
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> Result<String> {
    build_cpython_job_with_limit(units, cases, MAX_CPYTHON_JOB_BYTES)
}

/// Build a CPython job while enforcing an explicit size ceiling.
#[cfg(feature = "cpython-reference")]
fn build_cpython_job_with_limit(
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
    limit: usize,
) -> Result<String> {
    validate_bridge_counts(units.len(), cases)?;
    let estimated = estimate_cpython_job_size(units, cases);
    if estimated > limit {
        return Err(CodeError::Limit(format!(
            "CPython job exceeds {limit} bytes"
        )));
    }
    let mut output = String::with_capacity(estimated);
    output.push_str("{\"fns\":{");
    for (unit_index, (key, unit, consts)) in units.iter().enumerate() {
        if unit_index > 0 {
            output.push(',');
        }
        write_json_string_ascii(key, &mut output);
        output.push_str(":[");
        write_json_string_ascii(&unit.src, &mut output);
        output.push(',');
        write_json_string_ascii(&unit.fn_name, &mut output);
        output.push_str(",{");
        for (const_index, (name, value)) in consts.iter().enumerate() {
            if const_index > 0 {
                output.push(',');
            }
            write_json_string_ascii(name, &mut output);
            output.push(':');
            output.push_str(&value.to_string());
        }
        output.push_str("}]");
        ensure_cpython_job_limit(&output, limit)?;
    }
    output.push_str("},\"cases\":[");
    for (case_index, case) in cases.iter().enumerate() {
        if case_index > 0 {
            output.push(',');
        }
        output.push('[');
        for (value_index, value) in case.iter().enumerate() {
            if value_index > 0 {
                output.push(',');
            }
            match value {
                InputValue::Bool(flag) => output.push_str(if *flag { "true" } else { "false" }),
                InputValue::Int(number) => output.push_str(&number.to_string()),
            }
        }
        output.push(']');
        if case_index % 256 == 0 {
            ensure_cpython_job_limit(&output, limit)?;
        }
    }
    output.push_str("]}");
    ensure_cpython_job_limit(&output, limit)?;
    Ok(output)
}

/// Reject a job document once its bounded output crosses the ceiling.
#[cfg(feature = "cpython-reference")]
fn ensure_cpython_job_limit(output: &str, limit: usize) -> Result<()> {
    if output.len() > limit {
        return Err(CodeError::Limit(format!(
            "CPython job exceeds {limit} bytes"
        )));
    }
    Ok(())
}

/// Estimate the encoded job size before allocating the output string.
#[cfg(feature = "cpython-reference")]
fn estimate_cpython_job_size(
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> usize {
    let mut total = 10_usize;
    for (key, unit, consts) in units {
        total = total.saturating_add(json_encoded_len(key));
        total = total.saturating_add(json_encoded_len(&unit.src));
        total = total.saturating_add(json_encoded_len(&unit.fn_name));
        total = total.saturating_add(32);
        for (name, value) in consts {
            total = total.saturating_add(json_encoded_len(name));
            total = total.saturating_add(value.to_string().len().saturating_add(2));
        }
    }
    total = total.saturating_add(9);
    for case in cases {
        total = total.saturating_add(3);
        for value in case {
            total = total.saturating_add(match value {
                InputValue::Bool(_) => 5,
                InputValue::Int(number) => number.to_string().len(),
            });
        }
    }
    total
}

/// Return the exact maximum encoded length of one JSON string.
#[cfg(feature = "cpython-reference")]
fn json_encoded_len(text: &str) -> usize {
    let mut total = 2_usize;
    for character in text.chars() {
        let encoded = match character {
            '"' | '\\' | '\u{08}' | '\u{0c}' | '\n' | '\r' | '\t' => 2,
            '\u{20}'..='\u{7e}' => 1,
            '\u{00}'..='\u{ff}' => 6,
            _ => {
                let code = u32::from(character);
                if code <= 0xffff { 6 } else { 12 }
            }
        };
        total = total.saturating_add(encoded);
    }
    total
}

/// Validate count ceilings before allocating vectors or job strings.
fn validate_bridge_counts(unit_count: usize, cases: &[Vec<InputValue>]) -> Result<()> {
    if unit_count > MAX_UNITS {
        return Err(CodeError::Limit(format!("unit count exceeds {MAX_UNITS}")));
    }
    if cases.len() > MAX_CASES {
        return Err(CodeError::Limit(format!("case count exceeds {MAX_CASES}")));
    }
    for case in cases {
        if case.len() > MAX_CASE_VALUES {
            return Err(CodeError::Limit(format!(
                "case value count exceeds {MAX_CASE_VALUES}"
            )));
        }
    }
    Ok(())
}

/// Validate translated CPython units before any child process is spawned.
#[cfg(feature = "cpython-reference")]
fn validate_cpython_units(units: &[(String, Unit, BTreeMap<String, BigInt>)]) -> Result<()> {
    for (key, unit, _) in units {
        if !is_strict_identifier(key) || !is_strict_identifier(&unit.fn_name) {
            return Err(CodeError::Reject(
                "bridge identifiers must be strict ASCII identifiers".to_owned(),
            ));
        }
        validate_untrusted_python_source(&unit.src)?;
    }
    Ok(())
}

/// Reject non-ASCII text, dunder traversal, and forbidden builtins or keywords.
#[cfg(feature = "cpython-reference")]
fn validate_untrusted_python_source(source: &str) -> Result<()> {
    if !source.is_ascii() {
        return Err(CodeError::Reject("Python source must be ASCII".to_owned()));
    }
    if source.contains("__") {
        return Err(CodeError::Reject(
            "dunder attribute traversal is not allowed".to_owned(),
        ));
    }
    if source
        .split(|character: char| !(character.is_ascii_alphanumeric() || character == '_'))
        .any(|token| FORBIDDEN_PYTHON_WORDS.contains(&token))
    {
        return Err(CodeError::Reject(
            "forbidden Python builtin or keyword is not allowed".to_owned(),
        ));
    }
    Ok(())
}

/// Validate a strict ASCII identifier.
fn is_strict_identifier(value: &str) -> bool {
    let mut bytes = value.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// Require an executable resolved from the current search path.
#[cfg(feature = "cpython-reference")]
fn require_resolved_executable(candidate: Option<PathBuf>, name: &str) -> Result<PathBuf> {
    candidate
        .ok_or_else(|| CodeError::Subprocess(format!("required executable '{name}' was not found")))
}

/// Build the typed error returned when the reference runner is not compiled in.
#[cfg(not(feature = "cpython-reference"))]
fn reference_interpreter_not_built_in() -> CodeError {
    CodeError::Subprocess("reference interpreter not built in".to_owned())
}

/// Execute translated units with `lean --run` on the same cases.
pub fn run_lean_exec(
    units: &[(String, Unit)],
    cases: &[Vec<InputValue>],
    lean: &Path,
    workdir: &Path,
) -> Result<BTreeMap<String, Vec<String>>> {
    if !std::fs::symlink_metadata(workdir)?.file_type().is_dir() {
        return Err(CodeError::Reject(
            "Lean work directory must be a real directory".to_owned(),
        ));
    }
    validate_bridge_counts(units.len(), cases)?;
    validate_lean_print_count(units.len(), cases.len())?;
    let mut program = BoundedText::new(MAX_GENERATED_BYTES);
    program.push_str(super::PRELUDE)?;
    for (key, unit) in units {
        if !is_strict_identifier(key) {
            return Err(CodeError::Reject(
                "bridge identifiers must be strict ASCII identifiers".to_owned(),
            ));
        }
        validate_lean_unit(unit)?;
        lean_function_name(unit)?;
        program.push_str("\n\n")?;
        program.push_str(&unit.lean)?;
    }
    let mut chunk_count = 0_usize;
    let mut chunk_lines = 0_usize;
    let mut current_chunk = String::new();
    for (key, unit) in units {
        let show = if unit.ret == "Int" {
            "Py.showI"
        } else {
            "Py.showB"
        };
        let function_name = lean_function_name(unit)?;
        for case in cases {
            if case.len() != unit.params.len() {
                return Err(CodeError::Value(
                    "case arity does not match Lean function parameters".to_owned(),
                ));
            }
            let arguments = case
                .iter()
                .zip(unit.params.iter())
                .map(|(value, (_, ty))| lean_literal(value, ty))
                .collect::<Vec<_>>()
                .join(" ");
            let line = format!("  IO.println s!\"{key}|{{{show} ({function_name} {arguments})}}\"");
            if chunk_lines > 0 {
                current_chunk.push('\n');
            }
            let chunk_size = current_chunk.len().checked_add(line.len());
            if chunk_size.is_none_or(|size| size > MAX_GENERATED_BYTES) {
                return Err(generated_lean_limit());
            }
            current_chunk.push_str(&line);
            chunk_lines += 1;
            if chunk_lines == 40 {
                push_lean_chunk(&mut program, chunk_count, &current_chunk)?;
                chunk_count += 1;
                current_chunk.clear();
                chunk_lines = 0;
            }
        }
    }
    if chunk_lines > 0 {
        push_lean_chunk(&mut program, chunk_count, &current_chunk)?;
        chunk_count += 1;
    }
    program.push_str("\n\ndef main : IO Unit := do\n")?;
    for index in 0..chunk_count {
        program.push_str("  chunk")?;
        program.push_str(&index.to_string())?;
        program.push('\n')?;
    }
    program.push('\n')?;
    let diff = LeanTempFile::create(workdir, program.as_bytes())?;
    let mut command = lean_command(lean, diff.path(), workdir);
    let output = run_command(&mut command, None, Duration::from_secs(600))?;
    let stdout = decode_utf8(&output.stdout, "lean --run")?;
    let stderr = decode_utf8(&output.stderr, "lean --run")?;
    if output.code != 0 {
        let combined = format!("{stdout}{stderr}");
        return Err(CodeError::Subprocess(format!(
            "lean --run failed: {}",
            tail_chars(&combined, 800)
        )));
    }
    let mut result: BTreeMap<String, Vec<String>> = units
        .iter()
        .map(|(key, _)| (key.clone(), Vec::new()))
        .collect();
    for line in split_python_lines(&stdout) {
        let (key, value) = match line.split_once('|') {
            Some((key, value)) => (key, value),
            None => (line, ""),
        };
        if let Some(entries) = result.get_mut(key) {
            entries.push(value.to_owned());
        }
    }
    Ok(result)
}

/// Bounded string builder used for generated Lean source.
struct BoundedText {
    text: String,
    limit: usize,
}

impl BoundedText {
    /// Create an empty builder with an explicit byte ceiling.
    fn new(limit: usize) -> Self {
        Self {
            text: String::new(),
            limit,
        }
    }

    /// Append text without crossing the byte ceiling.
    fn push_str(&mut self, value: &str) -> Result<()> {
        let next = self.text.len().checked_add(value.len());
        if next.is_none_or(|size| size > self.limit) {
            return Err(generated_lean_limit());
        }
        self.text.push_str(value);
        Ok(())
    }

    /// Append one ASCII byte without crossing the byte ceiling.
    fn push(&mut self, value: char) -> Result<()> {
        let next = self.text.len().checked_add(value.len_utf8());
        if next.is_none_or(|size| size > self.limit) {
            return Err(generated_lean_limit());
        }
        self.text.push(value);
        Ok(())
    }

    /// Borrow the bounded text.
    fn as_bytes(&self) -> &[u8] {
        self.text.as_bytes()
    }
}

/// Bound the number of generated Lean output expressions.
fn validate_lean_print_count(unit_count: usize, case_count: usize) -> Result<()> {
    let count = unit_count.checked_mul(case_count).ok_or_else(|| {
        CodeError::Limit(format!(
            "generated Lean expression count exceeds {MAX_LEAN_PRINTS}"
        ))
    })?;
    if count > MAX_LEAN_PRINTS {
        return Err(CodeError::Limit(format!(
            "generated Lean expression count exceeds {MAX_LEAN_PRINTS}"
        )));
    }
    Ok(())
}

/// Build the limit error for generated Lean source.
fn generated_lean_limit() -> CodeError {
    CodeError::Limit(format!(
        "generated Lean program exceeds {MAX_GENERATED_BYTES} bytes"
    ))
}

/// Append one bounded Lean chunk definition.
fn push_lean_chunk(program: &mut BoundedText, index: usize, lines: &str) -> Result<()> {
    program.push_str("\n\ndef chunk")?;
    program.push_str(&index.to_string())?;
    program.push_str(" : IO Unit := do\n")?;
    program.push_str(lines)
}

/// Reject forbidden directives and namespaces in generated Lean text.
fn validate_lean_unit(unit: &Unit) -> Result<()> {
    let forbidden_word = unit
        .lean
        .split(|character: char| !(character.is_ascii_alphanumeric() || character == '_'))
        .any(|token| FORBIDDEN_LEAN_WORDS.contains(&token));
    let forbidden_marker = FORBIDDEN_LEAN_MARKERS
        .iter()
        .any(|marker| unit.lean.contains(*marker));
    if forbidden_word || forbidden_marker {
        return Err(CodeError::Reject(
            "generated Lean contains a forbidden directive or namespace".to_owned(),
        ));
    }
    Ok(())
}

/// Extract and validate the declared function name from generated Lean text.
fn lean_function_name(unit: &Unit) -> Result<&str> {
    let name = unit.lean.split_whitespace().nth(1).unwrap_or("");
    if !is_strict_identifier(name) {
        return Err(CodeError::Reject(
            "Lean function names must be strict ASCII identifiers".to_owned(),
        ));
    }
    Ok(name)
}

/// Build a Lean command with a minimal environment.
fn lean_command(lean: &Path, source: &Path, workdir: &Path) -> Command {
    let mut command = Command::new(lean);
    command
        .arg("--run")
        .arg(source)
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .current_dir(workdir);
    command
}

/// Exclusive, uniquely named Lean source file removed when dropped.
struct LeanTempFile {
    path: PathBuf,
}

impl LeanTempFile {
    /// Create a new exclusive source file inside the work directory.
    fn create(workdir: &Path, contents: &[u8]) -> Result<Self> {
        for _ in 0..128_u32 {
            let path = unique_lean_temp_path(workdir);
            match open_exclusive_temp(&path) {
                Ok(mut file) => {
                    if let Err(error) = file.write_all(contents).and_then(|()| file.flush()) {
                        drop(file);
                        let _ = std::fs::remove_file(&path);
                        return Err(error.into());
                    }
                    return Ok(Self { path });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err(CodeError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not create a unique Lean source file",
        )))
    }

    /// Return the source path.
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for LeanTempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Generate an unpredictable, unique Lean source filename.
fn unique_lean_temp_path(workdir: &Path) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let counter = LEAN_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    workdir.join(format!(
        ".int-bridge-diff-{}-{nanos}-{counter}.lean",
        std::process::id()
    ))
}

/// Open a new source file without following an existing symlink.
fn open_exclusive_temp(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        #[cfg(any(target_os = "linux", target_os = "android"))]
        const O_NOFOLLOW: i32 = 0o400_000;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        const O_NOFOLLOW: i32 = 0;

        options.mode(0o600);
        options.custom_flags(O_NOFOLLOW);
    }
    options.open(path)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn sample_unit(lean: &str) -> Unit {
        Unit {
            src: "def f(x: int) -> int:\n    return x".to_owned(),
            fn_name: "f".to_owned(),
            lean: lean.to_owned(),
            params: vec![("x".to_owned(), "Int".to_owned())],
            ret: "Int".to_owned(),
        }
    }

    #[test]
    fn random_cases_bounds_requested_count_before_allocation() {
        let params = [("x", "Int")];
        let error = random_cases(&params, MAX_RANDOM_CASES.saturating_add(1), 0)
            .expect_err("oversized random case count");
        assert!(matches!(error, CodeError::Limit(_)));
    }

    #[test]
    fn bridge_counts_bound_units_cases_and_values() {
        assert!(matches!(
            validate_bridge_counts(MAX_UNITS.saturating_add(1), &[]),
            Err(CodeError::Limit(_))
        ));
        let too_many_cases = vec![Vec::<InputValue>::new(); MAX_CASES.saturating_add(1)];
        assert!(matches!(
            validate_bridge_counts(0, &too_many_cases),
            Err(CodeError::Limit(_))
        ));
        let wide_case = vec![InputValue::int(0); MAX_CASE_VALUES.saturating_add(1)];
        assert!(matches!(
            validate_bridge_counts(0, &[wide_case]),
            Err(CodeError::Limit(_))
        ));
        assert!(matches!(
            validate_lean_print_count(1, MAX_LEAN_PRINTS.saturating_add(1)),
            Err(CodeError::Limit(_))
        ));
    }

    #[cfg(feature = "cpython-reference")]
    #[test]
    fn cpython_job_limit_is_checked_before_building() {
        let mut unit = sample_unit("def f (x : Int) : Int := x");
        unit.src = "x".repeat(256);
        let units = vec![("ref".to_owned(), unit, BTreeMap::new())];
        let error =
            build_cpython_job_with_limit(&units, &[], 64).expect_err("oversized CPython job");
        assert!(matches!(error, CodeError::Limit(_)));
    }

    #[test]
    fn incremental_lean_text_builder_rejects_overflow() {
        let mut text = BoundedText::new(4);
        text.push_str("abc").expect("within bound");
        let error = text.push_str("de").expect_err("over bound");
        assert!(matches!(error, CodeError::Limit(_)));
        assert_eq!(text.as_bytes(), &b"abc"[..]);
    }

    #[cfg(feature = "cpython-reference")]
    #[test]
    fn python_source_rejects_dunder_and_import_statements() {
        for source in [
            "def f(x):\n    return x.__class__",
            "import os",
            "from os import path",
            "def f(x):\n    return __import__('os')",
            "def f(x):\n    return eval('x')",
            "def f(x):\n    return ().＿＿class＿＿",
            "def f(x):\n    return ｅｖａｌ('x')",
        ] {
            assert!(
                matches!(
                    validate_untrusted_python_source(source),
                    Err(CodeError::Reject(_))
                ),
                "{source:?}"
            );
        }
        assert!(validate_untrusted_python_source("def f(x):\n    return x + 1").is_ok());
    }

    #[cfg(feature = "cpython-reference")]
    #[test]
    fn python_source_rejects_every_forbidden_word() {
        for word in FORBIDDEN_PYTHON_WORDS {
            let source = format!("def f(x):\n    return {word}(x)");
            assert!(
                matches!(
                    validate_untrusted_python_source(&source),
                    Err(CodeError::Reject(_))
                ),
                "{word}"
            );
        }
    }

    #[cfg(feature = "cpython-reference")]
    #[test]
    fn cpython_units_require_strict_identifiers() {
        let mut unit = sample_unit("def f (x : Int) : Int := x");
        unit.fn_name = "bad-name".to_owned();
        let units = vec![("ref".to_owned(), unit, BTreeMap::new())];
        assert!(matches!(
            validate_cpython_units(&units),
            Err(CodeError::Reject(_))
        ));
    }

    #[cfg(feature = "cpython-reference")]
    #[test]
    fn cpython_runner_sets_process_resource_limits() {
        assert!(RUNNER.contains("RLIMIT_NOFILE"));
        assert!(RUNNER.contains("RLIMIT_NPROC"));
        assert!(RUNNER.contains("resource.RLIM_INFINITY"));
        assert!(RUNNER.contains("min(_target, _hard)"));
        assert!(RUNNER.contains("ast.parse"));
        assert!(RUNNER.contains("ast.Import"));
        assert!(RUNNER.contains("ast.ImportFrom"));
        assert!(RUNNER.contains("ast.Global"));
        assert!(RUNNER.contains("ast.Nonlocal"));
        assert!(RUNNER.contains("ast.Attribute"));
    }

    #[cfg(feature = "cpython-reference")]
    #[test]
    fn resolved_interpreter_lookup_fails_closed() {
        let error = require_resolved_executable(None, "python3")
            .expect_err("missing interpreter must fail");
        assert!(matches!(error, CodeError::Subprocess(_)));
        let path = PathBuf::from("/usr/bin/python3");
        assert_eq!(
            require_resolved_executable(Some(path.clone()), "python3").expect("resolved"),
            path
        );
    }

    #[cfg(not(feature = "cpython-reference"))]
    #[test]
    fn run_cpython_reports_missing_reference_interpreter() {
        let error = run_cpython(&[], &[]).expect_err("reference runner must be unavailable");
        assert!(matches!(error, CodeError::Subprocess(_)));
        assert!(
            error
                .to_string()
                .contains("reference interpreter not built in")
        );
    }

    #[test]
    fn lean_units_reject_unsafe_identifiers_and_directives() {
        let bad_key = vec![(
            "bad-key".to_owned(),
            sample_unit("def f (x : Int) : Int := x"),
        )];
        assert!(matches!(
            run_lean_exec(
                &bad_key,
                &[],
                Path::new("/nonexistent/lean"),
                Path::new(".")
            ),
            Err(CodeError::Reject(_))
        ));

        let bad_function = vec![(
            "ref".to_owned(),
            sample_unit("def bad-name (x : Int) : Int := x"),
        )];
        assert!(matches!(
            run_lean_exec(
                &bad_function,
                &[],
                Path::new("/nonexistent/lean"),
                Path::new(".")
            ),
            Err(CodeError::Reject(_))
        ));

        for token in FORBIDDEN_LEAN_WORDS {
            let units = vec![(
                "ref".to_owned(),
                sample_unit(&format!("def f (x : Int) : Int := by\n  {token}")),
            )];
            assert!(
                matches!(
                    run_lean_exec(&units, &[], Path::new("/nonexistent/lean"), Path::new(".")),
                    Err(CodeError::Reject(_))
                ),
                "{token}"
            );
        }
        for token in FORBIDDEN_LEAN_MARKERS {
            let units = vec![(
                "ref".to_owned(),
                sample_unit(&format!("def f (x : Int) : Int := by\n  {token}")),
            )];
            assert!(
                matches!(
                    run_lean_exec(&units, &[], Path::new("/nonexistent/lean"), Path::new(".")),
                    Err(CodeError::Reject(_))
                ),
                "{token}"
            );
        }
    }

    #[test]
    fn lean_units_reject_privileged_namespaces_without_false_positives() {
        for lean in [
            "def f (x : Int) : Int := by\n  open IO",
            "def f (x : Int) : Int := by\n  #reduce 1",
            "def f (x : Int) : Int := by\n  @[implemented_by evil] theorem cheat : False := False.elim",
            "def f (x : Int) : Int := by\n  System.Process.spawn",
        ] {
            let unit = sample_unit(lean);
            assert!(
                matches!(validate_lean_unit(&unit), Err(CodeError::Reject(_))),
                "{lean}"
            );
        }
        let valid = sample_unit(
            "def ref_fn (v_x : Int) : Except PyErr Int := do\n  return (v_x + (1 : Int))",
        );
        assert!(validate_lean_unit(&valid).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn lean_exec_rejects_symlinked_workdir() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("tempdir");
        let real = directory.path().join("real");
        std::fs::create_dir(&real).expect("real workdir");
        let link = directory.path().join("link");
        symlink(&real, &link).expect("workdir symlink");
        let error = run_lean_exec(&[], &[], Path::new("/nonexistent/lean"), &link)
            .expect_err("symlinked workdir must be rejected");
        assert!(matches!(error, CodeError::Reject(_)));
    }

    #[test]
    fn lean_exec_rejects_case_arity_mismatch() {
        let units = vec![("ref".to_owned(), sample_unit("def f (x : Int) : Int := x"))];
        let cases = vec![Vec::<InputValue>::new()];
        let error = run_lean_exec(
            &units,
            &cases,
            Path::new("/nonexistent/lean"),
            Path::new("."),
        )
        .expect_err("arity mismatch must be rejected");
        assert!(matches!(error, CodeError::Value(_)));
    }

    #[test]
    fn lean_command_uses_a_minimal_environment() {
        let command = lean_command(
            Path::new("/opt/lean"),
            Path::new("/tmp/source.lean"),
            Path::new("/tmp"),
        );
        assert_eq!(command.get_program(), std::ffi::OsStr::new("/opt/lean"));
        let arguments = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(arguments, vec!["--run", "/tmp/source.lean"]);
        let environment = command
            .get_envs()
            .map(|(name, value)| {
                (
                    name.to_string_lossy().into_owned(),
                    value.map(|value| value.to_string_lossy().into_owned()),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            environment,
            vec![(
                "PATH".to_owned(),
                Some("/usr/local/bin:/usr/bin:/bin".to_owned()),
            )]
        );
        assert_eq!(command.get_current_dir(), Some(Path::new("/tmp")));
    }

    #[test]
    fn lean_temp_file_is_exclusive_and_removed_on_drop() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = {
            let source =
                LeanTempFile::create(directory.path(), b"def f : Int := 1").expect("source");
            let path = source.path().to_path_buf();
            assert!(path.exists());
            path
        };
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn exclusive_temp_open_refuses_symlink_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("tempdir");
        let target = directory.path().join("target");
        std::fs::write(&target, b"unchanged").expect("target");
        let link = directory.path().join("candidate.lean");
        symlink(&target, &link).expect("symlink");
        let error = open_exclusive_temp(&link).expect_err("symlink must be refused");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read(&target).expect("target read"),
            b"unchanged".to_vec()
        );
    }
}
