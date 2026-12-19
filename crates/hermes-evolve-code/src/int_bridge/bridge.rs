//! Differential execution helpers: CPython child runner, Lean runner, cases.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use hermes_evolve_core::PyRandom;
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use serde_json::Value;

use crate::fsutil::resolve_executable;
use crate::int_bridge::translate::Unit;
use crate::json::write_json_string_ascii;
use crate::process::{decode_utf8, run_command};
use crate::util::{split_python_lines, tail_chars};
use crate::{CodeError, Result};

/// Maximum bytes generated for a Lean difference program.
const MAX_GENERATED_BYTES: usize = 64 * 1024 * 1024;

/// Script executed by the isolated CPython child process.
const RUNNER: &str = r#"
# compile() inherits this flag: validated type names need not be sandbox builtins.
from __future__ import annotations
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
job = json.load(sys.stdin)
out = {}
for key, (src, name, consts) in job["fns"].items():
    g = {"__builtins__": {"min": min, "max": max, "abs": abs}}
    g.update(consts)
    exec(compile(src, "<bridge:" + key + ">", "exec"), g)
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
    let mut rng = PyRandom::from_seed_i64(seed);
    let mut cases = Vec::with_capacity(n);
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
    let all_int = params
        .iter()
        .all(|(_, ty)| AsRef::<str>::as_ref(ty) == "Int");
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
/// executed. The child uses `-I -S`, a minimal environment, an isolated
/// working directory, and a 60 second timeout.
pub fn run_cpython(
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> Result<BTreeMap<String, Vec<String>>> {
    let executable =
        resolve_executable("python3").unwrap_or_else(|| std::path::PathBuf::from("python3"));
    run_cpython_with(&executable, units, cases)
}

/// Run validated sources using an explicit interpreter path.
pub fn run_cpython_with(
    executable: &Path,
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> Result<BTreeMap<String, Vec<String>>> {
    let job = build_cpython_job(units, cases);
    let mut command = Command::new(executable);
    command
        .arg("-I")
        .arg("-S")
        .arg("-c")
        .arg(RUNNER)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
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

/// Build the JSON job document passed to the CPython child.
fn build_cpython_job(
    units: &[(String, Unit, BTreeMap<String, BigInt>)],
    cases: &[Vec<InputValue>],
) -> String {
    let mut output = String::from("{\"fns\":{");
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
    }
    output.push_str("]}");
    output
}

/// Execute translated units with `lean --run` on the same cases.
pub fn run_lean_exec(
    units: &[(String, Unit)],
    cases: &[Vec<InputValue>],
    lean: &Path,
    workdir: &Path,
) -> Result<BTreeMap<String, Vec<String>>> {
    let mut prints = Vec::new();
    for (key, unit) in units {
        let show = if unit.ret == "Int" {
            "Py.showI"
        } else {
            "Py.showB"
        };
        let function_name = unit.lean.split_whitespace().nth(1).unwrap_or("");
        for case in cases {
            let arguments = case
                .iter()
                .zip(unit.params.iter())
                .map(|(value, (_, ty))| lean_literal(value, ty))
                .collect::<Vec<_>>()
                .join(" ");
            prints.push(format!(
                "  IO.println s!\"{key}|{{{show} ({function_name} {arguments})}}\""
            ));
        }
    }
    let chunks: Vec<&[String]> = prints.chunks(40).collect();
    let mut parts = vec![super::PRELUDE.to_owned()];
    parts.extend(units.iter().map(|(_, unit)| unit.lean.clone()));
    for (index, chunk) in chunks.iter().enumerate() {
        parts.push(format!(
            "def chunk{index} : IO Unit := do\n{}",
            chunk.join("\n")
        ));
    }
    let main_body = (0..chunks.len())
        .map(|index| format!("  chunk{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    parts.push(format!("def main : IO Unit := do\n{main_body}"));
    let text = format!("{}\n", parts.join("\n\n"));
    if text.len() > MAX_GENERATED_BYTES {
        return Err(CodeError::Limit(format!(
            "generated Lean program exceeds {MAX_GENERATED_BYTES} bytes"
        )));
    }
    let diff = workdir.join("Diff.lean");
    std::fs::write(&diff, text.as_bytes())?;
    let mut command = Command::new(lean);
    command.arg("--run").arg(&diff).current_dir(workdir);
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
