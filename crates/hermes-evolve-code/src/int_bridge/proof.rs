//! Proof-side bridge helpers: prelude, challenges, audits, and verdicts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use hermes_evolve_core::digest::{sha256_hex, sha256_str};
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::fsutil::{
    MAX_SOURCE_BYTES, ScratchFile, TempDir, absolute_path, read_text, resolve_executable,
};
use crate::int_bridge::bridge::{
    InputValue, case_to_json, lean_literal, random_cases, run_cpython, run_lean_exec,
};
use crate::int_bridge::translate::{Unit, translate};
use crate::process::{decode_utf8, run_command};
use crate::util::{python_repr_str, split_python_lines, tail_chars};
use crate::{CodeError, Result};

/// Bridge protocol version string embedded in challenge headers.
pub const VERSION: &str = "int_bridge/1";

/// Axioms permitted in a closed kernel proof.
pub const STANDARD_AXIOMS: [&str; 3] = ["Classical.choice", "Quot.sound", "propext"];

/// Largest literal exponent accepted in `**` expressions.
pub const MAX_POW: u32 = 64;

/// Fallback Lean executable path used when no executable is found.
pub const DEFAULT_LEAN_PATH: &str = "/nonexistent/lean";

/// Maximum bytes accepted when writing an audit file.
const MAX_AUDIT_BYTES: usize = 32 * 1024 * 1024;

/// Shared Lean prelude defining the error and arithmetic models.
pub const PRELUDE: &str = r#"set_option linter.unusedSimpArgs false

inductive PyErr where
  | zeroDiv | assertion
  deriving Repr, DecidableEq

deriving instance DecidableEq for Except

namespace Py
/-- Python `//` (floor division). -/
def floordiv (a b : Int) : Except PyErr Int :=
  if b = 0 then .error .zeroDiv else .ok (Int.fdiv a b)
/-- Python `%` (sign of divisor). -/
def mod (a b : Int) : Except PyErr Int :=
  if b = 0 then .error .zeroDiv else .ok (Int.fmod a b)
/-- Python `abs` on int. -/
def abs (a : Int) : Int := if a < 0 then -a else a
/-- Justifies translating `a // c` for a positive literal `c` to Euclidean `a / c`. -/
theorem floordiv_lit (a : Int) (c : Nat) (h : 0 < c) : floordiv a c = .ok (a / c) := by
  have h1 : ¬ c = 0 := by omega
  have h2 : (0 : Int) ≤ c := by omega
  simp [floordiv, h1, Int.fdiv_eq_ediv, h2]
/-- Justifies translating `a % c` for a positive literal `c` to Euclidean `a % c`. -/
theorem mod_lit (a : Int) (c : Nat) (h : 0 < c) : mod a c = .ok (a % c) := by
  have h1 : ¬ c = 0 := by omega
  have h2 : (0 : Int) ≤ c := by omega
  simp [mod, h1, Int.fmod_eq_emod, h2]
def showI : Except PyErr Int → String
  | .ok v => s!"ok {v}" | .error .zeroDiv => "err zeroDiv" | .error .assertion => "err assertion"
def showB : Except PyErr Bool → String
  | .ok v => s!"ok {if v then "True" else "False"}"
  | .error .zeroDiv => "err zeroDiv" | .error .assertion => "err assertion"
end Py"#;

/// Closed tactic templates tried in order, with `{fns}` as the target names.
pub const TEMPLATES: [(&str, &str); 3] = [
    (
        "simp_omega",
        "unfold {fns} at *\nsimp [Py.abs, Py.floordiv, Py.mod, bind, Except.bind, pure, Except.pure] at *\nall_goals omega",
    ),
    (
        "split_omega",
        "unfold {fns} at *\nsimp only [Py.abs, bind, Except.bind, pure, Except.pure] at *\nrepeat' split\nall_goals (try simp_all)\nall_goals omega",
    ),
    (
        "split_minmax",
        "unfold {fns} at *\nsimp only [Py.abs, bind, Except.bind, pure, Except.pure,\n  Int.min_def, Int.max_def] at *\nrepeat' split\nall_goals (try simp_all)\nall_goals omega",
    ),
];

/// Pattern rejecting dangerous tokens in user-supplied proof text.
const BANNED_PROOF_PATTERN: &str = r"sorry|admit|native_decide|ofReduceBool|trustCompiler|implemented_by|extern|csimp|unsafe|partial|\baxiom\b|\btheorem\b|\blemma\b|\bdef\b|\binstance\b|\bopaque\b|\babbrev\b|\bexample\b|\bstructure\b|\binductive\b|\bclass\b|\bnamespace\b|\bsection\b|\bend\b|\bopen\b|\bimport\b|\bnotation\b|\binfix|\bprefix|\bpostfix|\bmacro|\bsyntax\b|\belab|\brun_tac|\brun_cmd|\bset_option\b|\battribute\b|\bpriority\b|@\[|#|\bdbg|\btrace|logInfo|\bIO\b|\bunsafe|\bderiving\b|\bvariable\b|\buniverse\b|\bmutual\b|\binitialize\b|\bbuiltin";

/// Pattern matching the positioned axiom audit line.
const AXIOM_PATTERN: &str =
    r"^'opt_equiv' (?:depends on axioms: \[(.*)\]|does not depend on any axioms)$";

/// A source position reported by Lean JSON output.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct LeanPosition {
    /// 1-based source line, when present.
    #[serde(default)]
    pub line: Option<i64>,
}

/// One parsed Lean JSON diagnostic message.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct LeanMessage {
    /// Diagnostic severity such as `error`, `warning`, or `information`.
    #[serde(default)]
    pub severity: Option<String>,
    /// Message text.
    #[serde(default)]
    pub data: Option<String>,
    /// Source position, when reported.
    #[serde(default)]
    pub pos: Option<LeanPosition>,
}

/// Result of auditing one proof attempt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AuditResult {
    /// Whether the attempt passed every audit gate.
    pub ok: bool,
    /// Lean process exit code.
    pub rc: i32,
    /// Up to three error messages, each truncated to 300 characters.
    pub errors: Vec<String>,
    /// Number of warning messages.
    pub warnings: usize,
    /// Sorted axiom names from the pinned audit line, when matched.
    pub axioms: Option<Vec<String>>,
}

/// Verdict status of the equivalence pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VerdictStatus {
    /// Closed kernel proof verified with permitted axioms.
    Verified,
    /// A counterexample was found and checked by the kernel.
    Refuted,
    /// No sampled refutation or closed proof was obtained.
    Unverified,
    /// CPython and executable Lean disagreed on a sampled case.
    BridgeMismatch,
    /// A bridge harness step failed closed.
    BridgeError,
    /// The inputs are outside the supported subset or options are invalid.
    Unsupported,
}

impl VerdictStatus {
    /// Return the reference status spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "VERIFIED",
            Self::Refuted => "REFUTED",
            Self::Unverified => "UNVERIFIED",
            Self::BridgeMismatch => "BRIDGE_MISMATCH",
            Self::BridgeError => "BRIDGE_ERROR",
            Self::Unsupported => "UNSUPPORTED",
        }
    }
}

/// Outcome of a bridge equivalence check.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Verdict {
    /// Verdict status.
    pub status: VerdictStatus,
    /// Status-specific detail object.
    pub detail: Value,
}

/// Options controlling [`check`].
#[derive(Clone, Debug)]
pub struct CheckOptions {
    /// Optional precondition function source.
    pub pre_src: Option<String>,
    /// Module-level integer constants to inline.
    pub consts: BTreeMap<String, BigInt>,
    /// Number of sampled cases, in `1..=10000`.
    pub n_cases: i64,
    /// Random seed for sampled cases.
    pub seed: i64,
    /// Lean executable name or path.
    pub lean: PathBuf,
    /// Optional user tactic block.
    pub user_tactics: Option<String>,
    /// Optional working directory; a temporary directory is used when absent.
    pub workdir: Option<PathBuf>,
    /// Skip the tactic prefilter and rely on the axiom gate.
    pub skip_screen: bool,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            pre_src: None,
            consts: BTreeMap::new(),
            n_cases: 300,
            seed: 0,
            lean: default_lean(),
            user_tactics: None,
            workdir: None,
            skip_screen: false,
        }
    }
}

/// Locate Lean on the current search path, falling back to the pinned path.
pub fn default_lean() -> PathBuf {
    resolve_executable("lean").unwrap_or_else(|| PathBuf::from(DEFAULT_LEAN_PATH))
}

/// Return the SHA-256 digest of NUL-joined UTF-8 parts.
pub fn challenge_sha(parts: &[&str]) -> String {
    sha256_hex(parts.join("\0").as_bytes())
}

/// Build the builtin `#guard` checks against reference arithmetic values.
pub fn prelude_guards() -> String {
    let ten_pow_twenty = BigInt::from(10).pow(20);
    let a_values = [
        BigInt::from(-7),
        BigInt::from(-6),
        BigInt::from(-1),
        BigInt::from(0),
        BigInt::from(1),
        BigInt::from(3),
        BigInt::from(8),
        ten_pow_twenty.clone() + BigInt::from(1),
        -ten_pow_twenty - BigInt::from(3),
    ];
    let b_values = [
        BigInt::from(-3),
        BigInt::from(-1),
        BigInt::from(1),
        BigInt::from(4),
        BigInt::from(7),
    ];
    let mut lines = Vec::new();
    for a in &a_values {
        for b in &b_values {
            let quotient = a.div_floor(b);
            let modulo = a.mod_floor(b);
            lines.push(format!("#guard Py.floordiv ({a}) ({b}) = .ok ({quotient})"));
            lines.push(format!("#guard Py.mod ({a}) ({b}) = .ok ({modulo})"));
        }
        let absolute = if a.sign() == Sign::Minus {
            -a.clone()
        } else {
            a.clone()
        };
        lines.push(format!("#guard Py.abs ({a}) = {absolute}"));
    }
    lines.push("#guard Py.floordiv 5 0 = .error .zeroDiv".to_owned());
    lines.push("#guard Py.mod 5 0 = .error .zeroDiv".to_owned());
    lines.join("\n")
}

/// Prefilter user-supplied tactic text before invoking Lean.
pub fn screen_proof(tactics: &str) -> Result<()> {
    if tactics.trim().is_empty() || tactics.contains('\0') {
        return Err(CodeError::Reject("empty proof".to_owned()));
    }
    let pattern =
        Regex::new(BANNED_PROOF_PATTERN).map_err(|error| CodeError::Value(error.to_string()))?;
    if let Some(found) = pattern.find(tactics) {
        return Err(CodeError::Reject(format!(
            "proof token not allowed: {}",
            python_repr_str(found.as_str())
        )));
    }
    Ok(())
}

/// Build the frozen challenge text, theorem header, and statement trailer.
pub fn challenge(
    reference: &Unit,
    optimized: &Unit,
    precondition: Option<&Unit>,
    witness: Option<&[InputValue]>,
) -> (String, String, String) {
    let binders = reference
        .params
        .iter()
        .enumerate()
        .map(|(index, (_, ty))| format!("(x{index} : {ty})"))
        .collect::<Vec<_>>()
        .join(" ");
    let arguments = (0..reference.params.len())
        .map(|index| format!("x{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let hypothesis = precondition.map_or_else(String::new, |_| {
        format!(" (h : pre_fn {arguments} = .ok true)")
    });
    let statement = format!("opt_fn {arguments} = ref_fn {arguments}");
    let pre_source = precondition.map_or("", |unit| unit.src.as_str());
    let header_comment = format!(
        "-- {VERSION} sha256={}",
        challenge_sha(&[
            reference.src.as_str(),
            optimized.src.as_str(),
            pre_source,
            PRELUDE,
        ])
    );
    let mut parts = vec![
        header_comment,
        PRELUDE.to_owned(),
        prelude_guards(),
        reference.lean.clone(),
        optimized.lean.clone(),
    ];
    if let Some(precondition) = precondition {
        parts.push(precondition.lean.clone());
        let literals = witness
            .unwrap_or(&[])
            .iter()
            .zip(reference.params.iter())
            .map(|(value, (_, ty))| lean_literal(value, ty))
            .collect::<Vec<_>>()
            .join(" ");
        parts.push(format!(
            "-- precondition is satisfiable (non-vacuity, kernel-checked)\nexample : pre_fn {literals} = .ok true := by decide"
        ));
    }
    let base = format!("{}\n\n", parts.join("\n\n"));
    let header = format!("theorem opt_equiv {binders}{hypothesis} :\n    {statement} := by\n");
    let suffix = if precondition.is_some() { " h" } else { "" };
    let trailer = format!(
        "\n\n-- statement pin: the constant really has the frozen type\nexample {binders}{hypothesis} : {statement} := opt_equiv {arguments}{suffix}\n#print axioms opt_equiv\n"
    );
    (base, header, trailer)
}

/// Execute `lean --json` and parse each stdout line as a diagnostic message.
pub fn lean_messages(lean: &Path, path: &Path) -> Result<(i32, Vec<LeanMessage>)> {
    let mut command = Command::new(lean);
    command
        .arg("--json")
        .arg(path)
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin");
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        command.current_dir(parent);
    }
    let output = run_command(&mut command, None, Duration::from_secs(300))?;
    let stdout = decode_utf8(&output.stdout, "lean --json")?;
    let messages = split_python_lines(&stdout)
        .into_iter()
        .map(parse_lean_message)
        .collect();
    Ok((output.code, messages))
}

/// Parse one Lean JSON line, falling back to an unparsable error message.
fn parse_lean_message(line: &str) -> LeanMessage {
    match serde_json::from_str::<Value>(line) {
        Ok(Value::Object(map)) => {
            let severity = map
                .get("severity")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let data = map.get("data").map(|value| match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            });
            let pos = map.get("pos").map(|position| LeanPosition {
                line: position
                    .as_object()
                    .and_then(|object| object.get("line"))
                    .and_then(Value::as_i64),
            });
            LeanMessage {
                severity,
                data,
                pos,
            }
        }
        Ok(_) => LeanMessage::default(),
        Err(_) => LeanMessage {
            severity: Some("error".to_owned()),
            data: Some(format!("unparsable: {line}")),
            pos: Some(LeanPosition { line: Some(-1) }),
        },
    }
}

/// Write a proof file and audit Lean diagnostics and the pinned axiom line.
pub fn audit(lean: &Path, text: &str, axiom_line: usize, workdir: &Path) -> Result<AuditResult> {
    if text.len() > MAX_AUDIT_BYTES {
        return Err(CodeError::Limit(format!(
            "proof text exceeds {MAX_AUDIT_BYTES} bytes"
        )));
    }
    let source = ScratchFile::create(workdir, text.as_bytes())?;
    let (rc, messages) = lean_messages(lean, source.path())?;
    let target_line = i64::try_from(axiom_line).unwrap_or(i64::MAX);
    let mut errors = Vec::new();
    let mut warnings = 0_usize;
    let mut pinned: Vec<&LeanMessage> = Vec::new();
    for message in &messages {
        let severity = message.severity.as_deref().unwrap_or("");
        let data = message.data.as_deref().unwrap_or("");
        if severity != "information" && severity != "warning" {
            errors.push(head_chars(data, 300));
        }
        if severity == "warning" {
            warnings = warnings.saturating_add(1);
        }
        let line = message.pos.as_ref().and_then(|position| position.line);
        if line == Some(target_line) && severity == "information" {
            pinned.push(message);
        }
    }
    let axioms = parse_pinned_axioms(&pinned);
    let axioms_ok = axioms.as_ref().is_some_and(|names| {
        names
            .iter()
            .all(|name| STANDARD_AXIOMS.contains(&name.as_str()))
    });
    let ok = rc == 0 && errors.is_empty() && axioms_ok;
    errors.truncate(3);
    Ok(AuditResult {
        ok,
        rc,
        errors,
        warnings,
        axioms,
    })
}

/// Extract sorted axiom names from exactly one pinned information message.
fn parse_pinned_axioms(pinned: &[&LeanMessage]) -> Option<Vec<String>> {
    if pinned.len() != 1 {
        return None;
    }
    let message = pinned.first()?;
    let data = message.data.as_deref().unwrap_or("").trim();
    let pattern = Regex::new(AXIOM_PATTERN).ok()?;
    let captures = pattern.captures(data)?;
    let inside = captures.get(1).map_or("", |m| m.as_str());
    let mut names: Vec<String> = inside
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    names.sort();
    Some(names)
}

/// Check equivalence of two restricted functions through the full pipeline.
///
/// Translation, differential execution, refutation, and closed proof attempts
/// all fail closed. Only [`VerdictStatus::Verified`] and
/// [`VerdictStatus::Refuted`] carry positive outcomes; an unavailable proof is
/// reported as unverified.
#[allow(clippy::cognitive_complexity)]
pub fn check(ref_src: &str, opt_src: &str, options: &CheckOptions) -> Result<Verdict> {
    if !(1..=10_000).contains(&options.n_cases) {
        return Ok(Verdict {
            status: VerdictStatus::Unsupported,
            detail: json!({"reason": "cases must be in 1..10000"}),
        });
    }
    let lean = absolute_path(&options.lean);
    let (ref_unit, opt_unit, pre_unit) = match translate_pair(ref_src, opt_src, options) {
        Ok(units) => units,
        Err(CodeError::Reject(reason) | CodeError::Syntax(reason)) => {
            return Ok(Verdict {
                status: VerdictStatus::Unsupported,
                detail: json!({"reason": reason}),
            });
        }
        Err(other) => return Err(other),
    };
    let case_count = usize::try_from(options.n_cases)
        .map_err(|_| CodeError::Value("integer overflow".to_owned()))?;
    let cases = random_cases(&ref_unit.params, case_count, options.seed)?;
    let mut runner_units = vec![
        ("ref".to_owned(), ref_unit.clone(), options.consts.clone()),
        ("opt".to_owned(), opt_unit.clone(), options.consts.clone()),
    ];
    let mut lean_units = vec![
        ("ref".to_owned(), ref_unit.clone()),
        ("opt".to_owned(), opt_unit.clone()),
    ];
    if let Some(pre) = &pre_unit {
        runner_units.push(("pre".to_owned(), pre.clone(), options.consts.clone()));
        lean_units.push(("pre".to_owned(), pre.clone()));
    }
    let (workdir, _temp) = if let Some(directory) = &options.workdir {
        (absolute_path(directory), None)
    } else {
        let temporary = TempDir::create("intbridge-")?;
        let path = temporary.path().to_path_buf();
        (path, Some(temporary))
    };
    let py = match run_cpython(&runner_units, &cases) {
        Ok(values) => values,
        Err(error) => {
            return Ok(Verdict {
                status: VerdictStatus::BridgeError,
                detail: json!({"reason": tail_chars(&error.to_string(), 600)}),
            });
        }
    };
    let lv = match run_lean_exec(&lean_units, &cases, &lean, &workdir) {
        Ok(values) => values,
        Err(error) => {
            return Ok(Verdict {
                status: VerdictStatus::BridgeError,
                detail: json!({"reason": tail_chars(&error.to_string(), 600)}),
            });
        }
    };
    if let Some(verdict) = differential_mismatch(&lean_units, &cases, &py, &lv) {
        return Ok(verdict);
    }
    let live = live_indices(&cases, pre_unit.as_ref(), &py);
    if let Some(verdict) = refutation(&ref_unit, &opt_unit, &cases, &live, &py, &lean, &workdir)? {
        return Ok(verdict);
    }
    if pre_unit.is_some() && live.is_empty() {
        return Ok(Verdict {
            status: VerdictStatus::Unverified,
            detail: json!({
                "reason": "no sampled input satisfies precondition",
                "cases": cases.len(),
                "in_precondition": 0,
                "cpython_eq_lean": true,
            }),
        });
    }
    let context = ProofContext {
        ref_unit: &ref_unit,
        opt_unit: &opt_unit,
        pre_unit: pre_unit.as_ref(),
        cases: &cases,
        live: &live,
        lean: &lean,
        workdir: &workdir,
        options,
    };
    attempt_proofs(&context)
}

/// Translate and validate signatures and optional tactic screen.
fn translate_pair(
    ref_src: &str,
    opt_src: &str,
    options: &CheckOptions,
) -> Result<(Unit, Unit, Option<Unit>)> {
    let consts = Some(&options.consts);
    let reference = translate(ref_src, "ref_fn", consts)?;
    let optimized = translate(opt_src, "opt_fn", consts)?;
    let precondition = options
        .pre_src
        .as_deref()
        .filter(|source| !source.is_empty())
        .map(|source| translate(source, "pre_fn", consts))
        .transpose()?;
    let ref_types: Vec<&str> = reference.params.iter().map(|(_, ty)| ty.as_str()).collect();
    let opt_types: Vec<&str> = optimized.params.iter().map(|(_, ty)| ty.as_str()).collect();
    if ref_types != opt_types || reference.ret != optimized.ret {
        return Err(CodeError::Reject("ref/opt signatures differ".to_owned()));
    }
    if let Some(pre) = &precondition {
        let pre_types: Vec<&str> = pre.params.iter().map(|(_, ty)| ty.as_str()).collect();
        if pre_types != ref_types || pre.ret != "Bool" {
            return Err(CodeError::Reject(
                "precondition must take the same params and return bool".to_owned(),
            ));
        }
    }
    if let Some(tactics) = options.user_tactics.as_deref()
        && !options.skip_screen
    {
        screen_proof(tactics)?;
    }
    Ok((reference, optimized, precondition))
}

/// Compare CPython and executable Lean outputs for every unit and case.
fn differential_mismatch(
    units: &[(String, Unit)],
    cases: &[Vec<InputValue>],
    py: &BTreeMap<String, Vec<String>>,
    lv: &BTreeMap<String, Vec<String>>,
) -> Option<Verdict> {
    for (key, _) in units {
        let py_values = py.get(key).map_or_default(Vec::as_slice);
        let lv_values = lv.get(key).map_or_default(Vec::as_slice);
        if py_values.len() != cases.len() || lv_values.len() != cases.len() {
            return Some(Verdict {
                status: VerdictStatus::BridgeError,
                detail: json!({"reason": "incomplete differential output"}),
            });
        }
        for (index, (left, right)) in py_values.iter().zip(lv_values.iter()).enumerate() {
            if left != right {
                let case = cases.get(index).map_or_default(Vec::as_slice);
                return Some(Verdict {
                    status: VerdictStatus::BridgeMismatch,
                    detail: json!({
                        "fn": key,
                        "case": case_to_json(case),
                        "cpython": left,
                        "lean": right,
                    }),
                });
            }
        }
    }
    None
}

/// Collect sampled case indices that satisfy the precondition.
fn live_indices(
    cases: &[Vec<InputValue>],
    precondition: Option<&Unit>,
    py: &BTreeMap<String, Vec<String>>,
) -> Vec<usize> {
    if precondition.is_none() {
        return (0..cases.len()).collect();
    }
    let pre_values = py.get("pre").map_or_default(Vec::as_slice);
    (0..cases.len())
        .filter(|&index| {
            pre_values
                .get(index)
                .is_some_and(|value| value.as_str() == "ok True")
        })
        .collect()
}

/// Search live cases for the first CPython disagreement and confirm it.
fn refutation(
    reference: &Unit,
    optimized: &Unit,
    cases: &[Vec<InputValue>],
    live: &[usize],
    py: &BTreeMap<String, Vec<String>>,
    lean: &Path,
    workdir: &Path,
) -> Result<Option<Verdict>> {
    let ref_values = py.get("ref").map_or_default(Vec::as_slice);
    let opt_values = py.get("opt").map_or_default(Vec::as_slice);
    for &index in live {
        let ref_value = ref_values.get(index).map_or("", String::as_str);
        let opt_value = opt_values.get(index).map_or("", String::as_str);
        if ref_value == opt_value {
            continue;
        }
        let case = cases.get(index).map_or_default(Vec::as_slice);
        let literals = case
            .iter()
            .zip(reference.params.iter())
            .map(|(value, (_, ty))| lean_literal(value, ty))
            .collect::<Vec<_>>()
            .join(" ");
        let text = format!(
            "{PRELUDE}\n\n{}\n\n{}\n\ntheorem refuted : opt_fn {literals} ≠ ref_fn {literals} := by decide\n#print axioms refuted\n",
            reference.lean, optimized.lean
        );
        let refutation = ScratchFile::create(workdir, text.as_bytes())?;
        let (rc, messages) = lean_messages(lean, refutation.path())?;
        let kernel = rc == 0
            && !messages
                .iter()
                .any(|message| message.severity.as_deref() == Some("error"));
        if !kernel {
            return Ok(Some(Verdict {
                status: VerdictStatus::BridgeError,
                detail: json!({
                    "error": "lean failed to confirm sampled counterexample",
                    "exit_code": rc,
                    "kernel_confirmed": false,
                    "counterexample": case_to_json(case),
                    "ref": ref_value,
                    "opt": opt_value,
                    "cases": cases.len(),
                    "in_precondition": live.len(),
                }),
            }));
        }
        return Ok(Some(Verdict {
            status: VerdictStatus::Refuted,
            detail: json!({
                "counterexample": case_to_json(case),
                "ref": ref_value,
                "opt": opt_value,
                "kernel_confirmed": true,
                "cases": cases.len(),
                "in_precondition": live.len(),
                "cpython_eq_lean": true,
            }),
        }));
    }
    Ok(None)
}

struct ProofContext<'a> {
    ref_unit: &'a Unit,
    opt_unit: &'a Unit,
    pre_unit: Option<&'a Unit>,
    cases: &'a [Vec<InputValue>],
    live: &'a [usize],
    lean: &'a Path,
    workdir: &'a Path,
    options: &'a CheckOptions,
}

fn trailer_axiom_line(prefix: &str, trailer: &str) -> Result<usize> {
    let trailer_offset = trailer
        .find("#print axioms opt_equiv")
        .ok_or_else(|| CodeError::Value("missing axiom audit line".to_owned()))?;
    let position = prefix.len().saturating_add(trailer_offset);
    let text = format!("{prefix}{trailer}");
    Ok(text
        .get(..position)
        .map_or(0, |prefix| {
            prefix.bytes().filter(|&byte| byte == b'\n').count()
        })
        .saturating_add(1))
}

/// Try closed templates or user tactics under the positioned axiom audit.
#[allow(clippy::cognitive_complexity)]
fn attempt_proofs(context: &ProofContext<'_>) -> Result<Verdict> {
    let witness = if context.pre_unit.is_some() {
        context
            .live
            .first()
            .and_then(|&index| context.cases.get(index))
            .map(Vec::as_slice)
    } else {
        None
    };
    let (base, header, trailer) = challenge(
        context.ref_unit,
        context.opt_unit,
        context.pre_unit,
        witness,
    );
    let function_names = if context.pre_unit.is_some() {
        "ref_fn opt_fn pre_fn"
    } else {
        "ref_fn opt_fn"
    };
    let tries: Vec<(String, String)> = context.options.user_tactics.as_deref().map_or_else(
        || {
            TEMPLATES
                .iter()
                .map(|(name, template)| {
                    (
                        (*name).to_owned(),
                        template.replace("{fns}", function_names),
                    )
                })
                .collect()
        },
        |tactics| vec![("user".to_owned(), tactics.to_owned())],
    );
    let mut attempts: Vec<Value> = Vec::new();
    for (name, tactics) in tries {
        let body = render_body(&tactics);
        let prefix = format!("{base}{header}{body}");
        let axiom_line = trailer_axiom_line(&prefix, &trailer)?;
        let text = format!("{prefix}{trailer}");
        let result = audit(context.lean, &text, axiom_line, context.workdir)?;
        attempts.push(json!({
            "template": name,
            "ok": result.ok,
            "rc": result.rc,
            "errors": result.errors.clone(),
            "warnings": result.warnings,
            "axioms": result.axioms.clone(),
        }));
        if result.ok {
            let challenge_sha256 = sha256_str(&format!("{base}{header}"));
            return Ok(Verdict {
                status: VerdictStatus::Verified,
                detail: json!({
                    "template": name,
                    "axioms": result.axioms,
                    "challenge_sha256": challenge_sha256,
                    "cases": context.cases.len(),
                    "in_precondition": context.live.len(),
                    "cpython_eq_lean": true,
                    "attempts": attempts,
                }),
            });
        }
    }
    Ok(Verdict {
        status: VerdictStatus::Unverified,
        detail: json!({
            "reason": "no closed template proved it (tested equal only)",
            "cases": context.cases.len(),
            "in_precondition": context.live.len(),
            "cpython_eq_lean": true,
            "attempts": attempts,
        }),
    })
}

/// Remove common leading whitespace and indent each tactic line by two spaces.
fn render_body(tactics: &str) -> String {
    let lines = split_python_lines(tactics);
    let mut margin = String::new();
    let mut initialized = false;
    for line in &lines {
        if line.trim().is_empty() {
            continue;
        }
        let indent: String = line
            .chars()
            .take_while(|character| *character == ' ' || *character == '\t')
            .collect();
        if !initialized {
            margin = indent;
            initialized = true;
            continue;
        }
        let common: String = margin
            .chars()
            .zip(indent.chars())
            .take_while(|(left, right)| left == right)
            .map(|(left, _)| left)
            .collect();
        margin = common;
    }
    let dedented: Vec<String> = lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                line.strip_prefix(margin.as_str())
                    .map_or_else(|| (*line).to_owned(), std::borrow::ToOwned::to_owned)
            }
        })
        .collect();
    let joined = dedented.join("\n");
    let stripped = joined.trim_matches('\n');
    split_python_lines(stripped)
        .into_iter()
        .map(|line| format!("  {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Run the command-line bridge surface and return its process status.
pub fn main(argv: &[String]) -> Result<i32> {
    let parsed = parse_cli(argv)?;
    let ref_path = Path::new(&parsed.reference);
    let opt_path = Path::new(&parsed.optimized);
    let (reference, consts) = match &parsed.ref_name {
        Some(name) => {
            let (source, extracted) =
                crate::int_bridge::translate::extract_function(ref_path, name)?;
            (source, extracted)
        }
        None => (read_text(ref_path, MAX_SOURCE_BYTES)?, BTreeMap::new()),
    };
    let optimized = read_text(opt_path, MAX_SOURCE_BYTES)?;
    let precondition = if let Some(path) = &parsed.pre {
        Some(read_text(Path::new(path), MAX_SOURCE_BYTES)?)
    } else {
        None
    };
    let tactics = if let Some(path) = &parsed.tactics {
        Some(read_text(Path::new(path), MAX_SOURCE_BYTES)?)
    } else {
        None
    };
    let options = CheckOptions {
        pre_src: precondition,
        consts,
        n_cases: parsed.cases,
        seed: parsed.seed,
        lean: PathBuf::from(&parsed.lean),
        user_tactics: tactics,
        workdir: None,
        skip_screen: false,
    };
    let verdict = check(&reference, &optimized, &options)?;
    let mut output = Map::new();
    output.insert(
        "status".to_owned(),
        Value::String(verdict.status.as_str().to_owned()),
    );
    if let Value::Object(detail) = verdict.detail {
        for (key, value) in detail {
            output.insert(key, value);
        }
    }
    let encoded = serde_json::to_string_pretty(&Value::Object(output))?;
    println!("{encoded}");
    let status = match verdict.status {
        VerdictStatus::Verified => 0,
        VerdictStatus::Refuted => 2,
        _ => 1,
    };
    Ok(status)
}

struct CliArguments {
    reference: String,
    optimized: String,
    ref_name: Option<String>,
    pre: Option<String>,
    cases: i64,
    seed: i64,
    lean: String,
    tactics: Option<String>,
}

#[allow(clippy::cognitive_complexity)]
fn parse_cli(argv: &[String]) -> Result<CliArguments> {
    let mut positional = Vec::new();
    let mut ref_name = None;
    let mut pre = None;
    let mut cases = 300_i64;
    let mut seed = 0_i64;
    let mut lean: Option<String> = None;
    let mut tactics = None;
    let mut index = 0_usize;
    while index < argv.len() {
        let Some(argument) = argv.get(index).map(String::as_str) else {
            break;
        };
        match argument {
            "--ref-name" | "--pre" | "--cases" | "--seed" | "--lean" | "--tactics" => {
                index += 1;
                let value = argv
                    .get(index)
                    .ok_or_else(|| CodeError::Value(format!("missing value for {argument}")))?;
                match argument {
                    "--ref-name" => ref_name = Some(value.clone()),
                    "--pre" => pre = Some(value.clone()),
                    "--cases" => {
                        cases = value
                            .parse::<i64>()
                            .map_err(|_| CodeError::Value("invalid cases value".to_owned()))?;
                    }
                    "--seed" => {
                        seed = value
                            .parse::<i64>()
                            .map_err(|_| CodeError::Value("invalid seed value".to_owned()))?;
                    }
                    "--lean" => lean = Some(value.clone()),
                    _ => tactics = Some(value.clone()),
                }
            }
            _ => positional.push(argument.to_owned()),
        }
        index += 1;
    }
    if positional.len() != 2 {
        return Err(CodeError::Value(
            "expected reference and optimized source paths".to_owned(),
        ));
    }
    let reference = positional
        .first()
        .cloned()
        .ok_or_else(|| CodeError::Value("missing reference path".to_owned()))?;
    let optimized = positional
        .get(1)
        .cloned()
        .ok_or_else(|| CodeError::Value("missing optimized path".to_owned()))?;
    let lean = lean.unwrap_or_else(|| default_lean().display().to_string());
    Ok(CliArguments {
        reference,
        optimized,
        ref_name,
        pre,
        cases,
        seed,
        lean,
        tactics,
    })
}

/// Return at most `limit` characters from the start of `text`.
fn head_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

#[cfg(all(test, not(feature = "cpython-reference")))]
#[allow(clippy::expect_used)]
mod tests {
    use super::{CheckOptions, VerdictStatus, check, trailer_axiom_line};
    use serde_json::Value;

    #[test]
    fn axiom_position_is_always_relative_to_the_real_trailer() {
        let prefix = "base\n#print axioms opt_equiv\nbody\n";
        let trailer = "\n#print axioms opt_equiv\n";
        assert_eq!(trailer_axiom_line(prefix, trailer).ok(), Some(5));
        assert!(trailer_axiom_line(prefix, "no directive").is_err());
    }

    #[test]
    fn check_reports_unavailable_reference_interpreter() {
        let source = "def f(x: int) -> int:\n    return x + 1";
        let verdict = check(
            source,
            source,
            &CheckOptions {
                n_cases: 1,
                ..CheckOptions::default()
            },
        )
        .expect("bridge verdict");
        assert_eq!(verdict.status, VerdictStatus::BridgeError);
        assert!(
            verdict
                .detail
                .get("reason")
                .and_then(Value::as_str)
                .is_some_and(|reason| reason.contains("reference interpreter not built in"))
        );
    }
}
