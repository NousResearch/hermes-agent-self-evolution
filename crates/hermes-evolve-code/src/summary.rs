//! Bounded summary allocator synthesis and differential reference checks.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use hermes_evolve_core::digest::sha256_hex;
use serde::ser::SerializeTuple;
use serde::{Serialize, Serializer};

use crate::fsutil::{
    MAX_SOURCE_BYTES, TempDir, absolute_path, read_regular_file, read_text, resolve_executable,
};
use crate::process::{decode_utf8, run_command};
use crate::util::{python_repr_str, split_python_lines, tail_chars};
use crate::{CodeError, Result, search};

/// Canonical digest helper shared with the search module.
pub use crate::search::digest;
/// Counterexample-guided synthesis helper shared with the search module.
pub use crate::search::synthesize;

/// Demand charging rule for a binary-search allocator candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Charge {
    /// Charge every position at the candidate cap.
    Flat,
    /// Charge each position at the minimum of its length and the cap.
    Clipped,
}

/// Candidate summary allocator program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Program {
    /// Equal share of the original allowance.
    Equal,
    /// One-step redistribution of spare capacity to hungry positions.
    Surplus,
    /// Bounded binary search with configurable rounding and updates.
    Bisect {
        /// Demand charging rule.
        charge: Charge,
        /// Midpoint rounding adjustment (0 or 1).
        rounding: i64,
        /// Strict inequality adjustment applied to the budget check.
        strict: i64,
        /// Increment applied to the lower bound.
        inc: i64,
        /// Decrement applied to the upper bound.
        dec: i64,
    },
}

impl Program {
    /// Construct a binary-search candidate.
    pub fn bisect(charge: Charge, rounding: i64, strict: i64, inc: i64, dec: i64) -> Self {
        Self::Bisect {
            charge,
            rounding,
            strict,
            inc,
            dec,
        }
    }
}

impl Serialize for Program {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Equal => {
                let mut tuple = serializer.serialize_tuple(1)?;
                tuple.serialize_element("equal")?;
                tuple.end()
            }
            Self::Surplus => {
                let mut tuple = serializer.serialize_tuple(1)?;
                tuple.serialize_element("surplus")?;
                tuple.end()
            }
            Self::Bisect {
                charge,
                rounding,
                strict,
                inc,
                dec,
            } => {
                let mut tuple = serializer.serialize_tuple(6)?;
                tuple.serialize_element("bisect")?;
                tuple.serialize_element(match charge {
                    Charge::Flat => "flat",
                    Charge::Clipped => "clipped",
                })?;
                tuple.serialize_element(rounding)?;
                tuple.serialize_element(strict)?;
                tuple.serialize_element(inc)?;
                tuple.serialize_element(dec)?;
                tuple.end()
            }
        }
    }
}

/// Summary allocation case: `(share, upper, lengths)`.
pub type SummaryCase = (i64, i64, Vec<i64>);

/// Return the frozen candidate grammar in reference order.
pub fn programs() -> &'static [Program] {
    static PROGRAMS: OnceLock<Vec<Program>> = OnceLock::new();
    PROGRAMS
        .get_or_init(|| {
            let mut items = vec![Program::Equal, Program::Surplus];
            for charge in [Charge::Flat, Charge::Clipped] {
                for rounding in [0_i64, 1] {
                    for strict in [1_i64, 0] {
                        for inc in [1_i64, 0] {
                            for dec in [0_i64, 1] {
                                items.push(Program::bisect(charge, rounding, strict, inc, dec));
                            }
                        }
                    }
                }
            }
            items
        })
        .as_slice()
}

/// Return the frozen finite case grid in reference order.
pub fn cases() -> &'static [SummaryCase] {
    static CASES: OnceLock<Vec<SummaryCase>> = OnceLock::new();
    CASES
        .get_or_init(|| {
            let mut result = Vec::new();
            for count in 1..=4_usize {
                let total = match count {
                    1 => 6,
                    2 => 36,
                    3 => 216,
                    _ => 1296,
                };
                let mut lengths = vec![1_i64; count];
                for index in 0..total {
                    let mut value = index;
                    for slot in lengths.iter_mut().rev() {
                        *slot = i64::from(value % 6) + 1;
                        value /= 6;
                    }
                    let max_length = lengths.iter().copied().max().unwrap_or(0);
                    for share in 1_i64..=3 {
                        for upper in [share, share + 1, share + 3] {
                            if upper <= max_length {
                                result.push((share, upper, lengths.clone()));
                            }
                        }
                    }
                }
            }
            result
        })
        .as_slice()
}

/// Run one candidate on one case, returning `None` when the search stalls.
pub fn run(program: &Program, case: &SummaryCase) -> Option<i64> {
    let (share, upper, lengths) = case;
    match program {
        Program::Equal => Some(*share),
        Program::Surplus => run_surplus(*share, *upper, lengths),
        Program::Bisect {
            charge,
            rounding,
            strict,
            inc,
            dec,
        } => run_bisect(
            *charge, *rounding, *strict, *inc, *dec, *share, *upper, lengths,
        ),
    }
}

/// Evaluate the one-step surplus policy.
fn run_surplus(share: i64, upper: i64, lengths: &[i64]) -> Option<i64> {
    let mut extra = 0_i128;
    let mut hungry = 0_i128;
    for &length in lengths {
        if share > length {
            extra = extra.checked_add(i128::from(share) - i128::from(length))?;
        }
        if length > share {
            hungry = hungry.checked_add(1)?;
        }
    }
    if hungry == 0 {
        return Some(upper);
    }
    let cap = i128::from(share)
        .checked_add(extra / hungry)?
        .min(i128::from(upper));
    i64::try_from(cap).ok()
}

/// Evaluate a bounded binary-search policy.
#[allow(clippy::too_many_arguments)]
fn run_bisect(
    charge: Charge,
    rounding: i64,
    strict: i64,
    inc: i64,
    dec: i64,
    share: i64,
    upper: i64,
    lengths: &[i64],
) -> Option<i64> {
    let length_count = i128::try_from(lengths.len()).ok()?;
    let budget = i128::from(share).checked_mul(length_count)?;
    let mut lo = i128::from(share);
    let mut hi = i128::from(upper);
    let mut iterations = 0_u32;
    while lo < hi {
        if iterations >= 256 {
            return None;
        }
        iterations = iterations.checked_add(1)?;
        let midpoint_sum = lo.checked_add(hi)?.checked_add(i128::from(rounding))?;
        let mid = midpoint_sum.div_euclid(2);
        let cost = if charge == Charge::Clipped {
            let mut total = 0_i128;
            for &length in lengths {
                total = total.checked_add(i128::from(length).min(mid))?;
            }
            total
        } else {
            mid.checked_mul(length_count)?
        };
        if cost.checked_add(i128::from(strict))? <= budget {
            let next = mid.checked_add(i128::from(inc))?;
            if next <= lo {
                return None;
            }
            lo = next;
        } else {
            let next = mid.checked_sub(i128::from(dec))?;
            if next >= hi {
                return None;
            }
            hi = next;
        }
    }
    i64::try_from(lo).ok()
}

/// Check one candidate against the allocator obligations.
///
/// Returns `None` when the case passes, or the named failed obligation.
pub fn check(program: &Program, case: &SummaryCase) -> Option<&'static str> {
    let (share, upper, lengths) = case;
    let Some(cap) = run(program, case) else {
        return Some("stalled");
    };
    if !(*share <= cap && cap <= *upper) {
        return Some("bounds");
    }
    let Some(allowance) = allowance(lengths, *share) else {
        return Some("overspend");
    };
    let Some(used) = charge(lengths, cap) else {
        return Some("overspend");
    };
    if used > allowance {
        return Some("overspend");
    }
    if cap < *upper {
        let Some(next_cap) = cap.checked_add(1) else {
            return Some("unused capacity");
        };
        let Some(next_used) = charge(lengths, next_cap) else {
            return Some("unused capacity");
        };
        if next_used <= allowance {
            return Some("unused capacity");
        }
    }
    None
}

/// Sum clipped lengths at a candidate cap.
fn charge(lengths: &[i64], cap: i64) -> Option<i128> {
    let cap = i128::from(cap);
    let mut total = 0_i128;
    for &length in lengths {
        total = total.checked_add(i128::from(length).min(cap))?;
    }
    Some(total)
}

/// Compute the batch allowance `len(lengths) * share`.
fn allowance(lengths: &[i64], share: i64) -> Option<i128> {
    let count = i128::try_from(lengths.len()).ok()?;
    count.checked_mul(i128::from(share))
}

/// Return the reference source directory next to the workspace root.
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/code")
}

/// Hash the three frozen reference files inside `directory`.
///
/// Files are read without following symlinks and with a fixed byte limit.
pub fn contract_in(directory: &Path) -> Result<Vec<String>> {
    let mut hashes = Vec::with_capacity(3);
    for name in ["search.py", "summary.py", "Cap.lean"] {
        let primary = directory.join(name);
        let path = match std::fs::symlink_metadata(&primary) {
            Ok(_) => primary,
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    && Path::new(name)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("py")) =>
            {
                directory.join(format!("{name}.fixture"))
            }
            Err(error) => return Err(error.into()),
        };
        let bytes = read_regular_file(&path, MAX_SOURCE_BYTES)?;
        hashes.push(sha256_hex(&bytes));
    }
    Ok(hashes)
}

/// Hash the frozen reference files from the checked-out source tree.
pub fn contract() -> Result<Vec<String>> {
    contract_in(&reference_dir())
}

/// Read and trim the pinned challenge digest inside `directory`.
pub fn challenge_sha256_in(directory: &Path) -> Result<String> {
    let text = read_text(&directory.join("challenge.sha256"), MAX_SOURCE_BYTES)?;
    Ok(text.trim().to_owned())
}

/// Read and trim the pinned challenge digest from the reference directory.
pub fn challenge_sha256() -> Result<String> {
    challenge_sha256_in(&reference_dir())
}

/// Return the frozen contract, program, and case digest.
pub fn fingerprint() -> Result<String> {
    let frozen = contract()?;
    search::digest(&(frozen, programs(), cases()))
}

/// Certify a candidate against the Lean reference in the default directory.
pub fn certify(program: &Program, lean: &str, cases: &[SummaryCase]) -> Result<String> {
    certify_in(program, lean, cases, &reference_dir())
}

/// Certify a candidate against the Lean reference inside `directory`.
pub fn certify_in(
    program: &Program,
    lean: &str,
    cases: &[SummaryCase],
    directory: &Path,
) -> Result<String> {
    let lean_path = resolve_lean_path(lean);
    verify_lean_version(&lean_path)?;
    let source = read_regular_file(&directory.join("Cap.lean"), MAX_SOURCE_BYTES)?;
    let temp = TempDir::create("intbridge-")?;
    let snapshot = temp.path().join("Cap.lean");
    std::fs::write(&snapshot, &source)?;
    let staged = read_regular_file(&snapshot, MAX_SOURCE_BYTES)?;
    let staged_hash = sha256_hex(&staged);
    let fresh = contract_in(directory)?;
    if fresh.last().map(String::as_str) != Some(staged_hash.as_str()) {
        return Err(CodeError::Value(
            "reference changed while staging".to_owned(),
        ));
    }
    let mut input = String::new();
    for (share, upper, lengths) in cases {
        let mut parts = vec![share.to_string(), upper.to_string()];
        parts.extend(lengths.iter().map(ToString::to_string));
        input.push_str(&parts.join(" "));
        input.push('\n');
    }
    let mut command = Command::new(&lean_path);
    command.arg("--run").arg(&snapshot).current_dir(temp.path());
    let output = run_command(
        &mut command,
        Some(input.as_bytes()),
        Duration::from_secs(90),
    )?;
    if output.code != 0 {
        let mut combined = decode_utf8(&output.stdout, "lean --run").unwrap_or_default();
        combined.push_str(&decode_utf8(&output.stderr, "lean --run").unwrap_or_default());
        return Err(CodeError::Subprocess(format!(
            "lean --run failed: {}",
            tail_chars(&combined, 800)
        )));
    }
    let stdout = decode_utf8(&output.stdout, "lean --run")?;
    let lines = split_python_lines(&stdout);
    let Some(first) = lines.first().copied() else {
        return Err(CodeError::Value(
            "unexpected proof diagnostics or axioms".to_owned(),
        ));
    };
    if first != "'summaryBudget' depends on axioms: [propext, Quot.sound]" {
        return Err(CodeError::Value(
            "unexpected proof diagnostics or axioms".to_owned(),
        ));
    }
    let mut expected = Vec::with_capacity(lines.len().saturating_sub(1));
    for line in lines.iter().skip(1) {
        let value = line.trim().parse::<i64>().map_err(|_| {
            CodeError::Value(format!(
                "invalid literal for int() with base 10: {}",
                python_repr_str(line)
            ))
        })?;
        expected.push(value);
    }
    let actual: Vec<Option<i64>> = cases.iter().map(|case| run(program, case)).collect();
    let matches = actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(actual, expected)| *actual == Some(*expected));
    if !matches {
        return Err(CodeError::Value("Python/Lean disagreement".to_owned()));
    }
    Ok(first.to_owned())
}

/// Resolve the Lean executable path to an absolute path.
fn resolve_lean_path(lean: &str) -> PathBuf {
    let candidate = resolve_executable(lean).unwrap_or_else(|| PathBuf::from(lean));
    absolute_path(&candidate)
}

/// Run `lean --version` and require the pinned toolchain version.
fn verify_lean_version(lean: &Path) -> Result<()> {
    let mut command = Command::new(lean);
    command.arg("--version");
    let output = run_command(&mut command, None, Duration::from_secs(10))?;
    if output.code != 0 {
        let stderr = decode_utf8(&output.stderr, "lean --version").unwrap_or_default();
        return Err(CodeError::Subprocess(format!(
            "lean --version failed: {}",
            tail_chars(&stderr, 500)
        )));
    }
    let version = decode_utf8(&output.stdout, "lean --version")?;
    if !version.starts_with("Lean (version 4.36.0,") {
        return Err(CodeError::Value(
            "challenge requires Lean 4.36.0".to_owned(),
        ));
    }
    Ok(())
}
