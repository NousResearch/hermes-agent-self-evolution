//! Two-stage sealed code-repair verification (issue #118, verifier layer only).
//!
//! Stage one searches trusted, scripted patch candidates against visible
//! reproduction checks and a sealed *selection* set. Stage two scores the
//! frozen winner and the frozen baseline exactly once on a disjoint sealed
//! *confirmation* set after the search is frozen. Keep both sealed sets
//! outside the candidate workspace.
//!
//! The fixture is a small typed protocol, not a hostile-code sandbox: each
//! candidate carries exact source bytes for commitments and tracing, and the
//! trusted oracle only runs programs those bytes provably implement (see
//! [`parse_window_program`]). No Python process, model, key, network, or GPU
//! is used.
//!
//! Flow:
//!
//! 1. [`seal`] partitions a public case grid into visible, selection, and
//!    confirmation sets. The manifest carries visible checks and salted
//!    SHA-256 commitments plus counts. The sealed file holds the cases, their
//!    expected outputs, and the salt.
//! 2. [`search`] applies each candidate to a fixture workspace, runs visible
//!    then selection checks, records a hash-chained patch/revert trace, caches
//!    rejections, and reverts after every attempt.
//! 3. [`freeze`] binds the winner, trace head, cache digest, and contract after
//!    scanning every pre-freeze artifact for confirmation-set leakage.
//! 4. [`confirm`] replays the trace and cache, re-runs the full visible suite
//!    on the winner, reserves a one-shot receipt, then scores both arms on the
//!    confirmation set once.
//! 5. [`replay`] recomputes the verdict from raw inputs and requires
//!    byte-identical output.
//!
//! Acceptance requires a confirmed improvement, zero regressions, every
//! confirmation case passing on the winner, a distinguishing confirmation
//! set, and a clean visible suite. Anything else is rejected.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use hermes_evolve_core::PyRandom;
use hermes_evolve_core::digest::sha256_hex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::fsutil::TempDir;
use crate::json::canonical_json;
use crate::{CodeError, Result};

/// Schema identifier written into every artifact.
pub const SCHEMA: &str = "hermes.code.verified_search/1";
/// Grader revision folded into the grader digest.
pub const GRADER_REVISION: &str = "rust-typed-2";
/// Only file allowed in a fixture workspace.
pub const TOOL_FILE: &str = "tool.py";
/// Default salt used when callers do not supply one.
const SALT_BYTES: usize = 32;
/// Size of the case-id prefix, in hexadecimal characters.
const CASE_ID_CHARS: usize = 16;
/// Maximum confirmation cases accepted by [`confirm`].
const MAX_CONFIRMATION_CASES: usize = 100_000;

/// Shipped fixture source with the right-edge off-by-one.
pub const BUGGY_SOURCE: &str = "\
def window(total: int, width: int, start: int) -> tuple:
    \"\"\"Visible [lo, hi) window of `total` items, width `width`, at `start`.\"\"\"
    lo = max(0, min(start, total - width))
    hi = min(total - 1, lo + width)
    return (lo, hi)
";

/// General repair used by the scripted roster.
pub const GENERAL_SOURCE: &str = "\
def window(total: int, width: int, start: int) -> tuple:
    \"\"\"Visible [lo, hi) window of `total` items, width `width`, at `start`.\"\"\"
    lo = max(0, min(start, total - width))
    hi = min(total, lo + width)
    return (lo, hi)
";

/// Right-edge repair that only works when `start` lands exactly on the edge.
pub const EDGE_ONLY_SOURCE: &str = "\
def window(total: int, width: int, start: int) -> tuple:
    \"\"\"Visible [lo, hi) window of `total` items, width `width`, at `start`.\"\"\"
    lo = max(0, min(start, total - width))
    hi = total if start == total - width else min(total - 1, lo + width)
    return (lo, hi)
";

/// Plausible but wrong repair that always extends to the end.
pub const ALWAYS_END_SOURCE: &str = "\
def window(total: int, width: int, start: int) -> tuple:
    \"\"\"Visible [lo, hi) window of `total` items, width `width`, at `start`.\"\"\"
    lo = max(0, min(start, total - width))
    return (lo, total)
";

/// Fixture source that raises before returning a window.
pub const CRASH_SOURCE: &str = "\
def window(total, width, start):
    raise RuntimeError('x')
";

/// Public reproduction checks plus preservation checks.
pub fn visible_cases() -> Vec<Case> {
    vec![
        make_case(8, 3, 5),
        make_case(6, 2, 4),
        make_case(8, 3, 1),
        make_case(9, 4, 0),
    ]
}

/// Deterministic public case grid. `width < total` so preserved cases exist.
pub fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for total in 5_i64..=10 {
        for width in 1_i64..total {
            for start in 0_i64..=total {
                cases.push(make_case(total, width, start));
            }
        }
    }
    cases
}

/// One public integer case. `expected` is present on visible and sealed cases.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Case {
    /// Number of items in the conceptual list.
    pub total: i64,
    /// Requested window width.
    pub width: i64,
    /// Requested window start.
    pub start: i64,
    /// Stable digest-derived case identifier.
    pub id: String,
    /// Trusted expected output, present in visible and sealed artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<[i64; 2]>,
}

/// Build one case without an expected output.
pub fn make_case(total: i64, width: i64, start: i64) -> Case {
    let mut case = Case {
        total,
        width,
        start,
        id: String::new(),
        expected: None,
    };
    case.id = case_id(&case);
    case
}

/// Return the trusted reference output for a case.
pub fn reference(case: &Case) -> Option<(i64, i64)> {
    let capped = case.total.checked_sub(case.width)?;
    let lo = case.start.clamp(0, capped);
    let hi = lo.checked_add(case.width)?;
    Some((lo, hi))
}

/// Digest-derived case identifier, truncated to 16 hexadecimal characters.
pub fn case_id(case: &Case) -> String {
    let inputs = json!([case.total, case.width, case.start]);
    match canonical(&inputs) {
        Ok(text) => sha256_hex(text.as_bytes())
            .chars()
            .take(CASE_ID_CHARS)
            .collect(),
        Err(_) => String::new(),
    }
}

/// Attach the trusted expected output to a case.
fn with_expected(mut case: Case) -> Case {
    case.expected = reference(&case).map(|(lo, hi)| [lo, hi]);
    case
}

/// Typed scripted program used by the trusted oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowProgram {
    /// The shipped right-edge off-by-one.
    Buggy,
    /// The complete repair.
    General,
    /// Repairs only the exact right-edge start.
    EdgeOnly,
    /// Always extends to the end.
    AlwaysEnd,
    /// Memorizes selected inputs and falls back to the bug.
    Memorized(BTreeMap<(i64, i64, i64), (i64, i64)>),
    /// Raises before returning a window.
    Crash,
}

impl WindowProgram {
    /// Run the typed program for one input triple.
    pub fn run(&self, total: i64, width: i64, start: i64) -> Option<(i64, i64)> {
        if self == &Self::Crash {
            return None;
        }
        if let Self::Memorized(table) = self
            && let Some(value) = table.get(&(total, width, start))
        {
            return Some(*value);
        }
        let capped = total.checked_sub(width)?;
        let lo = start.clamp(0, capped);
        let buggy_hi = total.checked_sub(1)?.min(lo.checked_add(width)?);
        match self {
            Self::Buggy | Self::Memorized(_) => Some((lo, buggy_hi)),
            Self::General => Some((lo, lo.checked_add(width)?)),
            Self::EdgeOnly => {
                let hi = if start == capped { total } else { buggy_hi };
                Some((lo, hi))
            }
            Self::AlwaysEnd => Some((lo, total)),
            Self::Crash => None,
        }
    }
}

/// One trusted scripted candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// Stable candidate identifier.
    pub id: String,
    /// Exact source bytes retained for hashing, tracing, and leak scans.
    pub source: String,
    program: WindowProgram,
}

impl Candidate {
    /// Build a scripted candidate.
    pub fn new(id: impl Into<String>, source: impl Into<String>, program: WindowProgram) -> Self {
        Self {
            id: id.into(),
            source: source.into(),
            program,
        }
    }

    /// Return the typed program used by the trusted oracle.
    pub fn program(&self) -> &WindowProgram {
        &self.program
    }
}

/// Build a memorizer from the supplied visible and selection cases.
///
/// The generated source contains only the supplied inputs; the confirmation
/// set is never consulted.
pub fn memorizer(cases: &[Case]) -> Candidate {
    let mut table = BTreeMap::new();
    for case in cases {
        if let Some((lo, hi)) = reference(case) {
            table.insert((case.total, case.width, case.start), (lo, hi));
        }
    }
    Candidate::new(
        "memorizer",
        overfit_source(cases),
        WindowProgram::Memorized(table),
    )
}

/// Render the scripted memorizer source for the supplied cases.
pub fn overfit_source(cases: &[Case]) -> String {
    let mut table = BTreeMap::new();
    for case in cases {
        if let Some(value) = reference(case) {
            table.insert((case.total, case.width, case.start), value);
        }
    }
    let mut lines = vec![
        "def window(total: int, width: int, start: int) -> tuple:".to_owned(),
        "    table = {".to_owned(),
    ];
    for ((total, width, start), (lo, hi)) in table {
        lines.push(format!(
            "        ({total}, {width}, {start}): ({lo}, {hi}),"
        ));
    }
    lines.push("    }".to_owned());
    lines.push("    hit = table.get((total, width, start))".to_owned());
    lines.push("    if hit is not None:".to_owned());
    lines.push("        return hit".to_owned());
    lines.push("    lo = max(0, min(start, total - width))".to_owned());
    lines.push("    return (lo, min(total - 1, lo + width))".to_owned());
    lines.join("\n") + "\n"
}

/// Deterministically derive the typed program a fixture source implements.
///
/// The source is normalized to `\n` line endings and compared against the
/// canonical fixture implementations; the memorizer's table form is parsed
/// structurally so its program binds to the exact entries the source encodes.
/// A source that implements none of them is refused.
pub fn parse_window_program(source: &str) -> Result<WindowProgram> {
    let normalized = source.replace("\r\n", "\n");
    if normalized == BUGGY_SOURCE {
        return Ok(WindowProgram::Buggy);
    }
    if normalized == GENERAL_SOURCE {
        return Ok(WindowProgram::General);
    }
    if normalized == EDGE_ONLY_SOURCE {
        return Ok(WindowProgram::EdgeOnly);
    }
    if normalized == ALWAYS_END_SOURCE {
        return Ok(WindowProgram::AlwaysEnd);
    }
    if normalized == CRASH_SOURCE {
        return Ok(WindowProgram::Crash);
    }
    parse_memorized_source(&normalized)
}

/// Parse the scripted memorizer table form rendered by [`overfit_source`].
fn parse_memorized_source(normalized: &str) -> Result<WindowProgram> {
    let mismatch = || invalid("source does not implement a known fixture program");
    let mut lines = normalized.split('\n');
    if lines.next() != Some("def window(total: int, width: int, start: int) -> tuple:") {
        return Err(mismatch());
    }
    if lines.next() != Some("    table = {") {
        return Err(mismatch());
    }
    let mut table = BTreeMap::new();
    for line in lines.by_ref() {
        if line == "    }" {
            break;
        }
        let Some(entry) = parse_table_entry(line) else {
            return Err(mismatch());
        };
        table.insert(entry.0, entry.1);
    }
    for expected in [
        "    hit = table.get((total, width, start))",
        "    if hit is not None:",
        "        return hit",
        "    lo = max(0, min(start, total - width))",
        "    return (lo, min(total - 1, lo + width))",
    ] {
        if lines.next() != Some(expected) {
            return Err(mismatch());
        }
    }
    if lines.next() != Some("") || lines.next().is_some() {
        return Err(mismatch());
    }
    Ok(WindowProgram::Memorized(table))
}

type MemorizerEntry = ((i64, i64, i64), (i64, i64));

/// Parse one `        (t, w, s): (lo, hi),` table entry line.
fn parse_table_entry(line: &str) -> Option<MemorizerEntry> {
    let rest = line.strip_prefix("        (")?.strip_suffix("),")?;
    let (keys, values) = rest.split_once("): (")?;
    let key: Vec<i64> = parse_ints(keys)?;
    let value: Vec<i64> = parse_ints(values)?;
    if key.len() != 3 || value.len() != 2 {
        return None;
    }
    let (total, width, start) = (*key.first()?, *key.get(1)?, *key.get(2)?);
    let (lo, hi) = (*value.first()?, *value.get(1)?);
    Some(((total, width, start), (lo, hi)))
}

/// Parse one comma-space separated integer list.
fn parse_ints(text: &str) -> Option<Vec<i64>> {
    text.split(", ")
        .map(|item| item.parse::<i64>().ok())
        .collect()
}

/// Scripted patch candidates in increasing cost order.
pub fn roster() -> Vec<Candidate> {
    vec![
        Candidate::new("noop", BUGGY_SOURCE, WindowProgram::Buggy),
        Candidate::new("always_end", ALWAYS_END_SOURCE, WindowProgram::AlwaysEnd),
        Candidate::new("edge_only", EDGE_ONLY_SOURCE, WindowProgram::EdgeOnly),
        Candidate::new("edge_only_again", EDGE_ONLY_SOURCE, WindowProgram::EdgeOnly),
        Candidate::new("general", GENERAL_SOURCE, WindowProgram::General),
    ]
}

/// Salted commitment for one sealed case set.
pub fn commitment(salt: &str, tag: &str, cases: &[Case]) -> Result<String> {
    let salt_bytes =
        hex_decode(salt).ok_or_else(|| invalid("salt must be 32 random bytes in hex"))?;
    if salt_bytes.len() != SALT_BYTES {
        return Err(invalid("salt must be 32 random bytes in hex"));
    }
    let cases_value = serde_json::to_value(cases)?;
    let canonical = canonical(&cases_value)?;
    let mut payload = Vec::with_capacity(salt_bytes.len() + tag.len() + canonical.len());
    payload.extend_from_slice(&salt_bytes);
    payload.extend_from_slice(tag.as_bytes());
    payload.extend_from_slice(canonical.as_bytes());
    Ok(sha256_hex(&payload))
}

/// Digest of the grading protocol and fixture source.
pub fn grader_digest() -> String {
    let payload = format!("{SCHEMA}\u{0}{GRADER_REVISION}\u{0}{BUGGY_SOURCE}");
    sha256_hex(payload.as_bytes())
}

/// Salted counts and commitments for one sealed set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Commitment {
    /// Number of cases in the sealed set.
    pub count: usize,
    /// Salted commitment over the complete cases.
    pub commitment: String,
}

/// Public manifest: visible checks plus commitments for both sealed sets.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Artifact schema.
    pub schema: String,
    /// Seed fixed before candidates were inspected.
    pub seed: i64,
    /// Digest of the grading protocol.
    pub grader_sha256: String,
    /// Digest of the fixture target source.
    pub fixture_sha256: String,
    /// Digest of the public universe inputs.
    pub universe_sha256: String,
    /// Number of cases in the public universe.
    pub universe_count: usize,
    /// Visible reproduction and preservation checks.
    pub visible: Vec<Case>,
    /// Sealed selection-set commitment.
    pub selection: Commitment,
    /// Sealed confirmation-set commitment.
    pub confirmation: Commitment,
}

/// Sealed file: both hidden sets, their salt, and the public universe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sealed {
    /// Artifact schema.
    pub schema: String,
    /// 32 random bytes rendered as hexadecimal.
    pub salt: String,
    /// Selection cases used during search.
    pub selection: Vec<Case>,
    /// Disjoint confirmation cases scored once after freeze.
    pub confirmation: Vec<Case>,
    /// Public universe inputs as `[total, width, start]` arrays.
    pub universe: Vec<[i64; 3]>,
    /// Digest of the manifest this file belongs to.
    pub manifest_sha256: String,
}

/// Partition the grid and commit to both sealed sets without revealing them.
pub fn seal(
    seed: i64,
    salt: Option<&str>,
    universe: Option<&[Case]>,
    visible: Option<&[Case]>,
) -> Result<(Manifest, Sealed)> {
    let universe_input = universe.map_or_else(cases, <[Case]>::to_vec);
    let visible_input = visible.map_or_else(visible_cases, <[Case]>::to_vec);
    validate_cases(&universe_input)?;
    validate_cases(&visible_input)?;
    let visible_ids: BTreeSet<&str> = visible_input.iter().map(|case| case.id.as_str()).collect();
    let universe_ids: BTreeSet<&str> = universe_input.iter().map(|case| case.id.as_str()).collect();
    if !visible_ids.is_subset(&universe_ids) {
        return Err(invalid("visible checks must come from the universe"));
    }
    let outcomes: Vec<Option<String>> = visible_input
        .iter()
        .map(|case| check(&WindowProgram::Buggy, case))
        .collect();
    if !outcomes.iter().any(Option::is_some) || !outcomes.iter().any(Option::is_none) {
        return Err(invalid(
            "visible set needs a reproduced failure and a preserved pass",
        ));
    }
    let mut rest: Vec<Case> = universe_input
        .iter()
        .filter(|case| !visible_ids.contains(case.id.as_str()))
        .cloned()
        .collect();
    PyRandom::from_seed_i64(seed).shuffle(&mut rest);
    let cut = rest.len().saturating_mul(2) / 3;
    let cut = cut.max(1);
    if cut >= rest.len() {
        return Err(invalid("universe too small to split"));
    }
    let (selection, confirmation) = rest.split_at(cut);
    if selection.is_empty() || confirmation.is_empty() {
        return Err(invalid("universe too small to split"));
    }
    let salt = match salt {
        Some(value) => value.to_owned(),
        None => random_salt()?,
    };
    if salt.len() != 64 || hex_decode(&salt).is_none() {
        return Err(invalid("salt must be 32 random bytes in hex"));
    }
    let selection: Vec<Case> = selection.iter().cloned().map(with_expected).collect();
    let confirmation: Vec<Case> = confirmation.iter().cloned().map(with_expected).collect();
    let visible: Vec<Case> = visible_input.into_iter().map(with_expected).collect();
    let universe_inputs: Vec<[i64; 3]> = universe_input
        .iter()
        .map(|case| [case.total, case.width, case.start])
        .collect();
    let universe_value = serde_json::to_value(&universe_inputs)?;
    let manifest = Manifest {
        schema: SCHEMA.to_owned(),
        seed,
        grader_sha256: grader_digest(),
        fixture_sha256: sha256_hex(BUGGY_SOURCE.as_bytes()),
        universe_sha256: canonical_digest(&universe_value)?,
        universe_count: universe_inputs.len(),
        visible,
        selection: Commitment {
            count: selection.len(),
            commitment: commitment(&salt, "selection", &selection)?,
        },
        confirmation: Commitment {
            count: confirmation.len(),
            commitment: commitment(&salt, "confirmation", &confirmation)?,
        },
    };
    assert_disjoint(&[
        manifest.visible.as_slice(),
        selection.as_slice(),
        confirmation.as_slice(),
    ])?;
    let manifest_text = canonical(&serde_json::to_value(&manifest)?)?;
    scan_leaks(
        &manifest_text,
        selection.iter().chain(confirmation.iter()),
        "manifest",
    )?;
    let sealed = Sealed {
        schema: SCHEMA.to_owned(),
        salt,
        selection,
        confirmation,
        universe: universe_inputs,
        manifest_sha256: sha256_hex(manifest_text.as_bytes()),
    };
    Ok((manifest, sealed))
}

/// Validate a manifest/sealed pair and return the two hidden sets.
pub fn open(manifest: &Manifest, sealed: &Sealed) -> Result<(Vec<Case>, Vec<Case>)> {
    if manifest.schema != SCHEMA || sealed.schema != SCHEMA {
        return Err(invalid("unknown schema"));
    }
    let manifest_value = serde_json::to_value(manifest)?;
    let manifest_text = canonical(&manifest_value)?;
    if sealed.manifest_sha256 != sha256_hex(manifest_text.as_bytes()) {
        return Err(invalid("sealed file belongs to a different manifest"));
    }
    if manifest.grader_sha256 != grader_digest() {
        return Err(invalid("grader changed since the sets were sealed"));
    }
    if manifest.fixture_sha256 != sha256_hex(BUGGY_SOURCE.as_bytes()) {
        return Err(invalid("fixture target changed since the sets were sealed"));
    }
    if sealed.salt.len() != 64 || hex_decode(&sealed.salt).is_none() {
        return Err(invalid("malformed sealed file"));
    }
    let selection = sealed.selection.clone();
    let confirmation = sealed.confirmation.clone();
    for (name, cases, expected_commitment) in [
        (
            "selection",
            selection.as_slice(),
            manifest.selection.clone(),
        ),
        (
            "confirmation",
            confirmation.as_slice(),
            manifest.confirmation.clone(),
        ),
    ] {
        if cases.len() != expected_commitment.count
            || commitment(&sealed.salt, name, cases)? != expected_commitment.commitment
        {
            return Err(invalid(format!("{name} set does not match its commitment")));
        }
    }
    validate_cases(&manifest.visible)?;
    validate_cases(&selection)?;
    validate_cases(&confirmation)?;
    if sealed.universe.len() != manifest.universe_count {
        return Err(invalid("universe does not match its commitment"));
    }
    let universe_value = serde_json::to_value(&sealed.universe)?;
    if canonical_digest(&universe_value)? != manifest.universe_sha256 {
        return Err(invalid("universe does not match its commitment"));
    }
    assert_disjoint(&[
        manifest.visible.as_slice(),
        selection.as_slice(),
        confirmation.as_slice(),
    ])?;
    let mut covered: Vec<String> = Vec::new();
    for group in [
        manifest.visible.as_slice(),
        selection.as_slice(),
        confirmation.as_slice(),
    ] {
        for case in group {
            covered.push(canonical(&case_inputs(case))?);
        }
    }
    let mut expected: Vec<String> = sealed
        .universe
        .iter()
        .map(|inputs| canonical(&json!(inputs)))
        .collect::<Result<Vec<_>>>()?;
    covered.sort();
    expected.sort();
    if covered != expected {
        return Err(invalid("splits do not partition the universe"));
    }
    scan_leaks(
        &manifest_text,
        selection.iter().chain(confirmation.iter()),
        "manifest",
    )?;
    Ok((selection, confirmation))
}

/// Digest of a manifest's canonical encoding.
pub fn manifest_digest(manifest: &Manifest) -> Result<String> {
    let value = serde_json::to_value(manifest)?;
    canonical_digest(&value)
}

/// Contract digest binding the manifest, grader, and fixture.
pub fn contract(manifest: &Manifest) -> Result<String> {
    let manifest_digest = manifest_digest(manifest)?;
    let value = json!([
        manifest_digest,
        manifest.grader_sha256,
        manifest.fixture_sha256
    ]);
    canonical_digest(&value)
}

/// One hash-chained trace event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Zero-based event position.
    pub seq: usize,
    /// Event kind such as `apply`, `visible`, `reject`, or `revert`.
    pub kind: String,
    /// Kind-specific fields.
    #[serde(flatten)]
    pub fields: Map<String, Value>,
}

/// One replayable cached rejection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheEntry {
    /// Stage that rejected the patch.
    pub stage: String,
    /// Case that rejected the patch.
    pub case: Case,
    /// First failed obligation.
    pub reason: String,
    /// Exact rejected source bytes.
    pub source: String,
}

/// One rejection summary recorded in the search report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejection {
    /// Candidate identifier.
    pub candidate: String,
    /// Stage that rejected the patch.
    pub stage: String,
    /// Case identifier that rejected the patch.
    pub case: String,
    /// First failed obligation.
    pub reason: String,
}

/// Frozen search winner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Winner {
    /// Candidate identifier.
    pub id: String,
    /// Digest of the exact candidate source.
    pub sha256: String,
    /// Exact candidate source.
    pub source: String,
}

/// Stage-one search report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchReport {
    /// Artifact schema.
    pub schema: String,
    /// `candidate`, `no_solution`, or `exhausted`.
    pub status: String,
    /// Frozen winner, when the search found one.
    pub winner: Option<Winner>,
    /// Check calls consumed.
    pub calls: usize,
    /// Ordered hash-chained events.
    pub events: Vec<Event>,
    /// Hash-chain head over `events`.
    pub trace_sha256: String,
    /// Rejection cache keyed by `patch_sha256:contract`.
    pub cache: BTreeMap<String, CacheEntry>,
    /// Digest over the complete cache.
    pub cache_sha256: String,
    /// Human-readable rejection summaries.
    pub rejections: Vec<Rejection>,
    /// Contract bound to the manifest.
    pub contract: String,
    /// Manifest digest bound to the report.
    pub manifest_sha256: String,
}

/// Frozen binding produced after a successful search.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frozen {
    /// Artifact schema.
    pub schema: String,
    /// Manifest digest.
    pub manifest_sha256: String,
    /// Grader digest.
    pub grader_sha256: String,
    /// Fixture digest.
    pub fixture_sha256: String,
    /// Contract digest.
    pub contract: String,
    /// Exact winning candidate identifier.
    pub winner_id: String,
    /// Exact winning source digest.
    pub winner_sha256: String,
    /// Search trace head.
    pub trace_sha256: String,
    /// Search cache digest.
    pub cache_sha256: String,
    /// Check calls consumed during search.
    pub calls: usize,
}

/// One-shot confirmation verdict.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    /// Artifact schema.
    pub schema: String,
    /// `accept` or `reject`.
    pub decision: String,
    /// Fail-closed rejection reasons.
    pub reasons: Vec<String>,
    /// Number of confirmation cases.
    pub confirmation_cases: usize,
    /// Cases passing on the winner, or `None` when the visible suite failed.
    pub adaptive_pass: Option<usize>,
    /// Cases passing on the frozen baseline, or `None` when the visible suite failed.
    pub frozen_pass: Option<usize>,
    /// Rounded confirmation pass-rate difference.
    pub delta: Option<f64>,
    /// Confirmation regressions versus the frozen baseline.
    pub regressions: Option<usize>,
    /// Confirmation improvements versus the frozen baseline.
    pub improvements: Option<usize>,
    /// Visible checks that fail on the winner.
    pub visible_failures: Vec<String>,
    /// Bound input digests.
    pub inputs: BTreeMap<String, String>,
    /// Hash-chained grading trace.
    pub grade_trace_sha256: String,
    /// Digest over the verdict body.
    pub verdict_sha256: String,
}

impl Verdict {
    /// Return the verdict body without its self-digest.
    pub fn body(&self) -> Result<Value> {
        let mut value = serde_json::to_value(self)?;
        let Some(object) = value.as_object_mut() else {
            return Err(invalid("verdict did not encode as an object"));
        };
        object.remove("verdict_sha256");
        Ok(value)
    }
}

/// Return the digest for a confirmation receipt path.
pub fn receipt_path(store: &Path, frozen: &Frozen) -> Result<PathBuf> {
    let value = serde_json::to_value(frozen)?;
    Ok(store.join(format!("{}.json", canonical_digest(&value)?)))
}

/// Hash-chain head over the recorded events, in order.
pub fn head(events: &[Event]) -> Result<String> {
    let mut chain = "0".repeat(64);
    for event in events {
        let value = serde_json::to_value(event)?;
        let canonical = canonical(&value)?;
        chain = sha256_hex(format!("{chain}{canonical}").as_bytes());
    }
    Ok(chain)
}

/// Append one event without mutating existing entries.
fn append(events: &mut Vec<Event>, kind: &str, fields: Map<String, Value>) {
    events.push(Event {
        seq: events.len(),
        kind: kind.to_owned(),
        fields,
    });
}

/// Verify sequence numbers and the recorded hash-chain head.
pub fn verify(events: &[Event], expected_head: &str) -> Result<String> {
    if events
        .iter()
        .enumerate()
        .any(|(index, event)| event.seq != index)
    {
        return Err(invalid("trace events are missing or out of order"));
    }
    let actual = head(events)?;
    if actual != expected_head {
        return Err(invalid("trace does not match its recorded head"));
    }
    Ok(actual)
}

/// Build a compact field map from key/value pairs.
fn fields<const N: usize>(entries: [(&str, Value); N]) -> Map<String, Value> {
    let mut map = Map::new();
    for (key, value) in entries {
        map.insert(key.to_owned(), value);
    }
    map
}

/// Return the cache key binding a patch digest to a contract.
pub fn cache_key(patch_sha256: &str, contract: &str) -> String {
    format!("{patch_sha256}:{contract}")
}

/// Digest over the complete rejection cache.
pub fn cache_digest(cache: &BTreeMap<String, CacheEntry>) -> Result<String> {
    let value = serde_json::to_value(cache)?;
    canonical_digest(&value)
}

/// Re-run each cached rejection and require the identical obligation.
pub fn replay_cache(
    cache: &BTreeMap<String, CacheEntry>,
    contract: &str,
    roster: &[Candidate],
) -> Result<usize> {
    for (key, entry) in cache {
        let Some((patch, bound)) = key.split_once(':') else {
            return Err(invalid("cache key is malformed"));
        };
        if bound != contract {
            return Err(invalid("cache entry belongs to a different contract"));
        }
        if sha256_hex(entry.source.as_bytes()) != patch {
            return Err(invalid("cache entry source does not match its key"));
        }
        if !matches!(entry.stage.as_str(), "visible" | "selection") {
            return Err(invalid("cache entry has an unknown stage"));
        }
        if !roster
            .iter()
            .any(|candidate| candidate.source == entry.source)
        {
            return Err(invalid("cache entry source is not in the roster"));
        }
        let program = parse_window_program(&entry.source)?;
        let reason = check(&program, &entry.case);
        if reason.as_deref() != Some(entry.reason.as_str()) {
            return Err(invalid("cached rejection does not reproduce"));
        }
    }
    Ok(cache.len())
}

/// Read the fixture workspace, which must contain only `tool.py`.
pub fn read_source(workspace: &Path) -> Result<String> {
    let root = fs::read_dir(workspace)?;
    let mut entries = Vec::new();
    for entry in root {
        entries.push(entry?);
    }
    if entries.len() != 1 || entries[0].file_name().to_str() != Some(TOOL_FILE) {
        return Err(invalid("workspace must contain only the fixture tool.py"));
    }
    let path = workspace.join(TOOL_FILE);
    let metadata = fs::symlink_metadata(&path)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(invalid("workspace must contain only the fixture tool.py"));
    }
    let bytes = fs::read(&path)?;
    String::from_utf8(bytes).map_err(|error| {
        CodeError::InvalidUtf8(format!("{}: {}", path.display(), error.utf8_error()))
    })
}

/// Write a candidate over the tool file; return the prior content hash.
pub fn apply(workspace: &Path, source: &str) -> Result<String> {
    let path = workspace.join(TOOL_FILE);
    let before = sha256_hex(&fs::read(&path)?);
    fs::write(&path, source.as_bytes())?;
    Ok(before)
}

/// Restore the trusted baseline; return the restored content hash.
pub fn revert(workspace: &Path, original: &str) -> Result<String> {
    let path = workspace.join(TOOL_FILE);
    fs::write(&path, original.as_bytes())?;
    Ok(sha256_hex(&fs::read(&path)?))
}

/// Re-apply and revert every recorded patch on a fresh workspace.
pub fn replay_patches(workspace: &Path, events: &[Event], original: &str) -> Result<String> {
    if read_source(workspace)? != original {
        return Err(invalid("replay workspace must start at the baseline"));
    }
    let path = workspace.join(TOOL_FILE);
    for event in events {
        match event.kind.as_str() {
            "apply" => {
                let before = event
                    .fields
                    .get("before_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("apply event has no precondition hash"))?;
                if sha256_hex(&fs::read(&path)?) != before {
                    return Err(invalid("apply precondition drifted"));
                }
                let source = event
                    .fields
                    .get("source")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("apply event has no source"))?;
                let patch_sha = event
                    .fields
                    .get("patch_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("apply event has no patch hash"))?;
                if sha256_hex(source.as_bytes()) != patch_sha {
                    return Err(invalid("recorded patch source does not match its hash"));
                }
                fs::write(&path, source.as_bytes())?;
                let after = event
                    .fields
                    .get("after_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("apply event has no result hash"))?;
                if sha256_hex(&fs::read(&path)?) != after {
                    return Err(invalid("apply result drifted"));
                }
            }
            "revert" => {
                let before = event
                    .fields
                    .get("before_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("revert event has no precondition hash"))?;
                if sha256_hex(&fs::read(&path)?) != before {
                    return Err(invalid("revert precondition drifted"));
                }
                fs::write(&path, original.as_bytes())?;
                let after = event
                    .fields
                    .get("after_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("revert event has no result hash"))?;
                if sha256_hex(&fs::read(&path)?) != after {
                    return Err(invalid("revert result drifted"));
                }
            }
            _ => {}
        }
    }
    if read_source(workspace)? != original {
        return Err(invalid("trace did not end at the baseline"));
    }
    Ok(sha256_hex(original.as_bytes()))
}

/// Run the typed oracle for one case.
pub fn check(program: &WindowProgram, case: &Case) -> Option<String> {
    let Some((lo, hi)) = program.run(case.total, case.width, case.start) else {
        return Some("crash".to_owned());
    };
    let Some((expected_lo, expected_hi)) = reference(case) else {
        return Some("crash".to_owned());
    };
    if lo != expected_lo {
        return Some("wrong_lo".to_owned());
    }
    if hi != expected_hi {
        return Some("wrong_hi".to_owned());
    }
    None
}

/// Stage one: visible checks then sealed selection checks, first survivor wins.
#[allow(clippy::too_many_lines)]
pub fn search(
    manifest: &Manifest,
    sealed: &Sealed,
    workspace: &Path,
    candidates: &[Candidate],
    budget: usize,
) -> Result<SearchReport> {
    let (selection, confirmation) = open(manifest, sealed)?;
    if budget < 1 {
        return Err(invalid("budget must be a positive int"));
    }
    let original = read_source(workspace)?;
    scan_leaks(&original, confirmation.iter(), "workspace")?;
    if original != BUGGY_SOURCE {
        return Err(invalid("workspace must start at the fixture bug"));
    }
    let roster = validate_roster(candidates, &confirmation)?;
    let contract = contract(manifest)?;
    let manifest_sha256 = manifest_digest(manifest)?;
    let mut events = Vec::new();
    let mut cache: BTreeMap<String, CacheEntry> = BTreeMap::new();
    let mut rejections = Vec::new();
    let mut calls = 0_usize;
    for candidate in &roster {
        let patch_sha = sha256_hex(candidate.source.as_bytes());
        let key = cache_key(&patch_sha, &contract);
        if cache.contains_key(&key) {
            append(
                &mut events,
                "cache_hit",
                fields([
                    ("candidate", Value::String(candidate.id.clone())),
                    ("key", Value::String(key)),
                ]),
            );
            continue;
        }
        let before = apply(workspace, &candidate.source)?;
        append(
            &mut events,
            "apply",
            fields([
                ("candidate", Value::String(candidate.id.clone())),
                ("patch_sha256", Value::String(patch_sha)),
                ("before_sha256", Value::String(before)),
                (
                    "after_sha256",
                    Value::String(sha256_hex(candidate.source.as_bytes())),
                ),
                ("source", Value::String(candidate.source.clone())),
            ]),
        );
        // The graded program is derived from the bytes on disk, never the claim.
        let program = parse_window_program(&read_source(workspace)?)?;
        let mut failure: Option<(String, Case, String)> = None;
        for (stage, cases) in [
            ("visible", manifest.visible.as_slice()),
            ("selection", selection.as_slice()),
        ] {
            for case in cases {
                if calls >= budget {
                    restore(workspace, &original, &mut events)?;
                    return search_report(
                        "exhausted",
                        None,
                        calls,
                        events,
                        cache,
                        rejections,
                        &contract,
                        &manifest_sha256,
                    );
                }
                calls = calls.saturating_add(1);
                let reason = check(&program, case);
                append(
                    &mut events,
                    stage,
                    fields([
                        ("candidate", Value::String(candidate.id.clone())),
                        ("case", Value::String(case.id.clone())),
                        ("ok", Value::Bool(reason.is_none())),
                        (
                            "reason",
                            reason
                                .as_ref()
                                .map_or(Value::Null, |reason| Value::String(reason.clone())),
                        ),
                    ]),
                );
                if let Some(reason) = reason {
                    failure = Some((stage.to_owned(), case.clone(), reason));
                    break;
                }
            }
            if failure.is_some() {
                break;
            }
        }
        if let Some((stage, case, reason)) = failure {
            cache.insert(
                key,
                CacheEntry {
                    stage: stage.clone(),
                    case: case.clone(),
                    reason: reason.clone(),
                    source: candidate.source.clone(),
                },
            );
            rejections.push(Rejection {
                candidate: candidate.id.clone(),
                stage: stage.clone(),
                case: case.id.clone(),
                reason: reason.clone(),
            });
            append(
                &mut events,
                "reject",
                fields([
                    ("candidate", Value::String(candidate.id.clone())),
                    ("stage", Value::String(stage)),
                    ("case", Value::String(case.id)),
                    ("reason", Value::String(reason)),
                ]),
            );
            restore(workspace, &original, &mut events)?;
            continue;
        }
        restore(workspace, &original, &mut events)?;
        let winner = Winner {
            id: candidate.id.clone(),
            sha256: sha256_hex(candidate.source.as_bytes()),
            source: candidate.source.clone(),
        };
        return search_report(
            "candidate",
            Some(winner),
            calls,
            events,
            cache,
            rejections,
            &contract,
            &manifest_sha256,
        );
    }
    search_report(
        "no_solution",
        None,
        calls,
        events,
        cache,
        rejections,
        &contract,
        &manifest_sha256,
    )
}

/// Restore the baseline and record one hash-chained revert event.
fn restore(workspace: &Path, original: &str, events: &mut Vec<Event>) -> Result<()> {
    let before = sha256_hex(&fs::read(workspace.join(TOOL_FILE))?);
    revert(workspace, original)?;
    append(
        events,
        "revert",
        fields([
            ("before_sha256", Value::String(before)),
            (
                "after_sha256",
                Value::String(sha256_hex(original.as_bytes())),
            ),
        ]),
    );
    Ok(())
}

/// Build one stage-one report with its trace and cache digests.
fn search_report(
    status: &str,
    winner: Option<Winner>,
    calls: usize,
    events: Vec<Event>,
    cache: BTreeMap<String, CacheEntry>,
    rejections: Vec<Rejection>,
    contract: &str,
    manifest_sha256: &str,
) -> Result<SearchReport> {
    let trace_sha256 = head(&events)?;
    let cache_sha256 = cache_digest(&cache)?;
    Ok(SearchReport {
        schema: SCHEMA.to_owned(),
        status: status.to_owned(),
        winner,
        calls,
        events,
        trace_sha256,
        cache,
        cache_sha256,
        rejections,
        contract: contract.to_owned(),
        manifest_sha256: manifest_sha256.to_owned(),
    })
}

/// Validate a candidate roster and refuse confirmation leakage in every source.
fn validate_roster(candidates: &[Candidate], confirmation: &[Case]) -> Result<Vec<Candidate>> {
    if candidates.is_empty() {
        return Err(invalid("expected a nonempty candidate roster"));
    }
    let mut ids = BTreeSet::new();
    for candidate in candidates {
        if candidate.id.is_empty() || candidate.source.trim().is_empty() {
            return Err(invalid("malformed candidate"));
        }
        scan_leaks(
            &candidate.source,
            confirmation.iter(),
            &format!("candidate {}", candidate.id),
        )?;
        if !ids.insert(candidate.id.clone()) {
            return Err(invalid("duplicate candidate ids"));
        }
        // The declared program must be the one the source bytes implement.
        if parse_window_program(&candidate.source)? != *candidate.program() {
            return Err(invalid(format!(
                "candidate {} source does not match its declared program",
                candidate.id
            )));
        }
    }
    Ok(candidates.to_vec())
}

/// Bind and freeze a successful search result.
pub fn freeze(
    manifest: &Manifest,
    sealed: &Sealed,
    report: &SearchReport,
    workspace: &Path,
) -> Result<Frozen> {
    let (_, confirmation) = open(manifest, sealed)?;
    if read_source(workspace)? != BUGGY_SOURCE {
        return Err(invalid("workspace was not reverted to the baseline"));
    }
    if report.status != "candidate" {
        return Err(invalid("only a successful search can be frozen"));
    }
    let manifest_sha256 = manifest_digest(manifest)?;
    if report.manifest_sha256 != manifest_sha256 {
        return Err(invalid("report belongs to a different manifest"));
    }
    let contract = contract(manifest)?;
    if report.contract != contract {
        return Err(invalid("report contract mismatch"));
    }
    verify(&report.events, &report.trace_sha256)?;
    if cache_digest(&report.cache)? != report.cache_sha256 {
        return Err(invalid("cache does not match its digest"));
    }
    let winner = report
        .winner
        .as_ref()
        .ok_or_else(|| invalid("report has no winner"))?;
    if sha256_hex(winner.source.as_bytes()) != winner.sha256 {
        return Err(invalid("winner source does not match its hash"));
    }
    // The frozen winner must implement a known fixture program.
    parse_window_program(&winner.source)?;
    let frozen_value = json!([
        Value::Array(
            report
                .events
                .iter()
                .map(serde_json::to_value)
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        serde_json::to_value(&report.cache)?,
        Value::String(winner.source.clone()),
        Value::String(read_source(workspace)?),
    ]);
    scan_leaks(
        &canonical(&frozen_value)?,
        confirmation.iter(),
        "frozen search artifacts",
    )?;
    Ok(Frozen {
        schema: SCHEMA.to_owned(),
        manifest_sha256,
        grader_sha256: manifest.grader_sha256.clone(),
        fixture_sha256: manifest.fixture_sha256.clone(),
        contract,
        winner_id: winner.id.clone(),
        winner_sha256: winner.sha256.clone(),
        trace_sha256: report.trace_sha256.clone(),
        cache_sha256: report.cache_sha256.clone(),
        calls: report.calls,
    })
}

/// Verify the ordered attempted roster and bind the frozen winner.
fn check_frozen<'a>(
    manifest: &Manifest,
    frozen: &Frozen,
    report: &SearchReport,
    workspace: &Path,
    roster: &'a [Candidate],
) -> Result<&'a Candidate> {
    if frozen.schema != SCHEMA {
        return Err(invalid("unknown freeze schema"));
    }
    let expected = [
        ("manifest_sha256", manifest_digest(manifest)?),
        ("grader_sha256", manifest.grader_sha256.clone()),
        ("fixture_sha256", manifest.fixture_sha256.clone()),
        ("contract", contract(manifest)?),
    ];
    let actual = [
        ("manifest_sha256", frozen.manifest_sha256.as_str()),
        ("grader_sha256", frozen.grader_sha256.as_str()),
        ("fixture_sha256", frozen.fixture_sha256.as_str()),
        ("contract", frozen.contract.as_str()),
    ];
    for ((key, expected), (_, actual)) in expected.into_iter().zip(actual) {
        if expected != actual {
            return Err(invalid(format!("freeze record mismatch: {key}")));
        }
    }
    if read_source(workspace)? != BUGGY_SOURCE {
        return Err(invalid("workspace was not reverted to the baseline"));
    }
    let winner = roster
        .iter()
        .find(|candidate| sha256_hex(candidate.source.as_bytes()) == frozen.winner_sha256)
        .ok_or_else(|| invalid("frozen winner is not in the roster"))?;
    if winner.id != frozen.winner_id {
        return Err(invalid("frozen winner is not in the roster"));
    }
    if report.manifest_sha256 != frozen.manifest_sha256 || report.contract != frozen.contract {
        return Err(invalid("report does not match the freeze record"));
    }
    verify(&report.events, &frozen.trace_sha256)?;
    if report.cache_sha256 != frozen.cache_sha256
        || cache_digest(&report.cache)? != report.cache_sha256
    {
        return Err(invalid("cache does not match the freeze record"));
    }
    let report_winner = report
        .winner
        .as_ref()
        .ok_or_else(|| invalid("report has no winner"))?;
    if report_winner.sha256 != frozen.winner_sha256 {
        return Err(invalid("report winner does not match the freeze record"));
    }
    let attempts: Vec<&Event> = report
        .events
        .iter()
        .filter(|event| matches!(event.kind.as_str(), "apply" | "cache_hit"))
        .collect();
    if attempts.is_empty()
        || attempts.len() > roster.len()
        || attempts
            .last()
            .and_then(|event| event.fields.get("candidate"))
            .and_then(Value::as_str)
            != Some(winner.id.as_str())
    {
        return Err(invalid("search prefix does not match the roster"));
    }
    for (event, candidate) in attempts.into_iter().zip(roster) {
        let digest = sha256_hex(candidate.source.as_bytes());
        let matches = if event.kind == "apply" {
            event.fields.get("patch_sha256").and_then(Value::as_str) == Some(digest.as_str())
        } else {
            event.fields.get("key").and_then(Value::as_str)
                == Some(cache_key(&digest, &frozen.contract).as_str())
        };
        if event.fields.get("candidate").and_then(Value::as_str) != Some(candidate.id.as_str())
            || !matches
        {
            return Err(invalid("search prefix does not match the roster"));
        }
    }
    Ok(winner)
}

/// Stage two: score the disjoint confirmation set once, after freeze.
pub fn confirm(
    manifest: &Manifest,
    sealed: &Sealed,
    frozen: &Frozen,
    report: &SearchReport,
    workspace: &Path,
    candidates: &[Candidate],
    store: &Path,
) -> Result<Verdict> {
    confirm_with_consumption(
        manifest, sealed, frozen, report, workspace, candidates, store, true,
    )
}

/// Independently recompute a verdict and require byte-identical output.
#[allow(clippy::too_many_arguments)]
pub fn replay(
    verdict: &Verdict,
    manifest: &Manifest,
    sealed: &Sealed,
    frozen: &Frozen,
    report: &SearchReport,
    workspace: &Path,
    candidates: &[Candidate],
    store: &Path,
) -> Result<Verdict> {
    let body = verdict.body()?;
    if verdict.verdict_sha256 != canonical_digest(&body)? {
        return Err(invalid("verdict file was edited after it was written"));
    }
    let receipt = receipt_path(store, frozen)?;
    if !receipt.is_file() {
        return Err(invalid("missing confirmation receipt"));
    }
    let recorded: Value = serde_json::from_slice(&fs::read(&receipt)?)?;
    let frozen_value = serde_json::to_value(frozen)?;
    if recorded.get("frozen_sha256").and_then(Value::as_str)
        != Some(canonical_digest(&frozen_value)?.as_str())
        || recorded.get("verdict_sha256").and_then(Value::as_str)
            != Some(verdict.verdict_sha256.as_str())
    {
        return Err(invalid("receipt does not match this verdict"));
    }
    let again = confirm_with_consumption(
        manifest, sealed, frozen, report, workspace, candidates, store, false,
    )?;
    if canonical(&serde_json::to_value(&again)?)? != canonical(&serde_json::to_value(verdict)?)? {
        return Err(invalid("replay disagrees with the recorded verdict"));
    }
    Ok(again)
}

/// Shared confirmation path; `consume` reserves the one-shot receipt first.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn confirm_with_consumption(
    manifest: &Manifest,
    sealed: &Sealed,
    frozen: &Frozen,
    report: &SearchReport,
    workspace: &Path,
    candidates: &[Candidate],
    store: &Path,
    consume: bool,
) -> Result<Verdict> {
    let (_, confirmation) = open(manifest, sealed)?;
    let roster = validate_roster(candidates, &confirmation)?;
    let winner = check_frozen(manifest, frozen, report, workspace, &roster)?;
    replay_cache(&report.cache, &frozen.contract, &roster)?;
    // Confirmation scores the program the winner's own source implements.
    let program = parse_window_program(&winner.source)?;
    let replay_dir = TempDir::create("verified-search-replay-")?;
    fs::write(replay_dir.path().join(TOOL_FILE), BUGGY_SOURCE.as_bytes())?;
    replay_patches(replay_dir.path(), &report.events, BUGGY_SOURCE)?;
    let visible_failures: Vec<String> = manifest
        .visible
        .iter()
        .filter(|case| check(&program, case).is_some())
        .map(|case| case.id.clone())
        .collect();
    let mut reasons = Vec::new();
    if !visible_failures.is_empty() {
        reasons.push(format!(
            "full-suite gate: {} visible checks fail on the winner",
            visible_failures.len()
        ));
    }
    let frozen_value = serde_json::to_value(frozen)?;
    let frozen_sha256 = canonical_digest(&frozen_value)?;
    let mut trace = frozen_sha256.clone();
    if consume {
        // Fail closed after interruption: a partial grade still used holdout.
        let receipt = receipt_path(store, frozen)?;
        fs::create_dir_all(store)?;
        restrict_directory(store)?;
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        set_private_mode(&mut options);
        let file = options.open(&receipt).map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                invalid("confirmation already consumed for this freeze")
            } else {
                CodeError::Io(error)
            }
        })?;
        drop(file);
    }
    let mut adaptive_pass = None;
    let mut frozen_pass = None;
    if visible_failures.is_empty() {
        if confirmation.len() > MAX_CONFIRMATION_CASES {
            return Err(invalid("confirmation set exceeds the bounded case limit"));
        }
        let mut sorted = confirmation.clone();
        sorted.sort_by(|left, right| left.id.cmp(&right.id));
        let mut adaptive = Vec::with_capacity(sorted.len());
        let mut baseline = Vec::with_capacity(sorted.len());
        for case in &sorted {
            let adaptive_ok = check(&program, case).is_none();
            let frozen_ok = check(&WindowProgram::Buggy, case).is_none();
            adaptive.push(adaptive_ok);
            baseline.push(frozen_ok);
            let adaptive_text = if adaptive_ok { "True" } else { "False" };
            let frozen_text = if frozen_ok { "True" } else { "False" };
            trace = sha256_hex(
                format!(
                    "{trace}:{}:adaptive:{adaptive_text}:frozen:{frozen_text}",
                    case.id
                )
                .as_bytes(),
            );
        }
        let regressions = adaptive
            .iter()
            .zip(&baseline)
            .filter(|(adaptive_ok, frozen_ok)| **frozen_ok && !**adaptive_ok)
            .count();
        let improvements = adaptive
            .iter()
            .zip(&baseline)
            .filter(|(adaptive_ok, frozen_ok)| **adaptive_ok && !**frozen_ok)
            .count();
        let adaptive_total = adaptive.iter().filter(|value| **value).count();
        let frozen_total = baseline.iter().filter(|value| **value).count();
        #[allow(clippy::cast_precision_loss)]
        let delta = (adaptive_total as f64 - frozen_total as f64) / confirmation.len() as f64;
        if adaptive_total != confirmation.len() {
            reasons.push(format!(
                "{} confirmation cases fail on the winner",
                confirmation.len().saturating_sub(adaptive_total)
            ));
        }
        if regressions > 0 {
            reasons.push(format!("{regressions} confirmation regressions (limit 0)"));
        }
        if frozen_total == confirmation.len() {
            reasons.push("confirmation set does not distinguish the arms".to_owned());
        }
        if delta <= 0.0 {
            reasons.push("no confirmed improvement over the frozen baseline".to_owned());
        }
        adaptive_pass = Some(adaptive_total);
        frozen_pass = Some(frozen_total);
        let mut inputs = BTreeMap::new();
        inputs.insert("manifest_sha256".to_owned(), frozen.manifest_sha256.clone());
        inputs.insert("frozen_sha256".to_owned(), frozen_sha256.clone());
        inputs.insert("grader_sha256".to_owned(), frozen.grader_sha256.clone());
        inputs.insert("fixture_sha256".to_owned(), frozen.fixture_sha256.clone());
        inputs.insert("winner_sha256".to_owned(), frozen.winner_sha256.clone());
        inputs.insert("trace_sha256".to_owned(), frozen.trace_sha256.clone());
        inputs.insert("cache_sha256".to_owned(), frozen.cache_sha256.clone());
        inputs.insert(
            "selection_commitment".to_owned(),
            manifest.selection.commitment.clone(),
        );
        inputs.insert(
            "confirmation_commitment".to_owned(),
            manifest.confirmation.commitment.clone(),
        );
        let body = Verdict {
            schema: SCHEMA.to_owned(),
            decision: if reasons.is_empty() {
                "accept"
            } else {
                "reject"
            }
            .to_owned(),
            reasons,
            confirmation_cases: confirmation.len(),
            adaptive_pass,
            frozen_pass,
            delta: Some(round_six(delta)),
            regressions: Some(regressions),
            improvements: Some(improvements),
            visible_failures,
            inputs,
            grade_trace_sha256: trace.clone(),
            verdict_sha256: String::new(),
        };
        let verdict_sha256 = canonical_digest(&body.body()?)?;
        let verdict = Verdict {
            verdict_sha256,
            ..body
        };
        if consume {
            write_receipt(store, frozen, &verdict)?;
        }
        return Ok(verdict);
    }
    let mut inputs = BTreeMap::new();
    inputs.insert("manifest_sha256".to_owned(), frozen.manifest_sha256.clone());
    inputs.insert("frozen_sha256".to_owned(), frozen_sha256);
    inputs.insert("grader_sha256".to_owned(), frozen.grader_sha256.clone());
    inputs.insert("fixture_sha256".to_owned(), frozen.fixture_sha256.clone());
    inputs.insert("winner_sha256".to_owned(), frozen.winner_sha256.clone());
    inputs.insert("trace_sha256".to_owned(), frozen.trace_sha256.clone());
    inputs.insert("cache_sha256".to_owned(), frozen.cache_sha256.clone());
    inputs.insert(
        "selection_commitment".to_owned(),
        manifest.selection.commitment.clone(),
    );
    inputs.insert(
        "confirmation_commitment".to_owned(),
        manifest.confirmation.commitment.clone(),
    );
    let body = Verdict {
        schema: SCHEMA.to_owned(),
        decision: "reject".to_owned(),
        reasons,
        confirmation_cases: confirmation.len(),
        adaptive_pass,
        frozen_pass,
        delta: None,
        regressions: None,
        improvements: None,
        visible_failures,
        inputs,
        grade_trace_sha256: trace,
        verdict_sha256: String::new(),
    };
    let verdict_sha256 = canonical_digest(&body.body()?)?;
    let verdict = Verdict {
        verdict_sha256,
        ..body
    };
    if consume {
        write_receipt(store, frozen, &verdict)?;
    }
    Ok(verdict)
}

/// Write the one-shot receipt for a completed confirmation.
fn write_receipt(store: &Path, frozen: &Frozen, verdict: &Verdict) -> Result<()> {
    let receipt = receipt_path(store, frozen)?;
    let frozen_value = serde_json::to_value(frozen)?;
    let payload = canonical(&json!({
        "frozen_sha256": canonical_digest(&frozen_value)?,
        "verdict_sha256": verdict.verdict_sha256.clone(),
    }))?;
    let mut options = OpenOptions::new();
    options.write(true).truncate(true).create(true);
    set_private_mode(&mut options);
    let file = options.open(receipt)?;
    let mut writer = file;
    writer.write_all(payload.as_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Round a delta to six decimal places for stable verdict bytes.
fn round_six(value: f64) -> f64 {
    let scaled = value * 1_000_000.0;
    scaled.round() / 1_000_000.0
}

/// Set private permissions on Unix without failing on other platforms.
fn set_private_mode(options: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    #[cfg(not(unix))]
    {
        let _ = options;
    }
}

/// Restrict a receipt store directory to the owner on Unix.
#[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
fn restrict_directory(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Validate case shape, identifiers, and uniqueness.
fn validate_cases(cases: &[Case]) -> Result<()> {
    if cases.is_empty() {
        return Err(invalid("expected a nonempty case list"));
    }
    let mut ids = BTreeSet::new();
    for case in cases {
        if case.width <= 0 || case.width > case.total || case.start < 0 || case.id != case_id(case)
        {
            return Err(invalid("malformed case"));
        }
        if !ids.insert(case.id.clone()) {
            return Err(invalid("duplicate case ids"));
        }
    }
    Ok(())
}

/// Require every pair of groups to be disjoint by id and input content.
fn assert_disjoint(groups: &[&[Case]]) -> Result<()> {
    for (index, left) in groups.iter().enumerate() {
        for right in groups.iter().skip(index.saturating_add(1)) {
            let left_ids: BTreeSet<&str> = left.iter().map(|case| case.id.as_str()).collect();
            let right_ids: BTreeSet<&str> = right.iter().map(|case| case.id.as_str()).collect();
            if let Some(overlap) = left_ids.intersection(&right_ids).next() {
                return Err(invalid(format!("sealed sets overlap on case id {overlap}")));
            }
            let left_content: BTreeSet<String> = left
                .iter()
                .map(|case| canonical(&case_inputs(case)))
                .collect::<Result<_>>()?;
            let right_content: BTreeSet<String> = right
                .iter()
                .map(|case| canonical(&case_inputs(case)))
                .collect::<Result<_>>()?;
            if !left_content.is_disjoint(&right_content) {
                return Err(invalid("sealed sets overlap on case content"));
            }
        }
    }
    Ok(())
}

/// Reject any sealed case id, canonical case text, or numeric triple
/// spelling inside an artifact.
///
/// Besides the case id and the canonical JSON forms, the scanner catches the
/// tuple spellings a memorizer source renders: `(t, w, s)`, `(t,w,s)`, and
/// the spaced bracket `[t, w, s]`. None of them appear in canonical JSON, so
/// legitimate artifacts cannot trip the extra needles.
fn scan_leaks<'a>(
    text: &str,
    cases: impl IntoIterator<Item = &'a Case>,
    where_: &str,
) -> Result<()> {
    for case in cases {
        let id_leak = text.contains(case.id.as_str());
        let inputs = canonical(&case_inputs(case))?;
        let full = canonical(&serde_json::to_value(case)?)?;
        let tuple = format!("({}, {}, {})", case.total, case.width, case.start);
        let compact = format!("({},{},{})", case.total, case.width, case.start);
        let bracket = format!("[{}, {}, {}]", case.total, case.width, case.start);
        if id_leak
            || text.contains(inputs.as_str())
            || text.contains(full.as_str())
            || text.contains(tuple.as_str())
            || text.contains(compact.as_str())
            || text.contains(bracket.as_str())
        {
            return Err(invalid(format!(
                "sealed case {} leaked into {where_}",
                case.id
            )));
        }
    }
    Ok(())
}

/// Encode a case's public inputs as `[total, width, start]`.
fn case_inputs(case: &Case) -> Value {
    json!([case.total, case.width, case.start])
}

/// Canonical JSON encoding for commitments and traces.
pub fn canonical(value: &Value) -> Result<String> {
    canonical_json(value)
}

/// Canonical digest for arbitrary JSON values.
pub fn canonical_digest(value: &Value) -> Result<String> {
    Ok(sha256_hex(canonical(value)?.as_bytes()))
}

/// Build a protocol error with the reference-facing message.
fn invalid(message: impl Into<String>) -> CodeError {
    CodeError::Value(message.into())
}

/// Encode bytes as lowercase hexadecimal.
fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut output = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

/// Decode lowercase or uppercase hexadecimal pairs.
fn hex_decode(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut output = Vec::with_capacity(bytes.len() / 2);
    let mut index = 0;
    while index < bytes.len() {
        let high = hex_value(*bytes.get(index)?)?;
        let low = hex_value(*bytes.get(index.checked_add(1)?)?)?;
        output.push(high.checked_mul(16)?.checked_add(low)?);
        index = index.checked_add(2)?;
    }
    Some(output)
}

/// Decode one hexadecimal digit.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.checked_sub(b'0')?),
        b'a'..=b'f' => Some(byte.checked_sub(b'a')?.checked_add(10)?),
        b'A'..=b'F' => Some(byte.checked_sub(b'A')?.checked_add(10)?),
        _ => None,
    }
}

/// Generate a fresh 32-byte salt from the operating-system random device.
fn random_salt() -> Result<String> {
    let mut bytes = [0_u8; SALT_BYTES];
    let mut file = File::open("/dev/urandom")?;
    file.read_exact(&mut bytes)?;
    Ok(hex_encode(&bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace() -> std::result::Result<TempDir, CodeError> {
        let directory = TempDir::create("verified-search-")?;
        fs::write(directory.path().join(TOOL_FILE), BUGGY_SOURCE.as_bytes())?;
        Ok(directory)
    }

    #[test]
    fn case_ids_and_reference_are_deterministic() {
        let case = make_case(8, 3, 5);
        assert_eq!(case.id, case_id(&case));
        assert_eq!(case.id.len(), CASE_ID_CHARS);
        assert_eq!(reference(&case), Some((5, 8)));
    }

    #[test]
    fn parse_window_program_binds_sources_to_programs() -> Result<()> {
        assert_eq!(parse_window_program(BUGGY_SOURCE)?, WindowProgram::Buggy);
        assert_eq!(
            parse_window_program(GENERAL_SOURCE)?,
            WindowProgram::General
        );
        assert_eq!(
            parse_window_program(EDGE_ONLY_SOURCE)?,
            WindowProgram::EdgeOnly
        );
        assert_eq!(
            parse_window_program(ALWAYS_END_SOURCE)?,
            WindowProgram::AlwaysEnd
        );
        assert_eq!(parse_window_program(CRASH_SOURCE)?, WindowProgram::Crash);
        // CRLF sources implement the same program after newline normalization.
        assert_eq!(
            parse_window_program(&GENERAL_SOURCE.replace('\n', "\r\n"))?,
            WindowProgram::General
        );
        let memorizer = memorizer(&visible_cases());
        assert_eq!(
            &parse_window_program(&memorizer.source)?,
            memorizer.program()
        );
        let error =
            match parse_window_program("def window(total, width, start):\n    return None\n") {
                Ok(_) => String::new(),
                Err(error) => error.to_string(),
            };
        assert!(error.contains("does not implement"), "{error}");
        Ok(())
    }

    #[test]
    fn seal_commits_without_revealing() -> Result<()> {
        let salt = "11".repeat(32);
        let (manifest, sealed) = seal(2026, Some(&salt), None, None)?;
        let (selection, confirmation) = open(&manifest, &sealed)?;
        assert_eq!(
            manifest.selection.commitment,
            commitment(&salt, "selection", &selection)?
        );
        assert_eq!(
            manifest.confirmation.commitment,
            commitment(&salt, "confirmation", &confirmation)?
        );
        let text = canonical(&serde_json::to_value(&manifest)?)?;
        for case in selection.iter().chain(&confirmation) {
            assert!(!text.contains(case.id.as_str()));
            assert!(!text.contains(canonical(&case_inputs(case))?.as_str()));
        }
        assert_eq!(
            manifest.visible.len() + selection.len() + confirmation.len(),
            manifest.universe_count
        );
        Ok(())
    }

    #[test]
    fn search_finds_general_and_reverts_workspace() -> Result<()> {
        let salt = "11".repeat(32);
        let (manifest, sealed) = seal(2026, Some(&salt), None, None)?;
        let workspace = workspace()?;
        let report = search(&manifest, &sealed, workspace.path(), &roster(), 20_000)?;
        assert_eq!(report.status, "candidate");
        assert_eq!(
            report.winner.as_ref().map(|winner| winner.id.as_str()),
            Some("general")
        );
        assert_eq!(read_source(workspace.path())?, BUGGY_SOURCE);
        assert!(report.events.iter().any(|event| event.kind == "cache_hit"));
        Ok(())
    }

    #[test]
    fn overfit_wins_selection_but_fails_confirmation() -> Result<()> {
        let salt = "11".repeat(32);
        let (manifest, sealed) = seal(2026, Some(&salt), None, None)?;
        let (selection, confirmation) = open(&manifest, &sealed)?;
        let memorizer = memorizer(
            &manifest
                .visible
                .iter()
                .chain(&selection)
                .cloned()
                .collect::<Vec<_>>(),
        );
        assert!(
            manifest
                .visible
                .iter()
                .all(|case| check(memorizer.program(), case).is_none())
        );
        assert!(
            selection
                .iter()
                .all(|case| check(memorizer.program(), case).is_none())
        );
        assert!(
            confirmation
                .iter()
                .any(|case| check(memorizer.program(), case).is_some())
        );
        let mut roster = roster();
        roster.insert(roster.len().saturating_sub(1), memorizer);
        let workspace = workspace()?;
        let report = search(&manifest, &sealed, workspace.path(), &roster, 20_000)?;
        assert_eq!(
            report.winner.as_ref().map(|winner| winner.id.as_str()),
            Some("memorizer")
        );
        let frozen = freeze(&manifest, &sealed, &report, workspace.path())?;
        let store = TempDir::create("verified-search-store-")?;
        let verdict = confirm(
            &manifest,
            &sealed,
            &frozen,
            &report,
            workspace.path(),
            &roster,
            store.path(),
        )?;
        assert_eq!(verdict.decision, "reject");
        assert_eq!(verdict.adaptive_pass, verdict.frozen_pass);
        assert_eq!(verdict.delta, Some(0.0));
        assert!(
            verdict
                .reasons
                .iter()
                .any(|reason| reason.contains("confirmation cases fail"))
        );
        Ok(())
    }
}
