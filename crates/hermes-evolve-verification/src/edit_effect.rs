//! Recorded skill-edit effect against a repeat baseline and an unrelated edit.
//!
//! `edit-effect RESULTS --plan PLAN --texts TEXTS --plan-sha256 DIGEST` reads
//! recorded runs of four arms. It runs no model. Exit codes: 0 clears; 1 hold
//! or unknown; 2 refused.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_instruments::{is_python_word, push_python_casefold};
use hermes_evolve_stats::pair_gate::tail;
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Map, Value};

use crate::budget_quality::loss_bound;
use crate::error::{Result, VerificationError};
use crate::json::{DECIMAL_MARKER, is_sha256_str, strict_i64};
use crate::matched_baselines::SHARED;
use crate::unicode::is_python_whitespace;
use crate::util::{finite_f64_value, u64_value};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "recorded panel only; not permission to apply";
/// The three skill texts, in plan order.
pub const TEXTS: [&str; 3] = ["before", "edit", "noop"];
/// The four recorded arms, in their artifact-mapping order.
pub const ARMS: [&str; 4] = ["before", "reject", "noop", "edit"];
/// The control arms that must not share a planned change.
pub const CONTROLS: [&str; 2] = ["noop", "reject"];
/// The two kinds of intended change.
pub const CHANGES: [&str; 2] = ["acquire", "retire"];
/// Maximum number of distinct case families accepted in one plan.
pub const MAX_FAMILIES: usize = 2_048;
/// Maximum number of named cases accepted in one plan.
pub const MAX_TASKS: usize = 4_096;
/// Maximum number of result rows, and planned cells, accepted in one report.
pub const MAX_ROWS: usize = 262_144;
/// Maximum number of giveaway terms accepted in one plan.
pub const MAX_TERMS: usize = 256;
/// Maximum number of words accepted in one skill text before diffing.
pub const MAX_TEXT_WORDS: usize = 4_096;
/// Maximum bytes accepted in one skill text before diffing.
pub const MAX_TEXT_BYTES: usize = 512 * 1024;
/// Maximum word-pair product accepted by the sequence matcher.
pub const MAX_DIFF_CELLS: usize = 4_000_000;
/// Maximum number of words accepted in one giveaway term.
pub const MAX_TERM_WORDS: usize = 256;
/// Maximum bytes accepted in one giveaway term.
pub const MAX_TERM_BYTES: usize = 4 * 1024;
/// Consecutive words that count as copying the edit.
const RUN: usize = 8;
/// Arms in report order for the per-arm judgements.
const JUDGED_ARMS: [&str; 3] = ["edit", "noop", "reject"];
/// Exact plan fields.
const PLAN_FIELDS: [&str; 9] = [
    "tasks_sha256",
    "grader_sha256",
    "settings_sha256",
    "texts",
    "terms",
    "learned_from",
    "cases",
    "repeats",
    "comparisons",
];
/// Exact result fields.
const RESULTS_FIELDS: [&str; 4] = ["tasks_sha256", "grader_sha256", "settings_sha256", "rows"];
/// Exact case fields.
const CASE_FIELDS: [&str; 7] = [
    "family",
    "kind",
    "pair",
    "state_sha256",
    "intent_sha256",
    "old",
    "want",
];
/// Exact row fields.
const ROW_FIELDS: [&str; 6] = [
    "run",
    "arm",
    "case",
    "repeat",
    "artifact_sha256",
    "observed",
];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// Whether a plan key, run ID, arm, case or answer names something.
fn named(text: &str) -> bool {
    !text.chars().all(is_python_whitespace)
}

fn exact_fields(object: &Map<String, Value>, fields: &[&str], message: &str) -> Result<()> {
    if object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field)) {
        Ok(())
    } else {
        Err(value_error(message))
    }
}

/// Read a bounded list of distinct named strings.
fn names(value: &Value, message: &str, maximum: usize) -> Result<Vec<String>> {
    let items = value.as_array().ok_or_else(|| value_error(message))?;
    if items.len() > maximum {
        return Err(value_error(format!("{message}: more than {maximum} names")));
    }
    let mut seen = BTreeSet::new();
    let mut output = Vec::with_capacity(items.len());
    for item in items {
        let text = item
            .as_str()
            .filter(|text| named(text))
            .ok_or_else(|| value_error(message))?;
        if !seen.insert(text) {
            return Err(value_error(message));
        }
        output.push(text.to_owned());
    }
    Ok(output)
}

/// Read an exact integer in a closed range, rejecting booleans and floats.
fn count(value: Option<&Value>, low: i64, high: i64) -> Option<i64> {
    value
        .and_then(strict_i64)
        .filter(|count| (low..=high).contains(count))
}

/// Emit one folded word if it ended, refusing a word past the bound.
fn flush_word(
    words: &mut Vec<String>,
    current: &mut String,
    max_words: usize,
    label: &str,
) -> Result<()> {
    if current.is_empty() {
        return Ok(());
    }
    if words.len() == max_words {
        return Err(value_error(format!(
            "{label} has more than {max_words} words"
        )));
    }
    words.push(std::mem::take(current));
    Ok(())
}

/// Split text into folded word tokens the way Python's `\w+` does, bounded.
///
/// Each character is case folded into one reused buffer and streamed
/// through the word predicate, so the folded text is never materialised
/// and no more than `max_words` tokens are ever allocated. Text above
/// `max_bytes` bytes, or one word past `max_words` words, is refused
/// before those allocations can grow.
fn words_bounded(
    text: &str,
    max_words: usize,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<String>> {
    if text.len() > max_bytes {
        return Err(value_error(format!(
            "{label} has more than {max_bytes} bytes"
        )));
    }
    let mut words = Vec::new();
    let mut current = String::new();
    let mut folded = String::new();
    for character in text.chars() {
        folded.clear();
        push_python_casefold(character, &mut folded);
        for folded_character in folded.chars() {
            if is_python_word(folded_character) {
                current.push(folded_character);
            } else {
                flush_word(&mut words, &mut current, max_words, label)?;
            }
        }
    }
    flush_word(&mut words, &mut current, max_words, label)?;
    Ok(words)
}

/// Every run of `run` consecutive words, as a set.
fn word_runs(tokens: &[String], run: usize) -> BTreeSet<Vec<String>> {
    let mut runs = BTreeSet::new();
    if run == 0 || tokens.len() < run {
        return runs;
    }
    for start in 0..=(tokens.len() - run) {
        runs.insert(tokens[start..start + run].to_vec());
    }
    runs
}

/// The kind of a planned case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Acquire,
    Retire,
    Preserve,
}

impl Kind {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "acquire" => Some(Self::Acquire),
            "retire" => Some(Self::Retire),
            "preserve" => Some(Self::Preserve),
            _ => None,
        }
    }

    const fn is_change(self) -> bool {
        matches!(self, Self::Acquire | Self::Retire)
    }
}

/// One validated case.
struct Case {
    name: String,
    family: String,
    kind: Kind,
    state_sha256: String,
    old: Option<String>,
    want: String,
}

/// One validated plan.
struct Plan {
    texts: [String; 3],
    terms: Vec<String>,
    cases: Vec<Case>,
    case_index: BTreeMap<String, usize>,
    pairs: Vec<(String, (String, String))>,
    repeats: usize,
    comparisons: i64,
    families: usize,
}

/// Read and validate the three recorded text digests.
fn plan_texts(object: &Map<String, Value>) -> Result<[String; 3]> {
    let texts = object
        .get("texts")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs three different texts"))?;
    exact_fields(texts, &TEXTS, "plan needs three different texts")?;
    let mut digests: [String; 3] = std::array::from_fn(|_| String::new());
    let mut distinct = BTreeSet::new();
    for (index, arm) in TEXTS.iter().enumerate() {
        let digest = texts
            .get(*arm)
            .and_then(Value::as_str)
            .filter(|text| is_sha256_str(text))
            .ok_or_else(|| value_error("plan needs three different texts"))?;
        if !distinct.insert(digest) {
            return Err(value_error("plan needs three different texts"));
        }
        digest.clone_into(&mut digests[index]);
    }
    Ok(digests)
}

/// Read the plan's giveaway terms and require each to contain a word.
fn plan_terms(object: &Map<String, Value>) -> Result<Vec<String>> {
    let terms = names(
        object
            .get("terms")
            .ok_or_else(|| value_error("plan must name the edit's terms"))?,
        "plan must name the edit's terms",
        MAX_TERMS,
    )?;
    if terms.is_empty() {
        return Err(value_error("plan must name the edit's terms"));
    }
    for term in &terms {
        if words_bounded(term, MAX_TERM_WORDS, MAX_TERM_BYTES, "a term")?.is_empty() {
            return Err(value_error("plan must name the edit's terms"));
        }
    }
    Ok(terms)
}

/// One case read from the plan before family and pair bookkeeping.
struct CaseDraft {
    case: Case,
    pair: Option<String>,
    intent_sha256: String,
}

/// Read and validate one case, including the rule for its old answer.
fn read_case(name: &str, value: &Value, learned_from: &BTreeSet<String>) -> Result<CaseDraft> {
    let case = value
        .as_object()
        .ok_or_else(|| value_error("case has missing or extra fields"))?;
    exact_fields(case, &CASE_FIELDS, "case has missing or extra fields")?;
    let family = case
        .get("family")
        .and_then(Value::as_str)
        .filter(|text| named(text))
        .ok_or_else(|| value_error("case needs a family, wanted answer, state and intent"))?;
    let want = case
        .get("want")
        .and_then(Value::as_str)
        .filter(|text| named(text))
        .ok_or_else(|| value_error("case needs a family, wanted answer, state and intent"))?;
    let state = case
        .get("state_sha256")
        .and_then(Value::as_str)
        .filter(|text| is_sha256_str(text))
        .ok_or_else(|| value_error("case needs a family, wanted answer, state and intent"))?;
    let intent = case
        .get("intent_sha256")
        .and_then(Value::as_str)
        .filter(|text| is_sha256_str(text))
        .ok_or_else(|| value_error("case needs a family, wanted answer, state and intent"))?;
    if learned_from.contains(family) {
        return Err(value_error("a held-out family was used for learning"));
    }
    let kind = case
        .get("kind")
        .and_then(Value::as_str)
        .and_then(Kind::parse)
        .ok_or_else(|| value_error("unknown case kind"))?;
    let old = if kind == Kind::Retire {
        let old = case
            .get("old")
            .and_then(Value::as_str)
            .filter(|text| named(text))
            .ok_or_else(|| {
                value_error(
                    "only a retire case names an old answer, and it must differ from the wanted one",
                )
            })?;
        if old == want {
            return Err(value_error(
                "only a retire case names an old answer, and it must differ from the wanted one",
            ));
        }
        Some(old.to_owned())
    } else if case.get("old").is_some_and(Value::is_null) {
        None
    } else {
        return Err(value_error(
            "only a retire case names an old answer, and it must differ from the wanted one",
        ));
    };
    let pair = match case.get("pair") {
        Some(Value::Null) => None,
        Some(Value::String(text)) if named(text) => Some(text.clone()),
        _ => return Err(value_error("pair must be a name or null")),
    };
    Ok(CaseDraft {
        case: Case {
            name: name.to_owned(),
            family: family.to_owned(),
            kind,
            state_sha256: state.to_owned(),
            old,
            want: want.to_owned(),
        },
        pair,
        intent_sha256: intent.to_owned(),
    })
}

/// Validated cases, their index, their pair groups, and the family count.
type CaseRoster = (
    Vec<Case>,
    BTreeMap<String, usize>,
    BTreeMap<String, Vec<String>>,
    usize,
);

/// Read and validate the case roster up to, but not including, pair checks.
fn plan_cases(object: &Map<String, Value>, learned_from: &BTreeSet<String>) -> Result<CaseRoster> {
    let cases = object
        .get("cases")
        .and_then(Value::as_object)
        .filter(|cases| !cases.is_empty())
        .ok_or_else(|| value_error("plan needs named cases"))?;
    if cases.len() > MAX_TASKS {
        return Err(value_error(format!("plan has more than {MAX_TASKS} cases")));
    }
    if !cases.keys().all(|name| named(name)) {
        return Err(value_error("plan needs named cases"));
    }
    let mut planned = Vec::with_capacity(cases.len());
    let mut index = BTreeMap::new();
    let mut asked: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut pairs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut families = BTreeSet::new();
    for (name, value) in cases {
        let CaseDraft {
            case,
            pair,
            intent_sha256,
        } = read_case(name, value, learned_from)?;
        if asked
            .insert((case.state_sha256.clone(), intent_sha256), name.clone())
            .is_some()
        {
            return Err(value_error("two cases ask the same thing"));
        }
        if case.kind == Kind::Retire && pair.is_none() {
            return Err(value_error(
                "a retire case needs a twin that still wants the old answer",
            ));
        }
        if let Some(pair) = &pair {
            pairs.entry(pair.clone()).or_default().push(name.clone());
        }
        families.insert(case.family.clone());
        if families.len() > MAX_FAMILIES {
            return Err(value_error(format!(
                "plan has more than {MAX_FAMILIES} families"
            )));
        }
        index.insert(name.clone(), planned.len());
        planned.push(case);
    }
    Ok((planned, index, pairs, families.len()))
}

/// Look up one validated case by name.
fn case_named<'a>(plan: &'a Plan, name: &str) -> Result<&'a Case> {
    let position = plan
        .case_index
        .get(name)
        .ok_or_else(|| value_error("plan needs named cases"))?;
    plan.cases
        .get(*position)
        .ok_or_else(|| value_error("plan needs named cases"))
}

/// Split one pair into its change and preserved twin.
fn check_pairs(
    cases: &[Case],
    index: &BTreeMap<String, usize>,
    grouped: BTreeMap<String, Vec<String>>,
) -> Result<Vec<(String, (String, String))>> {
    let mut pairs = Vec::with_capacity(grouped.len());
    for (key, mut names) in grouped {
        names.sort_by(|left, right| {
            let left_preserved = index
                .get(left)
                .and_then(|position| cases.get(*position))
                .is_some_and(|case| case.kind == Kind::Preserve);
            let right_preserved = index
                .get(right)
                .and_then(|position| cases.get(*position))
                .is_some_and(|case| case.kind == Kind::Preserve);
            left_preserved.cmp(&right_preserved)
        });
        if names.len() != 2 {
            return Err(value_error("a pair is one change and one preserved case"));
        }
        let change = case_at(cases, index, &names[0])?;
        let keep = case_at(cases, index, &names[1])?;
        if change.kind == Kind::Preserve || keep.kind != Kind::Preserve {
            return Err(value_error("a pair is one change and one preserved case"));
        }
        if change.family != keep.family || change.state_sha256 != keep.state_sha256 {
            return Err(value_error(
                "a pair must share its family and starting state",
            ));
        }
        if change.want == keep.want {
            return Err(value_error("a pair must want different answers"));
        }
        if change.kind == Kind::Retire && change.old.as_deref() != Some(keep.want.as_str()) {
            return Err(value_error("a retire twin must want the old answer"));
        }
        pairs.push((key, (names[0].clone(), names[1].clone())));
    }
    Ok(pairs)
}

/// Look up one case from an already validated index.
fn case_at<'a>(cases: &'a [Case], index: &BTreeMap<String, usize>, name: &str) -> Result<&'a Case> {
    let position = index
        .get(name)
        .ok_or_else(|| value_error("plan needs named cases"))?;
    cases
        .get(*position)
        .ok_or_else(|| value_error("plan needs named cases"))
}

/// Validate a plan: digests, three texts, terms, cases, and intent pairs.
fn check_plan(plan: &Value) -> Result<Plan> {
    let object = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    exact_fields(object, &PLAN_FIELDS, "plan has missing or extra fields")?;
    if !SHARED.iter().all(|field| {
        object
            .get(*field)
            .and_then(Value::as_str)
            .is_some_and(is_sha256_str)
    }) {
        return Err(value_error("plan needs task, grader and settings digests"));
    }
    let texts = plan_texts(object)?;
    let terms = plan_terms(object)?;
    let learned = names(
        object
            .get("learned_from")
            .ok_or_else(|| value_error("plan must list the families learned from"))?,
        "plan must list the families learned from",
        MAX_FAMILIES,
    )?;
    if learned.is_empty() {
        return Err(value_error("plan must list the families learned from"));
    }
    let learned_from: BTreeSet<String> = learned.into_iter().collect();
    let repeats = count(object.get("repeats"), 1, 100)
        .ok_or_else(|| value_error("repeats or comparisons is out of range"))?;
    let comparisons = count(object.get("comparisons"), 1, 10_000)
        .ok_or_else(|| value_error("repeats or comparisons is out of range"))?;
    let repeats = usize::try_from(repeats)
        .map_err(|_| value_error("repeats or comparisons is out of range"))?;
    let (cases, case_index, grouped, families) = plan_cases(object, &learned_from)?;
    let has_preserve = cases.iter().any(|case| case.kind == Kind::Preserve);
    let has_change = cases.iter().any(|case| case.kind.is_change());
    if !has_preserve || !has_change || grouped.is_empty() {
        return Err(value_error(
            "plan needs a change, a preserved case and an intent pair",
        ));
    }
    let pairs = check_pairs(&cases, &case_index, grouped)?;
    Ok(Plan {
        texts,
        terms,
        cases,
        case_index,
        pairs,
        repeats,
        comparisons,
        families,
    })
}

/// Word counts an edit adds and removes.
fn delta(before: &[String], after: &[String]) -> (Vec<String>, usize) {
    let matcher = SequenceMatcher::new(before, after);
    let mut added = Vec::new();
    let mut removed = 0_usize;
    for opcode in matcher.opcodes() {
        if opcode.tag == Tag::Equal {
            continue;
        }
        added.extend_from_slice(&after[opcode.b1..opcode.b2]);
        removed += opcode.a2 - opcode.a1;
    }
    (added, removed)
}

/// Validate the three recorded skill texts and their edit-sized no-op.
fn check_texts(plan: &Plan, texts: &Value) -> Result<Size> {
    let object = texts
        .as_object()
        .ok_or_else(|| value_error("texts must hold exactly before, edit and noop"))?;
    exact_fields(
        object,
        &TEXTS,
        "texts must hold exactly before, edit and noop",
    )?;
    let mut bodies: [&str; 3] = [""; 3];
    for (index, arm) in TEXTS.iter().enumerate() {
        let text = object
            .get(*arm)
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("texts must hold exactly before, edit and noop"))?;
        if crate::harness::sha256(text.as_bytes()) != plan.texts[index] {
            return Err(value_error("a text differs from the plan"));
        }
        bodies[index] = text;
    }
    let before_words = words_bounded(bodies[0], MAX_TEXT_WORDS, MAX_TEXT_BYTES, "a text")?;
    let edit_words = words_bounded(bodies[1], MAX_TEXT_WORDS, MAX_TEXT_BYTES, "a text")?;
    let noop_words = words_bounded(bodies[2], MAX_TEXT_WORDS, MAX_TEXT_BYTES, "a text")?;
    for (left, right) in [(&before_words, &edit_words), (&before_words, &noop_words)] {
        if left.len().saturating_mul(right.len()) > MAX_DIFF_CELLS {
            return Err(value_error("texts are too large to compare"));
        }
    }
    let (added, removed) = delta(&before_words, &edit_words);
    let (filler, dropped) = delta(&before_words, &noop_words);
    if added.is_empty() && removed == 0 {
        return Err(value_error("the edit changes no words"));
    }
    for (mine, other) in [(added.len(), filler.len()), (removed, dropped)] {
        if mine.abs_diff(other) > std::cmp::max(1, mine / 50) {
            return Err(value_error(
                "noop must add and remove as many words as the edit",
            ));
        }
    }
    let joined = format!(" {} ", filler.join(" "));
    for term in &plan.terms {
        let tokens = words_bounded(term, MAX_TERM_WORDS, MAX_TERM_BYTES, "a term")?;
        let phrase = format!(" {} ", tokens.join(" "));
        if joined.contains(&phrase) {
            return Err(value_error("noop states a term of the edit"));
        }
    }
    if !word_runs(&added, RUN).is_disjoint(&word_runs(&filler, RUN)) {
        return Err(value_error("noop copies the edit"));
    }
    Ok(Size {
        added: added.len(),
        removed,
    })
}

/// Word counts recorded in the report.
struct Size {
    added: usize,
    removed: usize,
}

/// One planned cell.
type Cell = (String, String, usize);

/// Validated observed answers keyed by arm and case.
type Seen = BTreeMap<(String, String), Vec<String>>;

/// Count the planned cells and reject anything above the row bound.
fn planned_cells(plan: &Plan) -> Result<usize> {
    let planned = ARMS
        .len()
        .checked_mul(plan.cases.len())
        .and_then(|cells| cells.checked_mul(plan.repeats))
        .ok_or_else(|| value_error("results have too many rows"))?;
    if planned > MAX_ROWS {
        return Err(value_error("results have too many rows"));
    }
    Ok(planned)
}

/// Validate the results envelope and return every planned cell.
fn load(
    plan: &Plan,
    plan_value: &Value,
    results: &Value,
) -> Result<BTreeMap<Cell, Option<String>>> {
    let object = results
        .as_object()
        .ok_or_else(|| value_error("results have missing or extra fields"))?;
    exact_fields(
        object,
        &RESULTS_FIELDS,
        "results have missing or extra fields",
    )?;
    let plan_object = plan_value
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    if SHARED
        .iter()
        .any(|field| object.get(*field) != plan_object.get(*field))
    {
        return Err(value_error(
            "results use other tasks, settings or another grader",
        ));
    }
    let rows = object
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("results need a list of rows"))?;
    if rows.len() > MAX_ROWS {
        return Err(value_error("results have too many rows"));
    }
    let planned = planned_cells(plan)?;
    load_rows(plan, rows, planned)
}

/// Validate every row and return every planned cell.
fn load_rows(
    plan: &Plan,
    rows: &[Value],
    planned: usize,
) -> Result<BTreeMap<Cell, Option<String>>> {
    let mut seen_rows = BTreeSet::new();
    let mut cells: BTreeMap<Cell, Option<String>> = BTreeMap::new();
    for row in rows {
        let row = row
            .as_object()
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        exact_fields(row, &ROW_FIELDS, "row has missing or extra fields")?;
        let run = row
            .get("run")
            .and_then(Value::as_str)
            .filter(|text| named(text))
            .ok_or_else(|| value_error("each row needs its own run ID"))?;
        if seen_rows.contains(run) {
            return Err(value_error("each row needs its own run ID"));
        }
        let arm = row
            .get("arm")
            .and_then(Value::as_str)
            .filter(|text| named(text))
            .ok_or_else(|| value_error("row does not name its run"))?;
        let case = row
            .get("case")
            .and_then(Value::as_str)
            .filter(|text| named(text))
            .ok_or_else(|| value_error("row does not name its run"))?;
        let repeat = row
            .get("repeat")
            .and_then(strict_i64)
            .ok_or_else(|| value_error("row does not name its run"))?;
        let repeat = usize::try_from(repeat)
            .ok()
            .filter(|repeat| *repeat < plan.repeats);
        let Some(repeat) = repeat else {
            return Err(value_error("row is unplanned or repeated"));
        };
        if !plan.case_index.contains_key(case) {
            return Err(value_error("row is unplanned or repeated"));
        }
        let Some(artifact) = artifact_index(arm).and_then(|index| plan.texts.get(index)) else {
            return Err(value_error("row is unplanned or repeated"));
        };
        let cell = (arm.to_owned(), case.to_owned(), repeat);
        if cells.contains_key(&cell) {
            return Err(value_error("row is unplanned or repeated"));
        }
        let recorded = row
            .get("artifact_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("row used another text"))?;
        if recorded != artifact.as_str() {
            return Err(value_error("row used another text"));
        }
        let observed = match row.get("observed") {
            Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            _ => return Err(value_error("observed must be text or null")),
        };
        seen_rows.insert(run.to_owned());
        cells.insert(cell, observed);
    }
    if cells.len() != planned {
        return Err(value_error("every arm must cover exactly the planned runs"));
    }
    Ok(cells)
}

/// Map an arm to the text index it must load.
fn artifact_index(arm: &str) -> Option<usize> {
    match arm {
        "before" | "reject" => Some(0),
        "edit" => Some(1),
        "noop" => Some(2),
        _ => None,
    }
}

/// Build observed answers for every judged arm and case.
fn resolve_seen(plan: &Plan, cells: &BTreeMap<Cell, Option<String>>) -> Result<Seen> {
    let mut seen = BTreeMap::new();
    for arm in ARMS {
        for case in &plan.cases {
            let mut values = Vec::with_capacity(plan.repeats);
            for repeat in 0..plan.repeats {
                let key = (arm.to_owned(), case.name.clone(), repeat);
                let value = cells
                    .get(&key)
                    .and_then(|value| value.as_ref())
                    .ok_or_else(|| value_error("a run has no score"))?;
                values.push(value.clone());
            }
            seen.insert((arm.to_owned(), case.name.clone()), values);
        }
    }
    Ok(seen)
}

/// One arm's judgement and its ordered reasons.
struct Judgement {
    report: Value,
    reasons: Vec<String>,
}

/// One arm's case-level outcomes.
struct CaseVerdicts {
    changed: Vec<String>,
    unchanged: Map<String, Value>,
    unattributed: Vec<String>,
    lost: Vec<String>,
}

/// Judge every planned case for one arm.
fn judge_cases(arm: &str, plan: &Plan, seen: &Seen) -> Result<CaseVerdicts> {
    let others: Vec<&str> = CONTROLS
        .iter()
        .copied()
        .filter(|control| *control != arm)
        .collect();
    let mut changed = Vec::new();
    let mut unchanged = Map::new();
    let mut unattributed = Vec::new();
    let mut lost = Vec::new();
    for case in &plan.cases {
        let got = seen
            .get(&(arm.to_owned(), case.name.clone()))
            .ok_or_else(|| value_error("a run has no score"))?;
        let right = got.iter().all(|value| value == &case.want);
        if case.kind == Kind::Preserve {
            if !right {
                lost.push(case.name.clone());
            }
        } else if right {
            let shared = others.iter().any(|other| {
                seen.get(&((*other).to_owned(), case.name.clone()))
                    .is_some_and(|values| values.iter().any(|value| value == &case.want))
            });
            if shared {
                unattributed.push(case.name.clone());
            } else {
                changed.push(case.name.clone());
            }
        } else {
            let reason = if case
                .old
                .as_deref()
                .is_some_and(|old| got.iter().any(|value| value.as_str() == old))
            {
                "old answer"
            } else if got.iter().any(|value| !named(value.as_str())) {
                "no answer"
            } else {
                "other answer"
            };
            unchanged.insert(case.name.clone(), Value::from(reason));
        }
    }
    Ok(CaseVerdicts {
        changed,
        unchanged,
        unattributed,
        lost,
    })
}

/// Classify every intent pair for one arm.
fn judge_pairs(arm: &str, plan: &Plan, seen: &Seen) -> Result<Map<String, Value>> {
    let mut outcomes = Map::new();
    for (key, (change_name, keep_name)) in &plan.pairs {
        let change = case_named(plan, change_name)?;
        let keep = case_named(plan, keep_name)?;
        let change_values = seen
            .get(&(arm.to_owned(), change_name.clone()))
            .ok_or_else(|| value_error("a run has no score"))?;
        let keep_values = seen
            .get(&(arm.to_owned(), keep_name.clone()))
            .ok_or_else(|| value_error("a run has no score"))?;
        let runs: Vec<(&str, &str)> = change_values
            .iter()
            .zip(keep_values)
            .map(|(change, keep)| (change.as_str(), keep.as_str()))
            .collect();
        outcomes.insert(key.clone(), Value::from(pair_outcome(change, keep, &runs)));
    }
    Ok(outcomes)
}

/// Judge one arm with the same rules used for the edit and both controls.
fn judge(arm: &str, plan: &Plan, seen: &Seen) -> Result<Judgement> {
    let CaseVerdicts {
        changed,
        unchanged,
        unattributed,
        lost,
    } = judge_cases(arm, plan, seen)?;
    let outcomes = judge_pairs(arm, plan, seen)?;
    let mut reasons = Vec::new();
    if !unchanged.is_empty() {
        reasons.push("an intended change did not happen".to_owned());
    }
    if !unattributed.is_empty() {
        reasons.push("a control made the same change".to_owned());
    }
    if !lost.is_empty() {
        reasons.push("a preserved case was lost".to_owned());
    }
    if outcomes
        .values()
        .any(|outcome| outcome.as_str() != Some("both"))
    {
        reasons.push("an intent pair was not solved on both sides".to_owned());
    }
    let mut report = Map::new();
    report.insert("changed".to_owned(), string_array(&changed));
    report.insert("unchanged".to_owned(), Value::Object(unchanged));
    report.insert("unattributed".to_owned(), string_array(&unattributed));
    report.insert("lost".to_owned(), string_array(&lost));
    report.insert("pairs".to_owned(), Value::Object(outcomes));
    report.insert("reasons".to_owned(), string_array(&reasons));
    Ok(Judgement {
        report: Value::Object(report),
        reasons,
    })
}

/// Classify how one arm handled a pair that differs only in intent.
fn pair_outcome(change: &Case, keep: &Case, runs: &[(&str, &str)]) -> &'static str {
    if runs
        .iter()
        .all(|run| run.0 == change.want.as_str() && run.1 == keep.want.as_str())
    {
        return "both";
    }
    if runs.iter().all(|run| run.0 == run.1 && named(run.0)) {
        return "ignores intent";
    }
    if runs
        .iter()
        .all(|run| run.0 == keep.want.as_str() && run.1 == change.want.as_str())
    {
        return "swapped";
    }
    "partial"
}

/// Build an owned array of strings.
fn string_array(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}

/// Count cases by kind in report order: acquire, retire, preserve.
fn case_counts(plan: &Plan) -> [u64; 3] {
    let mut counts = [0_u64; 3];
    for case in &plan.cases {
        match case.kind {
            Kind::Acquire => counts[0] += 1,
            Kind::Retire => counts[1] += 1,
            Kind::Preserve => counts[2] += 1,
        }
    }
    counts
}

/// Convert a count that must fit the report's unsigned JSON range.
fn count_value(value: usize) -> Result<Value> {
    let count =
        u64::try_from(value).map_err(|_| value_error("count exceeds the supported range"))?;
    Ok(u64_value(count))
}

/// Report names whose starting text does not fit the plan.
fn unfit_cases(plan: &Plan, seen: &Seen) -> Result<Vec<String>> {
    let mut unfit = Vec::new();
    for case in &plan.cases {
        let before = seen
            .get(&("before".to_owned(), case.name.clone()))
            .ok_or_else(|| value_error("a run has no score"))?;
        let reject = seen
            .get(&("reject".to_owned(), case.name.clone()))
            .ok_or_else(|| value_error("a run has no score"))?;
        let fails = if case.kind == Kind::Preserve {
            before.iter().chain(reject).any(|value| value != &case.want)
        } else {
            before.iter().any(|value| value == &case.want)
                || (case.kind == Kind::Retire
                    && before
                        .iter()
                        .any(|value| case.old.as_deref() != Some(value.as_str())))
        };
        if fails {
            unfit.push(case.name.clone());
        }
    }
    unfit.sort();
    Ok(unfit)
}

/// Count correct change cases in each family for the three judged arms.
fn family_blocks(plan: &Plan, seen: &Seen) -> Result<BTreeMap<String, [u64; 3]>> {
    let mut blocks: BTreeMap<String, [u64; 3]> = BTreeMap::new();
    for case in &plan.cases {
        if case.kind == Kind::Preserve {
            continue;
        }
        let block = blocks.entry(case.family.clone()).or_insert([0; 3]);
        for (index, arm) in JUDGED_ARMS.iter().enumerate() {
            let values = seen
                .get(&((*arm).to_owned(), case.name.clone()))
                .ok_or_else(|| value_error("a run has no score"))?;
            if values.iter().all(|value| value == &case.want) {
                block[index] += 1;
            }
        }
    }
    Ok(blocks)
}

/// Build the static report fields and count unscored cells.
fn header(
    plan: &Plan,
    size: &Size,
    cells: &BTreeMap<Cell, Option<String>>,
) -> Result<(Map<String, Value>, usize)> {
    let counts = case_counts(plan);
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    let mut cases = Map::new();
    for (index, kind) in [CHANGES[0], CHANGES[1], "preserve"].iter().enumerate() {
        cases.insert((*kind).to_owned(), u64_value(counts[index]));
    }
    report.insert("cases".to_owned(), Value::Object(cases));
    report.insert("pairs".to_owned(), count_value(plan.pairs.len())?);
    report.insert("families".to_owned(), count_value(plan.families)?);
    let untested: Vec<String> = [CHANGES[0], CHANGES[1], "preserve"]
        .iter()
        .enumerate()
        .filter(|(index, _)| counts[*index] == 0)
        .map(|(_, kind)| (*kind).to_owned())
        .collect();
    report.insert("untested".to_owned(), string_array(&untested));
    let mut words = Map::new();
    words.insert("added".to_owned(), count_value(size.added)?);
    words.insert("removed".to_owned(), count_value(size.removed)?);
    report.insert("words".to_owned(), Value::Object(words));
    report.insert("runs".to_owned(), count_value(cells.len())?);
    let unscored = cells.values().filter(|value| value.is_none()).count();
    Ok((report, unscored))
}

/// Judge the edit and both controls.
fn judgements(plan: &Plan, seen: &Seen) -> Result<(Map<String, Value>, Vec<String>)> {
    let mut reports = Map::new();
    let mut edit_reasons = Vec::new();
    for arm in JUDGED_ARMS {
        let judgement = judge(arm, plan, seen)?;
        if arm == "edit" {
            edit_reasons.clone_from(&judgement.reasons);
        }
        reports.insert(arm.to_owned(), judgement.report);
    }
    Ok((reports, edit_reasons))
}

/// Run the exact one-sided sign test against both controls.
fn sign_test(blocks: &BTreeMap<String, [u64; 3]>, comparisons: i64) -> Result<(f64, BigRational)> {
    let denominator = BigInt::from(20) * BigInt::from(comparisons);
    let alpha = BigRational::new(BigInt::from(1), denominator);
    let mut worst = 0.0_f64;
    for offset in 0..CONTROLS.len() {
        let control = offset + 1;
        let mut wins = 0_u64;
        let mut losses = 0_u64;
        for block in blocks.values() {
            if block[0] > block[control] {
                wins += 1;
            } else if block[0] < block[control] {
                losses += 1;
            }
        }
        worst = worst.max(tail(wins + losses, wins)?);
    }
    Ok((worst, alpha))
}

/// Build the report once every run has a score.
fn decide(plan: &Plan, size: &Size, cells: &BTreeMap<Cell, Option<String>>) -> Result<Value> {
    let (mut report, unscored) = header(plan, size, cells)?;
    if unscored > 0 {
        report.insert("decision".to_owned(), Value::from("unknown"));
        report.insert("unscored_runs".to_owned(), count_value(unscored)?);
        report.insert(
            "reasons".to_owned(),
            string_array(&["a run has no score".to_owned()]),
        );
        return Ok(Value::Object(report));
    }

    let seen = resolve_seen(plan, cells)?;
    let unfit = unfit_cases(plan, &seen)?;
    let (arms, edit_reasons) = judgements(plan, &seen)?;
    let blocks = family_blocks(plan, &seen)?;
    let (worst, alpha) = sign_test(&blocks, plan.comparisons)?;
    let too_few = BigRational::from_float(worst).is_none_or(|value| value > alpha);
    let kept: BTreeSet<&str> = plan
        .cases
        .iter()
        .filter(|case| case.kind == Kind::Preserve)
        .map(|case| case.family.as_str())
        .collect();
    let lost: BTreeSet<&str> = plan
        .cases
        .iter()
        .filter(|case| {
            case.kind == Kind::Preserve
                && seen
                    .get(&("edit".to_owned(), case.name.clone()))
                    .is_some_and(|values| values.iter().any(|value| value != &case.want))
        })
        .map(|case| case.family.as_str())
        .collect();
    let mut reasons = edit_reasons;
    if !unfit.is_empty() {
        reasons.push("the starting text does not fit the plan".to_owned());
    }
    if too_few {
        reasons.push("too few families changed".to_owned());
    }
    let decision = if reasons.is_empty() { "clears" } else { "hold" };
    report.insert("decision".to_owned(), Value::from(decision));
    report.insert("unscored_runs".to_owned(), Value::from(0_u64));
    report.insert("reasons".to_owned(), string_array(&reasons));
    report.insert("unfit_cases".to_owned(), string_array(&unfit));
    report.insert("arms".to_owned(), Value::Object(arms));
    report.insert("change_families".to_owned(), count_value(blocks.len())?);
    report.insert("p".to_owned(), finite_f64_value(worst)?);
    report.insert("preserve_families".to_owned(), count_value(kept.len())?);
    report.insert(
        "families_lost_pct_at_most".to_owned(),
        finite_f64_value(loss_bound(lost.len(), kept.len(), &alpha)?)?,
    );
    Ok(Value::Object(report))
}

/// Maximum queued values one decimal-marker walk may hold at once.
const MAX_MARKER_SCAN_NODES: usize = 500_000;

/// Refuse any object carrying the reserved decimal marker key.
///
/// Only `json::parse_decimal` may build marker objects, and it rejects the
/// key in untrusted source text, so a value from any other route that still
/// contains one is a spoofed provenance claim. The walk uses an explicit
/// stack so deeply nested values cannot overflow the call stack, and the
/// queue is refused growth past the scan node budget before children are
/// pushed, so wide values cannot exhaust the allocation instead.
fn refuse_decimal_markers(value: &Value) -> Result<()> {
    let mut pending = vec![value];
    while let Some(current) = pending.pop() {
        match current {
            Value::Array(items) => {
                reserve_scan_nodes(&pending, items.len())?;
                pending.extend(items.iter());
            }
            Value::Object(object) => {
                if object.contains_key(DECIMAL_MARKER) {
                    return Err(value_error("reserved decimal marker key"));
                }
                reserve_scan_nodes(&pending, object.len())?;
                pending.extend(object.values());
            }
            _ => {}
        }
    }
    Ok(())
}

/// Fail closed before the marker scan queue grows past its node budget.
fn reserve_scan_nodes(pending: &[&Value], children: usize) -> Result<()> {
    if pending.len() + children > MAX_MARKER_SCAN_NODES {
        return Err(value_error("reserved decimal marker scan is too large"));
    }
    Ok(())
}

/// Refuse a top-level object with too many fields to walk safely.
fn bound_top_level(value: &Value, maximum: usize, message: &str) -> Result<()> {
    if value
        .as_object()
        .is_some_and(|object| object.len() <= maximum)
    {
        Ok(())
    } else {
        Err(value_error(message))
    }
}

/// Enforce the outer document shapes and row count before any scan runs.
fn refuse_cardinalities(plan: &Value, texts: &Value, results: &Value) -> Result<()> {
    bound_top_level(plan, PLAN_FIELDS.len(), "plan has missing or extra fields")?;
    bound_top_level(
        texts,
        TEXTS.len(),
        "texts must hold exactly before, edit and noop",
    )?;
    bound_top_level(
        results,
        RESULTS_FIELDS.len(),
        "results have missing or extra fields",
    )?;
    if let Some(rows) = results
        .as_object()
        .and_then(|object| object.get("rows"))
        .and_then(Value::as_array)
        && rows.len() > MAX_ROWS
    {
        return Err(value_error("results have too many rows"));
    }
    Ok(())
}

/// Compare recorded skill edits against a repeat baseline and an unrelated edit.
///
/// Every plan, text and row is validated before scoring. Top-level shapes
/// and row counts are bounded before the decimal-marker scan, and case,
/// family, term, word and byte counts are bounded before the diff, pair
/// and sign-test loops run. Results with an unscored run return `unknown`
/// without any figure that could steer which run to repair.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence, for any input past its accepted
/// bounds, or for any object containing the reserved decimal marker key.
pub fn compare(plan: &Value, texts: &Value, results: &Value) -> Result<Value> {
    refuse_cardinalities(plan, texts, results)?;
    refuse_decimal_markers(plan)?;
    refuse_decimal_markers(texts)?;
    refuse_decimal_markers(results)?;
    let parsed = check_plan(plan)?;
    let size = check_texts(&parsed, texts)?;
    let cells = load(&parsed, plan, results)?;
    decide(&parsed, &size, &cells)
}

/// One sequence-matcher operation tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    Equal,
    Delete,
    Insert,
    Replace,
}

/// One sequence-matcher opcode and its source and target spans.
struct Opcode {
    tag: Tag,
    a1: usize,
    a2: usize,
    b1: usize,
    b2: usize,
}

/// Python `difflib.SequenceMatcher` with autojunk disabled.
struct SequenceMatcher<'a> {
    a: &'a [String],
    b: &'a [String],
    b2j: BTreeMap<&'a str, Vec<usize>>,
}

impl<'a> SequenceMatcher<'a> {
    /// Build the index of target words.
    fn new(a: &'a [String], b: &'a [String]) -> Self {
        let mut b2j: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
        for (index, word) in b.iter().enumerate() {
            b2j.entry(word.as_str()).or_default().push(index);
        }
        Self { a, b, b2j }
    }

    /// Return the longest matching block in the given spans.
    #[allow(clippy::similar_names)]
    fn find_longest_match(
        &self,
        a_low: usize,
        a_high: usize,
        b_low: usize,
        b_high: usize,
    ) -> (usize, usize, usize) {
        let mut best_a = a_low;
        let mut best_b = b_low;
        let mut best_size = 0_usize;
        let mut previous_row: BTreeMap<usize, usize> = BTreeMap::new();
        for (offset, word) in self.a[a_low..a_high].iter().enumerate() {
            let mut current_row = BTreeMap::new();
            if let Some(indices) = self.b2j.get(word.as_str()) {
                for &j in indices {
                    if j < b_low {
                        continue;
                    }
                    if j >= b_high {
                        break;
                    }
                    let previous = j
                        .checked_sub(1)
                        .and_then(|previous| previous_row.get(&previous))
                        .copied()
                        .unwrap_or(0);
                    let length = previous + 1;
                    current_row.insert(j, length);
                    if length > best_size {
                        best_a = a_low + offset + 1 - length;
                        best_b = j + 1 - length;
                        best_size = length;
                    }
                }
            }
            previous_row = current_row;
        }
        while best_a > a_low && best_b > b_low && self.a[best_a - 1] == self.b[best_b - 1] {
            best_a -= 1;
            best_b -= 1;
            best_size += 1;
        }
        while best_a + best_size < a_high
            && best_b + best_size < b_high
            && self.a[best_a + best_size] == self.b[best_b + best_size]
        {
            best_size += 1;
        }
        (best_a, best_b, best_size)
    }

    /// Return merged matching blocks, ending with the sentinel block.
    fn matching_blocks(&self) -> Vec<(usize, usize, usize)> {
        let mut queue = vec![(0, self.a.len(), 0, self.b.len())];
        let mut blocks = Vec::new();
        while let Some((a_low, a_high, b_low, b_high)) = queue.pop() {
            let (match_a, match_b, match_size) =
                self.find_longest_match(a_low, a_high, b_low, b_high);
            if match_size > 0 {
                blocks.push((match_a, match_b, match_size));
                if a_low < match_a && b_low < match_b {
                    queue.push((a_low, match_a, b_low, match_b));
                }
                if match_a + match_size < a_high && match_b + match_size < b_high {
                    queue.push((match_a + match_size, a_high, match_b + match_size, b_high));
                }
            }
        }
        blocks.sort_unstable();
        let mut merged = Vec::new();
        let (mut a1, mut b1, mut size1) = (0_usize, 0_usize, 0_usize);
        for (a2, b2, size2) in blocks {
            if a1 + size1 == a2 && b1 + size1 == b2 {
                size1 += size2;
            } else {
                if size1 > 0 {
                    merged.push((a1, b1, size1));
                }
                a1 = a2;
                b1 = b2;
                size1 = size2;
            }
        }
        if size1 > 0 {
            merged.push((a1, b1, size1));
        }
        merged.push((self.a.len(), self.b.len(), 0));
        merged
    }

    /// Return the same opcodes as Python `SequenceMatcher.get_opcodes`.
    #[allow(clippy::similar_names)]
    fn opcodes(&self) -> Vec<Opcode> {
        let mut output = Vec::new();
        let (mut a_start, mut b_start) = (0_usize, 0_usize);
        for (a2, b2, size) in self.matching_blocks() {
            let tag = if a_start < a2 && b_start < b2 {
                Some(Tag::Replace)
            } else if a_start < a2 {
                Some(Tag::Delete)
            } else if b_start < b2 {
                Some(Tag::Insert)
            } else {
                None
            };
            if let Some(tag) = tag {
                output.push(Opcode {
                    tag,
                    a1: a_start,
                    a2,
                    b1: b_start,
                    b2,
                });
            }
            a_start = a2 + size;
            b_start = b2 + size;
            if size > 0 {
                output.push(Opcode {
                    tag: Tag::Equal,
                    a1: a2,
                    a2: a2 + size,
                    b1: b2,
                    b2: b2 + size,
                });
            }
        }
        output
    }
}
