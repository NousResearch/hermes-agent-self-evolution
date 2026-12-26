//! Sealed hidden-set evaluation of a frozen control against a frozen candidate.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::arxiv::{
    Paper, assert_disjoint, grade_with_forms, papers_json, split_by_paper, tasks_for, title_key,
    validate_papers, validate_papers_value,
};
use crate::error::{Result, VerificationError};
use crate::json::{canonical_string, repr_f64, strict_i64};
use crate::util::round_six;

/// Sealed manifest and verdict schema identifier.
pub const SCHEMA: &str = "hermes.verification.arxiv/2";
/// Maximum number of characters accepted for one arm response.
pub const MAX_RESPONSE_CHARS: usize = 20_000;
/// Pinned digest of the grading sources.
const GRADER_DIGEST: &str = "88243d2dc9da6ba293e490a5b8a5c071279ba4d8e6333e27ed40aa874ec6138c";
/// Pinned evaluation policy. Only the default values are accepted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinnedPolicy {
    /// Significance threshold.
    pub alpha: f64,
    /// Required mean gain.
    pub min_delta: f64,
    /// Maximum number of regressed papers.
    pub max_regressions: i64,
}

impl Default for PinnedPolicy {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            min_delta: 0.05,
            max_regressions: 0,
        }
    }
}

/// Canonical compact JSON bytes with sorted keys and ASCII escaping.
pub fn canonical(value: &Value) -> Result<Vec<u8>> {
    Ok(canonical_string(value)?.into_bytes())
}

/// Return the lowercase SHA-256 digest of bytes.
pub fn sha256(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

/// Digest of the pinned grading sources.
pub fn grader_digest() -> String {
    GRADER_DIGEST.to_owned()
}

fn random_salt() -> Result<String> {
    Ok(hermes_evolve_core::fs::random_hex(32)?)
}

fn decode_hex_lenient(text: &str) -> Result<Vec<u8>> {
    let cleaned: String = text
        .chars()
        .filter(|character| !character.is_ascii_whitespace())
        .collect();
    if !cleaned.len().is_multiple_of(2) {
        return Err(VerificationError::Value(
            "non-hexadecimal number found in fromhex() arg".to_owned(),
        ));
    }
    hex::decode(cleaned)
        .map_err(|_| VerificationError::Value("non-hexadecimal digit found".to_owned()))
}

/// Salted commitment over the canonical hidden task list.
pub fn commitment(salt: &str, hidden: &[Value]) -> Result<String> {
    let salt_bytes = decode_hex_lenient(salt)?;
    let mut hasher = Sha256::new();
    hasher.update(salt_bytes);
    hasher.update(canonical(&Value::Array(hidden.to_vec()))?);
    Ok(hex::encode(hasher.finalize()))
}

/// Split papers and seal the hidden set.
pub fn seal(
    papers: &[Paper],
    seed: i64,
    hidden_fraction: f64,
    salt: Option<&str>,
    preserve_primary: bool,
) -> Result<(Value, Value)> {
    let validated = validate_papers(papers.to_vec())?;
    let split = split_by_paper(&validated, seed, hidden_fraction, 0.2)?;
    let chosen_salt = match salt {
        Some(value) if !value.is_empty() => {
            if value.chars().count() != 64 {
                return Err(VerificationError::Value(
                    "sealing salt must contain exactly 64 hexadecimal characters".to_owned(),
                ));
            }
            decode_hex_lenient(value)?;
            value.to_owned()
        }
        _ => random_salt()?,
    };
    let hidden = tasks_for(&split.hidden);
    let hidden_commitment = commitment(&chosen_salt, &hidden)?;
    let manifest = json!({
        "schema": SCHEMA,
        "seed": seed,
        "preserve_primary": preserve_primary,
        "grader_sha256": grader_digest(),
        "train": tasks_for(&split.train),
        "val": tasks_for(&split.val),
        "hidden": {"count": hidden.len(), "commitment": hidden_commitment},
    });
    let manifest_text = String::from_utf8_lossy(&canonical(&manifest)?).into_owned();
    scan_leaks(&manifest_text, &split.hidden, "manifest")?;
    let sealed = json!({
        "schema": SCHEMA,
        "salt": chosen_salt,
        "tasks": hidden,
        "papers": papers_json(&validated),
        "manifest_sha256": sha256(&canonical(&manifest)?),
    });
    Ok((manifest, sealed))
}

/// Release hidden questions without answers after verifying the freeze record.
pub fn hidden_questions(manifest: &Value, sealed: &Value) -> Result<Vec<Value>> {
    let (hidden, _) = open_hidden(manifest, sealed)?;
    let mut questions = Vec::with_capacity(hidden.len());
    for task in hidden {
        let id = task
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("malformed hidden task".to_owned()))?;
        let question = task
            .get("question")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("malformed hidden task".to_owned()))?;
        questions.push(json!({"id": id, "question": question}));
    }
    Ok(questions)
}

/// Record control and candidate artifact digests before releasing questions.
pub fn freeze(manifest: &Value, control: &[u8], candidate: &[u8]) -> Result<Value> {
    if is_blank(control) || is_blank(candidate) || control == candidate {
        return Err(VerificationError::Integrity(
            "require distinct nonempty arms".to_owned(),
        ));
    }
    Ok(json!({
        "schema": SCHEMA,
        "manifest_sha256": sha256(&canonical(manifest)?),
        "control_sha256": sha256(control),
        "candidate_sha256": sha256(candidate),
    }))
}

fn is_blank(bytes: &[u8]) -> bool {
    bytes.iter().all(u8::is_ascii_whitespace)
}

fn object_field<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.as_object().and_then(|object| object.get(key))
}

fn task_paper(task: &Value) -> Result<String> {
    task.get("paper")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            VerificationError::Integrity("tasks do not match the sealed fact list".to_owned())
        })
}

fn open_hidden_tasks<'a>(manifest: &Value, sealed: &'a Value) -> Result<&'a [Value]> {
    if object_field(manifest, "schema").and_then(Value::as_str) != Some(SCHEMA)
        || object_field(sealed, "schema").and_then(Value::as_str) != Some(SCHEMA)
    {
        return Err(VerificationError::Integrity("unknown schema".to_owned()));
    }
    let manifest_digest = sha256(&canonical(manifest)?);
    if object_field(sealed, "manifest_sha256").and_then(Value::as_str)
        != Some(manifest_digest.as_str())
    {
        return Err(VerificationError::Integrity(
            "sealed file belongs to a different manifest".to_owned(),
        ));
    }
    let expected_grader = grader_digest();
    if object_field(manifest, "grader_sha256").and_then(Value::as_str)
        != Some(expected_grader.as_str())
    {
        return Err(VerificationError::Integrity(
            "grader changed since the hidden set was sealed".to_owned(),
        ));
    }
    if !matches!(
        object_field(manifest, "preserve_primary"),
        Some(Value::Bool(_))
    ) {
        return Err(VerificationError::Integrity(
            "invalid primary task policy".to_owned(),
        ));
    }
    let hidden = object_field(sealed, "tasks").and_then(Value::as_array);
    let salt = object_field(sealed, "salt").and_then(Value::as_str);
    let Some(hidden) = hidden else {
        return Err(VerificationError::Integrity(
            "malformed sealed file".to_owned(),
        ));
    };
    let Some(salt) = salt.filter(|value| value.chars().count() == 64) else {
        return Err(VerificationError::Integrity(
            "malformed sealed file".to_owned(),
        ));
    };
    let hidden_meta = object_field(manifest, "hidden")
        .and_then(Value::as_object)
        .ok_or_else(|| VerificationError::Integrity("malformed manifest".to_owned()))?;
    let expected_commitment = hidden_meta
        .get("commitment")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            VerificationError::Integrity("hidden set does not match its commitment".to_owned())
        })?;
    let expected_count = hidden_meta
        .get("count")
        .and_then(strict_i64)
        .ok_or_else(|| {
            VerificationError::Integrity("hidden set does not match its commitment".to_owned())
        })?;
    if commitment(salt, hidden)? != expected_commitment
        || i64::try_from(hidden.len()).ok() != Some(expected_count)
    {
        return Err(VerificationError::Integrity(
            "hidden set does not match its commitment".to_owned(),
        ));
    }
    Ok(hidden)
}

fn open_hidden(manifest: &Value, sealed: &Value) -> Result<(Vec<Value>, Vec<Paper>)> {
    let hidden = open_hidden_tasks(manifest, sealed)?;
    let empty = Value::Array(Vec::new());
    let universe = validate_papers_value(object_field(sealed, "papers").unwrap_or(&empty))?;
    let by_id: BTreeMap<&str, &Paper> = universe
        .iter()
        .map(|paper| (paper.arxiv_id.as_str(), paper))
        .collect();
    let mut actual_keys: Vec<String> = tasks_for(&universe)
        .iter()
        .map(task_key)
        .collect::<Result<Vec<_>>>()?;
    actual_keys.sort();
    let train = object_field(manifest, "train")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            VerificationError::Integrity("tasks do not match the sealed fact list".to_owned())
        })?;
    let val = object_field(manifest, "val")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            VerificationError::Integrity("tasks do not match the sealed fact list".to_owned())
        })?;
    let mut declared = Vec::with_capacity(train.len() + val.len() + hidden.len());
    declared.extend(train.iter().cloned());
    declared.extend(val.iter().cloned());
    declared.extend(hidden.iter().cloned());
    let mut declared_keys = declared.iter().map(task_key).collect::<Result<Vec<_>>>()?;
    declared_keys.sort();
    if actual_keys != declared_keys {
        return Err(VerificationError::Integrity(
            "tasks do not match the sealed fact list".to_owned(),
        ));
    }
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    groups.insert(
        "train".to_owned(),
        train.iter().map(task_paper).collect::<Result<Vec<_>>>()?,
    );
    groups.insert(
        "val".to_owned(),
        val.iter().map(task_paper).collect::<Result<Vec<_>>>()?,
    );
    groups.insert(
        "hidden".to_owned(),
        hidden.iter().map(task_paper).collect::<Result<Vec<_>>>()?,
    );
    assert_disjoint(&groups)?;
    let hidden_ids: BTreeSet<String> = groups
        .get("hidden")
        .map_or_default(|items| items.iter().cloned().collect());
    let mut hidden_papers = Vec::with_capacity(hidden_ids.len());
    for id in &hidden_ids {
        let Some(paper) = by_id.get(id.as_str()) else {
            return Err(VerificationError::Integrity(
                "tasks do not match the sealed fact list".to_owned(),
            ));
        };
        hidden_papers.push((*paper).clone());
    }
    let manifest_text = String::from_utf8_lossy(&canonical(manifest)?).into_owned();
    scan_leaks(&manifest_text, &hidden_papers, "manifest")?;
    Ok((hidden.to_vec(), universe))
}

fn task_key(task: &Value) -> Result<String> {
    Ok(sha256(&canonical(task)?))
}

/// Reject hidden paper identifiers or titles in text.
pub fn scan_leaks(text: &str, hidden_papers: &[Paper], where_: &str) -> Result<()> {
    let compact = title_key(text);
    for paper in hidden_papers {
        if text.contains(&paper.arxiv_id) || compact.contains(&title_key(&paper.title)) {
            return Err(VerificationError::Integrity(format!(
                "hidden paper {} leaked into {where_}",
                paper.arxiv_id
            )));
        }
    }
    Ok(())
}

fn check_responses(
    doc: &Value,
    frozen: &str,
    ids: &[String],
    arm: &str,
) -> Result<BTreeMap<String, String>> {
    let object = doc.as_object().ok_or_else(|| {
        VerificationError::Integrity(format!(
            "{arm} responses are not from the frozen {arm} artifact"
        ))
    })?;
    if object.get("artifact_sha256").and_then(Value::as_str) != Some(frozen) {
        return Err(VerificationError::Integrity(format!(
            "{arm} responses are not from the frozen {arm} artifact"
        )));
    }
    let responses = object
        .get("responses")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            VerificationError::Integrity(format!(
                "{arm} responses must cover exactly the hidden tasks"
            ))
        })?;
    let mut expected_ids = ids.to_vec();
    expected_ids.sort();
    let mut actual_ids: Vec<String> = responses.keys().cloned().collect();
    actual_ids.sort();
    if actual_ids != expected_ids {
        return Err(VerificationError::Integrity(format!(
            "{arm} responses must cover exactly the hidden tasks"
        )));
    }
    let mut output = BTreeMap::new();
    for (key, value) in responses {
        let Some(text) = value.as_str() else {
            return Err(VerificationError::Integrity(format!(
                "{arm} response is not text or is too long"
            )));
        };
        if text.trim().is_empty() || text.chars().count() > MAX_RESPONSE_CHARS {
            return Err(VerificationError::Integrity(format!(
                "{arm} response is not text or is too long"
            )));
        }
        output.insert(key.clone(), text.to_owned());
    }
    Ok(output)
}

fn verify_freeze(
    manifest: &Value,
    control: &[u8],
    candidate: &[u8],
    frozen: &Value,
) -> Result<Value> {
    let expected = freeze(manifest, control, candidate)?;
    for key in [
        "schema",
        "manifest_sha256",
        "control_sha256",
        "candidate_sha256",
    ] {
        if object_field(frozen, key) != object_field(&expected, key) {
            return Err(VerificationError::Integrity(format!(
                "freeze record mismatch: {key}"
            )));
        }
    }
    Ok(expected)
}

fn find_hidden_papers(hidden: &[Value], universe: &[Paper]) -> Result<Vec<Paper>> {
    let hidden_ids: BTreeSet<String> = hidden
        .iter()
        .map(task_paper)
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .collect();
    Ok(universe
        .iter()
        .filter(|paper| hidden_ids.contains(&paper.arxiv_id))
        .cloned()
        .collect())
}

fn check_artifact_leaks(control: &[u8], candidate: &[u8], hidden: &[Paper]) -> Result<()> {
    for (arm, blob) in [("control", control), ("candidate", candidate)] {
        let text = String::from_utf8_lossy(blob);
        scan_leaks(&text, hidden, &format!("{arm} artifact"))?;
    }
    Ok(())
}

fn hidden_task_ids(hidden: &[Value]) -> Result<Vec<String>> {
    hidden
        .iter()
        .map(|task| {
            task.get("id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| VerificationError::Integrity("malformed hidden task".to_owned()))
        })
        .collect()
}

fn checked_responses(
    expected: &Value,
    ids: &[String],
    control_responses: &Value,
    candidate_responses: &Value,
) -> Result<(BTreeMap<String, String>, BTreeMap<String, String>)> {
    let expected_control = object_field(expected, "control_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    let expected_candidate = object_field(expected, "candidate_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    let control_map = check_responses(control_responses, expected_control, ids, "control")?;
    let candidate_map = check_responses(candidate_responses, expected_candidate, ids, "candidate")?;
    Ok((control_map, candidate_map))
}

#[derive(Clone, Debug, Default)]
struct ArmScores {
    control: Vec<f64>,
    candidate: Vec<f64>,
}

fn mean(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(VerificationError::Integrity("empty score group".to_owned()));
    }
    let mut total = 0.0_f64;
    let mut compensation = 0.0_f64;
    for value in values {
        let next = total + *value;
        if total.abs() >= value.abs() {
            compensation += (total - next) + *value;
        } else {
            compensation += (*value - next) + total;
        }
        total = next;
    }
    #[allow(clippy::cast_precision_loss)]
    let count = values.len() as f64;
    Ok((total + compensation) / count)
}

/// Evaluate frozen artifacts and responses under default pinned policy.
pub fn evaluate(
    manifest: &Value,
    sealed: &Value,
    frozen: &Value,
    control: &[u8],
    candidate: &[u8],
    control_responses: &Value,
    candidate_responses: &Value,
) -> Result<Value> {
    evaluate_with_policy(
        manifest,
        sealed,
        frozen,
        control,
        candidate,
        control_responses,
        candidate_responses,
        &PinnedPolicy::default(),
    )
}

#[derive(Clone, Debug, Default)]
struct GradedTasks {
    per_paper: BTreeMap<String, ArmScores>,
    by_kind: BTreeMap<String, ArmScores>,
    feedback: Vec<Value>,
    trace: String,
}

struct PaperStats {
    base: Vec<f64>,
    cand: Vec<f64>,
    task_losses: u64,
    primary_tasks: u64,
    control_hits: u64,
    candidate_hits: u64,
}

fn grade_tasks(
    tasks: &[Value],
    arms: &[(&str, BTreeMap<String, String>)],
    universe: &[Paper],
    expected: &Value,
) -> Result<GradedTasks> {
    let mut graded = GradedTasks {
        trace: sha256(&canonical(expected)?),
        ..GradedTasks::default()
    };
    let mut forms = BTreeMap::new();
    for task in tasks {
        let paper_id = task_paper(task)?;
        let kind = task
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("malformed hidden task".to_owned()))?;
        let task_id = task
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| VerificationError::Integrity("malformed hidden task".to_owned()))?;
        for (arm, answers) in arms {
            let answer = answers.get(task_id).ok_or_else(|| {
                VerificationError::Integrity("missing response for hidden task".to_owned())
            })?;
            let (score, note) = grade_with_forms(task, answer, universe, &mut forms)?;
            let kind_scores = graded.by_kind.entry(kind.to_owned()).or_default();
            if *arm == "control" {
                kind_scores.control.push(score);
            } else {
                kind_scores.candidate.push(score);
            }
            if kind != "year" {
                let paper_scores = graded.per_paper.entry(paper_id.clone()).or_default();
                if *arm == "control" {
                    paper_scores.control.push(score);
                } else {
                    paper_scores.candidate.push(score);
                }
            }
            graded.trace =
                sha256(format!("{}:{task_id}:{arm}:{}", graded.trace, repr_f64(score)).as_bytes());
            if *arm == "candidate" && score < 1.0 {
                graded
                    .feedback
                    .push(json!({"task": task_id, "kind": kind, "note": note}));
            }
        }
    }
    Ok(graded)
}

fn summarize_papers(per_paper: &BTreeMap<String, ArmScores>) -> Result<PaperStats> {
    let mut stats = PaperStats {
        base: Vec::with_capacity(per_paper.len()),
        cand: Vec::with_capacity(per_paper.len()),
        task_losses: 0,
        primary_tasks: 0,
        control_hits: 0,
        candidate_hits: 0,
    };
    for row in per_paper.values() {
        if row.control.len() != row.candidate.len() {
            return Err(VerificationError::Integrity(
                "inconsistent task scores".to_owned(),
            ));
        }
        stats.base.push(mean(&row.control)?);
        stats.cand.push(mean(&row.candidate)?);
        stats.primary_tasks += u64::try_from(row.control.len()).unwrap_or(0);
        for (left, right) in row.control.iter().zip(&row.candidate) {
            if left.to_bits() == 1.0_f64.to_bits() {
                stats.control_hits += 1;
            }
            if right.to_bits() == 1.0_f64.to_bits() {
                stats.candidate_hits += 1;
            }
            if right < left {
                stats.task_losses += 1;
            }
        }
    }
    Ok(stats)
}

#[allow(clippy::cast_precision_loss)]
fn hits_mean(hits: u64, primary_tasks: u64) -> Result<f64> {
    if primary_tasks == 0 {
        return Err(VerificationError::Integrity("empty score group".to_owned()));
    }
    Ok(round_six(hits as f64 / primary_tasks as f64))
}

fn paper_counts(base: &[f64], cand: &[f64]) -> (u64, u64, u64) {
    let mut improved = 0_u64;
    let mut regressions = 0_u64;
    let mut tied = 0_u64;
    for (left, right) in base.iter().zip(cand) {
        if right > left {
            improved += 1;
        } else if right < left {
            regressions += 1;
        } else {
            tied += 1;
        }
    }
    (improved, regressions, tied)
}

#[allow(clippy::too_many_arguments)]
fn rejection_reasons(
    papers: usize,
    delta: f64,
    p_value: f64,
    task_losses: u64,
    regressions: u64,
    alpha: f64,
    min_delta: f64,
    max_regressions: i64,
    preserve_primary: bool,
) -> Vec<String> {
    let mut reasons = Vec::new();
    #[allow(clippy::cast_precision_loss)]
    let underpowered = 2.0_f64.powf(-(papers as f64)) > alpha;
    if underpowered {
        reasons.push(format!(
            "underpowered: {papers} hidden papers cannot reach p<={}",
            repr_f64(alpha)
        ));
    }
    if delta < min_delta {
        reasons.push(format!(
            "mean gain {} below {}",
            repr_f64(delta),
            repr_f64(min_delta)
        ));
    }
    if p_value > alpha {
        reasons.push(format!("p={} above {}", repr_f64(p_value), repr_f64(alpha)));
    }
    if preserve_primary && task_losses > 0 {
        reasons.push(format!("{task_losses} primary tasks regressed (limit 0)"));
    }
    if i64::try_from(regressions).unwrap_or(i64::MAX) > max_regressions {
        reasons.push(format!(
            "{regressions} papers regressed (limit {max_regressions})"
        ));
    }
    reasons
}

#[allow(clippy::too_many_arguments)]
fn verdict_body(
    manifest: &Value,
    expected: &Value,
    graded: &GradedTasks,
    stats: &PaperStats,
    control_responses: &Value,
    candidate_responses: &Value,
    alpha: f64,
    min_delta: f64,
    max_regressions: i64,
    reasons: Vec<String>,
    delta: f64,
    p_value: f64,
    improved: u64,
    regressions: u64,
    tied: u64,
    preserve_primary: bool,
    hidden_tasks: usize,
) -> Result<Value> {
    let mut by_kind_value = Map::new();
    for (kind, scores) in &graded.by_kind {
        by_kind_value.insert(
            kind.clone(),
            json!({
                "control": round_six(mean(&scores.control)?),
                "candidate": round_six(mean(&scores.candidate)?),
            }),
        );
    }
    let mut inputs = expected.as_object().cloned().unwrap_or_default();
    let hidden_meta = object_field(manifest, "hidden")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    inputs.insert(
        "commitment".to_owned(),
        hidden_meta
            .get("commitment")
            .cloned()
            .unwrap_or(Value::Null),
    );
    inputs.insert(
        "grader_sha256".to_owned(),
        object_field(manifest, "grader_sha256")
            .cloned()
            .unwrap_or(Value::Null),
    );
    inputs.insert(
        "control_responses_sha256".to_owned(),
        Value::String(sha256(&canonical(control_responses)?)),
    );
    inputs.insert(
        "candidate_responses_sha256".to_owned(),
        Value::String(sha256(&canonical(candidate_responses)?)),
    );
    let decision = if reasons.is_empty() {
        "accept"
    } else {
        "reject"
    };
    let mut body = Map::new();
    body.insert("schema".to_owned(), Value::String(SCHEMA.to_owned()));
    body.insert("decision".to_owned(), Value::String(decision.to_owned()));
    body.insert(
        "reasons".to_owned(),
        Value::Array(reasons.into_iter().map(Value::String).collect()),
    );
    body.insert(
        "policy".to_owned(),
        json!({"alpha": alpha, "min_delta": min_delta, "max_regressions": max_regressions}),
    );
    body.insert("inputs".to_owned(), Value::Object(inputs));
    body.insert("hidden_papers".to_owned(), json!(stats.base.len()));
    body.insert("hidden_tasks".to_owned(), json!(hidden_tasks));
    body.insert("primary_tasks".to_owned(), json!(stats.primary_tasks));
    body.insert("diagnostic_only".to_owned(), json!(["year"]));
    body.insert("by_kind".to_owned(), Value::Object(by_kind_value));
    body.insert(
        "control_mean".to_owned(),
        json!(hits_mean(stats.control_hits, stats.primary_tasks)?),
    );
    body.insert(
        "candidate_mean".to_owned(),
        json!(hits_mean(stats.candidate_hits, stats.primary_tasks)?),
    );
    body.insert("delta".to_owned(), json!(delta));
    body.insert("p_value".to_owned(), json!(p_value));
    body.insert("improved_papers".to_owned(), json!(improved));
    body.insert("regressed_papers".to_owned(), json!(regressions));
    body.insert(
        "regressed_primary_tasks".to_owned(),
        json!(stats.task_losses),
    );
    body.insert("preserve_primary".to_owned(), Value::Bool(preserve_primary));
    body.insert("tied_papers".to_owned(), json!(tied));
    body.insert(
        "trace_sha256".to_owned(),
        Value::String(graded.trace.clone()),
    );
    body.insert(
        "candidate_feedback".to_owned(),
        Value::Array(graded.feedback.clone()),
    );
    let body_value = Value::Object(body);
    let verdict_digest = sha256(&canonical(&body_value)?);
    let mut verdict = body_value;
    if let Value::Object(object) = &mut verdict {
        object.insert("verdict_sha256".to_owned(), Value::String(verdict_digest));
    }
    Ok(verdict)
}

/// Evaluate frozen artifacts and responses under an explicit policy.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_with_policy(
    manifest: &Value,
    sealed: &Value,
    frozen: &Value,
    control: &[u8],
    candidate: &[u8],
    control_responses: &Value,
    candidate_responses: &Value,
    policy: &PinnedPolicy,
) -> Result<Value> {
    let PinnedPolicy {
        alpha,
        min_delta,
        max_regressions,
    } = *policy;
    if alpha.to_bits() != 0.05_f64.to_bits()
        || min_delta.to_bits() != 0.05_f64.to_bits()
        || max_regressions != 0
    {
        return Err(VerificationError::Integrity(
            "policy differs from the pinned grader".to_owned(),
        ));
    }
    let (hidden, universe) = open_hidden(manifest, sealed)?;
    let expected = verify_freeze(manifest, control, candidate, frozen)?;
    let hidden_papers = find_hidden_papers(&hidden, &universe)?;
    check_artifact_leaks(control, candidate, &hidden_papers)?;
    let ids = hidden_task_ids(&hidden)?;
    let (control_map, candidate_map) =
        checked_responses(&expected, &ids, control_responses, candidate_responses)?;
    let arms = [("control", control_map), ("candidate", candidate_map)];
    let mut tasks = hidden.clone();
    tasks.sort_by(|left, right| {
        left.get("id")
            .and_then(Value::as_str)
            .cmp(&right.get("id").and_then(Value::as_str))
    });
    let graded = grade_tasks(&tasks, &arms, &universe, &expected)?;
    let stats = summarize_papers(&graded.per_paper)?;
    // Count primary gains from exact integer hit totals before dividing:
    // averaging rounded per-paper thirds can put a true 6/120 gain below the
    // inclusive 0.05 gate and shifts replay-visible means at half-even ties.
    let delta = if stats.primary_tasks == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let gain = stats.candidate_hits as f64 - stats.control_hits as f64;
        #[allow(clippy::cast_precision_loss)]
        let primary_tasks = stats.primary_tasks as f64;
        gain / primary_tasks
    };
    let p_value = hermes_evolve_stats::permutation::paired_permutation_pvalue_default(
        &stats.base,
        &stats.cand,
    )?;
    let (improved, regressions, tied) = paper_counts(&stats.base, &stats.cand);
    let preserve_primary = object_field(manifest, "preserve_primary")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let reasons = rejection_reasons(
        stats.base.len(),
        delta,
        p_value,
        stats.task_losses,
        regressions,
        alpha,
        min_delta,
        max_regressions,
        preserve_primary,
    );
    verdict_body(
        manifest,
        &expected,
        &graded,
        &stats,
        control_responses,
        candidate_responses,
        alpha,
        min_delta,
        max_regressions,
        reasons,
        delta,
        p_value,
        improved,
        regressions,
        tied,
        preserve_primary,
        hidden.len(),
    )
}

fn policy_number(value: &Value, field: &str) -> Result<f64> {
    value
        .as_number()
        .and_then(serde_json::Number::as_f64)
        .filter(|number| number.is_finite())
        .ok_or_else(|| VerificationError::Value(format!("invalid policy field: {field}")))
}

fn policy_from_verdict(verdict: &Value) -> Result<PinnedPolicy> {
    let mut policy = PinnedPolicy::default();
    let Some(policy_value) = verdict.get("policy") else {
        return Ok(policy);
    };
    let Some(object) = policy_value.as_object() else {
        return Err(VerificationError::Value("invalid policy".to_owned()));
    };
    for key in object.keys() {
        if !matches!(key.as_str(), "alpha" | "min_delta" | "max_regressions") {
            return Err(VerificationError::Value(format!(
                "unexpected policy field: {key}"
            )));
        }
    }
    if let Some(value) = object.get("alpha") {
        policy.alpha = policy_number(value, "alpha")?;
    }
    if let Some(value) = object.get("min_delta") {
        policy.min_delta = policy_number(value, "min_delta")?;
    }
    if let Some(value) = object.get("max_regressions") {
        let number = policy_number(value, "max_regressions")?;
        if number.fract() != 0.0
            || number < -9_223_372_036_854_775_808.0
            || number > 9_223_372_036_854_775_808.0
        {
            return Err(VerificationError::Value(
                "invalid policy field: max_regressions".to_owned(),
            ));
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            policy.max_regressions = number as i64;
        }
    }
    Ok(policy)
}

/// Independently recompute a verdict and require byte-identical output.
#[allow(clippy::too_many_arguments)]
pub fn replay(
    verdict: &Value,
    manifest: &Value,
    sealed: &Value,
    frozen: &Value,
    control: &[u8],
    candidate: &[u8],
    control_responses: &Value,
    candidate_responses: &Value,
) -> Result<Value> {
    let body_object = verdict
        .as_object()
        .ok_or_else(|| VerificationError::Integrity("verdict is not an object".to_owned()))?;
    let mut body = body_object.clone();
    body.remove("verdict_sha256");
    let body_value = Value::Object(body);
    let recorded = verdict
        .get("verdict_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    let expected_digest = sha256(&canonical(&body_value)?);
    if recorded != expected_digest.as_str() {
        return Err(VerificationError::Integrity(
            "verdict file was edited after it was written".to_owned(),
        ));
    }
    let policy = policy_from_verdict(verdict)?;
    let again = evaluate_with_policy(
        manifest,
        sealed,
        frozen,
        control,
        candidate,
        control_responses,
        candidate_responses,
        &policy,
    )?;
    if canonical(&again)? != canonical(verdict)? {
        return Err(VerificationError::Integrity(
            "replay disagrees with the recorded verdict".to_owned(),
        ));
    }
    Ok(again)
}

#[cfg(test)]
mod tests {
    #[test]
    fn generated_salts_are_full_width_os_random_values() {
        let first = super::random_salt();
        let second = super::random_salt();
        assert!(first.is_ok() && second.is_ok());
        if let (Ok(first), Ok(second)) = (first, second) {
            assert_eq!(first.len(), 64);
            assert!(first.bytes().all(|byte| byte.is_ascii_hexdigit()));
            assert_ne!(first, second);
        }
    }
}
