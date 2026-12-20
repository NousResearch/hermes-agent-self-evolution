//! Host-side recovery of intermediate repair candidates, never completion claims.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{canonical_string, dumps_default, is_sha256_str, parse_unique, strict_i64};
use crate::repair_edits::{FileKind, files};
use crate::util::{MAX_DOCUMENT_BYTES, MAX_SOURCE_BYTES, is_within, read_bounded, resolve_path};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn path_to_posix(path: &Path) -> String {
    path.components()
        .filter_map(|component| match component {
            std::path::Component::Normal(value) => Some(value.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn base_digest(snapshot: &Path) -> Result<String> {
    let inventory = files(snapshot)?;
    let mut entries: Vec<(String, u32, PathBuf)> = Vec::with_capacity(inventory.len());
    for (path, info) in &inventory {
        if info.kind != FileKind::Regular {
            return Err(VerificationError::Value(
                "expected regular source files".to_owned(),
            ));
        }
        entries.push((path_to_posix(path), info.mode & 0o111, path.clone()));
    }
    let mut manifest = Vec::with_capacity(entries.len());
    for (name, mode, path) in entries {
        let bytes = read_bounded(&snapshot.join(path), MAX_SOURCE_BYTES)?;
        manifest.push(Value::Array(vec![
            Value::String(name),
            json!(mode),
            Value::String(sha256(&bytes)),
        ]));
    }
    let text = dumps_default(&Value::Array(manifest))?;
    Ok(sha256(text.as_bytes()))
}

fn must_be_separate(work: &Path, snapshot: &Path, store: &Path) -> Result<()> {
    let store_resolved = resolve_path(store)?;
    for root in [work, snapshot] {
        let root_resolved = resolve_path(root)?;
        if is_within(&store_resolved, &root_resolved) || is_within(&root_resolved, &store_resolved)
        {
            return Err(VerificationError::Value(
                "use a separate private store".to_owned(),
            ));
        }
    }
    Ok(())
}

fn atomic_store(target: &Path, data: &[u8]) -> Result<()> {
    let parent = target
        .parent()
        .ok_or_else(|| VerificationError::Value("invalid checkpoint target".to_owned()))?;
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(
            ".checkpoint.{}.{}.tmp",
            std::process::id(),
            counter
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&temporary) {
            Ok(mut file) => {
                if let Err(error) = file.write_all(data).and_then(|()| file.sync_all()) {
                    let _ = fs::remove_file(&temporary);
                    return Err(VerificationError::Io(error));
                }
                drop(file);
                if let Err(error) = fs::rename(&temporary, target) {
                    let _ = fs::remove_file(&temporary);
                    return Err(VerificationError::Io(error));
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(VerificationError::Io(error)),
        }
    }
    Err(VerificationError::Value(
        "could not create a checkpoint file".to_owned(),
    ))
}

/// Capture an eligible workspace edit under a content address.
pub fn capture(work: &Path, snapshot: &Path, store: &Path, step: i64) -> Result<Value> {
    capture_scoped(work, snapshot, store, step, None)
}

/// Capture an eligible workspace edit under an explicit source scope.
///
/// `allowed_files` replaces the default `agent/` Python scope and must name a
/// nonempty set of existing Python files in the snapshot. One out-of-scope
/// edit rejects the whole capture.
pub fn capture_scoped(
    work: &Path,
    snapshot: &Path,
    store: &Path,
    step: i64,
    allowed_files: Option<&BTreeSet<String>>,
) -> Result<Value> {
    if step < 0 {
        return Err(VerificationError::Value(
            "expected nonnegative decision index".to_owned(),
        ));
    }
    must_be_separate(work, snapshot, store)?;
    let result = crate::repair_edits::collect_scoped(work, snapshot, allowed_files)?;
    let Some(result_object) = result.as_object() else {
        return Err(VerificationError::Integrity(
            "invalid collect result".to_owned(),
        ));
    };
    if result_object.get("eligible") != Some(&Value::Bool(true)) {
        let mut receipt = Map::new();
        receipt.insert("step".to_owned(), json!(step));
        for (key, value) in result_object {
            receipt.insert(key.clone(), value.clone());
        }
        return Ok(Value::Object(receipt));
    }
    let Some(patches) = result_object.get("patches").cloned() else {
        return Err(VerificationError::Integrity(
            "invalid collect result".to_owned(),
        ));
    };
    let payload = json!({"base": base_digest(snapshot)?, "patches": patches});
    let data = canonical_string(&payload)?.into_bytes();
    let digest = sha256(&data);
    let target = store.join(&digest);
    let mut receipt = Map::new();
    receipt.insert("step".to_owned(), json!(step));
    for (key, value) in result_object {
        if key != "patches" {
            receipt.insert(key.clone(), value.clone());
        }
    }
    receipt.insert("sha256".to_owned(), Value::String(digest.clone()));
    if target.exists() {
        let existing = read_bounded(&target, MAX_DOCUMENT_BYTES)?;
        if existing == data {
            return Ok(Value::Object(receipt));
        }
    }
    if !store.exists() {
        fs::create_dir_all(store)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(store, fs::Permissions::from_mode(0o700));
        }
    }
    atomic_store(&target, &data)?;
    Ok(Value::Object(receipt))
}

/// Verify a captured checkpoint against the trusted snapshot and return edits.
pub fn recover(snapshot: &Path, store: &Path, digest: &str) -> Result<BTreeMap<String, String>> {
    if !is_sha256_str(digest) {
        return Err(VerificationError::Value(
            "invalid checkpoint address".to_owned(),
        ));
    }
    let data = read_bounded(&store.join(digest), MAX_DOCUMENT_BYTES)?;
    if sha256(&data) != digest {
        return Err(VerificationError::Value(
            "checkpoint content changed".to_owned(),
        ));
    }
    let text = std::str::from_utf8(&data)
        .map_err(|_| VerificationError::Value("invalid checkpoint content".to_owned()))?;
    let payload = parse_unique(text)?;
    let Some(payload_object) = payload.as_object() else {
        return Err(VerificationError::Value(
            "invalid checkpoint content".to_owned(),
        ));
    };
    let stored_base = payload_object.get("base").and_then(Value::as_str);
    let expected_base = base_digest(snapshot)?;
    if stored_base != Some(expected_base.as_str()) {
        return Err(VerificationError::Value(
            "different source snapshot".to_owned(),
        ));
    }
    let Some(patches_value) = payload_object.get("patches") else {
        return Err(VerificationError::Value(
            "invalid checkpoint content".to_owned(),
        ));
    };
    let Some(patches_object) = patches_value.as_object() else {
        return Err(VerificationError::Value(
            "invalid checkpoint content".to_owned(),
        ));
    };
    let mut patches = BTreeMap::new();
    for (path, text) in patches_object {
        let Some(text) = text.as_str() else {
            return Err(VerificationError::Value(
                "invalid checkpoint content".to_owned(),
            ));
        };
        patches.insert(path.clone(), text.to_owned());
    }
    Ok(patches)
}

fn identity(receipt: &Value, contract: &str) -> Result<(String, String)> {
    let eligible = receipt.get("eligible") == Some(&Value::Bool(true));
    let digest = receipt.get("sha256").and_then(Value::as_str);
    let Some(digest) = digest.filter(|value| is_sha256_str(value)) else {
        return Err(VerificationError::Value(
            "expected eligible checkpoint and frozen grading contract".to_owned(),
        ));
    };
    if !eligible || !is_sha256_str(contract) {
        return Err(VerificationError::Value(
            "expected eligible checkpoint and frozen grading contract".to_owned(),
        ));
    }
    Ok((digest.to_owned(), contract.to_owned()))
}

/// Regrade distinct prior edits newest first without accepting a submission.
///
/// Pass one stopped attempt's trusted capture history, not a worker-provided
/// list. Eligible receipts are tried newest first, skipping repeated content
/// addresses, up to `max_checks` distinct candidates. The verifier must grade
/// the whole edit in a fresh isolated sandbox against the supplied current
/// contract and return an explicit boolean; no historical verdict is reused.
pub fn recover_verified<F>(
    snapshot: &Path,
    store: &Path,
    receipts: &Value,
    contract: &str,
    verify: F,
    max_checks: i64,
) -> Result<Option<Value>>
where
    F: Fn(&BTreeMap<String, String>, &str) -> Result<bool>,
{
    if max_checks < 1 {
        return Err(VerificationError::Value(
            "expected a positive recovery budget".to_owned(),
        ));
    }
    let receipt_message = "expected ordered capture receipts";
    let Some(items) = receipts.as_array() else {
        return Err(VerificationError::Value(receipt_message.to_owned()));
    };
    let mut previous = -1_i64;
    let mut candidates: Vec<(i64, String)> = Vec::new();
    for row in items {
        let Some(object) = row.as_object() else {
            return Err(VerificationError::Value(receipt_message.to_owned()));
        };
        let Some(step) = object.get("step").and_then(strict_i64) else {
            return Err(VerificationError::Value(receipt_message.to_owned()));
        };
        let Some(eligible) = object.get("eligible").and_then(Value::as_bool) else {
            return Err(VerificationError::Value(receipt_message.to_owned()));
        };
        if step <= previous {
            return Err(VerificationError::Value(receipt_message.to_owned()));
        }
        previous = step;
        if eligible {
            let (digest, _) = identity(row, contract)?;
            candidates.push((step, digest));
        }
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (step, digest) in candidates.iter().rev() {
        if !seen.insert(digest.clone()) {
            continue;
        }
        let edits = recover(snapshot, store, digest)?;
        if verify(&edits, contract)? {
            if recover(snapshot, store, digest)? != edits {
                return Err(VerificationError::Value(
                    "verifier modified the candidate".to_owned(),
                ));
            }
            let checks = u64::try_from(seen.len()).unwrap_or(u64::MAX);
            return Ok(Some(json!({
                "decision": "candidate_only",
                "sha256": digest,
                "step": step,
                "contract": contract,
                "checks": checks,
            })));
        }
        if i64::try_from(seen.len()).ok() == Some(max_checks) {
            break;
        }
    }
    Ok(None)
}

type GradeFn = dyn Fn(&BTreeMap<String, String>, &str) -> Result<Value> + Send + Sync;

/// A handle to an in-flight speculative grade.
pub struct SpeculativeSession {
    snapshot: PathBuf,
    store: PathBuf,
    initial: (String, String),
    pending: Option<JoinHandle<Result<Value>>>,
    grade: Arc<GradeFn>,
    closed: bool,
}

impl SpeculativeSession {
    /// Join the grade against the trusted final capture and contract.
    pub fn finish(&mut self, final_receipt: &Value, final_contract: &str) -> Result<Value> {
        if self.closed {
            return Err(VerificationError::Integrity(
                "checkpoint grade already closed".to_owned(),
            ));
        }
        self.closed = true;
        let key = identity(final_receipt, final_contract)?;
        if key == self.initial {
            let Some(handle) = self.pending.take() else {
                return Err(VerificationError::Integrity(
                    "checkpoint grade unavailable".to_owned(),
                ));
            };
            let Ok(result) = handle.join() else {
                return Err(VerificationError::Integrity(
                    "checkpoint grade failed".to_owned(),
                ));
            };
            recover(&self.snapshot, &self.store, &key.0)?;
            return result;
        }
        let edits = recover(&self.snapshot, &self.store, &key.0)?;
        let grade: &GradeFn = &*self.grade;
        let result = grade(&edits, &key.1)?;
        recover(&self.snapshot, &self.store, &key.0)?;
        Ok(result)
    }
}

/// Start one isolated grade during generation and join it against a final capture.
pub fn speculative_grade<G>(
    snapshot: &Path,
    store: &Path,
    first: &Value,
    contract: &str,
    grade: G,
) -> Result<SpeculativeSession>
where
    G: Fn(&BTreeMap<String, String>, &str) -> Result<Value> + Send + Sync + 'static,
{
    let initial = identity(first, contract)?;
    let edits = recover(snapshot, store, &initial.0)?;
    let grade: Arc<GradeFn> = Arc::new(grade);
    let thread_grade = Arc::clone(&grade);
    let contract_owned = initial.1.clone();
    let pending = std::thread::spawn(move || {
        let grade: &GradeFn = &*thread_grade;
        grade(&edits, &contract_owned)
    });
    Ok(SpeculativeSession {
        snapshot: snapshot.to_path_buf(),
        store: store.to_path_buf(),
        initial,
        pending: Some(pending),
        grade,
        closed: false,
    })
}

/// Nominate bytes for independent acceptance without applying or approving them.
#[allow(clippy::too_many_arguments)]
pub fn challenge_submission<F>(
    snapshot: &Path,
    store: &Path,
    earlier: &[Value],
    final_receipt: &Value,
    submitted: bool,
    contract: &str,
    required: &[String],
    probes: &[String],
    grade: F,
) -> Result<Value>
where
    F: Fn(&BTreeMap<String, String>, &str) -> Result<Value>,
{
    if !submitted {
        return Err(VerificationError::Value(
            "expected normal submission".to_owned(),
        ));
    }
    if required.is_empty() || probes.is_empty() {
        return Err(VerificationError::Value(
            "expected distinct required and probe cases".to_owned(),
        ));
    }
    let mut cases = BTreeSet::new();
    for case in required.iter().chain(probes) {
        if case.is_empty() || !cases.insert(case.clone()) {
            return Err(VerificationError::Value(
                "expected distinct required and probe cases".to_owned(),
            ));
        }
    }
    let mut rows: Vec<(i64, String)> = Vec::new();
    for receipt in earlier.iter().chain(std::iter::once(final_receipt)) {
        let (digest, _) = identity(receipt, contract)?;
        let Some(step) = receipt.get("step").and_then(strict_i64) else {
            return Err(VerificationError::Value(
                "expected increasing checkpoint steps".to_owned(),
            ));
        };
        if step < 0 || rows.last().is_some_and(|(last, _)| step <= *last) {
            return Err(VerificationError::Value(
                "expected increasing checkpoint steps".to_owned(),
            ));
        }
        rows.push((step, digest));
    }
    let failures = |digest: &str| -> Result<Option<BTreeSet<String>>> {
        let edits = recover(snapshot, store, digest)?;
        let scores = grade(&edits, contract)?;
        let Some(scores_object) = scores.as_object() else {
            return Err(VerificationError::Value(
                "expected complete boolean grade".to_owned(),
            ));
        };
        let keys_match = scores_object.len() == cases.len()
            && cases.iter().all(|case| scores_object.contains_key(case));
        let all_bool = scores_object.values().all(Value::is_boolean);
        if !keys_match || !all_bool {
            return Err(VerificationError::Value(
                "expected complete boolean grade".to_owned(),
            ));
        }
        if required
            .iter()
            .any(|case| scores_object.get(case) != Some(&Value::Bool(true)))
        {
            return Ok(None);
        }
        let failed = probes
            .iter()
            .filter(|case| scores_object.get(*case) == Some(&Value::Bool(false)))
            .cloned()
            .collect();
        Ok(Some(failed))
    };
    let Some(mut chosen) = rows.pop() else {
        return Err(VerificationError::Value(
            "expected increasing checkpoint steps".to_owned(),
        ));
    };
    let Some(mut best) = failures(&chosen.1)? else {
        return Err(VerificationError::Value(
            "submission failed required checks".to_owned(),
        ));
    };
    let original = best.len();
    let mut seen = BTreeSet::new();
    seen.insert(chosen.1.clone());
    for (step, digest) in rows.into_iter().rev() {
        if best.is_empty() {
            break;
        }
        if !seen.insert(digest.clone()) {
            continue;
        }
        if let Some(failed) = failures(&digest)?
            && failed.is_subset(&best)
            && failed != best
        {
            best = failed;
            chosen = (step, digest);
        }
    }
    recover(snapshot, store, &chosen.1)?;
    Ok(json!({
        "decision": "candidate_only",
        "step": chosen.0,
        "sha256": chosen.1,
        "contract": contract,
        "fixed": original.saturating_sub(best.len()),
        "remaining": best.len(),
    }))
}
