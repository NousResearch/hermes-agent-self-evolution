//! Report externally graded evidence timing without retaining tool or answer text.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::Zero;
use serde_json::{Map, Value, json};

use crate::decimal::Decimal;
use crate::economics::summarize;
use crate::error::{Result, VerificationError};
use crate::json::{canonical_string, is_sha256_str, strict_u64, truthy};
use crate::order_equivalence::{check_fixtures, check_inventory, validate_report};
use crate::util::{exact_sum, rational_to_f64};

const TERMINAL_KINDS: [&str; 5] = ["verified", "other", "empty", "pending", "length"];

fn usage_object(summary: &crate::economics::UsageSummary) -> Map<String, Value> {
    let mut object = Map::new();
    object.insert("model".to_owned(), Value::String(summary.model.clone()));
    object.insert("attempts".to_owned(), json!(summary.attempts));
    object.insert("verified".to_owned(), json!(summary.verified));
    object.insert("requests".to_owned(), json!(summary.requests));
    object.insert("prompt".to_owned(), json!(summary.prompt));
    object.insert("output".to_owned(), json!(summary.output));
    object.insert("cost".to_owned(), json!(summary.cost));
    object.insert(
        "cost_per_verified".to_owned(),
        summary
            .cost_per_verified
            .map_or(Value::Null, |value| json!(value)),
    );
    object.insert("cache_reports".to_owned(), json!(summary.cache_reports));
    object.insert(
        "cached".to_owned(),
        summary.cached.map_or(Value::Null, |value| json!(value)),
    );
    object.insert(
        "prompt_minus_cached".to_owned(),
        summary
            .prompt_minus_cached
            .map_or(Value::Null, |value| json!(value)),
    );
    object.insert(
        "cache_write_reports".to_owned(),
        json!(summary.cache_write_reports),
    );
    object.insert(
        "cache_writes".to_owned(),
        summary
            .cache_writes
            .map_or(Value::Null, |value| json!(value)),
    );
    object
}

fn summarize_attempts(model: &str, provider: &str, attempts: &Value) -> Result<Map<String, Value>> {
    if provider.trim().is_empty() {
        return Err(VerificationError::Value("expected one provider".to_owned()));
    }
    let Some(attempt_map) = attempts.as_object().filter(|map| !map.is_empty()) else {
        return Err(VerificationError::Value("expected attempts".to_owned()));
    };
    let mut terminal: BTreeMap<String, u64> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut verified = BTreeSet::new();
    let mut calls = 0_u64;
    let mut batches_after = 0_u64;
    let mut calls_after = 0_u64;
    let mut with_evidence = 0_u64;
    for (key, rows_value) in attempt_map {
        let Some(rows) = rows_value.as_array().filter(|rows| !rows.is_empty()) else {
            return Err(VerificationError::Value(
                "expected metered requests".to_owned(),
            ));
        };
        let mut available = false;
        let mut last_kind = "";
        for (index, row) in rows.iter().enumerate() {
            let rid = row.get("id").and_then(Value::as_str);
            let provider_ok = row.get("provider").and_then(Value::as_str) == Some(provider);
            let Some(rid) = rid.filter(|text| !text.trim().is_empty()) else {
                return Err(VerificationError::Value(
                    "missing, duplicate or mismatched request".to_owned(),
                ));
            };
            if !provider_ok || !seen.insert(rid.to_owned()) {
                return Err(VerificationError::Value(
                    "missing, duplicate or mismatched request".to_owned(),
                ));
            }
            let cache_ok = row
                .get("cache")
                .and_then(Value::as_object)
                .is_some_and(|cache| {
                    cache.contains_key("cached_tokens") && cache.contains_key("cache_write_tokens")
                });
            if !cache_ok {
                return Err(VerificationError::Value(
                    "missing cache accounting".to_owned(),
                ));
            }
            let count = row.get("calls").and_then(strict_u64);
            let evidence = row.get("evidence").and_then(Value::as_bool);
            let kind = row.get("kind").and_then(Value::as_str);
            let (Some(count), Some(evidence), Some(kind)) = (count, evidence, kind) else {
                return Err(VerificationError::Value("invalid batch fields".to_owned()));
            };
            if index + 1 < rows.len() {
                if kind != "batch" || count == 0 {
                    return Err(VerificationError::Value(
                        "expected an executed batch".to_owned(),
                    ));
                }
                calls = calls
                    .checked_add(count)
                    .ok_or_else(|| VerificationError::Value("call count overflow".to_owned()))?;
                if available {
                    batches_after = batches_after.checked_add(1).ok_or_else(|| {
                        VerificationError::Value("call count overflow".to_owned())
                    })?;
                    calls_after = calls_after.checked_add(count).ok_or_else(|| {
                        VerificationError::Value("call count overflow".to_owned())
                    })?;
                }
                available |= evidence;
            } else if count != 0 || evidence || !TERMINAL_KINDS.contains(&kind) {
                return Err(VerificationError::Value(
                    "expected a terminal request without executed actions".to_owned(),
                ));
            } else {
                last_kind = kind;
            }
        }
        *terminal.entry(last_kind.to_owned()).or_insert(0) += 1;
        if available {
            with_evidence += 1;
        }
        if last_kind == "verified" {
            if !available {
                return Err(VerificationError::Value(
                    "verified answer without prior evidence".to_owned(),
                ));
            }
            verified.insert(key.clone());
        }
    }
    let verified_list: Vec<String> = verified.into_iter().collect();
    let summary = summarize(model, attempts, &verified_list)?;
    let mut object = usage_object(&summary);
    object.insert("provider".to_owned(), Value::String(provider.to_owned()));
    let terminal_map: Map<String, Value> = terminal
        .into_iter()
        .map(|(kind, count)| (kind, json!(count)))
        .collect();
    object.insert("terminal".to_owned(), Value::Object(terminal_map));
    object.insert("calls".to_owned(), json!(calls));
    object.insert("with_evidence".to_owned(), json!(with_evidence));
    object.insert("post_evidence_batches".to_owned(), json!(batches_after));
    object.insert("post_evidence_calls".to_owned(), json!(calls_after));
    Ok(object)
}

fn row_cost_float(row: &Value) -> Result<f64> {
    row.get("cost")
        .and_then(Value::as_number)
        .and_then(serde_json::Number::as_f64)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| VerificationError::Value("invalid reported cost".to_owned()))
}

fn row_cost_rational(row: &Value) -> Result<BigRational> {
    let Some(cost) = row.get("cost") else {
        return Err(VerificationError::Value("invalid reported cost".to_owned()));
    };
    if let Some(number) = cost.as_number() {
        if let Some(unsigned) = number.as_u64() {
            return Ok(BigRational::from_integer(num_bigint::BigInt::from(
                unsigned,
            )));
        }
        if let Some(signed) = number.as_i64() {
            return Ok(BigRational::from_integer(num_bigint::BigInt::from(signed)));
        }
    }
    Decimal::from_value(cost)
        .and_then(|decimal| decimal.to_rational())
        .ok_or_else(|| VerificationError::Value("invalid reported cost".to_owned()))
}

/// Summarize one arm and optionally replay a shorter uniform request cap.
pub fn report(
    model: &str,
    provider: &str,
    attempts: &Value,
    request_cap: Option<i64>,
) -> Result<Value> {
    let full = summarize_attempts(model, provider, attempts)?;
    let Some(cap) = request_cap else {
        return Ok(Value::Object(full));
    };
    if cap < 1 {
        return Err(VerificationError::Value(
            "expected a positive integer request cap".to_owned(),
        ));
    }
    let cap_usize = usize::try_from(cap)
        .map_err(|_| VerificationError::Value("invalid request cap".to_owned()))?;
    let Some(attempt_map) = attempts.as_object() else {
        return Err(VerificationError::Value("expected attempts".to_owned()));
    };
    let mut prefixes = Map::new();
    let mut continued = 0_i64;
    let mut suffix_costs = Vec::new();
    for (key, rows_value) in attempt_map {
        let Some(rows) = rows_value.as_array() else {
            return Err(VerificationError::Value(
                "expected metered requests".to_owned(),
            ));
        };
        let mut prefix = rows[..rows.len().min(cap_usize)].to_vec();
        if rows.len() > cap_usize {
            let Some(last) = prefix.last_mut() else {
                return Err(VerificationError::Value("invalid request cap".to_owned()));
            };
            let Some(last_object) = last.as_object_mut() else {
                return Err(VerificationError::Value(
                    "expected metered requests".to_owned(),
                ));
            };
            last_object.insert("kind".to_owned(), Value::String("pending".to_owned()));
            last_object.insert("calls".to_owned(), json!(0));
            last_object.insert("evidence".to_owned(), Value::Bool(false));
            continued += 1;
            for row in &rows[cap_usize..] {
                suffix_costs.push(row_cost_float(row)?);
            }
        }
        prefixes.insert(key.clone(), Value::Array(prefix));
    }
    let cut = summarize_attempts(model, provider, &Value::Object(prefixes))?;
    let full_verified = full.get("verified").and_then(strict_u64).unwrap_or(0);
    let cut_verified = cut.get("verified").and_then(strict_u64).unwrap_or(0);
    let cut_pending = cut
        .get("terminal")
        .and_then(|terminal| terminal.get("pending"))
        .and_then(strict_u64)
        .unwrap_or(0);
    let verified_beyond = i64::try_from(full_verified)
        .unwrap_or(i64::MAX)
        .saturating_sub(i64::try_from(cut_verified).unwrap_or(i64::MAX));
    let unobserved = i64::try_from(cut_pending)
        .unwrap_or(i64::MAX)
        .saturating_sub(continued);
    let suffix_cost = exact_sum(&suffix_costs)?;
    let beyond = json!({
        "continued": continued,
        "verified": verified_beyond,
        "unobserved": unobserved,
        "requests": suffix_costs.len(),
        "cost": suffix_cost,
    });
    let mut result = full;
    result.insert("request_cap".to_owned(), json!(cap));
    result.insert("at_cap".to_owned(), Value::Object(cut));
    result.insert("beyond_cap".to_owned(), beyond);
    Ok(Value::Object(result))
}

/// Encode a trusted probe verdict without saving the probe, input, or output.
pub fn probe_receipt(
    request: &str,
    state: &str,
    check: &str,
    contract: &[u8],
    fixture: &[u8],
    passed: bool,
) -> Value {
    json!({
        "request": request,
        "state": state,
        "check": check,
        "passed": passed,
        "contract": crate::harness::sha256(contract),
        "fixture": crate::harness::sha256(fixture),
    })
}

/// Project a complete trusted single-source pytest run into batch receipts.
pub fn pytest_probes(report: &Value, request: &str, state: &str) -> Result<Vec<Value>> {
    let failed = validate_report(report, false)?;
    check_inventory(report, &[])?;
    let frozen_present = ["inputs_sha256", "runtime", "test_files"]
        .iter()
        .all(|key| report.get(key).is_some_and(truthy));
    if !frozen_present {
        return Err(VerificationError::Value(
            "pytest probes require frozen inputs, runtime and test inventory".to_owned(),
        ));
    }
    if report.get("source_sha256").and_then(Value::as_str) != Some(state)
        || request.trim().is_empty()
    {
        return Err(VerificationError::Value(
            "expected request and matching source snapshot".to_owned(),
        ));
    }
    check_fixtures(report, report)?;
    if report.get("unbound_runtime_imports").is_some_and(truthy) {
        return Err(VerificationError::Value(
            "unbound runtime imports; declare helpers via --evidence-input".to_owned(),
        ));
    }
    let mut bindings = Map::new();
    for key in ["conftest_sha256", "imports_sha256"] {
        if let Some(value) = report.get(key) {
            bindings.insert(key.to_owned(), value.clone());
        }
    }
    let bound = !bindings.is_empty();
    let check = if bound {
        "pytest-call-v3"
    } else {
        "pytest-call-v1"
    };
    if bound && let Some(test_files) = report.get("test_files") {
        let inventory = canonical_string(test_files)?;
        bindings.insert(
            "inventory_sha256".to_owned(),
            Value::String(crate::harness::sha256(inventory.as_bytes())),
        );
    }
    let runtime = report.get("runtime").cloned().unwrap_or(Value::Null);
    let inputs = report.get("inputs_sha256").cloned().unwrap_or(Value::Null);
    let files = report
        .get("test_files")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let Some(covered) = report.get("covered").and_then(Value::as_array) else {
        return Err(VerificationError::Value("invalid node list".to_owned()));
    };
    let bindings_value = Value::Object(bindings);
    let mut probes = Vec::with_capacity(covered.len());
    for node in covered {
        let Some(node) = node.as_str() else {
            return Err(VerificationError::Value("invalid node list".to_owned()));
        };
        let Some(file_digest) = files.get(node) else {
            return Err(VerificationError::Value(
                "pytest probes require frozen inputs, runtime and test inventory".to_owned(),
            ));
        };
        let mut parts = vec![runtime.clone(), inputs.clone(), file_digest.clone()];
        if bound {
            parts.push(bindings_value.clone());
        }
        let contract = canonical_string(&Value::Array(parts))?;
        probes.push(probe_receipt(
            request,
            state,
            check,
            contract.as_bytes(),
            node.as_bytes(),
            !failed.contains(node),
        ));
    }
    Ok(probes)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Identity {
    check: String,
    contract: String,
    fixture: String,
}

fn identity(label: &str) -> Identity {
    Identity {
        check: label.to_owned(),
        contract: String::new(),
        fixture: String::new(),
    }
}

fn bound_probes(row: &Value) -> Result<Vec<(Identity, bool)>> {
    let Some(probes) = row.get("probes").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "expected probe receipts instead of check labels on every batch".to_owned(),
        ));
    };
    if row.get("checks").is_some() {
        return Err(VerificationError::Value(
            "expected probe receipts instead of check labels on every batch".to_owned(),
        ));
    }
    let row_request = row.get("id").and_then(Value::as_str);
    let row_state = row.get("state").and_then(Value::as_str);
    let mut output = Vec::with_capacity(probes.len());
    for probe in probes {
        if probe.get("request").and_then(Value::as_str) != row_request
            || probe.get("state").and_then(Value::as_str) != row_state
        {
            return Err(VerificationError::Value(
                "probe belongs to another request or snapshot".to_owned(),
            ));
        }
        let Some(check) = probe.get("check").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "invalid probe ID or verdict".to_owned(),
            ));
        };
        let Some(passed) = probe.get("passed").and_then(Value::as_bool) else {
            return Err(VerificationError::Value(
                "invalid probe ID or verdict".to_owned(),
            ));
        };
        if check.is_empty() || check.trim() != check {
            return Err(VerificationError::Value(
                "invalid probe ID or verdict".to_owned(),
            ));
        }
        let contract = probe.get("contract").and_then(Value::as_str);
        let fixture = probe.get("fixture").and_then(Value::as_str);
        let (Some(contract), Some(fixture)) = (contract, fixture) else {
            return Err(VerificationError::Value(
                "expected contract and fixture SHA-256".to_owned(),
            ));
        };
        if !is_sha256_str(contract) || !is_sha256_str(fixture) {
            return Err(VerificationError::Value(
                "expected contract and fixture SHA-256".to_owned(),
            ));
        }
        output.push((
            Identity {
                check: check.to_owned(),
                contract: contract.to_owned(),
                fixture: fixture.to_owned(),
            },
            passed,
        ));
    }
    Ok(output)
}

fn final_checks(attempts: &Value, bound: bool) -> Result<BTreeMap<String, BTreeSet<Identity>>> {
    let Some(attempt_map) = attempts.as_object() else {
        return Err(VerificationError::Value("expected attempts".to_owned()));
    };
    let mut result = BTreeMap::new();
    for (key, rows_value) in attempt_map {
        let Some(rows) = rows_value.as_array().filter(|rows| !rows.is_empty()) else {
            return Err(VerificationError::Value(
                "expected metered requests".to_owned(),
            ));
        };
        let final_state = rows
            .last()
            .and_then(|row| row.get("state"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut passed = BTreeSet::new();
        let mut failed = BTreeSet::new();
        for row in rows {
            let Some(state) = row
                .get("state")
                .and_then(Value::as_str)
                .filter(|text| is_sha256_str(text))
            else {
                return Err(VerificationError::Value(
                    "expected a snapshot SHA-256 on every request".to_owned(),
                ));
            };
            if row.get("kind").and_then(Value::as_str) != Some("batch") {
                if row.get("checks").is_some() || row.get("probes").is_some() {
                    return Err(VerificationError::Value(
                        "only executed batches can supply checks".to_owned(),
                    ));
                }
                continue;
            }
            if bound {
                for (check, ok) in bound_probes(row)? {
                    if final_state.as_deref() == Some(state) {
                        if ok {
                            passed.insert(check);
                        } else {
                            failed.insert(check);
                        }
                    }
                }
                continue;
            }
            let Some(checks) = row.get("checks").and_then(Value::as_array) else {
                return Err(VerificationError::Value(
                    "expected distinct passed check IDs for every batch".to_owned(),
                ));
            };
            let mut batch_checks = BTreeSet::new();
            for item in checks {
                let Some(label) = item.as_str() else {
                    return Err(VerificationError::Value(
                        "expected distinct passed check IDs for every batch".to_owned(),
                    ));
                };
                if label.is_empty()
                    || label.trim() != label
                    || !batch_checks.insert(label.to_owned())
                {
                    return Err(VerificationError::Value(
                        "expected distinct passed check IDs for every batch".to_owned(),
                    ));
                }
            }
            if final_state.as_deref() == Some(state) {
                for label in batch_checks {
                    passed.insert(identity(&label));
                }
            }
        }
        let remaining: BTreeSet<Identity> = passed.difference(&failed).cloned().collect();
        result.insert(key.clone(), remaining);
    }
    Ok(result)
}

fn steps(attempts: &Value) -> Result<Vec<(usize, BigRational, BTreeSet<String>)>> {
    let Some(attempt_map) = attempts.as_object() else {
        return Err(VerificationError::Value("expected attempts".to_owned()));
    };
    let mut costs: BTreeMap<usize, BigRational> = BTreeMap::new();
    let mut wins: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for (key, rows_value) in attempt_map {
        let Some(rows) = rows_value.as_array() else {
            return Err(VerificationError::Value(
                "expected metered requests".to_owned(),
            ));
        };
        for (index, row) in rows.iter().enumerate() {
            let depth = index + 1;
            let cost = row_cost_rational(row)?;
            *costs.entry(depth).or_insert_with(BigRational::zero) += cost;
            if row.get("kind").and_then(Value::as_str) == Some("verified") {
                wins.entry(depth).or_default().insert(key.clone());
            }
        }
    }
    let max_depth = costs.keys().copied().max().unwrap_or(0);
    let mut output = Vec::with_capacity(max_depth);
    for depth in 1..=max_depth {
        output.push((
            depth,
            costs.get(&depth).cloned().unwrap_or_else(BigRational::zero),
            wins.get(&depth).cloned().unwrap_or_default(),
        ));
    }
    Ok(output)
}

fn row_has_any(row: &Value, keys: &[&str]) -> bool {
    row.as_object()
        .is_some_and(|object| keys.iter().any(|key| object.contains_key(*key)))
}

type FrontierMap = BTreeMap<String, BTreeSet<Identity>>;

fn frontier_checks(
    model: &str,
    provider: &str,
    control: &Value,
    candidate: &Value,
) -> Result<(FrontierMap, FrontierMap, bool)> {
    summarize_attempts(model, provider, control)?;
    summarize_attempts(model, provider, candidate)?;
    let (Some(control_map), Some(candidate_map)) = (control.as_object(), candidate.as_object())
    else {
        return Err(VerificationError::Value("expected attempts".to_owned()));
    };
    let same_cases = control_map.len() == candidate_map.len()
        && control_map
            .keys()
            .all(|key| candidate_map.contains_key(key));
    if !same_cases {
        return Err(VerificationError::Value(
            "expected the same cases in both arms".to_owned(),
        ));
    }
    let mut receipts = BTreeSet::new();
    for rows_value in control_map.values() {
        if let Some(rows) = rows_value.as_array() {
            for row in rows {
                if let Some(id) = row.get("id").and_then(Value::as_str) {
                    receipts.insert(id.to_owned());
                }
            }
        }
    }
    for (key, rows_value) in candidate_map {
        let Some(rows) = rows_value.as_array() else {
            continue;
        };
        let control_rows = control_map
            .get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (index, row) in rows.iter().enumerate() {
            let Some(id) = row.get("id").and_then(Value::as_str) else {
                continue;
            };
            if receipts.contains(id) && (index != 0 || control_rows.first() != Some(row)) {
                return Err(VerificationError::Value(
                    "only identical first receipts may be shared within a pair".to_owned(),
                ));
            }
        }
    }
    let track = [control_map, candidate_map].iter().any(|attempts| {
        attempts.values().any(|rows_value| {
            rows_value.as_array().is_some_and(|rows| {
                rows.iter()
                    .any(|row| row_has_any(row, &["checks", "state"]))
            })
        })
    });
    let bound = [control_map, candidate_map].iter().any(|attempts| {
        attempts.values().any(|rows_value| {
            rows_value
                .as_array()
                .is_some_and(|rows| rows.iter().any(|row| row_has_any(row, &["probes"])))
        })
    });
    let tracked = track || bound;
    let (baseline, proposed) = if tracked {
        (
            final_checks(control, bound)?,
            final_checks(candidate, bound)?,
        )
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };
    Ok((baseline, proposed, tracked))
}

/// Compare recorded prefixes under each control spend ceiling.
pub fn frontier(model: &str, provider: &str, control: &Value, candidate: &Value) -> Result<Value> {
    let (baseline, proposed, tracked) = frontier_checks(model, provider, control, candidate)?;
    let candidate_steps = steps(candidate)?;
    let mut step_index = 0_usize;
    let mut cap = 0_i64;
    let mut left_cost = BigRational::zero();
    let mut right_cost = BigRational::zero();
    let mut left = BTreeSet::new();
    let mut right = BTreeSet::new();
    let mut points = Vec::new();
    let mut hold = false;
    for (depth, cost, wins) in steps(control)? {
        left_cost += cost;
        left.extend(wins);
        while step_index < candidate_steps.len()
            && &right_cost + &candidate_steps[step_index].1 <= left_cost
        {
            let (candidate_depth, candidate_cost, candidate_wins) = &candidate_steps[step_index];
            cap = i64::try_from(*candidate_depth).unwrap_or(i64::MAX);
            right_cost += candidate_cost.clone();
            right.extend(candidate_wins.iter().cloned());
            step_index += 1;
        }
        let gained = right.difference(&left).count();
        let lost = left.difference(&right).count();
        let mut point = Map::new();
        point.insert(
            "control_cap".to_owned(),
            json!(i64::try_from(depth).unwrap_or(i64::MAX)),
        );
        point.insert("candidate_cap".to_owned(), json!(cap));
        point.insert(
            "control_cost".to_owned(),
            json!(rational_to_f64(&left_cost)?),
        );
        point.insert(
            "candidate_cost".to_owned(),
            json!(rational_to_f64(&right_cost)?),
        );
        point.insert("control_verified".to_owned(), json!(left.len()));
        point.insert("candidate_verified".to_owned(), json!(right.len()));
        point.insert("gained".to_owned(), json!(gained));
        point.insert("lost".to_owned(), json!(lost));
        if lost > 0 {
            hold = true;
        }
        if tracked {
            let mut lost_checks = 0_usize;
            for key in left.intersection(&right) {
                let baseline_checks = baseline.get(key).cloned().unwrap_or_default();
                let proposed_checks = proposed.get(key).cloned().unwrap_or_default();
                lost_checks += baseline_checks.difference(&proposed_checks).count();
            }
            if lost_checks > 0 {
                hold = true;
            }
            point.insert("lost_checks".to_owned(), json!(lost_checks));
        }
        points.push(Value::Object(point));
    }
    Ok(json!({"points": points, "hold": hold}))
}
