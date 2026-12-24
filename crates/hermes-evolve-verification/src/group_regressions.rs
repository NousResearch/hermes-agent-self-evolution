//! Read-only check for a task family that did worse than with no skill.
//!
//! `group-regressions DIR DIGEST` reads a campaign recorded under a pinned
//! contract and reports whether a supported confirmation pools families in
//! a way that hides one family whose own gain over `absent` is negative. It
//! runs no model. Exit codes: 0 no family did worse; 1 one did, or it is
//! unknown, or the confirmation is not supported; 2 refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use num_rational::BigRational;
use num_traits::Zero;
use serde_json::{Map, Value};

use crate::attempt_ledger::{Cell, LedgerOutcome};
use crate::content_placebo::{ARMS, PlaceboPlan, check_placebo_plan, round_two};
use crate::error::{Result, VerificationError};
use crate::json::dumps_default;
use crate::label_sensitivity;
use crate::util::{finite_f64_value, rational_to_f64};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "recorded confirmation runs only; one family's result can be chance, and this is not permission to apply";

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// The plan's scored labels as the contrast functions read them.
fn optional_score(labels: &BTreeMap<Cell, bool>) -> BTreeMap<Cell, Option<bool>> {
    labels
        .iter()
        .map(|(cell, passed)| (cell.clone(), Some(*passed)))
        .collect()
}

/// Each family's exact gain in points over every control arm, as the scorer
/// computes it with that family alone.
///
/// The confirmation score pools every family; this recomputes the same
/// contrast one family at a time, even where declared origins join families
/// into one unit.
pub fn gains(
    plan: &Value,
    score: &BTreeMap<Cell, bool>,
) -> Result<BTreeMap<String, BTreeMap<String, BigRational>>> {
    let placebo = check_placebo_plan(plan)?;
    let mapped = optional_score(score);
    let mut out = BTreeMap::new();
    for (family, members) in &placebo.families {
        let mut controls = BTreeMap::new();
        for (control, exact) in
            ARMS.iter()
                .copied()
                .skip(1)
                .zip(crate::content_placebo::family_gain_points(
                    &placebo, &mapped, members,
                ))
        {
            controls.insert(control.to_owned(), exact);
        }
        out.insert((*family).to_owned(), controls);
    }
    Ok(out)
}

/// Count how often one task variant passed under one arm.
fn passes(
    labels: &BTreeMap<Cell, bool>,
    arm: &str,
    task: &str,
    variant: &str,
    repeats: i64,
) -> Result<u64> {
    let mut count = 0_u64;
    for repeat in 0..repeats {
        let passed = labels
            .get(&(arm.to_owned(), task.to_owned(), variant.to_owned(), repeat))
            .ok_or_else(|| value_error("no label for a planned confirmation run"))?;
        count = u64::from(*passed)
            .checked_add(count)
            .ok_or_else(|| value_error("pass count exceeds the JSON integer range"))?;
    }
    Ok(count)
}

/// Task variants that passed less often with the learned text than with no
/// skill, listed even where the rest of the family makes up for them.
fn fewer_passes(
    plan: &PlaceboPlan<'_>,
    labels: &BTreeMap<Cell, bool>,
    members: &[(&str, Vec<&str>)],
) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for (task, variants) in members {
        for variant in variants {
            let learned = passes(labels, "learned", task, variant, plan.repeats)?;
            let absent = passes(labels, "absent", task, variant, plan.repeats)?;
            if learned < absent {
                let mut entry = Map::new();
                entry.insert("task".to_owned(), Value::from((*task).to_owned()));
                entry.insert("variant".to_owned(), Value::from((*variant).to_owned()));
                entry.insert("learned_passes".to_owned(), Value::from(learned));
                entry.insert("absent_passes".to_owned(), Value::from(absent));
                out.push(Value::Object(entry));
            }
        }
    }
    Ok(out)
}

/// Compare each family's own gain over no skill and the task variants that
/// passed less often with the learned text.
///
/// As the scorer does, every retried row is counted again with all of them
/// held against the learned text; a family that only falls below zero then
/// makes the decision `unknown`.
pub fn regressions(
    plan: &Value,
    labels: &BTreeMap<Cell, bool>,
    retried: &BTreeSet<Cell>,
) -> Result<Value> {
    let placebo = check_placebo_plan(plan)?;
    let base_gains = gains(plan, labels)?;
    let worst: BTreeMap<Cell, bool> = labels
        .iter()
        .map(|(cell, passed)| {
            (
                cell.clone(),
                if retried.contains(cell) {
                    cell.0 != "learned"
                } else {
                    *passed
                },
            )
        })
        .collect();
    let floor = gains(plan, &worst)?;
    let negative = |controls: &BTreeMap<String, BigRational>| {
        controls
            .get("absent")
            .is_some_and(|gain| gain < &BigRational::zero())
    };
    let lost: BTreeSet<&String> = base_gains
        .iter()
        .filter(|(_, controls)| negative(controls))
        .map(|(family, _)| family)
        .collect();
    let unsure: Vec<String> = base_gains
        .keys()
        .filter(|family| !lost.contains(*family) && floor.get(*family).is_some_and(negative))
        .cloned()
        .collect();
    let decision = if lost.is_empty() {
        if unsure.is_empty() {
            "no_group_loss"
        } else {
            "unknown"
        }
    } else {
        "group_loss"
    };
    let mut groups = Map::new();
    for (family, members) in &placebo.families {
        let controls = base_gains
            .get(*family)
            .ok_or_else(|| value_error("a unit names a family the plan does not have"))?;
        let mut rounded = Map::new();
        for control in ARMS.iter().copied().skip(1) {
            let exact = controls
                .get(control)
                .ok_or_else(|| value_error("contrast report is malformed"))?;
            rounded.insert(
                control.to_owned(),
                finite_f64_value(round_two(rational_to_f64(exact)?)?)?,
            );
        }
        let mut entry = Map::new();
        entry.insert(
            "tasks".to_owned(),
            Value::from(
                u64::try_from(members.len())
                    .map_err(|_| value_error("task count exceeds the JSON integer range"))?,
            ),
        );
        entry.insert("gain_points".to_owned(), Value::Object(rounded));
        entry.insert(
            "fewer_passes_than_no_skill".to_owned(),
            Value::Array(fewer_passes(&placebo, labels, members)?),
        );
        groups.insert((*family).to_owned(), Value::Object(entry));
    }
    let mut report = Map::new();
    report.insert("decision".to_owned(), Value::from(decision));
    report.insert(
        "worse_than_no_skill".to_owned(),
        Value::Array(
            lost.iter()
                .map(|family| Value::String((*(*family)).clone()))
                .collect(),
        ),
    );
    report.insert(
        "worse_if_retries_count_against".to_owned(),
        Value::Array(unsure.into_iter().map(Value::String).collect()),
    );
    report.insert("repeats".to_owned(), Value::from(placebo.repeats));
    report.insert("groups".to_owned(), Value::Object(groups));
    Ok(Value::Object(report))
}

/// Report whether a supported confirmation hides a task family that did
/// worse than with no skill.
///
/// A confirmation that is held, unknown, or has unscored rows gets no family
/// figures: they would invite picking the families that did well.
pub fn report(folder: &Path, pin: &str) -> Result<Value> {
    let loaded = label_sensitivity::load(folder, pin)?;
    let confirmation = &loaded.confirmation;
    let decision = confirmation
        .get("decision")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("confirmation report has no decision"))?;
    let mut base = Map::new();
    base.insert("scope".to_owned(), Value::from(SCOPE));
    base.insert("confirmation".to_owned(), Value::from(decision));
    base.insert(
        "winner".to_owned(),
        confirmation.get("winner").cloned().unwrap_or(Value::Null),
    );
    base.insert(
        "attempts_sha256".to_owned(),
        confirmation
            .get("attempts_sha256")
            .cloned()
            .unwrap_or(Value::Null),
    );
    if decision != "content_supported" {
        let reasons = confirmation
            .get("reasons")
            .cloned()
            .ok_or_else(|| value_error("confirmation report has no reasons"))?;
        base.insert("decision".to_owned(), Value::from("not_supported"));
        base.insert("reasons".to_owned(), reasons);
        base.insert("groups".to_owned(), Value::Null);
        return Ok(Value::Object(base));
    }
    let mut pooled = Map::new();
    for (control, entry) in confirmation
        .get("against")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("confirmation report has no contrasts"))?
    {
        let gain = entry
            .get("gain_points")
            .cloned()
            .ok_or_else(|| value_error("contrast report is malformed"))?;
        pooled.insert(control.clone(), gain);
    }
    let name = confirmation
        .get("winner")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("selection record has no winner"))?;
    let rival = loaded
        .rivals
        .iter()
        .find(|rival| rival.name() == name)
        .ok_or_else(|| value_error("rival is not in the campaign"))?;
    let (labels, retried) =
        label_sensitivity::confirmed_rows(folder, &loaded.rivals, confirmation)?;
    let groups = regressions(rival.plan("confirm"), &labels, &retried)?;
    base.insert("pooled_gain_points".to_owned(), Value::Object(pooled));
    for (key, value) in groups
        .as_object()
        .ok_or_else(|| value_error("regressions report is malformed"))?
    {
        base.insert(key.clone(), value.clone());
    }
    Ok(Value::Object(base))
}

fn parse_args(tokens: &[String]) -> Result<(PathBuf, String)> {
    let mut positionals = Vec::new();
    let mut after_separator = false;
    for token in tokens {
        if !after_separator && token == "--" {
            after_separator = true;
            continue;
        }
        if !after_separator && token.starts_with("--") {
            return Err(value_error(format!("unrecognized option: {token}")));
        }
        positionals.push(token);
    }
    let [folder, digest] = positionals.as_slice() else {
        return Err(value_error("expected DIR DIGEST"));
    };
    Ok((PathBuf::from(*folder), (*digest).clone()))
}

/// Run one group-regressions report and capture its output.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let (folder, pin) = parse_args(args)?;
        let report = report(&folder, &pin)?;
        let clean = report.get("decision").and_then(Value::as_str) == Some("no_group_loss");
        Ok(LedgerOutcome {
            exit_code: i32::from(!clean),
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

/// Run one group-regressions report, print its output, and return the code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}
