//! Select the best of several learned skills on one set of families, then
//! confirm only that skill on fresh families.
//!
//! `check DIR --campaign-sha256 DIGEST` refuses unsound campaign plans
//! before anything is spent, `select` names the leader from the selection
//! ledgers and opens its confirmation ledger, and `confirm` scores that
//! leader on fresh families. Every subcommand refuses a campaign `DIR` that
//! is itself a symbolic link or that reaches through one in its ancestors.
//! Each stage uses the content-placebo scorer and its attempt ledger. It
//! runs no model. Exit codes: 0 plans are sound, leader selected or
//! confirmed; 1 hold or unknown; 2 refused.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use num_rational::BigRational;
use serde_json::{Map, Value};

use crate::attempt_ledger::{self, Cell, LedgerOutcome, Recorded};
use crate::content_placebo::{
    ARMS, Comparison, PlaceboPlan, check_placebo_plan, compare_gains, is_name_list, round_two,
};
use crate::error::{Result, VerificationError};
use crate::grader_controls::check_report;
use crate::harness::sha256;
use crate::json::{dumps_default, is_sha256, is_sha256_str, parse_unique};
use crate::util::{
    MAX_DOCUMENT_BYTES, ensure_no_symlink_components, finite_f64_value, lock_campaign_folder,
    rational_to_f64, read_bounded, write_bytes,
};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "recorded rival campaign only; not permission to apply";
/// The two stages of a campaign, in the order they run.
pub const STAGES: [&str; 2] = ["select", "confirm"];
/// Plan fields that may differ between the two stages of one rival.
const PANEL: [&str; 3] = ["tasks_sha256", "families", "repeats"];
/// Plan fields that may differ between rivals in one stage.
const RIVAL: [&str; 4] = ["arms", "terms", "learned_from", "matched_sha256"];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// One learned skill in the campaign: its two pinned stage plans, its texts
/// and the matched-baselines report that cleared it.
pub struct Rival {
    /// Folder name inside the campaign directory.
    name: String,
    /// The selection-stage placebo plan.
    select: Value,
    /// The confirmation-stage placebo plan.
    confirm: Value,
    /// The three arm texts.
    texts: Value,
    /// The matched-baselines plan the texts follow.
    matched_plan: Value,
    /// The matched-baselines report.
    matched: Value,
    /// Digest of the selection plan file.
    select_sha256: String,
    /// Digest of the confirmation plan file.
    confirm_sha256: String,
    /// Independent origin groups per stage, when the campaign declares
    /// origins.
    units: Option<StageUnits>,
}

/// The independent origin groups of both stages, built from the campaign's
/// declared origins.
#[derive(Clone)]
struct StageUnits {
    /// The selection panel's groups of family names.
    select: Vec<Vec<String>>,
    /// The confirmation panel's groups of family names.
    confirm: Vec<Vec<String>>,
}

impl StageUnits {
    /// One stage's groups, identified by its stage name.
    fn groups(&self, stage: &str) -> &[Vec<String>] {
        if stage == "select" {
            &self.select
        } else {
            &self.confirm
        }
    }

    /// The number of groups of each stage, as a JSON object.
    fn counts(&self) -> Result<Value> {
        let mut counts = Map::new();
        for stage in STAGES {
            let count = u64::try_from(self.groups(stage).len())
                .map_err(|_| value_error("unit count exceeds the JSON integer range"))?;
            counts.insert(stage.to_owned(), Value::from(count));
        }
        Ok(Value::Object(counts))
    }
}

impl Rival {
    /// The rival's folder name inside the campaign directory.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// One stage's plan, identified by its stage name.
    pub fn plan(&self, stage: &str) -> &Value {
        if stage == "select" {
            &self.select
        } else {
            &self.confirm
        }
    }

    /// One stage's plan file digest, identified by its stage name.
    pub fn plan_sha256(&self, stage: &str) -> &str {
        if stage == "select" {
            &self.select_sha256
        } else {
            &self.confirm_sha256
        }
    }

    /// One arm's planned digest entry of the selection-stage plan.
    pub(crate) fn select_arm(&self, arm: &str) -> Option<&Value> {
        self.select
            .get("arms")
            .and_then(Value::as_object)
            .and_then(|arms| arms.get(arm))
    }

    /// The selection panel's independent origin groups, when the campaign
    /// declares origins.
    pub(crate) fn select_units(&self) -> Option<&[Vec<String>]> {
        self.units.as_ref().map(|units| units.select.as_slice())
    }

    /// The confirmation panel's independent origin groups, when the campaign
    /// declares origins.
    pub(crate) fn confirm_units(&self) -> Option<&[Vec<String>]> {
        self.units.as_ref().map(|units| units.confirm.as_slice())
    }

    /// The number of independent origin groups of each stage, when the
    /// campaign declares origins.
    pub(crate) fn unit_counts(&self) -> Result<Option<Value>> {
        match &self.units {
            Some(units) => Ok(Some(units.counts()?)),
            None => Ok(None),
        }
    }

    /// Rebind the selection plan digest to a learned-selection contract, so
    /// runs recorded under another selection rule cannot be reused.
    pub(crate) fn rebind_select_digest(&mut self, pin: &str) {
        self.select_sha256 = sha256(format!("{pin} {}", self.select_sha256).as_bytes());
    }

    /// Rebind both stage plan digests to a shared-confirmation contract, so
    /// ledgers recorded under another contract cannot be reused.
    pub(crate) fn rebind_digests(&mut self, pin: &str) {
        self.select_sha256 = sha256(format!("{pin} {}", self.select_sha256).as_bytes());
        self.confirm_sha256 = sha256(format!("{pin} {}", self.confirm_sha256).as_bytes());
    }
}

/// Rival names are strict lowercase folder names, so no name can carry a
/// path separator, a parent reference, a dot, a NUL, an absolute path or an
/// empty string out of the campaign folder.
fn is_rival_name(name: &str) -> bool {
    let mut characters = name.chars();
    match characters.next() {
        Some(first) if first.is_ascii_lowercase() || first.is_ascii_digit() => {}
        _ => return false,
    }
    characters.all(|character| {
        character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || matches!(character, '-' | '_')
    })
}

/// Origin names are lowercase labels that start with a letter or digit.
fn is_origin_label(text: &str) -> bool {
    let mut characters = text.chars();
    match characters.next() {
        Some(first) if first.is_ascii_lowercase() || first.is_ascii_digit() => {}
        _ => return false,
    }
    characters.all(|character| {
        character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || matches!(character, '.' | '_' | ':' | '/' | '@' | '#' | '+' | '-')
    })
}

/// The family names of one plan, in plan order.
fn panel_names(plan: &Value) -> Result<Vec<String>> {
    plan.get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named task families"))
        .map(|families| families.keys().cloned().collect())
}

/// The string items of one plan list field.
fn name_list(plan: &Value, field: &str) -> Vec<String> {
    plan.get(field)
        .and_then(Value::as_array)
        .map_or_default(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
}

/// Join families that share an origin, directly or through another family
/// of the panel.
fn group_units(
    families: &[String],
    origins: &BTreeMap<&str, BTreeSet<&str>>,
) -> Result<Vec<Vec<String>>> {
    let mut units: Vec<Vec<String>> = Vec::new();
    for family in families {
        let labels = origins
            .get(family.as_str())
            .ok_or_else(|| value_error("origins must label exactly the campaign's families"))?;
        let mut linked: Vec<Vec<String>> = Vec::new();
        let mut kept: Vec<Vec<String>> = Vec::new();
        for unit in units {
            let shares = unit.iter().any(|member| {
                origins
                    .get(member.as_str())
                    .is_some_and(|other| !other.is_disjoint(labels))
            });
            if shares {
                linked.push(unit);
            } else {
                kept.push(unit);
            }
        }
        let mut merged: Vec<String> = linked.concat();
        merged.push(family.to_owned());
        kept.push(merged);
        units = kept;
    }
    Ok(units)
}

/// Refuse a source shared between learning, selection and confirmation, and
/// return each stage's independent units.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the declared origins are
/// malformed, incomplete, shared between stages, or too few to test.
#[allow(clippy::cognitive_complexity)]
fn check_origins(given: &Value, rivals: &[Rival]) -> Result<StageUnits> {
    let object = given
        .as_object()
        .filter(|object| {
            object.len() == 2
                && object.contains_key("families")
                && object.contains_key("matched_tasks")
        })
        .ok_or_else(|| value_error("origins must label families and matched_tasks"))?;
    let first = rivals.first().ok_or_else(|| {
        value_error(
            "campaign must list at least two rivals and, optionally, origins and grader_controls",
        )
    })?;
    let select_panel = panel_names(first.plan("select"))?;
    let confirm_panel = panel_names(first.plan("confirm"))?;
    let mut learned: BTreeSet<String> = BTreeSet::new();
    let mut matched: BTreeSet<String> = BTreeSet::new();
    for rival in rivals {
        learned.extend(name_list(&rival.select, "learned_from"));
        if let Some(scenarios) = rival
            .matched_plan
            .get("scenarios")
            .and_then(Value::as_object)
        {
            matched.extend(scenarios.keys().cloned());
        }
    }
    let mut scored_names = learned.clone();
    scored_names.extend(select_panel.iter().cloned());
    scored_names.extend(confirm_panel.iter().cloned());
    for (kind, names) in [("families", &scored_names), ("matched_tasks", &matched)] {
        let entries = object
            .get(kind)
            .and_then(Value::as_object)
            .ok_or_else(|| value_error(format!("origins: {kind} must map names to origins")))?;
        let labeled: BTreeSet<String> = entries.keys().cloned().collect();
        if let Some(odd) = labeled.symmetric_difference(names).min() {
            return Err(value_error(format!(
                "origins must label exactly the campaign's {kind}: {odd}"
            )));
        }
        for (name, labels) in entries {
            let items = labels.as_array();
            let valid = is_name_list(Some(labels))
                && items.is_some_and(|items| {
                    !items.is_empty()
                        && items
                            .iter()
                            .all(|label| label.as_str().is_some_and(is_origin_label))
                });
            if !valid {
                return Err(value_error(format!(
                    "origins: {name} needs distinct lowercase origin names"
                )));
            }
        }
    }
    let family_labels: BTreeMap<&str, BTreeSet<&str>> = object
        .get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("origins: families must map names to origins"))?
        .iter()
        .map(|(family, labels)| {
            let names: BTreeSet<&str> = labels
                .as_array()
                .map_or(&[][..], Vec::as_slice)
                .iter()
                .map(|label| {
                    label
                        .as_str()
                        .ok_or_else(|| value_error("origins: families must map names to origins"))
                })
                .collect::<Result<_>>()?;
            Ok((family.as_str(), names))
        })
        .collect::<Result<_>>()?;
    let mut learning: BTreeSet<&str> = BTreeSet::new();
    for family in &learned {
        let Some(labels) = family_labels.get(family.as_str()) else {
            return Err(value_error(
                "origins must label exactly the campaign's families",
            ));
        };
        learning.extend(labels.iter().copied());
    }
    for task in &matched {
        let labels = object
            .get("matched_tasks")
            .and_then(Value::as_object)
            .and_then(|tasks| tasks.get(task))
            .and_then(Value::as_array)
            .ok_or_else(|| value_error("origins: matched_tasks must map names to origins"))?;
        learning.extend(labels.iter().filter_map(Value::as_str));
    }
    let mut select_used: BTreeSet<&str> = BTreeSet::new();
    for family in &select_panel {
        let Some(labels) = family_labels.get(family.as_str()) else {
            return Err(value_error(
                "origins must label exactly the campaign's families",
            ));
        };
        select_used.extend(labels.iter().copied());
    }
    let mut confirm_used: BTreeSet<&str> = BTreeSet::new();
    for family in &confirm_panel {
        let Some(labels) = family_labels.get(family.as_str()) else {
            return Err(value_error(
                "origins must label exactly the campaign's families",
            ));
        };
        confirm_used.extend(labels.iter().copied());
    }
    let used = [
        ("learning or matched", learning),
        ("select", select_used),
        ("confirm", confirm_used),
    ];
    for (index, (a, a_used)) in used.iter().enumerate() {
        for (b, b_used) in used.iter().skip(index + 1) {
            if let Some(shared) = a_used.intersection(b_used).next() {
                return Err(value_error(format!(
                    "one origin is used in both {a} and {b}: {shared}"
                )));
            }
        }
    }
    let select_groups = group_units(&select_panel, &family_labels)?;
    let confirm_groups = group_units(&confirm_panel, &family_labels)?;
    for (stage, groups) in [("select", &select_groups), ("confirm", &confirm_groups)] {
        if groups.len() < 5 {
            return Err(value_error(format!(
                "{stage}: {} independent origin groups; fewer than five can never reach p < 0.05",
                groups.len()
            )));
        }
    }
    Ok(StageUnits {
        select: select_groups,
        confirm: confirm_groups,
    })
}

/// Parse a strict JSON document from raw bytes.
pub(crate) fn parse_document(raw: &[u8]) -> Result<Value> {
    let text =
        std::str::from_utf8(raw).map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
    parse_unique(text)
}

/// Compare two objects ignoring the given keys.
fn same(a: &Value, b: &Value, free: &[&str], why: &str) -> Result<()> {
    fn strip<'a>(value: &'a Value, free: &[&str]) -> BTreeMap<&'a str, &'a Value> {
        value.as_object().map_or_default(|object| {
            object
                .iter()
                .filter(|(key, _)| !free.contains(&key.as_str()))
                .map(|(key, value)| (key.as_str(), value))
                .collect()
        })
    }
    if strip(a, free) == strip(b, free) {
        Ok(())
    } else {
        Err(value_error(why))
    }
}

/// Refuse a rival folder that is not a real directory, so no rival name can
/// reach files outside the campaign through a symbolic link.
fn check_rival_folder(folder: &Path, name: &str) -> Result<()> {
    let path = folder.join(name);
    let metadata = fs::symlink_metadata(&path)?;
    if metadata.file_type().is_symlink() {
        return Err(value_error(format!(
            "symbolic link refused: {}",
            path.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(value_error(format!(
            "expected a directory: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Read one campaign file, refusing symbolic links and oversized files.
fn read_campaign_file(folder: &Path, name: &str, file: &str) -> Result<Vec<u8>> {
    read_bounded(&folder.join(name).join(file), MAX_DOCUMENT_BYTES)
}

/// Build an all-unfinished panel for one plan: every planned cell holds one
/// attempt without a score.
fn blank_panel(placebo: &PlaceboPlan<'_>) -> Recorded {
    let mut cells: Vec<(Cell, Vec<Value>)> = Vec::new();
    let mut index = 0_i64;
    for arm in ARMS {
        for (task, variants) in &placebo.tasks {
            for variant in variants {
                for repeat in 0..placebo.repeats {
                    let mut attempt = Map::new();
                    attempt.insert("run".to_owned(), Value::from(index.to_string()));
                    attempt.insert("passed".to_owned(), Value::Null);
                    cells.push((
                        (
                            (*arm).to_owned(),
                            (*task).to_owned(),
                            (*variant).to_owned(),
                            repeat,
                        ),
                        vec![Value::Object(attempt)],
                    ));
                    index += 1;
                }
            }
        }
    }
    Recorded::from_cells(cells)
}

/// Score one stage's recorded cells against its plan and matched report,
/// ranking the selection stage by exact unrounded gains.
fn score(rival: &Rival, stage: &str, cells: &Recorded) -> Result<Comparison> {
    let plan = rival.plan(stage);
    let mut results = Map::new();
    for field in ["tasks_sha256", "grader_sha256"] {
        results.insert(
            field.to_owned(),
            plan.get(field)
                .cloned()
                .ok_or_else(|| value_error("plan has missing or extra fields"))?,
        );
    }
    results.insert("rows".to_owned(), attempt_ledger::rows_value(cells)?);
    compare_gains(
        plan,
        &rival.texts,
        &Value::Object(results),
        &rival.matched_plan,
        &rival.matched,
        Some(cells),
        stage == "select",
        rival.units.as_ref().map(|units| units.groups(stage)),
    )
}

/// Sum one per-arm count map in a placebo report.
fn per_arm_total(report: &Value, field: &str) -> Result<u64> {
    let counts = report
        .get(field)
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("placebo report is malformed"))?;
    let mut total = 0_u64;
    for count in counts.values() {
        let count = count
            .as_u64()
            .ok_or_else(|| value_error("placebo report is malformed"))?;
        total = total
            .checked_add(count)
            .ok_or_else(|| value_error("row count exceeds the JSON integer range"))?;
    }
    Ok(total)
}

/// Parse one stage ledger from bytes already read and refuse any run ID
/// already recorded in another ledger.
pub(crate) fn read_ledger_bytes(
    raw: &[u8],
    rival: &Rival,
    stage: &str,
    runs: &mut BTreeSet<String>,
) -> Result<Recorded> {
    let cells = attempt_ledger::read(raw, rival.plan(stage), rival.plan_sha256(stage))?;
    for (_, group) in cells.cells() {
        for one in group {
            let run = one
                .get("run")
                .and_then(Value::as_str)
                .ok_or_else(|| value_error("run is unnamed or reused"))?;
            if !runs.insert(run.to_owned()) {
                return Err(value_error("one run is recorded in two ledgers"));
            }
        }
    }
    Ok(cells)
}

/// Read one stage's ledger and refuse any run ID already recorded in another
/// ledger.
pub(crate) fn read_ledger(
    folder: &Path,
    rival: &Rival,
    stage: &str,
    runs: &mut BTreeSet<String>,
) -> Result<(Recorded, String)> {
    let raw = read_bounded(
        &folder.join(rival.name()).join(format!("{stage}.jsonl")),
        MAX_DOCUMENT_BYTES,
    )?;
    let cells = read_ledger_bytes(&raw, rival, stage, runs)?;
    Ok((cells, sha256(&raw)))
}

/// Refuse rivals whose confirmation ledger already exists.
fn no_confirmation(folder: &Path, names: &[&str]) -> Result<()> {
    for name in names {
        if fs::symlink_metadata(folder.join(name).join("confirm.jsonl")).is_ok() {
            return Err(value_error(format!(
                "{name}: confirmation was already started"
            )));
        }
    }
    Ok(())
}

/// Convert a name-to-digest map into a JSON object.
pub(crate) fn digest_values(digests: BTreeMap<String, String>) -> Value {
    Value::Object(
        digests
            .into_iter()
            .map(|(name, digest)| (name, Value::from(digest)))
            .collect(),
    )
}

/// Convert a name-to-count map into a JSON object.
pub(crate) fn count_values(counts: BTreeMap<String, u64>) -> Value {
    Value::Object(
        counts
            .into_iter()
            .map(|(name, count)| (name, Value::from(count)))
            .collect(),
    )
}

/// Read every pinned plan and refuse a campaign whose runs could not count.
///
/// Every check that needs no outcome runs here, before anything is spent. The
/// campaign folder itself and every existing ancestor must be reached without
/// symbolic links, so no campaign file can be read or written through one.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for an unpinned or unsound campaign
/// and [`VerificationError::Io`] when a pinned file cannot be read.
pub fn load(folder: &Path, pin: &str) -> Result<Vec<Rival>> {
    ensure_no_symlink_components(folder)?;
    let raw = read_bounded(&folder.join("campaign.json"), MAX_DOCUMENT_BYTES)?;
    load_document(folder, &raw, pin)
}

/// Validate a pinned campaign document and return its rivals.
#[allow(clippy::cognitive_complexity)]
#[allow(clippy::too_many_lines)]
pub(crate) fn load_document(folder: &Path, raw: &[u8], pin: &str) -> Result<Vec<Rival>> {
    if !is_sha256_str(pin) || sha256(raw) != pin {
        return Err(value_error("campaign digest mismatch"));
    }
    let campaign = parse_document(raw)?;
    let campaign_object = campaign.as_object().ok_or_else(|| {
        value_error(
            "campaign must list at least two rivals and, optionally, origins and grader_controls",
        )
    })?;
    if !campaign_object.contains_key("rivals")
        || campaign_object
            .keys()
            .any(|key| key != "rivals" && key != "origins" && key != "grader_controls")
    {
        return Err(value_error(
            "campaign must list at least two rivals and, optionally, origins and grader_controls",
        ));
    }
    let entries = campaign_object
        .get("rivals")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            value_error(
                "campaign must list at least two rivals and, optionally, origins and grader_controls",
            )
        })?;
    if entries.len() < 2 {
        return Err(value_error(
            "campaign must list at least two rivals and, optionally, origins and grader_controls",
        ));
    }
    let mut rivals: Vec<Rival> = Vec::new();
    let mut names: BTreeSet<String> = BTreeSet::new();
    for entry in entries {
        let entry = entry
            .as_object()
            .ok_or_else(|| value_error("rival has missing or extra fields"))?;
        if entry.len() != 3
            || !["name", "select_sha256", "confirm_sha256"]
                .iter()
                .all(|field| entry.contains_key(*field))
        {
            return Err(value_error("rival has missing or extra fields"));
        }
        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("rival names must be distinct lowercase folder names"))?;
        if !is_rival_name(name) || !names.insert(name.to_owned()) {
            return Err(value_error(
                "rival names must be distinct lowercase folder names",
            ));
        }
        check_rival_folder(folder, name)?;
        let raw_select = read_campaign_file(folder, name, "select.json")?;
        let raw_confirm = read_campaign_file(folder, name, "confirm.json")?;
        let raw_texts = read_campaign_file(folder, name, "texts.json")?;
        let raw_matched_plan = read_campaign_file(folder, name, "matched-plan.json")?;
        let raw_matched = read_campaign_file(folder, name, "matched.json")?;
        let matched_digest = sha256(&raw_matched);
        let matched_plan_digest = sha256(&raw_matched_plan);
        let rival = Rival {
            name: name.to_owned(),
            select: parse_document(&raw_select)?,
            confirm: parse_document(&raw_confirm)?,
            texts: parse_document(&raw_texts)?,
            matched_plan: parse_document(&raw_matched_plan)?,
            matched: parse_document(&raw_matched)?,
            select_sha256: sha256(&raw_select),
            confirm_sha256: sha256(&raw_confirm),
            units: None,
        };
        for stage in STAGES {
            let (plan, plan_digest, field) = if stage == "select" {
                (&rival.select, rival.select_sha256.as_str(), "select_sha256")
            } else {
                (
                    &rival.confirm,
                    rival.confirm_sha256.as_str(),
                    "confirm_sha256",
                )
            };
            let pinned = entry
                .get(field)
                .ok_or_else(|| value_error("rival has missing or extra fields"))?;
            if !is_sha256(pinned) || pinned.as_str() != Some(plan_digest) {
                return Err(value_error(format!("{name}: {stage} plan digest mismatch")));
            }
            let placebo = check_placebo_plan(plan)?;
            if plan.get("matched_sha256").and_then(Value::as_str) != Some(matched_digest.as_str()) {
                return Err(value_error(format!(
                    "{name}: matched report digest mismatch"
                )));
            }
            if plan.get("attempt_ledger") != Some(&Value::Bool(true)) {
                return Err(value_error(format!(
                    "{name}: {stage} plan must set attempt_ledger"
                )));
            }
            // Score an all-unfinished panel: every check that needs no outcome
            // runs before money is spent.
            let blank = blank_panel(&placebo);
            let scored = score(&rival, stage, &blank)?;
            let decision = scored
                .report
                .get("decision")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if decision != "unknown" {
                return Err(value_error(format!(
                    "{name}: matched baselines did not clear"
                )));
            }
        }
        if rival.matched.get("plan_sha256").and_then(Value::as_str)
            != Some(matched_plan_digest.as_str())
        {
            return Err(value_error(format!(
                "{name}: matched report used another plan"
            )));
        }
        same(
            &rival.select,
            &rival.confirm,
            &PANEL,
            &format!("{name}: stages differ in more than their tasks"),
        )?;
        rivals.push(rival);
    }
    let first = rivals.first().ok_or_else(|| {
        value_error(
            "campaign must list at least two rivals and, optionally, origins and grader_controls",
        )
    })?;
    for rival in &rivals {
        for stage in STAGES {
            same(
                rival.plan(stage),
                first.plan(stage),
                &RIVAL,
                &format!(
                    "{}: rivals must share the {stage} panel, settings and limits",
                    rival.name
                ),
            )?;
        }
    }
    let mut learned: BTreeSet<&str> = BTreeSet::new();
    for rival in &rivals {
        let digest = rival
            .select
            .pointer("/arms/learned")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("plan must name the four arms, with no skill for absent"))?;
        learned.insert(digest);
    }
    if learned.len() != rivals.len() {
        return Err(value_error("two rivals are the same skill"));
    }
    let select_plan = first.plan("select");
    let confirm_plan = first.plan("confirm");
    if select_plan.get("tasks_sha256") == confirm_plan.get("tasks_sha256") {
        return Err(value_error("both stages use one task set"));
    }
    let family_names = |plan: &Value| -> Result<BTreeSet<String>> {
        plan.get("families")
            .and_then(Value::as_object)
            .ok_or_else(|| value_error("plan needs named task families"))
            .map(|families| families.keys().cloned().collect())
    };
    let task_names = |plan: &Value| -> Result<BTreeSet<String>> {
        let families = plan
            .get("families")
            .and_then(Value::as_object)
            .ok_or_else(|| value_error("plan needs named task families"))?;
        let mut tasks = BTreeSet::new();
        for members in families.values() {
            let members = members
                .as_object()
                .ok_or_else(|| value_error("each family needs named tasks"))?;
            for task in members.keys() {
                tasks.insert(task.clone());
            }
        }
        Ok(tasks)
    };
    if !family_names(select_plan)?.is_disjoint(&family_names(confirm_plan)?) {
        return Err(value_error("a selection family is used for confirmation"));
    }
    if !task_names(select_plan)?.is_disjoint(&task_names(confirm_plan)?) {
        return Err(value_error("a selection task is used for confirmation"));
    }
    if let Some(given) = campaign_object.get("grader_controls") {
        let given = given
            .as_object()
            .filter(|given| {
                given.len() == STAGES.len() && STAGES.iter().all(|stage| given.contains_key(*stage))
            })
            .ok_or_else(|| value_error("grader_controls must pin a report for each stage"))?;
        for stage in STAGES {
            let raw = read_bounded(
                &folder.join(format!("{stage}-controls.json")),
                MAX_DOCUMENT_BYTES,
            )?;
            let pinned = given
                .get(stage)
                .ok_or_else(|| value_error("grader_controls must pin a report for each stage"))?;
            if !is_sha256(pinned) || pinned.as_str() != Some(sha256(&raw).as_str()) {
                return Err(value_error(format!(
                    "{stage}: grader control report digest mismatch"
                )));
            }
            // All rivals share the stage's tasks and grader.
            check_report(&parse_document(&raw)?, first.plan(stage))?;
        }
    }
    if let Some(origins) = campaign_object.get("origins") {
        let units = check_origins(origins, &rivals)?;
        for rival in &mut rivals {
            rival.units = Some(units.clone());
        }
    }
    Ok(rivals)
}

/// Rank by the smallest of the three control gains. Ties go to the rival
/// listed first.
///
/// Gains rank by exact unrounded value; the displayed scores round only for
/// reading, so close gains can look identical without being tied.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] when a ledger cannot be read.
#[allow(clippy::cognitive_complexity)]
#[allow(clippy::too_many_lines)]
fn choose_with_runs(
    folder: &Path,
    rivals: &[Rival],
    pin: &str,
) -> Result<(Value, BTreeSet<String>)> {
    let mut runs: BTreeSet<String> = BTreeSet::new();
    let mut ledgers: BTreeMap<String, String> = BTreeMap::new();
    let mut unscored: BTreeMap<String, u64> = BTreeMap::new();
    let mut retried: BTreeMap<String, u64> = BTreeMap::new();
    let mut gains: Vec<(String, BigRational)> = Vec::new();
    let mut unit_entry: Option<Value> = None;
    for rival in rivals {
        let (cells, digest) = read_ledger(folder, rival, "select", &mut runs)?;
        ledgers.insert(rival.name.clone(), digest);
        let got = score(rival, "select", &cells)?;
        unscored.insert(
            rival.name.clone(),
            per_arm_total(&got.report, "unscored_rows")?,
        );
        retried.insert(
            rival.name.clone(),
            per_arm_total(&got.report, "retried_rows")?,
        );
        if let Some(entry) = got.report.get("independent_units") {
            unit_entry = Some(entry.clone());
        }
        if !got.gains.is_empty() {
            let worst = got
                .gains
                .values()
                .min()
                .ok_or_else(|| value_error("placebo report is malformed"))?;
            gains.push((rival.name.clone(), worst.clone()));
        }
    }
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("campaign_sha256".to_owned(), Value::from(pin));
    report.insert("ledgers_sha256".to_owned(), digest_values(ledgers));
    report.insert("unscored_rows".to_owned(), count_values(unscored.clone()));
    report.insert("retried_rows".to_owned(), count_values(retried));
    if let Some(entry) = unit_entry {
        report.insert("independent_units".to_owned(), entry);
    }
    if unscored.values().any(|count| *count > 0) {
        // Show no gains: they could steer which rows get retried.
        report.insert("decision".to_owned(), Value::from("unknown"));
        report.insert("winner".to_owned(), Value::Null);
        return Ok((Value::Object(report), runs));
    }
    // Round only for display: close gains can look identical without being
    // tied.
    let mut shown = Map::new();
    let mut best: Option<BigRational> = None;
    let mut winner: Option<String> = None;
    for (name, gain) in &gains {
        let display = finite_f64_value(round_two(rational_to_f64(gain)?)?)?;
        shown.insert(name.clone(), display);
        let better = best.as_ref().is_none_or(|best| gain > best);
        if better {
            best = Some(gain.clone());
            winner = Some(name.clone());
        }
    }
    let Some(winner) = winner else {
        return Err(value_error("no rival has a gain over every control"));
    };
    report.insert("decision".to_owned(), Value::from("selected"));
    report.insert("winner".to_owned(), Value::from(winner));
    report.insert("gain_points".to_owned(), Value::Object(shown));
    Ok((Value::Object(report), runs))
}

/// Rank the rivals by their selection ledgers and report the leader.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] when a ledger cannot be read.
pub fn choose(folder: &Path, rivals: &[Rival], pin: &str) -> Result<Value> {
    choose_with_runs(folder, rivals, pin).map(|(report, _)| report)
}

/// The chooser of a selection or confirmation run: it reads the selection
/// ledgers, ranks the rivals, and returns its report with the run IDs it
/// saw, so the caller can refuse a run recorded in two ledgers.
pub(crate) type Choose<'a> =
    dyn Fn(&Path, &[Rival], &str) -> Result<(Value, BTreeSet<String>)> + 'a;

/// Name the leader, record the selection, and open its confirmation ledger.
///
/// Refuses when a leader was already selected or any rival already started
/// its confirmation. The campaign folder itself and every existing ancestor
/// must be reached without symbolic links.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the selection cannot be made
/// from the ledgers and [`VerificationError::Io`] on filesystem failures.
pub fn select(folder: &Path, rivals: &[Rival], pin: &str) -> Result<Value> {
    select_with(folder, rivals, pin, &choose_with_runs)
}

/// Name the leader with the given chooser, record the selection, and open
/// its confirmation ledger.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the selection cannot be made
/// from the ledgers and [`VerificationError::Io`] on filesystem failures.
pub(crate) fn select_with(
    folder: &Path,
    rivals: &[Rival],
    pin: &str,
    choose: &Choose<'_>,
) -> Result<Value> {
    ensure_no_symlink_components(folder)?;
    let _lock = lock_campaign_folder(folder)?;
    if fs::symlink_metadata(folder.join("selection.json")).is_ok() {
        return Err(value_error("a leader was already selected"));
    }
    let names: Vec<&str> = rivals.iter().map(Rival::name).collect();
    no_confirmation(folder, &names)?;
    let (report, _) = choose(folder, rivals, pin)?;
    let winner = report
        .get("winner")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty());
    if let Some(winner) = winner {
        let bytes = dumps_default(&report)?;
        write_bytes(&folder.join("selection.json"), bytes.as_bytes(), true)?;
        let rival = rivals
            .iter()
            .find(|rival| rival.name() == winner)
            .ok_or_else(|| value_error("rival names must be distinct lowercase folder names"))?;
        attempt_ledger::create(
            &folder.join(winner).join("confirm.jsonl"),
            rival.plan("confirm"),
            rival.plan_sha256("confirm"),
        )?;
    }
    Ok(report)
}

/// Score the selected leader's confirmation ledger on fresh families.
///
/// The selection record must still follow from the selection ledgers, and no
/// other rival may have started a confirmation. The campaign folder itself
/// and every existing ancestor must be reached without symbolic links.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] on filesystem failures.
pub fn confirm(folder: &Path, rivals: &[Rival], pin: &str) -> Result<Value> {
    confirm_with(folder, rivals, pin, &choose_with_runs)
}

/// Score the selected leader's confirmation ledger with the given chooser.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for unsound evidence and
/// [`VerificationError::Io`] on filesystem failures.
pub(crate) fn confirm_with(
    folder: &Path,
    rivals: &[Rival],
    pin: &str,
    choose: &Choose<'_>,
) -> Result<Value> {
    ensure_no_symlink_components(folder)?;
    let raw = read_bounded(&folder.join("selection.json"), MAX_DOCUMENT_BYTES)?;
    let (chosen, mut runs) = choose(folder, rivals, pin)?;
    if parse_document(&raw)? != chosen {
        return Err(value_error(
            "selection record does not follow from the selection ledgers",
        ));
    }
    let name = chosen
        .get("winner")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("selection record has no winner"))?;
    let rival = rivals
        .iter()
        .find(|rival| rival.name() == name)
        .ok_or_else(|| value_error("rival names must be distinct lowercase folder names"))?;
    let others: Vec<&str> = rivals
        .iter()
        .map(Rival::name)
        .filter(|other| *other != name)
        .collect();
    no_confirmation(folder, &others)?;
    let (cells, digest) = read_ledger(folder, rival, "confirm", &mut runs)?;
    let mut report = score(rival, "confirm", &cells)?.report;
    let object = report
        .as_object_mut()
        .ok_or_else(|| value_error("placebo report is malformed"))?;
    object.insert("scope".to_owned(), Value::from(SCOPE));
    object.insert("winner".to_owned(), Value::from(name));
    object.insert("campaign_sha256".to_owned(), Value::from(pin));
    object.insert("selection_sha256".to_owned(), Value::from(sha256(&raw)));
    object.insert("attempts_sha256".to_owned(), Value::from(digest));
    Ok(report)
}

/// Parsed arguments of one rival-confirmation subcommand.
struct RivalArgs {
    folder: PathBuf,
    campaign_sha256: String,
}

fn parse_rival_args(tokens: &[String]) -> Result<RivalArgs> {
    let mut folder: Option<String> = None;
    let mut campaign: Option<String> = None;
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = &tokens[index];
        if let Some(rest) = token.strip_prefix("--") {
            let (name, inline) = match rest.split_once('=') {
                Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
                None => (rest.to_owned(), None),
            };
            if name != "campaign-sha256" {
                return Err(value_error(format!("unrecognized option: --{name}")));
            }
            let value = if let Some(value) = inline {
                index += 1;
                value
            } else {
                let Some(value) = tokens.get(index + 1) else {
                    return Err(value_error("expected a value for --campaign-sha256"));
                };
                index += 2;
                value.clone()
            };
            if campaign.replace(value).is_some() {
                return Err(value_error("repeated option --campaign-sha256"));
            }
        } else {
            if folder.is_some() {
                return Err(value_error("expected one campaign folder"));
            }
            folder = Some(token.clone());
            index += 1;
        }
    }
    Ok(RivalArgs {
        folder: PathBuf::from(
            folder.ok_or_else(|| value_error("missing required campaign folder"))?,
        ),
        campaign_sha256: campaign
            .ok_or_else(|| value_error("missing required option --campaign-sha256"))?,
    })
}

/// Run one rival-confirmation subcommand and capture its output.
///
/// `check DIR --campaign-sha256 DIGEST` refuses unsound plans, `select DIR
/// --campaign-sha256 DIGEST` writes `selection.json` and opens the winner's
/// confirmation ledger, and `confirm DIR --campaign-sha256 DIGEST` scores
/// that ledger.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let Some(command) = args.first() else {
            return Err(value_error("missing command"));
        };
        if !matches!(command.as_str(), "check" | "select" | "confirm") {
            return Err(value_error(format!("unknown command: {command}")));
        }
        let parsed = parse_rival_args(&args[1..])?;
        let rivals = load(&parsed.folder, &parsed.campaign_sha256)?;
        let units = rivals.first().and_then(|rival| rival.units.as_ref());
        let report = match command.as_str() {
            "check" => {
                let mut report = Map::new();
                report.insert("scope".to_owned(), Value::from(SCOPE));
                report.insert("decision".to_owned(), Value::from("ready"));
                report.insert(
                    "rivals".to_owned(),
                    Value::Array(
                        rivals
                            .iter()
                            .map(|rival| Value::from(rival.name().to_owned()))
                            .collect(),
                    ),
                );
                if let Some(units) = units {
                    report.insert("independent_units".to_owned(), units.counts()?);
                }
                Value::Object(report)
            }
            "select" => select(&parsed.folder, &rivals, &parsed.campaign_sha256)?,
            _ => confirm(&parsed.folder, &rivals, &parsed.campaign_sha256)?,
        };
        let decision = report
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let code = i32::from(!matches!(
            decision,
            "ready" | "selected" | "content_supported"
        ));
        let stderr = if units.is_some() {
            String::new()
        } else {
            "note: no origins recorded; related families are not detected\n".to_owned()
        };
        Ok(LedgerOutcome {
            exit_code: code,
            stdout: format!("{}\n", dumps_default(&report)?),
            stderr,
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

/// Run one rival-confirmation subcommand, print its output, and return the
/// code.
pub fn run(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}
