//! Read-only sensitivity of a supported confirmation to wrong pass/fail labels.
//!
//! `label-sensitivity DIR DIGEST` reads a campaign recorded under
//! `campaign.json`, `learned-selection.json`, or `shared-confirmation.json`
//! and finds how few recorded labels would undo its support. It runs no model.
//! Exit codes: 0 supported with an exact number, 1 no exact number, 2 refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use serde_json::{Map, Value};

use crate::attempt_ledger::{Cell, LedgerOutcome};
use crate::content_placebo::{ARMS, PlaceboPlan, cell_score, check_placebo_plan, contrast_entry};
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::dumps_default;
use crate::rival_confirmation::{self, Rival};
use crate::util::{MAX_DOCUMENT_BYTES, ensure_no_symlink_components, read_bounded};
use crate::{learned_selection, shared_confirmation};

/// Limit of the claim supported by this report.
pub const SCOPE: &str =
    "recorded confirmation labels only; not an error rate, and not permission to apply";
/// Largest unit count whose contrast is always computed without sampling.
pub const EXACT_UNITS: usize = 24;
/// Subset-sum and count budget before settling for explicit bounds.
pub const WORK: u64 = 1 << 24;

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

#[derive(Clone)]
struct Item {
    cost: usize,
    lost: BigRational,
    cells: Vec<Cell>,
}

#[derive(Clone)]
struct Best {
    lost: BigRational,
    cells: Option<Vec<Cell>>,
}

impl Best {
    fn zero() -> Self {
        Self {
            lost: BigRational::zero(),
            cells: None,
        }
    }
}

fn label_passed(
    score: &BTreeMap<Cell, Option<bool>>,
    arm: &str,
    task: &str,
    variant: &str,
    repeat: i64,
) -> Result<bool> {
    score
        .get(&(arm.to_owned(), task.to_owned(), variant.to_owned(), repeat))
        .map(|passed| *passed == Some(true))
        .ok_or_else(|| value_error("no score for a planned confirmation run"))
}

/// Build every per-repeat way to lose some of one unit's lead.
#[allow(clippy::cognitive_complexity)]
fn items(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    control: &str,
    units: &[Vec<String>],
) -> Result<Vec<Vec<Item>>> {
    let repeats = BigInt::from(plan.repeats);
    let mut out = Vec::with_capacity(units.len());
    for unit in units {
        let mut unit_items = Vec::new();
        for family in unit {
            let (_, members) = plan
                .families
                .iter()
                .find(|(name, _)| *name == family.as_str())
                .ok_or_else(|| value_error("a unit names a family the plan does not have"))?;
            let lost = BigRational::new(
                BigInt::from(1),
                &repeats * BigInt::from(members.len()) * BigInt::from(unit.len()),
            );
            for (task, variants) in members {
                for repeat in 0..plan.repeats {
                    let mut learned_passes = true;
                    for variant in variants {
                        learned_passes &= label_passed(score, "learned", task, variant, repeat)?;
                    }
                    let first = variants
                        .first()
                        .ok_or_else(|| value_error("tasks and variants must be distinct"))?;
                    if learned_passes {
                        unit_items.push(Item {
                            cost: 1,
                            lost: lost.clone(),
                            cells: vec![(
                                "learned".to_owned(),
                                (*task).to_owned(),
                                (*first).to_owned(),
                                repeat,
                            )],
                        });
                    }
                    let mut failed = Vec::new();
                    for variant in variants {
                        if !label_passed(score, control, task, variant, repeat)? {
                            failed.push((
                                control.to_owned(),
                                (*task).to_owned(),
                                (*variant).to_owned(),
                                repeat,
                            ));
                        }
                    }
                    if !failed.is_empty() {
                        unit_items.push(Item {
                            cost: failed.len(),
                            lost: lost.clone(),
                            cells: failed,
                        });
                    }
                }
            }
        }
        out.push(unit_items);
    }
    Ok(out)
}

/// Exact zero-one knapsack: most lead removable by each changed-label count.
fn best(items: &[Item], cap: usize) -> Result<Vec<Best>> {
    let mut best = vec![Best::zero(); cap + 1];
    let mut used: BTreeMap<(usize, BigRational), usize> = BTreeMap::new();
    let mut ordered = items.to_vec();
    ordered.sort_by(|left, right| {
        left.cost
            .cmp(&right.cost)
            .then_with(|| left.lost.cmp(&right.lost))
    });
    for item in ordered {
        let count = used.entry((item.cost, item.lost.clone())).or_default();
        *count = count
            .checked_add(1)
            .ok_or_else(|| value_error("label count exceeds the supported range"))?;
        if (*count)
            .checked_mul(item.cost)
            .is_none_or(|copies| copies > cap)
        {
            continue;
        }
        for k in (item.cost..=cap).rev() {
            let candidate = &best[k - item.cost].lost + &item.lost;
            if candidate > best[k].lost {
                let mut cells = item.cells.clone();
                if let Some(previous) = &best[k - item.cost].cells {
                    cells.extend(previous.iter().cloned());
                }
                best[k] = Best {
                    lost: candidate,
                    cells: Some(cells),
                };
            }
        }
    }
    Ok(best)
}

fn subset_sums(weights: &[BigInt]) -> Vec<BigInt> {
    let mut sums = vec![BigInt::zero()];
    for weight in weights {
        let mut grown = Vec::with_capacity(sums.len());
        for sum in &sums {
            grown.push(sum + weight);
        }
        sums.append(&mut grown);
    }
    sums
}

fn greatest_common_divisor(mut left: BigInt, mut right: BigInt) -> BigInt {
    left = left.abs();
    right = right.abs();
    while !right.is_zero() {
        let remainder = left % &right;
        left = right;
        right = remainder;
    }
    left
}

fn least_common_multiple(left: &BigInt, right: &BigInt) -> BigInt {
    if left.is_zero() || right.is_zero() {
        return BigInt::zero();
    }
    let divisor = greatest_common_divisor(left.clone(), right.clone());
    left / divisor * right
}

type ScaledUnitRow = (BigInt, Vec<BigInt>, Vec<Option<Vec<Cell>>>);

struct Searcher {
    lead: Vec<BigInt>,
    best: Vec<Vec<BigInt>>,
    chains: Vec<Vec<Option<Vec<Cell>>>>,
    rest: Vec<Vec<BigInt>>,
    enough: BigInt,
    half: usize,
}

struct Timeout;

impl Searcher {
    #[allow(clippy::too_many_lines)]
    fn new(
        items: &[Vec<Item>],
        lead: &[BigRational],
        cap: usize,
        cutoff: &BigRational,
    ) -> Result<Self> {
        let unit_best = items
            .iter()
            .map(|one| best(one, cap))
            .collect::<Result<Vec<_>>>()?;
        let mut scale = BigInt::one();
        for value in lead {
            scale = least_common_multiple(&scale, value.denom());
        }
        for one in &unit_best {
            for entry in one {
                scale = least_common_multiple(&scale, entry.lost.denom());
            }
        }
        let scaled = |value: &BigRational| (value * &scale).to_integer();
        let mut rows: Vec<ScaledUnitRow> = lead
            .iter()
            .zip(unit_best)
            .map(|(lead, one)| {
                (
                    scaled(lead),
                    one.iter().map(|entry| scaled(&entry.lost)).collect(),
                    one.into_iter().map(|entry| entry.cells).collect(),
                )
            })
            .collect();
        rows.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
        let mut lead = Vec::with_capacity(rows.len());
        let mut best = Vec::with_capacity(rows.len());
        let mut chains = Vec::with_capacity(rows.len());
        for (one_lead, one_best, one_chains) in rows {
            lead.push(one_lead);
            best.push(one_best);
            chains.push(one_chains);
        }
        let mut rest = vec![vec![BigInt::zero(); cap + 1]; lead.len() + 1];
        for unit in (0..lead.len()).rev() {
            for k in 0..=cap {
                let mut most = BigInt::zero();
                for j in 0..=k {
                    let candidate = &best[unit][j] + &rest[unit + 1][k - j];
                    if candidate > most {
                        most = candidate;
                    }
                }
                rest[unit][k] = most;
            }
        }
        let power = BigInt::one() << lead.len();
        let scaled_cutoff = cutoff * BigRational::from_integer(power);
        let numerator = scaled_cutoff.numer();
        let denominator = scaled_cutoff.denom();
        if numerator.is_negative() {
            return Err(value_error("cutoff must be positive"));
        }
        let enough = (numerator + denominator - BigInt::one()) / denominator;
        let half = lead.len() / 2;
        Ok(Self {
            lead,
            best,
            chains,
            rest,
            enough,
            half,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fails(
        &self,
        values: &[BigInt],
        extra: BigInt,
        tests: u64,
        known: &mut BTreeMap<(Vec<BigInt>, BigInt), bool>,
    ) -> std::result::Result<bool, Timeout> {
        let key = (values.to_vec(), extra);
        if let Some(answer) = known.get(&key) {
            return Ok(*answer);
        }
        if !u64::try_from(known.len()).is_ok_and(|length| length < tests) {
            return Err(Timeout);
        }
        let extra = &key.1;
        let mut right = subset_sums(&values[self.half..]);
        right.sort();
        let mut count = BigInt::zero();
        for partial in subset_sums(&values[..self.half]) {
            let bound = extra - partial;
            count += BigInt::from(right.partition_point(|value| value <= &bound));
        }
        let answer = count >= self.enough;
        known.insert(key, answer);
        Ok(answer)
    }

    fn place(
        &self,
        unit: usize,
        left: usize,
        values: &[BigInt],
        spent: &[usize],
        tests: u64,
        known: &mut BTreeMap<(Vec<BigInt>, BigInt), bool>,
    ) -> std::result::Result<Option<Vec<usize>>, Timeout> {
        let mut unspent = values.to_vec();
        unspent.extend_from_slice(&self.lead[unit..]);
        if !self.fails(&unspent, self.rest[unit][left].clone(), tests, known)? {
            return Ok(None);
        }
        let mut fully_spent = values.to_vec();
        for (lead, best) in self.lead[unit..].iter().zip(&self.best[unit..]) {
            fully_spent.push(lead - &best[left]);
        }
        if !self.fails(&fully_spent, BigInt::zero(), tests, known)? {
            return Ok(None);
        }
        if unit == self.lead.len() {
            return Ok(Some(spent.to_vec()));
        }
        let mut steps: Vec<usize> = (0..=left)
            .rev()
            .filter(|n| *n == 0 || self.best[unit][*n] > self.best[unit][*n - 1])
            .collect();
        if unit > 0
            && self.lead[unit] == self.lead[unit - 1]
            && self.best[unit] == self.best[unit - 1]
        {
            let previous = spent.last().copied().unwrap_or(0);
            steps.retain(|n| *n <= previous);
        }
        for n in steps {
            let mut next_values = values.to_vec();
            next_values.push(&self.lead[unit] - &self.best[unit][n]);
            let mut next_spent = spent.to_vec();
            next_spent.push(n);
            if let Some(got) =
                self.place(unit + 1, left - n, &next_values, &next_spent, tests, known)?
            {
                return Ok(Some(got));
            }
        }
        Ok(None)
    }

    fn find(&self, k: usize, work: u64) -> std::result::Result<Option<Vec<Cell>>, Timeout> {
        let subset_count = 1_usize << self.half;
        let tests = work / u64::try_from(subset_count + 512).unwrap_or(u64::MAX);
        let mut known = BTreeMap::new();
        let Some(spent) = self.place(0, k, &[], &[], tests, &mut known)? else {
            return Ok(None);
        };
        let mut cells = Vec::new();
        for (one, n) in self.chains.iter().zip(spent) {
            if let Some(chain) = &one[n] {
                cells.extend(chain.iter().cloned());
            }
        }
        Ok(Some(cells))
    }
}

struct Search {
    cap: usize,
    cells: Vec<Cell>,
    exact: Option<Searcher>,
}

#[allow(clippy::too_many_lines)]
fn search(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    control: &str,
    units: &[Vec<String>],
    cutoff: &BigRational,
) -> Result<Search> {
    let items = items(plan, score, control, units)?;
    let mut lead = Vec::with_capacity(items.len());
    for one in &items {
        let passes: BigRational = one
            .iter()
            .filter(|item| item.cells.first().is_some_and(|cell| cell.0 == "learned"))
            .map(|item| item.lost.clone())
            .sum();
        let control_lost: BigRational = one
            .iter()
            .filter(|item| item.cells.first().is_some_and(|cell| cell.0 == control))
            .map(|item| item.lost.clone())
            .sum();
        lead.push(passes - BigRational::one() + control_lost);
    }
    let original: BigRational = lead.iter().sum();
    let margin = BigRational::new(
        BigInt::from(plan.min_gain_points) * BigInt::from(units.len()),
        BigInt::from(100),
    );
    let spare = original - margin;
    let mut every: Vec<Item> = items.iter().flatten().cloned().collect();
    let mut cap = 0_usize;
    let mut left = spare.clone();
    every.sort_by(|a, b| {
        let a_ratio = BigRational::from_integer(BigInt::from(a.cost)) / &a.lost;
        let b_ratio = BigRational::from_integer(BigInt::from(b.cost)) / &b.lost;
        a_ratio.cmp(&b_ratio)
    });
    for item in &every {
        if left >= BigRational::zero() {
            cap = cap
                .checked_add(item.cost)
                .ok_or_else(|| value_error("label count exceeds the supported range"))?;
            left -= &item.lost;
        }
    }
    let whole = best(&every, cap)?;
    let cap = whole
        .iter()
        .position(|entry| entry.lost > spare)
        .ok_or_else(|| value_error("confirmation has no removable support margin"))?;
    let cells = whole[cap].cells.clone().unwrap_or_default();
    let exact = if units.len() > EXACT_UNITS {
        None
    } else {
        Some(Searcher::new(&items, &lead, cap, cutoff)?)
    };
    Ok(Search { cap, cells, exact })
}

fn below_cutoff(p_value: f64, cutoff: &BigRational) -> bool {
    BigRational::from_float(p_value).is_some_and(|value| &value < cutoff)
}

/// Find the smallest set of recorded labels that undoes confirmation support.
///
/// Losing any one of the three control comparisons is enough. Retried rows
/// already count against the learned text, exactly as the campaign scorer does.
pub fn sensitivity(
    plan: &Value,
    labels: &BTreeMap<Cell, bool>,
    retried: &BTreeSet<Cell>,
    units: Option<&[Vec<String>]>,
    cutoff: &BigRational,
) -> Result<Value> {
    sensitivity_with_work(plan, labels, retried, units, cutoff, WORK)
}

/// Run sensitivity with an explicit search budget, for deterministic bounds tests.
#[allow(clippy::too_many_lines)]
pub fn sensitivity_with_work(
    plan: &Value,
    labels: &BTreeMap<Cell, bool>,
    retried: &BTreeSet<Cell>,
    units: Option<&[Vec<String>]>,
    cutoff: &BigRational,
    work: u64,
) -> Result<Value> {
    let placebo = check_placebo_plan(plan)?;
    let fallback: Vec<Vec<String>>;
    let units = match units {
        Some(groups) if !groups.is_empty() => groups,
        _ => {
            fallback = placebo
                .families
                .iter()
                .map(|(family, _)| vec![(*family).to_owned()])
                .collect();
            &fallback
        }
    };
    let mut worst = BTreeMap::new();
    for (cell, passed) in labels {
        worst.insert(
            cell.clone(),
            Some(if retried.contains(cell) {
                cell.0 != "learned"
            } else {
                *passed
            }),
        );
    }
    let mut found = Vec::new();
    for control in ARMS.iter().copied().skip(1) {
        found.push((control, search(&placebo, &worst, control, units, cutoff)?));
    }
    let mut selected = 0_usize;
    for index in 1..found.len() {
        if found[index].1.cap < found[selected].1.cap {
            selected = index;
        }
    }
    let mut control = found[selected].0;
    let mut most = found[selected].1.cap;
    let mut cells = found[selected].1.cells.clone();
    let exact = found[selected].1.exact.is_some();
    let mut low = if exact { None } else { Some(1_usize) };
    let mut k = 1_usize;
    while exact && k < most {
        for (candidate, found) in &found {
            let Some(searcher) = &found.exact else {
                continue;
            };
            let budget = if low.is_none() { work } else { work / 16 };
            match searcher.find(k, budget) {
                Err(Timeout) => {
                    if low.is_none() {
                        low = Some(k);
                    }
                }
                Ok(Some(got)) => {
                    control = *candidate;
                    most = got.len();
                    cells = got;
                    break;
                }
                Ok(None) => {}
            }
        }
        k += if low.is_none() { 1 } else { (k / 8).max(1) };
    }
    let mut flipped = worst.clone();
    for cell in &cells {
        let passed = worst
            .get(cell)
            .copied()
            .ok_or_else(|| value_error("changed cell has no recorded label"))?;
        flipped.insert(cell.clone(), passed.map(|passed| !passed));
    }
    let after = contrast_entry(&placebo, &flipped, control, Some(units))?;
    let shown = after.get("shown").and_then(Value::as_bool) == Some(true);
    let p_value = after
        .get("p_value")
        .and_then(Value::as_f64)
        .ok_or_else(|| value_error("contrast report is malformed"))?;
    if shown && below_cutoff(p_value, cutoff) {
        return Err(value_error("changed labels do not undo the support"));
    }
    let low = low.unwrap_or(most);
    let changes = if low == most {
        Value::from(u64::try_from(most).map_err(|_| value_error("label count is too large"))?)
    } else {
        Value::Null
    };
    let mut examples = Vec::with_capacity(cells.len());
    for (arm, task, variant, repeat) in &cells {
        let cell = (arm.clone(), task.clone(), variant.clone(), *repeat);
        let recorded = labels
            .get(&cell)
            .ok_or_else(|| value_error("changed cell has no recorded label"))?;
        let mut example = Map::new();
        example.insert("arm".to_owned(), Value::from(arm.clone()));
        example.insert("task".to_owned(), Value::from(task.clone()));
        example.insert("variant".to_owned(), Value::from(variant.clone()));
        example.insert("repeat".to_owned(), Value::from(*repeat));
        example.insert("recorded".to_owned(), Value::from(*recorded));
        examples.push(Value::Object(example));
    }
    let mut report = Map::new();
    report.insert("changes".to_owned(), changes);
    report.insert(
        "at_least".to_owned(),
        Value::from(u64::try_from(low).map_err(|_| value_error("label count is too large"))?),
    );
    report.insert(
        "at_most".to_owned(),
        Value::from(u64::try_from(most).map_err(|_| value_error("label count is too large"))?),
    );
    report.insert("control".to_owned(), Value::from(control));
    report.insert("example".to_owned(), Value::Array(examples));
    Ok(Value::Object(report))
}

struct Loaded {
    rivals: Vec<Rival>,
    confirmation: Value,
    cutoff: BigRational,
    cutoff_text: String,
}

fn read_optional(folder: &Path, name: &str) -> Result<Option<Vec<u8>>> {
    let path = folder.join(name);
    ensure_no_symlink_components(&path)?;
    match read_bounded(&path, MAX_DOCUMENT_BYTES) {
        Ok(raw) => Ok(Some(raw)),
        Err(VerificationError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn alpha() -> BigRational {
    BigRational::new(BigInt::from(1), BigInt::from(20))
}

/// Load whichever pinned contract the campaign ran under, in upstream order.
fn load(folder: &Path, pin: &str) -> Result<Loaded> {
    ensure_no_symlink_components(folder)?;
    if let Some(raw) = read_optional(folder, "shared-confirmation.json")?
        && sha256(&raw) == pin
    {
        let (rivals, campaign, cutoff) = shared_confirmation::load(folder, pin)?;
        let confirmation = shared_confirmation::confirm(folder, &rivals, &campaign, &cutoff)?;
        let cutoff_text = cutoff.to_string();
        return Ok(Loaded {
            rivals,
            confirmation,
            cutoff,
            cutoff_text,
        });
    }
    if let Some(raw) = read_optional(folder, "learned-selection.json")?
        && sha256(&raw) == pin
    {
        let (rivals, campaign) = learned_selection::load(folder, pin)?;
        let choose = |folder: &Path, rivals: &[Rival], campaign: &str| {
            learned_selection::choose(folder, rivals, campaign, pin)
        };
        let confirmation = rival_confirmation::confirm_with(folder, &rivals, &campaign, &choose)?;
        return Ok(Loaded {
            rivals,
            confirmation,
            cutoff: alpha(),
            cutoff_text: "0.05".to_owned(),
        });
    }
    let raw = read_optional(folder, "campaign.json")?
        .ok_or_else(|| value_error("campaign.json is missing"))?;
    let rivals = rival_confirmation::load_document(folder, &raw, pin)?;
    let confirmation = rival_confirmation::confirm(folder, &rivals, pin)?;
    Ok(Loaded {
        rivals,
        confirmation,
        cutoff: alpha(),
        cutoff_text: "0.05".to_owned(),
    })
}

/// Report how many wrong recorded labels a pinned confirmation can survive.
pub fn report(folder: &Path, pin: &str) -> Result<Value> {
    let loaded = load(folder, pin)?;
    let decision = loaded
        .confirmation
        .get("decision")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("confirmation report has no decision"))?;
    let winner = loaded
        .confirmation
        .get("winner")
        .cloned()
        .unwrap_or(Value::Null);
    let attempts_sha256 = loaded
        .confirmation
        .get("attempts_sha256")
        .cloned()
        .unwrap_or(Value::Null);
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("decision".to_owned(), Value::from(decision));
    report.insert("winner".to_owned(), winner.clone());
    report.insert("attempts_sha256".to_owned(), attempts_sha256);
    report.insert("changes".to_owned(), Value::Null);
    if decision != "content_supported" {
        let reasons = loaded
            .confirmation
            .get("reasons")
            .cloned()
            .ok_or_else(|| value_error("confirmation report has no reasons"))?;
        report.insert("reasons".to_owned(), reasons);
        return Ok(Value::Object(report));
    }
    let name = winner
        .as_str()
        .ok_or_else(|| value_error("selection record has no winner"))?;
    let rival = loaded
        .rivals
        .iter()
        .find(|rival| rival.name() == name)
        .ok_or_else(|| value_error("rival is not in the campaign"))?;
    let mut runs = BTreeSet::new();
    let (cells, digest) = rival_confirmation::read_ledger(folder, rival, "confirm", &mut runs)?;
    let expected = loaded
        .confirmation
        .get("attempts_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("confirmation ledger changed while it was read"))?;
    if digest != expected {
        return Err(value_error("confirmation ledger changed while it was read"));
    }
    let placebo = check_placebo_plan(rival.plan("confirm"))?;
    let mut seen = BTreeSet::new();
    let mut labels = BTreeMap::new();
    let mut retried = BTreeSet::new();
    for (cell, attempts) in cells.cells() {
        let (passed, again) = cell_score(
            &placebo,
            &cell.0,
            &Value::Array(attempts.clone()),
            &mut seen,
        )?;
        let passed = passed.ok_or_else(|| value_error("confirmation has an unscored label"))?;
        labels.insert(cell.clone(), passed);
        if again {
            retried.insert(cell.clone());
        }
    }
    report.insert(
        "labels".to_owned(),
        Value::from(
            u64::try_from(labels.len()).map_err(|_| value_error("label count is too large"))?,
        ),
    );
    report.insert("cutoff".to_owned(), Value::from(loaded.cutoff_text));
    let sensitivity = sensitivity_with_work(
        rival.plan("confirm"),
        &labels,
        &retried,
        rival.confirm_units(),
        &loaded.cutoff,
        WORK,
    )?;
    let sensitivity = sensitivity
        .as_object()
        .ok_or_else(|| value_error("sensitivity report is malformed"))?;
    for (key, value) in sensitivity {
        report.insert(key.clone(), value.clone());
    }
    Ok(Value::Object(report))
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

/// Run one label-sensitivity report and capture its output.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let (folder, pin) = parse_args(args)?;
        let report = report(&folder, &pin)?;
        let exact = report.get("changes").is_some_and(Value::is_number);
        Ok(LedgerOutcome {
            exit_code: i32::from(!exact),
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

/// Run one label-sensitivity report, print its output, and return the code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}
