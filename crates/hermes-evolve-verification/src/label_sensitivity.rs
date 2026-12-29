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
use num_traits::{One, Signed, ToPrimitive, Zero};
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
/// Partial allocations kept per origin before settling for explicit bounds.
pub const WIDTH: usize = 1000;
/// Beam width used for a first look.
pub const QUICK: usize = 50;
/// Steps on each side of zero. Rounding is always against the claim.
pub const GRID: usize = 1000;
/// Default partial-allocation beam width.
pub const DEFAULT_WIDTH: usize = WIDTH;

/// Tuning knobs for a label-sensitivity search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SensitivityOptions {
    /// Beam width kept between rounds of the search.
    pub width: usize,
    /// Grid steps on each side of zero; rounding is always against the claim.
    pub grid: usize,
}

impl Default for SensitivityOptions {
    fn default() -> Self {
        Self {
            width: DEFAULT_WIDTH,
            grid: GRID,
        }
    }
}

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

#[derive(Clone)]
struct UnitRow {
    lead: BigInt,
    best: Vec<BigInt>,
    chains: Vec<Option<Vec<Cell>>>,
}

fn ceil_div(value: &BigInt, divisor: &BigInt) -> BigInt {
    (value + divisor - BigInt::one()) / divisor
}

fn floor_div(value: &BigInt, divisor: &BigInt) -> BigInt {
    let quotient = value / divisor;
    if (value % divisor).is_negative() {
        quotient - BigInt::one()
    } else {
        quotient
    }
}

fn reach(rows: &[UnitRow], top: usize) -> BigInt {
    let mut most = vec![BigInt::zero(); top + 1];
    for row in rows {
        let previous = most;
        let mut next = vec![BigInt::zero(); top + 1];
        for (k, entry) in next.iter_mut().enumerate() {
            for j in 0..=k {
                let downward = (&row.best[j] - &row.lead).max(BigInt::zero());
                let candidate = &previous[k - j] + downward;
                if candidate > *entry {
                    *entry = candidate;
                }
            }
        }
        most = next;
    }
    most[top].clone()
}

#[derive(Clone)]
struct Move {
    spent: usize,
    delta: BigInt,
}

struct Tail {
    rows: Vec<UnitRow>,
    first: usize,
    top: usize,
    edge: usize,
    size: usize,
    moves: Vec<Vec<Move>>,
    room: Vec<Vec<Vec<f64>>>,
    enough: f64,
}

fn grid_shift(value: &BigInt, size: usize) -> usize {
    value.magnitude().to_usize().unwrap_or(usize::MAX).min(size)
}

impl Tail {
    #[allow(clippy::too_many_lines)]
    fn new(rows: &[UnitRow], top: usize, grid: usize, enough: &BigInt) -> Result<Self> {
        if grid == 0 {
            return Err(value_error("grid must be positive"));
        }
        let divisor = BigInt::from(grid);
        let mut step = ceil_div(&reach(rows, top), &divisor);
        if step.is_zero() {
            step = BigInt::one();
        }
        let mut rows = rows.to_vec();
        if step > BigInt::one() {
            for row in &mut rows {
                row.lead = floor_div(&row.lead, &step);
                row.best = row.best.iter().map(|lost| ceil_div(lost, &step)).collect();
            }
        }
        let edge = reach(&rows, top)
            .to_usize()
            .ok_or_else(|| value_error("sensitivity grid is too large"))?;
        let size = edge
            .checked_mul(2)
            .and_then(|size| size.checked_add(1))
            .ok_or_else(|| value_error("sensitivity grid is too large"))?;
        let moves: Vec<Vec<Move>> = rows
            .iter()
            .map(|row| {
                (0..=top)
                    .filter(|j| *j == 0 || row.best[*j] > row.best[*j - 1])
                    .map(|j| Move {
                        spent: j,
                        delta: &row.lead - &row.best[j],
                    })
                    .collect()
            })
            .collect();
        let n = rows.len();
        let mut room: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n];
        room.push(vec![vec![0.0; size]; top + 1]);
        for entry in &mut room[n] {
            entry[edge..].fill(1.0);
        }
        for u in (0..n).rev() {
            let mut current: Vec<Vec<f64>> = vec![vec![0.0; size]; top + 1];
            for movement in &moves[u] {
                let j = movement.spent;
                let rest = &room[u + 1][..=top - j];
                let mut both = rest.to_vec();
                let shift = grid_shift(&movement.delta, size);
                if movement.delta.is_negative() {
                    for (target, source) in both.iter_mut().zip(rest.iter()) {
                        for column in 0..size - shift {
                            target[column] += source[column + shift];
                        }
                        let tail_subsets = (BigInt::one() << (n - u - 1))
                            .to_f64()
                            .ok_or_else(|| value_error("subset count is too large"))?;
                        for entry in &mut target[size - shift..size] {
                            *entry += tail_subsets;
                        }
                    }
                } else {
                    for (target, source) in both.iter_mut().zip(rest.iter()) {
                        for column in shift..size {
                            target[column] += source[column - shift];
                        }
                    }
                }
                for (offset, values) in both.iter().enumerate() {
                    for column in 0..size {
                        current[j + offset][column] =
                            current[j + offset][column].max(values[column]);
                    }
                }
            }
            room[u] = current;
        }
        let enough = enough
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| value_error("subset count is too large"))?;
        let first = (0..=top)
            .find(|k| room[0][*k][edge] >= enough)
            .unwrap_or(top + 1);
        Ok(Self {
            rows,
            first,
            top,
            edge,
            size,
            moves,
            room,
            enough,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn find(&self, k: usize, width: usize) -> (Option<Vec<Cell>>, bool) {
        debug_assert!(k <= self.top);
        let mut count: Vec<f64> = vec![0.0; self.size];
        count[self.edge] = 1.0;
        let mut spent = vec![0_usize];
        let mut back: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(self.rows.len());
        let mut proof = true;
        for u in 0..self.rows.len() {
            let mut made_count = Vec::new();
            let mut made_spent = Vec::new();
            let mut made_old = Vec::new();
            let mut made_took = Vec::new();
            let mut made_limit = Vec::new();
            for movement in &self.moves[u] {
                let j = movement.spent;
                if j > k {
                    continue;
                }
                let old: Vec<usize> = (0..spent.len())
                    .filter(|index| spent[*index] <= k - j)
                    .collect();
                if old.is_empty() {
                    continue;
                }
                let mut new = Vec::new();
                for index in &old {
                    new.extend_from_slice(&count[index * self.size..][..self.size]);
                }
                let shift = grid_shift(&movement.delta, self.size);
                for (row, index) in old.iter().enumerate() {
                    if movement.delta.is_negative() {
                        for column in 0..self.size - shift {
                            new[row * self.size + column] +=
                                count[index * self.size + column + shift];
                        }
                    } else {
                        for column in shift..self.size {
                            new[row * self.size + column] +=
                                count[index * self.size + column - shift];
                        }
                    }
                }
                for (row, index) in old.iter().enumerate() {
                    let used = spent[*index] + j;
                    let remaining = &self.room[u + 1][k - used];
                    let limit = (0..self.size)
                        .map(|column| {
                            new[row * self.size + column] * remaining[self.size - 1 - column]
                        })
                        .sum::<f64>();
                    if limit >= self.enough {
                        made_count.extend_from_slice(&new[row * self.size..][..self.size]);
                        made_spent.push(used);
                        made_old.push(*index);
                        made_took.push(j);
                        made_limit.push(limit);
                    }
                }
            }
            count = made_count;
            spent = made_spent;
            let mut order: Vec<usize> = (0..spent.len()).collect();
            order.sort_by(|left, right| made_limit[*right].total_cmp(&made_limit[*left]));
            let quick_cap = width.saturating_mul(4);
            if order.len() > quick_cap {
                order.truncate(quick_cap);
                proof = false;
            }
            order.sort_by_key(|index| spent[*index]);
            let below: Vec<Vec<f64>> = order
                .iter()
                .map(|index| {
                    let mut cumulative = Vec::with_capacity(self.size);
                    let mut running = 0.0;
                    for column in 0..self.size {
                        running += count[index * self.size + column];
                        cumulative.push(running);
                    }
                    cumulative
                })
                .collect();
            let peek = (self.size / 16).max(1);
            let mut keep: Vec<usize> = Vec::new();
            for i in 0..order.len() {
                let dominated = keep.iter().copied().any(|m| {
                    (0..self.size)
                        .step_by(peek)
                        .all(|column| below[m][column] >= below[i][column])
                        && (0..self.size).all(|column| below[m][column] >= below[i][column])
                });
                if !dominated {
                    keep.push(i);
                }
            }
            order = keep.into_iter().map(|index| order[index]).collect();
            if order.len() > width {
                order.sort_by(|left, right| made_limit[*right].total_cmp(&made_limit[*left]));
                order.truncate(width);
                proof = false;
            }
            if order.is_empty() {
                return (None, proof);
            }
            let mut selected = Vec::new();
            for index in &order {
                selected.extend_from_slice(&count[index * self.size..][..self.size]);
            }
            spent = order.iter().map(|index| spent[*index]).collect();
            back.push((
                order.iter().map(|index| made_old[*index]).collect(),
                order.iter().map(|index| made_took[*index]).collect(),
            ));
            count = selected;
        }
        let mut index = 0_usize;
        let mut out = Vec::new();
        for u in (0..self.rows.len()).rev() {
            let took = back[u].1[index];
            if let Some(chain) = &self.rows[u].chains[took] {
                out.extend(chain.iter().cloned());
            }
            index = back[u].0[index];
        }
        (Some(out), false)
    }
}

struct Search {
    cap: usize,
    cells: Vec<Cell>,
    rows: Option<Vec<UnitRow>>,
}

#[allow(clippy::too_many_lines)]
fn search(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    control: &str,
    units: &[Vec<String>],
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
    let rows = if units.len() > EXACT_UNITS {
        None
    } else {
        let unit_best = items
            .iter()
            .map(|one| best(one, cap))
            .collect::<Result<Vec<_>>>()?;
        let mut scale = BigInt::one();
        for value in &lead {
            scale = least_common_multiple(&scale, value.denom());
        }
        for one in &unit_best {
            for entry in one {
                scale = least_common_multiple(&scale, entry.lost.denom());
            }
        }
        let scaled = |value: &BigRational| (value * &scale).to_integer();
        let mut rows: Vec<UnitRow> = lead
            .iter()
            .zip(unit_best)
            .map(|(lead, one)| UnitRow {
                lead: scaled(lead),
                best: one.iter().map(|entry| scaled(&entry.lost)).collect(),
                chains: one.into_iter().map(|entry| entry.cells).collect(),
            })
            .collect();
        rows.sort_by(|left, right| {
            left.lead
                .cmp(&right.lead)
                .then_with(|| left.best.cmp(&right.best))
        });
        Some(rows)
    };
    Ok(Search { cap, cells, rows })
}

fn below_cutoff(p_value: f64, cutoff: &BigRational) -> bool {
    BigRational::from_float(p_value).is_some_and(|value| &value < cutoff)
}

fn undone(
    plan: &PlaceboPlan<'_>,
    worst: &BTreeMap<Cell, Option<bool>>,
    units: &[Vec<String>],
    cutoff: &BigRational,
    control: &str,
    cells: &[Cell],
) -> Result<bool> {
    let mut flipped = worst.clone();
    for cell in cells {
        let passed = worst
            .get(cell)
            .copied()
            .ok_or_else(|| value_error("changed cell has no recorded label"))?;
        flipped.insert(cell.clone(), passed.map(|passed| !passed));
    }
    let after = contrast_entry(plan, &flipped, control, Some(units))?;
    let shown = after.get("shown").and_then(Value::as_bool) == Some(true);
    let p_value = after
        .get("p_value")
        .and_then(Value::as_f64)
        .ok_or_else(|| value_error("contrast report is malformed"))?;
    Ok(!(shown && below_cutoff(p_value, cutoff)))
}

struct Progress<'a> {
    control: &'a str,
    most: usize,
    cells: Vec<Cell>,
    low: usize,
}

#[allow(clippy::too_many_arguments)]
fn look<'a>(
    k: usize,
    width: usize,
    tails: &[(&'a str, Tail)],
    plan: &PlaceboPlan<'_>,
    worst: &BTreeMap<Cell, Option<bool>>,
    units: &[Vec<String>],
    cutoff: &BigRational,
    progress: &mut Progress<'a>,
) -> Result<bool> {
    let mut proofs = Vec::with_capacity(tails.len());
    for (candidate, tail) in tails {
        let (got, proof) = if k >= tail.first {
            tail.find(k, width)
        } else {
            (None, true)
        };
        if let Some(got) = got
            && !got.is_empty()
            && undone(plan, worst, units, cutoff, candidate, &got)?
        {
            progress.most = got.len();
            progress.control = *candidate;
            progress.cells = got;
            return Ok(true);
        }
        proofs.push(proof);
    }
    if proofs.iter().all(|proof| *proof) {
        progress.low = progress.low.max(
            k.checked_add(1)
                .ok_or_else(|| value_error("label count exceeds the supported range"))?,
        );
    }
    Ok(false)
}

fn allocation_work(n: usize, budget: usize) -> BigInt {
    let mut combinations = BigInt::one();
    for i in 1..=n {
        let numerator = BigInt::from(budget) + BigInt::from(i) - BigInt::one();
        combinations = combinations * numerator / BigInt::from(i);
    }
    combinations << n
}

fn exact_witness(rows: &[UnitRow], budget: usize, enough: &BigInt) -> Option<Vec<Cell>> {
    let n = rows.len();
    if n == 0 && budget > 0 {
        return None;
    }
    let mut allocation = vec![0_usize; budget];
    loop {
        let mut spent = vec![0_usize; n];
        for index in &allocation {
            spent[*index] += 1;
        }
        let mut sums = vec![BigInt::zero()];
        for (row, count) in rows.iter().zip(&spent) {
            let delta = &row.lead - &row.best[*count];
            let previous = sums.len();
            for index in 0..previous {
                let next = &sums[index] + &delta;
                sums.push(next);
            }
        }
        let failures = sums.iter().filter(|sum| !sum.is_positive()).count();
        if BigInt::from(failures) >= enough.clone() {
            let mut witness = Vec::new();
            for (row, count) in rows.iter().zip(&spent) {
                if let Some(chain) = &row.chains[*count] {
                    witness.extend(chain.iter().cloned());
                }
            }
            return Some(witness);
        }
        let Some(position) = (0..budget)
            .rev()
            .find(|position| allocation[*position] < n - 1)
        else {
            break;
        };
        let next = allocation[position] + 1;
        allocation[position..].fill(next);
    }
    None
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
    sensitivity_with_options(
        plan,
        labels,
        retried,
        units,
        cutoff,
        SensitivityOptions::default(),
    )
}

/// Run sensitivity with explicit beam width and integer-grid settings.
#[allow(clippy::too_many_lines)]
pub fn sensitivity_with_options(
    plan: &Value,
    labels: &BTreeMap<Cell, bool>,
    retried: &BTreeSet<Cell>,
    units: Option<&[Vec<String>]>,
    cutoff: &BigRational,
    options: SensitivityOptions,
) -> Result<Value> {
    if options.grid == 0 {
        return Err(value_error("grid must be positive"));
    }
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
        found.push((control, search(&placebo, &worst, control, units)?));
    }
    let mut selected = 0_usize;
    for index in 1..found.len() {
        if found[index].1.cap < found[selected].1.cap {
            selected = index;
        }
    }
    let exact = found[selected].1.rows.is_some();
    let mut progress = Progress {
        control: found[selected].0,
        most: found[selected].1.cap,
        cells: found[selected].1.cells.clone(),
        low: 1,
    };
    let scaled_cutoff = cutoff * BigRational::from_integer(BigInt::one() << units.len());
    if scaled_cutoff.numer().is_negative() {
        return Err(value_error("cutoff must be positive"));
    }
    let enough = ceil_div(scaled_cutoff.numer(), scaled_cutoff.denom());
    let mut top = 0_usize;
    let mut tails: Vec<(&str, Tail)> = Vec::new();
    let mut k = 1_usize;
    let mut skip = 0_usize;
    while exact && top < progress.most.saturating_sub(1) {
        let grown = if top == 0 {
            8
        } else {
            top.checked_mul(2)
                .ok_or_else(|| value_error("label count exceeds the supported range"))?
        };
        top = grown.min(progress.most - 1);
        let mut rebuilt = Vec::with_capacity(found.len());
        for (candidate, search) in &found {
            let rows = search
                .rows
                .as_ref()
                .ok_or_else(|| value_error("exact search is missing its unit rows"))?;
            rebuilt.push((*candidate, Tail::new(rows, top, options.grid, &enough)?));
        }
        tails = rebuilt;
        if let Some(first) = tails.iter().map(|(_, tail)| tail.first).min() {
            progress.low = progress.low.max(first);
        }
        k = k.max(progress.low);
        while k <= top && k < progress.most {
            if look(
                k,
                options.width.min(QUICK),
                &tails,
                &placebo,
                &worst,
                units,
                cutoff,
                &mut progress,
            )? {
                break;
            }
            if progress.low <= k {
                skip = skip
                    .checked_add(1)
                    .ok_or_else(|| value_error("label count exceeds the supported range"))?;
            }
            k = k
                .checked_add(1 + skip / 4)
                .ok_or_else(|| value_error("label count exceeds the supported range"))?;
        }
    }
    while progress.low < progress.most && !tails.is_empty() {
        let found_quick = look(
            progress.most - 1,
            options.width.min(QUICK),
            &tails,
            &placebo,
            &worst,
            units,
            cutoff,
            &mut progress,
        )?;
        if !found_quick && progress.low < progress.most {
            let found_full = look(
                progress.most - 1,
                options.width,
                &tails,
                &placebo,
                &worst,
                units,
                cutoff,
                &mut progress,
            )?;
            if !found_full {
                break;
            }
        }
    }
    let n = units.len();
    if exact
        && options.width > 0
        && progress.low < progress.most
        && allocation_work(n, progress.most) <= BigInt::from(2_000_000)
    {
        for budget in progress.low..progress.most {
            for (candidate, search) in &found {
                let rows = search
                    .rows
                    .as_ref()
                    .ok_or_else(|| value_error("exact search is missing its unit rows"))?;
                if let Some(witness) = exact_witness(rows, budget, &enough) {
                    if !undone(&placebo, &worst, units, cutoff, candidate, &witness)? {
                        return Err(value_error("unrounded witness disagrees with scorer"));
                    }
                    progress.most = witness.len();
                    progress.control = *candidate;
                    progress.cells = witness;
                    break;
                }
            }
            if progress.most <= budget {
                break;
            }
            progress.low = budget + 1;
        }
    }
    if !undone(
        &placebo,
        &worst,
        units,
        cutoff,
        progress.control,
        &progress.cells,
    )? {
        return Err(value_error("changed labels do not undo the support"));
    }
    let changes = if progress.low == progress.most {
        Value::from(
            u64::try_from(progress.most).map_err(|_| value_error("label count is too large"))?,
        )
    } else {
        Value::Null
    };
    let mut examples = Vec::with_capacity(progress.cells.len());
    for (arm, task, variant, repeat) in &progress.cells {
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
        Value::from(
            u64::try_from(progress.low).map_err(|_| value_error("label count is too large"))?,
        ),
    );
    report.insert(
        "at_most".to_owned(),
        Value::from(
            u64::try_from(progress.most).map_err(|_| value_error("label count is too large"))?,
        ),
    );
    report.insert("control".to_owned(), Value::from(progress.control));
    report.insert("example".to_owned(), Value::Array(examples));
    Ok(Value::Object(report))
}

/// The rivals, confirmation report and p-value cutoff of whichever pinned
/// contract the campaign ran under.
pub(crate) struct Loaded {
    /// Every rival of the campaign.
    pub(crate) rivals: Vec<Rival>,
    /// The scored confirmation report.
    pub(crate) confirmation: Value,
    /// The cutoff the campaign's own rule applied.
    pub(crate) cutoff: BigRational,
    /// The cutoff as the report prints it.
    pub(crate) cutoff_text: String,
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
pub(crate) fn load(folder: &Path, pin: &str) -> Result<Loaded> {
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

/// Return the scored confirmation's labels and its retried cells, from the
/// ledger that `confirmation` was scored on.
pub(crate) fn confirmed_rows(
    folder: &Path,
    rivals: &[Rival],
    confirmation: &Value,
) -> Result<(BTreeMap<Cell, bool>, BTreeSet<Cell>)> {
    let name = confirmation
        .get("winner")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("selection record has no winner"))?;
    let rival = rivals
        .iter()
        .find(|rival| rival.name() == name)
        .ok_or_else(|| value_error("rival is not in the campaign"))?;
    let mut runs = BTreeSet::new();
    let (cells, digest) = rival_confirmation::read_ledger(folder, rival, "confirm", &mut runs)?;
    let expected = confirmation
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
    Ok((labels, retried))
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
    let rival = loaded
        .rivals
        .iter()
        .find(|rival| rival.name() == winner.as_str().unwrap_or_default())
        .ok_or_else(|| value_error("rival is not in the campaign"))?;
    let (labels, retried) = confirmed_rows(folder, &loaded.rivals, &loaded.confirmation)?;
    report.insert(
        "labels".to_owned(),
        Value::from(
            u64::try_from(labels.len()).map_err(|_| value_error("label count is too large"))?,
        ),
    );
    report.insert("cutoff".to_owned(), Value::from(loaded.cutoff_text));
    let sensitivity = sensitivity(
        rival.plan("confirm"),
        &labels,
        &retried,
        rival.confirm_units(),
        &loaded.cutoff,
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
