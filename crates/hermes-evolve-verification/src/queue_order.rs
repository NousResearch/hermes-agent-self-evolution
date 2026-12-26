//! Exact paired outcomes under other proposal arrival orders.
//!
//! Each next proposal is drawn without replacement in proportion to its current
//! weight, and both gates see the same draw. Interchangeable proposal kinds are
//! counted rather than ordered, so the walk visits counts instead of factorial
//! permutations. Recorded decisions are reused at every position; this is not
//! valid for a gate whose verdict or cost depends on preceding proposals.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::strict_u64;
use crate::queue_outcome::{ARMS, Decision, Outcome, Replay, evaluate, parse_replay};

/// Maximum number of newly inserted continuing states per queue.
pub const MAX_STATES: usize = 100_000;
/// Maximum number of proposal-kind slots across those states.
pub const MAX_STATE_SLOTS: usize = 1_600_000;
/// Maximum denominator width in exact running sums and transitions.
pub const MAX_BITS: usize = 4096;
const END_NAMES: [&str; 3] = ["solved", "harmed", "abstained"];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn need(condition: bool, why: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(value_error(why))
    }
}

fn bounded(value: BigRational, max_bits: usize) -> Result<BigRational> {
    let bits = usize::try_from(value.denom().bits()).unwrap_or(usize::MAX);
    need(bits <= max_bits, "exact order fraction is too large")?;
    Ok(value)
}

/// One proposal kind in an exact arrival-order walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WalkItem {
    /// Positive selection weight used while the proposal remains available.
    pub weight: u64,
    /// Outcome shipped if an arm accepts this proposal.
    pub label: Outcome,
    /// Fixed control acceptance decision and check cost.
    pub control: Decision,
    /// Fixed treatment acceptance decision and check cost.
    pub treatment: Decision,
}

/// Resource and exact-arithmetic limits for one order walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkLimits {
    /// Maximum newly inserted continuing states.
    pub max_states: usize,
    /// Maximum combined proposal-kind slots in those states.
    pub max_state_slots: usize,
    /// Maximum denominator width in checked exact sums.
    pub max_bits: usize,
}

impl Default for WalkLimits {
    fn default() -> Self {
        Self {
            max_states: MAX_STATES,
            max_state_slots: MAX_STATE_SLOTS,
            max_bits: MAX_BITS,
        }
    }
}

/// Exact joint outcome probabilities and expected control/treatment checks.
pub type WalkResult = (BTreeMap<(Outcome, Outcome), BigRational>, [BigRational; 2]);

fn walk_limited(items: &[WalkItem], budget: u64, limits: WalkLimits) -> Result<WalkResult> {
    need(
        limits.max_states > 0 && limits.max_state_slots > 0 && limits.max_bits > 0,
        "exact order limits must be positive",
    )?;
    let mut kinds = BTreeMap::<WalkItem, usize>::new();
    let mut total = BigInt::zero();
    for item in items {
        need(item.weight > 0, "weights must be positive whole numbers")?;
        need(
            item.label != Outcome::Abstained,
            "proposal labels must be shipped outcomes",
        )?;
        let count = kinds.entry(*item).or_default();
        *count = count
            .checked_add(1)
            .ok_or_else(|| value_error("queue kind count exceeds the integer range"))?;
        total += BigInt::from(item.weight);
    }
    let limit = if kinds.is_empty() {
        limits.max_states
    } else {
        limits.max_states.min(limits.max_state_slots / kinds.len())
    };
    let mut layer = BTreeMap::<(Vec<usize>, Option<Outcome>, Option<Outcome>), BigRational>::new();
    layer.insert((vec![0; kinds.len()], None, None), BigRational::one());
    let mut done = BTreeMap::<(Outcome, Outcome), BigRational>::new();
    let mut checks = [BigRational::zero(), BigRational::zero()];
    let mut seen = 0_usize;
    for _ in items {
        let mut following =
            BTreeMap::<(Vec<usize>, Option<Outcome>, Option<Outcome>), BigRational>::new();
        for ((gone, ends_control, ends_treatment), probability) in layer {
            let ends = [ends_control, ends_treatment];
            let mut spent = [0_u128; 2];
            let mut remaining = BigInt::zero();
            for (count, (kind, _size)) in gone.iter().zip(&kinds) {
                remaining += BigInt::from(*count) * BigInt::from(kind.weight);
                for (arm, slot) in spent.iter_mut().enumerate() {
                    let decision = if arm == 0 {
                        kind.control
                    } else {
                        kind.treatment
                    };
                    let prior = u128::from(decision.checks).saturating_mul(*count as u128);
                    *slot = slot.saturating_add(prior);
                }
            }
            let left = &total - remaining;
            for (index, (kind, size)) in kinds.iter().enumerate() {
                let gone_of_kind = gone
                    .get(index)
                    .copied()
                    .ok_or_else(|| value_error("queue state is malformed"))?;
                let multiplier = size.saturating_sub(gone_of_kind);
                if multiplier == 0 {
                    continue;
                }
                if left.is_zero() || left.is_negative() {
                    return Err(value_error("queue weights are malformed"));
                }
                let numerator = BigInt::from(kind.weight) * BigInt::from(multiplier);
                let q = probability.clone() * BigRational::new(numerator, left.clone());
                let mut after = ends;
                for arm in 0..2 {
                    if after[arm].is_some() {
                        continue;
                    }
                    let decision = if arm == 0 {
                        kind.control
                    } else {
                        kind.treatment
                    };
                    if u128::from(decision.checks) > u128::from(budget).saturating_sub(spent[arm]) {
                        after[arm] = Some(Outcome::Abstained);
                        continue;
                    }
                    let target = checks
                        .get_mut(arm)
                        .ok_or_else(|| value_error("arm index is malformed"))?;
                    *target = bounded(
                        target.clone()
                            + q.clone() * BigRational::from_integer(BigInt::from(decision.checks)),
                        limits.max_bits,
                    )?;
                    if decision.accepted {
                        after[arm] = Some(kind.label);
                    }
                }
                if after.iter().any(Option::is_none) {
                    let mut next_gone = gone.clone();
                    let slot = next_gone
                        .get_mut(index)
                        .ok_or_else(|| value_error("queue state is malformed"))?;
                    *slot = slot
                        .checked_add(1)
                        .ok_or_else(|| value_error("queue kind count exceeds the integer range"))?;
                    let key = (next_gone, after[0], after[1]);
                    if !following.contains_key(&key) {
                        need(
                            seen < limit,
                            "queue has too many distinct proposals for an exact order analysis",
                        )?;
                        seen = seen.checked_add(1).ok_or_else(|| {
                            value_error("queue state count exceeds the integer range")
                        })?;
                    }
                    let entry = following.entry(key).or_insert_with(BigRational::zero);
                    *entry = bounded(entry.clone() + q, limits.max_bits)?;
                } else {
                    let ends = (
                        after[0].ok_or_else(|| value_error("queue outcome is malformed"))?,
                        after[1].ok_or_else(|| value_error("queue outcome is malformed"))?,
                    );
                    let entry = done.entry(ends).or_insert_with(BigRational::zero);
                    *entry = bounded(entry.clone() + q, limits.max_bits)?;
                }
            }
        }
        layer = following;
    }
    for ((_, control, treatment), probability) in layer {
        let ends = (
            control.unwrap_or(Outcome::Abstained),
            treatment.unwrap_or(Outcome::Abstained),
        );
        let entry = done.entry(ends).or_insert_with(BigRational::zero);
        *entry += probability;
    }
    Ok((done, checks))
}

/// Compute exact joint terminal outcomes and expected checks for one queue.
pub fn walk(items: &[WalkItem], budget: u64) -> Result<WalkResult> {
    walk_limited(items, budget, WalkLimits::default())
}

/// Compute an order walk with explicit state, slot, and fraction-width limits.
pub fn walk_with_limits(items: &[WalkItem], budget: u64, limits: WalkLimits) -> Result<WalkResult> {
    walk_limited(items, budget, limits)
}

fn check_weights(weights: &Value, labels: &BTreeMap<String, Outcome>) -> Result<()> {
    let scenarios = weights.as_object().filter(|weights| {
        !weights.is_empty()
            && !weights.contains_key("equal")
            && weights.keys().all(|name| {
                !name.chars().all(|character| {
                    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
                })
            })
    });
    let Some(scenarios) = scenarios else {
        return Err(value_error(
            "expected named weight scenarios; \"equal\" is always reported",
        ));
    };
    for table in scenarios.values() {
        let Some(table) = table.as_object().filter(|table| {
            table.len() == labels.len()
                && table.keys().all(|proposal| labels.contains_key(proposal))
        }) else {
            return Err(value_error(
                "each scenario must weigh exactly the planned proposals",
            ));
        };
        need(
            table
                .values()
                .all(|weight| strict_u64(weight).is_some_and(|weight| weight > 0)),
            "weights must be positive whole numbers",
        )?;
    }
    Ok(())
}

fn finite(value: &BigRational) -> Result<f64> {
    value
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| value_error("order result exceeds the finite number range"))
}

fn item_table(
    replay: &Replay,
    table: &Map<String, Value>,
) -> Result<BTreeMap<String, BTreeMap<String, u64>>> {
    let mut output = BTreeMap::new();
    for (key, episode) in &replay.plan.episodes {
        let mut row = BTreeMap::new();
        for proposal in &episode.queue {
            let weight = table
                .get(proposal)
                .and_then(strict_u64)
                .filter(|weight| *weight > 0)
                .ok_or_else(|| value_error("weights must be positive whole numbers"))?;
            row.insert(proposal.clone(), weight);
        }
        output.insert(key.clone(), row);
    }
    Ok(output)
}

fn scenario_items(
    replay: &Replay,
    key: &str,
    episode: &crate::queue_outcome::Episode,
    episode_weights: &BTreeMap<String, u64>,
) -> Result<Vec<WalkItem>> {
    let control = replay
        .decisions
        .first()
        .and_then(|rows| rows.get(key))
        .ok_or_else(|| value_error("each arm must cover exactly the planned episodes"))?;
    let treatment = replay
        .decisions
        .get(1)
        .and_then(|rows| rows.get(key))
        .ok_or_else(|| value_error("each arm must cover exactly the planned episodes"))?;
    let mut items = Vec::with_capacity(episode.queue.len());
    for (index, proposal) in episode.queue.iter().enumerate() {
        let control = control
            .get(index)
            .and_then(|decision| *decision)
            .ok_or_else(|| {
                value_error(
                    "another order can reach every proposal, so every decision must be recorded",
                )
            })?;
        let treatment = treatment
            .get(index)
            .and_then(|decision| *decision)
            .ok_or_else(|| {
                value_error(
                    "another order can reach every proposal, so every decision must be recorded",
                )
            })?;
        let label = replay
            .labels
            .get(proposal)
            .copied()
            .ok_or_else(|| value_error("labels must cover exactly the planned proposals"))?;
        let weight = episode_weights
            .get(proposal)
            .copied()
            .ok_or_else(|| value_error("each scenario must weigh exactly the planned proposals"))?;
        items.push(WalkItem {
            weight,
            label,
            control,
            treatment,
        });
    }
    items.sort_unstable();
    Ok(items)
}

fn solve_scenario(
    replay: &Replay,
    table: &Map<String, Value>,
    size: &BTreeMap<String, usize>,
    memo: &mut BTreeMap<Vec<WalkItem>, WalkResult>,
) -> Result<(Value, Value)> {
    let weights = item_table(replay, table)?;
    let mut points = BTreeMap::<&'static str, BigRational>::new();
    let mut checks: [BigRational; 2] = [BigRational::zero(), BigRational::zero()];
    let mut bounds = BTreeMap::<&'static str, BTreeMap<&'static str, BigRational>>::new();
    for (key, episode) in &replay.plan.episodes {
        let episode_weights = weights
            .get(key)
            .ok_or_else(|| value_error("each scenario must weigh exactly the planned proposals"))?;
        let items = scenario_items(replay, key, episode, episode_weights)?;
        if !memo.contains_key(&items) {
            let result = walk(&items, replay.plan.budget)?;
            memo.insert(items.clone(), result);
        }
        let (joint, spent) = memo
            .get(&items)
            .ok_or_else(|| value_error("queue result is missing"))?;
        let episodes = size.get(&episode.workflow).copied().unwrap_or(0);
        if episodes == 0 || size.is_empty() {
            return Err(value_error("workflow has no episodes"));
        }
        let share = BigRational::new(BigInt::from(100), BigInt::from(episodes * size.len()));
        for end in END_NAMES {
            let outcome = match end {
                "solved" => Outcome::Solved,
                "harmed" => Outcome::Harmed,
                _ => Outcome::Abstained,
            };
            let gained = joint.iter().fold(
                BigRational::zero(),
                |total, ((control, treatment), probability)| {
                    if *control != outcome && *treatment == outcome {
                        total + probability
                    } else {
                        total
                    }
                },
            );
            let lost = joint.iter().fold(
                BigRational::zero(),
                |total, ((control, treatment), probability)| {
                    if *control == outcome && *treatment != outcome {
                        total + probability
                    } else {
                        total
                    }
                },
            );
            let point = points.entry(end).or_insert_with(BigRational::zero);
            *point += share.clone() * (gained.clone() - lost.clone());
            if end == "solved" {
                let gained_point = points.entry("gained").or_insert_with(BigRational::zero);
                *gained_point += share.clone() * gained;
                let lost_point = points.entry("lost").or_insert_with(BigRational::zero);
                *lost_point += share.clone() * lost;
            }
            let mut lowest: Option<BigRational> = None;
            let mut highest: Option<BigRational> = None;
            for (control, treatment) in joint.keys() {
                let change = BigRational::from_integer(BigInt::from(
                    i64::from(*treatment == outcome) - i64::from(*control == outcome),
                ));
                lowest = Some(lowest.map_or(change.clone(), |current| current.min(change.clone())));
                highest = Some(match highest {
                    Some(current) => current.max(change),
                    None => change,
                });
            }
            let lowest = lowest.ok_or_else(|| value_error("queue has no possible orders"))?;
            let highest = highest.ok_or_else(|| value_error("queue has no possible orders"))?;
            let entry = bounds.entry(end).or_default();
            *entry.entry("lowest").or_insert_with(BigRational::zero) += share.clone() * lowest;
            *entry.entry("highest").or_insert_with(BigRational::zero) += share.clone() * highest;
        }
        for arm in 0..2 {
            let expected = spent
                .get(arm)
                .ok_or_else(|| value_error("arm index is malformed"))?;
            let target = checks
                .get_mut(arm)
                .ok_or_else(|| value_error("arm index is malformed"))?;
            *target += expected.clone();
        }
    }
    let mut change = Map::new();
    let mut any_order = Map::new();
    for end in END_NAMES {
        change.insert(
            end.to_owned(),
            Value::from(finite(points.get(end).unwrap_or(&BigRational::zero()))?),
        );
        let mut row = Map::new();
        for side in ["lowest", "highest"] {
            let value = bounds
                .get(end)
                .and_then(|values| values.get(side))
                .ok_or_else(|| value_error("order bound is missing"))?;
            row.insert(side.to_owned(), Value::from(finite(value)?));
        }
        any_order.insert(end.to_owned(), Value::Object(row));
    }
    let mut expected_checks = Map::new();
    for (index, arm) in ARMS.iter().enumerate() {
        expected_checks.insert((*arm).to_owned(), Value::from(finite(&checks[index])?));
    }
    Ok((
        json!({
            "change": change,
            "solved_gained": finite(points.get("gained").unwrap_or(&BigRational::zero()))?,
            "solved_lost": finite(points.get("lost").unwrap_or(&BigRational::zero()))?,
            "expected_checks": expected_checks,
        }),
        Value::Object(any_order),
    ))
}

/// Evaluate exact weighted scenarios and bounds over every independent order.
pub fn order_sensitivity(
    plan: &Value,
    traces: &Value,
    labels: &Value,
    weights: &Value,
) -> Result<Value> {
    let _ = evaluate(plan, traces, labels)?;
    let replay = parse_replay(plan, traces, labels)?;
    check_weights(weights, &replay.labels)?;
    for arm in &replay.decisions {
        need(
            arm.values().flatten().all(Option::is_some),
            "another order can reach every proposal, so every decision must be recorded",
        )?;
    }
    let mut size = BTreeMap::<String, usize>::new();
    for episode in replay.plan.episodes.values() {
        let count = size.entry(episode.workflow.clone()).or_default();
        *count = count
            .checked_add(1)
            .ok_or_else(|| value_error("episode count exceeds the integer range"))?;
    }
    let weights = weights
        .as_object()
        .ok_or_else(|| value_error("expected named weight scenarios"))?;
    let equal: Map<String, Value> = replay
        .labels
        .keys()
        .map(|proposal| (proposal.clone(), Value::from(1)))
        .collect();
    let mut memo = BTreeMap::new();
    let (equal_result, any_order) = solve_scenario(&replay, &equal, &size, &mut memo)?;
    let mut scenarios = Map::new();
    scenarios.insert("equal".to_owned(), equal_result);
    for (name, table) in weights {
        let table = table
            .as_object()
            .ok_or_else(|| value_error("each scenario must weigh exactly the planned proposals"))?;
        let (result, _) = solve_scenario(&replay, table, &size, &mut memo)?;
        scenarios.insert(name.clone(), result);
    }
    Ok(json!({
        "scope": "same recorded decisions in other orders; not permission to apply",
        "scenarios": scenarios,
        "any_order": any_order,
    }))
}
