//! Hindsight accept/hold ceiling for identical selector-visible transcripts.
//!
//! A deterministic, stateless selector gives one verdict to every case with the
//! same request and outcomes. Those cases therefore form one all-or-nothing
//! class. Labels are joined only after partitioning and cannot split a class.
//! This is an in-panel bound, not a policy or a promotion decision.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use serde_json::{Map, Number, Value, json};

use crate::error::{Result, VerificationError};

const STATE_LIMIT: usize = 4096;
const NODE_LIMIT: usize = 1_000_000;

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn named(text: &str) -> bool {
    !text
        .chars()
        .all(|character| character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}'))
}

fn exact_fields(object: &Map<String, Value>, fields: &[&str]) -> bool {
    object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field))
}

enum EncodingStep<'a> {
    Value(&'a Value),
    Leave(usize),
    Text(String),
}

fn integer_key(number: &Number) -> Option<String> {
    if let Some(value) = number.as_i64() {
        if value < 0 {
            Some(format!("i-{:x};", value.unsigned_abs()))
        } else {
            Some(format!("i{value:x};"))
        }
    } else {
        number.as_u64().map(|value| format!("i{value:x};"))
    }
}

fn encode(value: &Value, mapping_order: bool) -> Result<String> {
    let mut output = String::new();
    let mut stack = vec![EncodingStep::Value(value)];
    let mut active = BTreeSet::new();
    let mut left = NODE_LIMIT;
    while let Some(step) = stack.pop() {
        match step {
            EncodingStep::Leave(address) => {
                active.remove(&address);
            }
            EncodingStep::Text(text) => output.push_str(&text),
            EncodingStep::Value(item) => {
                left = left
                    .checked_sub(1)
                    .ok_or_else(|| value_error("input is cyclic or too large"))?;
                let children: Vec<&Value> = match item {
                    Value::Array(items) => items.iter().collect(),
                    Value::Object(object) => object.values().collect(),
                    _ => Vec::new(),
                };
                if matches!(item, Value::Array(_) | Value::Object(_)) {
                    let address = std::ptr::from_ref(item) as usize;
                    if !active.insert(address) {
                        return Err(value_error("cyclic container"));
                    }
                    if children.len() > left {
                        return Err(value_error("input is too large"));
                    }
                    stack.push(EncodingStep::Leave(address));
                }
                match item {
                    Value::Null => output.push_str("None;"),
                    Value::Bool(flag) => output.push_str(if *flag { "True;" } else { "False;" }),
                    Value::Number(number) => {
                        if let Some(text) = integer_key(number) {
                            output.push_str(&text);
                        } else if let Some(value) =
                            number.as_f64().filter(|value| value.is_finite())
                        {
                            let _ = write!(output, "f{:016x};", value.to_bits());
                        } else {
                            return Err(value_error(
                                "expected finite JSON values of exact built-in types",
                            ));
                        }
                    }
                    Value::String(text) => {
                        let _ = write!(output, "s{}:{text}", text.chars().count());
                    }
                    Value::Array(items) => {
                        let _ = write!(output, "l{}:", items.len());
                        for child in items.iter().rev() {
                            stack.push(EncodingStep::Value(child));
                        }
                    }
                    Value::Object(object) => {
                        let _ = write!(output, "d{}:", object.len());
                        let mut entries: Vec<_> = object.iter().collect();
                        if !mapping_order {
                            entries.sort_unstable_by(|left, right| left.0.cmp(right.0));
                        }
                        for (name, child) in entries.into_iter().rev() {
                            stack.push(EncodingStep::Value(child));
                            stack.push(EncodingStep::Text(format!(
                                "s{}:{name}",
                                name.chars().count()
                            )));
                        }
                    }
                }
            }
        }
    }
    Ok(output)
}

/// Group case IDs by exact request and outcomes, without accepting labels.
///
/// Mapping iteration order counts when `mapping_order` is true. Set it false
/// only when the real selector sorts mapping keys. Array order always counts.
pub fn partition(views: &Value, mapping_order: bool) -> Result<Vec<Vec<String>>> {
    let Some(views) = views.as_object().filter(|views| !views.is_empty()) else {
        return Err(value_error(
            "expected nonempty views keyed by case ID and a boolean mapping_order",
        ));
    };
    let mut classes: Vec<Vec<String>> = Vec::new();
    let mut index: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (case, view) in views {
        if !named(case) {
            return Err(value_error("expected nonblank string case IDs"));
        }
        let Some(view) = view
            .as_object()
            .filter(|view| exact_fields(view, &["request", "outcomes"]))
        else {
            return Err(value_error("expected exactly request and outcomes"));
        };
        let request = view
            .get("request")
            .ok_or_else(|| value_error("expected exactly request and outcomes"))?;
        let outcomes = view
            .get("outcomes")
            .ok_or_else(|| value_error("expected exactly request and outcomes"))?;
        let key = (
            encode(request, mapping_order)?,
            encode(outcomes, mapping_order)?,
        );
        if let Some(&slot) = index.get(&key) {
            classes[slot].push(case.clone());
        } else {
            let slot = classes.len();
            index.insert(key, slot);
            classes.push(vec![case.clone()]);
        }
    }
    Ok(classes)
}

struct Label {
    group: String,
    gain: bool,
    harm: bool,
}

fn label_rows(
    labels: &Value,
    views: &Map<String, Value>,
    neutral_is_harm: bool,
) -> Result<BTreeMap<String, Label>> {
    let Some(labels) = labels.as_object().filter(|labels| {
        labels.len() == views.len() && labels.keys().all(|case| views.contains_key(case))
    }) else {
        return Err(value_error(
            "expected one label for every view and no others",
        ));
    };
    let mut parsed = BTreeMap::new();
    for (case, row) in labels {
        let valid = row.as_object().is_some_and(|row| {
            exact_fields(row, &["group", "label"])
                && row.get("group").and_then(Value::as_str).is_some_and(named)
                && row
                    .get("label")
                    .and_then(Value::as_str)
                    .is_some_and(|label| matches!(label, "gain" | "harm" | "neutral"))
        });
        if !valid {
            return Err(value_error(
                "expected a nonblank group and a gain, harm or neutral label",
            ));
        }
        let row = row
            .as_object()
            .ok_or_else(|| value_error("expected a nonblank group and a valid label"))?;
        let group = row
            .get("group")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("expected a nonblank group and a valid label"))?;
        let label = row
            .get("label")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("expected a nonblank group and a valid label"))?;
        parsed.insert(
            case.clone(),
            Label {
                group: group.to_owned(),
                gain: label == "gain",
                harm: label == "harm" || (neutral_is_harm && label == "neutral"),
            },
        );
    }
    Ok(parsed)
}

type GroupSets = BTreeMap<BTreeSet<String>, u64>;
type ClassTotals = (u64, Vec<(u64, usize)>, GroupSets, usize, u64);

fn collect_classes(
    views: &Map<String, Value>,
    classes: Vec<Vec<String>>,
    labels: &BTreeMap<String, Label>,
) -> Result<ClassTotals> {
    let mut free = 0_u64;
    let mut crossing = 0_usize;
    let mut mixed = Vec::new();
    let mut sets = GroupSets::new();
    let mut all_gains = 0_u64;
    for members in classes {
        let mut groups = BTreeSet::new();
        let mut gain = 0_u64;
        let mut harmed = Vec::new();
        for case in members {
            let label = labels
                .get(&case)
                .ok_or_else(|| value_error("expected one label for every view and no others"))?;
            groups.insert(label.group.clone());
            if label.gain {
                gain = gain
                    .checked_add(1)
                    .ok_or_else(|| value_error("gain count is too large"))?;
            }
            if label.harm {
                harmed.push(label.group.clone());
            }
        }
        crossing += usize::from(groups.len() > 1);
        all_gains = all_gains
            .checked_add(gain)
            .ok_or_else(|| value_error("gain count is too large"))?;
        if gain > 0 && !harmed.is_empty() {
            mixed.push((gain, harmed.len()));
            let harmed: BTreeSet<String> = harmed.into_iter().collect();
            let entry = sets.entry(harmed).or_default();
            *entry = entry
                .checked_add(gain)
                .ok_or_else(|| value_error("gain count is too large"))?;
        } else {
            free = free
                .checked_add(gain)
                .ok_or_else(|| value_error("gain count is too large"))?;
        }
    }
    if views.len() != labels.len() {
        return Err(value_error(
            "expected one label for every view and no others",
        ));
    }
    Ok((free, mixed, sets, crossing, all_gains))
}

fn harm_frontier(items: &[(u64, usize)], free: u64) -> Result<Vec<(usize, u64)>> {
    let mut best: Vec<Option<u64>> = vec![Some(0)];
    for (gain, harm) in items {
        let mut grown = best.clone();
        grown.resize(best.len().saturating_add(*harm), None);
        for (used, total) in best.iter().enumerate() {
            let Some(total) = total else { continue };
            let index = used
                .checked_add(*harm)
                .ok_or_else(|| value_error("harm count is too large"))?;
            let candidate = total
                .checked_add(*gain)
                .ok_or_else(|| value_error("gain count is too large"))?;
            let Some(slot) = grown.get_mut(index) else {
                return Err(value_error("harm frontier is too large"));
            };
            if slot.is_none_or(|current| candidate > current) {
                *slot = Some(candidate);
            }
        }
        best = grown;
    }
    let mut points = Vec::new();
    for (used, total) in best.into_iter().enumerate() {
        let Some(total) = total else { continue };
        let total = free
            .checked_add(total)
            .ok_or_else(|| value_error("gain count is too large"))?;
        if points
            .last()
            .is_none_or(|(_, previous): &(usize, u64)| total > *previous)
        {
            points.push((used, total));
        }
    }
    Ok(points)
}

fn find(parent: &mut BTreeMap<String, String>, name: &str) -> Option<String> {
    let mut current = name.to_owned();
    let mut path = Vec::new();
    loop {
        let next = parent.get(&current)?.clone();
        if next == current {
            for item in path {
                parent.insert(item, current.clone());
            }
            return Some(current);
        }
        path.push(current.clone());
        current = next;
    }
}

fn components(sets: &GroupSets) -> Vec<GroupSets> {
    let mut parent = BTreeMap::<String, String>::new();
    for groups in sets.keys() {
        let Some(first) = groups.first() else {
            continue;
        };
        parent.entry(first.clone()).or_insert_with(|| first.clone());
        for group in groups.iter().skip(1) {
            parent.entry(group.clone()).or_insert_with(|| group.clone());
            let left = find(&mut parent, group);
            let right = find(&mut parent, first);
            if let (Some(left), Some(right)) = (left, right)
                && left != right
            {
                parent.insert(left, right);
            }
        }
    }
    let mut parts = BTreeMap::<String, GroupSets>::new();
    for (groups, gain) in sets {
        let Some(first) = groups.first() else {
            continue;
        };
        let Some(root) = find(&mut parent, first) else {
            continue;
        };
        parts.entry(root).or_default().insert(groups.clone(), *gain);
    }
    parts.into_values().collect()
}

fn climb(mut values: Vec<u64>) -> Vec<u64> {
    for index in 1..values.len() {
        values[index] = values[index].max(values[index - 1]);
    }
    values
}

fn solve(sets: &GroupSets, state_limit: usize) -> Result<(Vec<u64>, Vec<u64>)> {
    if sets.is_empty() {
        return Ok((vec![0], vec![0]));
    }
    let names: BTreeSet<String> = sets.keys().flatten().cloned().collect();
    let mut unions = BTreeMap::<BTreeSet<String>, u64>::new();
    unions.insert(BTreeSet::new(), 0);
    for (groups, gain) in sets {
        let mut grown = unions.clone();
        for (union, total) in &unions {
            let joined: BTreeSet<String> = union.union(groups).cloned().collect();
            let candidate = total
                .checked_add(*gain)
                .ok_or_else(|| value_error("gain count is too large"))?;
            let entry = grown.entry(joined).or_insert(0);
            *entry = (*entry).max(candidate);
        }
        unions = grown;
        if unions.len() > state_limit {
            return Ok((peel(sets, &names)?, share(sets, &names)?));
        }
    }
    let mut best = vec![0_u64; names.len().saturating_add(1)];
    for (union, total) in unions {
        let Some(slot) = best.get_mut(union.len()) else {
            return Err(value_error("harmed group frontier is malformed"));
        };
        *slot = (*slot).max(total);
    }
    let best = climb(best);
    Ok((best.clone(), best))
}

fn peel(sets: &GroupSets, names: &BTreeSet<String>) -> Result<Vec<u64>> {
    let mut low = vec![0_u64; names.len().saturating_add(1)];
    for (groups, gain) in sets {
        let Some(slot) = low.get_mut(groups.len()) else {
            return Err(value_error("harmed group frontier is malformed"));
        };
        *slot = (*slot).max(*gain);
    }
    let mut member = BTreeMap::<String, Vec<BTreeSet<String>>>::new();
    let mut weight = BTreeMap::<String, u64>::new();
    for name in names {
        weight.insert(name.clone(), 0);
    }
    for (groups, gain) in sets {
        for group in groups {
            member
                .entry(group.clone())
                .or_default()
                .push(groups.clone());
            let current = weight
                .get_mut(group)
                .ok_or_else(|| value_error("harmed group frontier is malformed"))?;
            *current = current
                .checked_add(*gain)
                .ok_or_else(|| value_error("gain count is too large"))?;
        }
    }
    let mut alive = sets.clone();
    let mut total = sets.values().try_fold(0_u64, |total, gain| {
        total
            .checked_add(*gain)
            .ok_or_else(|| value_error("gain count is too large"))
    })?;
    while let Some((worst, _)) = weight
        .iter()
        .min_by(|(left_name, left), (right_name, right)| {
            left.cmp(right).then_with(|| left_name.cmp(right_name))
        })
        .map(|(name, value)| (name.clone(), *value))
    {
        let Some(slot) = low.get_mut(weight.len()) else {
            return Err(value_error("harmed group frontier is malformed"));
        };
        *slot = (*slot).max(total);
        if let Some(linked) = member.get(&worst) {
            for groups in linked {
                if let Some(gain) = alive.remove(groups) {
                    total = total
                        .checked_sub(gain)
                        .ok_or_else(|| value_error("group lower bound is malformed"))?;
                    for group in groups {
                        let Some(current) = weight.get_mut(group) else {
                            return Err(value_error("group lower bound is malformed"));
                        };
                        *current = current
                            .checked_sub(gain)
                            .ok_or_else(|| value_error("group lower bound is malformed"))?;
                    }
                }
            }
        }
        weight.remove(&worst);
    }
    Ok(climb(low))
}

fn floor_rational(value: &BigRational) -> Result<u64> {
    let remainder = value.numer() % value.denom();
    let quotient = value.numer() / value.denom();
    let floor = if remainder.is_zero() || !value.is_negative() {
        quotient
    } else {
        quotient - BigInt::one()
    };
    if floor.is_negative() {
        return Err(value_error("group upper bound is malformed"));
    }
    let (_, digits) = floor.to_u64_digits();
    let mut digits = digits.into_iter();
    let Some(first) = digits.next() else {
        return if floor.is_zero() {
            Ok(0)
        } else {
            Err(value_error("group upper bound exceeds the integer range"))
        };
    };
    if digits.next().is_some() {
        return Err(value_error("group upper bound exceeds the integer range"));
    }
    Ok(first)
}

fn share(sets: &GroupSets, names: &BTreeSet<String>) -> Result<Vec<u64>> {
    let mut sized = BTreeMap::<usize, Vec<(&BTreeSet<String>, u64)>>::new();
    for (groups, gain) in sets {
        sized.entry(groups.len()).or_default().push((groups, *gain));
    }
    let mut shares = BTreeMap::<String, BigRational>::new();
    for name in names {
        shares.insert(name.clone(), BigRational::zero());
    }
    let mut high = vec![0_u64];
    let mut ranked = Vec::new();
    let mut running = BigRational::zero();
    for size in 1..=names.len() {
        if let Some(items) = sized.get(&size) {
            for (groups, gain) in items {
                let portion = BigRational::new(BigInt::from(*gain), BigInt::from(size));
                for group in *groups {
                    let current = shares
                        .get_mut(group)
                        .ok_or_else(|| value_error("group upper bound is malformed"))?;
                    *current += portion.clone();
                }
            }
            ranked = shares.values().cloned().collect();
            ranked.sort_unstable_by(|left, right| right.cmp(left));
            running = ranked
                .iter()
                .take(size)
                .fold(BigRational::zero(), |total, value| total + value.clone());
        } else if !ranked.is_empty() {
            let Some(value) = ranked.get(size - 1) else {
                return Err(value_error("group upper bound is malformed"));
            };
            running += value.clone();
        } else {
            running = BigRational::zero();
        }
        high.push(floor_rational(&running)?);
    }
    Ok(high)
}

fn join(left: &[u64], right: &[u64]) -> Result<Vec<u64>> {
    let length = left
        .len()
        .checked_add(right.len())
        .and_then(|length| length.checked_sub(1))
        .ok_or_else(|| value_error("group frontier is too large"))?;
    let mut output = vec![0_u64; length];
    for (left_index, left_gain) in left.iter().enumerate() {
        for (right_index, right_gain) in right.iter().enumerate() {
            let index = left_index
                .checked_add(right_index)
                .ok_or_else(|| value_error("group frontier is too large"))?;
            let gain = left_gain
                .checked_add(*right_gain)
                .ok_or_else(|| value_error("gain count is too large"))?;
            let Some(slot) = output.get_mut(index) else {
                return Err(value_error("group frontier is too large"));
            };
            *slot = (*slot).max(gain);
        }
    }
    Ok(output)
}

fn group_frontier(free: u64, sets: &GroupSets, state_limit: usize) -> Result<(Vec<u64>, Vec<u64>)> {
    let mut low = vec![free];
    let mut high = vec![free];
    for part in components(sets) {
        let (lower, upper) = solve(&part, state_limit)?;
        let same = low == high && lower == upper;
        low = join(&low, &lower)?;
        high = if same {
            low.clone()
        } else {
            join(&high, &upper)?
        };
    }
    Ok((low, high))
}

fn json_count(value: usize) -> Value {
    u64::try_from(value).map_or_else(|_| json!(u64::MAX), Value::from)
}

fn first_at_least(values: &[(usize, u64)], target: u64) -> Option<usize> {
    values
        .iter()
        .find_map(|(used, total)| (*total >= target).then_some(*used))
}

fn first_group_at_least(values: &[u64], target: u64) -> Option<usize> {
    values.iter().position(|total| *total >= target)
}

fn evaluate_with_limit(
    views: &Value,
    labels: &Value,
    neutral_is_harm: bool,
    target: Option<u64>,
    mapping_order: bool,
    state_limit: usize,
) -> Result<Value> {
    if state_limit == 0 {
        return Err(value_error("state limit must be positive"));
    }
    let view_object = views.as_object().ok_or_else(|| {
        value_error("expected nonempty views keyed by case ID and a boolean mapping_order")
    })?;
    if view_object.is_empty() {
        return Err(value_error(
            "expected nonempty views keyed by case ID and a boolean mapping_order",
        ));
    }
    let classes = partition(views, mapping_order)?;
    let labels = label_rows(labels, view_object, neutral_is_harm)?;
    let (free, mixed, sets, crossing, gains) =
        collect_classes(view_object, classes.clone(), &labels)?;
    let harms = harm_frontier(&mixed, free)?;
    let (low, high) = group_frontier(free, &sets, state_limit)?;
    let groups_exact = low == high;
    let mut group_points = Vec::new();
    for index in 0..low.len().min(high.len()) {
        let lower = low
            .get(index)
            .copied()
            .ok_or_else(|| value_error("group frontier is malformed"))?;
        let upper = high
            .get(index)
            .copied()
            .ok_or_else(|| value_error("group frontier is malformed"))?;
        let previous_low = if index == 0 {
            None
        } else {
            low.get(index - 1).copied()
        };
        let previous_high = if index == 0 {
            None
        } else {
            high.get(index - 1).copied()
        };
        if index == 0
            || previous_low.is_some_and(|previous| lower > previous)
            || previous_high.is_some_and(|previous| upper > previous)
        {
            group_points.push(json!([index, lower, upper]));
        }
    }
    let mut report = Map::new();
    report.insert(
        "cases".to_owned(),
        json_count(views.as_object().map_or(0, Map::len)),
    );
    report.insert("classes".to_owned(), json_count(classes.len()));
    report.insert("mixed_classes".to_owned(), json_count(mixed.len()));
    report.insert("cross_group_classes".to_owned(), json_count(crossing));
    report.insert("gains".to_owned(), Value::from(gains));
    report.insert("zero_harm_gains".to_owned(), Value::from(free));
    report.insert(
        "harm_frontier".to_owned(),
        Value::Array(
            harms
                .iter()
                .map(|(used, total)| json!([used, total]))
                .collect(),
        ),
    );
    report.insert("groups_exact".to_owned(), Value::Bool(groups_exact));
    report.insert("group_frontier".to_owned(), Value::Array(group_points));
    if let Some(target) = target {
        let attainable = target <= gains;
        let min_groups = if attainable {
            [
                first_group_at_least(&high, target),
                first_group_at_least(&low, target),
            ]
        } else {
            [None, None]
        };
        report.insert(
            "target".to_owned(),
            json!({
                "gains": target,
                "attainable": attainable,
                "min_harms": first_at_least(&harms, target),
                "min_groups": [
                    min_groups[0].map_or(Value::Null, json_count),
                    min_groups[1].map_or(Value::Null, json_count),
                ],
            }),
        );
    }
    Ok(Value::Object(report))
}

/// Bound accepted gains by harmed cases and by distinct harmed groups.
///
/// Views and labels are deliberately separate arguments: only each view's
/// `request` and `outcomes` values join the visible partition. A target asks
/// for the least harm that reaches that many gains.
pub fn evaluate(
    views: &Value,
    labels: &Value,
    neutral_is_harm: bool,
    target: Option<u64>,
    mapping_order: bool,
) -> Result<Value> {
    evaluate_with_limit(
        views,
        labels,
        neutral_is_harm,
        target,
        mapping_order,
        STATE_LIMIT,
    )
}

/// Evaluate with an explicit harmed-group union cap for bounded analysis.
pub fn evaluate_with_state_limit(
    views: &Value,
    labels: &Value,
    neutral_is_harm: bool,
    target: Option<u64>,
    mapping_order: bool,
    state_limit: usize,
) -> Result<Value> {
    evaluate_with_limit(
        views,
        labels,
        neutral_is_harm,
        target,
        mapping_order,
        state_limit,
    )
}
