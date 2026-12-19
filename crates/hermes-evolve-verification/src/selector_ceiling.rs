//! Free hindsight choice on recorded pairs; never a deployment decision.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use serde_json::{Map, Value, json};

use crate::decimal::Decimal;
use crate::error::{Result, VerificationError};
use crate::futility::measure_arm;
use crate::json::{decimal_lexeme, is_sha256_str, strict_i64};

/// Maximum frontier points retained before classifying as unresolved.
pub const FRONTIER_LIMIT: usize = 4096;

#[derive(Clone, Debug)]
struct Choice {
    spend: BigRational,
    elapsed: BigRational,
    wins: u64,
}

fn rat_int(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn overhead(selector_cost: &Value, selector_ns: i64) -> Result<(BigRational, BigRational)> {
    let allowed = match selector_cost {
        Value::Number(number) => number.is_i64() || number.is_u64(),
        _ => decimal_lexeme(selector_cost).is_some(),
    };
    let Some(decimal) = Decimal::from_value(selector_cost).filter(|_| allowed) else {
        return Err(VerificationError::Value(
            "expected nonnegative per-case overhead".to_owned(),
        ));
    };
    if decimal.is_negative() || !decimal.within_precision() {
        return Err(VerificationError::Value(
            "expected nonnegative per-case overhead".to_owned(),
        ));
    }
    let Some(fee) = decimal.to_rational() else {
        return Err(VerificationError::Value(
            "expected nonnegative per-case overhead".to_owned(),
        ));
    };
    if selector_ns < 0 {
        return Err(VerificationError::Value(
            "expected nonnegative per-case overhead".to_owned(),
        ));
    }
    Ok((fee, rat_int(selector_ns)))
}

fn arm_case(key: &str, arm: &Value) -> Result<(Value, i64)> {
    let Some(object) = arm.as_object() else {
        return Err(VerificationError::Value("invalid arm".to_owned()));
    };
    let keys_ok = object.len() == 3
        && object.contains_key("verified")
        && object.contains_key("receipts")
        && object.contains_key("elapsed_ns");
    if !keys_ok {
        return Err(VerificationError::Value("invalid arm".to_owned()));
    }
    let Some(elapsed_ns) = object.get("elapsed_ns").and_then(strict_i64) else {
        return Err(VerificationError::Value(
            "expected positive elapsed nanoseconds".to_owned(),
        ));
    };
    if elapsed_ns <= 0 {
        return Err(VerificationError::Value(
            "expected positive elapsed nanoseconds".to_owned(),
        ));
    }
    let Some(verified) = object.get("verified") else {
        return Err(VerificationError::Value("invalid arm".to_owned()));
    };
    let Some(receipts) = object.get("receipts") else {
        return Err(VerificationError::Value("invalid arm".to_owned()));
    };
    let mut case = Map::new();
    case.insert("verified".to_owned(), verified.clone());
    case.insert("receipts".to_owned(), receipts.clone());
    let mut one = Map::new();
    one.insert(key.to_owned(), Value::Object(case));
    Ok((Value::Object(one), elapsed_ns))
}

fn classify_rows(rows: &[Vec<(BigRational, BigRational)>], limit: usize) -> &'static str {
    let mut frontier: Vec<(BigRational, BigRational)> =
        vec![(BigRational::zero(), BigRational::zero())];
    for choices in rows {
        let mut points: Vec<(BigRational, BigRational)> = Vec::new();
        for (x, y) in &frontier {
            for (a, b) in choices {
                points.push((x.clone() + a.clone(), y.clone() + b.clone()));
            }
        }
        points.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));
        frontier.clear();
        for point in points {
            if frontier.last().is_none_or(|last| point.1 > last.1) {
                frontier.push(point);
                if frontier.len() > limit {
                    return "unresolved";
                }
            }
        }
    }
    if frontier
        .iter()
        .any(|(x, y)| x >= &BigRational::zero() && y >= &BigRational::zero())
    {
        "possible"
    } else {
        "impossible"
    }
}

/// Classify a list of per-round `(money, time)` choices with an explicit frontier cap.
pub fn classify_with_limit(rows: &[Vec<(BigRational, BigRational)>], limit: usize) -> String {
    classify_rows(rows, limit).to_owned()
}

/// Classify a list of per-round `(money, time)` choices with the default cap.
pub fn classify(rows: &[Vec<(BigRational, BigRational)>]) -> String {
    classify_rows(rows, FRONTIER_LIMIT).to_owned()
}

fn dimension_possible(rows: &[Vec<(BigRational, BigRational)>], dimension: usize) -> bool {
    let mut total = BigRational::zero();
    for row in rows {
        let extreme = row
            .iter()
            .map(|point| if dimension == 0 { &point.0 } else { &point.1 })
            .max();
        let Some(extreme) = extreme else {
            return false;
        };
        total += extreme.clone();
    }
    total >= BigRational::zero()
}

fn parse_observations(
    observations: &Value,
    ids: &BTreeSet<String>,
) -> Result<BTreeMap<String, String>> {
    let Some(object) = observations.as_object() else {
        return Err(VerificationError::Value(
            "expected one observation SHA-256 per case".to_owned(),
        ));
    };
    if object.len() != ids.len() || !object.keys().all(|key| ids.contains(key)) {
        return Err(VerificationError::Value(
            "expected one observation SHA-256 per case".to_owned(),
        ));
    }
    let mut parsed = BTreeMap::new();
    for (key, value) in object {
        let Some(text) = value.as_str() else {
            return Err(VerificationError::Value(
                "expected one observation SHA-256 per case".to_owned(),
            ));
        };
        if !is_sha256_str(text) {
            return Err(VerificationError::Value(
                "expected one observation SHA-256 per case".to_owned(),
            ));
        }
        parsed.insert(key.clone(), text.to_owned());
    }
    Ok(parsed)
}

fn collect_pairs(
    pair_items: &[Value],
    model: &str,
    provider: &str,
) -> Result<(BTreeSet<String>, Vec<Vec<Choice>>)> {
    let mut ids = BTreeSet::new();
    let mut receipts = BTreeSet::new();
    let mut data: Vec<Vec<Choice>> = Vec::with_capacity(pair_items.len());
    for pair in pair_items {
        let Some(pair_object) = pair.as_object() else {
            return Err(VerificationError::Value(
                "expected unique paired cases".to_owned(),
            ));
        };
        let keys_ok = pair_object.len() == 3
            && pair_object.contains_key("id")
            && pair_object.contains_key("control")
            && pair_object.contains_key("variant");
        let Some(key) = pair_object.get("id").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected unique paired cases".to_owned(),
            ));
        };
        if !keys_ok || !ids.insert(key.to_owned()) {
            return Err(VerificationError::Value(
                "expected unique paired cases".to_owned(),
            ));
        }
        let mut choices: Vec<Choice> = Vec::new();
        for name in ["control", "variant"] {
            let Some(arm) = pair_object.get(name) else {
                return Err(VerificationError::Value("invalid arm".to_owned()));
            };
            let (one_case, elapsed_ns) = arm_case(key, arm)?;
            let (spend, wins) = measure_arm(&one_case, model, provider, &mut receipts)?;
            let win_count = u64::try_from(wins.len()).unwrap_or(u64::MAX);
            let include = choices.is_empty()
                || win_count > 0
                || choices.first().is_none_or(|first| first.wins == 0);
            if include {
                choices.push(Choice {
                    spend,
                    elapsed: rat_int(elapsed_ns),
                    wins: win_count,
                });
            }
        }
        data.push(choices);
    }
    Ok((ids, data))
}

/// Test joint hindsight cost and time feasibility over recorded pairs.
#[allow(clippy::too_many_arguments)]
pub fn screen(
    model: &str,
    provider: &str,
    pairs: &Value,
    min_saving_pct: i64,
    observations: Option<&Value>,
    selector_cost: &Value,
    selector_ns: i64,
) -> Result<Value> {
    let (fee, ns_rational) = overhead(selector_cost, selector_ns)?;
    crate::futility::settings(model, provider, min_saving_pct)?;
    let Some(pair_items) = pairs.as_array() else {
        return Err(VerificationError::Value(
            "expected nonempty pairs and positive target".to_owned(),
        ));
    };
    if pair_items.is_empty() || min_saving_pct == 0 {
        return Err(VerificationError::Value(
            "expected nonempty pairs and positive target".to_owned(),
        ));
    }
    let (ids, data) = collect_pairs(pair_items, model, provider)?;
    let mut cost = BigRational::zero();
    let mut elapsed = BigRational::zero();
    let mut hits = BigRational::zero();
    for choices in &data {
        let Some(first) = choices.first() else {
            return Err(VerificationError::Value("invalid arm".to_owned()));
        };
        cost += first.spend.clone();
        elapsed += first.elapsed.clone();
        hits += rat_int(i64::try_from(first.wins).unwrap_or(i64::MAX));
    }
    if cost.is_zero() || hits.is_zero() {
        return Err(VerificationError::Value(
            "need positive control cost and successes".to_owned(),
        ));
    }
    let keep = rat_int(100 - min_saving_pct);
    let hundred = rat_int(100);
    let mut rows: Vec<Vec<(BigRational, BigRational)>> = Vec::with_capacity(data.len());
    for choices in &data {
        let mut options = Vec::with_capacity(choices.len());
        for choice in choices {
            let win = rat_int(i64::try_from(choice.wins).unwrap_or(i64::MAX));
            let money = keep.clone() * cost.clone() * win.clone()
                - hundred.clone() * hits.clone() * (choice.spend.clone() + fee.clone());
            let time = keep.clone() * elapsed.clone() * win
                - hundred.clone() * hits.clone() * (choice.elapsed.clone() + ns_rational.clone());
            options.push((money, time));
        }
        rows.push(options);
    }
    if let Some(observations) = observations {
        let observed = parse_observations(observations, &ids)?;
        let mut grouped: BTreeMap<String, Vec<(BigRational, BigRational)>> = BTreeMap::new();
        let mut grouped_order: Vec<String> = Vec::new();
        for (pair, options) in pair_items.iter().zip(rows) {
            let Some(key) = pair.get("id").and_then(Value::as_str) else {
                return Err(VerificationError::Value(
                    "expected unique paired cases".to_owned(),
                ));
            };
            let Some(observation) = observed.get(key) else {
                return Err(VerificationError::Value(
                    "expected one observation SHA-256 per case".to_owned(),
                ));
            };
            if !grouped.contains_key(observation) {
                grouped_order.push(observation.clone());
            }
            let prior = grouped.get(observation).cloned().unwrap_or_else(|| {
                vec![
                    (BigRational::zero(), BigRational::zero()),
                    (BigRational::zero(), BigRational::zero()),
                ]
            });
            let combined: Vec<(BigRational, BigRational)> = prior
                .iter()
                .zip(options.iter())
                .map(|((x, y), (a, b))| (x.clone() + a.clone(), y.clone() + b.clone()))
                .collect();
            grouped.insert(observation.clone(), combined);
        }
        let ordered_rows: Vec<Vec<(BigRational, BigRational)>> = grouped_order
            .iter()
            .filter_map(|observation| grouped.get(observation).cloned())
            .collect();
        rows = ordered_rows;
    }
    let cost_possible = dimension_possible(&rows, 0);
    let time_possible = dimension_possible(&rows, 1);
    let decision = if cost_possible && time_possible {
        classify_rows(&rows, FRONTIER_LIMIT)
    } else {
        "impossible"
    };
    let mut report = Map::new();
    report.insert("decision".to_owned(), Value::String(decision.to_owned()));
    report.insert("cost_possible".to_owned(), Value::Bool(cost_possible));
    report.insert("time_possible".to_owned(), Value::Bool(time_possible));
    report.insert("cases".to_owned(), json!(data.len()));
    if observations.is_some() {
        report.insert("observations".to_owned(), json!(rows.len()));
    }
    Ok(Value::Object(report))
}
