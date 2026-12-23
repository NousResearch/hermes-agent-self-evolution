//! Replay two gates over matched ordered proposal queues.
//!
//! The first accepted proposal ships and the rest are never reached. A shared
//! check budget applies to both arms. Workflows, not episodes, are the units
//! of comparison. The result is descriptive and never grants promotion.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256, strict_u64};

/// Limit of the evidence supplied by a queue replay.
pub const SCOPE: &str = "recorded queues only; not permission to apply";
/// Compared arms in report order.
pub const ARMS: [&str; 2] = ["control", "treatment"];
/// Outcomes available when a proposal ships.
pub const SHIPPED: [&str; 3] = ["solved", "harmed", "neutral"];
/// All terminal outcomes in report order.
pub const ENDS: [&str; 4] = ["solved", "harmed", "neutral", "abstained"];
const PLAN: [&str; 6] = [
    "labels_sha256",
    "arms",
    "budget",
    "min_gain_points",
    "max_harm_points",
    "episodes",
];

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

fn named(text: &str) -> bool {
    !text
        .chars()
        .all(|character| character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}'))
}

fn exact_fields(object: &Map<String, Value>, fields: &[&str]) -> bool {
    object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field))
}

/// Terminal result of one replayed queue position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Outcome {
    /// The accepted proposal completed the requested work.
    Solved,
    /// The accepted proposal broke previously working behavior.
    Harmed,
    /// The accepted proposal shipped without solving the requested work.
    Neutral,
    /// No proposal shipped before rejection or the check-budget cutoff.
    Abstained,
}

impl Outcome {
    /// Every terminal outcome in report order.
    pub const ALL: [Self; 4] = [Self::Solved, Self::Harmed, Self::Neutral, Self::Abstained];

    /// Return the stable JSON label for this outcome.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::Harmed => "harmed",
            Self::Neutral => "neutral",
            Self::Abstained => "abstained",
        }
    }

    fn from_shipped(value: &str) -> Option<Self> {
        match value {
            "solved" => Some(Self::Solved),
            "harmed" => Some(Self::Harmed),
            "neutral" => Some(Self::Neutral),
            _ => None,
        }
    }
}

/// Fixed acceptance decision and check cost at one queue position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Decision {
    /// Whether the gate accepts this proposal when reached.
    pub accepted: bool,
    /// Checks consumed whether the proposal is accepted or refused.
    pub checks: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct Episode {
    pub(crate) workflow: String,
    pub(crate) queue: Vec<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub(crate) arms: BTreeMap<String, String>,
    pub(crate) budget: u64,
    pub(crate) min_gain_points: f64,
    pub(crate) max_harm_points: f64,
    pub(crate) episodes: BTreeMap<String, Episode>,
}

#[derive(Clone, Debug)]
pub(crate) struct Replay {
    pub(crate) plan: Plan,
    pub(crate) labels: BTreeMap<String, Outcome>,
    pub(crate) decisions: [BTreeMap<String, Vec<Option<Decision>>>; 2],
}

fn points(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_number)
        .and_then(serde_json::Number::as_f64)
        .filter(|value| value.is_finite() && (0.0..=100.0).contains(value))
}

fn check_plan(plan: &Value) -> Result<(Plan, BTreeMap<String, String>)> {
    let plan_object = plan.as_object().filter(|plan| exact_fields(plan, &PLAN));
    let Some(plan_object) = plan_object else {
        return Err(value_error("plan has missing or extra fields"));
    };
    let arms = plan_object
        .get("arms")
        .and_then(Value::as_object)
        .filter(|arms| {
            exact_fields(arms, &ARMS)
                && arms.values().all(is_sha256)
                && arms.get(ARMS[0]) != arms.get(ARMS[1])
        });
    let Some(arms) = arms else {
        return Err(value_error("plan needs two different arm digests"));
    };
    need(
        plan_object.get("labels_sha256").is_some_and(is_sha256),
        "plan needs a digest of the outcome labels",
    )?;
    let budget = plan_object
        .get("budget")
        .and_then(strict_u64)
        .filter(|budget| *budget > 0);
    let Some(budget) = budget else {
        return Err(value_error("budget must be a positive number of checks"));
    };
    let min_gain_points = points(plan_object.get("min_gain_points"));
    let max_harm_points = points(plan_object.get("max_harm_points"));
    let (Some(min_gain_points), Some(max_harm_points)) = (min_gain_points, max_harm_points) else {
        return Err(value_error(
            "expected a positive minimum gain and a nonnegative harm limit, in points up to 100",
        ));
    };
    need(
        min_gain_points > 0.0,
        "expected a positive minimum gain and a nonnegative harm limit, in points up to 100",
    )?;
    let episodes = plan_object
        .get("episodes")
        .and_then(Value::as_object)
        .filter(|episodes| !episodes.is_empty() && episodes.keys().all(|name| named(name)));
    let Some(episodes) = episodes else {
        return Err(value_error("plan needs named episodes"));
    };
    let mut owner = BTreeMap::<String, String>::new();
    let mut parsed_episodes = BTreeMap::new();
    let mut arm_names = BTreeMap::new();
    for arm in ARMS {
        let digest = arms
            .get(arm)
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("plan needs two different arm digests"))?;
        arm_names.insert(arm.to_owned(), digest.to_owned());
    }
    for (key, value) in episodes {
        let row = value.as_object().filter(|row| {
            exact_fields(row, &["workflow", "queue"])
                && row
                    .get("workflow")
                    .and_then(Value::as_str)
                    .is_some_and(named)
        });
        let Some(row) = row else {
            return Err(value_error("each episode needs a workflow and a queue"));
        };
        let workflow = row
            .get("workflow")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("each episode needs a workflow and a queue"))?;
        let queue = row
            .get("queue")
            .and_then(Value::as_array)
            .filter(|queue| !queue.is_empty());
        let Some(queue) = queue else {
            return Err(value_error("each queue needs named proposals"));
        };
        let mut parsed_queue = Vec::with_capacity(queue.len());
        for proposal in queue {
            let Some(proposal) = proposal.as_str().filter(|proposal| named(proposal)) else {
                return Err(value_error("each queue needs named proposals"));
            };
            let previous = owner.insert(proposal.to_owned(), workflow.to_owned());
            need(
                previous.is_none_or(|previous| previous == workflow),
                "a proposal shared by two workflows makes them dependent",
            )?;
            parsed_queue.push(proposal.to_owned());
        }
        parsed_episodes.insert(
            key.clone(),
            Episode {
                workflow: workflow.to_owned(),
                queue: parsed_queue,
            },
        );
    }
    let workflows: BTreeSet<&String> = owner.values().collect();
    need(
        workflows.len() > 1,
        "an interval needs at least two workflows",
    )?;
    Ok((
        Plan {
            arms: arm_names,
            budget,
            min_gain_points,
            max_harm_points,
            episodes: parsed_episodes,
        },
        owner,
    ))
}

fn parse_labels(
    labels: &Value,
    owner: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Outcome>> {
    let Some(labels) = labels.as_object().filter(|labels| {
        labels.len() == owner.len() && labels.keys().all(|proposal| owner.contains_key(proposal))
    }) else {
        return Err(value_error(
            "labels must cover exactly the planned proposals",
        ));
    };
    let mut parsed = BTreeMap::new();
    for (proposal, value) in labels {
        let label = value.as_str().and_then(Outcome::from_shipped);
        let Some(label) = label else {
            return Err(value_error("labels must be solved, harmed or neutral"));
        };
        parsed.insert(proposal.clone(), label);
    }
    Ok(parsed)
}

fn parse_step(step: &Value, proposal: Option<&str>) -> Result<Option<Decision>> {
    if step.is_null() {
        return Ok(None);
    }
    let Some(items) = step.as_array() else {
        return Err(value_error(
            "expected matching [proposal, accepted, checks] or null",
        ));
    };
    let (accepted, checks, valid) = match proposal {
        Some(proposal) if items.len() == 3 => (
            items.get(1).and_then(Value::as_bool),
            items.get(2).and_then(strict_u64),
            items.first().and_then(Value::as_str) == Some(proposal),
        ),
        None if items.len() == 2 => (
            items.first().and_then(Value::as_bool),
            items.get(1).and_then(strict_u64),
            true,
        ),
        _ => (None, None, false),
    };
    let (Some(accepted), Some(checks)) = (accepted, checks) else {
        return Err(value_error(
            "expected matching [proposal, accepted, checks] or null",
        ));
    };
    need(
        valid,
        "expected matching [proposal, accepted, checks] or null",
    )?;
    Ok(Some(Decision { accepted, checks }))
}

fn parse_decisions(
    arm: &Value,
    digest: &str,
    episodes: &BTreeMap<String, Episode>,
) -> Result<BTreeMap<String, Vec<Option<Decision>>>> {
    let arm_object = arm.as_object().filter(|arm| {
        exact_fields(arm, &["artifact_sha256", "decisions"])
            && arm.get("artifact_sha256").and_then(Value::as_str) == Some(digest)
    });
    let Some(arm_object) = arm_object else {
        return Err(value_error(
            "trace used another artifact or has other fields",
        ));
    };
    let rows = arm_object
        .get("decisions")
        .and_then(Value::as_object)
        .filter(|rows| {
            rows.len() == episodes.len() && rows.keys().all(|key| episodes.contains_key(key))
        });
    let Some(rows) = rows else {
        return Err(value_error(
            "each arm must cover exactly the planned episodes",
        ));
    };
    let mut parsed = BTreeMap::new();
    for (key, steps) in rows {
        let episode = episodes
            .get(key)
            .ok_or_else(|| value_error("each arm must cover exactly the planned episodes"))?;
        let Some(steps) = steps
            .as_array()
            .filter(|steps| steps.len() == episode.queue.len())
        else {
            return Err(value_error("expected one entry per queue position"));
        };
        let mut decisions = Vec::with_capacity(steps.len());
        for (proposal, step) in episode.queue.iter().zip(steps) {
            decisions.push(parse_step(step, Some(proposal))?);
        }
        parsed.insert(key.clone(), decisions);
    }
    Ok(parsed)
}

pub(crate) fn parse_replay(plan: &Value, traces: &Value, labels: &Value) -> Result<Replay> {
    let (plan, owner) = check_plan(plan)?;
    let labels = parse_labels(labels, &owner)?;
    let traces = traces
        .as_object()
        .filter(|traces| exact_fields(traces, &ARMS));
    let Some(traces) = traces else {
        return Err(value_error("expected control and treatment traces"));
    };
    let mut decisions = Vec::new();
    for arm in ARMS {
        let trace = traces
            .get(arm)
            .ok_or_else(|| value_error("expected control and treatment traces"))?;
        let digest = plan
            .arms
            .get(arm)
            .ok_or_else(|| value_error("plan needs two different arm digests"))?;
        decisions.push(parse_decisions(trace, digest, &plan.episodes)?);
    }
    if decisions.len() != 2 {
        return Err(value_error("expected control and treatment traces"));
    }
    let mut decisions = decisions.into_iter();
    let control = decisions
        .next()
        .ok_or_else(|| value_error("expected control and treatment traces"))?;
    let treatment = decisions
        .next()
        .ok_or_else(|| value_error("expected control and treatment traces"))?;
    Ok(Replay {
        plan,
        labels,
        decisions: [control, treatment],
    })
}

pub(crate) fn ship_steps(steps: &[Option<Decision>], budget: u64) -> Result<(Option<usize>, u64)> {
    let mut spent = 0_u64;
    for (index, step) in steps.iter().enumerate() {
        let Some(step) = step else {
            return Err(value_error(
                "the queue reached a proposal with no recorded decision",
            ));
        };
        if step.checks > budget.saturating_sub(spent) {
            break;
        }
        spent = spent
            .checked_add(step.checks)
            .ok_or_else(|| value_error("check total exceeds the integer range"))?;
        if step.accepted {
            return Ok((Some(index), spent));
        }
    }
    Ok((None, spent))
}

/// Replay a standalone list of `[accepted, checks]` decisions or nulls.
pub fn ship(decisions: &Value, budget: u64) -> Result<(Option<usize>, u64)> {
    let Some(decisions) = decisions.as_array() else {
        return Err(value_error("expected a queue of recorded decisions"));
    };
    let mut parsed = Vec::with_capacity(decisions.len());
    for step in decisions {
        parsed.push(parse_step(step, None)?);
    }
    ship_steps(&parsed, budget)
}

fn inside(t: f64, df: u32, df_float: f64) -> f64 {
    let angle = (t / df_float.sqrt()).atan();
    let cos2 = angle.cos().powi(2);
    let mut term = if df % 2 == 1 { angle.cos() } else { 1.0 };
    let mut total = 0.0;
    let start = if df % 2 == 1 { 3 } else { 2 };
    let mut k = start;
    while k <= df {
        total += term;
        term *= cos2 * f64::from(k - 1) / f64::from(k);
        k = k.saturating_add(2);
    }
    total *= angle.sin();
    if df % 2 == 1 {
        (angle + total) * 2.0 / std::f64::consts::PI
    } else {
        total
    }
}

/// Two-sided 95% Student t quantile for positive whole degrees of freedom.
pub fn t975(df: usize) -> Result<f64> {
    if df == 0 {
        return Err(value_error("degrees of freedom must be positive"));
    }
    let df = u32::try_from(df)
        .map_err(|_| value_error("degrees of freedom exceed the supported range"))?;
    let df_float = f64::from(df);
    let mut low = 1.0;
    let mut high = 13.0;
    for _ in 0..60 {
        let mid = f64::midpoint(low, high);
        if inside(mid, df, df_float) < 0.95 {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(high)
}

struct Paired {
    points: f64,
    interval95: Option<[f64; 2]>,
    higher: usize,
    lower: usize,
    tied: usize,
}

fn finite(value: &BigRational) -> Result<f64> {
    value
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| value_error("paired result exceeds the finite number range"))
}

fn paired(diffs: &[BigRational]) -> Result<Paired> {
    let Some(first) = diffs.first() else {
        return Err(value_error("an interval needs at least two workflows"));
    };
    if diffs.len() < 2 {
        return Err(value_error("an interval needs at least two workflows"));
    }
    let n = BigRational::from_integer(BigInt::from(diffs.len()));
    let sum = diffs
        .iter()
        .fold(BigRational::zero(), |total, value| total + value);
    let mean = sum / n.clone();
    let equal = diffs.iter().all(|value| value == first);
    let mut interval95 = None;
    if !equal {
        let numerator = diffs.iter().fold(BigRational::zero(), |total, value| {
            let delta = value - &mean;
            total + delta.clone() * delta
        });
        let denominator = BigInt::from(diffs.len()) * BigInt::from(diffs.len() - 1);
        let variance = numerator / BigRational::from_integer(denominator);
        let half = t975(diffs.len() - 1)? * finite(&variance)?.sqrt();
        let center = finite(&mean)?;
        interval95 = Some([
            (-100.0_f64).max(100.0 * (center - half)),
            100.0_f64.min(100.0 * (center + half)),
        ]);
    }
    Ok(Paired {
        points: finite(&(mean * BigRational::from_integer(BigInt::from(100))))?,
        interval95,
        higher: diffs
            .iter()
            .filter(|value| **value > BigRational::zero())
            .count(),
        lower: diffs
            .iter()
            .filter(|value| **value < BigRational::zero())
            .count(),
        tied: diffs.iter().filter(|value| value.is_zero()).count(),
    })
}

fn paired_value(value: &Paired) -> Value {
    let interval = value
        .interval95
        .map_or(Value::Null, |interval| json!(interval));
    json!({
        "points": value.points,
        "interval95": interval,
        "higher": value.higher,
        "lower": value.lower,
        "tied": value.tied,
    })
}

fn add_count(counts: &mut BTreeMap<Outcome, u64>, outcome: Outcome) -> Result<()> {
    let count = counts.entry(outcome).or_default();
    *count = count
        .checked_add(1)
        .ok_or_else(|| value_error("episode count exceeds the integer range"))?;
    Ok(())
}

fn arm_counts(
    workflows: &[String],
    ends: &BTreeMap<String, BTreeMap<Outcome, u64>>,
) -> Map<String, Value> {
    let mut result = Map::new();
    for outcome in Outcome::ALL {
        let count = workflows.iter().fold(0_u64, |total, workflow| {
            total.saturating_add(
                ends.get(workflow)
                    .and_then(|counts| counts.get(&outcome))
                    .copied()
                    .unwrap_or(0),
            )
        });
        result.insert(outcome.as_str().to_owned(), Value::from(count));
    }
    result
}

type WorkflowEnds = [BTreeMap<String, BTreeMap<Outcome, u64>>; 2];

struct ReplayTotals {
    flips: BTreeMap<(Outcome, Outcome), u64>,
    checks: [u64; 2],
    ends: WorkflowEnds,
    lost: Vec<String>,
    other: u64,
}

fn replay_totals(replay: &Replay) -> Result<ReplayTotals> {
    let plan = &replay.plan;
    let mut flips = BTreeMap::<(Outcome, Outcome), u64>::new();
    let mut checks = [0_u64; 2];
    let mut ends = [
        BTreeMap::<String, BTreeMap<Outcome, u64>>::new(),
        BTreeMap::<String, BTreeMap<Outcome, u64>>::new(),
    ];
    let mut lost = Vec::new();
    let mut other = 0_u64;
    for (key, episode) in &plan.episodes {
        let mut shipped = [None, None];
        let mut pair = [Outcome::Abstained; 2];
        for arm in 0..2 {
            let rows = replay
                .decisions
                .get(arm)
                .and_then(|decisions| decisions.get(key))
                .ok_or_else(|| value_error("each arm must cover exactly the planned episodes"))?;
            let (at, spent) = ship_steps(rows, plan.budget)?;
            if let Some(index) = at {
                let proposal = episode
                    .queue
                    .get(index)
                    .ok_or_else(|| value_error("accepted proposal is outside the queue"))?;
                shipped[arm] = Some(proposal.as_str());
                pair[arm] = replay.labels.get(proposal).copied().ok_or_else(|| {
                    value_error("labels must cover exactly the planned proposals")
                })?;
            }
            add_count(
                ends.get_mut(arm)
                    .ok_or_else(|| value_error("arm index is malformed"))?
                    .entry(episode.workflow.clone())
                    .or_default(),
                pair[arm],
            )?;
            let total = checks
                .get_mut(arm)
                .ok_or_else(|| value_error("arm index is malformed"))?;
            *total = total
                .checked_add(spent)
                .ok_or_else(|| value_error("check total exceeds the integer range"))?;
        }
        let flip = flips.entry((pair[0], pair[1])).or_default();
        *flip = flip
            .checked_add(1)
            .ok_or_else(|| value_error("episode count exceeds the integer range"))?;
        if pair[0] == pair[1] && shipped[0] != shipped[1] {
            other += 1;
        }
        if pair[0] == Outcome::Solved && pair[1] != Outcome::Solved {
            lost.push(key.clone());
        }
    }
    Ok(ReplayTotals {
        flips,
        checks,
        ends,
        lost,
        other,
    })
}

fn outcome_change(
    names: &[String],
    size: &BTreeMap<String, u64>,
    ends: &WorkflowEnds,
    outcome: Outcome,
) -> Result<Paired> {
    let mut diffs = Vec::with_capacity(names.len());
    for workflow in names {
        let control = ends[0]
            .get(workflow)
            .and_then(|counts| counts.get(&outcome))
            .copied()
            .unwrap_or(0);
        let treatment = ends[1]
            .get(workflow)
            .and_then(|counts| counts.get(&outcome))
            .copied()
            .unwrap_or(0);
        let count = size.get(workflow).copied().unwrap_or(0);
        if count == 0 {
            return Err(value_error("workflow has no episodes"));
        }
        diffs.push(BigRational::new(
            BigInt::from(treatment) - BigInt::from(control),
            BigInt::from(count),
        ));
    }
    paired(&diffs)
}

fn evaluate_replay(replay: &Replay) -> Result<Value> {
    let plan = &replay.plan;
    let ReplayTotals {
        flips,
        checks,
        ends,
        lost,
        other,
    } = replay_totals(replay)?;
    let names: Vec<String> = ends[0].keys().cloned().collect();
    let mut size = BTreeMap::new();
    for workflow in &names {
        let count = ends[0]
            .get(workflow)
            .map_or(0_u64, |counts| counts.values().sum());
        size.insert(workflow.clone(), count);
    }
    let solved = outcome_change(&names, &size, &ends, Outcome::Solved)?;
    let harmed = outcome_change(&names, &size, &ends, Outcome::Harmed)?;
    let abstained = outcome_change(&names, &size, &ends, Outcome::Abstained)?;
    let mut reasons = Vec::new();
    let mut decision = "unresolved";
    match solved.interval95 {
        None => reasons.push("every workflow changed equally, so there is no interval".to_owned()),
        Some(interval) if interval[1] < plan.min_gain_points => {
            decision = "hold";
            reasons.push("the interval rules out the minimum gain".to_owned());
        }
        Some(interval) if interval[0] < plan.min_gain_points => {
            reasons.push("the interval includes gains below the minimum".to_owned());
        }
        Some(_) => reasons.push(
            "descriptive only: the interval cannot establish a population gain or exclude rare harm"
                .to_owned(),
        ),
    }
    if harmed.points > plan.max_harm_points {
        decision = "hold";
        reasons.push("harmful shipments rose past the limit".to_owned());
    }
    let mut arms = Map::new();
    for (index, name) in ARMS.iter().enumerate() {
        let mut counts = arm_counts(&names, &ends[index]);
        counts.insert("checks".to_owned(), Value::from(checks[index]));
        arms.insert((*name).to_owned(), Value::Object(counts));
    }
    let mut flip_report = Map::new();
    for control in Outcome::ALL {
        let mut row = Map::new();
        for treatment in Outcome::ALL {
            row.insert(
                treatment.as_str().to_owned(),
                Value::from(flips.get(&(control, treatment)).copied().unwrap_or(0)),
            );
        }
        flip_report.insert(control.as_str().to_owned(), Value::Object(row));
    }
    let gained = Outcome::ALL
        .iter()
        .filter(|outcome| **outcome != Outcome::Solved)
        .fold(0_u64, |total, outcome| {
            total.saturating_add(
                flips
                    .get(&(*outcome, Outcome::Solved))
                    .copied()
                    .unwrap_or(0),
            )
        });
    let solved_transitions: u64 = flips
        .iter()
        .filter(|((control, treatment), _)| {
            control != treatment && (*control == Outcome::Solved || *treatment == Outcome::Solved)
        })
        .map(|(_, count)| *count)
        .sum();
    let total = plan.episodes.len() as u64;
    let completion = json!({
        "gained": gained,
        "lost": lost.len(),
        "tied": total.saturating_sub(solved_transitions),
    });
    let mut by_workflow = Map::new();
    for workflow in &names {
        let mut row = Map::new();
        row.insert(
            "episodes".to_owned(),
            Value::from(size.get(workflow).copied().unwrap_or(0)),
        );
        for (index, arm) in ARMS.iter().enumerate() {
            let mut counts = Map::new();
            for outcome in Outcome::ALL {
                counts.insert(
                    outcome.as_str().to_owned(),
                    Value::from(
                        ends[index]
                            .get(workflow)
                            .and_then(|values| values.get(&outcome))
                            .copied()
                            .unwrap_or(0),
                    ),
                );
            }
            row.insert((*arm).to_owned(), Value::Object(counts));
        }
        by_workflow.insert(workflow.clone(), Value::Object(row));
    }
    Ok(json!({
        "scope": SCOPE,
        "decision": decision,
        "reasons": reasons,
        "workflows": names.len(),
        "episodes": total,
        "budget": plan.budget,
        "arms": arms,
        "change": {
            "solved": paired_value(&solved),
            "harmed": paired_value(&harmed),
            "abstained": paired_value(&abstained),
        },
        "flips": flip_report,
        "completion": completion,
        "same_end_other_proposal": other,
        "lost_episodes": lost,
        "by_workflow": by_workflow,
    }))
}

/// Compare recorded gates under one budget without granting statistical clearance.
pub fn evaluate(plan: &Value, traces: &Value, labels: &Value) -> Result<Value> {
    evaluate_replay(&parse_replay(plan, traces, labels)?)
}
