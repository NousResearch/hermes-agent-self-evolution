//! Deterministic contracts for exact proposal-order sensitivity.

use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::json::parse_unique;
use hermes_evolve_verification::queue_order::{
    WalkItem, WalkLimits, WalkResult, order_sensitivity, walk, walk_with_limits,
};
use hermes_evolve_verification::queue_outcome::{Decision, Outcome};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use serde_json::{Map, Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
type PanelItem = (Outcome, Decision, Decision);
type PanelRow = (&'static str, &'static str, Vec<PanelItem>);

fn fraction(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn item(weight: u64, label: Outcome, control: (bool, u64), treatment: (bool, u64)) -> WalkItem {
    WalkItem {
        weight,
        label,
        control: Decision {
            accepted: control.0,
            checks: control.1,
        },
        treatment: Decision {
            accepted: treatment.0,
            checks: treatment.1,
        },
    }
}

fn permutations(items: &[WalkItem]) -> Vec<Vec<WalkItem>> {
    fn visit(
        current: &mut Vec<WalkItem>,
        left: &mut Vec<WalkItem>,
        output: &mut Vec<Vec<WalkItem>>,
    ) {
        if left.is_empty() {
            output.push(current.clone());
            return;
        }
        for index in 0..left.len() {
            let value = left.remove(index);
            current.push(value);
            visit(current, left, output);
            current.pop();
            left.insert(index, value);
        }
    }
    let mut output = Vec::new();
    visit(&mut Vec::new(), &mut items.to_vec(), &mut output);
    output
}

fn replay_order(order: &[WalkItem], budget: u64) -> ([Outcome; 2], [u64; 2]) {
    let mut ends = [Outcome::Abstained; 2];
    let mut checks = [0_u64; 2];
    for arm in 0..2 {
        let mut spent = 0_u64;
        for row in order {
            let decision = if arm == 0 { row.control } else { row.treatment };
            if decision.checks > budget.saturating_sub(spent) {
                break;
            }
            spent = spent.saturating_add(decision.checks);
            if decision.accepted {
                ends[arm] = row.label;
                break;
            }
        }
        checks[arm] = spent;
    }
    (ends, checks)
}

fn enumerate_orders(items: &[WalkItem], budget: u64) -> WalkResult {
    let mut joint = BTreeMap::<(Outcome, Outcome), BigRational>::new();
    let mut checks = [BigRational::zero(), BigRational::zero()];
    for order in permutations(items) {
        let mut probability = BigRational::one();
        let mut left = BigInt::zero();
        for row in &order {
            left += BigInt::from(row.weight);
        }
        for row in &order {
            probability *= BigRational::new(BigInt::from(row.weight), left.clone());
            left -= BigInt::from(row.weight);
        }
        let (ends, spent) = replay_order(&order, budget);
        let entry = joint
            .entry((ends[0], ends[1]))
            .or_insert_with(BigRational::zero);
        *entry += probability.clone();
        for arm in 0..2 {
            checks[arm] +=
                probability.clone() * BigRational::from_integer(BigInt::from(spent[arm]));
        }
    }
    (joint, checks)
}

#[test]
fn exact_walk_matches_every_permutation() -> TestResult {
    for weights in [vec![1], vec![7], vec![1, 2, 5], vec![1, 1_000_000_000]] {
        for seed in 0..32_u64 {
            let mut state = seed;
            let count = 1 + usize::try_from(seed % 5)?;
            let labels = [Outcome::Solved, Outcome::Harmed, Outcome::Neutral];
            let items: Vec<WalkItem> = (0..count)
                .map(|index| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    let label_idx = usize::try_from(state % u64::try_from(labels.len())?)?;
                    let weight_idx = usize::try_from(state % u64::try_from(weights.len())?)?;
                    let label = labels[(label_idx + index) % labels.len()];
                    Ok::<WalkItem, Box<dyn std::error::Error>>(item(
                        weights[weight_idx],
                        label,
                        (state & 1 == 0, state % 4),
                        (state & 2 == 0, (state >> 2) % 4),
                    ))
                })
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(
                walk(&items, 1 + seed % 6)?,
                enumerate_orders(&items, 1 + seed % 6)
            );
        }
    }
    Ok(())
}

#[test]
fn worked_two_proposal_probabilities_and_budget_cutoffs_are_exact() -> TestResult {
    let items = [
        item(3, Outcome::Harmed, (true, 1), (false, 2)),
        item(1, Outcome::Solved, (true, 1), (true, 1)),
    ];
    let (joint, checks) = walk(&items, 3)?;
    assert_eq!(
        joint.get(&(Outcome::Harmed, Outcome::Solved)),
        Some(&fraction(3, 4))
    );
    assert_eq!(
        joint.get(&(Outcome::Solved, Outcome::Solved)),
        Some(&fraction(1, 4))
    );
    assert_eq!(checks, [BigRational::one(), fraction(5, 2)]);
    let (joint, checks) = walk(&items, 2)?;
    assert_eq!(
        joint.get(&(Outcome::Harmed, Outcome::Abstained)),
        Some(&fraction(3, 4))
    );
    assert_eq!(checks, [BigRational::one(), fraction(7, 4)]);

    let cutoff = [
        item(1, Outcome::Neutral, (false, 5), (false, 5)),
        item(1, Outcome::Solved, (true, 0), (true, 0)),
    ];
    let (joint, checks) = walk(&cutoff, 4)?;
    assert_eq!(
        joint.get(&(Outcome::Abstained, Outcome::Abstained)),
        Some(&fraction(1, 2))
    );
    assert_eq!(
        joint.get(&(Outcome::Solved, Outcome::Solved)),
        Some(&fraction(1, 2))
    );
    assert_eq!(checks, [BigRational::zero(), BigRational::zero()]);
    Ok(())
}

#[test]
fn duplicate_kinds_stay_compact_and_limits_fail_closed() -> TestResult {
    let mut rows = vec![item(1, Outcome::Harmed, (true, 1), (false, 1)); 30];
    rows.extend(vec![item(1, Outcome::Solved, (true, 1), (true, 1)); 30]);
    let (joint, _) = walk(&rows, 60)?;
    assert_eq!(joint.len(), 2);
    assert_eq!(
        joint.values().fold(BigRational::zero(), |a, b| a + b),
        BigRational::one()
    );

    let many: Vec<WalkItem> = (0..12)
        .map(|index| item(index + 1, Outcome::Neutral, (false, 0), (false, 0)))
        .collect();
    assert!(
        walk_with_limits(
            &many,
            1,
            WalkLimits {
                max_states: 100,
                ..WalkLimits::default()
            },
        )
        .is_err()
    );
    let wide: Vec<WalkItem> = (0..5)
        .map(|index| item(index + 1, Outcome::Neutral, (false, 1), (false, 1)))
        .collect();
    assert!(
        walk_with_limits(
            &wide,
            4,
            WalkLimits {
                max_state_slots: 20,
                ..WalkLimits::default()
            },
        )
        .is_err()
    );
    let fractions = [
        item(7, Outcome::Neutral, (false, 1), (false, 1)),
        item(9, Outcome::Neutral, (false, 1), (false, 1)),
    ];
    assert!(
        walk_with_limits(
            &fractions,
            1,
            WalkLimits {
                max_bits: 4,
                ..WalkLimits::default()
            },
        )
        .is_err()
    );
    Ok(())
}

struct Fixture {
    plan: Value,
    traces: Value,
    labels: Value,
}

fn panel(rows: &[PanelRow], budget: u64) -> Fixture {
    let mut episodes = Map::new();
    let mut labels = Map::new();
    let mut control = Map::new();
    let mut treatment = Map::new();
    for (index, (workflow, _, items)) in rows.iter().enumerate() {
        let key = format!("e{index}");
        let queue: Vec<String> = (0..items.len())
            .map(|position| format!("p{index}.{position}"))
            .collect();
        episodes.insert(key.clone(), json!({"workflow": workflow, "queue": queue}));
        let mut control_steps = Vec::new();
        let mut treatment_steps = Vec::new();
        for (proposal, (label, control_decision, treatment_decision)) in queue.iter().zip(items) {
            labels.insert(proposal.clone(), json!(label.as_str()));
            control_steps.push(json!([
                proposal,
                control_decision.accepted,
                control_decision.checks
            ]));
            treatment_steps.push(json!([
                proposal,
                treatment_decision.accepted,
                treatment_decision.checks
            ]));
        }
        control.insert(key.clone(), Value::Array(control_steps));
        treatment.insert(key, Value::Array(treatment_steps));
    }
    let labels = Value::Object(labels);
    let labels_sha256 = sha256(
        serde_json::to_string(&labels)
            .map_or_else(|_| Vec::new(), String::into_bytes)
            .as_slice(),
    );
    let arms = json!({"control": "1".repeat(64), "treatment": "2".repeat(64)});
    let plan = json!({
        "labels_sha256": labels_sha256,
        "arms": arms,
        "budget": budget,
        "min_gain_points": 1,
        "max_harm_points": 100,
        "episodes": episodes,
    });
    let traces = json!({
        "control": {"artifact_sha256": arms["control"], "decisions": control},
        "treatment": {"artifact_sha256": arms["treatment"], "decisions": treatment},
    });
    Fixture {
        plan,
        traces,
        labels,
    }
}

fn flip_rows() -> Vec<PanelRow> {
    let decisions = (
        Decision {
            accepted: true,
            checks: 1,
        },
        Decision {
            accepted: false,
            checks: 1,
        },
        Decision {
            accepted: true,
            checks: 1,
        },
    );
    (0..2)
        .map(|index| {
            let workflow = if index == 0 { "a" } else { "b" };
            (
                workflow,
                workflow,
                vec![
                    (Outcome::Harmed, decisions.0, decisions.1),
                    (Outcome::Solved, decisions.0, decisions.2),
                    (
                        Outcome::Neutral,
                        Decision {
                            accepted: false,
                            checks: 1,
                        },
                        Decision {
                            accepted: false,
                            checks: 3,
                        },
                    ),
                ],
            )
        })
        .collect()
}

fn weights_for(labels: &Value, emphasized: &str, weight: u64) -> Value {
    let mut table = Map::new();
    if let Some(labels) = labels.as_object() {
        for proposal in labels.keys() {
            table.insert(
                proposal.clone(),
                Value::from(if proposal.ends_with(emphasized) {
                    weight
                } else {
                    1
                }),
            );
        }
    }
    json!({"scenario": table})
}

#[test]
fn arrival_order_can_reverse_results_without_hiding_losses() -> TestResult {
    let fixture = panel(&flip_rows(), 3);
    let mut weights = Map::new();
    weights.insert(
        "harmful".to_owned(),
        weights_for(&fixture.labels, ".0", 8)["scenario"].clone(),
    );
    weights.insert(
        "neutral".to_owned(),
        weights_for(&fixture.labels, ".2", 8)["scenario"].clone(),
    );
    let report = order_sensitivity(
        &fixture.plan,
        &fixture.traces,
        &fixture.labels,
        &Value::Object(weights),
    )?;
    let equal = report["scenarios"]["equal"]["change"]["solved"]
        .as_f64()
        .ok_or("missing equal")?;
    let harmful = report["scenarios"]["harmful"]["change"]["solved"]
        .as_f64()
        .ok_or("missing scenario")?;
    let neutral = report["scenarios"]["neutral"]["change"]["solved"]
        .as_f64()
        .ok_or("missing scenario")?;
    assert!(equal.abs() < 1e-12);
    assert!((harmful - 100.0 * (0.4 - 1.0 / 90.0)).abs() < 1e-10);
    assert!((neutral + harmful).abs() < 1e-10);
    assert!(
        (report["scenarios"]["equal"]["solved_gained"]
            .as_f64()
            .ok_or("missing gain")?
            - 100.0 / 6.0)
            .abs()
            < 1e-10
    );
    assert_eq!(
        report["scenarios"]["equal"]["solved_gained"],
        report["scenarios"]["equal"]["solved_lost"]
    );
    assert_eq!(
        report["any_order"]["solved"],
        json!({"lowest": -100.0, "highest": 100.0})
    );
    Ok(())
}

#[test]
fn extreme_weights_do_not_replace_any_order_bounds() -> TestResult {
    let mut losses = Vec::new();
    for weight in [1, 3, 9] {
        let rows = [
            item(9, Outcome::Neutral, (false, 1), (true, 1)),
            item(weight, Outcome::Solved, (true, 1), (true, 1)),
            item(1, Outcome::Harmed, (true, 1), (true, 1)),
        ];
        losses.push(
            walk(&rows, 9)?
                .0
                .get(&(Outcome::Solved, Outcome::Neutral))
                .cloned()
                .ok_or("missing loss")?,
        );
    }
    assert_eq!(losses[1], fraction(27, 52));
    assert!(losses[1] > losses[0] && losses[1] > losses[2]);

    let win = vec![(
        Outcome::Solved,
        Decision {
            accepted: false,
            checks: 1,
        },
        Decision {
            accepted: true,
            checks: 1,
        },
    )];
    let lose = vec![(
        Outcome::Solved,
        Decision {
            accepted: true,
            checks: 1,
        },
        Decision {
            accepted: false,
            checks: 1,
        },
    )];
    let mut rows = Vec::new();
    for _ in 0..8 {
        rows.push(("big", "big", win.clone()));
    }
    for _ in 0..2 {
        rows.push(("small", "small", lose.clone()));
    }
    let fixture = panel(&rows, 3);
    let report = order_sensitivity(
        &fixture.plan,
        &fixture.traces,
        &fixture.labels,
        &json!({"w": {}}),
    );
    assert!(report.is_err());
    let weights = weights_for(&fixture.labels, "no-match", 3);
    let report = order_sensitivity(&fixture.plan, &fixture.traces, &fixture.labels, &weights)?;
    assert_eq!(
        report["scenarios"]["scenario"],
        report["scenarios"]["equal"]
    );
    assert_eq!(
        report["scenarios"]["scenario"]["change"],
        json!({"solved": 0.0, "harmed": 0.0, "abstained": 0.0})
    );
    assert_eq!(
        report["scenarios"]["scenario"]["expected_checks"],
        json!({"control": 10.0, "treatment": 10.0})
    );
    assert_eq!(
        report["any_order"]["solved"],
        json!({"lowest": 0.0, "highest": 0.0})
    );
    Ok(())
}

#[test]
fn incomplete_decisions_and_malformed_weights_are_refused() {
    let fixture = panel(&flip_rows(), 3);
    let valid = weights_for(&fixture.labels, ".0", 1);
    for replacement in [
        json!(null),
        json!({}),
        json!({"equal": valid["scenario"]}),
        json!({" ": valid["scenario"]}),
        json!({"x": []}),
        json!({"x": {}}),
        json!({"x": {"ghost": 1}}),
    ] {
        assert!(
            order_sensitivity(
                &fixture.plan,
                &fixture.traces,
                &fixture.labels,
                &replacement
            )
            .is_err()
        );
    }
    for weight in [json!(0), json!(-1), json!(1.5), json!(true)] {
        let mut changed = valid.clone();
        changed["scenario"]["p0.0"] = weight;
        assert!(
            order_sensitivity(&fixture.plan, &fixture.traces, &fixture.labels, &changed).is_err()
        );
    }
    let mut missing = panel(&flip_rows(), 3);
    missing.traces["control"]["decisions"]["e0"][1] = Value::Null;
    assert!(order_sensitivity(&missing.plan, &missing.traces, &missing.labels, &valid).is_err());
}

struct MemoryTransport {
    files: BTreeMap<String, Vec<u8>>,
}

impl CliTransport for MemoryTransport {
    fn read(&self, path: &str) -> VResult<String> {
        let bytes = self
            .files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))?;
        String::from_utf8(bytes).map_err(|error| VerificationError::Value(error.to_string()))
    }

    fn read_bytes(&self, path: &str) -> VResult<Vec<u8>> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| VerificationError::Value(format!("missing file: {path}")))
    }

    fn write(&self, _path: &str, _text: &str, _exclusive: bool) -> VResult<()> {
        Err(VerificationError::Value("read-only transport".to_owned()))
    }
}

fn invoke_plain(with_weights: bool, raw_weights: Option<&str>) -> TestResult<(i32, Option<Value>)> {
    let fixture = panel(&flip_rows(), 3);
    let weights_value = weights_for(&fixture.labels, "", 2);
    let weights_text = match raw_weights {
        Some(text) => text.to_owned(),
        None => serde_json::to_string(&weights_value)?,
    };
    let plan = serde_json::to_string(&fixture.plan)?;
    let files = BTreeMap::from([
        ("plan".to_owned(), plan.as_bytes().to_vec()),
        ("traces".to_owned(), serde_json::to_vec(&fixture.traces)?),
        ("labels".to_owned(), serde_json::to_vec(&fixture.labels)?),
        ("weights".to_owned(), weights_text.into_bytes()),
    ]);
    let mut args = vec![
        "queue-outcome".to_owned(),
        "traces".to_owned(),
        "--labels".to_owned(),
        "labels".to_owned(),
        "--plan".to_owned(),
        "plan".to_owned(),
        "--plan-sha256".to_owned(),
        sha256(plan.as_bytes()),
    ];
    if with_weights {
        args.extend(["--order-weights".to_owned(), "weights".to_owned()]);
    }
    let outcome = run_with_transport(&args, &MemoryTransport { files });
    Ok((
        outcome.exit_code,
        if outcome.stdout.is_empty() {
            None
        } else {
            Some(parse_unique(&outcome.stdout)?)
        },
    ))
}

#[test]
fn cli_adds_only_order_fields_and_never_grants_promotion() -> TestResult {
    let (plain_code, plain) = invoke_plain(false, None)?;
    let (full_code, full) = invoke_plain(true, None)?;
    assert_eq!(plain_code, 1);
    assert_eq!(full_code, 1);
    let mut full = full.ok_or("missing full report")?;
    assert_eq!(
        full["order"]["scenarios"]["scenario"]["change"]["solved"],
        json!(0.0)
    );
    let order_digest = full
        .as_object_mut()
        .and_then(|object| object.remove("order_weights_sha256"));
    assert_eq!(
        order_digest.and_then(|value| value.as_str().map(str::len)),
        Some(64)
    );
    assert!(
        full.as_object_mut()
            .and_then(|object| object.remove("order"))
            .is_some()
    );
    assert_eq!(Some(full), plain);
    assert_eq!(invoke_plain(true, Some("{\"x\": {}, \"x\": {}}"))?.0, 2);
    assert_eq!(invoke_plain(true, Some("null"))?.0, 2);
    Ok(())
}
