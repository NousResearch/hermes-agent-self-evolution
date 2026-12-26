//! Deterministic contracts for matched queue outcomes and their command surface.

use std::collections::BTreeMap;

use hermes_evolve_verification::cli::{CliTransport, run_with_transport};
use hermes_evolve_verification::error::{Result as VResult, VerificationError};
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::json::parse_unique;
use hermes_evolve_verification::queue_outcome::{evaluate, ship, t975};
use serde_json::{Map, Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
type Dec = Option<(bool, u64)>;
const YES: Dec = Some((true, 1));
const NO: Dec = Some((false, 1));

#[derive(Clone)]
struct EpisodeFixture {
    workflow: String,
    labels: Vec<String>,
    control: Vec<Dec>,
    treatment: Vec<Dec>,
}

fn episode(
    workflow: impl Into<String>,
    labels: &[&str],
    control: &[Dec],
    treatment: &[Dec],
) -> EpisodeFixture {
    EpisodeFixture {
        workflow: workflow.into(),
        labels: labels.iter().map(|label| (*label).to_owned()).collect(),
        control: control.to_vec(),
        treatment: treatment.to_vec(),
    }
}

struct Fixture {
    plan: Value,
    traces: Value,
    labels: Value,
}

fn panel(rows: &[EpisodeFixture], budget: u64, gain: f64, harm: f64) -> Fixture {
    let mut episodes = Map::new();
    let mut labels = Map::new();
    let mut control = Map::new();
    let mut treatment = Map::new();
    for (index, row) in rows.iter().enumerate() {
        let key = format!("e{index}");
        let queue: Vec<String> = (0..row.labels.len())
            .map(|position| format!("p{index}.{position}"))
            .collect();
        episodes.insert(
            key.clone(),
            json!({"workflow": row.workflow.as_str(), "queue": queue}),
        );
        for (position, label) in row.labels.iter().enumerate() {
            labels.insert(format!("p{index}.{position}"), json!(label));
        }
        let convert = |decisions: &[Dec]| {
            Value::Array(
                decisions
                    .iter()
                    .zip(&queue)
                    .map(|(decision, proposal)| {
                        decision.map_or(Value::Null, |(accepted, checks)| {
                            json!([proposal, accepted, checks])
                        })
                    })
                    .collect(),
            )
        };
        control.insert(key.clone(), convert(&row.control));
        treatment.insert(key, convert(&row.treatment));
    }
    let labels = Value::Object(labels);
    let arms = json!({"control": "1".repeat(64), "treatment": "2".repeat(64)});
    let labels_sha256 = sha256(
        serde_json::to_string(&labels)
            .map_or_else(|_| Vec::new(), String::into_bytes)
            .as_slice(),
    );
    let plan = json!({
        "labels_sha256": labels_sha256,
        "arms": arms,
        "budget": budget,
        "min_gain_points": gain,
        "max_harm_points": harm,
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

fn winning() -> Fixture {
    let mut rows = Vec::new();
    for workflow in 0..6 {
        for index in 0..4 {
            let treatment = if index < 3 + workflow % 2 {
                vec![NO, YES]
            } else {
                vec![YES, None]
            };
            rows.push(episode(
                format!("w{workflow}"),
                &["harmed", "solved"],
                &[YES, None],
                &treatment,
            ));
        }
    }
    panel(&rows, 9, 1.0, 0.0)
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

fn invoke_text(
    plan_text: &str,
    traces_text: &str,
    labels_text: &str,
    pin: Option<&str>,
    weights: Option<(&str, &str)>,
) -> TestResult<(i32, Option<Value>, String)> {
    let pin = pin.map_or_else(|| sha256(plan_text.as_bytes()), ToOwned::to_owned);
    let files = BTreeMap::from([
        ("plan.json".to_owned(), plan_text.as_bytes().to_vec()),
        ("traces.json".to_owned(), traces_text.as_bytes().to_vec()),
        ("labels.json".to_owned(), labels_text.as_bytes().to_vec()),
        (
            "weights.json".to_owned(),
            weights.map_or_else(Vec::new, |(_, text)| text.as_bytes().to_vec()),
        ),
    ]);
    let mut args = vec![
        "queue-outcome".to_owned(),
        "traces.json".to_owned(),
        "--labels".to_owned(),
        "labels.json".to_owned(),
        "--plan".to_owned(),
        "plan.json".to_owned(),
        "--plan-sha256".to_owned(),
        pin,
    ];
    if let Some((path, _)) = weights {
        args.extend(["--order-weights".to_owned(), path.to_owned()]);
    }
    let outcome = run_with_transport(&args, &MemoryTransport { files });
    let report = if outcome.stdout.is_empty() {
        None
    } else {
        Some(parse_unique(&outcome.stdout)?)
    };
    Ok((outcome.exit_code, report, outcome.stderr))
}

fn invoke(fixture: &Fixture, pin: Option<&str>) -> TestResult<(i32, Option<Value>, String)> {
    invoke_text(
        &serde_json::to_string(&fixture.plan)?,
        &serde_json::to_string(&fixture.traces)?,
        &serde_json::to_string(&fixture.labels)?,
        pin,
        None,
    )
}

#[test]
fn first_acceptance_and_unaffordable_checks_match_replay_rules() -> TestResult {
    assert_eq!(
        ship(&json!([[false, 1], [true, 1], [true, 1]]), 9)?,
        (Some(1), 2)
    );
    assert_eq!(ship(&json!([[true, 1], null]), 9)?, (Some(0), 1));
    assert_eq!(ship(&json!([[false, 1], [false, 1]]), 9)?, (None, 2));
    assert_eq!(ship(&json!([[false, 3], [true, 2]]), 5)?, (Some(1), 5));
    assert_eq!(
        ship(&json!([[false, 3], [true, 2], [true, 0]]), 4)?,
        (None, 3)
    );
    assert_eq!(ship(&json!([[false, 4], [true, 0]]), 4)?, (Some(1), 4));
    assert!(ship(&json!([[false, 1], null]), 9).is_err());
    Ok(())
}

#[test]
fn completed_work_flips_and_proposal_ties_are_reported() -> TestResult {
    let fixture = panel(
        &[
            episode("a", &["harmed", "solved"], &[YES, None], &[NO, YES]),
            episode("b", &["harmed", "neutral"], &[YES, None], &[NO, YES]),
            episode("b", &["harmed", "harmed"], &[YES, None], &[NO, NO]),
        ],
        9,
        1.0,
        0.0,
    );
    let report = evaluate(&fixture.plan, &fixture.traces, &fixture.labels)?;
    assert_eq!(
        report["flips"]["harmed"],
        json!({"solved": 1, "harmed": 0, "neutral": 1, "abstained": 1})
    );
    assert_eq!(
        report["completion"],
        json!({"gained": 1, "lost": 0, "tied": 2})
    );
    assert_eq!(
        report["arms"]["control"],
        json!({"solved": 0, "harmed": 3, "neutral": 0, "abstained": 0, "checks": 3})
    );
    assert_eq!(
        report["arms"]["treatment"],
        json!({"solved": 1, "harmed": 0, "neutral": 1, "abstained": 1, "checks": 6})
    );
    assert_eq!(report["change"]["harmed"]["points"], json!(-100.0));
    assert_eq!(report["change"]["solved"]["points"], json!(50.0));

    let swapped = panel(
        &[
            episode("a", &["solved", "solved"], &[YES, None], &[NO, YES]),
            episode("b", &["solved", "harmed"], &[YES, None], &[NO, YES]),
        ],
        9,
        1.0,
        0.0,
    );
    let report = evaluate(&swapped.plan, &swapped.traces, &swapped.labels)?;
    assert_eq!(report["same_end_other_proposal"], json!(1));
    assert_eq!(report["lost_episodes"], json!(["e1"]));
    assert_eq!(
        report["completion"],
        json!({"gained": 0, "lost": 1, "tied": 1})
    );
    assert_eq!(report["decision"], json!("hold"));
    Ok(())
}

#[test]
fn workflows_not_episode_multiplicity_drive_intervals() -> TestResult {
    let mut rows = Vec::new();
    for _ in 0..8 {
        rows.push(episode("big", &["solved"], &[NO], &[YES]));
    }
    for _ in 0..2 {
        rows.push(episode("small", &["solved"], &[YES], &[NO]));
    }
    let fixture = panel(&rows, 9, 1.0, 0.0);
    let solved =
        evaluate(&fixture.plan, &fixture.traces, &fixture.labels)?["change"]["solved"].clone();
    assert_eq!(solved["points"], json!(0.0));
    assert_eq!(solved["higher"], json!(1));
    assert_eq!(solved["lower"], json!(1));

    let rows = [
        episode("a", &["solved"], &[NO], &[YES]),
        episode("b", &["solved"], &[NO], &[NO]),
        episode("c", &["solved"], &[NO], &[YES]),
    ];
    let once = panel(&rows, 9, 1.0, 0.0);
    let many_rows: Vec<EpisodeFixture> =
        std::iter::repeat_n(&rows, 50).flatten().cloned().collect();
    let many = panel(&many_rows, 9, 1.0, 0.0);
    assert_eq!(
        evaluate(&once.plan, &once.traces, &once.labels)?["change"]["solved"],
        evaluate(&many.plan, &many.traces, &many.labels)?["change"]["solved"]
    );
    Ok(())
}

#[test]
fn t_quantiles_and_decision_boundaries_match_reference_values() -> TestResult {
    for (df, expected) in [
        (1, 12.7062),
        (2, 4.3027),
        (3, 3.1824),
        (4, 2.7764),
        (11, 2.2010),
        (15, 2.1314),
        (30, 2.0423),
        (120, 1.9799),
    ] {
        assert!((t975(df)? - expected).abs() < 0.00006);
    }
    assert!(t975(0).is_err());
    let fixture = winning();
    let base = evaluate(&fixture.plan, &fixture.traces, &fixture.labels)?;
    let lower = base["change"]["solved"]["interval95"][0]
        .as_f64()
        .ok_or("missing interval")?;
    assert_eq!(base["decision"], json!("unresolved"));
    for floor in [lower, lower + 0.001, 100.0] {
        let mut changed = winning();
        changed.plan["min_gain_points"] = json!(floor);
        assert_eq!(
            evaluate(&changed.plan, &changed.traces, &changed.labels)?["decision"],
            json!("unresolved")
        );
    }
    let mut flat_rows = Vec::new();
    for workflow in 0..8 {
        for index in 0..9 {
            flat_rows.push(episode(
                format!("w{workflow}"),
                &["solved"],
                &[NO],
                &[if workflow == 0 && index == 0 { YES } else { NO }],
            ));
        }
    }
    let flat = panel(&flat_rows, 9, 9.0, 0.0);
    assert_eq!(
        evaluate(&flat.plan, &flat.traces, &flat.labels)?["decision"],
        json!("hold")
    );
    Ok(())
}

#[test]
fn extra_harm_vetoes_even_a_positive_completion_change() -> TestResult {
    let mut fixture = winning();
    fixture.plan["episodes"]["x"] = json!({"workflow": "w0", "queue": ["x"]});
    fixture.labels["x"] = json!("harmed");
    fixture.traces["control"]["decisions"]["x"] = json!([["x", false, 1]]);
    fixture.traces["treatment"]["decisions"]["x"] = json!([["x", true, 1]]);
    let queue_names: BTreeMap<String, Vec<String>> = fixture.plan["episodes"]
        .as_object()
        .into_iter()
        .flat_map(Map::iter)
        .map(|(key, row)| {
            let queue = row["queue"].as_array().map_or_else(Vec::new, |items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            });
            (key.clone(), queue)
        })
        .collect();
    for (key, steps) in fixture.traces["control"]["decisions"]
        .as_object_mut()
        .into_iter()
        .flat_map(Map::iter_mut)
    {
        let proposals = queue_names.get(key).cloned().unwrap_or_default();
        *steps = Value::Array(
            proposals
                .iter()
                .map(|proposal| json!([proposal, false, 1]))
                .collect(),
        );
    }
    let report = evaluate(&fixture.plan, &fixture.traces, &fixture.labels)?;
    assert!(
        report["change"]["solved"]["points"]
            .as_f64()
            .is_some_and(|value| value > 0.0)
    );
    assert_eq!(report["decision"], json!("hold"));
    fixture.plan["max_harm_points"] = json!(100);
    assert_eq!(
        evaluate(&fixture.plan, &fixture.traces, &fixture.labels)?["decision"],
        json!("unresolved")
    );
    Ok(())
}

#[test]
fn malformed_or_partial_evidence_is_refused() {
    let base = winning();
    let mut variants = Vec::new();
    for value in [json!(0), json!(true), json!(-1), json!(1.0)] {
        let mut data = winning();
        data.plan["budget"] = value;
        variants.push(data);
    }
    let mut missing = base.plan.clone();
    missing.as_object_mut().map(|plan| plan.remove("budget"));
    let mut data = winning();
    data.plan = missing;
    variants.push(data);
    for label in [json!("abstained"), json!(true), json!(["solved"])] {
        let mut data = winning();
        data.labels["p0.0"] = label;
        variants.push(data);
    }
    for accepted in [json!(1), json!(null)] {
        let mut data = winning();
        data.traces["treatment"]["decisions"]["e0"][0] = json!(["p0.0", accepted, 1]);
        variants.push(data);
    }
    for checks in [json!(true), json!(-1), json!(1.0)] {
        let mut data = winning();
        data.traces["treatment"]["decisions"]["e0"][0] = json!(["p0.0", true, checks]);
        variants.push(data);
    }
    let mut data = winning();
    data.traces["treatment"]["decisions"]["e0"][1] = json!(["p0.0", false, 1]);
    variants.push(data);
    let mut data = winning();
    data.traces["treatment"]["artifact_sha256"] = json!("3".repeat(64));
    variants.push(data);
    let mut data = winning();
    data.plan["episodes"]["e0"]["queue"] = json!([]);
    variants.push(data);
    let mut data = winning();
    data.plan["episodes"]["e1"]["workflow"] = json!(" ");
    variants.push(data);
    let mut data = winning();
    data.plan["episodes"] = json!({});
    variants.push(data);
    let mut data = winning();
    data.labels
        .as_object_mut()
        .map(|labels| labels.remove("p0.0"));
    variants.push(data);
    let mut data = winning();
    data.labels["ghost"] = json!("solved");
    variants.push(data);
    for data in variants {
        assert!(evaluate(&data.plan, &data.traces, &data.labels).is_err());
    }
    let one = panel(
        &std::iter::repeat_n(episode("a", &["solved"], &[NO], &[YES]), 5).collect::<Vec<_>>(),
        9,
        1.0,
        0.0,
    );
    assert!(evaluate(&one.plan, &one.traces, &one.labels).is_err());
    let linked = panel(
        &[
            episode("a", &["solved"], &[NO], &[YES]),
            episode("b", &["solved"], &[NO], &[YES]),
        ],
        9,
        1.0,
        0.0,
    );
    let mut linked = linked;
    linked.plan["episodes"]["e1"]["queue"] = json!(["p0.0"]);
    linked
        .labels
        .as_object_mut()
        .map(|labels| labels.remove("p1.0"));
    assert!(evaluate(&linked.plan, &linked.traces, &linked.labels).is_err());
}

#[test]
fn cli_pins_every_document_and_rejects_duplicate_or_nonfinite_json() -> TestResult {
    let fixture = winning();
    let (code, report, stderr) = invoke(&fixture, None)?;
    assert_eq!(code, 1, "{stderr}");
    let report = report.ok_or("missing report")?;
    assert_eq!(report["labels_sha256"], fixture.plan["labels_sha256"]);
    assert_eq!(report["decision"], json!("unresolved"));
    assert_eq!(invoke(&fixture, Some(&"0".repeat(64)))?.0, 2);

    let labels_text =
        serde_json::to_string(&fixture.labels)?.replacen("\"harmed\"", "\"neutral\"", 1);
    assert_eq!(
        invoke_text(
            &serde_json::to_string(&fixture.plan)?,
            &serde_json::to_string(&fixture.traces)?,
            &labels_text,
            None,
            None,
        )?
        .0,
        2
    );
    assert_eq!(
        invoke_text(
            &serde_json::to_string(&fixture.plan)?,
            &serde_json::to_string(&fixture.traces)?,
            "{\"p0.0\":\"harmed\",\"p0.0\":\"solved\"}",
            None,
            None,
        )?
        .0,
        2
    );
    let plan_text = serde_json::to_string(&fixture.plan)?.replacen(
        "\"min_gain_points\":1.0",
        "\"min_gain_points\":NaN",
        1,
    );
    assert_eq!(
        invoke_text(
            &plan_text,
            &serde_json::to_string(&fixture.traces)?,
            &serde_json::to_string(&fixture.labels)?,
            None,
            None,
        )?
        .0,
        2
    );
    Ok(())
}
