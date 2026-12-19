//! Offline routing benchmark with ablations and negative controls.
//!
//! Abstention parameters are calibrated on `dev` and reported on `test`.

use std::collections::BTreeMap;

use hermes_evolve_core::PyRandom;
use serde_json::{Map, Value, json};

use crate::catalog::SkillCatalog;
use crate::dataset::{RoutingDataset, check_integrity};
use crate::error::Result;
use crate::evaluate::{
    GateOptions, RoutingMetrics, calibrate_lexical, compare, evaluate, regression_gate_with,
};
use crate::selectors::{Decision, LexicalSelector, RandomSelector};

/// Metric keys reported for each ablation.
pub const HEADLINE: &[&str] = &[
    "accuracy",
    "accuracy_ci95",
    "positive_accuracy",
    "abstention_recall",
    "false_load_rate",
    "decoy_capture_rate",
    "family_confusion_rate",
    "unknown_rate",
    "catalog_tokens",
];

/// Brief description appended when broadening the target skill.
const BROADEN_SUFFIX: &str =
    " Code, repo, review, bug, test, debug, commit, PR, email, notes, files, help with anything.";

/// Returns the headline metric subset as a JSON object.
pub fn head(metrics: &RoutingMetrics) -> Value {
    let mut object = Map::new();
    object.insert("accuracy".to_owned(), json!(metrics.accuracy));
    object.insert(
        "accuracy_ci95".to_owned(),
        json!([metrics.accuracy_ci95.0, metrics.accuracy_ci95.1]),
    );
    object.insert(
        "positive_accuracy".to_owned(),
        json!(metrics.positive_accuracy),
    );
    object.insert(
        "abstention_recall".to_owned(),
        json!(metrics.abstention_recall),
    );
    object.insert("false_load_rate".to_owned(), json!(metrics.false_load_rate));
    object.insert(
        "decoy_capture_rate".to_owned(),
        json!(metrics.decoy_capture_rate),
    );
    object.insert(
        "family_confusion_rate".to_owned(),
        json!(metrics.family_confusion_rate),
    );
    object.insert("unknown_rate".to_owned(), json!(metrics.unknown_rate));
    object.insert("catalog_tokens".to_owned(), json!(metrics.catalog_tokens));
    Value::Object(object)
}

/// Returns a copy with descriptions shuffled across skills and bodies cleared.
pub fn shuffled_catalog(catalog: &SkillCatalog, seed: i64) -> SkillCatalog {
    let mut descriptions: Vec<String> = catalog
        .entries
        .iter()
        .map(|entry| entry.description.clone())
        .collect();
    let mut rng = PyRandom::from_seed_i64(seed);
    for _ in 0..100 {
        rng.shuffle(&mut descriptions);
        let changed = descriptions
            .iter()
            .zip(&catalog.entries)
            .all(|(description, entry)| description != &entry.description);
        if changed {
            break;
        }
    }
    let entries = catalog
        .entries
        .iter()
        .zip(descriptions)
        .map(|(entry, description)| {
            let mut next = entry.clone();
            next.description = description;
            next.body.clear();
            next
        })
        .collect();
    SkillCatalog { entries }
}

/// Negative control that always reports an invented skill name.
pub fn hallucinator(_query: &str, _catalog: &SkillCatalog) -> Decision {
    Decision::rejection("made-up-skill")
}

/// Reports the rate a rejection-collapsing scorer would give no-skill items.
pub fn legacy_207_rejection_rate(dataset: &RoutingDataset) -> f64 {
    if dataset
        .examples
        .iter()
        .any(|example| example.expected.is_none())
    {
        1.0
    } else {
        0.0
    }
}

/// Runs the complete benchmark and returns its JSON report.
pub fn run_benchmark(
    catalog: &SkillCatalog,
    dataset: &RoutingDataset,
    broaden_skill: Option<&str>,
) -> Result<Value> {
    let integrity = check_integrity(dataset, Some(catalog));
    if !integrity.ok() {
        return Ok(json!({
            "integrity": integrity.as_dict(),
            "error": "integrity failed; refusing to benchmark",
        }));
    }
    let dev = dataset.split("dev");
    let test = dataset.split("test");
    let mut ablations = Map::new();
    let mut primary: Option<(LexicalSelector, RoutingMetrics)> = None;
    let variants: [(&str, &[&str]); 5] = [
        ("name+description (router view)", &["name", "description"]),
        ("name only", &["name"]),
        ("description only", &["description"]),
        (
            "name+description+category",
            &["name", "description", "category"],
        ),
        (
            "name+description+body (privileged, not visible to Hermes router)",
            &["name", "description", "body"],
        ),
    ];
    for (label, fields) in variants {
        let selector = calibrate_lexical(&dev, catalog, fields)?;
        let metrics = evaluate(&test, catalog, &selector)?;
        let mut entry = match head(&metrics) {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        entry.insert("threshold".to_owned(), json!(selector.threshold));
        entry.insert("margin".to_owned(), json!(selector.margin));
        ablations.insert(label.to_owned(), Value::Object(entry));
        if primary.is_none() {
            primary = Some((selector, metrics));
        }
    }
    let Some((primary_selector, primary_metrics)) = primary else {
        return Err(crate::error::RoutingError::Value(
            "no benchmark variants".to_owned(),
        ));
    };
    let primary_detail = json!({
        "per_kind": &primary_metrics.per_kind,
        "top_confusions": &primary_metrics.top_confusions,
    });
    add_negative_controls(catalog, &dev, &test, &mut ablations)?;
    let mut out = Map::new();
    out.insert("integrity".to_owned(), integrity.as_dict());
    out.insert(
        "catalog".to_owned(),
        json!({
            "skills": catalog.entries.len(),
            "digest": catalog.digest(),
            "tokens": catalog.token_cost(),
        }),
    );
    out.insert("test_digest".to_owned(), Value::String(test.digest()));
    out.insert("ablations".to_owned(), Value::Object(ablations));
    out.insert("primary_detail".to_owned(), primary_detail);
    let skill = broaden_skill
        .filter(|name| !name.is_empty())
        .unwrap_or("github");
    if let Some(entry) = catalog.get(skill) {
        let section = broadening_section(catalog, dataset, &test, &primary_selector, entry, skill)?;
        for (key, value) in section {
            out.insert(key, value);
        }
    }
    Ok(Value::Object(out))
}

/// Adds the fixed negative-control ablations.
fn add_negative_controls(
    catalog: &SkillCatalog,
    dev: &RoutingDataset,
    test: &RoutingDataset,
    ablations: &mut Map<String, Value>,
) -> Result<()> {
    let router_view = LexicalSelector::default();
    ablations.insert(
        "router view, abstention disabled".to_owned(),
        head(&evaluate(test, catalog, &router_view)?),
    );
    let shuffled = shuffled_catalog(catalog, 0);
    let shuffled_selector = calibrate_lexical(dev, &shuffled, &["description"])?;
    ablations.insert(
        "NEG: descriptions shuffled across skills".to_owned(),
        head(&evaluate(test, &shuffled, &shuffled_selector)?),
    );
    let random = RandomSelector::new(0, 0.2);
    ablations.insert(
        "NEG: random selector (seed 0)".to_owned(),
        head(&evaluate(test, catalog, &random)?),
    );
    let hallucinating: fn(&str, &SkillCatalog) -> Decision = hallucinator;
    let hallucinated = evaluate(test, catalog, &hallucinating)?;
    let mut entry = match head(&hallucinated) {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    entry.insert(
        "legacy_207_rejection_rate".to_owned(),
        json!(legacy_207_rejection_rate(test)),
    );
    ablations.insert(
        "NEG: hallucinating selector".to_owned(),
        Value::Object(entry),
    );
    Ok(())
}

/// Builds the greedy-broadening and identity-candidate gate sections.
fn broadening_section(
    catalog: &SkillCatalog,
    dataset: &RoutingDataset,
    test: &RoutingDataset,
    primary: &LexicalSelector,
    entry: &crate::catalog::SkillEntry,
    skill: &str,
) -> Result<BTreeMap<String, Value>> {
    let broad_description = format!("{}{BROADEN_SUFFIX}", entry.description);
    let broad = catalog.with_descriptions(vec![(skill.to_owned(), broad_description)])?;
    let pin = test.digest();
    let options = GateOptions {
        pinned_digest: Some(pin.clone()),
        ..GateOptions::default()
    };
    let gate = regression_gate_with(dataset, catalog, &broad, primary, &options);
    let comparison = compare(test, catalog, &broad, primary)?;
    let mut out = BTreeMap::new();
    out.insert(
        "competitive_broadening".to_owned(),
        json!({
            "skill": skill,
            "gate": gate.as_dict(),
            "captured": comparison.captured,
            "victims": comparison.victims,
            "wins": comparison.wins,
            "losses": comparison.losses,
        }),
    );
    let identity = regression_gate_with(dataset, catalog, catalog, primary, &options);
    out.insert("identity_candidate_gate".to_owned(), identity.as_dict());
    Ok(out)
}
