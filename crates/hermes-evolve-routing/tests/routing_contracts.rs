//! Integration tests for the routing crate contracts.
//!
//! Covers format decoding and rendering, order planning and replay, selector
//! determinism, catalog loading and validation, dataset loading and integrity,
//! paired metrics and regression gates, and benchmark/shortlist helpers.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::float_cmp,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_routing::benchmark::{
    HEADLINE, head, legacy_207_rejection_rate, run_benchmark, shuffled_catalog,
};
use hermes_evolve_routing::catalog::{
    MAX_CATALOG_DEPTH, MAX_CATALOG_FILE_BYTES, SkillCatalog, SkillEntry, validate_candidate,
};
use hermes_evolve_routing::dataset::{
    IntegrityOptions, MAX_NEAR_DUP_COMPARISONS, MAX_NEAR_DUP_PAIRS, RoutingDataset, RoutingExample,
    check_integrity, check_integrity_options, check_integrity_with, examples_from_events,
    normalize,
};
use hermes_evolve_routing::evaluate::{
    DEFAULT_MARGINS, GateOptions, GatePolicy, calibrate_lexical, calibrate_lexical_with, compare,
    evaluate, is_correct, mcnemar_p, regression_gate, regression_gate_with, score, wilson,
};
use hermes_evolve_routing::formats::{
    ARMS, CUE, CompletionRecord, collect, decode, plan_requests, study_arms, summarize_trace,
};
use hermes_evolve_routing::order::{
    MAX_ORDER_FILE_BYTES, plan as order_plan, prompt_digest, read_rows, read_rows_from_path,
    replay, replay_with_prompt,
};
use hermes_evolve_routing::selectors::{
    Decision, FnSelector, LexicalSelector, MAX_PREDICTION_FILE_BYTES, PredictionsSelector,
    RandomSelector, Selector, parse_selection, selection_prompt, text_selector, tokenize,
};
use hermes_evolve_routing::shortlist::{
    body_fill, ceiling, fill_audit, frontier, pool, summarize, trace_model,
};
use serde_json::{Value, json};

/// Builds the three-skill reference catalog.
fn catalog() -> SkillCatalog {
    SkillCatalog::new(vec![
        SkillEntry::new("github", "Manage pull requests and issues on the forge.")
            .with_category("dev"),
        SkillEntry::new("debugging", "Find root cause of crashes and failing tests.")
            .with_category("dev"),
        SkillEntry::new("maps", "Driving routes, geocoding, nearby places.")
            .with_category("productivity"),
    ])
    .unwrap()
}

/// Builds one example with explicit kind and split.
fn example(
    id: &str,
    query: &str,
    expected: Option<&str>,
    split: &str,
    kind: &str,
    decoy: Option<&str>,
) -> RoutingExample {
    let mut value = RoutingExample::new(id, query, expected)
        .with_split(split)
        .with_kind(kind);
    if let Some(decoy) = decoy {
        value = value.with_decoy(decoy);
    }
    value
}

/// Builds the reference dataset used across tests.
fn dataset() -> RoutingDataset {
    RoutingDataset::new(vec![
        example(
            "a",
            "open pull requests list",
            Some("github"),
            "test",
            "positive",
            None,
        ),
        example(
            "b",
            "segfault crashes my app",
            Some("debugging"),
            "test",
            "positive",
            None,
        ),
        example(
            "c",
            "best routes to berlin by car",
            Some("maps"),
            "test",
            "positive",
            None,
        ),
        example("d", "tell me a joke", None, "test", "no_skill", None),
        example(
            "e",
            "review pull requests queue",
            Some("github"),
            "dev",
            "positive",
            None,
        ),
        example("f", "a poem about cats", None, "dev", "no_skill", None),
    ])
}

/// Builds a training split with one positive example per catalog skill.
fn training_dataset() -> RoutingDataset {
    RoutingDataset::new(vec![
        example(
            "train-github",
            "list open pull requests",
            Some("github"),
            "train",
            "positive",
            None,
        ),
        example(
            "train-debugging",
            "find the crash cause",
            Some("debugging"),
            "train",
            "positive",
            None,
        ),
        example(
            "train-maps",
            "find driving directions",
            Some("maps"),
            "train",
            "positive",
            None,
        ),
    ])
}

/// Inserts one field into a JSON object row.
fn set_field(row: &mut Value, key: &str, value: Value) {
    if let Some(object) = row.as_object_mut() {
        object.insert(key.to_owned(), value);
    }
}

/// Asserts two floats are close.
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "{actual} is not close to {expected}"
    );
}

/// Writes a skill document into `root/category/name/SKILL.md`.
fn write_skill(root: &Path, category: &str, name: &str, description: &str) -> PathBuf {
    let directory = root.join(category).join(name);
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("SKILL.md");
    let text = format!("---\nname: {name}\ndescription: {description}\n---\n# body\n");
    fs::write(&path, text).unwrap();
    path
}

#[test]
fn catalog_listing_digest_and_helpers() {
    let cat = catalog();
    assert_eq!(
        cat.listing(),
        "- github: Manage pull requests and issues on the forge.\n\
         - debugging: Find root cause of crashes and failing tests.\n\
         - maps: Driving routes, geocoding, nearby places."
    );
    assert_eq!(cat.token_cost(), 41);
    assert_eq!(cat.digest(), "ae6e492b808c6a09");
    assert_eq!(cat.names().len(), 3);
    assert!(cat.get("maps").is_some());
    assert!(cat.get("absent").is_none());
    assert_eq!(cat.family_of("maps"), "productivity");
    assert_eq!(cat.family_of("absent"), "");
    let families = cat.families();
    assert_eq!(
        families.get("dev"),
        Some(&vec!["github".to_owned(), "debugging".to_owned()])
    );
    assert_eq!(families.get("productivity"), Some(&vec!["maps".to_owned()]));
    let restricted = cat.restrict(["maps", "github"]);
    assert_eq!(
        restricted
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        vec!["github", "maps"]
    );
    let updated = cat
        .with_descriptions([("maps", "Short directions.")])
        .unwrap();
    assert_eq!(
        updated.get("maps").unwrap().description,
        "Short directions."
    );
    assert_eq!(
        cat.get("maps").unwrap().description,
        "Driving routes, geocoding, nearby places."
    );
    let error = cat.with_descriptions([("ghost", "x")]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("candidate describes skills not in catalog: ['ghost']")
    );
}

#[test]
fn catalog_name_validation_rejects_empty_and_duplicates() {
    let empty = SkillCatalog::new(vec![SkillEntry::new("", "x")]).unwrap_err();
    assert_eq!(empty.to_string(), "invalid or duplicate skill name: ''");
    let duplicate = SkillCatalog::new(vec![
        SkillEntry::new("dup", "a"),
        SkillEntry::new("dup", "b"),
    ])
    .unwrap_err();
    assert_eq!(
        duplicate.to_string(),
        "invalid or duplicate skill name: 'dup'"
    );
}

#[test]
fn catalog_validation_contract() {
    let baseline = catalog();
    assert!(validate_candidate(&baseline, &baseline, 500).is_empty());
    let reordered = SkillCatalog::new(vec![
        baseline.entries[1].clone(),
        baseline.entries[0].clone(),
        baseline.entries[2].clone(),
    ])
    .unwrap();
    let problems = validate_candidate(&baseline, &reordered, 500);
    assert!(
        problems.contains(&"candidate must keep the exact skill name set and order".to_owned())
    );

    let mut entries = baseline.entries.clone();
    entries[0].body = "changed".to_owned();
    let body_changed = SkillCatalog::new(entries).unwrap();
    let problems = validate_candidate(&baseline, &body_changed, 500);
    assert!(problems.contains(&"candidate may change descriptions only".to_owned()));

    let mut entries = baseline.entries.clone();
    entries[0].category = "other".to_owned();
    let category_changed = SkillCatalog::new(entries).unwrap();
    assert!(
        validate_candidate(&baseline, &category_changed, 500)
            .contains(&"candidate may change descriptions only".to_owned())
    );

    let long = baseline
        .with_descriptions([("maps", "x".repeat(501))])
        .unwrap();
    let problems = validate_candidate(&baseline, &long, 500);
    assert_eq!(
        problems,
        vec!["maps: description 501 chars > 500".to_owned()]
    );
    let blank = baseline.with_descriptions([("maps", "   ")]).unwrap();
    let problems = validate_candidate(&baseline, &blank, 500);
    assert_eq!(problems, vec!["maps: empty description".to_owned()]);
}

#[test]
fn catalog_loads_documents_from_directory() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("skills");
    write_skill(
        &root,
        "dev",
        "github",
        "Manage pull requests and issues on the forge.",
    );
    write_skill(
        &root,
        "dev",
        "debugging",
        "Find root cause of crashes and failing tests.",
    );
    write_skill(
        &root,
        "productivity",
        "maps",
        "Driving routes, geocoding, nearby places.",
    );
    let broken = root.join("broken");
    fs::create_dir_all(&broken).unwrap();
    fs::write(broken.join("SKILL.md"), "no frontmatter").unwrap();
    let anchored = root.join("dev").join("anchored");
    fs::create_dir_all(&anchored).unwrap();
    fs::write(
        anchored.join("SKILL.md"),
        "---\nname: &anchor ghost\ndescription: *anchor\n---\nbody\n",
    )
    .unwrap();
    let merged = root.join("dev").join("merged");
    fs::create_dir_all(&merged).unwrap();
    fs::write(
        merged.join("SKILL.md"),
        "---\nname: merged\ndescription: value\n<<: {name: other}\n---\nbody\n",
    )
    .unwrap();

    let loaded = SkillCatalog::from_skills_dir(&root).unwrap();
    assert_eq!(
        loaded
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        vec!["debugging", "github", "maps"]
    );
    let github = loaded.get("github").unwrap();
    assert_eq!(github.category, "dev");
    assert_eq!(github.path, "dev/github/SKILL.md");
    assert_eq!(github.body, "# body");
    let families = loaded.families();
    assert_eq!(
        families,
        BTreeMap::from([
            (
                "dev".to_owned(),
                vec!["debugging".to_owned(), "github".to_owned()]
            ),
            ("productivity".to_owned(), vec!["maps".to_owned()]),
        ])
    );
    let missing = SkillCatalog::from_skills_dir(&temp.path().join("absent")).unwrap();
    assert!(missing.entries.is_empty());
}

#[test]
fn catalog_rejects_anchors_hidden_by_block_scalars() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("skills");
    // The quote inside the literal block scalar once desynchronized the
    // hand-rolled scanner, hiding the anchor and alias on later lines.
    let anchored = root.join("dev").join("anchored");
    fs::create_dir_all(&anchored).unwrap();
    fs::write(
        anchored.join("SKILL.md"),
        "---\nname: ghost\ndescription: |\n  keeps \" quotes loose\nextra: &anchor [1, 2]\nother: *anchor\n---\nbody\n",
    )
    .unwrap();
    // A folded block scalar hides a merge key the same way, and the alias
    // expands a nested map under it.
    let merged = root.join("dev").join("merged");
    fs::create_dir_all(&merged).unwrap();
    fs::write(
        merged.join("SKILL.md"),
        "---\nname: merged\ndescription: >\n  folded \" text\nbase: &base\n  a: 1\nmerged:\n  <<: *base\n---\nbody\n",
    )
    .unwrap();
    // A clean document with the same block-scalar shapes still loads.
    let clean = root.join("dev").join("clean");
    fs::create_dir_all(&clean).unwrap();
    fs::write(
        clean.join("SKILL.md"),
        "---\nname: clean\ndescription: |\n  keeps \" quotes loose\n---\nbody\n",
    )
    .unwrap();

    let loaded = SkillCatalog::from_skills_dir(&root).unwrap();
    let names: Vec<&str> = loaded
        .entries
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(names, vec!["clean"]);
    let entry = loaded.get("clean").unwrap();
    assert_eq!(entry.description, "keeps \" quotes loose");
}

#[test]
fn catalog_refuses_symlinks_and_duplicate_names() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("dups");
    write_skill(&root, "one", "first", "alpha");
    let second = root.join("two").join("second");
    fs::create_dir_all(&second).unwrap();
    fs::write(
        second.join("SKILL.md"),
        "---\nname: first\ndescription: beta\n---\n",
    )
    .unwrap();
    let error = SkillCatalog::from_skills_dir(&root).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid or duplicate skill name: 'first'")
    );

    #[cfg(unix)]
    {
        let link_root = temp.path().join("links");
        let target_dir = link_root.join("dev").join("linked");
        fs::create_dir_all(&target_dir).unwrap();
        let target = temp.path().join("real.md");
        fs::write(
            &target,
            "---\nname: linked\ndescription: present\n---\nbody\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(target, target_dir.join("SKILL.md")).unwrap();
        let error = SkillCatalog::from_skills_dir(&link_root).unwrap_err();
        assert!(error.to_string().contains("refusing symlink"));
    }
}

#[test]
fn selector_parser_distinguishes_abstention_and_unknown() {
    let cat = catalog();
    assert_eq!(parse_selection("NONE", &cat), Decision::abstain());
    assert_eq!(
        parse_selection("`github`", &cat).selected.as_deref(),
        Some("github")
    );
    assert_eq!(
        parse_selection("/maps", &cat).selected.as_deref(),
        Some("maps")
    );
    assert_eq!(
        parse_selection("GitHub", &cat).selected.as_deref(),
        Some("github")
    );
    for raw in ["", "/", "/ ", "gitlab", "github, maps"] {
        let decision = parse_selection(raw, &cat);
        assert!(decision.unknown.is_some(), "{raw}");
        assert!(!decision.abstained);
        assert!(decision.selected.is_none());
    }
    assert_eq!(Decision::abstain().outcome_label(), "NONE");
    assert_eq!(Decision::rejection("oops").outcome_label(), "UNKNOWN");
    assert_eq!(Decision::select("maps").outcome_label(), "maps");
    assert_eq!(
        tokenize("Open pull requests issues crashing"),
        vec![
            "open".to_owned(),
            "pull".to_owned(),
            "request".to_owned(),
            "issu".to_owned(),
            "crash".to_owned(),
        ]
    );
}

#[test]
fn lexical_selector_ranks_and_updates_deterministically() {
    let cat = catalog();
    let selector = LexicalSelector::default();
    let ranked = selector.scores("open pull requests list", &cat);
    assert_eq!(ranked[0].0, "github");
    assert_close(ranked[0].1, 2.0048245856181004);
    assert_eq!(ranked[1].1, 0.0);
    assert_eq!(selector.scores("open pull requests list", &cat), ranked);

    let decision = selector.select("open pull requests list", &cat);
    assert_eq!(decision.selected.as_deref(), Some("github"));
    assert_eq!(
        decision.scores,
        vec![
            ("github".to_owned(), 2.0048),
            ("debugging".to_owned(), 0.0),
            ("maps".to_owned(), 0.0),
        ]
    );
    let abstained = selector.select("tell me a joke", &cat);
    assert!(abstained.abstained);
    assert!(abstained.selected.is_none());

    let thresholded = LexicalSelector::default().with_threshold(1e9);
    assert!(
        thresholded
            .select("open pull requests list", &cat)
            .abstained
    );

    let changed = cat.with_descriptions([("zed", "unused")]).unwrap_err();
    assert!(changed.to_string().contains("zed"));

    let sparse = SkillCatalog::new(vec![
        SkillEntry::new("zed", "map map"),
        SkillEntry::new("abc", ""),
    ])
    .unwrap();
    let router = LexicalSelector::default();
    let score = router.scores("map", &sparse)[0].1;
    assert_eq!(
        router.scores("map map", &sparse),
        vec![("zed".to_owned(), 2.0 * score), ("abc".to_owned(), 0.0)]
    );
    let renamed = sparse
        .with_descriptions([("zed", ""), ("abc", "map")])
        .unwrap();
    assert_eq!(
        router.select("map", &renamed).selected.as_deref(),
        Some("abc")
    );
    assert_eq!(
        router.select("map", &sparse).selected.as_deref(),
        Some("zed")
    );
}

#[test]
fn random_and_prediction_selectors_are_deterministic() {
    let cat = catalog();
    let random = RandomSelector::new(0, 0.2);
    let outcomes: Vec<Option<String>> = (0..5)
        .map(|_| random.select("ignored", &cat).selected)
        .collect();
    assert_eq!(
        outcomes,
        vec![
            Some("github".to_owned()),
            None,
            Some("github".to_owned()),
            Some("github".to_owned()),
            Some("github".to_owned()),
        ]
    );
    assert_eq!(
        random.select("ignored", &cat).selected.as_deref(),
        Some("debugging")
    );

    let predictions = PredictionsSelector::new([
        ("open pull requests list", "github"),
        ("tell me a joke", "NONE"),
    ]);
    let metrics = evaluate(&dataset().split("test"), &cat, &predictions).unwrap();
    assert_eq!(metrics.unknown_rate, 0.5);
    assert_eq!(metrics.abstention_recall, 1.0);

    let prompts = std::cell::RefCell::new(Vec::new());
    let selector = text_selector(|prompt: &str| {
        prompts.borrow_mut().push(prompt.to_owned());
        if prompt.contains("berlin") {
            "maps".to_owned()
        } else {
            "none".to_owned()
        }
    });
    assert_eq!(
        selector
            .select("best routes to berlin by car", &cat)
            .selected
            .as_deref(),
        Some("maps")
    );
    assert!(prompts.borrow()[0].contains("Skills:"));
    assert!(selection_prompt("q", &cat).contains("- github:"));
}

#[test]
fn prediction_replay_keeps_repeated_queries_separate_by_id() {
    let temp = tempfile::tempdir().unwrap();
    let cat = catalog();
    let query = "tell me a joke";
    let ds = RoutingDataset::new(vec![
        example("a", query, None, "test", "no_skill", None),
        example("b", query, None, "test", "no_skill", None),
    ]);
    let path = temp.path().join("pred.jsonl");
    fs::write(&path, "{\"id\":\"a\",\"output\":\"NONE\"}\n").unwrap();
    let selector = PredictionsSelector::load(&path, &ds.examples).unwrap();
    let metrics = evaluate(&ds, &cat, &selector).unwrap();
    assert_eq!(metrics.accuracy, 0.5);
    assert_eq!(metrics.unknown_rate, 0.5);
    assert!(selector.select(query, &cat).unknown.is_some());

    fs::write(
        &path,
        "{\"id\":\"b\",\"output\":\"maps\"}\n{\"id\":\"a\",\"output\":\"NONE\"}\n",
    )
    .unwrap();
    let selector = PredictionsSelector::load(&path, &ds.examples).unwrap();
    assert_eq!(
        evaluate(
            &RoutingDataset::new(ds.examples[..1].to_vec()),
            &cat,
            &selector
        )
        .unwrap()
        .accuracy,
        1.0
    );
    assert_eq!(
        evaluate(
            &RoutingDataset::new(ds.examples[1..].to_vec()),
            &cat,
            &selector
        )
        .unwrap()
        .accuracy,
        0.0
    );

    fs::write(&path, json!({"query": query, "output": "NONE"}).to_string()).unwrap();
    let error = PredictionsSelector::load(&path, &ds.examples).unwrap_err();
    assert!(error.to_string().contains("ambiguous"));
    let loaded = PredictionsSelector::load_queries(&path).unwrap();
    let error = evaluate(&ds, &cat, &loaded).unwrap_err();
    assert!(error.to_string().contains("ambiguous"));

    let row = json!({"query": dataset().examples[0].query, "output": "github"}).to_string();
    fs::write(&path, &row).unwrap();
    let selector = PredictionsSelector::load(&path, &[]).unwrap();
    assert_eq!(
        evaluate(&dataset().split("test"), &cat, &selector)
            .unwrap()
            .accuracy,
        0.25
    );
    let by_id = "{\"id\":\"a\",\"output\":\"github\"}";
    for invalid in [
        format!("{by_id}\n{by_id}"),
        format!("{row}\n{by_id}"),
        format!("{by_id}\n{row}"),
        "{\"id\":\"a\",\"query\":\"wrong\",\"output\":\"github\"}".to_owned(),
    ] {
        fs::write(&path, invalid).unwrap();
        assert!(PredictionsSelector::load(&path, &dataset().examples).is_err());
    }
}

#[test]
fn format_decode_handles_all_arms() {
    let cat = catalog();
    assert_eq!(
        decode("index", "1", &cat).selected.as_deref(),
        Some("github")
    );
    assert!(decode("index", "0", &cat).abstained);
    assert!(decode("enum", "\"NONE\"", &cat).abstained);
    assert_eq!(
        decode("quoted", "\"github\"", &cat).selected.as_deref(),
        Some("github")
    );
    assert_eq!(
        decode("guided", "\"maps\"", &cat).selected.as_deref(),
        Some("maps")
    );
    assert_eq!(
        decode("name", "`GitHub`", &cat).selected.as_deref(),
        Some("github")
    );
    assert!(decode("cue", "none", &cat).abstained);
    for (arm, raw) in [
        ("index", "-1"),
        ("index", "4"),
        ("index", "NONE"),
        ("enum", "null"),
        ("enum", "\"none\""),
        ("enum", "NONE"),
    ] {
        assert!(decode(arm, raw, &cat).unknown.is_some(), "{arm} {raw}");
    }
}

#[test]
fn format_plans_prompts_choices_and_trace_report() {
    let cat = catalog();
    let ds = dataset();
    let train = training_dataset();
    assert_eq!(ARMS.len(), 4);
    assert_eq!(
        study_arms("format").unwrap(),
        ["name", "index", "enum"].as_slice()
    );
    assert!(study_arms("unknown").is_none());
    assert!(CUE.starts_with("Match the intent"));

    let planned = plan_requests(&cat, &ds, &train, &["index", "cue", "enum", "quoted"]).unwrap();
    assert_eq!(planned.len(), 4 * ds.examples.len());
    assert_eq!(planned[0].arm, "index");
    assert!(
        planned[0]
            .prompt
            .contains("1: github: Manage pull requests")
    );
    assert!(planned[0].choices.is_none());
    assert!(planned[ds.examples.len()].prompt.starts_with(CUE));
    assert!(
        planned[ds.examples.len()]
            .prompt
            .contains("Reply with the exact skill name only.")
    );
    assert_eq!(
        planned[2 * ds.examples.len()].choices.as_ref().unwrap()[0],
        "NONE"
    );
    assert!(
        planned[3 * ds.examples.len()]
            .prompt
            .contains("Reply with a JSON string")
    );

    let rows: Vec<Value> = ds
        .split("test")
        .examples
        .iter()
        .flat_map(|item| {
            ["name", "index"].into_iter().map(|arm| {
                let output = match arm {
                    "name" => item.expected.clone().unwrap_or_else(|| "NONE".to_owned()),
                    _ => item.expected.as_ref().map_or_else(
                        || "0".to_owned(),
                        |expected| match expected.as_str() {
                            "github" => "1".to_owned(),
                            "debugging" => "2".to_owned(),
                            _ => "3".to_owned(),
                        },
                    ),
                };
                json!({
                    "id": item.id,
                    "arm": arm,
                    "output": output,
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "prefill_ns": 100,
                    "seconds": 0.1,
                })
            })
        })
        .collect();
    let report = summarize_trace(&["name", "index"], &cat, &ds.split("test"), &rows).unwrap();
    assert_eq!(report["name"]["correct"].as_u64(), Some(4));
    assert_eq!(report["index"]["correct"].as_u64(), Some(4));
    assert_eq!(report["name"]["wins"].as_u64(), Some(0));
    assert_eq!(report["name"]["losses"].as_u64(), Some(0));
    assert_eq!(report["name"]["p"].as_f64(), Some(1.0));
    assert_eq!(report["name"]["input_tokens"].as_u64(), Some(40));
    assert_eq!(report["name"]["output_tokens"].as_u64(), Some(8));
    assert_eq!(report["index"]["input_tokens"].as_u64(), Some(40));
    assert_eq!(report["index"]["output_tokens"].as_u64(), Some(8));
    assert!(report["name"]["model"].is_null());
}

#[test]
fn order_plan_matches_seeded_shuffle() {
    let cat = SkillCatalog::new(vec![
        SkillEntry::new("one", "first"),
        SkillEntry::new("two", "second"),
    ])
    .unwrap();
    let ds = RoutingDataset::new(vec![
        RoutingExample::new("a", "q", Some("one")),
        RoutingExample::new("b", "z", None).with_kind("no_skill"),
    ]);
    let planned = order_plan(&ds, &cat).unwrap();
    assert_eq!(planned.len(), 8);
    let expected_order = [
        ("a", "original0"),
        ("a", "reverse0"),
        ("b", "reverse0"),
        ("b", "original0"),
        ("a", "reverse1"),
        ("a", "original1"),
        ("b", "original1"),
        ("b", "reverse1"),
    ];
    for ((example, arm, _), (expected_id, expected_arm)) in planned.iter().zip(expected_order) {
        assert_eq!(example.id, expected_id);
        assert_eq!(arm, expected_arm);
    }
    let reverse_digest = planned[1].2.digest();
    assert_ne!(reverse_digest, cat.digest());
    assert_eq!(planned[0].2.digest(), cat.digest());

    let rows: Vec<Value> = planned
        .iter()
        .map(|(example, arm, pool)| {
            let output = if example.id == "b" {
                "NONE".to_owned()
            } else {
                pool.entries[0].name.clone()
            };
            json!({
                "id": example.id,
                "arm": arm,
                "output": output,
                "catalog": pool.digest(),
                "dataset": ds.digest(),
            })
        })
        .collect();
    let report = replay(&ds, &cat, &rows).unwrap();
    assert!(report.model.is_none());
    assert_eq!(report.model, None);
    assert!(!report.prompt_verified);
    assert_eq!(report.requests, 2);
    assert_eq!(report.stable_order_flips, 1);
    assert_eq!(report.repeat_disagreements, 0);
    assert_eq!(report.reverse_wins_stable, 0);
    assert_eq!(report.reverse_losses_stable, 1);
    assert_eq!(report.flip_ids, vec!["a".to_owned()]);
    assert!(report.noisy_ids.is_empty());
    assert_eq!(report["stable_order_flips"].as_u64(), Some(1));
    assert_eq!(report.correct.get("original0"), Some(&2));
    assert_eq!(report.correct.get("reverse0"), Some(&1));

    for bad in [
        rows[..rows.len() - 1].to_vec(),
        {
            let mut extra = rows.clone();
            extra.push(rows[0].clone());
            extra
        },
        {
            let mut wrong = rows.clone();
            set_field(&mut wrong[0], "catalog", json!("wrong"));
            wrong
        },
    ] {
        assert!(replay(&ds, &cat, &bad).is_err());
    }
    let empty = RoutingDataset::new(Vec::new());
    assert!(
        order_plan(&empty, &cat)
            .unwrap_err()
            .to_string()
            .contains("need nonempty unique request IDs")
    );
    let duplicate = RoutingDataset::new(vec![
        RoutingExample::new("a", "q", Some("one")),
        RoutingExample::new("a", "z", None),
    ]);
    assert!(order_plan(&duplicate, &cat).is_err());
}

#[test]
fn order_replay_binds_prompt_digest_and_rejects_duplicate_fields() {
    let cat = SkillCatalog::new(vec![
        SkillEntry::new("one", "first"),
        SkillEntry::new("two", "second"),
    ])
    .unwrap();
    let ds = RoutingDataset::new(vec![RoutingExample::new("a", "choose café", Some("one"))]);
    let planned = order_plan(&ds, &cat).unwrap();
    let rows: Vec<Value> = planned
        .iter()
        .map(|(example, arm, pool)| {
            let prompt = selection_prompt(&example.query, pool);
            json!({
                "id": example.id,
                "arm": arm,
                "output": "one",
                "catalog": pool.digest(),
                "dataset": ds.digest(),
                "prompt_sha": prompt_digest(&prompt),
            })
        })
        .collect();
    assert!(replay(&ds, &cat, &rows).unwrap().prompt_verified);
    let verified = replay_with_prompt(&ds, &cat, &rows, true).unwrap();
    assert!(verified.prompt_verified);
    let legacy: Vec<Value> = rows
        .iter()
        .map(|row| {
            let mut object = row.as_object().unwrap().clone();
            object.remove("prompt_sha");
            Value::Object(object)
        })
        .collect();
    assert!(!replay(&ds, &cat, &legacy).unwrap().prompt_verified);
    assert!(replay_with_prompt(&ds, &cat, &legacy, true).is_err());
    let mixed = {
        let mut values = legacy.clone();
        values[0] = rows[0].clone();
        values
    };
    assert!(replay(&ds, &cat, &mixed).is_err());
    let wrong = {
        let mut values = rows.clone();
        let other = rows[1]["prompt_sha"].clone();
        set_field(&mut values[0], "prompt_sha", other);
        values
    };
    assert!(
        replay(&ds, &cat, &wrong)
            .unwrap_err()
            .to_string()
            .contains("prompt")
    );
    let null_prompt = {
        let mut values = rows.clone();
        set_field(&mut values[0], "prompt_sha", Value::Null);
        values
    };
    assert!(
        replay(&ds, &cat, &null_prompt)
            .unwrap_err()
            .to_string()
            .contains("prompt")
    );
    let error = read_rows(["{\"prompt_sha\": \"wrong\", \"prompt_sha\": \"right\"}"]).unwrap_err();
    assert!(error.to_string().contains("duplicate"));
    let nested = read_rows(["{\"a\": {\"k\": 1, \"k\": 2}}"]).unwrap_err();
    assert!(nested.to_string().contains("duplicate"));
}

#[test]
fn dataset_loads_saves_and_hashes() {
    let ds = dataset();
    assert_eq!(
        ds.digest(),
        "e08753e981254d6efe4376ced06a1a1cea677d0b026189535d5881933f2baf10"
    );
    assert_eq!(
        ds.split("test").digest(),
        "e2cbf14cc7956d50f0c423f6159092168d3d41148e1d38b6ee2006867566335a"
    );
    assert_eq!(ds.split("dev").examples.len(), 2);
    assert_eq!(
        normalize("Open Pull-requests list!"),
        "open pull requests list"
    );
    assert_eq!(
        RoutingExample::from_dict(&json!({"id": 1, "query": "q"}))
            .unwrap()
            .id,
        "1"
    );

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("nested").join("routing.jsonl");
    ds.save(&path).unwrap();
    let saved = fs::read_to_string(&path).unwrap();
    assert_eq!(
        saved.lines().next(),
        Some(
            r#"{"id": "a", "query": "open pull requests list", "expected": "github", "split": "test", "kind": "positive", "decoy": null, "source": "golden", "notes": ""}"#
        )
    );
    let loaded = RoutingDataset::load(&path).unwrap();
    assert_eq!(loaded, ds);
    assert_eq!(loaded.digest(), ds.digest());

    let bad = temp.path().join("bad.jsonl");
    fs::write(
        &bad,
        "{\"id\":\"a\",\"query\":\"first\",\"expected\":null,\"kind\":\"no_skill\"}\n\nnot json\n",
    )
    .unwrap();
    let error = RoutingDataset::load(&bad).unwrap_err().to_string();
    assert!(error.contains(&format!("{}:3: bad routing example:", bad.display())));
    fs::write(&bad, "{\"query\":\"q\"}\n").unwrap();
    let error = RoutingDataset::load(&bad).unwrap_err().to_string();
    assert!(error.contains("bad routing example"));
    assert!(error.contains("id"));

    let oversized = temp.path().join("huge.jsonl");
    let line = format!("{{\"id\":\"a\",\"query\":\"{}\"}}", "x".repeat(1_048_600));
    fs::write(&oversized, line).unwrap();
    let error = RoutingDataset::load(&oversized).unwrap_err().to_string();
    assert!(error.contains("line exceeds size limit"));
}

#[test]
fn dataset_integrity_reports_labels_leaks_and_coverage() {
    let cat = catalog();
    let ds = dataset();
    let report = check_integrity(&ds, Some(&cat));
    assert!(report.ok());
    assert!(report.errors.is_empty());
    assert!(report.warnings.is_empty());
    assert_eq!(report.counts["examples"].as_u64(), Some(6));
    assert_eq!(report.counts["split_test"].as_u64(), Some(4));
    assert_eq!(report.counts["split_dev"].as_u64(), Some(2));
    assert_eq!(report.counts["kind_hard_negative"].as_u64(), Some(0));
    assert_eq!(report.counts["test_skill_coverage"].as_str(), Some("3/3"));
    assert_close(
        report.counts["mean_description_overlap"].as_f64().unwrap(),
        0.3833,
    );
    assert_eq!(report.as_dict()["ok"], json!(true));

    let bad = RoutingDataset::new(vec![
        example(
            "x",
            "open pull requests list",
            Some("github"),
            "train",
            "positive",
            None,
        ),
        example(
            "y",
            "Open pull-requests list!",
            Some("github"),
            "test",
            "positive",
            None,
        ),
        example(
            "x",
            "foo bar baz",
            Some("nonexistent"),
            "test",
            "positive",
            None,
        ),
        example("z", "hello", Some("github"), "test", "no_skill", None),
        example(
            "w",
            "use github now",
            Some("github"),
            "test",
            "positive",
            None,
        ),
        example("h", "route me", Some("maps"), "test", "hard_negative", None),
    ]);
    let report = check_integrity(&bad, Some(&cat));
    let text = report.errors.join("\n");
    for needle in [
        "duplicate id x",
        "identical query",
        "not in catalog",
        "no_skill example must",
        "names skill 'github'",
        "hard_negative needs a decoy",
    ] {
        assert!(text.contains(needle), "{needle}");
    }
    assert_close(
        report.counts["mean_description_overlap"].as_f64().unwrap(),
        0.3333,
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("1 skills have no test positive: debugging"))
    );

    let unblinded = check_integrity_options(
        &bad,
        Some(&cat),
        &IntegrityOptions {
            near_dup_jaccard: 0.8,
            blind: false,
        },
    );
    assert!(
        unblinded
            .warnings
            .iter()
            .any(|warning| warning.contains("unblinded"))
    );
    let no_catalog = check_integrity(&ds, None);
    assert!(no_catalog.ok());
    assert!(!no_catalog.counts.contains_key("mean_description_overlap"));
    let strict = check_integrity_with(&ds, Some(&cat), 0.8, true);
    assert!(strict.ok());
}

#[test]
fn dataset_integrity_detects_near_duplicates_across_splits() {
    let near = RoutingDataset::new(vec![
        example(
            "a",
            "list all my open pull requests today please",
            None,
            "train",
            "no_skill",
            None,
        ),
        example(
            "b",
            "list all my open pull requests today",
            None,
            "test",
            "no_skill",
            None,
        ),
    ]);
    assert!(
        check_integrity(&near, None)
            .errors
            .iter()
            .any(|error| error.contains("near-duplicate across splits"))
    );
}

#[test]
fn events_become_reviewable_examples() {
    let events = vec![
        json!({"query": "q1", "manual_command": "/github extra"}),
        json!({"query": "q2", "manual_command": "/"}),
        json!({"query": "q3", "should_load_skill": false}),
        json!({"query": "q4", "loaded_skill": "github"}),
    ];
    let out = examples_from_events(&events);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].id, "sessiondb-0");
    assert_eq!(out[0].query, "q1");
    assert_eq!(out[0].expected.as_deref(), Some("github"));
    assert_eq!(out[0].kind, "positive");
    assert_eq!(out[0].split, "train");
    assert_eq!(out[1].id, "sessiondb-2");
    assert_eq!(out[1].expected, None);
    assert_eq!(out[1].kind, "no_skill");
    assert!(out[1].notes.contains("no-skill"));
}

#[test]
fn metrics_and_wilson_match_reference_values() {
    let cat = catalog();
    let ds = dataset();
    let selector = LexicalSelector::default();
    let test = ds.split("test");
    let metrics = evaluate(&test, &cat, &selector).unwrap();
    assert_eq!(metrics.n, 4);
    assert_eq!(metrics.accuracy, 1.0);
    assert_eq!(metrics.accuracy_ci95, (0.5101, 1.0));
    assert_eq!(metrics.positive_accuracy, 1.0);
    assert_eq!(metrics.abstention_recall, 1.0);
    assert_eq!(metrics.abstention_precision, 1.0);
    assert_eq!(metrics.false_load_rate, 0.0);
    assert_eq!(metrics.missed_rate, 0.0);
    assert_eq!(metrics.decoy_capture_rate, 0.0);
    assert_eq!(metrics.family_confusion_rate, 0.0);
    assert_eq!(metrics.unknown_rate, 0.0);
    assert_eq!(metrics.catalog_tokens, 41);
    assert_eq!(metrics.skill_hits.get("github"), Some(&1));
    assert_eq!(metrics.abstention_hits, 1);
    assert_eq!(metrics.false_loads, 0);
    assert_eq!(metrics.unknowns, 0);
    assert!(metrics.top_confusions.is_empty());
    assert_eq!(metrics.per_kind["positive"].n, 3);
    assert_eq!(metrics.per_kind["positive"].accuracy, 1.0);
    assert_eq!(metrics.as_dict()["accuracy"].as_f64(), Some(1.0));

    let hallucinating =
        FnSelector::new(|_query: &str, _catalog: &SkillCatalog| Decision::rejection("made-up"));
    let bad = evaluate(&test, &cat, &hallucinating).unwrap();
    assert_eq!(bad.abstention_recall, 0.0);
    assert_eq!(bad.accuracy, 0.0);
    assert_eq!(bad.unknown_rate, 1.0);

    let thresholded = LexicalSelector::default().with_threshold(1e9);
    let missed = evaluate(&test, &cat, &thresholded).unwrap();
    assert_eq!(missed.missed_rate, 1.0);
    assert_eq!(missed.abstention_recall, 1.0);
    assert_eq!(missed.positive_accuracy, 0.0);

    assert_eq!(wilson(4, 4), (0.5101, 1.0));
    assert_eq!(wilson(0, 0), (0.0, 0.0));
    assert_eq!(mcnemar_p(0, 0), 1.0);
    assert_eq!(mcnemar_p(3, 3), 1.0);
    assert!(mcnemar_p(10, 0) < 0.01);
    assert_eq!(mcnemar_p(0, 28), 2f64.powi(-27));
    assert!(hermes_evolve_routing::evaluate::mcnemar_p_checked(10_001, 0).is_err());
    assert_eq!(
        score(&test, &cat, &run_with_default(&test, &cat))
            .unwrap()
            .accuracy,
        1.0
    );
}

/// Runs the default lexical selector over a dataset.
fn run_with_default(dataset: &RoutingDataset, catalog: &SkillCatalog) -> Vec<Decision> {
    let selector = LexicalSelector::default();
    hermes_evolve_routing::evaluate::run(dataset, catalog, &selector).unwrap()
}

#[test]
fn calibration_uses_only_dev_and_can_reject_strongest_match() {
    let cat = catalog();
    let ds = dataset();
    let selector = calibrate_lexical(&ds.split("dev"), &cat, &["name", "description"]).unwrap();
    assert_eq!(
        selector.fields,
        vec!["name".to_owned(), "description".to_owned()]
    );
    assert_eq!(selector.threshold, 0.0);
    assert_eq!(selector.margin, 0.0);
    assert!(
        calibrate_lexical(&ds, &cat, &["name"])
            .unwrap_err()
            .to_string()
            .contains("dev")
    );
    assert_eq!(DEFAULT_MARGINS.len(), 5);

    let tiny = SkillCatalog::new(vec![
        SkillEntry::new("alpha", ""),
        SkillEntry::new("beta", ""),
    ])
    .unwrap();
    let dev = RoutingDataset::new(vec![example("n", "alpha", None, "dev", "no_skill", None)]);
    let grid = [0.0_f64, 1.0];
    for thresholds in [None, Some(grid.as_slice())] {
        let calibrated =
            calibrate_lexical_with(&dev, &tiny, &["name"], thresholds, &[0.0]).unwrap();
        assert_eq!(calibrated.fields, vec!["name".to_owned()]);
        let top = calibrated.scores("alpha", &tiny)[0].1;
        assert!(calibrated.threshold > top);
        assert!(calibrated.select("alpha", &tiny).abstained);
    }
    assert!(
        calibrate_lexical_with(&dev, &tiny, &["name"], Some(&[]), &[0.0])
            .unwrap_err()
            .to_string()
            .contains("nonempty and finite")
    );
    assert!(
        calibrate_lexical_with(&dev, &tiny, &["name"], Some(&[f64::NAN]), &[0.0])
            .unwrap_err()
            .to_string()
            .contains("nonempty and finite")
    );
}

#[test]
fn paired_compare_detects_capture_victims_and_deltas() {
    let cat = catalog();
    let ds = dataset();
    let selector = LexicalSelector::default();
    let greedy = cat
        .with_descriptions([(
            "maps",
            format!(
                "{} pull requests crashes segfault root cause",
                cat.get("maps").unwrap().description
            ),
        )])
        .unwrap();
    let comparison = compare(&ds.split("test"), &cat, &greedy, &selector).unwrap();
    assert_eq!(comparison.changed_skills, vec!["maps".to_owned()]);
    assert!(comparison.wins.is_empty());
    assert_eq!(comparison.losses, vec!["b".to_owned()]);
    assert_eq!(comparison.mcnemar_p, 1.0);
    assert_eq!(comparison.captured.get("maps"), Some(&vec!["b".to_owned()]));
    assert_eq!(
        comparison.victims.get("debugging"),
        Some(&vec!["b".to_owned()])
    );
    assert_eq!(comparison.skill_deltas.get("debugging"), Some(&-1.0));
    assert_eq!(comparison.candidate.accuracy, 0.75);
    assert_eq!(comparison.candidate.accuracy_ci95, (0.3006, 0.9544));
    assert_eq!(comparison.candidate.catalog_tokens, 52);
    assert_eq!(
        comparison.candidate.top_confusions,
        vec![("debugging".to_owned(), "maps".to_owned(), 1)]
    );
    assert_eq!(comparison.as_dict()["losses"], json!(["b"]));
    let _ = is_correct(
        &ds.examples[0],
        &selector.select(&ds.examples[0].query, &cat),
    );
}

#[test]
fn regression_gate_accepts_identity_and_rejects_greedy_edits() {
    let cat = catalog();
    let ds = dataset();
    let selector = LexicalSelector::default();
    let greedy = cat
        .with_descriptions([(
            "maps",
            format!(
                "{} pull requests crashes segfault root cause",
                cat.get("maps").unwrap().description
            ),
        )])
        .unwrap();
    let pin = ds.split("test").digest();
    let identity_options = GateOptions {
        pinned_digest: Some(pin.clone()),
        ..GateOptions::default()
    };
    let identity = regression_gate_with(&ds, &cat, &cat, &selector, &identity_options);
    assert!(identity.accepted, "{:?}", identity.reasons);
    assert!(identity.reasons.is_empty());
    assert_eq!(identity.checks["positive_n"].as_u64(), Some(3));
    assert_eq!(identity.checks["positive_hits"], json!([3, 3]));
    assert_eq!(identity.checks["n"].as_u64(), Some(4));
    assert_eq!(identity.checks["tokens"], json!([41, 41]));
    assert_eq!(identity.checks["discovery_x_execution"], json!([1.0, 1.0]));
    assert_eq!(identity.checks["mcnemar_p"].as_f64(), Some(1.0));
    assert!(regression_gate(&ds, &cat, &cat, &selector).accepted);

    let greedy_options = GateOptions {
        policy: GatePolicy {
            max_token_increase: 1000,
            ..GatePolicy::default()
        },
        ..GateOptions::default()
    };
    let rejected = regression_gate_with(&ds, &cat, &greedy, &selector, &greedy_options);
    assert!(!rejected.accepted);
    assert!(
        rejected
            .reasons
            .iter()
            .any(|reason| reason.contains("captured"))
    );
    assert!(
        rejected
            .reasons
            .iter()
            .any(|reason| reason.contains("positive routing accuracy dropped"))
    );
    assert_eq!(
        rejected.checks["edited_support_and_hits"]["maps"],
        json!([1, 1, 1])
    );
    assert_eq!(rejected.checks["victim_losses"].as_u64(), Some(1));
    assert_eq!(rejected.checks["captured"].as_u64(), Some(1));
}

#[test]
fn regression_gate_refuses_bad_integrity_pins_and_rates() {
    let cat = catalog();
    let ds = dataset();
    let selector = LexicalSelector::default();
    let mut leaky_examples = ds.examples.clone();
    leaky_examples.push(example(
        "dup",
        "tell me a joke",
        None,
        "train",
        "no_skill",
        None,
    ));
    let leaky = RoutingDataset::new(leaky_examples);
    let leaky_result = regression_gate(&leaky, &cat, &cat, &selector);
    assert!(leaky_result.reasons[0].contains("integrity"));

    let pin_options = GateOptions {
        pinned_digest: Some("deadbeef".to_owned()),
        ..GateOptions::default()
    };
    let pin_result = regression_gate_with(&ds, &cat, &cat, &selector, &pin_options);
    assert!(pin_result.reasons[0].contains("digest"));

    let hallucinating =
        FnSelector::new(|_query: &str, _catalog: &SkillCatalog| Decision::rejection("zzz"));
    let hallu_result = regression_gate(&ds, &cat, &cat, &hallucinating);
    assert!(
        hallu_result
            .reasons
            .iter()
            .any(|reason| reason.contains("unknown"))
    );

    let worse = GateOptions {
        baseline_execution: 0.9,
        candidate_execution: 0.8,
        ..GateOptions::default()
    };
    let worse_result = regression_gate_with(&ds, &cat, &cat, &selector, &worse);
    assert!(
        worse_result
            .reasons
            .iter()
            .any(|reason| reason.contains("execution"))
    );
    let nan_rate = GateOptions {
        candidate_execution: f64::NAN,
        ..GateOptions::default()
    };
    assert!(!regression_gate_with(&ds, &cat, &cat, &selector, &nan_rate).accepted);
    let wrong_split = GateOptions {
        policy: GatePolicy {
            require_split: "dev".to_owned(),
            ..GatePolicy::default()
        },
        ..GateOptions::default()
    };
    assert!(!regression_gate_with(&ds, &cat, &cat, &selector, &wrong_split).accepted);
    let no_test = GateOptions {
        policy: GatePolicy {
            require_split: "test".to_owned(),
            ..GatePolicy::default()
        },
        ..GateOptions::default()
    };
    let dev_split = ds.split("dev");
    let only_dev = RoutingDataset::new(dev_split.examples);
    let empty_held = regression_gate_with(&only_dev, &cat, &cat, &selector, &no_test);
    assert!(
        empty_held
            .reasons
            .iter()
            .any(|reason| reason.contains("no examples in required split 'test'"))
    );
}

#[test]
fn regression_gate_enforces_description_contract_and_coverage() {
    let cat = catalog();
    let ds = dataset();
    let selector = LexicalSelector::default();

    let long = cat.with_descriptions([("maps", "x".repeat(501))]).unwrap();
    let result = regression_gate(&ds, &cat, &long, &selector);
    assert!(!result.accepted);
    assert!(result.reasons[0].contains("501"));

    for field in ["body", "category", "path"] {
        let mut entries = cat.entries.clone();
        match field {
            "body" => entries[0].body = "changed".to_owned(),
            "category" => entries[0].category = "changed".to_owned(),
            _ => entries[0].path = "changed".to_owned(),
        }
        let candidate = SkillCatalog::new(entries).unwrap();
        let result = regression_gate(&ds, &cat, &candidate, &selector);
        assert!(!result.accepted, "{field}");
        assert!(
            result
                .reasons
                .iter()
                .any(|reason| reason.contains("descriptions only")),
            "{field}: {:?}",
            result.reasons
        );
    }

    let changed = cat.with_descriptions([("maps", "Nearby places.")]).unwrap();
    let silent = LexicalSelector::default().with_threshold(1e9);
    let silent_result = regression_gate(&ds, &cat, &changed, &silent);
    assert!(!silent_result.accepted);
    assert!(
        silent_result
            .reasons
            .iter()
            .any(|reason| reason.contains("zero"))
    );

    let missing = RoutingDataset::new(
        ds.examples
            .iter()
            .filter(|item| item.expected.as_deref() != Some("maps"))
            .cloned()
            .collect(),
    );
    let unseen = regression_gate(&missing, &cat, &changed, &selector);
    assert!(!unseen.accepted);
    assert!(
        unseen
            .reasons
            .iter()
            .any(|reason| reason.contains("maps: missing held-out positive coverage"))
    );

    let baseline_digest = cat.digest();
    let base_lex = LexicalSelector::default();
    let route = FnSelector::new(move |query: &str, pool: &SkillCatalog| {
        if query == "tell me a joke" && pool.digest() == baseline_digest {
            return Decision::select("maps");
        }
        base_lex.select(query, pool)
    });
    let options = GateOptions {
        baseline_execution: 0.5,
        ..GateOptions::default()
    };
    let offset = regression_gate_with(&ds, &cat, &changed, &route, &options);
    assert_eq!(offset.checks["wins"].as_u64(), Some(1));
    assert_eq!(offset.checks["losses"].as_u64(), Some(1));
    assert!(!offset.accepted);
    assert!(
        offset
            .reasons
            .iter()
            .any(|reason| reason.contains("positive"))
    );
}

#[test]
fn forwarded_predictions_are_still_replay_not_fresh_votes() {
    let cat = catalog();
    let ds = dataset();
    let held = ds.split("test");
    let live = LexicalSelector::default();
    let saved = PredictionsSelector::new(held.examples.iter().map(|item| {
        (
            item.query.clone(),
            live.select(&item.query, &cat).outcome_label(),
        )
    }));
    let candidate = cat.with_descriptions([("maps", "Nearby places.")]).unwrap();
    let options = GateOptions {
        check_reverse: true,
        ..GateOptions::default()
    };

    let forwarded = FnSelector::new(|query: &str, pool: &SkillCatalog| saved.select(query, pool));
    let selective = FnSelector::new(|query: &str, pool: &SkillCatalog| {
        if std::ptr::eq(pool, &raw const cat) {
            live.select(query, pool)
        } else {
            saved.select(query, pool)
        }
    });
    let wrappers: [&dyn Selector; 2] = [&forwarded, &selective];
    for selector in wrappers {
        assert_eq!(
            evaluate(&held, &cat, selector).unwrap(),
            evaluate(&held, &cat, &live).unwrap()
        );
        let gate = regression_gate_with(&ds, &cat, &candidate, selector, &options);
        assert!(!gate.accepted);
        assert!(gate.checks.is_empty());
        assert!(gate.reasons[0].contains("prediction"));
        let error = compare(&held, &cat, &candidate, selector).unwrap_err();
        assert!(error.to_string().contains("prediction"));
    }

    let live_forwarded =
        FnSelector::new(|query: &str, pool: &SkillCatalog| live.select(query, pool));
    assert_eq!(
        compare(&held, &cat, &cat, &live_forwarded).unwrap(),
        compare(&held, &cat, &cat, &live).unwrap()
    );
}

#[test]
fn single_catalog_predictions_cannot_certify_an_edit() {
    let cat = catalog();
    let ds = dataset();
    let test = ds.split("test");
    let selector = LexicalSelector::default();
    let saved = PredictionsSelector::new(test.examples.iter().map(|item| {
        (
            item.query.clone(),
            selector.select(&item.query, &cat).outcome_label(),
        )
    }));
    assert_eq!(
        evaluate(&test, &cat, &saved).unwrap(),
        evaluate(&test, &cat, &selector).unwrap()
    );

    let changed = cat.with_descriptions([("maps", "Nearby places.")]).unwrap();
    assert!(!regression_gate(&ds, &cat, &changed, &selector).accepted);
    let result = regression_gate(&ds, &cat, &changed, &saved);
    assert!(!result.accepted);
    assert!(result.reasons[0].contains("prediction"));
    assert!(result.checks.is_empty());
    let error = compare(&test, &cat, &changed, &saved).unwrap_err();
    assert!(error.to_string().contains("prediction"));
}

#[test]
fn regression_gate_reverse_control_catches_order_hidden_loss() {
    let cat = SkillCatalog::new(vec![
        SkillEntry::new("one", "alpha"),
        SkillEntry::new("two", "beta"),
    ])
    .unwrap();
    let candidate = cat.with_descriptions([("one", "x")]).unwrap();
    let ds = RoutingDataset::new(vec![RoutingExample::new("a", "first task", Some("one"))]);
    let selector = FnSelector::new(|_query: &str, pool: &SkillCatalog| {
        let first_is_two = pool
            .entries
            .first()
            .is_some_and(|entry| entry.name == "two");
        let one_is_x = pool
            .get("one")
            .is_some_and(|entry| entry.description == "x");
        if first_is_two && one_is_x {
            return Decision::abstain();
        }
        Decision::select("one")
    });
    let plain = regression_gate(&ds, &cat, &candidate, &selector);
    assert!(plain.accepted, "{:?}", plain.reasons);
    let options = GateOptions {
        check_reverse: true,
        ..GateOptions::default()
    };
    let reversed = regression_gate_with(&ds, &cat, &candidate, &selector, &options);
    assert!(!reversed.accepted);
    assert_eq!(reversed.checks["reverse"]["losses"].as_u64(), Some(1));
    assert_eq!(reversed.checks["n"].as_u64(), Some(1));
    assert!(
        reversed
            .reasons
            .iter()
            .any(|reason| reason.starts_with("reverse:"))
    );
}

#[test]
fn benchmark_helpers_match_reference_values() {
    let cat = catalog();
    let ds = dataset();
    let metrics = evaluate(&ds.split("test"), &cat, &LexicalSelector::default()).unwrap();
    let Value::Object(head_map) = head(&metrics) else {
        panic!("head must be an object");
    };
    assert_eq!(head_map.len(), HEADLINE.len());
    for key in HEADLINE {
        assert!(head_map.contains_key(*key), "{key}");
    }

    let shuffled = shuffled_catalog(&cat, 0);
    assert_eq!(shuffled.digest(), "e04fc2335fc70861");
    assert_eq!(
        shuffled
            .entries
            .iter()
            .map(|entry| entry.description.as_str())
            .collect::<Vec<_>>(),
        vec![
            "Find root cause of crashes and failing tests.",
            "Driving routes, geocoding, nearby places.",
            "Manage pull requests and issues on the forge.",
        ]
    );
    let with_body =
        SkillCatalog::new(vec![SkillEntry::new("a", "one").with_body("secret")]).unwrap();
    assert!(shuffled_catalog(&with_body, 0).entries[0].body.is_empty());
    assert_eq!(legacy_207_rejection_rate(&ds), 1.0);
    let positives = RoutingDataset::new(vec![RoutingExample::new("a", "q", Some("one"))]);
    assert_eq!(legacy_207_rejection_rate(&positives), 0.0);

    let report = run_benchmark(&cat, &ds, Some("github")).unwrap();
    assert_eq!(report["integrity"]["ok"], json!(true));
    assert_eq!(report["catalog"]["skills"].as_u64(), Some(3));
    assert_eq!(report["catalog"]["digest"], json!("ae6e492b808c6a09"));
    assert_eq!(report["catalog"]["tokens"].as_u64(), Some(41));
    assert_eq!(report["test_digest"], json!(ds.split("test").digest()));
    let ablations = report["ablations"].as_object().unwrap();
    assert_eq!(ablations.len(), 9);
    assert!(ablations.contains_key("name+description (router view)"));
    assert!(ablations.contains_key("router view, abstention disabled"));
    assert!(ablations.contains_key("NEG: descriptions shuffled across skills"));
    assert_eq!(
        report["ablations"]["NEG: random selector (seed 0)"]["accuracy"].as_f64(),
        Some(0.25)
    );
    assert_eq!(
        report["ablations"]["router view, abstention disabled"]["accuracy"].as_f64(),
        Some(1.0)
    );
    assert_eq!(
        report["ablations"]["NEG: hallucinating selector"]["legacy_207_rejection_rate"].as_f64(),
        Some(1.0)
    );
    assert_eq!(report["competitive_broadening"]["skill"], json!("github"));
    assert_eq!(
        report["competitive_broadening"]["gate"]["accepted"],
        json!(false)
    );
    assert_eq!(report["identity_candidate_gate"]["accepted"], json!(true));

    let broken = RoutingDataset::new(vec![
        example(
            "a",
            "open pull requests list",
            Some("github"),
            "train",
            "positive",
            None,
        ),
        example(
            "b",
            "open pull requests list",
            Some("github"),
            "test",
            "positive",
            None,
        ),
    ]);
    let failed = run_benchmark(&cat, &broken, None).unwrap();
    assert_eq!(
        failed["error"],
        json!("integrity failed; refusing to benchmark")
    );
}

#[test]
fn shortlist_pool_and_body_fill_helpers() {
    let cat = catalog();
    let lex = LexicalSelector::default();
    let top = pool(&lex, "open pull requests list", &cat, 1);
    assert_eq!(
        top.entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        vec!["github"]
    );
    assert_eq!(pool(&lex, "q", &cat, cat.entries.len()), cat);

    let small = SkillCatalog::new(vec![
        SkillEntry::new("a", "alpha"),
        SkillEntry::new("b", "beta"),
        SkillEntry::new("c", "gamma").with_body("private keyword"),
    ])
    .unwrap();
    let body = LexicalSelector::new(&["body"]);
    let filled = body_fill(&lex, &body, "beta keyword", &small, 2).unwrap();
    assert_eq!(
        filled.names().into_iter().collect::<Vec<_>>(),
        vec!["b".to_owned(), "c".to_owned()]
    );
    assert!(!filled.listing().contains("private"));
    assert_eq!(
        body_fill(&lex, &body, "beta keyword", &small, 1)
            .unwrap()
            .names()
            .into_iter()
            .collect::<Vec<_>>(),
        vec!["b".to_owned()]
    );
    assert!(
        body_fill(&lex, &body, "beta keyword", &small, 0)
            .unwrap_err()
            .to_string()
            .contains("invalid shortlist width")
    );

    let audit_ds = RoutingDataset::new(vec![
        example("1", "keyword", Some("c"), "test", "positive", None),
        example("2", "private", Some("a"), "test", "positive", None),
        example("3", "zzz", None, "test", "no_skill", None),
    ]);
    let audit = fill_audit(&audit_ds, &small, 1).unwrap();
    assert_eq!(audit.labelled, 2);
    assert_eq!(audit.changed, 2);
    assert_eq!(audit.rescued, 1);
    assert_eq!(audit.lost, 1);
    assert_eq!(audit.baseline_chars, 30);
    assert_eq!(audit.filled_chars, 30);
    assert_eq!(audit.catalog, "b9d857bab22f4ea0");
    assert_eq!(
        audit.bodies,
        "d9f4998312d2565fa9e9a69037677bec289edf836a15928ea357bbb3d4d2d45f"
    );
    assert_eq!(
        audit.dataset,
        "423e1672721c586c51a1e8d21ed0439fb0165ef34afc370da9c1565077d5290f"
    );
    assert_eq!(audit["rescued"].as_u64(), Some(1));
    assert!(fill_audit(&RoutingDataset::default(), &small, 1).is_err());
}

#[test]
fn shortlist_ceiling_and_frontier_match_reference_values() {
    let cat = catalog();
    let sample = RoutingDataset::new(vec![
        example(
            "1",
            "driving routes",
            Some("github"),
            "test",
            "positive",
            None,
        ),
        example(
            "2",
            "failing tests",
            Some("debugging"),
            "test",
            "positive",
            None,
        ),
        example("3", "write a haiku", None, "test", "no_skill", None),
    ]);
    let one = ceiling(&sample, &cat, 1).unwrap();
    assert_eq!(one.n, 3);
    assert_eq!(one.k, 1);
    assert_eq!(one.labelled, 2);
    assert_eq!(one.excluded, 1);
    assert_eq!(one.max_correct, 2);
    assert_eq!(ceiling(&sample, &cat, 3).unwrap().max_correct, 3);
    assert!(ceiling(&sample, &cat, 0).is_err());
    assert!(ceiling(&sample, &cat, 4).is_err());
    let absent = RoutingDataset::new(vec![example(
        "1",
        "a query",
        Some("absent"),
        "test",
        "positive",
        None,
    )]);
    assert!(ceiling(&absent, &cat, 1).is_err());

    let ties = RoutingDataset::new(vec![
        example("1", "zzzz", Some("maps"), "test", "positive", None),
        example("2", "zzzz", Some("debugging"), "test", "positive", None),
        example(
            "3",
            "driving routes",
            Some("github"),
            "test",
            "positive",
            None,
        ),
        example("4", "zzzz", None, "test", "no_skill", None),
    ]);
    let rows = frontier(&ties, &cat).unwrap();
    assert_eq!(rows.len(), 3);
    let strict = rows.iter().map(|row| row.strict_misses).collect::<Vec<_>>();
    let tie_excluded = rows.iter().map(|row| row.tie_excluded).collect::<Vec<_>>();
    let tie_included = rows.iter().map(|row| row.tie_included).collect::<Vec<_>>();
    let zero = rows
        .iter()
        .map(|row| row.zero_target_included)
        .collect::<Vec<_>>();
    assert_eq!(strict, vec![1, 0, 0]);
    assert_eq!(tie_excluded, vec![1, 2, 0]);
    assert_eq!(tie_included, vec![1, 1, 0]);
    assert_eq!(zero, vec![1, 1, 3]);
    for (index, row) in rows.iter().enumerate() {
        let expected = ceiling(&ties, &cat, index + 1).unwrap();
        assert_eq!(row.excluded, expected.excluded);
        assert_eq!(row.max_correct, expected.max_correct);
        assert_eq!(row.labelled, expected.labelled);
        assert_eq!(row["k"].as_u64(), Some(u64::try_from(index + 1).unwrap()));
    }
    assert!(frontier(&RoutingDataset::default(), &cat).is_err());
}

#[test]
fn shortlist_summarize_and_trace_identity() {
    let cat = catalog();
    let sample = dataset().split("test");
    let mut rows: Vec<Value> = sample
        .examples
        .iter()
        .flat_map(|item| {
            [3usize, 1].into_iter().map(|k| {
                json!({
                    "id": item.id,
                    "k": k,
                    "output": item.expected.clone().unwrap_or_else(|| "NONE".to_owned()),
                    "input_tokens": 100 * k,
                    "output_tokens": 2,
                    "prefill_ns": 100,
                    "seconds": 0.1,
                })
            })
        })
        .collect();
    let last = rows.last_mut().unwrap();
    set_field(last, "output", json!("maps"));
    let summary = summarize(&sample, &cat, &rows, 1).unwrap();
    assert!(summary.model.is_none());
    assert!(summary["model"].is_null());
    assert_eq!(summary.dataset, sample.digest());
    assert_eq!(summary.catalog, cat.digest());
    assert_eq!(summary.n, 4);
    assert_eq!(summary.k, 1);
    assert_eq!(summary.full.correct, 4);
    assert_eq!(summary.full.unknown, 0);
    assert_eq!(summary.full.labelled, 3);
    assert_eq!(summary.full.input_tokens, 1200);
    assert_eq!(summary.full.output_tokens, 8);
    assert_eq!(summary.full.prefill_ns, 400);
    assert_close(summary.full.seconds, 0.4);
    assert_eq!(summary.short.correct, 3);
    assert_eq!(summary.short.unknown, 1);
    assert_eq!(summary.short.excluded, 0);
    assert_eq!(summary.short.missed, 0);
    assert_eq!(summary.short.false_load, 0);
    assert_eq!(summary.short.wrong_skill, 0);
    assert_eq!(summary.short.input_tokens, 400);
    assert_eq!(summary.wins, 0);
    assert_eq!(summary.losses, 1);
    assert_eq!(summary.mcnemar_p, 1.0);

    assert!(summarize(&sample, &cat, &rows[..rows.len() - 1], 1).is_err());
    let mut duplicated = rows.clone();
    duplicated.push(rows[0].clone());
    assert!(summarize(&sample, &cat, &duplicated, 1).is_err());
    let mut empty_output = rows.clone();
    set_field(empty_output.last_mut().unwrap(), "output", json!(""));
    assert!(
        summarize(&sample, &cat, &empty_output, 1)
            .unwrap_err()
            .to_string()
            .contains("incomplete output")
    );
    let mut invalid_seconds = rows.clone();
    set_field(invalid_seconds.last_mut().unwrap(), "seconds", json!(0.0));
    assert!(
        summarize(&sample, &cat, &invalid_seconds, 1)
            .unwrap_err()
            .to_string()
            .contains("invalid seconds")
    );
    let mut invalid_tokens = rows.clone();
    set_field(
        invalid_tokens.last_mut().unwrap(),
        "input_tokens",
        json!(1.5),
    );
    assert!(
        summarize(&sample, &cat, &invalid_tokens, 1)
            .unwrap_err()
            .to_string()
            .contains("invalid input_tokens")
    );
    let mixed: Vec<Value> = rows
        .iter()
        .map(|row| {
            let mut object = row.as_object().unwrap().clone();
            let label = if row["k"] == json!(3) {
                "full"
            } else {
                "short"
            };
            object.insert("model".to_owned(), json!(label));
            Value::Object(object)
        })
        .collect();
    assert!(
        summarize(&sample, &cat, &mixed, 1)
            .unwrap_err()
            .to_string()
            .contains("model")
    );

    let single = vec![json!({"id": "a"})];
    assert_eq!(trace_model(&single).unwrap(), None);
    let same = vec![
        json!({"model": "shared"}),
        json!({"model": "shared", "requested": "shared"}),
    ];
    assert_eq!(trace_model(&same).unwrap(), Some("shared".to_owned()));
    assert!(trace_model(&[json!({"model": " "})]).is_err());
    assert!(trace_model(&[json!({"model": "a", "requested": "b"})]).is_err());
    assert!(trace_model(&[json!({"model": null})]).is_err());
    assert!(
        trace_model(&[json!({"model": "a"}), json!({})])
            .unwrap_err()
            .to_string()
            .contains("missing")
    );
    assert!(summarize(&sample, &cat, &rows, 3).is_err());
}

/// Builds valid single-arm format trace rows for the test split.
fn valid_format_rows() -> Vec<Value> {
    dataset()
        .split("test")
        .examples
        .iter()
        .map(|item| {
            let output = item.expected.clone().unwrap_or_else(|| "NONE".to_owned());
            json!({
                "id": item.id,
                "arm": "name",
                "output": output,
                "input_tokens": 10,
                "output_tokens": 2,
                "prefill_ns": 100,
                "seconds": 0.1,
            })
        })
        .collect()
}

#[test]
fn format_trace_rejects_invalid_counters_and_timing() {
    let cat = catalog();
    let sample = dataset().split("test");
    let base = valid_format_rows();
    let report = summarize_trace(&["name"], &cat, &sample, &base).unwrap();
    assert_eq!(report["name"]["input_tokens"].as_u64(), Some(40));
    assert_eq!(report["name"]["output_tokens"].as_u64(), Some(8));

    for key in ["input_tokens", "output_tokens"] {
        for replacement in [json!(-1), json!("10"), json!(true), json!(1.5), json!(1.0)] {
            let mut rows = base.clone();
            set_field(&mut rows[0], key, replacement);
            assert!(
                summarize_trace(&["name"], &cat, &sample, &rows).is_err(),
                "{key}"
            );
        }
        let mut rows = base.clone();
        let _ = rows[0].as_object_mut().unwrap().remove(key);
        assert!(
            summarize_trace(&["name"], &cat, &sample, &rows).is_err(),
            "missing {key}"
        );
    }

    for key in ["input_tokens", "output_tokens"] {
        let mut rows = base.clone();
        set_field(&mut rows[0], key, json!(u64::MAX));
        set_field(&mut rows[1], key, json!(1));
        let error = summarize_trace(&["name"], &cat, &sample, &rows).unwrap_err();
        assert!(error.to_string().contains("overflow"), "{error}");
    }

    for (key, value) in [
        ("prefill_ns", json!("100")),
        ("prefill_ns", json!(-1)),
        ("prefill_ns", json!(true)),
        ("seconds", json!("NaN")),
        ("seconds", json!(-1.0)),
        ("seconds", json!(true)),
    ] {
        let mut rows = base.clone();
        set_field(&mut rows[0], key, value);
        assert!(
            summarize_trace(&["name"], &cat, &sample, &rows).is_err(),
            "{key}"
        );
    }
}

#[test]
fn format_collect_rejects_non_finite_seconds() {
    let temp = tempfile::tempdir().unwrap();
    let cat = catalog();
    let ds = dataset();
    let train = training_dataset();
    for (index, seconds) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let path = temp.path().join(format!("trace-{index}.jsonl"));
        let error = collect(&path, &["name"], &cat, &ds, &train, |_request| {
            Ok(CompletionRecord {
                model: None,
                output: "github".to_owned(),
                seconds,
                input_tokens: 1,
                output_tokens: 1,
                prefill_ns: 1,
            })
        })
        .unwrap_err();
        assert!(error.to_string().contains("seconds"), "{error}");
    }

    let path = temp.path().join("valid.jsonl");
    collect(&path, &["name"], &cat, &ds, &train, |_request| {
        Ok(CompletionRecord {
            model: None,
            output: "github".to_owned(),
            seconds: 1e-7,
            input_tokens: 1,
            output_tokens: 1,
            prefill_ns: 1,
        })
    })
    .unwrap();
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.lines().next().unwrap().contains("\"seconds\": 1e-07"));
}

#[test]
fn near_duplicate_detection_caps_findings_and_comparisons() {
    let mut findings_examples = Vec::new();
    for index in 0..40 {
        findings_examples.push(example(
            &format!("train-{index}"),
            "alpha beta gamma",
            None,
            "train",
            "no_skill",
            None,
        ));
        findings_examples.push(example(
            &format!("test-{index}"),
            "gamma alpha beta",
            None,
            "test",
            "no_skill",
            None,
        ));
    }
    let report = check_integrity(&RoutingDataset::new(findings_examples), None);
    assert!(!report.ok());
    assert!(report.errors.len() <= MAX_NEAR_DUP_PAIRS);
    assert!(
        report
            .errors
            .iter()
            .any(|error| error.contains("findings exceed"))
    );

    let mut side = 1usize;
    while side.saturating_mul(side) <= MAX_NEAR_DUP_COMPARISONS {
        side += 1;
    }
    let mut comparison_examples = Vec::new();
    for index in 0..side {
        comparison_examples.push(example(
            &format!("left-{index}"),
            "same",
            None,
            "train",
            "no_skill",
            None,
        ));
        comparison_examples.push(example(
            &format!("right-{index}"),
            "same",
            None,
            "test",
            "no_skill",
            None,
        ));
    }
    let report = check_integrity(&RoutingDataset::new(comparison_examples), None);
    assert!(!report.ok());
    assert!(
        report
            .errors
            .iter()
            .any(|error| error.contains("comparisons exceed"))
    );
    assert_eq!(
        report
            .errors
            .iter()
            .filter(|error| error.contains("comparisons exceed"))
            .count(),
        1
    );
    assert!(report.errors.len() <= side + 1);
}

#[test]
fn catalog_enforces_depth_and_document_size_limits() {
    let temp = tempfile::tempdir().unwrap();

    let root = temp.path().join("oversized");
    let directory = root.join("dev").join("huge");
    fs::create_dir_all(&directory).unwrap();
    let file = fs::File::create(directory.join("SKILL.md")).unwrap();
    file.set_len(u64::try_from(MAX_CATALOG_FILE_BYTES).unwrap() + 1)
        .unwrap();
    drop(file);
    let error = SkillCatalog::from_skills_dir(&root).unwrap_err();
    assert!(error.to_string().contains("exceeds"), "{error}");

    let deep_root = temp.path().join("deep");
    let mut deepest = deep_root.clone();
    for level in 0..=MAX_CATALOG_DEPTH {
        deepest = deepest.join(format!("level-{level}"));
        fs::create_dir_all(&deepest).unwrap();
    }
    fs::write(
        deepest.join("SKILL.md"),
        "---\nname: deep\ndescription: present\n---\n",
    )
    .unwrap();
    let error = SkillCatalog::from_skills_dir(&deep_root).unwrap_err();
    assert!(error.to_string().contains("depth"), "{error}");
}

#[test]
fn prediction_and_order_loaders_enforce_file_limits() {
    let temp = tempfile::tempdir().unwrap();

    let predictions = temp.path().join("predictions.jsonl");
    let file = fs::File::create(&predictions).unwrap();
    file.set_len(u64::try_from(MAX_PREDICTION_FILE_BYTES).unwrap() + 1)
        .unwrap();
    drop(file);
    let error = PredictionsSelector::load_queries(&predictions).unwrap_err();
    assert!(error.to_string().contains("exceeds"), "{error}");
    let error = PredictionsSelector::load(&predictions, &dataset().examples).unwrap_err();
    assert!(error.to_string().contains("exceeds"), "{error}");

    let order_trace = temp.path().join("order.jsonl");
    let file = fs::File::create(&order_trace).unwrap();
    file.set_len(u64::try_from(MAX_ORDER_FILE_BYTES).unwrap() + 1)
        .unwrap();
    drop(file);
    let error = read_rows_from_path(&order_trace).unwrap_err();
    assert!(error.to_string().contains("exceeds"), "{error}");

    let valid = temp.path().join("valid-order.jsonl");
    fs::write(&valid, "{\"a\":1}\n{\"b\":2}\n").unwrap();
    assert_eq!(read_rows_from_path(&valid).unwrap().len(), 2);
}

/// Writes JSONL prediction rows to a file.
fn write_prediction_rows(path: &Path, rows: &[Value]) -> Result<(), Box<dyn std::error::Error>> {
    let mut text = String::new();
    for row in rows {
        text.push_str(&serde_json::to_string(row)?);
        text.push('\n');
    }
    Ok(fs::write(path, text)?)
}

/// Merges one field change into the last row.
fn edit_last_row(rows: &mut [Value], change: &Value) {
    let Some(last) = rows.last_mut() else {
        return;
    };
    let Some(object) = last.as_object_mut() else {
        return;
    };
    if let Some(change_object) = change.as_object() {
        for (key, value) in change_object {
            object.insert(key.clone(), value.clone());
        }
    }
}

/// Removes one identity field from the last row.
fn drop_last_row_field(rows: &mut [Value], field: &str) {
    let Some(last) = rows.last_mut() else {
        return;
    };
    if let Some(object) = last.as_object_mut() {
        object.remove(field);
    }
}

#[test]
fn eval_refuses_predictions_recorded_for_another_task_or_arm()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let cat = catalog();
    let path = temp.path().join("pred.jsonl");
    for by in ["id", "query"] {
        let held = dataset().split("test");
        let rows: Vec<Value> = held
            .examples
            .iter()
            .map(|example| {
                let mut row = json!({
                    "output": example.expected.clone().unwrap_or_else(|| "NONE".to_owned()),
                    "arm": "a",
                    "model": "m",
                    "dataset": held.digest(),
                    "catalog": cat.digest(),
                });
                let key = if by == "id" {
                    json!(example.id)
                } else {
                    json!(example.query)
                };
                row[by] = key;
                row
            })
            .collect();
        write_prediction_rows(&path, &rows)?;
        let selector = PredictionsSelector::load(&path, &dataset().examples)?;
        let replay = selector.provenance(&held.examples, &cat)?;
        assert_eq!(evaluate(&held, &cat, &selector)?.accuracy, 1.0);
        assert_eq!(
            replay,
            json!({"dataset_bound": true, "catalog_bound": true, "arm": "a", "model": "m"})
        );
        for (change, why) in [
            (json!({"dataset": "0".repeat(64)}), "dataset"),
            (json!({"catalog": "0".repeat(16)}), "catalog"),
            (json!({"arm": "b"}), "arms"),
            (json!({"model": "n"}), "model"),
            (json!({"requested": "n"}), "model"),
        ] {
            let mut edited = rows.clone();
            edit_last_row(&mut edited, &change);
            write_prediction_rows(&path, &edited)?;
            match PredictionsSelector::load(&path, &dataset().examples)
                .and_then(|selector| selector.provenance(&held.examples, &cat))
            {
                Ok(value) => return Err(format!("identity mismatch was accepted: {value}").into()),
                Err(error) => assert!(error.to_string().contains(why), "{error}"),
            }
        }
        for field in ["dataset", "catalog", "arm", "model"] {
            let mut edited = rows.clone();
            drop_last_row_field(&mut edited, field);
            write_prediction_rows(&path, &edited)?;
            match PredictionsSelector::load(&path, &dataset().examples)
                .and_then(|selector| selector.provenance(&held.examples, &cat))
            {
                Ok(value) => {
                    return Err(format!("identity on some rows was accepted: {value}").into());
                }
                Err(error) => assert!(error.to_string().contains(field), "{error}"),
            }
        }
        let edited = RoutingDataset::new(
            dataset()
                .examples
                .iter()
                .map(|row| {
                    if row.id == "d" {
                        example("d", &row.query, Some("maps"), "test", "positive", None)
                    } else {
                        row.clone()
                    }
                })
                .collect(),
        );
        write_prediction_rows(&path, &rows)?;
        let selector = PredictionsSelector::load(&path, &edited.examples)?;
        match selector.provenance(&edited.split("test").examples, &cat) {
            Ok(value) => return Err(format!("another dataset was accepted: {value}").into()),
            Err(error) => assert!(error.to_string().contains("dataset"), "{error}"),
        }
        let mut trimmed = rows.clone();
        for row in &mut trimmed {
            if let Some(object) = row.as_object_mut() {
                object.remove("dataset");
            }
        }
        write_prediction_rows(&path, &trimmed)?;
        let selector = PredictionsSelector::load(&path, &edited.examples)?;
        let replay = selector.provenance(&edited.split("test").examples, &cat)?;
        assert_eq!(
            evaluate(&edited.split("test"), &cat, &selector)?.accuracy,
            0.75
        );
        assert_eq!(replay["dataset_bound"], json!(false));
    }
    Ok(())
}

#[test]
fn edited_request_under_the_same_id_is_refused_or_reported()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let cat = catalog();
    let path = temp.path().join("pred.jsonl");
    let old = dataset().split("test");
    let new = RoutingDataset::new(
        old.examples
            .iter()
            .map(|row| {
                if row.id == "c" {
                    example(
                        "c",
                        "bake sourdough bread",
                        row.expected.as_deref(),
                        "test",
                        "positive",
                        None,
                    )
                } else {
                    row.clone()
                }
            })
            .collect(),
    );
    let rows: Vec<Value> = old
        .examples
        .iter()
        .map(|example| {
            json!({
                "id": example.id,
                "output": example.expected.clone().unwrap_or_else(|| "NONE".to_owned()),
            })
        })
        .collect();
    write_prediction_rows(&path, &rows)?;
    let legacy = PredictionsSelector::load(&path, &new.examples)?;
    assert_eq!(evaluate(&new, &cat, &legacy)?.accuracy, 1.0);
    let bound: Vec<Value> = rows
        .iter()
        .map(|row| {
            let mut bound = row.clone();
            bound["dataset"] = json!(old.digest());
            bound
        })
        .collect();
    write_prediction_rows(&path, &bound)?;
    match PredictionsSelector::load(&path, &new.examples)
        .and_then(|selector| selector.provenance(&new.examples, &cat))
    {
        Ok(value) => return Err(format!("edited request was accepted: {value}").into()),
        Err(error) => assert!(error.to_string().contains("dataset"), "{error}"),
    }
    assert_eq!(
        evaluate(
            &old,
            &cat,
            &PredictionsSelector::load(&path, &old.examples)?
        )?
        .accuracy,
        1.0
    );
    assert_eq!(
        legacy.provenance(&new.examples, &cat)?,
        json!({"dataset_bound": false, "catalog_bound": false, "arm": null, "model": null})
    );
    Ok(())
}
