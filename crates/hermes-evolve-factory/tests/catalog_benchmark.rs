//! Catalog benchmark, routing compatibility, and CLI parity tests.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref,
    clippy::unnecessary_wraps,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::unreadable_literal
)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use hermes_evolve_factory::catalog::{
    CrossoverAudit, EditSlot, HANDWRITTEN, HANDWRITTEN_ENTRIES, MAX_EDITS, MAX_OPTIONS, METHODS,
    WordSpan, apply_edit, attach_routing, build, changed_descriptions, check_examples,
    crossover_audit, develop, discover, hits, main, make_grader, paired, run_benchmark,
    select_method, sign_p, spans, validate_seeds,
};
use hermes_evolve_factory::routing::validate_candidate;
use hermes_evolve_factory::routing::{
    ClosureSelector, Decision, INTEGRITY_STOP, IntegrityReport, KINDS, LexicalSelector,
    MAX_DATASET_BYTES, MAX_DIR_DEPTH, MAX_DIR_ENTRIES, MAX_SKILL_BYTES, RoutingDataset,
    RoutingExample, SPLITS, STOP_WORDS, Selector, SkillCatalog, SkillEntry, calibrate_lexical,
    calibrate_lexical_with, check_integrity, check_integrity_with, decide_all, is_correct,
    normalize, stem, tokenize,
};
use hermes_evolve_factory::{HistoryRow, Loss, Result};
use serde_json::{Value, json};
use tempfile::tempdir;

fn toy_catalog() -> SkillCatalog {
    SkillCatalog::new(vec![
        SkillEntry::new("notes", "Manage notes app: create, search, edit."),
        SkillEntry::new("maps", "Geocode places and plan routes offline."),
        SkillEntry::new("mail", "Send email messages and search inbox."),
    ])
    .unwrap()
}

fn toy_examples() -> Vec<RoutingExample> {
    vec![
        RoutingExample::new("t1", "jot groceries into my notes", Some("notes"), "train"),
        RoutingExample::new(
            "t2",
            "how long is the drive to berlin",
            Some("maps"),
            "train",
        ),
        RoutingExample::new(
            "t3",
            "search my inbox for the invoice",
            Some("mail"),
            "train",
        ),
        RoutingExample::new("d1", "driving time between two cities", Some("maps"), "dev"),
        RoutingExample::new("d2", "write down a reminder note", Some("notes"), "dev"),
        RoutingExample::new(
            "x1",
            "drive duration from paris to lyon",
            Some("maps"),
            "test",
        ),
    ]
}

fn toy_dataset() -> RoutingDataset {
    RoutingDataset {
        examples: toy_examples(),
    }
}

fn handwritten_maps() -> HashMap<String, String> {
    let mut map = HashMap::new();
    map.insert(
        "maps".to_owned(),
        "Drive routes and travel time.".to_owned(),
    );
    map
}

fn example(
    id: &str,
    query: &str,
    expected: Option<&str>,
    split: &str,
    kind: &str,
) -> RoutingExample {
    RoutingExample {
        id: id.to_owned(),
        query: query.to_owned(),
        expected: expected.map(ToOwned::to_owned),
        split: split.to_owned(),
        kind: kind.to_owned(),
        decoy: None,
        source: "golden".to_owned(),
        notes: String::new(),
    }
}

fn write_skill(root: &Path, relative: &str, contents: &str) {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, contents).unwrap();
}

fn quoted_skill(name: &str, description: &str) -> String {
    format!(
        "---\nname: {name}\ndescription: \"{}\"\n---\n# Body\n",
        description.replace('\\', "\\\\").replace('"', "\\\"")
    )
}

#[test]
fn routing_catalog_listing_digest_and_contracts() {
    let catalog = toy_catalog();
    assert_eq!(catalog.digest(), "663179bc19ec28ef");
    assert_eq!(catalog.token_cost(), 36);
    assert_eq!(
        catalog.listing(),
        "- notes: Manage notes app: create, search, edit.\n- maps: Geocode places and plan routes offline.\n- mail: Send email messages and search inbox."
    );
    assert_eq!(catalog.names().len(), 3);
    assert!(catalog.names().contains("maps"));
    assert_eq!(
        catalog.get("maps").unwrap().description,
        "Geocode places and plan routes offline."
    );
    assert!(catalog.get("missing").is_none());
    assert_eq!(
        catalog.families(),
        BTreeMap::from([(
            "uncategorized".to_owned(),
            vec!["notes".to_owned(), "maps".to_owned(), "mail".to_owned()]
        )])
    );
    assert_eq!(catalog.family_of("notes"), "uncategorized");
    assert_eq!(catalog.family_of("missing"), "");
    let restricted = catalog.restrict(vec!["notes", "mail"]).unwrap();
    assert_eq!(
        restricted
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        vec!["notes", "mail"]
    );

    let mut descriptions = HashMap::new();
    descriptions.insert("maps".to_owned(), "Drive routes.".to_owned());
    let changed = catalog.with_descriptions(&descriptions).unwrap();
    assert_eq!(changed.get("maps").unwrap().description, "Drive routes.");
    assert_eq!(
        changed.get("notes").unwrap().description,
        catalog.get("notes").unwrap().description
    );
    let mut unknown = HashMap::new();
    unknown.insert("ghost".to_owned(), "x".to_owned());
    let error = catalog.with_descriptions(&unknown).unwrap_err();
    assert_eq!(
        error.to_string(),
        "candidate describes skills not in catalog: ['ghost']"
    );

    let duplicate = SkillCatalog::new(vec![
        SkillEntry::new("notes", "a"),
        SkillEntry::new("notes", "b"),
    ])
    .unwrap_err();
    assert_eq!(
        duplicate.to_string(),
        "invalid or duplicate skill name: 'notes'"
    );
    let empty = SkillCatalog::new(vec![SkillEntry::new("", "a")]).unwrap_err();
    assert_eq!(empty.to_string(), "invalid or duplicate skill name: ''");

    assert_eq!(
        validate_candidate(&catalog, &catalog, 500),
        [] as [std::string::String; 0]
    );
    let mut entries = catalog.entries.clone();
    entries[0].category = "dev".to_owned();
    let category_change = SkillCatalog::new(entries).unwrap();
    assert_eq!(
        validate_candidate(&catalog, &category_change, 500),
        vec!["candidate may change descriptions only".to_owned()]
    );
    let mut reordered = catalog.entries.clone();
    reordered.swap(0, 1);
    let reordered = SkillCatalog::new(reordered).unwrap();
    assert_eq!(
        validate_candidate(&catalog, &reordered, 500),
        vec!["candidate must keep the exact skill name set and order".to_owned()]
    );
    let mut blanks = HashMap::new();
    blanks.insert("notes".to_owned(), "   ".to_owned());
    let blank = catalog.with_descriptions(&blanks).unwrap();
    let problems = validate_candidate(&catalog, &blank, 500);
    assert!(
        problems
            .iter()
            .any(|problem| problem == "notes: empty description")
    );
    let mut long = HashMap::new();
    long.insert("maps".to_owned(), "x".repeat(501));
    let long_catalog = catalog.with_descriptions(&long).unwrap();
    let problems = validate_candidate(&catalog, &long_catalog, 500);
    assert!(
        problems
            .iter()
            .any(|problem| problem.contains("501 chars > 500"))
    );
}

#[test]
fn generic_skill_entry_helpers_are_public() {
    let entry = SkillEntry::new("demo", "Demo description");
    assert_eq!(entry.listing_line(), "- demo: Demo description");
    assert_eq!(entry.category, "");
    assert_eq!(entry.path, "");
    assert_eq!(entry.body, "");
}

#[test]
fn from_skills_dir_loads_frontmatter_categories_and_skips_invalid() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    write_skill(
        &skills,
        "dev/notes/SKILL.md",
        "---\nname: notes\ndescription: \"Manage notes: create, edit.\"\n---\n# Body\n",
    );
    write_skill(
        &skills,
        "productivity/maps/SKILL.md",
        "---\nname: maps\ndescription: Geocode places.\n---\nbody\n",
    );
    write_skill(
        &skills,
        "top/SKILL.md",
        "---\nname: top\ndescription: Top skill.\n---\n",
    );
    write_skill(&skills, "broken/SKILL.md", "---\nname: [unclosed\n---\n");
    write_skill(
        &skills,
        "nofront/SKILL.md",
        "plain text without frontmatter",
    );
    let catalog = SkillCatalog::from_skills_dir(&skills).unwrap();
    assert_eq!(catalog.entries.len(), 3);
    let notes = catalog.get("notes").unwrap();
    assert_eq!(notes.description, "Manage notes: create, edit.");
    assert_eq!(notes.category, "dev");
    assert_eq!(notes.path, "dev/notes/SKILL.md");
    assert_eq!(notes.body, "# Body");
    let maps = catalog.get("maps").unwrap();
    assert_eq!(maps.category, "productivity");
    let top = catalog.get("top").unwrap();
    assert_eq!(top.category, "");
    assert_eq!(top.path, "top/SKILL.md");
    let missing = SkillCatalog::from_skills_dir(&temporary.path().join("missing")).unwrap();
    assert_eq!(
        missing.entries,
        [] as [hermes_evolve_factory::routing::SkillEntry; 0]
    );
    let regular_file = temporary.path().join("not-a-directory.txt");
    fs::write(&regular_file, "content").unwrap();
    let file_root = SkillCatalog::from_skills_dir(&regular_file).unwrap();
    assert_eq!(
        file_root.entries,
        [] as [hermes_evolve_factory::routing::SkillEntry; 0]
    );
    let default_catalog = SkillCatalog::default();
    assert_eq!(
        default_catalog.entries,
        [] as [hermes_evolve_factory::routing::SkillEntry; 0]
    );
    assert_eq!(default_catalog.listing(), "");
    assert_eq!(default_catalog.token_cost(), 0);
    assert_eq!(
        RoutingDataset::default().examples,
        [] as [hermes_evolve_factory::routing::RoutingExample; 0]
    );
}

#[cfg(unix)]
#[test]
fn from_skills_dir_refuses_symlinked_skill_files() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    fs::create_dir_all(skills.join("dev")).unwrap();
    let outside = temporary.path().join("outside.md");
    fs::write(&outside, "---\nname: escaped\ndescription: x\n---\n").unwrap();
    std::os::unix::fs::symlink(&outside, skills.join("dev").join("SKILL.md")).unwrap();
    let error = SkillCatalog::from_skills_dir(&skills).unwrap_err();
    assert!(error.to_string().starts_with("refusing symlink:"));
}

#[cfg(unix)]
#[test]
fn from_skills_dir_refuses_symlinked_root() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    write_skill(
        &skills,
        "dev/notes/SKILL.md",
        "---\nname: notes\ndescription: x\n---\n",
    );
    let linked = temporary.path().join("skills-link");
    std::os::unix::fs::symlink(&skills, &linked).unwrap();
    let error = SkillCatalog::from_skills_dir(&linked).unwrap_err();
    assert!(error.to_string().starts_with("refusing symlink:"));
}

#[test]
fn from_skills_dir_enforces_size_depth_and_constant_limits() {
    assert_eq!(MAX_SKILL_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_DATASET_BYTES, 64 * 1024 * 1024);
    assert_eq!(MAX_DIR_ENTRIES, 10_000);
    assert_eq!(MAX_DIR_DEPTH, 32);

    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    let skill_path = skills.join("dev").join("SKILL.md");
    fs::create_dir_all(skill_path.parent().unwrap()).unwrap();
    let skill_file = fs::File::create(&skill_path).unwrap();
    skill_file
        .set_len(u64::try_from(MAX_SKILL_BYTES).unwrap() + 1)
        .unwrap();
    drop(skill_file);
    let error = SkillCatalog::from_skills_dir(&skills).unwrap_err();
    assert!(error.to_string().contains("skill file exceeds"));

    let deep = temporary.path().join("deep-skills");
    let mut current = deep.clone();
    for index in 0..=MAX_DIR_DEPTH {
        current = current.join(format!("level{index}"));
    }
    fs::create_dir_all(&current).unwrap();
    let error = SkillCatalog::from_skills_dir(&deep).unwrap_err();
    assert!(error.to_string().contains("depth"));
}

#[test]
fn routing_dataset_io_digest_and_examples() {
    let dataset = toy_dataset();
    assert_eq!(
        dataset.digest(),
        "555e72cae32dbad84c3cb687c3fe5040b4ad36416789b21f3e3b8a79a0f38989"
    );
    assert_eq!(
        dataset.split("test").digest(),
        "ba31ceac2e99916577f86ecccd36706c2ebec192eeab91ec59fefccc140b6b1e"
    );
    assert_eq!(dataset.split("train").examples.len(), 3);
    assert_eq!(dataset.split("dev").examples.len(), 2);
    assert_eq!(dataset.split("test").examples.len(), 1);

    let temporary = tempdir().unwrap();
    let path = temporary.path().join("nested").join("data.jsonl");
    dataset.save(&path).unwrap();
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.starts_with(
        "{\"id\": \"t1\", \"query\": \"jot groceries into my notes\", \"expected\": \"notes\", \"split\": \"train\", \"kind\": \"positive\", \"decoy\": null, \"source\": \"golden\", \"notes\": \"\"}\n"
    ));
    let loaded = RoutingDataset::load(&path).unwrap();
    assert_eq!(loaded, dataset);
    assert_eq!(loaded.digest(), dataset.digest());

    let mut crafted = RoutingExample::new("id", "query", Some("notes"), "train")
        .with_kind("hard_negative")
        .with_decoy("maps");
    crafted.notes = "note".to_owned();
    crafted.source = "manual".to_owned();
    let roundtrip = RoutingExample::from_value(&crafted.to_value().unwrap()).unwrap();
    assert_eq!(roundtrip, crafted);
    assert_eq!(
        RoutingExample::new("id2", "q", None, "test").kind,
        "positive"
    );

    let bad_json = temporary.path().join("bad.jsonl");
    fs::write(&bad_json, "not json\n").unwrap();
    let error = RoutingDataset::load(&bad_json).unwrap_err();
    assert!(error.to_string().contains(":1: bad routing example"));
    let missing_id = temporary.path().join("missing-id.jsonl");
    fs::write(&missing_id, "{\"query\": \"q\"}\n").unwrap();
    assert!(
        RoutingDataset::load(&missing_id)
            .unwrap_err()
            .to_string()
            .contains("missing key 'id'")
    );
    assert!(RoutingExample::from_value(&json!([])).is_err());
}

#[test]
fn routing_dataset_rejects_oversized_files() {
    let temporary = tempdir().unwrap();
    let path = temporary.path().join("oversized.jsonl");
    let file = fs::File::create(&path).unwrap();
    file.set_len(u64::try_from(MAX_DATASET_BYTES).unwrap() + 1)
        .unwrap();
    drop(file);
    let error = RoutingDataset::load(&path).unwrap_err();
    assert!(error.to_string().contains("dataset exceeds"));
}

#[cfg(unix)]
#[test]
fn routing_dataset_refuses_symlinked_files() {
    let temporary = tempdir().unwrap();
    let real = temporary.path().join("real.jsonl");
    fs::write(
        &real,
        "{\"id\": \"t1\", \"query\": \"q\", \"split\": \"test\"}\n",
    )
    .unwrap();
    let linked = temporary.path().join("linked.jsonl");
    std::os::unix::fs::symlink(&real, &linked).unwrap();
    let error = RoutingDataset::load(&linked).unwrap_err();
    assert!(error.to_string().starts_with("refusing symlink:"));
}

#[cfg(unix)]
#[test]
fn routing_dataset_refuses_a_dataset_below_a_symlinked_directory() {
    let temporary = tempdir().unwrap();
    let real_dir = temporary.path().join("real");
    fs::create_dir_all(&real_dir).unwrap();
    fs::write(
        real_dir.join("data.jsonl"),
        "{\"id\": \"t1\", \"query\": \"q\", \"split\": \"test\"}\n",
    )
    .unwrap();
    let linked = temporary.path().join("linked");
    std::os::unix::fs::symlink(&real_dir, &linked).unwrap();

    let error = RoutingDataset::load(&linked.join("data.jsonl")).unwrap_err();

    assert!(
        error
            .to_string()
            .starts_with("refusing symbolic link or non-regular file:")
    );
}

#[cfg(unix)]
#[test]
fn routing_dataset_save_refuses_a_symlinked_target_without_touching_it() {
    let temporary = tempdir().unwrap();
    let real = temporary.path().join("real.jsonl");
    fs::write(&real, "original\n").unwrap();
    let linked = temporary.path().join("linked.jsonl");
    std::os::unix::fs::symlink(&real, &linked).unwrap();

    let error = RoutingDataset::default().save(&linked).unwrap_err();

    assert!(error.to_string().starts_with("refusing symlink:"));
    assert_eq!(fs::read_to_string(&real).unwrap(), "original\n");
    let names: Vec<String> = fs::read_dir(temporary.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names.len(),
        2,
        "no temporary file may be left behind: {names:?}"
    );
}

#[test]
fn normalization_stemming_and_tokenization_match_reference() {
    assert_eq!(
        normalize("Open Pull-requests list!"),
        "open pull requests list"
    );
    assert_eq!(
        tokenize("Open pull requests using failing tests"),
        vec!["open", "pull", "request", "fail", "test"]
    );
    assert_eq!(stem("requests"), "request");
    assert_eq!(stem("failing"), "fail");
    assert_eq!(stem("stories"), "story");
    assert_eq!(stem("cat"), "cat");
    assert_eq!(STOP_WORDS.len(), 41);
    assert_eq!(INTEGRITY_STOP.len(), 22);
    assert_eq!(SPLITS, ["train", "dev", "test"]);
    assert_eq!(KINDS, ["positive", "hard_negative", "no_skill"]);
}

#[test]
fn lexical_selector_scores_decisions_and_cache() {
    let catalog = toy_catalog();
    let selector = LexicalSelector::default();
    let scores = selector.scores("jot groceries into my notes", &catalog);
    assert_eq!(scores.len(), 3);
    assert_eq!(scores[0].0, "notes");
    assert!((scores[0].1 - 1.3098614305396217).abs() < 1e-12);
    assert_eq!(scores[1], ("mail".to_owned(), 0.0));
    assert_eq!(scores[2], ("maps".to_owned(), 0.0));
    let decision = selector.select("jot groceries into my notes", &catalog);
    assert_eq!(decision.selected.as_deref(), Some("notes"));
    assert!(!decision.abstained);
    assert!(decision.unknown.is_none());
    assert_eq!(decision.outcome_label(), "notes");

    let abstained = selector.select("zzzz", &catalog);
    assert!(abstained.abstained);
    assert_eq!(abstained.selected, None);
    assert_eq!(abstained.outcome_label(), "NONE");
    assert_eq!(abstained.scores.len(), 3);
    assert_eq!(abstained.scores[0].0, "mail");
    assert_eq!(abstained.scores[1].0, "maps");
    assert_eq!(abstained.scores[2].0, "notes");

    let rock = SkillCatalog::new(vec![
        SkillEntry::new("zed", "map map"),
        SkillEntry::new("abc", ""),
    ])
    .unwrap();
    let rock_scores = selector.scores("map map", &rock);
    assert_eq!(rock_scores[0].0, "zed");
    assert!((rock_scores[0].1 - 1.6711493668294573).abs() < 1e-12);
    assert_eq!(rock_scores[1], ("abc".to_owned(), 0.0));

    let mut by_name = LexicalSelector::new(vec!["name".to_owned()], 0.0, 0.0);
    assert!(by_name.select("map", &rock).abstained);
    by_name.fields = vec!["description".to_owned()];
    let renamed = SkillCatalog::new(vec![
        SkillEntry::new("zed", ""),
        SkillEntry::new("abc", "map"),
    ])
    .unwrap();
    assert_eq!(
        by_name.select("map", &renamed).selected.as_deref(),
        Some("abc")
    );
    assert_eq!(
        by_name.select("map", &rock).selected.as_deref(),
        Some("zed")
    );

    let mut custom = LexicalSelector::default();
    custom.k1 = 1.0;
    custom.b = 0.5;
    assert_eq!(
        custom.rank("jot groceries into my notes", &catalog)[0].0,
        "notes"
    );
    assert_eq!(
        custom
            .select("jot groceries into my notes", &catalog)
            .selected
            .as_deref(),
        Some("notes")
    );
    assert_eq!(
        selector.rank("jot groceries into my notes", &catalog)[0].0,
        "notes"
    );

    let threshold =
        LexicalSelector::new(vec!["name".to_owned(), "description".to_owned()], 1e9, 0.0);
    assert!(
        threshold
            .select("jot groceries into my notes", &catalog)
            .abstained
    );
    let margin = LexicalSelector::new(vec!["name".to_owned(), "description".to_owned()], 0.0, 1.1);
    assert!(
        margin
            .select("jot groceries into my notes", &catalog)
            .abstained
    );
    assert!(selector.decide(&[]).abstained);
    assert!(selector.decide(&[("notes".to_owned(), 0.0)]).abstained);

    let mut left = Decision::selected("notes");
    left.scores = Vec::new();
    let mut right = Decision::selected("notes");
    right.scores = vec![("notes".to_owned(), 1.0)];
    assert_eq!(left, right);
    let unknown = Decision::unknown("made-up", vec![]);
    assert_eq!(unknown.outcome_label(), "UNKNOWN");
    assert_eq!(Decision::abstained(vec![]).outcome_label(), "NONE");
}

#[test]
fn selector_correctness_and_closure_adapter() {
    let catalog = toy_catalog();
    let notes = RoutingExample::new("n", "anything", Some("notes"), "test");
    let none = RoutingExample::new("z", "anything", None, "test").with_kind("no_skill");
    assert!(is_correct(&notes, &Decision::selected("notes")));
    assert!(!is_correct(&notes, &Decision::unknown("notes", vec![])));
    assert!(!is_correct(&notes, &Decision::abstained(vec![])));
    assert!(is_correct(&none, &Decision::abstained(vec![])));
    assert!(!is_correct(&none, &Decision::selected("notes")));

    let closure = ClosureSelector(|query: &str, _catalog: &SkillCatalog| {
        if query.starts_with('a') {
            Decision::selected("notes")
        } else {
            Decision::unknown("raw", vec![])
        }
    });
    let dataset = RoutingDataset {
        examples: vec![
            RoutingExample::new("a", "alpha", Some("notes"), "test"),
            RoutingExample::new("b", "beta", Some("notes"), "test"),
        ],
    };
    let decisions = decide_all(&dataset, &catalog, &closure);
    assert_eq!(decisions[0].selected.as_deref(), Some("notes"));
    assert_eq!(decisions[1].unknown.as_deref(), Some("raw"));
    assert_eq!(
        closure.select("alpha", &catalog).selected.as_deref(),
        Some("notes")
    );
}

#[test]
fn calibration_uses_dev_only_and_rejects_bad_grids() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let selector = calibrate_lexical(&dataset.split("dev"), &catalog).unwrap();
    assert_eq!(selector.threshold, 0.0);
    assert_eq!(selector.margin, 0.0);
    assert_eq!(selector.fields, vec!["name", "description"]);
    let error = calibrate_lexical(&dataset, &catalog).unwrap_err();
    assert_eq!(
        error.to_string(),
        "calibration requires a nonempty dev split only"
    );
    let empty = RoutingDataset::default();
    assert!(calibrate_lexical(&empty, &catalog).is_err());

    let cat = SkillCatalog::new(vec![
        SkillEntry::new("alpha", ""),
        SkillEntry::new("beta", ""),
    ])
    .unwrap();
    let dev = RoutingDataset {
        examples: vec![example("n", "alpha", None, "dev", "no_skill")],
    };
    let grids: [Option<Vec<f64>>; 2] = [None, Some(vec![0.0, 1.0])];
    for grid in grids {
        let selector =
            calibrate_lexical_with(&dev, &cat, &["name".to_owned()], grid.as_deref(), &[0.0])
                .unwrap();
        assert_eq!(selector.fields, vec!["name"]);
        let top = LexicalSelector::default().scores("alpha", &cat)[0].1;
        assert!(selector.threshold > top);
        assert!(selector.select("alpha", &cat).abstained);
    }
    let names = ["name".to_owned()];
    let empty_thresholds: [f64; 0] = [];
    let no_grids = calibrate_lexical_with(&dev, &cat, &names, Some(&empty_thresholds[..]), &[0.0])
        .unwrap_err();
    assert_eq!(
        no_grids.to_string(),
        "calibration grids must be nonempty and finite"
    );
    assert!(calibrate_lexical_with(&dev, &cat, &names, None, &[]).is_err());
    assert!(calibrate_lexical_with(&dev, &cat, &names, Some(&[f64::NAN]), &[0.0]).is_err());
    assert!(calibrate_lexical_with(&dev, &cat, &names, None, &[f64::INFINITY]).is_err());
}

#[test]
fn integrity_checks_cover_errors_warnings_and_near_duplicates() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let report: IntegrityReport = check_integrity_with(&dataset, Some(&catalog), 0.8, false);
    assert!(report.ok());
    assert_eq!(report.errors, [] as [std::string::String; 0]);
    assert_eq!(report.counts.get("examples"), Some(&json!(6)));
    assert_eq!(report.counts.get("split_train"), Some(&json!(3)));
    assert_eq!(report.counts.get("split_dev"), Some(&json!(2)));
    assert_eq!(report.counts.get("split_test"), Some(&json!(1)));
    assert_eq!(report.counts.get("kind_positive"), Some(&json!(6)));
    assert_eq!(
        report.counts.get("test_skill_coverage"),
        Some(&json!("1/3"))
    );
    assert_eq!(
        report.counts.get("mean_description_overlap"),
        Some(&json!(0.1528))
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("t1: query names skill 'notes' verbatim"))
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("t3: 67% of query words copied"))
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("2 skills have no test positive: mail, notes"))
    );
    let blinded = check_integrity(&dataset, Some(&catalog));
    assert!(!blinded.ok());
    assert!(
        blinded
            .errors
            .iter()
            .any(|error| error.contains("t1: query names skill 'notes' verbatim"))
    );
    assert!(
        blinded
            .errors
            .iter()
            .any(|error| error.contains("t3: 67% of query words copied"))
    );

    let bad = RoutingDataset {
        examples: vec![
            example(
                "x",
                "open pull requests list",
                Some("notes"),
                "train",
                "positive",
            ),
            example(
                "y",
                "Open pull-requests list!",
                Some("notes"),
                "test",
                "positive",
            ),
            example("x", "foo bar baz", Some("nonexistent"), "test", "positive"),
            example("z", "hello", Some("notes"), "test", "no_skill"),
            example("w", "use notes now", Some("notes"), "test", "positive"),
            example("h", "route me", Some("notes"), "test", "hard_negative"),
            example("d", "decoy thing", Some("notes"), "test", "hard_negative").with_decoy("notes"),
        ],
    };
    let report = check_integrity(&bad, Some(&catalog));
    let joined = report.errors.join("\n");
    for needle in [
        "duplicate id x",
        "identical query",
        "not in catalog",
        "no_skill example must",
        "hard_negative needs a decoy",
        "decoy equals expected",
        "query names skill 'notes' verbatim",
    ] {
        assert!(joined.contains(needle), "missing {needle} in\n{joined}");
    }
    let unblinded = check_integrity_with(&bad, Some(&catalog), 0.8, false);
    assert!(
        unblinded
            .warnings
            .iter()
            .any(|warning| warning.contains("query names skill 'notes' verbatim"))
    );
    assert!(
        !unblinded
            .errors
            .iter()
            .any(|error| error.contains("verbatim"))
    );

    let near = RoutingDataset {
        examples: vec![
            example(
                "a",
                "list all my open pull requests today please",
                Some("notes"),
                "train",
                "positive",
            ),
            example(
                "b",
                "list all my open pull requests today",
                Some("notes"),
                "test",
                "positive",
            ),
        ],
    };
    let report = check_integrity(&near, Some(&catalog));
    assert!(
        report
            .errors
            .iter()
            .any(|error| error.contains("near-duplicate across splits: b(test) ~ a(train)"))
    );
    let loose = check_integrity_with(&near, Some(&catalog), 0.9, true);
    assert!(
        !loose
            .errors
            .iter()
            .any(|error| error.contains("near-duplicate"))
    );

    let catalog_free = check_integrity(&dataset, None);
    assert!(catalog_free.ok());
    assert!(!catalog_free.counts.contains_key("test_skill_coverage"));
    assert!(!catalog_free.counts.contains_key("mean_description_overlap"));
}

#[test]
fn catalog_edit_spans_apply_and_discover_build() {
    assert_eq!(
        spans("é places, ok"),
        vec![
            WordSpan {
                word: "places".to_owned(),
                start: 2,
                end: 8,
            },
            WordSpan {
                word: "ok".to_owned(),
                start: 10,
                end: 12,
            },
        ]
    );
    assert_eq!(
        apply_edit("Geocode places, plan routes.", &("m", "places", "drive")),
        Some("Geocode drive, plan routes.".to_owned())
    );
    assert_eq!(
        apply_edit("Geocode places, plan routes.", &("m", "places", "")),
        Some("Geocode, plan routes.".to_owned())
    );
    assert_eq!(
        apply_edit("é places, x", &("m", "places", "drive")),
        Some("é drive, x".to_owned())
    );
    assert_eq!(
        apply_edit("Geocode  places ,  plan routes.", &("m", "places", "")),
        Some("Geocode, plan routes.".to_owned())
    );
    assert_eq!(apply_edit("Geocode places.", &("m", "absent", "x")), None);

    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let selector = LexicalSelector::default();
    let slots = discover(&catalog, &train, &selector).unwrap();
    let expected = vec![EditSlot {
        source: "t2".to_owned(),
        kind: "boost".to_owned(),
        skill: "maps".to_owned(),
        options: vec![
            ("maps".to_owned(), "geocode".to_owned(), "berlin".to_owned()),
            ("maps".to_owned(), "offline".to_owned(), "berlin".to_owned()),
            ("maps".to_owned(), "geocode".to_owned(), "drive".to_owned()),
            ("maps".to_owned(), "offline".to_owned(), "drive".to_owned()),
            ("maps".to_owned(), "geocode".to_owned(), "long".to_owned()),
            ("maps".to_owned(), "offline".to_owned(), "long".to_owned()),
        ],
    }];
    assert_eq!(slots, expected);
    for slot in &slots {
        for (_, old, new) in &slot.options {
            assert!(new.len() <= old.len());
        }
    }
    assert_eq!(slots[0].to_value().unwrap()["kind"], json!("boost"));
    assert_eq!(
        slots[0].to_pyjson().get("skill"),
        Some(&hermes_evolve_factory::json::PyJson::String(
            "maps".to_owned()
        ))
    );

    assert!(check_examples(&train, "train").is_ok());
    assert_eq!(
        check_examples(&dataset.split("dev"), "train")
            .unwrap_err()
            .to_string(),
        "expected only train examples"
    );
    let empty_query = RoutingDataset {
        examples: vec![example("e", "!!!", Some("notes"), "train", "positive")],
    };
    assert!(
        check_examples(&empty_query, "train")
            .unwrap_err()
            .to_string()
            .contains("empty or duplicate train request or ID: e")
    );
    let duplicate_query = RoutingDataset {
        examples: vec![
            example("a", "Jot groceries!", Some("notes"), "train", "positive"),
            example("b", "jot groceries", Some("notes"), "train", "positive"),
        ],
    };
    assert!(
        check_examples(&duplicate_query, "train")
            .unwrap_err()
            .to_string()
            .contains("duplicate train request or ID: b")
    );
    let duplicate_id = RoutingDataset {
        examples: vec![
            example("same", "one two", Some("notes"), "train", "positive"),
            example("same", "three four", Some("notes"), "train", "positive"),
        ],
    };
    assert!(
        check_examples(&duplicate_id, "train")
            .unwrap_err()
            .to_string()
            .contains("duplicate train request or ID: same")
    );
    assert_eq!(
        discover(&catalog, &dataset, &selector)
            .unwrap_err()
            .to_string(),
        "expected only train examples"
    );

    let conflict_slots = [
        EditSlot {
            source: "s".to_owned(),
            kind: "boost".to_owned(),
            skill: "maps".to_owned(),
            options: vec![("maps".to_owned(), "places".to_owned(), "drive".to_owned())],
        },
        EditSlot {
            source: "s".to_owned(),
            kind: "suppress".to_owned(),
            skill: "maps".to_owned(),
            options: vec![("maps".to_owned(), "places".to_owned(), String::new())],
        },
    ];
    let first = build(&catalog, &conflict_slots, &[1, 0]).unwrap();
    assert!(
        first
            .get("maps")
            .unwrap()
            .description
            .starts_with("Geocode drive")
    );
    assert!(build(&catalog, &conflict_slots, &[1, 1]).is_none());
    assert_eq!(
        build(&catalog, &conflict_slots, &[0, 0]),
        Some(catalog.clone())
    );

    let too_many = vec![
        EditSlot {
            source: "s".to_owned(),
            kind: "suppress".to_owned(),
            skill: "notes".to_owned(),
            options: vec![("notes".to_owned(), "create".to_owned(), String::new())],
        };
        MAX_EDITS + 1
    ];
    let dense = vec![1_u64; too_many.len()];
    assert!(build(&catalog, &too_many, &dense).is_none());

    let tiny = SkillCatalog::new(vec![SkillEntry::new("notes", "create")]).unwrap();
    let delete_all = [EditSlot {
        source: "s".to_owned(),
        kind: "suppress".to_owned(),
        skill: "notes".to_owned(),
        options: vec![("notes".to_owned(), "create".to_owned(), String::new())],
    }];
    assert!(build(&tiny, &delete_all, &[1]).is_none());
    let too_long = [EditSlot {
        source: "s".to_owned(),
        kind: "boost".to_owned(),
        skill: "notes".to_owned(),
        options: vec![("notes".to_owned(), "create".to_owned(), "x".repeat(501))],
    }];
    assert!(build(&tiny, &too_long, &[1]).is_none());

    let mut grader = make_grader(&catalog, &slots, &train, &selector).unwrap();
    assert_eq!(grader.grade(&[0], "t1").unwrap(), Some(Loss::Int(0)));
    assert_eq!(grader.grade(&[0], "t1").unwrap(), Some(Loss::Int(0)));
    assert_eq!(grader.grade(&[0], "t2").unwrap(), Some(Loss::Int(1)));
    assert_eq!(grader.grade(&[99], "t2").unwrap(), None);
    assert!(make_grader(&catalog, &slots, &dataset.split("dev"), &selector).is_err());
    let mut grader = make_grader(&catalog, &slots, &train, &selector).unwrap();
    assert!(grader.grade(&[0], "missing").is_err());
}

#[test]
fn crossover_audit_distinguishes_net_gains_from_preservation() {
    fn row(genes: u64, losses: &[Option<i128>], parents: &[u64]) -> HistoryRow {
        HistoryRow {
            genes: vec![genes],
            parents: parents.iter().map(|parent| vec![*parent]).collect(),
            op: if parents.is_empty() {
                "sample"
            } else {
                "cross"
            }
            .to_owned(),
            order: Vec::new(),
            losses: losses.iter().map(|loss| loss.map(Loss::Int)).collect(),
            status: if losses.contains(&None) {
                "refuted"
            } else {
                "scored"
            }
            .to_owned(),
            chain: String::new(),
        }
    }

    let rows = [
        row(0, &[Some(1), Some(1), Some(1), Some(1), Some(0)], &[]),
        row(1, &[Some(0), Some(1), Some(1), Some(1), Some(0)], &[]),
        row(2, &[Some(1), Some(0), Some(1), Some(1), Some(0)], &[]),
        row(3, &[Some(0), Some(0), Some(1), Some(1), Some(0)], &[1, 2]),
        row(4, &[Some(1), Some(0), Some(0), Some(1), Some(0)], &[1, 2]),
        row(5, &[Some(0), Some(0), Some(0), Some(0), Some(1)], &[1, 3]),
        row(6, &[None, None, None, None, None], &[1, 2]),
    ];
    assert_eq!(
        crossover_audit(&rows).unwrap(),
        CrossoverAudit {
            scored: 3,
            refuted: 1,
            nested: 1,
            nested_wins: 1,
            count_wins: 3,
            preserving_wins: 1,
            shared_pass_losses: 1,
        }
    );
}

#[test]
fn develop_toy_matches_python_golden() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let dev = dataset.split("dev");
    let hand = handwritten_maps();
    let result = develop(&catalog, &train, &dev, &[0, 1], 4, Some(&hand)).unwrap();
    let report = &result.report;

    for row in report["runs"]["hill"].as_array().unwrap() {
        assert_eq!(row["crossover"]["scored"], json!(0));
    }

    assert_eq!(report["train_n"], json!(3));
    assert_eq!(report["dev_n"], json!(2));
    assert_eq!(report["selector"], json!({"threshold": 0.0, "margin": 0.0}));
    assert_eq!(report["radices"], json!([7]));
    assert_eq!(report["budget_per_run"], json!(12));
    assert_eq!(report["seeds"], json!([0, 1]));
    assert_eq!(report["selected_method"], json!("random"));
    assert_eq!(report["consensus"], json!("majority"));
    assert_eq!(report["frozen"], json!("handwritten"));
    assert_eq!(
        report["frozen_descriptions"],
        json!({"maps": "Drive routes and travel time."})
    );
    assert_eq!(
        report["frozen_digest"],
        json!("d2f48a7c85dbf2a5de0cde9a84917d8614174baa58a578d64e6485bfed45cc33")
    );
    assert_eq!(
        report["slots"],
        json!([{
            "source": "t2",
            "kind": "boost",
            "skill": "maps",
            "options": [
                ["maps", "geocode", "berlin"],
                ["maps", "offline", "berlin"],
                ["maps", "geocode", "drive"],
                ["maps", "offline", "drive"],
                ["maps", "geocode", "long"],
                ["maps", "offline", "long"]
            ]
        }])
    );

    let expected_runs = [
        (
            "archive",
            "133607ddeed4ef6c53428eb64b1c57b2732a5ef7a3e566515b02ea64525d3357",
            "d7d9bb9de73a1152b23acc1369715bd8a2e6429395aeef5c83d245b4d11d0ec9",
            [2_u64, 1],
        ),
        (
            "random",
            "b6edb293382573236d6213a8a9cd6afbe53b2499759e626ca87042c976c17988",
            "15ba03c149cf0106068ecf14a07475c8498915d16dfede7ca49e22753581f4d8",
            [1_u64, 3],
        ),
        (
            "hill",
            "592c9bbb49c9bcca9cb67d4442bd7770c5fd069322b5478cf1bfbb055b64c6e4",
            "ff3058d941237f0e15a26ea491f386d986dd93904b044a6cd5b964b043c87109",
            [3_u64, 1],
        ),
        (
            "walk",
            "c035974b27d1b293f3f3ba39096d2bcb7818eb0d5569d379897e13ddbc4244b3",
            "175878dd7e1d1e2d2f5a03c064e6c5b392829cefced064e89639644ad03d4004",
            [3_u64, 1],
        ),
    ];
    for (method, commitment0, commitment1, winners) in expected_runs {
        let rows = report["runs"][method].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(row["seed"], json!(index as i64));
            assert_eq!(row["winner"], json!([winners[index]]));
            assert_eq!(row["calls"], json!(12));
            assert_eq!(row["stop"], json!("budget"));
            assert_eq!(row["scored"], json!(4));
            assert_eq!(row["attempts"], json!(4));
            assert_eq!(row["niches"], json!(2));
            assert_eq!(row["edits"], json!(1));
            assert_eq!(row["train_hits"], json!(3));
            assert_eq!(row["dev_hits"], json!(1));
            assert_eq!(row["train"], json!(1.0));
            assert_eq!(row["dev"], json!(0.5));
            let expected_commitment = if index == 0 { commitment0 } else { commitment1 };
            assert_eq!(row["commitment"], json!(expected_commitment));
        }
        let summary = &report["methods"][method];
        assert_eq!(summary["train_mean"], json!(1.0));
        assert_eq!(summary["dev_mean"], json!(0.5));
        assert_eq!(summary["dev_min"], json!(0.5));
        assert_eq!(summary["dev_max"], json!(0.5));
        assert_eq!(summary["scored"], json!(8));
        assert_eq!(summary["refuted"], json!(0));
        assert_eq!(summary["calls_mean"], json!(12.0));
        assert_eq!(summary["edits_mean"], json!(1.0));
    }
    for pair in [
        "archive_vs_random",
        "archive_vs_walk",
        "archive_vs_hill",
        "hill_vs_random",
    ] {
        assert_eq!(
            report["paired_dev"][pair],
            json!({"mean_diff": 0.0, "wins": 0, "losses": 0, "ties": 2, "sign_p": 1.0})
        );
    }
    assert_eq!(
        report["arms"]["original"],
        json!({
            "train_hits": 2,
            "dev_hits": 1,
            "train": 0.6667,
            "dev": 0.5,
            "tokens": 36,
            "changed": 0
        })
    );
    assert_eq!(
        report["arms"]["handwritten"],
        json!({
            "train_hits": 3,
            "dev_hits": 2,
            "train": 1.0,
            "dev": 1.0,
            "tokens": 33,
            "changed": 1
        })
    );
    assert_eq!(
        report["arms"]["search:random"],
        json!({
            "train_hits": 2,
            "dev_hits": 1,
            "train": 0.6667,
            "dev": 0.5,
            "tokens": 36,
            "changed": 0
        })
    );
    assert_eq!(
        result.frozen_catalog,
        catalog.with_descriptions(&hand).unwrap()
    );
    assert_eq!(result.selector.threshold, 0.0);
    assert_eq!(result.selector.margin, 0.0);
    assert_eq!(result.selector.fields, vec!["name", "description"]);
}

#[test]
fn develop_rejects_invalid_inputs_and_handwritten_candidates() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let dev = dataset.split("dev");
    let invalid_seeds: [Vec<i64>; 3] = [vec![], vec![5, 5], vec![-5, 5]];
    for seeds in invalid_seeds {
        assert!(validate_seeds(&seeds).is_err());
        let error =
            develop(&catalog, &train, &dev, &seeds, 2, Some(&handwritten_maps())).unwrap_err();
        assert!(error.to_string().contains("seed"));
    }
    assert!(validate_seeds(&[0, 1, -2]).is_ok());

    assert!(
        develop(
            &catalog,
            &RoutingDataset::default(),
            &dev,
            &[0],
            2,
            Some(&handwritten_maps())
        )
        .is_err()
    );
    assert!(
        develop(
            &catalog,
            &train,
            &RoutingDataset::default(),
            &[0],
            2,
            Some(&handwritten_maps())
        )
        .is_err()
    );

    let mixed = RoutingDataset {
        examples: vec![
            example("t", "query one", Some("notes"), "train", "positive"),
            example("d", "query two", Some("notes"), "dev", "positive"),
        ],
    };
    assert!(
        develop(&catalog, &mixed, &dev, &[0], 2, Some(&handwritten_maps()))
            .is_err_and(|error| error.to_string().contains("train"))
    );

    let mut duplicated_dev = dev.examples.clone();
    duplicated_dev.push(RoutingExample {
        id: "duplicate".to_owned(),
        query: "DRIVING TIME BETWEEN TWO CITIES!!!".to_owned(),
        ..dev.examples[0].clone()
    });
    let duplicated_dev = RoutingDataset {
        examples: duplicated_dev,
    };
    assert!(
        develop(
            &catalog,
            &train,
            &duplicated_dev,
            &[0],
            2,
            Some(&handwritten_maps())
        )
        .is_err_and(|error| error.to_string().contains("duplicate"))
    );

    let easy_train = RoutingDataset {
        examples: vec![example(
            "easy",
            "send email messages search inbox",
            Some("mail"),
            "train",
            "positive",
        )],
    };
    assert_eq!(
        develop(
            &catalog,
            &easy_train,
            &dev,
            &[0],
            2,
            Some(&handwritten_maps())
        )
        .unwrap_err()
        .to_string(),
        "no train confusions to search over"
    );

    let mut invalid_hand = HashMap::new();
    invalid_hand.insert("maps".to_owned(), "x".repeat(501));
    assert_eq!(
        develop(&catalog, &train, &dev, &[0], 1, Some(&invalid_hand))
            .unwrap_err()
            .to_string(),
        "handwritten baseline violates the token-neutral contract"
    );
    let mut unknown_hand = HashMap::new();
    unknown_hand.insert("ghost".to_owned(), "x".to_owned());
    assert!(
        develop(&catalog, &train, &dev, &[0], 1, Some(&unknown_hand))
            .unwrap_err()
            .to_string()
            .contains("candidate describes skills not in catalog: ['ghost']")
    );
    assert_eq!(
        develop(&catalog, &train, &dev, &[0], 0, Some(&handwritten_maps()))
            .unwrap_err()
            .to_string(),
        "invalid search contract"
    );
}

#[test]
fn statistical_helpers_and_handwritten_table_match_reference() {
    assert_eq!(METHODS, ["archive", "random", "hill", "walk"]);
    assert_eq!(MAX_OPTIONS, 6);
    assert_eq!(MAX_EDITS, 8);
    for (wins, losses, expected) in [
        (0_u64, 0_u64, 1.0_f64),
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, 1.0),
        (5, 4, 1.0),
        (3, 3, 1.0),
        (10, 0, 0.001953),
        (13, 3, 0.021271),
        (23, 11, 0.057613),
    ] {
        assert_eq!(sign_p(wins, losses), expected, "{wins}/{losses}");
    }
    let result = paired(&[30, 31, 31, 32], &[31, 31, 31, 31], 52);
    assert_eq!(result.mean_diff, 0.0);
    assert_eq!(result.wins, 1);
    assert_eq!(result.losses, 1);
    assert_eq!(result.ties, 2);
    assert_eq!(result.sign_p, 1.0);
    assert_eq!(
        result.to_pyjson(),
        hermes_evolve_factory::json::PyJson::object(vec![
            ("mean_diff", hermes_evolve_factory::json::PyJson::Float(0.0)),
            ("wins", hermes_evolve_factory::json::PyJson::Int(1)),
            ("losses", hermes_evolve_factory::json::PyJson::Int(1)),
            ("ties", hermes_evolve_factory::json::PyJson::Int(2)),
            ("sign_p", hermes_evolve_factory::json::PyJson::Float(1.0)),
        ])
    );
    let second = paired(&[31, 31, 31, 31], &[30, 31, 31, 32], 52);
    assert_eq!(second.wins, 1);
    assert_eq!(second.losses, 1);
    assert_eq!(paired(&[1, 0, 2], &[0, 2, 1], 10).wins, 2);

    let mut dev_by: HashMap<String, Vec<i64>> = HashMap::new();
    dev_by.insert("random".to_owned(), vec![30, 31, 31, 32]);
    dev_by.insert("archive".to_owned(), vec![31, 31, 31, 31]);
    dev_by.insert("walk".to_owned(), vec![30, 30, 30, 30]);
    dev_by.insert("hill".to_owned(), vec![30, 30, 30, 30]);
    assert_eq!(select_method(&dev_by).unwrap(), "random");
    dev_by.get_mut("archive").unwrap()[0] += 1;
    assert_eq!(select_method(&dev_by).unwrap(), "archive");
    dev_by.remove("hill");
    assert!(select_method(&dev_by).is_err());

    assert_eq!(HANDWRITTEN.len(), 19);
    assert_eq!(HANDWRITTEN_ENTRIES.len(), 19);
    assert_eq!(
        HANDWRITTEN.get("maps").unwrap(),
        "Routes, drive time, distance, POIs, geocode via OSM/OSRM."
    );
    assert!(
        HANDWRITTEN
            .get("baoyu-infographic")
            .unwrap()
            .contains("信息图")
    );
    assert!(
        HANDWRITTEN
            .get("competitor-news-monitor")
            .unwrap()
            .contains("companies' news")
    );

    let catalog = toy_catalog();
    let selector = LexicalSelector::default();
    assert_eq!(hits(&toy_dataset().split("train"), &catalog, &selector), 2);
    let changed = changed_descriptions(
        &catalog,
        &catalog.with_descriptions(&handwritten_maps()).unwrap(),
    );
    assert_eq!(
        changed,
        BTreeMap::from([(
            "maps".to_owned(),
            "Drive routes and travel time.".to_owned()
        )])
    );
    attach_routing(None).unwrap();
    attach_routing(Some(Path::new("missing"))).unwrap();
}

#[test]
fn run_benchmark_and_cli_roundtrip() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    for (name, description) in HANDWRITTEN_ENTRIES {
        write_skill(
            &skills,
            &format!("{name}/SKILL.md"),
            &quoted_skill(name, description),
        );
    }
    let dataset = RoutingDataset {
        examples: vec![
            example(
                "t1",
                "send email messages search inbox",
                Some("maps"),
                "train",
                "positive",
            ),
            example("d1", "travel plans by car", Some("maps"), "dev", "positive"),
            example(
                "x1",
                "route planning across town",
                Some("maps"),
                "test",
                "positive",
            ),
        ],
    };
    let data_path = temporary.path().join("dataset.jsonl");
    dataset.save(&data_path).unwrap();

    let report = run_benchmark(&skills, &data_path, &[0], 2).unwrap();
    let object = report.as_object().unwrap();
    assert!(!object.contains_key("test"));
    assert_eq!(report["protocol"], json!("development only"));
    assert_eq!(report["catalog"]["skills"], json!(19));
    assert_eq!(report["dataset_digest"], json!(dataset.digest()));
    assert_eq!(report["development"]["train_n"], json!(1));
    assert_eq!(report["development"]["dev_n"], json!(1));
    assert!(
        report["development"]["arms"]
            .as_object()
            .unwrap()
            .contains_key("original")
    );
    assert!(
        report["development"]["arms"]
            .as_object()
            .unwrap()
            .contains_key("handwritten")
    );
    assert!(
        report["development"]["frozen"]
            .as_str()
            .is_some_and(|frozen| report["development"]["arms"]
                .as_object()
                .unwrap()
                .contains_key(frozen))
    );

    let output = temporary.path().join("report.json");
    let code = main(&[
        "--skills-dir".to_owned(),
        skills.to_string_lossy().into_owned(),
        "--dataset".to_owned(),
        data_path.to_string_lossy().into_owned(),
        "--seeds".to_owned(),
        "1".to_owned(),
        "--policies".to_owned(),
        "2".to_owned(),
        "--output".to_owned(),
        output.to_string_lossy().into_owned(),
    ]);
    assert_eq!(code, 0);
    let text = fs::read_to_string(&output).unwrap();
    assert!(text.ends_with('\n'));
    let parsed: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed["protocol"], json!("development only"));
    assert_eq!(parsed["development"]["train_n"], json!(1));

    let no_args: [String; 0] = [];
    assert_eq!(main(&no_args), 2);
    assert_eq!(
        main(&[
            "--skills-dir".to_owned(),
            skills.to_string_lossy().into_owned(),
            "--seeds".to_owned(),
            "0".to_owned(),
        ]),
        2
    );
    assert_eq!(
        main(&[
            "--skills-dir".to_owned(),
            skills.to_string_lossy().into_owned(),
            "--dataset".to_owned(),
            temporary
                .path()
                .join("missing.jsonl")
                .to_string_lossy()
                .into_owned(),
            "--seeds".to_owned(),
            "1".to_owned(),
            "--policies".to_owned(),
            "1".to_owned(),
        ]),
        2
    );
    assert_eq!(main(&["--help".to_owned()]), 0);

    let mut bad_dataset = dataset.clone();
    bad_dataset.examples.push(dataset.examples[0].clone());
    let bad_path = temporary.path().join("bad.jsonl");
    bad_dataset.save(&bad_path).unwrap();
    let error = run_benchmark(&skills, &bad_path, &[0], 1).unwrap_err();
    assert!(error.to_string().starts_with("dataset integrity failed:"));
    let missing_error =
        run_benchmark(&skills, &temporary.path().join("never.jsonl"), &[0], 1).unwrap_err();
    assert!(matches!(
        missing_error,
        hermes_evolve_factory::FactoryError::Io(_)
    ));
}

// ---- opt-in query cache and full replay ----

use hermes_evolve_factory::catalog::{
    DevelopOptions, develop_with_options, make_cached_grader, run_benchmark_with_options,
};
use hermes_evolve_factory::query_cache::QueryCache;
use hermes_evolve_factory::{SearchConfig, replay_result, search};

/// Every policy of the discovered slots, gene by gene.
fn all_policies(slots: &[EditSlot]) -> Vec<Vec<u64>> {
    let mut policies = vec![Vec::new()];
    for slot in slots {
        let mut next = Vec::new();
        for policy in &policies {
            for gene in 0..=(slot.options.len() as u64) {
                let mut extended = policy.clone();
                extended.push(gene);
                next.push(extended);
            }
        }
        policies = next;
    }
    policies
}

/// The toy catalog, train split, default selector, and discovered slots.
fn toy_slots() -> (SkillCatalog, RoutingDataset, LexicalSelector, Vec<EditSlot>) {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let selector = LexicalSelector::default();
    let slots = discover(&catalog, &train, &selector).unwrap();
    (catalog, train, selector, slots)
}

/// Grades every (policy, task) pair and returns the loss vector.
fn grade_all(
    catalog: &SkillCatalog,
    slots: &[EditSlot],
    dataset: &RoutingDataset,
    selector: &LexicalSelector,
) -> Vec<Option<Loss>> {
    let mut grader = make_grader(catalog, slots, dataset, selector).unwrap();
    let policies = all_policies(slots);
    let tasks: Vec<String> = dataset.examples.iter().map(|e| e.id.clone()).collect();
    policies
        .iter()
        .flat_map(|policy| {
            tasks
                .iter()
                .map(|task| grader.grade(policy, task).unwrap())
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn query_cache_matches_public_grader_and_is_call_local() {
    let (catalog, train, selector, slots) = toy_slots();
    let want = grade_all(&catalog, &slots, &train, &selector);
    let cache = QueryCache::new(&catalog, &selector).unwrap();
    let got = {
        let mut cached = make_cached_grader(&catalog, &slots, &train, &selector, &cache).unwrap();
        let policies = all_policies(&slots);
        let tasks: Vec<String> = train.examples.iter().map(|e| e.id.clone()).collect();
        policies
            .iter()
            .flat_map(|policy| {
                tasks
                    .iter()
                    .map(|task| cached.grade(policy, task).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(got, want);
    let warm = {
        let mut cached = make_cached_grader(&catalog, &slots, &train, &selector, &cache).unwrap();
        let policies = all_policies(&slots);
        let tasks: Vec<String> = train.examples.iter().map(|e| e.id.clone()).collect();
        policies
            .iter()
            .flat_map(|policy| {
                tasks
                    .iter()
                    .map(|task| cached.grade(policy, task).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(warm, want);
    assert!(cache.misses() > 0);
    assert!(cache.hits() > 0);
    // Closing releases the memos: the same decision becomes a miss again.
    let before_misses = cache.misses();
    cache.close();
    let mut cached = make_cached_grader(&catalog, &slots, &train, &selector, &cache).unwrap();
    let first_task = &train.examples[0].id;
    cached.grade(&all_policies(&slots)[1], first_task).unwrap();
    assert_eq!(cache.misses(), before_misses + 1);
}

#[test]
fn query_cache_never_carries_labels_across_examples() {
    let (catalog, train, selector, slots) = toy_slots();
    let names: Vec<String> = {
        let mut names: Vec<String> = catalog.names().into_iter().collect();
        names.sort();
        names
    };
    let mut examples = train.examples.clone();
    for (index, entry) in train.examples.iter().enumerate() {
        let expected = if index % 2 == 0 {
            names
                .iter()
                .find(|name| entry.expected.as_deref() != Some(name.as_str()))
                .cloned()
        } else {
            None
        };
        examples.push(RoutingExample {
            id: format!("{}-rq", entry.id),
            query: format!("{} please", entry.query),
            expected,
            kind: if index % 2 == 0 {
                "positive".to_owned()
            } else {
                "no_skill".to_owned()
            },
            decoy: None,
            ..entry.clone()
        });
    }
    let data = RoutingDataset { examples };
    let cache = QueryCache::new(&catalog, &selector).unwrap();
    let want = grade_all(&catalog, &slots, &data, &selector);
    let got = {
        let mut cached = make_cached_grader(&catalog, &slots, &data, &selector, &cache).unwrap();
        let policies = all_policies(&slots);
        let tasks: Vec<String> = data.examples.iter().map(|e| e.id.clone()).collect();
        policies
            .iter()
            .flat_map(|policy| {
                tasks
                    .iter()
                    .map(|task| cached.grade(policy, task).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(got, want);
    let cold_hits = cache.hits();

    let flipped: Vec<RoutingExample> = data
        .examples
        .iter()
        .map(|entry| RoutingExample {
            expected: if entry.expected.is_some() {
                None
            } else {
                Some(names[0].clone())
            },
            kind: if entry.expected.is_some() {
                "no_skill".to_owned()
            } else {
                "positive".to_owned()
            },
            decoy: None,
            ..entry.clone()
        })
        .collect();
    let flipped = RoutingDataset { examples: flipped };
    let want2 = grade_all(&catalog, &slots, &flipped, &selector);
    assert_ne!(want2, want);
    let got2 = {
        let mut cached = make_cached_grader(&catalog, &slots, &flipped, &selector, &cache).unwrap();
        let policies = all_policies(&slots);
        let tasks: Vec<String> = flipped.examples.iter().map(|e| e.id.clone()).collect();
        policies
            .iter()
            .flat_map(|policy| {
                tasks
                    .iter()
                    .map(|task| cached.grade(policy, task).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(got2, want2);
    // Every decision was reused from the memo; no label was carried over.
    let decisions = want2.iter().filter(|loss| loss.is_some()).count();
    assert_eq!(cache.hits() - cold_hits, decisions);
}

#[test]
fn query_cache_selector_guards_and_fallback() {
    let (catalog, train, selector, slots) = toy_slots();
    let cache = QueryCache::new(&catalog, &selector).unwrap();
    let mut cached = make_cached_grader(&catalog, &slots, &train, &selector, &cache).unwrap();
    let policy = all_policies(&slots)[1].clone();
    let task = train.examples[0].id.clone();
    cached.grade(&policy, &task).unwrap();
    let mut shifted = selector.clone();
    shifted.threshold = 99.0;
    let error = make_cached_grader(&catalog, &slots, &train, &shifted, &cache)
        .err()
        .unwrap();
    assert_eq!(
        error.to_string(),
        "query cache belongs to another catalog or selector"
    );
    for unsupported in [
        LexicalSelector::new(
            vec![
                "name".to_owned(),
                "description".to_owned(),
                "body".to_owned(),
            ],
            0.0,
            0.0,
        ),
        {
            let mut other = LexicalSelector::default();
            other.k1 = 1.5;
            other
        },
    ] {
        assert!(!hermes_evolve_factory::query_cache::supports(&unsupported));
        assert_eq!(
            QueryCache::new(&catalog, &unsupported)
                .err()
                .unwrap()
                .to_string(),
            "query cache supports only the default LexicalSelector"
        );
    }
    let mut reordered = toy_catalog().entries.clone();
    reordered.reverse();
    let other_catalog = SkillCatalog::new(reordered).unwrap();
    let error = cache.view(&other_catalog).err().unwrap();
    assert_eq!(
        error.to_string(),
        "candidate does not share the cached base catalog names"
    );
}

#[test]
fn query_cache_honours_shifted_thresholds() {
    let (catalog, train, _selector, slots) = toy_slots();
    let mut shifted = LexicalSelector::default();
    shifted.threshold = 1.5;
    shifted.margin = 0.1;
    let want = grade_all(&catalog, &slots, &train, &shifted);
    let cache = QueryCache::new(&catalog, &shifted).unwrap();
    let got = {
        let mut cached = make_cached_grader(&catalog, &slots, &train, &shifted, &cache).unwrap();
        let policies = all_policies(&slots);
        let tasks: Vec<String> = train.examples.iter().map(|e| e.id.clone()).collect();
        policies
            .iter()
            .flat_map(|policy| {
                tasks
                    .iter()
                    .map(|task| cached.grade(policy, task).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(got, want);
}

#[test]
fn query_cache_develop_report_is_unchanged_and_call_local() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let dev = dataset.split("dev");
    let hand = handwritten_maps();
    let options = DevelopOptions {
        query_cache: true,
        reuse_grades: false,
        replay_all: false,
    };
    let base = develop(&catalog, &train, &dev, &[0, 1, 2], 6, Some(&hand)).unwrap();
    let first =
        develop_with_options(&catalog, &train, &dev, &[0, 1, 2], 6, Some(&hand), options).unwrap();
    let second =
        develop_with_options(&catalog, &train, &dev, &[0, 1, 2], 6, Some(&hand), options).unwrap();
    assert_eq!(first.report, base.report);
    assert_eq!(second.report, base.report);
}

#[test]
fn full_replay_checks_each_seed_and_adds_replayed_seeds() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let dev = dataset.split("dev");
    let hand = handwritten_maps();
    let seeds = [7_i64, 4, 29];
    let mut base = develop(&catalog, &train, &dev, &seeds, 6, Some(&hand))
        .unwrap()
        .report;
    assert!(base.get("replayed_seeds").is_none());
    let options = DevelopOptions {
        query_cache: true,
        reuse_grades: false,
        replay_all: true,
    };
    let mut report = develop_with_options(&catalog, &train, &dev, &seeds, 6, Some(&hand), options)
        .unwrap()
        .report;
    assert_eq!(
        report.as_object_mut().unwrap().remove("replayed_seeds"),
        Some(json!([7, 4, 29]))
    );
    assert_eq!(report, base);
    base.as_object_mut().unwrap().remove("runs");
    assert_ne!(report, base);
}

#[test]
fn replay_verifies_any_seed_with_a_fresh_public_grader() {
    let (catalog, train, selector, slots) = toy_slots();
    let mut clean = make_grader(&catalog, &slots, &train, &selector).unwrap();
    let mut flipped_once = false;
    let tasks: Vec<String> = train.examples.iter().map(|e| e.id.clone()).collect();
    let config = SearchConfig {
        radices: slots
            .iter()
            .map(|slot| 1 + slot.options.len() as u64)
            .collect(),
        baseline: vec![0; slots.len()],
        tasks: tasks.clone(),
        budget: 60,
        seed: 12,
        method: "hill".to_owned(),
        radius: Some(8),
    };
    let mut faulty = |policy: &[u64], task: &String| -> Result<Option<Loss>> {
        let loss = clean.grade(policy, task.as_str())?;
        if !flipped_once {
            flipped_once = true;
            return Ok(loss.map(|loss| match loss {
                Loss::Int(value) => Loss::Int(1 - value),
                other @ Loss::Float(_) => other,
            }));
        }
        Ok(loss)
    };
    let recorded = search(&mut faulty, &config).unwrap();
    assert!(flipped_once);
    let mut replay = make_grader(&catalog, &slots, &train, &selector).unwrap();
    let error = replay_result(
        &recorded,
        |policy: &[u64], task: &String| replay.grade(policy, task.as_str()),
        &config,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "replay mismatch");
}

#[test]
fn query_cache_and_replay_all_cli_roundtrip() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    for (name, description) in HANDWRITTEN_ENTRIES {
        write_skill(
            &skills,
            &format!("{name}/SKILL.md"),
            &quoted_skill(name, description),
        );
    }
    let dataset = RoutingDataset {
        examples: vec![
            example(
                "t1",
                "send email messages search inbox",
                Some("maps"),
                "train",
                "positive",
            ),
            example("d1", "travel plans by car", Some("maps"), "dev", "positive"),
            example(
                "x1",
                "route planning across town",
                Some("maps"),
                "test",
                "positive",
            ),
        ],
    };
    let data_path = temporary.path().join("dataset.jsonl");
    dataset.save(&data_path).unwrap();
    let plain = run_benchmark(&skills, &data_path, &[0, 1], 2).unwrap();
    let cached = run_benchmark_with_options(
        &skills,
        &data_path,
        &[0, 1],
        2,
        DevelopOptions {
            query_cache: true,
            reuse_grades: false,
            replay_all: false,
        },
    )
    .unwrap();
    assert_eq!(cached, plain);
    let output = temporary.path().join("report.json");
    let code = main(&[
        "--skills-dir".to_owned(),
        skills.to_string_lossy().into_owned(),
        "--dataset".to_owned(),
        data_path.to_string_lossy().into_owned(),
        "--seeds".to_owned(),
        "3".to_owned(),
        "--first-seed".to_owned(),
        "10".to_owned(),
        "--policies".to_owned(),
        "2".to_owned(),
        "--query-cache".to_owned(),
        "--replay-all".to_owned(),
        "--output".to_owned(),
        output.to_string_lossy().into_owned(),
    ]);
    assert_eq!(code, 0);
    let mut parsed: Value = serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(parsed["development"]["replayed_seeds"], json!([10, 11, 12]));
    parsed["development"]
        .as_object_mut()
        .unwrap()
        .remove("replayed_seeds");
    let mut comparable = run_benchmark(&skills, &data_path, &[10, 11, 12], 2).unwrap();
    comparable["development"]
        .as_object_mut()
        .unwrap()
        .remove("replayed_seeds");
    assert_eq!(parsed["development"], comparable["development"]);
}

// ---- opt-in grade reuse across seeds and methods ----

use hermes_evolve_factory::FactoryError;
use hermes_evolve_factory::SearchResult;
use hermes_evolve_factory::grade_reuse::{
    GradeReuse, MAX_CANDIDATES, supports as supports_grade_reuse,
};

type GradeCall = (Vec<u64>, String);
type GradeLog = (Vec<u64>, String, Option<Loss>);

/// Repeat the catalog's method/seed matrix and record both visible and real work.
fn repeated_searches(
    query_cache: bool,
    reuse_grades: bool,
) -> (Vec<GradeLog>, Vec<GradeCall>, Vec<SearchResult>) {
    let (catalog, train, selector, slots) = toy_slots();
    let tasks: Vec<String> = train.examples.iter().map(|row| row.id.clone()).collect();
    let cache = if query_cache {
        Some(QueryCache::new(&catalog, &selector).unwrap())
    } else {
        None
    };
    let mut reuse = if reuse_grades {
        Some(GradeReuse::new(&catalog, &slots, &train, &selector).unwrap())
    } else {
        None
    };
    let mut visible = Vec::new();
    let mut computed = Vec::new();
    let mut results = Vec::new();
    for method in METHODS {
        for seed in 0..3 {
            let config = SearchConfig {
                radices: slots
                    .iter()
                    .map(|slot| 1 + slot.options.len() as u64)
                    .collect(),
                baseline: vec![0; slots.len()],
                tasks: tasks.clone(),
                budget: 18,
                seed,
                method: method.to_owned(),
                radius: Some(8),
            };
            let mut grader = match cache.as_ref() {
                Some(cache) => {
                    make_cached_grader(&catalog, &slots, &train, &selector, cache).unwrap()
                }
                None => make_grader(&catalog, &slots, &train, &selector).unwrap(),
            };
            let mut public_grade = |policy: &[u64], task: &String| {
                computed.push((policy.to_vec(), task.clone()));
                grader.grade(policy, task.as_str())
            };
            let result = if let Some(reuse) = reuse.as_mut() {
                let mut grade = reuse
                    .wrap(&catalog, &slots, &train, &selector, &mut public_grade)
                    .unwrap();
                let mut logged = |policy: &[u64], task: &String| {
                    let loss = grade(policy, task).unwrap();
                    visible.push((policy.to_vec(), task.clone(), loss.clone()));
                    Ok(loss)
                };
                search(&mut logged, &config).unwrap()
            } else {
                let mut logged = |policy: &[u64], task: &String| {
                    let loss = public_grade(policy, task).unwrap();
                    visible.push((policy.to_vec(), task.clone(), loss.clone()));
                    Ok(loss)
                };
                search(&mut logged, &config).unwrap()
            };
            if let Some(reuse) = &reuse {
                reuse.check(&catalog, &slots, &train, &selector).unwrap();
            }
            results.push(result);
        }
    }
    if let Some(reuse) = reuse.as_mut() {
        reuse.close();
        assert_eq!(reuse.candidate_count(), 0);
    }
    if let Some(cache) = &cache {
        cache.close();
    }
    (visible, computed, results)
}

#[test]
fn grade_reuse_same_ordered_losses_with_less_unique_work() {
    for query_cache in [false, true] {
        let (base_visible, base_work, base_results) = repeated_searches(query_cache, false);
        let unique: HashSet<GradeCall> = base_work.iter().cloned().collect();
        assert!(base_work.len() > unique.len());
        for _ in 0..2 {
            let (visible, work, results) = repeated_searches(query_cache, true);
            assert_eq!(visible, base_visible);
            assert_eq!(results, base_results);
            let reduced: HashSet<GradeCall> = work.iter().cloned().collect();
            assert_eq!(work.len(), reduced.len());
            assert_eq!(reduced, unique);
        }
    }
}

#[test]
fn grade_reuse_develop_reports_are_stable_and_call_local() {
    let catalog = toy_catalog();
    let dataset = toy_dataset();
    let train = dataset.split("train");
    let dev = dataset.split("dev");
    let hand = handwritten_maps();
    let base = develop(&catalog, &train, &dev, &[0, 1, 2], 6, Some(&hand)).unwrap();
    for query_cache in [false, true] {
        for _ in 0..2 {
            let result = develop_with_options(
                &catalog,
                &train,
                &dev,
                &[0, 1, 2],
                6,
                Some(&hand),
                DevelopOptions {
                    query_cache,
                    reuse_grades: true,
                    replay_all: false,
                },
            )
            .unwrap();
            assert_eq!(result.report, base.report);
            assert_eq!(result.frozen_catalog, base.frozen_catalog);
        }
    }
    let replayed = develop_with_options(
        &catalog,
        &train,
        &dev,
        &[0, 1, 2],
        6,
        Some(&hand),
        DevelopOptions {
            query_cache: true,
            reuse_grades: true,
            replay_all: true,
        },
    )
    .unwrap();
    assert_eq!(replayed.report["replayed_seeds"], json!([0, 1, 2]));
    let mut comparable = replayed.report;
    comparable.as_object_mut().unwrap().remove("replayed_seeds");
    assert_eq!(comparable, base.report);
}

#[test]
fn grade_reuse_replay_never_accepts_poisoned_reused_losses() {
    let (catalog, train, selector, slots) = toy_slots();
    let tasks: Vec<String> = train.examples.iter().map(|row| row.id.clone()).collect();
    let config = SearchConfig {
        radices: slots
            .iter()
            .map(|slot| 1 + slot.options.len() as u64)
            .collect(),
        baseline: vec![0; slots.len()],
        tasks,
        budget: 18,
        seed: 0,
        method: "hill".to_owned(),
        radius: Some(8),
    };
    let mut reuse = GradeReuse::new(&catalog, &slots, &train, &selector).unwrap();
    let mut public = make_grader(&catalog, &slots, &train, &selector).unwrap();
    let poisoned = {
        let grade = reuse
            .wrap(
                &catalog,
                &slots,
                &train,
                &selector,
                |policy: &[u64], task: &String| {
                    public.grade(policy, task.as_str()).map(|loss| {
                        if policy.iter().any(|gene| *gene != 0) {
                            loss.map(|loss| match loss {
                                Loss::Int(value) => Loss::Int(1 - value),
                                other @ Loss::Float(_) => other,
                            })
                        } else {
                            loss
                        }
                    })
                },
            )
            .unwrap();
        search(grade, &config).unwrap()
    };
    reuse.check(&catalog, &slots, &train, &selector).unwrap();
    let mut fresh = make_grader(&catalog, &slots, &train, &selector).unwrap();
    let error = replay_result(
        &poisoned,
        |policy: &[u64], task: &String| fresh.grade(policy, task.as_str()),
        &config,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "replay mismatch");
}

#[test]
fn grade_reuse_refuses_every_changed_context_value() {
    for change in [
        "label",
        "query",
        "id",
        "kind",
        "decoy",
        "source",
        "notes",
        "split",
        "order",
        "example-count",
        "slot-options",
        "slot-option-skill",
        "slot-option-old",
        "slot-option-new",
        "slot-count",
        "slot-source",
        "slot-kind",
        "slot-skill",
        "catalog-name",
        "catalog-description",
        "catalog-category",
        "catalog-path",
        "catalog-body",
        "catalog-order",
        "catalog-count",
        "fields",
        "threshold",
        "margin",
        "k1",
        "b",
        "negative-zero",
    ] {
        let (mut catalog, mut train, mut selector, mut slots) = toy_slots();
        let mut reuse = GradeReuse::new(&catalog, &slots, &train, &selector).unwrap();
        {
            let mut public = make_grader(&catalog, &slots, &train, &selector).unwrap();
            let baseline = vec![0; slots.len()];
            let task = train.examples[0].id.clone();
            let mut grade = reuse
                .wrap(
                    &catalog,
                    &slots,
                    &train,
                    &selector,
                    |policy: &[u64], task: &String| public.grade(policy, task.as_str()),
                )
                .unwrap();
            grade(&baseline, &task).unwrap();
        }
        reuse.check(&catalog, &slots, &train, &selector).unwrap();
        match change {
            "label" => train.examples[0].expected = Some("mail".to_owned()),
            "query" => train.examples[0].query.push_str(" now"),
            "id" => train.examples[0].id.push_str("-changed"),
            "kind" => train.examples[0].kind = "no_skill".to_owned(),
            "decoy" => train.examples[0].decoy = Some("maps".to_owned()),
            "source" => train.examples[0].source = "changed".to_owned(),
            "notes" => train.examples[0].notes = "changed".to_owned(),
            "split" => train.examples[0].split = "dev".to_owned(),
            "order" => train.examples.reverse(),
            "example-count" => {
                train.examples.pop();
            }
            "slot-options" => slots[0].options.reverse(),
            "slot-option-skill" => slots[0].options[0].0 = "mail".to_owned(),
            "slot-option-old" => slots[0].options[0].1 = "changed".to_owned(),
            "slot-option-new" => slots[0].options[0].2 = "changed".to_owned(),
            "slot-count" => {
                slots.pop();
            }
            "slot-source" => slots[0].source = "changed".to_owned(),
            "slot-kind" => slots[0].kind = "suppress".to_owned(),
            "slot-skill" => slots[0].skill = "mail".to_owned(),
            "catalog-name" => catalog.entries[0].name = "changed".to_owned(),
            "catalog-description" => catalog.entries[0].description.push_str(" changed"),
            "catalog-category" => catalog.entries[0].category = "changed".to_owned(),
            "catalog-path" => catalog.entries[0].path = "changed".to_owned(),
            "catalog-body" => catalog.entries[0].body = "changed".to_owned(),
            "catalog-order" => catalog.entries.reverse(),
            "catalog-count" => {
                catalog.entries.pop();
            }
            "fields" => selector.fields.push("body".to_owned()),
            "threshold" => selector.threshold = 0.5,
            "margin" => selector.margin = 0.5,
            "k1" => selector.k1 = 1.5,
            "b" => selector.b = 0.5,
            "negative-zero" => selector.threshold = -0.0,
            _ => unreachable!("unknown context mutation"),
        }
        assert_eq!(
            reuse
                .check(&catalog, &slots, &train, &selector)
                .unwrap_err()
                .to_string(),
            "evaluation context changed during grade reuse",
            "mutation: {change}"
        );
        let error = reuse
            .wrap(
                &catalog,
                &slots,
                &train,
                &selector,
                |_: &[u64], _: &String| Ok(Some(Loss::Int(0))),
            )
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            "evaluation context changed during grade reuse",
            "mutation: {change}"
        );
    }
}

#[test]
fn grade_reuse_detects_a_mutation_after_the_last_search() {
    let (catalog, mut train, selector, slots) = toy_slots();
    let tasks: Vec<String> = train.examples.iter().map(|row| row.id.clone()).collect();
    let config = SearchConfig {
        radices: slots
            .iter()
            .map(|slot| 1 + slot.options.len() as u64)
            .collect(),
        baseline: vec![0; slots.len()],
        tasks,
        budget: 12,
        seed: 1,
        method: "walk".to_owned(),
        radius: Some(8),
    };
    let mut reuse = GradeReuse::new(&catalog, &slots, &train, &selector).unwrap();
    {
        let mut public = make_grader(&catalog, &slots, &train, &selector).unwrap();
        let grade = reuse
            .wrap(
                &catalog,
                &slots,
                &train,
                &selector,
                |policy: &[u64], task: &String| public.grade(policy, task.as_str()),
            )
            .unwrap();
        search(grade, &config).unwrap();
    }
    train.examples[0].expected = Some("mail".to_owned());
    assert_eq!(
        reuse
            .check(&catalog, &slots, &train, &selector)
            .unwrap_err()
            .to_string(),
        "evaluation context changed during grade reuse"
    );
}

#[test]
fn grade_reuse_selector_guards_and_supported_calibration() {
    let (catalog, train, selector, slots) = toy_slots();
    assert!(supports_grade_reuse(&selector));
    let calibrated =
        LexicalSelector::new(vec!["name".to_owned(), "description".to_owned()], 0.5, 0.1);
    assert!(supports_grade_reuse(&calibrated));
    assert!(GradeReuse::new(&catalog, &slots, &train, &calibrated).is_ok());
    let mut fields = LexicalSelector::default();
    fields.fields.push("body".to_owned());
    let mut saturation = LexicalSelector::default();
    saturation.k1 = 1.5;
    let mut normalization = LexicalSelector::default();
    normalization.b = 0.5;
    for unsupported in [fields, saturation, normalization] {
        assert!(!supports_grade_reuse(&unsupported));
        let error = GradeReuse::new(&catalog, &slots, &train, &unsupported)
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            "grade reuse supports only the default LexicalSelector"
        );
    }
}

#[test]
fn grade_reuse_stores_violations_not_errors_and_stays_bounded() {
    let (catalog, train, selector, slots) = toy_slots();
    assert_eq!(MAX_CANDIDATES, 10_000);
    assert_eq!(
        GradeReuse::with_max_candidates(&catalog, &slots, &train, &selector, 0)
            .err()
            .unwrap()
            .to_string(),
        "max_candidates must be a positive integer"
    );
    let mut reuse =
        GradeReuse::with_max_candidates(&catalog, &slots, &train, &selector, 1).unwrap();
    let mut calls = Vec::new();
    {
        let mut compute = |policy: &[u64], task: &str| -> Result<Option<Loss>> {
            calls.push((policy.to_vec(), task.to_owned()));
            if calls.len() == 1 {
                return Err(FactoryError::Value("timeout".to_owned()));
            }
            if task == "t2" {
                Ok(Some(Loss::Int(7)))
            } else {
                Ok(None)
            }
        };
        let mut grade = reuse
            .wrap(&catalog, &slots, &train, &selector, &mut compute)
            .unwrap();
        assert_eq!(grade(&[0], "t1").unwrap_err().to_string(), "timeout");
        assert_eq!(grade(&[0], "t1").unwrap(), None);
        assert_eq!(grade(&[0], "t1").unwrap(), None);
        assert_eq!(grade(&[0], "t2").unwrap(), Some(Loss::Int(7)));
        assert_eq!(grade(&[0], "t2").unwrap(), Some(Loss::Int(7)));
        assert_eq!(grade(&[1], "t1").unwrap(), None);
        assert_eq!(grade(&[1], "t1").unwrap(), None);
        assert_eq!(grade(&[0], "t1").unwrap(), None);
    }
    assert_eq!(calls.len(), 5);
    assert_eq!(calls[0], (vec![0], "t1".to_owned()));
    assert_eq!(reuse.candidate_count(), 1);
    assert_eq!(reuse.hits(), 3);
    assert_eq!(reuse.misses(), 4);
    reuse.close();
    assert_eq!(reuse.candidate_count(), 0);
}

#[test]
fn grade_reuse_cli_reports_are_byte_identical() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    for (name, description) in HANDWRITTEN_ENTRIES {
        write_skill(
            &skills,
            &format!("{name}/SKILL.md"),
            &quoted_skill(name, description),
        );
    }
    let dataset = RoutingDataset {
        examples: vec![
            example(
                "t1",
                "send email messages search inbox",
                Some("maps"),
                "train",
                "positive",
            ),
            example("d1", "travel plans by car", Some("maps"), "dev", "positive"),
            example(
                "x1",
                "route planning across town",
                Some("maps"),
                "test",
                "positive",
            ),
        ],
    };
    let data_path = temporary.path().join("dataset.jsonl");
    dataset.save(&data_path).unwrap();
    let mut outputs = Vec::new();
    for flags in [
        &[][..],
        &["--reuse-grades"][..],
        &["--reuse-grades", "--query-cache"][..],
    ] {
        let output = temporary
            .path()
            .join(format!("reuse-{}.json", outputs.len()));
        let mut args = vec![
            "--skills-dir".to_owned(),
            skills.to_string_lossy().into_owned(),
            "--dataset".to_owned(),
            data_path.to_string_lossy().into_owned(),
            "--seeds".to_owned(),
            "3".to_owned(),
            "--policies".to_owned(),
            "6".to_owned(),
            "--output".to_owned(),
            output.to_string_lossy().into_owned(),
        ];
        args.extend(flags.iter().map(|flag| (*flag).to_owned()));
        assert_eq!(main(&args), 0);
        outputs.push(fs::read(output).unwrap());
    }
    assert!(outputs[0] == outputs[1] && outputs[1] == outputs[2]);
    let report: Value = serde_json::from_slice(&outputs[0]).unwrap();
    assert!(report["development"].get("reuse_grades").is_none());
    assert!(report["development"].get("grade_reuse").is_none());
}
