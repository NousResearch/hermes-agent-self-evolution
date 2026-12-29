//! Contracts for confirmation-label sensitivity and its exact search bounds.

#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_verification::attempt_ledger::Cell;
use hermes_evolve_verification::content_placebo::ARMS;
use hermes_evolve_verification::label_sensitivity::{
    GRID, SensitivityOptions, run_with_output as sensitivity_run, sensitivity,
    sensitivity_with_options,
};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Map, Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
type Labels = BTreeMap<Cell, bool>;

#[cfg(unix)]
fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn small(families: &Value, points: i64) -> (Value, Labels) {
    small_with_repeats(families, points, 1)
}

fn small_with_repeats(families: &Value, points: i64, repeats: i64) -> (Value, Labels) {
    let plan = json!({
        "tasks_sha256": "a".repeat(64),
        "grader_sha256": "b".repeat(64),
        "settings_sha256": "c".repeat(64),
        "matched_sha256": "d".repeat(64),
        "base_sha256": "e".repeat(64),
        "arms": {
            "learned": "1".repeat(64),
            "unrelated": "2".repeat(64),
            "reminder": "3".repeat(64),
            "absent": Value::Null,
        },
        "terms": ["CONTRIBUTING.md", "changelog"],
        "learned_from": ["seen"],
        "families": families,
        "repeats": repeats,
        "max_requests": 20,
        "max_attempts": 3,
        "min_gain_points": points,
        "attempt_ledger": true,
    });
    let mut labels = BTreeMap::new();
    for arm in ARMS {
        for members in plan["families"].as_object().into_iter().flatten() {
            for (task, variants) in members.1.as_object().into_iter().flatten() {
                for variant in variants.as_array().into_iter().flatten() {
                    for repeat in 0..repeats {
                        let variant = variant.as_str().unwrap_or_default();
                        labels.insert(
                            (arm.to_owned(), task.clone(), variant.to_owned(), repeat),
                            arm == "learned",
                        );
                    }
                }
            }
        }
    }
    (plan, labels)
}

fn cutoff() -> BigRational {
    BigRational::new(BigInt::from(1), BigInt::from(20))
}

fn family_panel(count: usize, variants: usize) -> Value {
    let mut families = Map::new();
    for index in 0..count {
        let mut members = Map::new();
        let names: Vec<&str> = (0..variants)
            .map(|n| if n == 0 { "a" } else { "b" })
            .collect();
        members.insert(format!("t{index}"), json!(names));
        families.insert(format!("f{index}"), Value::Object(members));
    }
    Value::Object(families)
}

#[test]
fn a_control_repeat_needs_all_its_variants_and_siblings_share_one_origin() -> TestResult<()> {
    let (plan, mut labels) = small(&family_panel(6, 2), 10);
    let units = vec![
        vec!["f0".to_owned(), "f1".to_owned()],
        vec!["f2".to_owned()],
        vec!["f3".to_owned()],
        vec!["f4".to_owned()],
        vec!["f5".to_owned()],
    ];
    let got = sensitivity(&plan, &labels, &BTreeSet::new(), Some(&units), &cutoff())?;
    assert_eq!(got["changes"], json!(1));
    assert_eq!(got["example"][0]["arm"], json!("learned"));
    assert!(!["t0", "t1"].contains(&got["example"][0]["task"].as_str().unwrap_or_default()));
    for (cell, passed) in &mut labels {
        if cell.0 == "absent" && cell.2 == "a" {
            *passed = true;
        }
    }
    assert_eq!(
        sensitivity(&plan, &labels, &BTreeSet::new(), Some(&units), &cutoff())?["changes"],
        json!(1)
    );
    Ok(())
}

#[test]
fn minimum_gain_can_be_what_breaks_first() -> TestResult<()> {
    let (plan, labels) = small(&family_panel(12, 1), 90);
    assert_eq!(
        sensitivity(&plan, &labels, &BTreeSet::new(), None, &cutoff())?["changes"],
        json!(2)
    );
    Ok(())
}

fn shown(
    plan: &Value,
    score: &BTreeMap<Cell, Option<bool>>,
    units: &[Vec<String>],
) -> TestResult<bool> {
    let against =
        hermes_evolve_verification::shared_confirmation::against(plan, score, units, &cutoff())?;
    Ok(against.as_object().is_some_and(|entries| {
        entries
            .values()
            .all(|entry| entry["shown"] == Value::Bool(true))
    }))
}

fn combinations_undo(
    plan: &Value,
    worst: &BTreeMap<Cell, Option<bool>>,
    candidates: &[Cell],
    start: usize,
    left: usize,
    chosen: &mut Vec<Cell>,
    units: &[Vec<String>],
) -> TestResult<bool> {
    if left == 0 {
        let mut flipped = worst.clone();
        for cell in chosen.iter() {
            if let Some(passed) = flipped.get_mut(cell) {
                *passed = passed.map(|passed| !passed);
            }
        }
        return Ok(!shown(plan, &flipped, units)?);
    }
    for index in start..=candidates.len() - left {
        chosen.push(candidates[index].clone());
        if combinations_undo(plan, worst, candidates, index + 1, left - 1, chosen, units)? {
            return Ok(true);
        }
        chosen.pop();
    }
    Ok(false)
}

#[test]
fn matches_enumeration_on_uneven_panels() -> TestResult<()> {
    let mut families = Map::new();
    for index in 0..6 {
        let variants = if index == 1 { 2 } else { 1 };
        let mut members = Map::new();
        for task in 0..=index % 2 {
            members.insert(
                format!("f{index}t{task}"),
                json!(
                    (0..variants)
                        .map(|n| if n == 0 { "a" } else { "b" })
                        .collect::<Vec<_>>()
                ),
            );
        }
        families.insert(format!("f{index}"), Value::Object(members));
    }
    let (plan, labels) = small(&Value::Object(families.clone()), 10);
    let units: Vec<Vec<String>> = families.keys().map(|family| vec![family.clone()]).collect();
    let lost: &[&[&str]] = &[&[], &["f1t0"], &["f3t1"], &["f5t0", "f1t1"]];
    for grid in [GRID, 1] {
        for lost in lost {
            for retried in [
                BTreeSet::new(),
                BTreeSet::from([("absent".to_owned(), "f3t0".to_owned(), "a".to_owned(), 0)]),
            ] {
                let now: Labels = labels
                    .iter()
                    .map(|(cell, passed)| {
                        (
                            cell.clone(),
                            *passed && !(cell.0 == "learned" && lost.contains(&cell.1.as_str())),
                        )
                    })
                    .collect();
                let worst: BTreeMap<Cell, Option<bool>> = now
                    .iter()
                    .map(|(cell, passed)| {
                        (
                            cell.clone(),
                            Some(if retried.contains(cell) {
                                cell.0 != "learned"
                            } else {
                                *passed
                            }),
                        )
                    })
                    .collect();
                if !shown(&plan, &worst, &units)? {
                    continue;
                }
                let candidates: Vec<Cell> = worst
                    .keys()
                    .filter(|cell| !retried.contains(*cell))
                    .cloned()
                    .collect();
                let mut brute = None;
                for count in 1..5 {
                    if combinations_undo(
                        &plan,
                        &worst,
                        &candidates,
                        0,
                        count,
                        &mut Vec::new(),
                        &units,
                    )? {
                        brute = Some(count);
                        break;
                    }
                }
                let got = sensitivity_with_options(
                    &plan,
                    &now,
                    &retried,
                    None,
                    &cutoff(),
                    SensitivityOptions {
                        grid,
                        ..SensitivityOptions::default()
                    },
                )?;
                let brute = brute.ok_or("a brute-force witness must exist on a supported panel")?;
                let low = got["at_least"].as_u64().ok_or("integer lower bound")?;
                let most = got["at_most"].as_u64().ok_or("integer upper bound")?;
                assert!(low <= brute as u64 && brute as u64 <= most, "{got}");
                if grid == GRID {
                    assert_eq!(got["changes"], json!(brute));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn bounds_instead_of_a_number_when_the_search_stops_or_p_is_sampled() -> TestResult<()> {
    let (plan, labels) = small(&family_panel(12, 1), 10);
    let exact = sensitivity(&plan, &labels, &BTreeSet::new(), None, &cutoff())?["changes"]
        .as_u64()
        .ok_or("the default search must resolve this panel")?;
    let got = sensitivity_with_options(
        &plan,
        &labels,
        &BTreeSet::new(),
        None,
        &cutoff(),
        SensitivityOptions {
            width: 0,
            ..SensitivityOptions::default()
        },
    )?;
    assert_eq!(got["changes"], Value::Null);
    let low = got["at_least"].as_u64().ok_or("integer lower bound")?;
    let most = got["at_most"].as_u64().ok_or("integer upper bound")?;
    assert!(low <= exact && exact < most, "{got}");

    let (plan, labels) = small(&family_panel(25, 1), 10);
    let got = sensitivity(&plan, &labels, &BTreeSet::new(), None, &cutoff())?;
    assert_eq!(got["changes"], Value::Null);
    assert_eq!(got["at_least"], json!(1));
    assert_eq!(got["at_most"], json!(23));
    Ok(())
}

#[test]
fn rounding_cannot_hide_an_exact_small_panel() -> TestResult<()> {
    let cases: &[(&[usize], &[usize])] = &[
        (
            &[1, 3, 4, 5, 7, 9, 11, 13, 8],
            &[1, 3, 1, 1, 2, 6, 3, 10, 8],
        ),
        (
            &[1, 3, 4, 5, 7, 9, 11, 13, 8, 6],
            &[1, 1, 3, 4, 1, 2, 7, 10, 2, 1],
        ),
    ];
    for (sizes, wins) in cases {
        let mut families = Map::new();
        for (origin, size) in sizes.iter().enumerate() {
            let mut members = Map::new();
            for task in 0..*size {
                members.insert(format!("{origin}:{task}"), json!(["v"]));
            }
            families.insert(format!("f{origin}"), Value::Object(members));
        }
        let (plan, mut labels) = small(&Value::Object(families), 10);
        for (cell, passed) in &mut labels {
            let (origin, task) = cell.1.split_once(':').ok_or("origin and task")?;
            let origin = origin.parse::<usize>()?;
            let task = task.parse::<usize>()?;
            *passed = cell.0 == "learned" && task < wins[origin];
        }
        let got = sensitivity(&plan, &labels, &BTreeSet::new(), None, &cutoff())?;
        assert_eq!(got["changes"], json!(3));
        assert_eq!(got["at_least"], json!(3));
        assert_eq!(got["at_most"], json!(3));
    }
    Ok(())
}

#[test]
fn a_large_panel_that_survives_many_changes_still_gets_a_number() -> TestResult<()> {
    let mut families = Map::new();
    for origin in 0..16 {
        let mut members = Map::new();
        for task in 0..2 {
            members.insert(format!("f{origin}t{task}"), json!(["v"]));
        }
        families.insert(format!("f{origin}"), Value::Object(members));
    }
    let (plan, labels) = small_with_repeats(&Value::Object(families), 10, 3);
    let cutoff = BigRational::new(BigInt::from(1), BigInt::from(100));
    let got = sensitivity(&plan, &labels, &BTreeSet::new(), None, &cutoff)?;
    assert_eq!(got["changes"], json!(36));
    assert_eq!(got["at_least"], json!(36));
    assert_eq!(got["at_most"], json!(36));
    assert_eq!(got["example"].as_array().map_or(0, Vec::len), 36);
    Ok(())
}

#[test]
fn cli_refuses_unknown_flags_and_wrong_argument_counts() {
    for args in [
        vec![],
        vec!["only-a-folder".to_owned()],
        vec!["one".to_owned(), "two".to_owned(), "three".to_owned()],
        vec!["one".to_owned(), "two".to_owned(), "--unknown".to_owned()],
    ] {
        let outcome = sensitivity_run(&args);
        assert_eq!(outcome.exit_code, 2);
        assert_eq!(outcome.stdout, "");
        assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));
    }
}

#[cfg(unix)]
mod campaign_tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::{Path, PathBuf};

    use hermes_evolve_verification::attempt_ledger::{self, LedgerOutcome};
    use hermes_evolve_verification::harness::sha256;
    use hermes_evolve_verification::{learned_selection, rival_confirmation, shared_confirmation};
    use serde_json::{Map, Value, json};
    use tempfile::TempDir;

    use super::{TestResult, failure, sensitivity_run};

    const NAMES: [&str; 2] = ["alpha", "beta"];
    const WORDS: [&str; 2] = ["seventy", "sixty"];
    const LEARNED_TEXT: &str = "Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under seventy characters, and add one changelog line under Unreleased for every change a user can see.";
    const UNRELATED_TEXT: &str = "Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly.";
    const REMINDER_TEXT: &str = "Read CONTRIBUTING.md before you commit.";

    fn digest(text: &str) -> String {
        sha256(text.as_bytes())
    }

    fn digest_file(path: &Path) -> TestResult<String> {
        Ok(sha256(&fs::read(path)?))
    }

    fn write_json(path: &Path, value: &Value) -> TestResult<String> {
        let text = serde_json::to_string(value)?;
        fs::write(path, &text)?;
        Ok(sha256(text.as_bytes()))
    }

    fn families(start: u64, count: u64) -> Value {
        let mut output = Map::new();
        for offset in 0..count {
            let index = start + offset;
            let mut members = Map::new();
            members.insert(format!("t{index}"), json!(["new"]));
            output.insert(format!("f{index}"), Value::Object(members));
        }
        Value::Object(output)
    }

    fn plan_value(
        ids: &BTreeMap<String, Option<String>>,
        matched_sha256: &str,
        tasks_sha256: &str,
        families: &Value,
    ) -> Value {
        let arm = |name: &str| ids.get(name).cloned().flatten();
        json!({
            "tasks_sha256": tasks_sha256,
            "grader_sha256": "b".repeat(64),
            "settings_sha256": "c".repeat(64),
            "matched_sha256": matched_sha256,
            "base_sha256": "e".repeat(64),
            "arms": {
                "learned": arm("learned"),
                "unrelated": arm("unrelated"),
                "reminder": arm("reminder"),
                "absent": Value::Null,
            },
            "terms": ["CONTRIBUTING.md", "changelog"],
            "learned_from": ["seen"],
            "families": families,
            "repeats": 1,
            "max_requests": 20,
            "max_attempts": 3,
            "min_gain_points": 10,
            "attempt_ledger": true,
        })
    }

    fn matched_plan_value(learned_sha256: &str) -> Value {
        let mut scenarios = Map::new();
        for index in 0..6_u64 {
            scenarios.insert(format!("prior-t{index}"), json!(["old", "new"]));
        }
        json!({
            "tasks_sha256": "8".repeat(64),
            "grader_sha256": "b".repeat(64),
            "settings_sha256": "c".repeat(64),
            "gate_sha256": "d".repeat(64),
            "arms": {
                "candidate": learned_sha256,
                "current": "2".repeat(64),
                "absent": Value::Null,
                "handwritten": "3".repeat(64),
            },
            "scenarios": scenarios,
        })
    }

    fn origins(first: u64, count: u64) -> Value {
        let mut family_origins = Map::new();
        family_origins.insert("seen".to_owned(), json!(["repo-seen"]));
        for index in 0..6_u64 {
            family_origins.insert(format!("f{index}"), json!([format!("repo-f{index}")]));
        }
        for offset in 0..count {
            let index = first + offset;
            family_origins.insert(format!("f{index}"), json!([format!("repo-f{index}")]));
        }
        let mut matched_origins = Map::new();
        for index in 0..6_u64 {
            matched_origins.insert(format!("prior-t{index}"), json!(["repo-prior"]));
        }
        json!({
            "families": family_origins,
            "matched_tasks": matched_origins,
        })
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Ordinary,
        Learned,
        Shared,
    }

    struct Campaign {
        root: PathBuf,
        kind: Kind,
        tasks: Vec<u64>,
        ids: BTreeMap<String, BTreeMap<String, Option<String>>>,
        manifest_pin: String,
        contract: Option<String>,
        attempts: u64,
    }

    impl Campaign {
        fn new(tmp: &Path, name: &str, first: u64, kind: Kind) -> TestResult<Self> {
            let root = tmp.join(name);
            let mut ids = BTreeMap::new();
            for (rival, word) in NAMES.into_iter().zip(WORDS) {
                let here = root.join(rival);
                fs::create_dir_all(&here)?;
                let learned = LEARNED_TEXT.replace("seventy", word);
                let learned_sha256 = digest(&learned);
                let texts = json!({
                    "learned": learned,
                    "unrelated": UNRELATED_TEXT,
                    "reminder": REMINDER_TEXT,
                });
                let mut rival_ids = BTreeMap::new();
                rival_ids.insert("learned".to_owned(), Some(learned_sha256.clone()));
                rival_ids.insert("unrelated".to_owned(), Some(digest(UNRELATED_TEXT)));
                rival_ids.insert("reminder".to_owned(), Some(digest(REMINDER_TEXT)));
                rival_ids.insert("absent".to_owned(), None);
                ids.insert(rival.to_owned(), rival_ids.clone());
                let matched_plan = matched_plan_value(&learned_sha256);
                let matched_plan_sha256 =
                    write_json(&here.join("matched-plan.json"), &matched_plan)?;
                let matched = json!({
                    "decision": "clears",
                    "plan_sha256": matched_plan_sha256,
                });
                let matched_sha256 = write_json(&here.join("matched.json"), &matched)?;
                write_json(&here.join("texts.json"), &texts)?;
                let select = plan_value(
                    &rival_ids,
                    &matched_sha256,
                    &digest("select"),
                    &families(0, 6),
                );
                let confirm = plan_value(
                    &rival_ids,
                    &matched_sha256,
                    &digest("confirm"),
                    &families(first, 6),
                );
                write_json(&here.join("select.json"), &select)?;
                write_json(&here.join("confirm.json"), &confirm)?;
            }
            let mut campaign = Self {
                root,
                kind,
                tasks: (first..first + 6).collect(),
                ids,
                manifest_pin: String::new(),
                contract: None,
                attempts: 20,
            };
            campaign.seal()?;
            Ok(campaign)
        }

        fn seal(&mut self) -> TestResult<()> {
            let mut rivals = Vec::new();
            for name in NAMES {
                let mut entry = Map::new();
                entry.insert("name".to_owned(), json!(name));
                for stage in ["select", "confirm"] {
                    let digest = digest_file(&self.root.join(name).join(format!("{stage}.json")))?;
                    entry.insert(format!("{stage}_sha256"), json!(digest));
                }
                rivals.push(Value::Object(entry));
            }
            let mut campaign = Map::new();
            campaign.insert("rivals".to_owned(), Value::Array(rivals));
            if self.kind == Kind::Shared {
                let first = self.tasks.first().copied().unwrap_or(6);
                let count = u64::try_from(self.tasks.len())?;
                campaign.insert("origins".to_owned(), origins(first, count));
            }
            self.manifest_pin =
                write_json(&self.root.join("campaign.json"), &Value::Object(campaign))?;
            match self.kind {
                Kind::Ordinary => self.contract = None,
                Kind::Learned => {
                    let contract = json!({
                        "campaign_sha256": self.manifest_pin.clone(),
                        "estimator": "learned_mean",
                    });
                    let digest = write_json(&self.root.join("learned-selection.json"), &contract)?;
                    self.contract = Some(digest);
                }
                Kind::Shared => {
                    self.write_contract(self.attempts)?;
                }
            }
            Ok(())
        }

        fn write_contract(&mut self, attempts: u64) -> TestResult<()> {
            let contract = json!({
                "campaign_sha256": self.manifest_pin.clone(),
                "promotion_attempts": attempts,
            });
            let digest = write_json(&self.root.join("shared-confirmation.json"), &contract)?;
            self.attempts = attempts;
            self.contract = Some(digest);
            Ok(())
        }

        fn contract(&self) -> String {
            self.contract.clone().unwrap_or_default()
        }

        fn key(&self) -> String {
            if self.kind == Kind::Ordinary {
                self.manifest_pin.clone()
            } else {
                self.contract()
            }
        }

        fn resize(&mut self, count: u64) -> TestResult<()> {
            for name in NAMES {
                let here = self.root.join(name);
                let old: Value =
                    serde_json::from_str(&fs::read_to_string(here.join("confirm.json"))?)?;
                let matched = old["matched_sha256"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned();
                let confirm = plan_value(
                    &self.ids[name],
                    &matched,
                    &digest("confirm"),
                    &families(6, count),
                );
                write_json(&here.join("confirm.json"), &confirm)?;
            }
            self.tasks = (6..6 + count).collect();
            self.seal()
        }
    }

    fn shell_quote(text: &str) -> String {
        format!("'{}'", text.replace('\'', "'\\''"))
    }

    fn child_script(mode: &str, artifact: &str, won: bool) -> String {
        if mode == "crash" {
            return "exit 3\n".to_owned();
        }
        let loaded = if artifact.is_empty() {
            Vec::new()
        } else {
            vec![json!(artifact)]
        };
        let passed = if mode == "null" {
            Value::Null
        } else {
            Value::Bool(won)
        };
        let payload = json!({
            "loaded": loaded,
            "base_sha256": "e".repeat(64),
            "settings_sha256": "c".repeat(64),
            "requests": 5,
            "passed": passed,
        });
        format!("printf '%s' {}\n", shell_quote(&payload.to_string()))
    }

    struct Site {
        _directory: TempDir,
        tmp: PathBuf,
    }

    impl Site {
        fn new() -> TestResult<Self> {
            let directory = TempDir::new()?;
            let tmp = directory.path().to_path_buf();
            Ok(Self {
                _directory: directory,
                tmp,
            })
        }

        fn campaign(&self, kind: Kind, name: &str) -> TestResult<Campaign> {
            Campaign::new(&self.tmp, name, 6, kind)
        }

        fn new_ledger(campaign: &Campaign, name: &str) -> LedgerOutcome {
            match campaign.kind {
                Kind::Ordinary => {
                    let here = campaign.root.join(name);
                    attempt_ledger::run_with_output(&[
                        "new".to_owned(),
                        here.join("select.jsonl").display().to_string(),
                        "--plan".to_owned(),
                        here.join("select.json").display().to_string(),
                    ])
                }
                Kind::Learned => learned_selection::run_with_output(&[
                    "new".to_owned(),
                    campaign.root.display().to_string(),
                    "--contract-sha256".to_owned(),
                    campaign.contract(),
                    "--rival".to_owned(),
                    name.to_owned(),
                ]),
                Kind::Shared => shared_confirmation::run_with_output(&[
                    "new".to_owned(),
                    campaign.root.display().to_string(),
                    "--contract-sha256".to_owned(),
                    campaign.contract(),
                    "--rival".to_owned(),
                    name.to_owned(),
                ]),
            }
        }

        fn command(campaign: &Campaign, command: &str) -> LedgerOutcome {
            match campaign.kind {
                Kind::Ordinary => rival_confirmation::run_with_output(&[
                    command.to_owned(),
                    campaign.root.display().to_string(),
                    "--campaign-sha256".to_owned(),
                    campaign.manifest_pin.clone(),
                ]),
                Kind::Learned => learned_selection::run_with_output(&[
                    command.to_owned(),
                    campaign.root.display().to_string(),
                    "--contract-sha256".to_owned(),
                    campaign.contract(),
                ]),
                Kind::Shared => shared_confirmation::run_with_output(&[
                    command.to_owned(),
                    campaign.root.display().to_string(),
                    "--contract-sha256".to_owned(),
                    campaign.contract(),
                ]),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn run_campaign(
            campaign: &Campaign,
            name: &str,
            stage: &str,
            arm: &str,
            index: u64,
            mode: &str,
            won: bool,
        ) -> LedgerOutcome {
            let artifact = campaign
                .ids
                .get(name)
                .and_then(|ids| ids.get(arm))
                .cloned()
                .flatten()
                .unwrap_or_default();
            let script = child_script(mode, &artifact, won);
            let task = format!("t{index}");
            let here = campaign.root.join(name);
            let tail = vec![
                "--arm".to_owned(),
                arm.to_owned(),
                "--task".to_owned(),
                task.clone(),
                "--variant".to_owned(),
                "new".to_owned(),
                "--repeat".to_owned(),
                "0".to_owned(),
                "--".to_owned(),
                "sh".to_owned(),
                "-c".to_owned(),
                script.clone(),
            ];
            match campaign.kind {
                Kind::Learned if stage == "select" => learned_selection::run_with_output(&[
                    "run".to_owned(),
                    campaign.root.display().to_string(),
                    "--contract-sha256".to_owned(),
                    campaign.contract(),
                    "--rival".to_owned(),
                    name.to_owned(),
                    "--task".to_owned(),
                    task,
                    "--variant".to_owned(),
                    "new".to_owned(),
                    "--repeat".to_owned(),
                    "0".to_owned(),
                    "--".to_owned(),
                    "sh".to_owned(),
                    "-c".to_owned(),
                    script,
                ]),
                Kind::Shared => {
                    let mut args = vec![
                        "run".to_owned(),
                        campaign.root.display().to_string(),
                        "--contract-sha256".to_owned(),
                        campaign.contract(),
                        "--rival".to_owned(),
                        name.to_owned(),
                        "--stage".to_owned(),
                        stage.to_owned(),
                    ];
                    args.extend(tail);
                    shared_confirmation::run_with_output(&args)
                }
                _ => {
                    let mut args = vec![
                        "run".to_owned(),
                        here.join(format!("{stage}.jsonl")).display().to_string(),
                        "--plan".to_owned(),
                        here.join(format!("{stage}.json")).display().to_string(),
                    ];
                    args.extend(tail);
                    attempt_ledger::run_with_output(&args)
                }
            }
        }

        fn fill(campaign: &Campaign, name: &str, stage: &str, skip: &[(&str, u64)]) {
            let arms: Vec<&str> = if stage == "confirm" || campaign.kind != Kind::Learned {
                super::ARMS.to_vec()
            } else {
                vec!["learned"]
            };
            let tasks: Vec<u64> = if stage == "confirm" {
                campaign.tasks.clone()
            } else {
                (0..6).collect()
            };
            for arm in arms {
                for (position, index) in tasks.iter().enumerate() {
                    if skip.contains(&(arm, *index)) {
                        continue;
                    }
                    let won =
                        arm == "learned" && (stage == "confirm" || name == "beta" || position < 2);
                    let outcome = Self::run_campaign(campaign, name, stage, arm, *index, "ok", won);
                    assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
                }
            }
        }

        fn screen(campaign: &Campaign) {
            for name in NAMES {
                let outcome = Self::new_ledger(campaign, name);
                assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
                Self::fill(campaign, name, "select", &[]);
            }
            let outcome = Self::command(campaign, "select");
            assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
        }
    }

    fn parsed(outcome: &LedgerOutcome) -> (i32, Result<Value, String>) {
        let parsed = if outcome.exit_code < 2 {
            serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
        } else {
            Err(outcome.stderr.trim_end().to_owned())
        };
        (outcome.exit_code, parsed)
    }

    fn files(root: &Path) -> TestResult<BTreeMap<PathBuf, Vec<u8>>> {
        let mut output = BTreeMap::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(directory) = stack.pop() {
            for entry in fs::read_dir(directory)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    stack.push(path);
                } else if entry.file_type()?.is_file() {
                    output.insert(path.clone(), fs::read(path)?);
                }
            }
        }
        Ok(output)
    }

    fn ask(campaign: &Campaign, digest: &str) -> TestResult<(i32, Result<Value, String>)> {
        let before = files(&campaign.root)?;
        let outcome = sensitivity_run(&[campaign.root.display().to_string(), digest.to_owned()]);
        assert_eq!(files(&campaign.root)?, before);
        Ok(parsed(&outcome))
    }

    fn report(outcome: (i32, Result<Value, String>)) -> TestResult<(i32, Value)> {
        let (code, got) = outcome;
        Ok((code, got.map_err(failure)?))
    }

    #[test]
    fn shared_cutoff_sets_the_number() -> TestResult<()> {
        for (origins, changes) in [(9, 1), (10, 2), (11, 2)] {
            let site = Site::new()?;
            let mut campaign = site.campaign(Kind::Shared, "campaign")?;
            campaign.resize(origins)?;
            Site::screen(&campaign);
            Site::fill(&campaign, "beta", "confirm", &[]);
            let (code, got) = report(ask(&campaign, &campaign.contract())?)?;
            assert_eq!(code, 0, "{got}");
            assert_eq!(got["decision"], json!("content_supported"));
            assert_eq!(got["changes"], json!(changes));
            assert_eq!(got["cutoff"], json!("1/400"));
            assert_eq!(got["example"].as_array().map_or(0, Vec::len), changes);
            assert_eq!(got["labels"], json!(4 * origins));
        }
        Ok(())
    }

    #[test]
    fn flipping_the_example_in_a_new_ledger_loses_the_support() -> TestResult<()> {
        let site = Site::new()?;
        let mut campaign = site.campaign(Kind::Shared, "campaign")?;
        campaign.resize(10)?;
        Site::screen(&campaign);
        Site::fill(&campaign, "beta", "confirm", &[]);
        let (_, got) = report(ask(&campaign, &campaign.contract())?)?;
        let examples = got["example"].as_array().cloned().unwrap_or_default();
        let path = campaign.root.join("beta").join("confirm.jsonl");
        let original: Vec<Value> = fs::read_to_string(&path)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        for count in [1_usize, 2] {
            let wrong: BTreeSet<(String, String)> = examples
                .iter()
                .take(count)
                .map(|example| {
                    (
                        example["arm"].as_str().unwrap_or_default().to_owned(),
                        example["task"].as_str().unwrap_or_default().to_owned(),
                    )
                })
                .collect();
            let mut starts = BTreeMap::new();
            for line in &original {
                if let Some(run) = line["start"].as_str() {
                    starts.insert(
                        run.to_owned(),
                        (
                            line["arm"].as_str().unwrap_or_default().to_owned(),
                            line["task"].as_str().unwrap_or_default().to_owned(),
                        ),
                    );
                }
            }
            let mut lines = Vec::new();
            for value in &original {
                let mut value = value.clone();
                let change = value["end"]
                    .as_str()
                    .and_then(|run| starts.get(run))
                    .is_some_and(|cell| wrong.contains(cell));
                if change {
                    let passed = value["passed"].as_bool().unwrap_or_default();
                    value["passed"] = Value::Bool(!passed);
                }
                lines.push(serde_json::to_string(&value)?);
            }
            fs::write(&path, format!("{}\n", lines.join("\n")))?;
            let outcome = Site::command(&campaign, "confirm");
            assert_eq!(
                outcome.exit_code,
                i32::try_from(count - 1)?,
                "{}",
                outcome.stderr
            );
        }
        Ok(())
    }

    #[test]
    fn a_retried_row_already_counts_against_the_learned_text() -> TestResult<()> {
        let site = Site::new()?;
        let mut campaign = site.campaign(Kind::Shared, "campaign")?;
        campaign.resize(10)?;
        Site::screen(&campaign);
        let outcome = Site::run_campaign(&campaign, "beta", "confirm", "learned", 6, "null", false);
        assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
        Site::fill(&campaign, "beta", "confirm", &[]);
        let (code, got) = report(ask(&campaign, &campaign.contract())?)?;
        assert_eq!(code, 0, "{got}");
        assert_eq!(got["changes"], json!(1));
        let example = &got["example"][0];
        assert!(!(example["arm"] == json!("learned") && example["task"] == json!("t6")));
        Ok(())
    }

    #[test]
    fn unfinished_and_unsupported_confirmations_get_no_number() -> TestResult<()> {
        let site = Site::new()?;
        let mut campaign = site.campaign(Kind::Shared, "campaign")?;
        campaign.resize(9)?;
        Site::screen(&campaign);
        let outcome =
            Site::run_campaign(&campaign, "beta", "confirm", "learned", 6, "crash", false);
        assert_eq!(outcome.exit_code, 1, "{}", outcome.stderr);
        Site::fill(&campaign, "beta", "confirm", &[("learned", 6)]);
        let (code, got) = report(ask(&campaign, &campaign.contract())?)?;
        assert_eq!(code, 1);
        assert_eq!(got["decision"], json!("unknown"));
        assert_eq!(got["changes"], Value::Null);
        assert!(got.get("example").is_none());

        let outcome = Site::run_campaign(&campaign, "beta", "confirm", "learned", 6, "ok", false);
        assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
        let (code, got) = report(ask(&campaign, &campaign.contract())?)?;
        assert_eq!(code, 1);
        assert_eq!(got["decision"], json!("hold"));
        assert_eq!(got["changes"], Value::Null);
        assert!(got.get("example").is_none());
        Ok(())
    }

    #[test]
    fn wrong_digest_missing_selection_and_missing_rows_are_refused() -> TestResult<()> {
        let site = Site::new()?;
        let mut campaign = site.campaign(Kind::Shared, "campaign")?;
        campaign.resize(9)?;
        let (_, got) = ask(&campaign, &"0".repeat(64))?;
        assert!(got.err().unwrap_or_default().contains("campaign digest"));
        assert_eq!(ask(&campaign, &campaign.contract())?.0, 2);
        Site::screen(&campaign);
        Site::fill(&campaign, "beta", "confirm", &[("absent", 7)]);
        let (_, got) = ask(&campaign, &campaign.contract())?;
        assert!(
            got.err()
                .unwrap_or_default()
                .contains("exactly the planned runs")
        );
        Ok(())
    }

    #[test]
    fn ordinary_and_learned_only_campaigns_use_five_percent() -> TestResult<()> {
        let site = Site::new()?;
        for kind in [Kind::Ordinary, Kind::Learned] {
            let name = if kind == Kind::Ordinary {
                "plain"
            } else {
                "learned"
            };
            let campaign = site.campaign(kind, name)?;
            Site::screen(&campaign);
            Site::fill(&campaign, "beta", "confirm", &[]);
            let (code, got) = report(ask(&campaign, &campaign.key())?)?;
            assert_eq!(code, 0, "{got}");
            assert_eq!(got["changes"], json!(2));
            assert_eq!(got["cutoff"], json!("0.05"));
        }
        Ok(())
    }

    #[test]
    fn symlinked_folders_contracts_and_ledgers_are_refused() -> TestResult<()> {
        let site = Site::new()?;
        let mut campaign = site.campaign(Kind::Shared, "campaign")?;
        campaign.resize(9)?;
        Site::screen(&campaign);
        Site::fill(&campaign, "beta", "confirm", &[]);
        let linked = site.tmp.join("linked-campaign");
        std::os::unix::fs::symlink(&campaign.root, &linked)?;
        assert_eq!(
            sensitivity_run(&[linked.display().to_string(), campaign.contract()]).exit_code,
            2
        );

        let contract = campaign.root.join("shared-confirmation.json");
        let saved_contract = campaign.root.join("saved-contract.json");
        fs::rename(&contract, &saved_contract)?;
        std::os::unix::fs::symlink(&saved_contract, &contract)?;
        assert_eq!(ask(&campaign, &campaign.contract())?.0, 2);
        fs::remove_file(&contract)?;
        fs::rename(&saved_contract, &contract)?;

        let ledger = campaign.root.join("beta").join("confirm.jsonl");
        let saved_ledger = campaign.root.join("beta").join("saved-confirm.jsonl");
        fs::rename(&ledger, &saved_ledger)?;
        std::os::unix::fs::symlink(&saved_ledger, &ledger)?;
        assert_eq!(ask(&campaign, &campaign.contract())?.0, 2);
        Ok(())
    }
}
