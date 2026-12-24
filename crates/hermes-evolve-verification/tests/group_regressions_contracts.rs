//! Contracts for per-family loss reporting on supported confirmations.

#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_verification::attempt_ledger::Cell;
use hermes_evolve_verification::content_placebo::{ARMS, contrast_exact_gain};
use hermes_evolve_verification::group_regressions::{
    gains, regressions, run_with_output as group_run,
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

/// Two-task families for the campaign fixture: eight families, `t{i}` and
/// `t{i+20}` each.
#[cfg(unix)]
fn two_families() -> Value {
    let mut families = Map::new();
    for index in 6..14_u64 {
        let mut members = Map::new();
        members.insert(format!("t{index}"), json!(["new"]));
        members.insert(format!("t{}", index + 20), json!(["new"]));
        families.insert(format!("f{index}"), Value::Object(members));
    }
    Value::Object(families)
}

#[test]
fn family_gains_rebuild_the_pooled_gain() -> TestResult {
    let mut families = Map::new();
    for index in 0..7_u64 {
        let mut members = Map::new();
        for task in 0..=(index % 3) {
            members.insert(format!("f{index}t{task}"), json!(["a", "b"]));
        }
        families.insert(format!("f{index}"), Value::Object(members));
    }
    let (plan, mut labels) = small_with_repeats(&Value::Object(families), 10, 3);
    let cells: Vec<Cell> = labels.keys().cloned().collect();
    for (number, cell) in cells.iter().enumerate() {
        let passed = if cell.0 == "learned" {
            number % 5 < 3
        } else {
            number % 7 < 3
        };
        labels.insert(cell.clone(), passed);
    }
    let units: Vec<Vec<String>> = vec![
        vec!["f0".to_owned(), "f1".to_owned(), "f2".to_owned()],
        vec!["f3".to_owned()],
        vec!["f4".to_owned()],
        vec!["f5".to_owned()],
        vec!["f6".to_owned()],
    ];
    let gains = gains(&plan, &labels)?;
    let score: BTreeMap<Cell, Option<bool>> = labels
        .iter()
        .map(|(cell, passed)| (cell.clone(), Some(*passed)))
        .collect();
    for control in ARMS.iter().copied().skip(1) {
        let mut rebuilt = BigRational::from_integer(BigInt::from(0));
        for unit in &units {
            let sum: BigRational = unit
                .iter()
                .map(|family| gains[family][control].clone())
                .sum();
            rebuilt += sum / BigInt::from(unit.len());
        }
        rebuilt /= BigInt::from(units.len());
        assert_eq!(
            rebuilt,
            contrast_exact_gain(&plan, &score, control, Some(&units))?
        );
    }
    Ok(())
}

#[test]
fn result_does_not_depend_on_how_repeats_are_numbered() -> TestResult {
    let mut families = Map::new();
    for index in 0..5_u64 {
        let mut members = Map::new();
        members.insert(format!("t{index}"), json!(["a"]));
        families.insert(format!("f{index}"), Value::Object(members));
    }
    let (plan, mut labels) = small_with_repeats(&Value::Object(families), 10, 3);
    labels.insert(
        ("learned".to_owned(), "t0".to_owned(), "a".to_owned(), 0),
        false,
    );
    labels.insert(
        ("absent".to_owned(), "t0".to_owned(), "a".to_owned(), 0),
        true,
    );
    let mut moved = labels.clone();
    moved.insert(
        ("absent".to_owned(), "t0".to_owned(), "a".to_owned(), 0),
        false,
    );
    moved.insert(
        ("absent".to_owned(), "t0".to_owned(), "a".to_owned(), 2),
        true,
    );
    let empty = BTreeSet::new();
    assert_eq!(
        regressions(&plan, &labels, &empty)?,
        regressions(&plan, &moved, &empty)?
    );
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
        let outcome = group_run(&args);
        assert_eq!(outcome.exit_code, 2);
        assert_eq!(outcome.stdout, "");
        assert!(outcome.stderr.starts_with("integrity failure: ValueError:"));
    }
}

#[cfg(unix)]
mod campaign_tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};

    use hermes_evolve_verification::attempt_ledger::{self, LedgerOutcome};
    use hermes_evolve_verification::content_placebo::ARMS;
    use hermes_evolve_verification::harness::sha256;
    use hermes_evolve_verification::{learned_selection, rival_confirmation, shared_confirmation};
    use serde_json::{Map, Value, json};
    use tempfile::TempDir;

    use super::{TestResult, failure, group_run, two_families};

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

    /// The confirm-stage task indices a families value declares.
    fn task_indices(families: &Value) -> Vec<u64> {
        let mut out = Vec::new();
        for members in families.as_object().into_iter().flatten() {
            for task in members.1.as_object().into_iter().flatten() {
                if let Some(index) = task
                    .0
                    .strip_prefix('t')
                    .and_then(|digits| digits.parse::<u64>().ok())
                {
                    out.push(index);
                }
            }
        }
        out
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
        fn new(tmp: &Path, name: &str, kind: Kind, confirm_families: &Value) -> TestResult<Self> {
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
                    confirm_families,
                );
                write_json(&here.join("select.json"), &select)?;
                write_json(&here.join("confirm.json"), &confirm)?;
            }
            let mut campaign = Self {
                root,
                kind,
                tasks: task_indices(confirm_families),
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
            let resized = families(6, count);
            for name in NAMES {
                let here = self.root.join(name);
                let old: Value =
                    serde_json::from_str(&fs::read_to_string(here.join("confirm.json"))?)?;
                let matched = old["matched_sha256"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned();
                let ids = self.ids.get(name).ok_or("rival ids")?.clone();
                let confirm = plan_value(&ids, &matched, &digest("confirm"), &resized);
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
            Campaign::new(&self.tmp, name, kind, &families(6, 6))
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
                ARMS.to_vec()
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

    fn ask(campaign: &Campaign, key: &str) -> TestResult<(i32, Result<Value, String>)> {
        let before = files(&campaign.root)?;
        let outcome = group_run(&[campaign.root.display().to_string(), key.to_owned()]);
        assert_eq!(files(&campaign.root)?, before);
        Ok(parsed(&outcome))
    }

    fn report(outcome: (i32, Result<Value, String>)) -> TestResult<(i32, Value)> {
        let (code, got) = outcome;
        Ok((code, got.map_err(failure)?))
    }

    /// The learned text passes every task but `lost`; no skill passes only
    /// `absent`.
    fn confirm(campaign: &Campaign, lost: &[u64], absent: &[u64], skip: &[(&str, u64)]) {
        for arm in ARMS {
            for index in &campaign.tasks {
                if skip.contains(&(arm, *index)) {
                    continue;
                }
                let won = if arm == "learned" {
                    !lost.contains(index)
                } else {
                    arm == "absent" && absent.contains(index)
                };
                let outcome =
                    Site::run_campaign(campaign, "beta", "confirm", arm, *index, "ok", won);
                assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
            }
        }
    }

    /// The learned arm passes `wins` families by offset and every control
    /// passes `worse`.
    fn shared_confirm(campaign: &Campaign, wins: &[u64], worse: &[u64]) {
        for arm in ARMS {
            for (offset, index) in campaign.tasks.iter().enumerate() {
                let offset = u64::try_from(offset).unwrap_or_default();
                let won = if arm == "learned" {
                    wins.contains(&offset)
                } else {
                    worse.contains(&offset)
                };
                let outcome =
                    Site::run_campaign(campaign, "beta", "confirm", arm, *index, "ok", won);
                assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
            }
        }
    }

    #[test]
    fn a_supported_pooled_gain_can_hide_a_family_that_got_worse() -> TestResult {
        let site = Site::new()?;
        let campaign = Campaign::new(&site.tmp, "campaign", Kind::Ordinary, &two_families())?;
        Site::screen(&campaign);
        confirm(&campaign, &[13, 33], &[13], &[]);
        let confirmed = Site::command(&campaign, "confirm");
        let pooled = parsed(&confirmed).1.map_err(failure)?;
        assert_eq!(
            (
                confirmed.exit_code,
                pooled["decision"].clone(),
                pooled["against"]["absent"]["gain_points"].clone()
            ),
            (0, json!("content_supported"), json!(81.25))
        );
        let (code, got) = report(ask(&campaign, &campaign.key())?)?;
        assert_eq!(
            (
                code,
                got["decision"].clone(),
                got["worse_than_no_skill"].clone()
            ),
            (1, json!("group_loss"), json!(["f13"]))
        );
        assert_eq!(got["pooled_gain_points"]["absent"], json!(81.25));
        assert_eq!(
            got["groups"]["f13"],
            json!({
                "tasks": 2,
                "gain_points": {"unrelated": 0.0, "reminder": 0.0, "absent": -50.0},
                "fewer_passes_than_no_skill": [
                    {"task": "t13", "variant": "new", "learned_passes": 0, "absent_passes": 1}
                ]
            })
        );
        Ok(())
    }

    #[test]
    fn the_same_pooled_gain_without_a_worse_family_is_not_flagged() -> TestResult {
        let site = Site::new()?;
        let campaign = Campaign::new(&site.tmp, "campaign", Kind::Ordinary, &two_families())?;
        Site::screen(&campaign);
        confirm(&campaign, &[6, 7, 8], &[], &[]);
        let confirmed = Site::command(&campaign, "confirm");
        let pooled = parsed(&confirmed).1.map_err(failure)?;
        assert_eq!(pooled["against"]["absent"]["gain_points"], json!(81.25));
        let (code, got) = report(ask(&campaign, &campaign.key())?)?;
        assert_eq!(
            (
                code,
                got["decision"].clone(),
                got["worse_than_no_skill"].clone()
            ),
            (0, json!("no_group_loss"), json!([]))
        );
        Ok(())
    }

    #[test]
    fn a_loss_offset_inside_its_family_is_listed_but_not_flagged() -> TestResult {
        let site = Site::new()?;
        let campaign = Campaign::new(&site.tmp, "campaign", Kind::Ordinary, &two_families())?;
        Site::screen(&campaign);
        confirm(&campaign, &[13], &[13], &[]);
        let (code, got) = report(ask(&campaign, &campaign.key())?)?;
        assert_eq!(code, 0);
        assert_eq!(got["groups"]["f13"]["gain_points"]["absent"], json!(0.0));
        let fewer = got["groups"]["f13"]["fewer_passes_than_no_skill"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let tasks: Vec<&str> = fewer
            .iter()
            .filter_map(|entry| entry["task"].as_str())
            .collect();
        assert_eq!(tasks, ["t13"]);
        Ok(())
    }

    #[test]
    fn a_loss_that_depends_on_a_retry_is_unknown() -> TestResult {
        let site = Site::new()?;
        let campaign = Campaign::new(&site.tmp, "campaign", Kind::Ordinary, &two_families())?;
        Site::screen(&campaign);
        let outcome =
            Site::run_campaign(&campaign, "beta", "confirm", "absent", 13, "crash", false);
        assert_eq!(outcome.exit_code, 1, "{}", outcome.stderr);
        confirm(&campaign, &[13, 33], &[], &[]);
        let (code, got) = report(ask(&campaign, &campaign.key())?)?;
        assert_eq!(
            (code, got["confirmation"].clone(), got["decision"].clone()),
            (1, json!("content_supported"), json!("unknown"))
        );
        assert_eq!(
            (
                got["worse_than_no_skill"].clone(),
                got["worse_if_retries_count_against"].clone()
            ),
            (json!([]), json!(["f13"]))
        );
        Ok(())
    }

    #[test]
    fn missing_evidence_gives_no_group_figures() -> TestResult {
        let site = Site::new()?;
        let campaign = Campaign::new(&site.tmp, "campaign", Kind::Ordinary, &two_families())?;
        Site::screen(&campaign);
        let outcome =
            Site::run_campaign(&campaign, "beta", "confirm", "absent", 13, "crash", false);
        assert_eq!(outcome.exit_code, 1, "{}", outcome.stderr);
        confirm(&campaign, &[], &[], &[("absent", 13)]);
        let (code, got) = report(ask(&campaign, &campaign.key())?)?;
        assert_eq!(
            (
                code,
                got["decision"].clone(),
                got["confirmation"].clone(),
                got["groups"].clone()
            ),
            (1, json!("not_supported"), json!("unknown"), Value::Null)
        );
        let path = campaign.root.join("beta").join("confirm.jsonl");
        let raw = fs::read(&path)?;
        let text = String::from_utf8(raw).map_err(|error| error.to_string())?;
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let truncated: String = lines[..lines.len() - 2].concat();
        fs::write(&path, truncated)?;
        let (code, error) = ask(&campaign, &campaign.key())?;
        assert_eq!(code, 2);
        assert!(
            error
                .err()
                .unwrap_or_default()
                .contains("exactly the planned runs")
        );
        let (_, wrong) = ask(&campaign, &"0".repeat(64))?;
        assert!(wrong.err().unwrap_or_default().contains("campaign digest"));
        Ok(())
    }

    #[test]
    fn an_unsupported_confirmation_shows_no_families_to_pick_from() -> TestResult {
        let site = Site::new()?;
        let campaign = Campaign::new(&site.tmp, "campaign", Kind::Ordinary, &two_families())?;
        Site::screen(&campaign);
        let lost: Vec<u64> = (6..40).collect();
        confirm(&campaign, &lost, &[], &[]);
        let (code, got) = report(ask(&campaign, &campaign.key())?)?;
        assert_eq!(
            (
                code,
                got["confirmation"].clone(),
                got["groups"].clone(),
                got.get("pooled_gain_points").is_none()
            ),
            (1, json!("hold"), Value::Null, true)
        );
        Ok(())
    }

    #[test]
    fn learned_only_and_shared_cutoff_campaigns_are_read_under_their_own_rule() -> TestResult {
        let site = Site::new()?;
        let learned = site.campaign(Kind::Learned, "learned")?;
        Site::screen(&learned);
        Site::fill(&learned, "beta", "confirm", &[]);
        let (_, got) = report(ask(&learned, &learned.contract())?)?;
        assert_eq!(got["decision"], json!("no_group_loss"));

        let mut shared = site.campaign(Kind::Shared, "shared")?;
        shared.resize(12)?;
        Site::screen(&shared);
        let wins: Vec<u64> = (0..11).collect();
        shared_confirm(&shared, &wins, &[11]);
        let (code, got) = report(ask(&shared, &shared.contract())?)?;
        assert_eq!(
            (code, got["confirmation"].clone(), got["groups"].clone()),
            (1, json!("hold"), Value::Null)
        );
        Ok(())
    }

    #[test]
    fn symlinked_folders_contracts_and_ledgers_are_refused() -> TestResult {
        let site = Site::new()?;
        let mut campaign = site.campaign(Kind::Shared, "campaign")?;
        campaign.resize(9)?;
        Site::screen(&campaign);
        Site::fill(&campaign, "beta", "confirm", &[]);
        let linked = site.tmp.join("linked-campaign");
        std::os::unix::fs::symlink(&campaign.root, &linked)?;
        assert_eq!(
            group_run(&[linked.display().to_string(), campaign.contract()]).exit_code,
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
