//! Contracts for counting recorded campaign runs and request bounds.

#![cfg(unix)]
#![allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use hermes_evolve_verification::attempt_ledger::{self, LedgerOutcome};
use hermes_evolve_verification::campaign_usage::{self, SCOPE};
use hermes_evolve_verification::content_placebo::ARMS;
use hermes_evolve_verification::harness::sha256;
use hermes_evolve_verification::learned_selection;
use hermes_evolve_verification::rival_confirmation;
use hermes_evolve_verification::shared_confirmation;
use serde_json::{Map, Value, json};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
/// A parsed usage report, or the refusal text.
type Report = Result<Value, String>;

fn failure(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

/// The error text of a refused report, failing the test when it passed.
fn error_text(value: Report) -> TestResult<String> {
    match value {
        Ok(_) => Err(failure("expected a refusal")),
        Err(error) => Ok(error),
    }
}

fn parsed(outcome: &LedgerOutcome) -> (i32, Report) {
    let parsed = if outcome.exit_code < 2 {
        serde_json::from_str(&outcome.stdout).map_err(|error| error.to_string())
    } else {
        Err(outcome.stderr.trim_end().to_owned())
    };
    (outcome.exit_code, parsed)
}

const NAMES: [&str; 2] = ["alpha", "beta"];
const WORDS: [&str; 2] = ["seventy", "sixty"];
const SELECT: [u64; 6] = [0, 1, 2, 3, 4, 5];
const SAVED: [&str; 4] = ["ok", "null", "badexit", "over"];
const MODES: [&str; 5] = ["crash", "junk", "kill", "null", "badexit"];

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

/// Create a file or replace it, failing the test on errors.
fn write_bytes(path: &Path, bytes: &[u8]) -> TestResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)?;
    Ok(())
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

fn origins(first: u64) -> Value {
    let mut family_origins = Map::new();
    family_origins.insert("seen".to_owned(), json!(["repo-seen"]));
    for index in 0..6_u64 {
        family_origins.insert(format!("f{index}"), json!([format!("repo-f{index}")]));
    }
    for offset in 0..6_u64 {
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

/// One pinned campaign of the kind the usage reader can total.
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
        let mut ids: BTreeMap<String, BTreeMap<String, Option<String>>> = BTreeMap::new();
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
            let mut rival_ids: BTreeMap<String, Option<String>> = BTreeMap::new();
            rival_ids.insert("learned".to_owned(), Some(learned_sha256.clone()));
            rival_ids.insert("unrelated".to_owned(), Some(digest(UNRELATED_TEXT)));
            rival_ids.insert("reminder".to_owned(), Some(digest(REMINDER_TEXT)));
            rival_ids.insert("absent".to_owned(), None);
            ids.insert(rival.to_owned(), rival_ids.clone());
            let matched_plan = matched_plan_value(&learned_sha256);
            let matched_plan_sha256 = write_json(&here.join("matched-plan.json"), &matched_plan)?;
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
            attempts: 2,
        };
        campaign.seal()?;
        Ok(campaign)
    }

    /// Rewrite `campaign.json` and the rule contract, pinning both.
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
            campaign.insert("origins".to_owned(), origins(first));
        }
        let campaign_path = self.root.join("campaign.json");
        self.manifest_pin = write_json(&campaign_path, &Value::Object(campaign))?;
        match self.kind {
            Kind::Ordinary => {
                self.contract = None;
            }
            Kind::Learned => {
                let pin = self.manifest_pin.clone();
                let contract = json!({
                    "campaign_sha256": pin,
                    "estimator": "learned_mean",
                });
                let digest = write_json(&self.root.join("learned-selection.json"), &contract)?;
                self.contract = Some(digest);
            }
            Kind::Shared => {
                let attempts = self.attempts;
                self.write_contract(attempts)?;
            }
        }
        Ok(())
    }

    /// Write a shared-confirmation contract with the given attempt count.
    fn write_contract(&mut self, attempts: u64) -> TestResult<String> {
        let campaign_sha256 = self.manifest_pin.clone();
        let contract = json!({
            "campaign_sha256": campaign_sha256,
            "promotion_attempts": attempts,
        });
        let digest = write_json(&self.root.join("shared-confirmation.json"), &contract)?;
        self.attempts = attempts;
        self.contract = Some(digest.clone());
        Ok(digest)
    }

    /// Declare another shared promotion count before any run.
    fn agree(&mut self, attempts: u64) -> TestResult<()> {
        self.write_contract(attempts).map(|_| ())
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
}

fn pair(campaign: &Campaign) -> (PathBuf, String) {
    (campaign.root.clone(), campaign.key())
}

/// A deterministic replacement for the seeded random fault mix.
struct Random {
    rng: Rng,
    draws: u64,
    faulty: bool,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn range(&mut self, low: u64, high: u64) -> u64 {
        low + self.next() % (high - low + 1)
    }

    fn percent(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

impl Random {
    fn stable() -> Self {
        Self {
            rng: Rng::new(0),
            draws: 0,
            faulty: false,
        }
    }

    fn faulty(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            draws: 0,
            faulty: true,
        }
    }

    fn mode(&mut self) -> &'static str {
        if !self.faulty {
            return "ok";
        }
        let value = if self.draws.is_multiple_of(9) {
            usize::try_from((self.draws / 9) % 5)
                .ok()
                .and_then(|slot| MODES.get(slot).copied())
                .unwrap_or("crash")
        } else if self.rng.percent(10) {
            let slot = self.rng.range(0, 4);
            usize::try_from(slot)
                .ok()
                .and_then(|slot| MODES.get(slot).copied())
                .unwrap_or("crash")
        } else {
            "ok"
        };
        self.draws += 1;
        value
    }

    fn count(&mut self) -> u64 {
        if self.faulty {
            self.rng.range(1, 20)
        } else {
            5
        }
    }
}

type Snapshot = BTreeMap<PathBuf, (SystemTime, Option<Vec<u8>>)>;

fn snapshot(root: &Path) -> TestResult<Snapshot> {
    let mut output = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)?;
            let modified = metadata.modified()?;
            let file_type = metadata.file_type();
            if file_type.is_dir() {
                output.insert(path.clone(), (modified, None));
                stack.push(path);
            } else if file_type.is_file() {
                output.insert(path.clone(), (modified, Some(fs::read(&path)?)));
            } else {
                output.insert(path, (modified, None));
            }
        }
    }
    Ok(output)
}

fn copy_tree(source: &Path, target: &Path) -> TestResult<()> {
    fs::create_dir_all(target)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let path = entry.path();
        let destination = target.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&path, &destination)?;
        } else {
            fs::copy(&path, &destination)?;
        }
    }
    Ok(())
}

/// Drop the last acknowledged line of a ledger, as a snapshot would.
fn truncate_last_line(path: &Path) -> TestResult<()> {
    let raw = fs::read(path)?;
    let body = raw.strip_suffix(b"\n").unwrap_or(&raw);
    let cut = body
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    fs::write(path, &body[..cut])?;
    Ok(())
}

fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// The recorded truth line and the outcome one launched run leaves.
fn child_script(log: &Path, mode: &str, artifact: &str, won: bool, requests: u64) -> String {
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
        "requests": requests,
        "passed": passed,
    });
    let payload_text = payload.to_string();
    let log_text = log.display().to_string();
    let mut script = format!(
        "exec </dev/null\nprintf '{{\"run\":\"%s\",\"requests\":%s,\"mode\":\"%s\"}}\\n' \"$ATTEMPT_RUN\" {requests} {mode} >> {}\n",
        shell_quote(&log_text)
    );
    match mode {
        "crash" => script.push_str("exit 3\n"),
        "junk" => script.push_str("printf oops\nexit 0\n"),
        "kill" => script.push_str("kill -9 $$\n"),
        _ => {
            script.push_str("printf '%s' ");
            script.push_str(&shell_quote(&payload_text));
            script.push('\n');
            if mode == "badexit" {
                script.push_str("exit 1\n");
            }
        }
    }
    script
}

/// One temporary site whose campaigns share a log of what was launched.
struct Site {
    _directory: TempDir,
    tmp: PathBuf,
    log: PathBuf,
}

impl Site {
    fn new() -> TestResult<Self> {
        let directory = TempDir::new()?;
        let tmp = directory.path().to_path_buf();
        let log = tmp.join("truth.jsonl");
        Ok(Self {
            _directory: directory,
            tmp,
            log,
        })
    }

    fn campaign(&self, kind: Kind, name: &str, first: u64) -> TestResult<Campaign> {
        Campaign::new(&self.tmp, name, first, kind)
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

    /// Launch one run of one cell and capture the recorder's output.
    #[allow(clippy::too_many_arguments)]
    fn run_campaign_outcome(
        &self,
        campaign: &Campaign,
        name: &str,
        stage: &str,
        arm: &str,
        index: u64,
        mode: &str,
        won: bool,
        requests: u64,
    ) -> LedgerOutcome {
        let artifact = campaign
            .ids
            .get(name)
            .and_then(|ids| ids.get(arm))
            .cloned()
            .flatten()
            .unwrap_or_default();
        let script = child_script(&self.log, mode, &artifact, won, requests);
        let task = format!("t{index}");
        let here = campaign.root.join(name);
        let ledger = here.join(format!("{stage}.jsonl")).display().to_string();
        let plan = here.join(format!("{stage}.json")).display().to_string();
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
            Kind::Learned if stage == "select" => {
                let args = vec![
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
                ];
                learned_selection::run_with_output(&args)
            }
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
                let mut args = vec!["run".to_owned(), ledger, "--plan".to_owned(), plan];
                args.extend(tail);
                attempt_ledger::run_with_output(&args)
            }
        }
    }

    /// Launch one run of one cell and return the recorder's exit code.
    #[allow(clippy::too_many_arguments)]
    fn run_campaign(
        &self,
        campaign: &Campaign,
        name: &str,
        stage: &str,
        arm: &str,
        index: u64,
        mode: &str,
        won: bool,
        requests: u64,
    ) -> i32 {
        self.run_campaign_outcome(campaign, name, stage, arm, index, mode, won, requests)
            .exit_code
    }

    /// The learned arm passes its first `wins` selection families; the
    /// controls pass none.
    fn fill(
        &self,
        campaign: &Campaign,
        name: &str,
        stage: &str,
        random: &mut Random,
    ) -> TestResult<()> {
        let arms: Vec<&str> = if stage == "confirm" || campaign.kind != Kind::Learned {
            ARMS.to_vec()
        } else {
            vec!["learned"]
        };
        let tasks: Vec<u64> = if stage == "confirm" {
            campaign.tasks.clone()
        } else {
            SELECT.to_vec()
        };
        for arm in arms {
            for (position, index) in tasks.iter().enumerate() {
                let mut go = 0_u64;
                loop {
                    let mut mode = if go < 2 { random.mode() } else { "ok" };
                    let won = arm == "learned" && (name == "beta" || position < 2);
                    if mode == "badexit" && !won {
                        // A failed run stays final.
                        mode = "ok";
                    }
                    let requests = random.count();
                    let outcome = self.run_campaign_outcome(
                        campaign, name, stage, arm, *index, mode, won, requests,
                    );
                    let expected = match mode {
                        "crash" | "junk" | "kill" => 1,
                        _ => 0,
                    };
                    assert_eq!(
                        outcome.exit_code, expected,
                        "{name} {stage} {arm} t{index} {mode}: {}",
                        outcome.stderr
                    );
                    if mode == "ok" {
                        break;
                    }
                    go += 1;
                    if go >= 3 {
                        return Err(failure("a cell never finished"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Create both selection ledgers, fill them, and select the leader.
    fn screen(&self, campaign: &Campaign, random: &mut Random) -> TestResult<()> {
        for name in NAMES {
            let outcome = Self::new_ledger(campaign, name);
            assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
            self.fill(campaign, name, "select", random)?;
        }
        let (code, report) = parsed(&Self::command(campaign, "select"));
        assert_eq!(code, 0);
        let report = report.map_err(failure)?;
        assert_eq!(report["winner"], json!("beta"));
        Ok(())
    }

    fn usage_args(&self, tokens: &[String]) -> TestResult<(i32, Report)> {
        let before = snapshot(&self.tmp)?;
        let outcome = campaign_usage::run_with_output(tokens);
        let after = snapshot(&self.tmp)?;
        assert_eq!(
            before, after,
            "campaign usage must leave every file as it was"
        );
        Ok(parsed(&outcome))
    }

    fn usage_pairs(&self, pairs: &[(PathBuf, String)]) -> TestResult<(i32, Report)> {
        let mut tokens: Vec<String> = Vec::new();
        for (folder, pin) in pairs {
            tokens.push(folder.display().to_string());
            tokens.push(pin.clone());
        }
        self.usage_args(&tokens)
    }

    fn usage_of(&self, campaigns: &[&Campaign]) -> TestResult<(i32, Report)> {
        let pairs: Vec<(PathBuf, String)> = campaigns
            .iter()
            .map(|campaign| (campaign.root.clone(), campaign.key()))
            .collect();
        self.usage_pairs(&pairs)
    }

    fn truth(&self) -> TestResult<Vec<Value>> {
        if !self.log.exists() {
            return Ok(Vec::new());
        }
        let text = fs::read_to_string(&self.log)?;
        let mut output = Vec::new();
        for line in text.lines() {
            output.push(serde_json::from_str(line)?);
        }
        Ok(output)
    }
}

fn number(total: &Value, key: &str) -> TestResult<u64> {
    total
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| failure(format!("missing {key}")))
}

fn agrees(total: &Value, truth: &[Value]) -> TestResult<()> {
    let mut lost = 0_u64;
    let mut all_requests = 0_u64;
    let mut lost_requests = 0_u64;
    for entry in truth {
        let requests = entry
            .get("requests")
            .and_then(Value::as_u64)
            .ok_or_else(|| failure("truth row has no requests"))?;
        all_requests += requests;
        let mode = entry
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !SAVED.contains(&mode) {
            lost += 1;
            lost_requests += requests;
        }
    }
    let known = all_requests - lost_requests;
    assert_eq!(number(total, "runs")?, u64::try_from(truth.len())?);
    assert_eq!(number(total, "unfinished_runs")?, lost);
    assert_eq!(number(total, "requests_known")?, known);
    let failures = truth
        .iter()
        .filter(|entry| entry.get("mode").and_then(Value::as_str) != Some("ok"))
        .count();
    assert_eq!(number(total, "relaunches")?, u64::try_from(failures)?);
    assert_eq!(number(total, "requests_at_most")?, known + 20 * lost);
    assert!(known <= all_requests);
    assert!(all_requests <= number(total, "requests_at_most")?);
    Ok(())
}

#[test]
fn total_matches_what_was_launched_for_every_kind() -> TestResult<()> {
    for (position, kind) in [Kind::Ordinary, Kind::Learned, Kind::Shared]
        .into_iter()
        .enumerate()
    {
        let site = Site::new()?;
        let mut random = Random::faulty(u64::try_from(position)? + 168);
        let campaign = site.campaign(kind, "one", 6)?;
        let (code, report) = site.usage_of(&[&campaign])?;
        assert_eq!(code, 0);
        assert_eq!(report.map_err(failure)?["total"]["runs"], json!(0));
        site.screen(&campaign, &mut random)?;
        let opened = site.usage_of(&[&campaign])?;
        let opened = opened.1.map_err(failure)?;
        assert!(
            opened["campaigns"][0]["recorded"]
                .get("beta/confirm")
                .is_some()
        );
        assert_eq!(opened["confirmations_started"], json!(0));
        site.fill(&campaign, "beta", "confirm", &mut random)?;
        let (code, report) = site.usage_of(&[&campaign])?;
        let report = report.map_err(failure)?;
        agrees(&report["total"], &site.truth()?)?;
        assert_eq!(code, 0);
        assert_eq!(report["confirmations_started"], json!(1));
        assert_eq!(report["copied_runs_not_added"], json!(0));
        assert!(report["total"]["unfinished_runs"].as_u64().unwrap_or(0) > 0);
        assert_eq!(report["scope"], json!(SCOPE));
        if kind == Kind::Shared {
            assert_eq!(report["campaigns"][0]["declared_confirmations"], json!(2));
            assert_eq!(report["within_declared"], json!(true));
        } else {
            assert!(report["campaigns"][0]["declared_confirmations"].is_null());
            assert!(report["within_declared"].is_null());
        }
    }
    Ok(())
}

#[test]
fn reused_selection_and_copied_folders_are_added_once() -> TestResult<()> {
    let site = Site::new()?;
    let one = site.campaign(Kind::Ordinary, "one", 6)?;
    let two = site.campaign(Kind::Ordinary, "two", 12)?;
    let mut stable = Random::stable();
    site.screen(&one, &mut stable)?;
    for name in NAMES {
        fs::copy(
            one.root.join(name).join("select.jsonl"),
            two.root.join(name).join("select.jsonl"),
        )?;
    }
    assert_eq!(
        site.run_campaign(&one, "beta", "confirm", "learned", 6, "crash", false, 5),
        1
    );
    let old_root = site.tmp.join("old");
    copy_tree(&one.root, &old_root)?;
    let old = (old_root, one.key());
    assert_eq!(
        site.run_campaign(&one, "beta", "confirm", "learned", 6, "ok", false, 5),
        0
    );
    let (code, report) = parsed(&Site::command(&two, "select"));
    assert_eq!(code, 0);
    assert_eq!(report.map_err(failure)?["winner"], json!("beta"));
    assert_eq!(
        site.run_campaign(&two, "beta", "confirm", "learned", 12, "ok", false, 5),
        0
    );
    let one_pair = pair(&one);
    let two_pair = pair(&two);
    let orders = [
        vec![one_pair.clone(), two_pair.clone(), old.clone()],
        vec![old.clone(), two_pair.clone(), one_pair.clone()],
    ];
    for order in &orders {
        let (code, report) = site.usage_pairs(order)?;
        let report = report.map_err(failure)?;
        agrees(&report["total"], &site.truth()?)?;
        assert_eq!(report["copied_runs_not_added"], json!(48 + 49));
        assert_eq!(report["confirmations_started"], json!(2));
        assert_eq!(code, 0);
    }
    let first = site.usage_pairs(&orders[0])?.1.map_err(failure)?;
    let second = site.usage_pairs(&orders[1])?.1.map_err(failure)?;
    let base = site.usage_of(&[&one, &two])?.1.map_err(failure)?;
    assert_eq!(first["total"], second["total"]);
    assert_eq!(first["total"], base["total"]);
    Ok(())
}

#[test]
fn a_copy_made_during_a_run_takes_the_later_outcome() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "one", 6)?;
    assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
    assert_eq!(
        site.run_campaign(&campaign, "beta", "select", "absent", 0, "ok", false, 7),
        0
    );
    let early_root = site.tmp.join("early");
    copy_tree(&campaign.root, &early_root)?;
    truncate_last_line(&early_root.join("beta").join("select.jsonl"))?;
    let early = (early_root, campaign.key());
    let (code, report) = site.usage_pairs(std::slice::from_ref(&early))?;
    assert_eq!(code, 0);
    assert_eq!(
        report.map_err(failure)?["total"]["requests_at_most"],
        json!(20)
    );
    let current = pair(&campaign);
    for order in [
        vec![current.clone(), early.clone()],
        vec![early.clone(), current.clone()],
    ] {
        let (_, report) = site.usage_pairs(&order)?;
        let report = report.map_err(failure)?;
        let total = &report["total"];
        assert_eq!(total["runs"], json!(1));
        assert_eq!(total["unfinished_runs"], json!(0));
        assert_eq!(total["requests_known"], json!(7));
        assert_eq!(total["requests_at_most"], json!(7));
    }
    Ok(())
}

#[test]
fn retry_after_a_snapshot_is_a_separate_confirmation() -> TestResult<()> {
    let site = Site::new()?;
    let mut campaign = site.campaign(Kind::Shared, "one", 6)?;
    campaign.agree(1)?;
    let mut stable = Random::stable();
    site.screen(&campaign, &mut stable)?;
    assert_eq!(
        site.run_campaign(
            &campaign,
            "beta",
            "confirm",
            "learned",
            campaign.tasks[0],
            "ok",
            false,
            5,
        ),
        0
    );
    let snapshot_root = site.tmp.join("snapshot");
    copy_tree(&campaign.root, &snapshot_root)?;
    truncate_last_line(&snapshot_root.join("beta").join("confirm.jsonl"))?;
    let old_root = campaign.root.clone();
    campaign.root = snapshot_root;
    let original = (old_root, campaign.contract());
    let (code, report) = site.usage_pairs(&[pair(&campaign), original.clone()])?;
    assert_eq!(code, 0);
    assert_eq!(report.map_err(failure)?["confirmations_started"], json!(1));
    assert_eq!(
        site.run_campaign(
            &campaign,
            "beta",
            "confirm",
            "learned",
            campaign.tasks[0],
            "ok",
            false,
            5,
        ),
        0
    );
    for order in [
        vec![pair(&campaign), original.clone()],
        vec![original.clone(), pair(&campaign)],
    ] {
        let (code, report) = site.usage_pairs(&order)?;
        let report = report.map_err(failure)?;
        assert_eq!(code, 1);
        assert_eq!(report["confirmations_started"], json!(2));
        assert_eq!(report["within_declared"], json!(false));
        assert_eq!(
            report["total"]["runs"],
            json!(u64::try_from(site.truth()?.len())?)
        );
    }
    Ok(())
}

#[test]
fn conflicting_copies_are_refused() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "one", 6)?;
    assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
    assert_eq!(
        site.run_campaign(&campaign, "beta", "select", "absent", 0, "ok", false, 5),
        0
    );
    let edited_root = site.tmp.join("edited");
    copy_tree(&campaign.root, &edited_root)?;
    let path = edited_root.join("beta").join("select.jsonl");
    let text = fs::read_to_string(&path)?;
    let changed = text.replace("\"requests\": 5", "\"requests\": 4");
    assert_ne!(text, changed);
    write_bytes(&path, changed.as_bytes())?;
    let (code, report) = site.usage_pairs(&[pair(&campaign), (edited_root, campaign.key())])?;
    assert_eq!(code, 2);
    assert!(error_text(report)?.contains("copies of one run disagree"));
    Ok(())
}

#[test]
fn more_confirmations_than_declared() -> TestResult<()> {
    let site = Site::new()?;
    let mut stable = Random::stable();
    let mut camps = Vec::new();
    for index in 0..3_u64 {
        let campaign = site.campaign(Kind::Shared, &index.to_string(), 6 + 6 * index)?;
        site.screen(&campaign, &mut stable)?;
        assert_eq!(
            site.run_campaign(
                &campaign,
                "beta",
                "confirm",
                "learned",
                campaign.tasks[0],
                "crash",
                false,
                5,
            ),
            1
        );
        camps.push(campaign);
    }
    let (code, report) = site.usage_of(&[&camps[0], &camps[1]])?;
    let report = report.map_err(failure)?;
    assert_eq!(code, 0);
    assert_eq!(report["confirmations_started"], json!(2));
    assert_eq!(report["within_declared"], json!(true));
    let (code, report) = site.usage_of(&[&camps[0], &camps[1], &camps[2]])?;
    let report = report.map_err(failure)?;
    assert_eq!(code, 1);
    assert_eq!(report["confirmations_started"], json!(3));
    assert_eq!(report["within_declared"], json!(false));
    let mut adjusted = report["total"].clone();
    let object = adjusted
        .as_object_mut()
        .ok_or_else(|| failure("total is not an object"))?;
    object.insert("relaunches".to_owned(), json!(3));
    agrees(&adjusted, &site.truth()?)?;
    assert_eq!(report["total"]["relaunches"], json!(0));
    Ok(())
}

#[test]
fn no_upper_limit_once_the_cap_was_broken() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "one", 6)?;
    assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
    assert_eq!(
        site.run_campaign(&campaign, "beta", "select", "absent", 0, "over", false, 21),
        0
    );
    let total = site.usage_of(&[&campaign])?.1.map_err(failure)?["total"].clone();
    assert_eq!(total["over_cap_runs"], json!(1));
    assert_eq!(total["requests_known"], json!(21));
    assert_eq!(total["requests_at_most"], json!(21));
    assert_eq!(
        site.run_campaign(&campaign, "beta", "select", "absent", 1, "crash", false, 5),
        1
    );
    let total = site.usage_of(&[&campaign])?.1.map_err(failure)?["total"].clone();
    assert_eq!(total["requests_known"], json!(21));
    assert_eq!(total["unfinished_runs"], json!(1));
    assert!(total["requests_at_most"].is_null());
    Ok(())
}

#[test]
fn refusals() -> TestResult<()> {
    for kind in [Kind::Ordinary, Kind::Learned, Kind::Shared] {
        let site = Site::new()?;
        let campaign = site.campaign(kind, "one", 6)?;
        assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
        assert_eq!(
            site.run_campaign(&campaign, "beta", "select", "learned", 0, "ok", false, 5),
            0
        );
        let (code, report) = site.usage_pairs(&[(campaign.root.clone(), "0".repeat(64))])?;
        assert_eq!(code, 2);
        assert!(error_text(report)?.contains("digest mismatch"));
        let (code, report) = site.usage_args(&[campaign.root.display().to_string()])?;
        assert_eq!(code, 2);
        assert!(error_text(report)?.contains("digest after every folder"));
        if kind != Kind::Ordinary {
            let (code, report) =
                site.usage_pairs(&[(campaign.root.clone(), campaign.manifest_pin.clone())])?;
            assert_eq!(code, 2);
            assert!(error_text(report)?.contains("another plan"));
        }
        fs::remove_file(campaign.root.join("beta").join("select.jsonl"))?;
        let (code, report) = site.usage_of(&[&campaign])?;
        assert_eq!(code, 2);
        assert!(error_text(report)?.contains("their ledger is missing"));
    }
    Ok(())
}

#[test]
fn symlinked_ledgers_and_contracts_are_refused() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "one", 6)?;
    assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
    assert_eq!(
        site.run_campaign(&campaign, "beta", "select", "learned", 0, "ok", false, 5),
        0
    );
    let ledger = campaign.root.join("beta").join("select.jsonl");
    let kept = campaign.root.join("beta").join("select-kept.jsonl");
    fs::rename(&ledger, &kept)?;
    std::os::unix::fs::symlink(&kept, &ledger)?;
    let (code, report) = site.usage_of(&[&campaign])?;
    assert_eq!(code, 2);
    assert!(error_text(report)?.contains("symbolic link refused"));

    let learner = site.campaign(Kind::Learned, "learner", 6)?;
    let contract = learner.root.join("learned-selection.json");
    let kept_contract = learner.root.join("contract-kept.json");
    fs::rename(&contract, &kept_contract)?;
    std::os::unix::fs::symlink(&kept_contract, &contract)?;
    let (code, report) = site.usage_of(&[&learner])?;
    assert_eq!(code, 2);
    assert!(error_text(report)?.contains("symbolic link refused"));

    let linked = site.tmp.join("linked-campaign");
    std::os::unix::fs::symlink(&campaign.root, &linked)?;
    let (code, report) = site.usage_pairs(&[(linked, campaign.key())])?;
    assert_eq!(code, 2);
    assert!(error_text(report)?.contains("symbolic link refused"));
    Ok(())
}

/// `"requests": 9223372036854775808`, one more than `i64::MAX`, still fits a
/// JSON `u64`.
const ABOVE_I64_MAX: u64 = 9_223_372_036_854_775_808;

#[test]
fn requests_above_i64_max_are_counted() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "one", 6)?;
    assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
    assert_eq!(
        site.run_campaign(
            &campaign,
            "beta",
            "select",
            "absent",
            0,
            "ok",
            false,
            ABOVE_I64_MAX,
        ),
        0
    );
    let (code, report) = site.usage_of(&[&campaign])?;
    assert_eq!(code, 0);
    let report = report.map_err(failure)?;
    let total = &report["total"];
    assert_eq!(number(total, "requests_known")?, ABOVE_I64_MAX);
    assert_eq!(number(total, "requests_at_most")?, ABOVE_I64_MAX);
    assert_eq!(number(total, "over_cap_runs")?, 1);
    Ok(())
}

#[test]
fn request_totals_above_u64_are_refused() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "one", 6)?;
    assert_eq!(Site::new_ledger(&campaign, "beta").exit_code, 0);
    for index in 0..2_u64 {
        assert_eq!(
            site.run_campaign(
                &campaign,
                "beta",
                "select",
                "absent",
                index,
                "ok",
                false,
                u64::MAX,
            ),
            0
        );
    }
    let (code, report) = site.usage_of(&[&campaign])?;
    assert_eq!(code, 2);
    assert!(error_text(report)?.contains("request total exceeds the JSON integer range"));
    Ok(())
}

#[test]
fn folder_spelling_is_lexically_normalized() -> TestResult<()> {
    let site = Site::new()?;
    let campaign = site.campaign(Kind::Ordinary, "dir/sub", 6)?;
    let clean = campaign.root.display().to_string();
    assert!(clean.ends_with("/dir/sub"));
    let spelled = PathBuf::from(format!("{clean}//./"));
    let (code, report) = site.usage_pairs(&[(spelled, campaign.key())])?;
    assert_eq!(code, 0);
    let report = report.map_err(failure)?;
    assert_eq!(report["campaigns"][0]["folder"], json!(clean));
    let (_, plain) = site.usage_of(&[&campaign])?;
    assert_eq!(
        report["campaigns"][0]["folder"],
        plain.map_err(failure)?["campaigns"][0]["folder"]
    );
    Ok(())
}
