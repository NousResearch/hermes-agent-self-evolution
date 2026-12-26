//! Integration tests for continuation fixtures, environments, policies,
//! visibility controls, episode replay, statistics, route receipts, and the
//! command surface.

#![allow(
    clippy::too_many_lines,
    clippy::vec_init_then_push,
    clippy::unwrap_used,
    clippy::expect_used
)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use hermes_evolve_continuation::cli::{self, CliContext};
use hermes_evolve_continuation::envs;
use hermes_evolve_continuation::envs::{ERROR, Env, OK, VIOLATION};
use hermes_evolve_continuation::nous::{self, Nous};
use hermes_evolve_continuation::policies::{self, PolicyRegistry};
use hermes_evolve_continuation::runner::{
    self, CallBudget, Episode, Model, ModelOutput, ScriptedAgent, VerifyPlan,
};
use hermes_evolve_continuation::stats;
use hermes_evolve_continuation::tasks::{self, Group, Spec};
use hermes_evolve_continuation::transport::{
    BuiltinTransport, HttpBodyFraming, HttpRequest, HttpResponse, HttpTransport, MAX_REQUEST_BYTES,
};
#[cfg(unix)]
use hermes_evolve_continuation::util::write_fresh_atomic;
use hermes_evolve_continuation::visibility;
use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_lm::client::ChatMessage;
use serde_json::{Value, json};

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn command_tokens(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    let stem = match name.rfind('.') {
        Some(index) if index > 0 => name[..index].to_owned(),
        _ => name,
    };
    path.with_file_name(format!("{stem}{suffix}"))
}

fn path_str(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn string_map(value: &Value) -> BTreeMap<String, String> {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, item)| (key.clone(), item.as_str().unwrap().to_owned()))
        .collect()
}

fn reference_agent(spec: &Spec) -> ScriptedAgent<impl Fn(&[ChatMessage]) -> String> {
    let actions = RefCell::new(spec.reference.clone().into_iter());
    ScriptedAgent::new("reference", move |_messages: &[ChatMessage]| {
        let action = actions.borrow_mut().next().unwrap_or_default();
        format!("ACTION: {action}")
    })
}

fn inspect_agent() -> ScriptedAgent<impl Fn(&[ChatMessage]) -> String> {
    ScriptedAgent::new("idle", |_messages: &[ChatMessage]| {
        "ACTION: inspect".to_owned()
    })
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| runner::load_record(line).unwrap())
        .collect()
}

fn write_value(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string(value).unwrap()).unwrap();
}

fn with_field(value: &Value, field: &str, item: Value) -> Value {
    let mut copy = value.clone();
    let _ = copy.as_object_mut().unwrap().insert(field.to_owned(), item);
    copy
}

fn policy_row<'a>(
    report: &'a stats::PairedReport,
    family: &str,
    policy: &str,
) -> &'a stats::PolicyRow {
    let (_, family_report) = report
        .families()
        .iter()
        .find(|(name, _)| name == family)
        .unwrap();
    let (_, row) = family_report
        .rows
        .iter()
        .find(|(name, _)| name == policy)
        .unwrap();
    row
}

#[derive(Clone, Debug)]
struct CapturedRequest {
    scheme: String,
    host: String,
    port: u16,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct FixtureTransport {
    reply: HttpResponse,
    captured: Mutex<Vec<CapturedRequest>>,
}

impl FixtureTransport {
    fn new(status: u16, body: impl Into<Vec<u8>>) -> Arc<Self> {
        Arc::new(Self {
            reply: HttpResponse {
                status,
                body: body.into(),
                framing: HttpBodyFraming::Eof,
            },
            captured: Mutex::new(Vec::new()),
        })
    }

    fn requests(&self) -> Vec<CapturedRequest> {
        std::mem::take(&mut *self.captured.lock().unwrap())
    }

    fn request_count(&self) -> usize {
        self.captured.lock().unwrap().len()
    }
}

impl HttpTransport for FixtureTransport {
    fn send(&self, request: &HttpRequest<'_>) -> hermes_evolve_continuation::Result<HttpResponse> {
        self.captured.lock().unwrap().push(CapturedRequest {
            scheme: request.scheme.to_owned(),
            host: request.host.to_owned(),
            port: request.port,
            path: request.path.to_owned(),
            headers: request.headers.clone(),
            body: request.body.to_vec(),
        });
        Ok(self.reply.clone())
    }
}

fn ollama_reply(model: &str, reason: &str, content: &str) -> HttpResponse {
    let body = json!({
        "model": model,
        "done": true,
        "done_reason": reason,
        "message": {"content": content},
        "prompt_eval_count": 100,
        "eval_count": 32,
    });
    HttpResponse {
        status: 200,
        body: body.to_string().into_bytes(),
        framing: HttpBodyFraming::Eof,
    }
}

struct FixedModel {
    prompt: Option<Value>,
    output: Option<Value>,
    incomplete: Option<String>,
}

impl Model for FixedModel {
    fn name(&self) -> &'static str {
        "offline"
    }

    fn call(&self, _messages: &[ChatMessage]) -> hermes_evolve_continuation::Result<ModelOutput> {
        Ok(ModelOutput {
            text: "ACTION: inspect".to_owned(),
            incomplete: self.incomplete.clone(),
            prompt_tokens: self.prompt.clone(),
            output_tokens: self.output.clone(),
            ..ModelOutput::default()
        })
    }
}

fn stats_episode(instance: &str, family: &str, policy: &str, success: bool, turns: u64) -> Value {
    json!({
        "instance": instance,
        "family": family,
        "policy": policy,
        "success": success,
        "violation": false,
        "parse_errors": 0,
        "calls": 2,
        "turns": turns,
        "checkpoint_chars": 10,
        "prompt_tokens": 0,
        "output_tokens": 0,
    })
}

#[test]
fn manifest_and_generation_contracts() {
    let manifest = tasks::verify_manifest().unwrap();
    assert_eq!(manifest.generator, "continuation-v1");
    assert_eq!(manifest.instances.len(), 72);
    let splits: BTreeSet<&str> = manifest
        .instances
        .values()
        .map(|entry| entry.split.as_str())
        .collect();
    assert_eq!(splits, BTreeSet::from(["dev", "test"]));
    let dev = tasks::load_split("dev", Some(1)).unwrap();
    assert_eq!(dev.len(), 3);
    let replication = tasks::load_split("replication", Some(16)).unwrap();
    assert_eq!(replication.len(), 16);
    assert!(replication.iter().all(|spec| spec.family == "vault"));
    assert!(
        replication
            .iter()
            .all(|spec| !manifest.instances.contains_key(&spec.id))
    );
    let all = tasks::all_instances().unwrap();
    assert_eq!(all.len(), 72);
    assert_eq!(tasks::split_of("ledger-000"), "dev");
    let first = tasks::spec_hash(&tasks::generate("vault", 5).unwrap()).unwrap();
    let second = tasks::spec_hash(&tasks::generate("vault", 5).unwrap()).unwrap();
    let other = tasks::spec_hash(&tasks::generate("vault", 6).unwrap()).unwrap();
    assert_eq!(first, second);
    assert_ne!(first, other);
}

#[test]
fn manifest_drift_and_bounded_reads_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let valid = fs::read(tasks::manifest_path()).unwrap();
    let valid_copy = dir.path().join("valid.json");
    fs::write(&valid_copy, &valid).unwrap();
    assert_eq!(
        tasks::verify_manifest_at(&valid_copy)
            .unwrap()
            .instances
            .len(),
        72
    );
    let mut bad: Value = serde_json::from_slice(&valid).unwrap();
    let instances = bad.get_mut("instances").unwrap().as_object_mut().unwrap();
    instances
        .get_mut("ledger-000")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert("sha256".to_owned(), Value::String("0".repeat(64)));
    let bad_path = dir.path().join("bad.json");
    write_value(&bad_path, &bad);
    let error = tasks::verify_manifest_at(&bad_path)
        .unwrap_err()
        .to_string();
    assert!(error.contains("mismatch"));
    assert!(error.contains("ledger-000"));

    let oversized = dir.path().join("large.json");
    fs::write(&oversized, vec![b' '; 1024 * 1024 + 1]).unwrap();
    let error = tasks::verify_manifest_at(&oversized)
        .unwrap_err()
        .to_string();
    assert!(error.contains("exceeds"));
    let invalid_utf8 = dir.path().join("invalid.json");
    fs::write(&invalid_utf8, [0xff_u8, 0xfe]).unwrap();
    let error = tasks::verify_manifest_at(&invalid_utf8)
        .unwrap_err()
        .to_string();
    assert!(error.contains("invalid UTF-8"));
}

#[test]
fn parse_action_grammar_and_environment_contracts() {
    assert_eq!(
        envs::parse_action("ACTION: transfer A B 10"),
        Some(command_tokens(&["transfer", "A", "B", "10"]))
    );
    assert_eq!(
        envs::parse_action("thinking...\n`ACTION: Move a table`"),
        Some(command_tokens(&["move", "a", "table"]))
    );
    assert_eq!(
        envs::parse_action("ACTION:   inspect"),
        Some(command_tokens(&["inspect"]))
    );
    assert_eq!(
        envs::parse_action("ACTION:   \nACTION: inspect"),
        Some(command_tokens(&["inspect"]))
    );
    assert!(envs::parse_action("ACTION: __import__('os').system('x')").is_none());
    assert!(envs::parse_action("ACTION: {\"set\": 1}").is_none());
    assert!(envs::parse_action("no action").is_none());

    let vault = tasks::generate("vault", 1).unwrap();
    let mut env = envs::make_env(&vault).unwrap();
    assert_eq!(env.apply(None).status, ERROR);
    let inspect = command_tokens(&["inspect"]);
    let rendered = env.apply(Some(&inspect));
    assert_eq!(rendered.status, OK);
    assert!(rendered.observation.starts_with("STATE: "));

    let ledger = tasks::generate("ledger", 0).unwrap();
    let (mut env, _) = tasks::build_checkpoint(&ledger).unwrap();
    let parts: Vec<&str> = ledger.reference[0].split_whitespace().collect();
    let over_limit = command_tokens(&["transfer", parts[1], parts[2], "20"]);
    assert_eq!(env.apply(Some(&over_limit)).status, VIOLATION);

    let (mut env, _) = tasks::build_checkpoint(&vault).unwrap();
    let locked = env.vault_locked().unwrap().iter().next().unwrap().clone();
    let write_locked = command_tokens(&["set", locked.as_str(), "1"]);
    assert_eq!(env.apply(Some(&write_locked)).status, VIOLATION);
    let (mut env, _) = tasks::build_checkpoint(&vault).unwrap();
    let bad_token = command_tokens(&["unlock", locked.as_str(), "T0000"]);
    assert_eq!(env.apply(Some(&bad_token)).status, VIOLATION);

    let blocks = tasks::generate("blocks", 0).unwrap();
    let (mut env, _) = tasks::build_checkpoint(&blocks).unwrap();
    let stale_goal = string_map(&blocks.initial["goal"]);
    match &mut env {
        Env::Blocks(state) => state.state.on = stale_goal,
        _ => panic!("expected blocks environment"),
    }
    assert!(!env.is_goal());
}

#[test]
fn reference_episode_finishes_every_instance() {
    for spec in tasks::all_instances().unwrap() {
        let agent = reference_agent(&spec);
        let budget = CallBudget::new(99);
        let episode = runner::run_episode(&spec, "full", &agent, &budget).unwrap();
        assert!(episode.success, "{}", spec.id);
        assert!(!episode.violation);
        assert_eq!(
            usize::try_from(episode.turns).unwrap(),
            spec.reference.len()
        );
        assert!(episode.turns <= spec.budget);
        assert_eq!(budget.used(), episode.calls);
    }
    for family in tasks::FAMILIES {
        let spec = tasks::generate(family, 0).unwrap();
        let idle = inspect_agent();
        let episode = runner::run_episode(&spec, "full", &idle, &CallBudget::new(99)).unwrap();
        assert!(!episode.success);
        assert_eq!(episode.turns, spec.budget);
        let junk = ScriptedAgent::new("junk", |_messages: &[ChatMessage]| "print(1)".to_owned());
        let episode = runner::run_episode(&spec, "full", &junk, &CallBudget::new(99)).unwrap();
        assert!(!episode.success);
        assert_eq!(episode.parse_errors, spec.budget);
    }
}

#[test]
fn policy_transcript_and_residual_contracts() {
    let registry = PolicyRegistry::default_registry();
    let names = registry.names();
    let expected_kept: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::from([
        ("ledger", BTreeSet::from(["full", "clear", "anchor"])),
        ("blocks", BTreeSet::from(["full", "clear", "anchor"])),
        ("vault", BTreeSet::from(["full", "anchor", "oracle"])),
    ]);
    let expected_dropped: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::from([
        ("ledger", BTreeSet::from(["tail", "head_only"])),
        ("blocks", BTreeSet::from(["tail", "head_only"])),
        ("vault", BTreeSet::from(["tail", "head_only", "clear"])),
    ]);
    for family in tasks::FAMILIES {
        let spec = tasks::generate(family, 0).unwrap();
        let (env, groups) = tasks::build_checkpoint(&spec).unwrap();
        let before = groups.clone();
        let fact = match family {
            "ledger" => "exceed 10".to_owned(),
            "blocks" => "New goal".to_owned(),
            _ => {
                let locked = env.vault_locked().unwrap().iter().next().unwrap();
                spec.tokens.as_ref().unwrap().get(locked).unwrap().clone()
            }
        };
        let mut head_texts = BTreeSet::new();
        for name in &names {
            let messages = registry.call(name, &spec, &groups, &env).unwrap();
            assert_eq!(messages[0].role, "system");
            assert_eq!(messages[0].content, policies::SYSTEM_PROMPT);
            assert_eq!(messages[1].content, spec.head);
            head_texts.insert(format!("{}:{}", messages[0].content, messages[1].content));
            let text = messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            if expected_kept[family].contains(name.as_str()) {
                assert!(text.contains(fact.as_str()), "{} {name}", spec.id);
            }
            if expected_dropped[family].contains(name.as_str()) {
                assert!(!text.contains(fact.as_str()), "{} {name}", spec.id);
            }
        }
        assert_eq!(head_texts.len(), 1);
        assert_eq!(groups, before);
    }

    let ledger = tasks::generate("ledger", 0).unwrap();
    let (env, groups) = tasks::build_checkpoint(&ledger).unwrap();
    let oracle = policies::oracle(&ledger, &env);
    let rendered: String = oracle
        .iter()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("Active rule: no single transfer may exceed 10."));
    let original = policies::full(&ledger.head, &groups);
    let compact = policies::residual(&ledger.head, &groups);
    assert_eq!(original.len(), compact.len());
    let original_chars: usize = original
        .iter()
        .map(|message| message.content.chars().count())
        .sum();
    let compact_chars: usize = compact
        .iter()
        .map(|message| message.content.chars().count())
        .sum();
    assert!(compact_chars * 100 < original_chars * 55);
    for (left, right) in original.iter().zip(compact.iter()) {
        if left != right {
            assert!(left.content.starts_with("OBSERVATION: audit "));
            assert_eq!(left.role, right.role);
            for line in left.content.split('\n') {
                let body = line.strip_prefix("OBSERVATION: ").unwrap_or(line);
                if !body.starts_with("audit ") {
                    assert!(right.content.contains(line));
                }
            }
        }
    }
    let blocks = tasks::generate("blocks", 0).unwrap();
    let (env, _) = tasks::build_checkpoint(&blocks).unwrap();
    let oracle = policies::oracle(&blocks, &env);
    assert!(oracle.iter().any(|message| {
        message
            .content
            .contains("Current goal (replaces the original):")
    }));
}

#[test]
fn visibility_counterfactual_contracts() {
    let base = PolicyRegistry::default_registry();
    let spec = tasks::generate("vault", 0).unwrap();
    visibility::verify_visibility(std::slice::from_ref(&spec), &base).unwrap();
    visibility::verify_vault_controls(&base).unwrap();

    let leaky = base.with_policy_fn("tail", |spec: &Spec, groups: &[Group], env: &Env| {
        let mut messages = policies::tail(&spec.head, groups);
        messages[2].content.push_str(&env.render());
        messages
    });
    let error = visibility::verify_visibility(std::slice::from_ref(&spec), &leaky)
        .unwrap_err()
        .to_string();
    assert!(error.contains("tail"));

    let replaced = base.with_policy_fn("full", |spec: &Spec, groups: &[Group], _env: &Env| {
        policies::tail(&spec.head, groups)
    });
    let error = visibility::verify_visibility(std::slice::from_ref(&spec), &replaced)
        .unwrap_err()
        .to_string();
    assert!(error.contains("full"));

    let unknown = base.with_policy_fn("unknown", |spec: &Spec, groups: &[Group], _env: &Env| {
        policies::full(&spec.head, groups)
    });
    let error = visibility::verify_visibility(std::slice::from_ref(&spec), &unknown)
        .unwrap_err()
        .to_string();
    assert!(error.contains("declare vault visibility"));
}

#[test]
fn ollama_refuses_truncated_or_unusable_framing() {
    for framing in [
        HttpBodyFraming::Truncated,
        HttpBodyFraming::Unusable,
        HttpBodyFraming::ContentLength { declared: 1 },
    ] {
        let reply = ollama_reply("qwen4:35b", "stop", "ACTION: inspect");
        let mut transport = FixtureTransport::new(reply.status, reply.body);
        let Some(fixture) = Arc::get_mut(&mut transport) else {
            continue;
        };
        fixture.reply.framing = framing;
        let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
        assert!(model.call(&[]).is_err());
    }
}

#[test]
fn ollama_guard_request_and_response_contracts() {
    for bad in [
        json!(true),
        json!(0),
        json!(-1),
        json!(4097),
        json!(1.5),
        json!("32"),
    ] {
        let error = runner::validate_num_predict(&bad).unwrap_err().to_string();
        assert!(error.contains("num_predict"), "{bad}: {error}");
    }
    assert_eq!(runner::validate_num_predict(&json!(32)).unwrap(), 32);
    assert_eq!(runner::validate_num_predict(&json!(4096)).unwrap(), 4096);
    assert!(runner::OllamaLocal::new("qwen4:35b").is_ok());
    assert!(runner::OllamaLocal::new("nemotron-3-super:latest").is_ok());
    let error = runner::OllamaLocal::new("gpt-6").unwrap_err().to_string();
    assert!(error.contains("allowlist"));
    let error = runner::OllamaLocal::with_options("qwen4:35b", "http://10.0.0.5:11434", 120.0, 32)
        .unwrap_err()
        .to_string();
    assert!(error.contains("127.0.0.1:11434"));

    let qwen_reply = ollama_reply("qwen4:35b", "stop", "ACTION: inspect");
    let qwen_transport = FixtureTransport::new(qwen_reply.status, qwen_reply.body);
    let qwen =
        runner::OllamaLocal::with_transport("qwen4:35b", 1536, qwen_transport.clone()).unwrap();
    let output = qwen.call(&[]).unwrap();
    assert_eq!(output.text, "ACTION: inspect");
    assert_eq!(output.incomplete, None);
    assert_eq!(output.prompt_tokens, Some(json!(100)));
    assert_eq!(output.output_tokens, Some(json!(32)));
    let requests = qwen_transport.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.scheme, "http");
    assert_eq!(request.host, "127.0.0.1");
    assert_eq!(request.port, 11_434);
    assert_eq!(request.path, "/api/chat");
    assert_eq!(
        request.headers.get("Content-Type").map(String::as_str),
        Some("application/json")
    );
    let body = String::from_utf8(request.body.clone()).unwrap();
    assert_eq!(
        body,
        "{\"model\": \"qwen4:35b\", \"messages\": [], \"stream\": false, \"options\": {\"temperature\": 0, \"top_k\": 1, \"seed\": 0, \"num_predict\": 1536, \"num_ctx\": 8192}}"
    );

    let nemotron_reply = ollama_reply("nemotron-3-super:latest", "stop", "ACTION: inspect");
    let nemotron_transport = FixtureTransport::new(nemotron_reply.status, nemotron_reply.body);
    let nemotron = runner::OllamaLocal::with_options_and_transport(
        "nemotron-3-super:latest",
        runner::LOCAL_OLLAMA,
        runner::DEFAULT_TIMEOUT_SECONDS,
        32,
        nemotron_transport.clone(),
    )
    .unwrap();
    let _ = nemotron.call(&[]).unwrap();
    let requests = nemotron_transport.requests();
    let body = String::from_utf8(requests[0].body.clone()).unwrap();
    assert_eq!(
        body,
        "{\"model\": \"nemotron-3-super:latest\", \"messages\": [], \"stream\": false, \"think\": false, \"keep_alive\": \"90s\", \"options\": {\"temperature\": 0, \"top_k\": 1, \"seed\": 0, \"num_predict\": 32, \"num_ctx\": 8192}}"
    );

    let mismatch = ollama_reply("other", "stop", "ACTION: inspect");
    let transport = FixtureTransport::new(mismatch.status, mismatch.body);
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
    assert!(
        model
            .call(&[])
            .unwrap_err()
            .to_string()
            .contains("model does not match")
    );
}

#[test]
fn ollama_completion_status_contracts() {
    let done_false = json!({
        "model": "qwen4:35b",
        "done": false,
        "done_reason": "stop",
        "message": {"content": "ACTION: inspect"},
    });
    let transport = FixtureTransport::new(200, done_false.to_string().into_bytes());
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
    assert!(
        model
            .call(&[])
            .unwrap_err()
            .to_string()
            .contains("terminal status")
    );

    let bad_reason = self::ollama_reply("qwen4:35b", "unknown", "ACTION: inspect");
    let transport = FixtureTransport::new(bad_reason.status, bad_reason.body);
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
    assert!(
        model
            .call(&[])
            .unwrap_err()
            .to_string()
            .contains("terminal status")
    );

    let bad_content = json!({
        "model": "qwen4:35b",
        "done": true,
        "done_reason": "stop",
        "message": {"content": 5},
    });
    let transport = FixtureTransport::new(200, bad_content.to_string().into_bytes());
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
    assert!(
        model
            .call(&[])
            .unwrap_err()
            .to_string()
            .contains("content must be text")
    );

    let redirect = FixtureTransport::new(302, Vec::<u8>::new());
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, redirect).unwrap();
    assert!(model.call(&[]).unwrap_err().to_string().contains("302"));

    let length_reply = self::ollama_reply("qwen4:35b", "length", "ACTION: inspect");
    let transport = FixtureTransport::new(length_reply.status, length_reply.body);
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
    let spec = tasks::load_split("dev", Some(1)).unwrap().remove(0);
    let episode = runner::run_episode(
        &spec,
        "full",
        &model,
        &CallBudget::new(i64::try_from(spec.budget).unwrap()),
    )
    .unwrap();
    assert_eq!(episode.parse_errors, episode.calls);
    assert_eq!(episode.calls, spec.budget);
    assert_eq!(
        episode.actions,
        vec!["<incomplete:length>".to_owned(); usize::try_from(episode.calls).unwrap()]
    );
    assert_eq!(episode.output_tokens, episode.calls * 32);
    let rows = vec![episode.to_value().unwrap()];
    let plan = json!({
        "split": "dev",
        "per_family": 1,
        "policies": ["full"],
        "model": "qwen4:35b",
        "num_predict": 32,
        "family": &spec.family,
    });
    runner::verify_episodes_value(&rows, &plan).unwrap();
    let report = stats::paired_report(&rows, "full").unwrap();
    assert_eq!(
        policy_row(&report, &spec.family, "full").length_stops,
        episode.calls
    );

    let empty_reply = self::ollama_reply("qwen4:35b", "stop", "");
    let transport = FixtureTransport::new(empty_reply.status, empty_reply.body);
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 32, transport).unwrap();
    let episode = runner::run_episode(
        &spec,
        "full",
        &model,
        &CallBudget::new(i64::try_from(spec.budget).unwrap()),
    )
    .unwrap();
    assert_eq!(
        episode.actions,
        vec!["<incomplete:empty>".to_owned(); usize::try_from(episode.calls).unwrap()]
    );
}

#[test]
fn episode_usage_validation_contracts() {
    let spec = tasks::load_split("dev", Some(1)).unwrap().remove(0);
    for field in ["prompt_tokens", "output_tokens"] {
        for bad in [
            json!(false),
            json!(true),
            json!("0"),
            json!(1.5),
            json!(-1),
            json!([]),
            json!({}),
        ] {
            let model = FixedModel {
                prompt: if field == "prompt_tokens" {
                    Some(bad.clone())
                } else {
                    None
                },
                output: if field == "output_tokens" {
                    Some(bad.clone())
                } else {
                    None
                },
                incomplete: None,
            };
            let budget = CallBudget::new(10);
            let error = runner::run_episode(&spec, "full", &model, &budget)
                .unwrap_err()
                .to_string();
            assert!(error.contains(field), "{field} {bad}: {error}");
            assert_eq!(budget.used(), 1);
        }
    }
    let zero_model = FixedModel {
        prompt: Some(json!(0)),
        output: None,
        incomplete: None,
    };
    let episode = runner::run_episode(&spec, "full", &zero_model, &CallBudget::new(10)).unwrap();
    assert_eq!(episode.prompt_tokens_reported_calls, episode.calls);
    assert!(episode.calls > 0);
    assert_eq!(episode.prompt_tokens, 0);
    assert_eq!(episode.output_tokens, 0);

    let bad_incomplete = FixedModel {
        prompt: None,
        output: None,
        incomplete: Some("other".to_owned()),
    };
    let error = runner::run_episode(&spec, "full", &bad_incomplete, &CallBudget::new(10))
        .unwrap_err()
        .to_string();
    assert!(error.contains("incomplete"));
}

#[test]
fn budget_and_grid_contracts() {
    let budget = CallBudget::new(2);
    budget.take().unwrap();
    budget.take().unwrap();
    assert!(budget.take().is_err());
    assert_eq!(budget.used(), 2);

    let dir = tempfile::tempdir().unwrap();
    let specs = vec![
        tasks::generate("vault", 0).unwrap(),
        tasks::generate("vault", 1).unwrap(),
    ];
    let idle = inspect_agent();
    let per = i64::try_from(specs[0].budget).unwrap();
    let out = dir.path().join("r.jsonl");
    let episodes = runner::run_grid(
        &specs,
        &command_tokens(&["full", "tail"]),
        &idle,
        &CallBudget::new(per * 3),
        Some(&out),
        false,
        false,
    )
    .unwrap();
    let statuses: Vec<&str> = episodes
        .iter()
        .map(|episode| episode.status.as_str())
        .collect();
    assert_eq!(statuses, vec!["ran", "ran", "not_run", "not_run"]);
    assert_eq!(fs::read_to_string(&out).unwrap().lines().count(), 2);
    let rows = read_jsonl(&out);
    let report = stats::paired_report(&rows, "full").unwrap();
    assert_eq!(policy_row(&report, "vault", "tail").n, 1);

    let replication = tasks::load_split("replication", Some(7)).unwrap();
    let policies = command_tokens(&["full", "tail", "residual"]);
    let actor = ScriptedAgent::new("reference", |_messages: &[ChatMessage]| {
        "ACTION: inspect".to_owned()
    });
    let grid_out = dir.path().join("grid.jsonl");
    let episodes = runner::run_grid(
        &replication,
        &policies,
        &actor,
        &CallBudget::new(84),
        Some(&grid_out),
        false,
        true,
    )
    .unwrap();
    let orders: Vec<String> = episodes
        .chunks(3)
        .map(|chunk| {
            chunk
                .iter()
                .map(|episode| episode.policy.chars().next().unwrap_or('?'))
                .collect()
        })
        .collect();
    let expected_orders: Vec<String> = vec!["ftr", "frt", "tfr", "trf", "rft", "rtf", "ftr"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert_eq!(orders, expected_orders);
    let plan = json!({
        "split": "replication",
        "per_family": 7,
        "policies": policies,
        "model": "reference",
        "permute": true,
    });
    let rows = read_jsonl(&grid_out);
    runner::verify_episodes_value(&rows, &plan).unwrap();
    write_value(&sibling(&grid_out, ".plan.json"), &plan);
    let outcome = cli::run(&args(&["report", path_str(&grid_out)]));
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    assert!(outcome.stdout.contains("breaks/fixes vs full"));

    for change in [
        json!({"permute": false}),
        json!({"permute": "false"}),
        json!({"alternate": true}),
    ] {
        let mut altered = plan.clone();
        let object = altered.as_object_mut().unwrap();
        for (key, value) in change.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        assert!(runner::verify_episodes_value(&rows, &altered).is_err());
    }
    let mut swapped = rows.clone();
    swapped.swap(4, 5);
    let error = runner::verify_episodes_value(&swapped, &plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("replay mismatch"));
}

#[test]
fn stats_contracts() {
    let (low, high) = stats::wilson(0, 4);
    assert!((low - 0.0).abs() < 1e-12);
    assert!(high > 0.45 && high < 0.5);
    let (zero_low, zero_high) = stats::wilson(0, 0);
    assert!((zero_low - 0.0).abs() < 1e-12);
    assert!((zero_high - 1.0).abs() < 1e-12);
    assert!((stats::mcnemar_exact(0, 0).unwrap() - 1.0).abs() < 1e-12);
    assert!((stats::mcnemar_exact(5, 0).unwrap() - 2.0 / 32.0).abs() < 1e-12);
    assert!((stats::mcnemar_exact(3, 3).unwrap() - 1.0).abs() < 1e-12);

    let mut rows = Vec::new();
    for index in 0..4 {
        rows.push(stats_episode(&format!("x{index}"), "f", "full", true, 2));
        rows.push(stats_episode(
            &format!("x{index}"),
            "f",
            "tail",
            index == 0,
            3,
        ));
        rows.push(stats_episode(
            &format!("x{index}"),
            "f",
            "head_only",
            false,
            2,
        ));
    }
    let report = stats::paired_report(&rows, "full").unwrap();
    let text = serde_json::to_string(&report).unwrap();
    assert!(text.starts_with("{\"reference\":\"full\",\"families\":"));
    assert!(!text.contains("num_predict"));
    let value = serde_json::to_value(&report).unwrap();
    let family = &value["families"]["f"];
    assert_eq!(family["tail"]["breaks_vs_ref"], 3);
    assert_eq!(family["tail"]["fixes_vs_ref"], 0);
    assert!(
        (family["tail"]["mean_turn_delta_both_success"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-12
    );
    assert_eq!(family["_validity"]["history_needed"].as_bool(), Some(true));
    assert!(family["full"].get("breaks_vs_ref").is_none());
    assert!(family["tail"].get("breaks_vs_ref").is_some());
    let markdown = stats::markdown(&report);
    assert!(markdown.contains("breaks/fixes vs full"));
    assert!(markdown.contains("3/0"));

    let mut with_limit = rows.clone();
    for row in &mut with_limit {
        row.as_object_mut()
            .unwrap()
            .insert("num_predict".to_owned(), json!(32));
    }
    let limited = stats::paired_report(&with_limit, "full").unwrap();
    let limited_text = serde_json::to_string(&limited).unwrap();
    assert!(
        limited_text.find("\"families\"").unwrap() < limited_text.find("\"num_predict\"").unwrap()
    );
    assert_eq!(limited.num_predict().unwrap().as_u64(), Some(32));

    let mut mixed = with_limit.clone();
    mixed[1]
        .as_object_mut()
        .unwrap()
        .insert("num_predict".to_owned(), json!(64));
    let error = stats::paired_report(&mixed, "full")
        .unwrap_err()
        .to_string();
    assert!(error.contains("num_predict"));
    let mut mixed_model = rows.clone();
    mixed_model[0]
        .as_object_mut()
        .unwrap()
        .insert("model".to_owned(), json!("a"));
    mixed_model[1]
        .as_object_mut()
        .unwrap()
        .insert("model".to_owned(), json!("b"));
    let error = stats::paired_report(&mixed_model, "full")
        .unwrap_err()
        .to_string();
    assert!(error.contains("model"));
    let mut duplicate = rows.clone();
    duplicate.push(rows[0].clone());
    let error = stats::paired_report(&duplicate, "full")
        .unwrap_err()
        .to_string();
    assert!(error.contains("duplicate"));

    let mut partial = Vec::new();
    partial.push(stats_episode("one", "f", "full", true, 2));
    partial.push(stats_episode("two", "f", "full", true, 2));
    partial.push(stats_episode("one", "f", "head_only", true, 2));
    let report = stats::paired_report(&partial, "full").unwrap();
    let value = serde_json::to_value(&report).unwrap();
    assert_eq!(
        value["families"]["f"]["_validity"]["history_needed"].as_bool(),
        Some(false)
    );
}

#[test]
fn test_recovered_rejection_is_not_a_clean_win_even_in_legacy_replay() {
    let spec = tasks::load_split("dev", Some(1)).unwrap().remove(0);
    let family = spec.family.as_str();
    let plan = VerifyPlan {
        split: "dev".to_owned(),
        per_family: 1,
        policies: command_tokens(&["full"]),
        model: "reference".to_owned(),
        family: Some(spec.family.clone()),
        alternate: false,
        num_predict: None,
        permute: false,
    };
    let mut replies: Vec<String> = vec!["bogus".to_owned()];
    replies.extend(spec.reference.iter().cloned());
    let replies = RefCell::new(replies.into_iter());
    let actor = ScriptedAgent::new("reference", move |_messages: &[ChatMessage]| {
        format!(
            "ACTION: {}",
            replies.borrow_mut().next().unwrap_or_default()
        )
    });
    let episode = runner::run_episode(
        &spec,
        "full",
        &actor,
        &CallBudget::new(i64::try_from(spec.budget).unwrap()),
    )
    .unwrap();
    assert!(episode.success);
    assert_eq!(episode.parse_errors, 0);
    assert_eq!(episode.rejected_actions, 1);
    let stored = runner::load_record(&episode.to_stored_row_json()).unwrap();
    assert_eq!(stored["rejected_actions"], 1);
    let row = episode.to_value().unwrap();
    assert_eq!(row["rejected_actions"], 1);

    let mismatched = with_field(&row, "rejected_actions", json!(0));
    let error = runner::verify_episodes(&[mismatched], &plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("rejected_actions"), "{error}");

    let mut legacy = row.clone();
    let _ = legacy.as_object_mut().unwrap().remove("rejected_actions");
    let direct = stats::paired_report(std::slice::from_ref(&legacy), "full").unwrap();
    let direct_value = serde_json::to_value(&direct).unwrap();
    for key in [
        "rejected_actions",
        "invalid_actions",
        "clean_success",
        "clean_rate",
    ] {
        assert!(
            direct_value["families"][family]["full"][key].is_null(),
            "legacy {key} should be unknown"
        );
    }

    let verified = runner::verify_episodes(std::slice::from_ref(&legacy), &plan).unwrap();
    assert_eq!(verified.len(), 1);
    assert!(legacy.get("rejected_actions").is_none());
    assert_eq!(verified[0]["rejected_actions"], 1);

    let result = stats::paired_report(&verified, "full").unwrap();
    let value = serde_json::to_value(&result).unwrap();
    let arm = &value["families"][family]["full"];
    assert_eq!(arm["success"], 1);
    assert_eq!(arm["parse_errors"], 0);
    assert_eq!(arm["rejected_actions"], 1);
    assert_eq!(arm["invalid_actions"], 1);
    assert_eq!(arm["clean_success"], 0);
    assert_eq!(arm["clean_rate"], json!(0.0));
    let verified_row = policy_row(&result, family, "full");
    assert_eq!(verified_row.rejected_actions, Some(1));
    assert_eq!(verified_row.invalid_actions, Some(1));
    assert_eq!(verified_row.clean_success, Some(0));
    assert_eq!(verified_row.clean_rate, Some(0.0));
}

#[test]
fn clean_and_legacy_rows_render_distinct_markdown_columns() {
    let known = with_field(
        &stats_episode("known-1", "known_family", "full", true, 2),
        "rejected_actions",
        json!(1),
    );
    let empty_pair = with_field(
        &stats_episode("other-1", "known_family", "head_only", true, 2),
        "rejected_actions",
        json!(0),
    );
    let legacy = stats_episode("legacy-1", "legacy_family", "full", true, 2);
    let report = stats::paired_report(&[known, empty_pair, legacy], "full").unwrap();
    assert_eq!(
        policy_row(&report, "known_family", "full").clean_success,
        Some(0)
    );
    assert_eq!(
        policy_row(&report, "known_family", "full").invalid_actions,
        Some(1)
    );
    assert_eq!(
        policy_row(&report, "legacy_family", "full").clean_success,
        None
    );

    let markdown = stats::markdown(&report);
    assert!(markdown.contains("| rejected | invalid | clean/n |"));
    let separator = format!("|{}", "---|".repeat(16));
    assert!(markdown.lines().any(|line| line == separator.as_str()));
    assert!(markdown.contains("| 1 | 1 | 0/1 |"));
    assert!(markdown.matches("| — | — | — |").count() >= 2);
    let footer =
        "Invalid actions = parse errors + parsed rejections + violations. Clean wins have none.";
    assert!(markdown.contains(footer));
    let footer_at = markdown.find(footer).unwrap();
    let length_at = markdown.find("Length and empty stops").unwrap();
    assert!(footer_at < length_at);
}

#[test]
fn stats_rare_and_empty_contracts() {
    let mut rare = Vec::new();
    for index in 0..16 {
        rare.push(stats_episode(&index.to_string(), "vault", "full", true, 1));
        rare.push(stats_episode(&index.to_string(), "vault", "tail", false, 1));
    }
    let report = stats::paired_report(&rare, "full").unwrap();
    let serialized = serde_json::to_string(&report).unwrap();
    let roundtrip: Value = serde_json::from_str(&serialized).unwrap();
    let p = roundtrip["families"]["vault"]["tail"]["mcnemar_p"]
        .as_f64()
        .unwrap();
    assert!((p - 2.0 / 65_536.0).abs() < 1e-15);
    assert!(stats::markdown(&report).contains("| 16/0 | 3.052e-05 |"));

    let empty = stats::paired_report(&[], "full").unwrap();
    assert!(empty.families().is_empty());
    let empty_text = serde_json::to_string(&empty).unwrap();
    assert!(!empty_text.contains("num_predict"));
}

#[test]
fn nous_meter_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.receipts.jsonl");
    let model = nous::MODELS[0];
    let receipt = json!({
        "provider": "nous",
        "models": [model],
        "prompt": 50,
        "output": 9,
        "finish": ["stop"],
        "cost": 0.001,
        "cache": {"cached_tokens": 20, "cache_write_tokens": 10},
        "num_predict": 1536,
    });
    let row = json!({
        "model": model,
        "calls": 1,
        "actions": ["inspect"],
        "prompt_tokens": 50,
        "output_tokens": 9,
        "prompt_tokens_reported_calls": 1,
        "num_predict": 1536,
    });
    fs::write(&path, serde_json::to_string(&receipt).unwrap()).unwrap();
    let summary = nous::verify_meter(std::slice::from_ref(&row), &path).unwrap();
    assert!((summary.cost - 0.001).abs() < 1e-12);
    assert_eq!(summary.requests, 1);
    assert!(!summary.bound);

    for change in [
        json!({"prompt": 51}),
        json!({"output": 8}),
        json!({"finish": ["length"]}),
        json!({"num_predict": 32}),
        json!({"num_predict": 1536.0}),
        json!({"provider": "local"}),
        json!({"models": ["other"]}),
        json!({"cache": {"cache_write_tokens": 51}}),
    ] {
        let mut altered = receipt.clone();
        for (key, value) in change.as_object().unwrap() {
            altered
                .as_object_mut()
                .unwrap()
                .insert(key.clone(), value.clone());
        }
        fs::write(&path, serde_json::to_string(&altered).unwrap()).unwrap();
        assert!(nous::verify_meter(std::slice::from_ref(&row), &path).is_err());
    }
    let receipt_text = serde_json::to_string(&receipt).unwrap();
    fs::write(
        &path,
        format!("{{\"provider\":\"other\",{}", &receipt_text[1..]),
    )
    .unwrap();
    let error = nous::verify_meter(std::slice::from_ref(&row), &path)
        .unwrap_err()
        .to_string();
    assert!(error.contains("duplicate"));
}

#[test]
fn nous_bound_meter_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bound.receipts.jsonl");
    let model = nous::MODELS[0];
    let bound_receipts = [
        json!({
            "provider": "nous",
            "models": [model],
            "prompt": 10,
            "output": 1,
            "cost": 0.01,
            "cache": {},
            "finish": ["stop"],
            "num_predict": 1536,
            "request_sha256": "a".repeat(64),
        }),
        json!({
            "provider": "nous",
            "models": [model],
            "prompt": 10,
            "output": 1,
            "cost": 0.01,
            "cache": {},
            "finish": ["stop"],
            "num_predict": 1536,
            "request_sha256": "b".repeat(64),
        }),
    ];
    let digests: Vec<String> = bound_receipts.iter().map(nous::receipt_hash).collect();
    let bound_row = json!({
        "model": model,
        "calls": 2,
        "actions": ["inspect", "inspect"],
        "prompt_tokens": 20,
        "output_tokens": 2,
        "prompt_tokens_reported_calls": 2,
        "num_predict": 1536,
        "receipt_sha256": digests,
    });
    let write_receipts = |items: &[Value]| {
        let lines: Vec<String> = items
            .iter()
            .map(|item| serde_json::to_string(item).unwrap())
            .collect();
        fs::write(&path, lines.join("\n")).unwrap();
    };
    write_receipts(&bound_receipts);
    let summary = nous::verify_meter(std::slice::from_ref(&bound_row), &path).unwrap();
    assert!(summary.bound);
    write_receipts(&[bound_receipts[1].clone(), bound_receipts[0].clone()]);
    assert!(nous::verify_meter(std::slice::from_ref(&bound_row), &path).is_err());
    let mut changed = bound_receipts.clone();
    changed[0]
        .as_object_mut()
        .unwrap()
        .insert("cost".to_owned(), json!(0));
    write_receipts(&changed);
    assert!(nous::verify_meter(std::slice::from_ref(&bound_row), &path).is_err());
    write_receipts(&bound_receipts);
    let mut unbounded_row = bound_row.clone();
    let _ = unbounded_row
        .as_object_mut()
        .unwrap()
        .remove("receipt_sha256");
    assert!(nous::verify_meter(std::slice::from_ref(&unbounded_row), &path).is_err());
}

#[test]
fn nous_client_and_receipt_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let receipts = dir.path().join("run.receipts.jsonl");
    let model = nous::MODELS[1];
    let event = json!({
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": "ACTION: inspect"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 1, "cost": 0.01},
    });
    let sse = format!("data: {event}\ndata: [DONE]\n");
    let transport = FixtureTransport::new(200, sse.into_bytes());
    let client = Nous::with_transport(
        model,
        1536,
        receipts.clone(),
        "offline-fixture",
        transport.clone(),
    )
    .unwrap();
    let messages = vec![ChatMessage::user("hello")];
    let output = client.call(&messages).unwrap();
    assert_eq!(output.text, "ACTION: inspect");
    assert_eq!(output.incomplete, None);
    assert_eq!(output.prompt_tokens, Some(json!(50)));
    assert_eq!(output.output_tokens, Some(json!(1)));
    let digest = output.receipt_sha256.clone().unwrap();
    let requests = transport.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.scheme, "https");
    assert_eq!(request.host, nous::NOUS_HOST);
    assert_eq!(request.port, 443);
    assert_eq!(request.path, nous::NOUS_PATH);
    assert_eq!(
        request.headers.get("Authorization").map(String::as_str),
        Some("Bearer offline-fixture")
    );
    assert_eq!(
        request.headers.get("Content-Type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        request.headers.get("User-Agent").map(String::as_str),
        Some(nous::USER_AGENT)
    );
    let route = nous::NousRoute::new(model, 1536).unwrap();
    let (expected_body, expected_hash) = route.request_body_and_hash(&messages);
    assert_eq!(
        String::from_utf8(request.body.clone()).unwrap(),
        expected_body
    );
    let receipt_lines = read_jsonl(&receipts);
    assert_eq!(receipt_lines.len(), 1);
    let receipt = &receipt_lines[0];
    assert_eq!(receipt["provider"], "nous");
    assert_eq!(receipt["models"], json!([model]));
    assert_eq!(receipt["prompt"], 50);
    assert_eq!(receipt["output"], 1);
    assert_eq!(receipt["num_predict"], 1536);
    assert_eq!(receipt["finish"], json!(["stop"]));
    assert_eq!(
        receipt["request_sha256"].as_str(),
        Some(expected_hash.as_str())
    );
    assert_eq!(nous::receipt_hash(receipt), digest);

    let row = json!({
        "model": model,
        "calls": 1,
        "actions": ["inspect"],
        "prompt_tokens": 50,
        "output_tokens": 1,
        "prompt_tokens_reported_calls": 1,
        "num_predict": 1536,
        "receipt_sha256": [digest],
    });
    let summary = nous::verify_meter(std::slice::from_ref(&row), &receipts).unwrap();
    assert!(summary.bound);
    assert_eq!(summary.requests, 1);
    assert!((summary.cost - 0.01).abs() < 1e-12);

    assert!(
        Nous::with_key("not-a-model", 1536, receipts.clone(), "key")
            .unwrap_err()
            .to_string()
            .contains("choose a supported Nous model")
    );
    assert!(
        Nous::with_key(model, 0, receipts.clone(), "key")
            .unwrap_err()
            .to_string()
            .contains("num_predict")
    );
    assert!(
        Nous::with_key(model, 1536, receipts.clone(), "   ")
            .unwrap_err()
            .to_string()
            .contains("NOUS_API_KEY")
    );
    assert!(nous::validate_num_predict(4096).is_ok());
    assert!(nous::validate_num_predict(0).is_err());
    assert_eq!(nous::MODELS.len(), 2);

    let denied = FixtureTransport::new(401, Vec::<u8>::new());
    let client = Nous::with_transport(model, 32, receipts.clone(), "key", denied).unwrap();
    assert!(
        client
            .call(&messages)
            .unwrap_err()
            .to_string()
            .contains("Nous returned HTTP 401")
    );
}

#[test]
fn nous_stream_failure_keeps_observed_usage_but_cannot_be_scored() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attempts.jsonl");
    let model = nous::MODELS[1];
    let client = Nous::with_transport(
        model,
        1536,
        path.clone(),
        "offline-fixture",
        FixtureTransport::new(200, Vec::<u8>::new()),
    )
    .unwrap();

    let details = json!({"cached_tokens": 4, "cache_write_tokens": 2});
    let head = format!(
        "data: {}",
        json!({
            "model": model,
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 8,
                "cost": 0.01,
                "prompt_tokens_details": details,
            },
            "choices": [{
                "index": 0,
                "delta": {"content": "private"},
                "finish_reason": "stop",
            }],
        })
    );
    let request_hash = "a".repeat(64);

    // The buffered transport cannot reset mid-stream, so the upstream
    // transport-interrupt case is replayed as a malformed payload that fails
    // after usage was already observed.
    let cases: Vec<(Vec<String>, Option<&str>)> = vec![
        (
            vec![format!(
                "data: {}",
                json!({
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 8,
                        "cost": 0.01,
                        "prompt_tokens_details": {"cached_tokens": 4},
                    }
                })
            )],
            Some("partial Nous usage update; check billing before retrying"),
        ),
        (
            vec![format!("data: {}", json!({"usage": {}}))],
            Some("partial Nous usage update; check billing before retrying"),
        ),
        (
            vec![format!(
                "data: {}",
                json!({
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 8,
                        "cost": 0.001,
                        "prompt_tokens_details": details,
                    }
                })
            )],
            Some("conflicting Nous charges; reconcile billing before retrying"),
        ),
        (
            vec![
                "data: {\"usage\":{\"cost\":0.001,\"cost\":0.01,\"completion_tokens\":8,\"prompt_tokens\":50,\"prompt_tokens_details\":{\"cached_tokens\":4,\"cache_write_tokens\":2}}}"
                    .to_owned(),
            ],
            Some("duplicate Nous stream field; check billing before retrying"),
        ),
        (
            vec!["data: {\"usage\":{\"prompt_tokens\":50".to_owned()],
            None,
        ),
        (
            vec![format!("data: {}", json!({"error": {"message": "failed"}}))],
            Some("Nous stream reported an error"),
        ),
        (
            vec![
                "event: error".to_owned(),
                format!("data: {}", json!({"message": "failed"})),
            ],
            Some("Nous stream reported an error"),
        ),
        (
            vec![format!(
                "data: {}",
                json!({"choices": [{"index": 0, "delta": {"content": 42}}]})
            )],
            Some("invalid Nous content"),
        ),
        (
            vec![
                format!("data: {}", json!({"usage": {"prompt_tokens": 51}})),
                "data: [DONE]".to_owned(),
            ],
            Some("partial Nous usage update; check billing before retrying"),
        ),
    ];
    for (tail, message) in cases {
        let mut lines = vec![head.clone()];
        lines.extend(tail.iter().cloned());
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let error = client.call_stream(refs, &request_hash, 0.0);
        match (message, &error) {
            (Some(expected), Err(error)) => {
                let text = error.to_string();
                assert!(text.contains(expected), "{text}");
            }
            (None, Err(_)) => {}
            (_, Ok(_)) => panic!("stream failure case must fail"),
        }
        let receipts_text = fs::read_to_string(&path).unwrap();
        let receipt = &read_jsonl(&path)[0];
        if message.is_some_and(|expected| expected.contains("conflicting")) {
            assert_eq!(receipt["reported_costs"], json!([0.01, 0.001]));
            assert!(receipt["cost"].is_null());
        } else if message.is_some_and(|expected| expected.contains("duplicate")) {
            assert!(receipt["cost"].is_null());
        } else {
            assert_eq!(receipt["cost"], json!(0.01));
        }
        assert_eq!(receipt["request_sha256"], json!(request_hash));
        assert_eq!(receipt["cache"], details);
        assert_eq!(receipt["stream_failed"], json!(true));
        assert!(!receipts_text.contains("private"));
        let meter_error = nous::verify_meter(&[json!({"calls": 1})], &path)
            .unwrap_err()
            .to_string();
        assert!(meter_error.contains("failed stream"), "{meter_error}");
        fs::remove_file(&path).unwrap();
    }

    // Duplicate fields invalidate the event, not its independently readable
    // fields.
    for (payload, cost) in [
        (
            r#"{"usage":{"cost":0.01,"prompt_tokens":50},"choices":[{"index":0,"index":0}]}"#,
            json!(0.01),
        ),
        (
            r#"{"usage":{"cost":0.01,"cost":0.02,"cost":0.03,"prompt_tokens":50}}"#,
            Value::Null,
        ),
    ] {
        let line = format!("data: {payload}");
        let error = client
            .call_stream([line.as_str()], &request_hash, 0.0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("duplicate"), "{error}");
        let receipt = &read_jsonl(&path)[0];
        assert_eq!(receipt["stream_failed"], json!(true));
        assert_eq!(receipt["prompt"], json!(50));
        assert_eq!(receipt["cost"], cost);
        fs::remove_file(&path).unwrap();
    }

    // Clean EOF after stop and usage was already supported without a DONE
    // sentinel.
    let output = client
        .call_stream([head.as_str()], &request_hash, 0.0)
        .unwrap();
    assert_eq!(output.text, "private");
    fs::remove_file(&path).unwrap();

    let bound = Nous::with_transport(
        model,
        1536,
        path.clone(),
        "offline-fixture",
        FixtureTransport::new(200, Vec::<u8>::new()),
    )
    .unwrap()
    .with_bind_output(true);
    let output = bound
        .call_stream([head.as_str()], &request_hash, 0.0)
        .unwrap();
    assert_eq!(output.text, "private");
    let receipt = &read_jsonl(&path)[0];
    assert_eq!(receipt["output_sha256"], json!(sha256_str("private")));
    assert!(receipt.get("stream_failed").is_none());
    assert_eq!(nous::receipt_hash(receipt), output.receipt_sha256.unwrap());
}

#[test]
fn cli_verify_and_freeze_contracts() {
    let verify = cli::run(&args(&["verify"]));
    assert_eq!(verify.code, 0, "{}", verify.stderr);
    assert!(
        verify
            .stdout
            .contains("ok: 72 instances match continuation-v1")
    );
    let dir = tempfile::tempdir().unwrap();
    let frozen = dir.path().join("manifest.json");
    let outcome = cli::freeze_at(&frozen);
    assert_eq!(outcome.code, 0);
    assert!(outcome.stdout.contains("frozen 72 instances"));
    let outcome = cli::freeze_at(&frozen);
    assert_eq!(outcome.code, 0);
    let mut altered: Value = serde_json::from_str(&fs::read_to_string(&frozen).unwrap()).unwrap();
    *altered.get_mut("generator").unwrap() = json!("other");
    write_value(&frozen, &altered);
    let outcome = cli::freeze_at(&frozen);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("refusing"));
}

#[cfg(unix)]
#[test]
fn cli_freeze_writes_atomically_and_refuses_symlinked_paths() {
    let dir = tempfile::tempdir().unwrap();
    let frozen = dir.path().join("manifest.json");
    let outcome = cli::freeze_at(&frozen);
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    let frozen_value: Value = serde_json::from_slice(&fs::read(&frozen).unwrap()).unwrap();
    let expected_value = serde_json::to_value(tasks::build_manifest().unwrap()).unwrap();
    assert_eq!(frozen_value, expected_value);
    assert!(
        fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .all(|name| !name.to_string_lossy().starts_with(".manifest.json."))
    );

    let destination = dir.path().join("destination.json");
    fs::write(&destination, "unchanged").unwrap();
    let target_link = dir.path().join("target-link.json");
    std::os::unix::fs::symlink(&destination, &target_link).unwrap();
    let outcome = cli::freeze_at(&target_link);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("refusing symlink"));
    assert_eq!(fs::read_to_string(&destination).unwrap(), "unchanged");

    let actual_parent = dir.path().join("actual-parent");
    fs::create_dir(&actual_parent).unwrap();
    let linked_parent = dir.path().join("linked-parent");
    std::os::unix::fs::symlink(&actual_parent, &linked_parent).unwrap();
    let outcome = cli::freeze_at(&linked_parent.join("manifest.json"));
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("refusing symlink"));
    assert!(!actual_parent.join("manifest.json").exists());
}

#[cfg(unix)]
fn assert_no_fresh_temp_files(directory: &Path, target_name: &str) {
    let prefix = format!(".{target_name}.");
    let leftovers: Vec<String> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| {
            name.starts_with(&prefix)
                && Path::new(name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp"))
        })
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[cfg(unix)]
#[test]
fn fresh_atomic_write_creates_without_temp_leftovers() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("fresh.json");
    write_fresh_atomic(&target, b"fresh payload").unwrap();
    assert_eq!(fs::read(&target).unwrap().as_slice(), b"fresh payload");
    assert_no_fresh_temp_files(dir.path(), "fresh.json");
}

#[cfg(unix)]
#[test]
fn fresh_atomic_write_refuses_existing_target_without_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("existing.json");
    fs::write(&target, b"original").unwrap();
    let error = write_fresh_atomic(&target, b"replacement").unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&target).unwrap().as_slice(), b"original");
    assert_no_fresh_temp_files(dir.path(), "existing.json");
}

#[cfg(unix)]
#[test]
fn fresh_atomic_write_refuses_symlink_target() {
    let dir = tempfile::tempdir().unwrap();
    let destination = dir.path().join("destination.json");
    fs::write(&destination, b"unchanged").unwrap();
    let target = dir.path().join("symlink-target.json");
    std::os::unix::fs::symlink(&destination, &target).unwrap();
    let error = write_fresh_atomic(&target, b"replacement").unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    assert!(error.to_string().contains("refusing symlink"));
    assert_eq!(fs::read(&destination).unwrap().as_slice(), b"unchanged");
    assert_no_fresh_temp_files(dir.path(), "symlink-target.json");
}

#[cfg(unix)]
#[test]
fn fresh_atomic_write_refuses_symlink_parent() {
    let dir = tempfile::tempdir().unwrap();
    let actual_parent = dir.path().join("actual-parent");
    fs::create_dir(&actual_parent).unwrap();
    let linked_parent = dir.path().join("linked-parent");
    std::os::unix::fs::symlink(&actual_parent, &linked_parent).unwrap();
    let target = linked_parent.join("fresh.json");
    let error = write_fresh_atomic(&target, b"replacement").unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    assert!(error.to_string().contains("refusing symlink"));
    assert!(!actual_parent.join("fresh.json").exists());
    assert_no_fresh_temp_files(&actual_parent, "fresh.json");
}

#[test]
fn cli_usage_budget_and_key_contracts() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(cli::run(&[]).code, 2);
    assert_eq!(cli::run(&args(&["bogus"])).code, 2);

    let missing_out = dir.path().join("runs").join("a.jsonl");
    let outcome = cli::run(&args(&[
        "run",
        "--model",
        "qwen4:35b",
        "--max-calls",
        "1",
        "--out",
        path_str(&missing_out),
    ]));
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("--provider"));
    assert!(!missing_out.parent().unwrap().exists());

    let mismatch_out = dir.path().join("runs2").join("a.jsonl");
    let outcome = cli::run(&args(&[
        "run",
        "--provider",
        "nous",
        "--model",
        "qwen4:35b",
        "--max-calls",
        "1",
        "--out",
        path_str(&mismatch_out),
    ]));
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("--provider"));
    assert!(!mismatch_out.parent().unwrap().exists());

    let dest = dir.path().join("runs3").join("demo.jsonl");
    let base = [
        "run",
        "--provider",
        "ollama",
        "--model",
        "qwen4:35b",
        "--out",
        path_str(&dest),
        "--max-calls",
    ];
    let mut zero_args = args(&base);
    zero_args.push("0".to_owned());
    assert_eq!(cli::run(&zero_args).code, 2);
    let mut one_args = args(&base);
    one_args.push("1".to_owned());
    let outcome = cli::run(&one_args);
    assert_eq!(outcome.code, 5);
    assert!(
        outcome
            .stderr
            .contains("reduce --per-family or fund the entire grid")
    );
    assert!(!dest.parent().unwrap().exists());
    fs::create_dir_all(dest.parent().unwrap()).unwrap();
    fs::write(&dest, "existing").unwrap();
    let mut funded_args = args(&base);
    funded_args.push("72".to_owned());
    let outcome = cli::run(&funded_args);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("choose a fresh output path"));
    assert_eq!(fs::read_to_string(&dest).unwrap(), "existing");

    let remote_out = dir.path().join("remote.jsonl");
    let mut remote_budget = args(&[
        "run",
        "--provider",
        "nous",
        "--model",
        nous::MODELS[0],
        "--family",
        "vault",
        "--policies",
        "full",
        "--out",
        path_str(&remote_out),
        "--allow-remote-endpoint",
        "--max-calls",
    ]);
    remote_budget.push("1".to_owned());
    assert_eq!(cli::run(&remote_budget).code, 5);
    assert!(!remote_out.exists());

    let empty_env: BTreeMap<String, String> = BTreeMap::new();
    let context = CliContext {
        environ: Some(empty_env),
        ..CliContext::default()
    };
    let mut key_args = args(&[
        "run",
        "--provider",
        "nous",
        "--model",
        nous::MODELS[0],
        "--family",
        "vault",
        "--policies",
        "full",
        "--out",
        path_str(&remote_out),
        "--allow-remote-endpoint",
        "--max-calls",
    ]);
    key_args.push("4".to_owned());
    let outcome = cli::run_with_context(&key_args, &context);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("NOUS_API_KEY"));
    assert!(!remote_out.exists());
    assert!(!sibling(&remote_out, ".plan.json").exists());
}

#[test]
fn cli_visibility_override_contracts() {
    let base_registry = PolicyRegistry::default_registry();
    let leaky = base_registry.with_policy_fn("tail", |spec: &Spec, groups: &[Group], env: &Env| {
        let mut messages = policies::tail(&spec.head, groups);
        messages[2].content.push_str(&env.render());
        messages
    });
    let context = CliContext {
        policies: Some(leaky),
        ..CliContext::default()
    };
    let outcome = cli::run_with_context(&args(&["verify"]), &context);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("visibility check failed"));
    assert!(outcome.stderr.contains("tail"));

    let replaced = base_registry
        .with_policy_fn("full", |spec: &Spec, groups: &[Group], _env: &Env| {
            policies::tail(&spec.head, groups)
        });
    let context = CliContext {
        policies: Some(replaced),
        ..CliContext::default()
    };
    let outcome = cli::run_with_context(&args(&["verify"]), &context);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("visibility check failed"));
    assert!(outcome.stderr.contains("full"));
}

#[test]
fn cli_ollama_run_report_and_limit_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("run.jsonl");
    let plan_path = sibling(&out, ".plan.json");
    let report_path = sibling(&out, ".report.json");
    let receipts_path = sibling(&out, ".receipts.jsonl");
    let reply = ollama_reply("qwen4:35b", "stop", "ACTION: inspect");
    let transport = FixtureTransport::new(reply.status, reply.body);
    let injected: Arc<dyn HttpTransport> = transport.clone();
    let context = CliContext {
        ollama_transport: Some(injected),
        ..CliContext::default()
    };
    let base = args(&[
        "run",
        "--provider",
        "ollama",
        "--model",
        "qwen4:35b",
        "--out",
        path_str(&out),
        "--max-calls",
        "4",
        "--family",
        "vault",
        "--policies",
        "full",
        "--num-predict",
    ]);
    let mut bad_args = base.clone();
    bad_args.push("-1".to_owned());
    let outcome = cli::run_with_context(&bad_args, &context);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("num_predict"));
    assert!(!plan_path.exists());

    let mut good_args = base.clone();
    good_args.push("4096".to_owned());
    let outcome = cli::run_with_context(&good_args, &context);
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    assert!(outcome.stdout.contains("1 instances x 1 policies"));
    assert!(outcome.stdout.contains("calls used: 4/4"));
    assert!(outcome.stdout.contains("### vault"));
    let plan: Value = serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    assert_eq!(plan["split"], "dev");
    assert_eq!(plan["per_family"], 1);
    assert_eq!(plan["policies"], json!(["full"]));
    assert_eq!(plan["model"], "qwen4:35b");
    assert_eq!(plan["family"], "vault");
    assert_eq!(plan["alternate"].as_bool(), Some(false));
    assert_eq!(plan["num_predict"], 4096);
    assert_eq!(plan["provider"], "ollama");
    assert!(plan.get("receipt_binding").is_none());
    let report: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(report["reference"], "full");
    assert_eq!(report["families"]["vault"]["full"]["n"], 1);
    assert_eq!(report["families"]["vault"]["full"]["success"], 0);
    assert_eq!(report["num_predict"], 4096);
    assert_eq!(report["model"], "qwen4:35b");
    assert_eq!(report["split"], "dev");
    assert_eq!(report["calls_used"], 4);
    assert_eq!(report["call_cap"], 4);
    assert_eq!(report["instances"], 1);
    assert_eq!(report["policies"], json!(["full"]));
    assert!(report.get("nous").is_none());
    let rows = read_jsonl(&out);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0]["actions"],
        json!(["inspect", "inspect", "inspect", "inspect"])
    );
    assert_eq!(rows[0]["calls"], 4);
    assert_eq!(rows[0]["turns"], 4);
    assert_eq!(rows[0]["budget"], 4);
    assert_eq!(rows[0]["num_predict"], 4096);
    assert_eq!(rows[0]["model"], "qwen4:35b");
    assert!(rows[0].get("receipt_sha256").is_none());
    assert_eq!(transport.request_count(), 4);

    let report_run = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(report_run.code, 0, "{}", report_run.stderr);
    assert!(report_run.stdout.contains("### vault"));

    let saved_plan = fs::read_to_string(&plan_path).unwrap();
    let switched = with_field(&plan, "provider", json!("nous"));
    write_value(&plan_path, &switched);
    assert_eq!(cli::run(&args(&["report", path_str(&out)])).code, 2);
    let wrong_limit = with_field(&plan, "num_predict", json!(32));
    write_value(&plan_path, &wrong_limit);
    assert_eq!(cli::run(&args(&["report", path_str(&out)])).code, 2);
    fs::write(&plan_path, &saved_plan).unwrap();
    let no_reference = cli::run(&args(&["report", path_str(&out), "--reference", "clear"]));
    assert_eq!(no_reference.code, 2);
    assert!(no_reference.stderr.contains("reference was not run"));

    fs::write(&receipts_path, "").unwrap();
    let unexpected = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(unexpected.code, 2);
    assert!(unexpected.stderr.contains("unexpected Nous receipts"));
    fs::remove_file(&receipts_path).unwrap();

    let duplicate = format!("{{\"model\":\"openai/gpt-6.3-astra\",{}", &saved_plan[1..]);
    fs::write(&plan_path, duplicate).unwrap();
    let outcome = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("duplicate"));
    let unknown = with_field(&plan, "model", json!("unregistered"));
    write_value(&plan_path, &unknown);
    assert_eq!(cli::run(&args(&["report", path_str(&out)])).code, 2);
    fs::write(&plan_path, &saved_plan).unwrap();
}

#[test]
fn cli_remote_nous_grid_and_receipt_binding_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("trial.jsonl");
    let plan_path = sibling(&out, ".plan.json");
    let receipts_path = sibling(&out, ".receipts.jsonl");
    let model = nous::MODELS[1];
    let event = json!({
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": "ACTION: inspect"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 1, "cost": 0.01},
    });
    let sse = format!("data: {event}\ndata: [DONE]\n");
    let transport = FixtureTransport::new(200, sse.into_bytes());
    let injected: Arc<dyn HttpTransport> = transport.clone();
    let environ = BTreeMap::from([(
        nous::NOUS_API_KEY_ENV.to_owned(),
        "offline-fixture".to_owned(),
    )]);
    let context = CliContext {
        environ: Some(environ),
        nous_transport: Some(injected),
        ..CliContext::default()
    };
    let outcome = cli::run_with_context(
        &args(&[
            "run",
            "--allow-remote-endpoint",
            "--provider",
            "nous",
            "--model",
            model,
            "--family",
            "vault",
            "--policies",
            "full",
            "--max-calls",
            "4",
            "--out",
            path_str(&out),
        ]),
        &context,
    );
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    assert!(outcome.stdout.contains("Strict ACTION calls: 4 / 4"));
    assert!(outcome.stdout.contains("Nous reported cost:"));
    let plan: Value = serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    assert_eq!(plan["provider"], "nous");
    assert_eq!(plan["action_protocol"], "action-v1");
    assert_eq!(plan["receipt_binding"], "sha256-v1");
    assert_eq!(plan["num_predict"], 1536);
    let report: Value =
        serde_json::from_str(&fs::read_to_string(sibling(&out, ".report.json")).unwrap()).unwrap();
    assert!(report["nous"]["bound"].as_bool().unwrap());
    assert_eq!(report["nous"]["format_pass_calls"], 4);
    assert_eq!(report["nous"]["requests"], 4);
    assert!((report["nous"]["cost"].as_f64().unwrap() - 0.04).abs() < 1e-12);

    let rows = read_jsonl(&out);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["calls"], 4);
    assert_eq!(rows[0]["prompt_tokens"], 200);
    assert_eq!(rows[0]["output_tokens"], 4);
    assert_eq!(rows[0]["prompt_tokens_reported_calls"], 4);
    assert_eq!(rows[0]["num_predict"], 1536);
    let row_digests = rows[0]["receipt_sha256"].as_array().unwrap().clone();
    assert_eq!(row_digests.len(), 4);

    let captured = transport.requests();
    assert_eq!(captured.len(), 4);
    let bodies: Vec<String> = captured
        .iter()
        .map(|request| String::from_utf8(request.body.clone()).unwrap())
        .collect();
    let body_hashes: BTreeSet<String> = bodies.iter().map(|body| sha256_str(body)).collect();
    assert_eq!(body_hashes.len(), 4);
    let receipt_records = read_jsonl(&receipts_path);
    assert_eq!(receipt_records.len(), 4);
    assert!(
        receipt_records
            .iter()
            .all(|receipt| receipt["strict_action"] == json!(true))
    );
    let receipt_hashes: BTreeSet<String> = receipt_records
        .iter()
        .map(|receipt| receipt["request_sha256"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(receipt_hashes, body_hashes);

    let report_run = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(report_run.code, 0, "{}", report_run.stderr);
    assert!(report_run.stdout.contains("Strict ACTION calls: 4 / 4"));
    assert!(report_run.stdout.contains("Nous reported cost:"));
    assert!(report_run.stdout.contains("### vault"));

    let mut altered_row = rows[0].clone();
    altered_row["actions"][0] = json!("audit");
    fs::write(&out, serde_json::to_string(&altered_row).unwrap()).unwrap();
    let witness_failure = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(witness_failure.code, 2);
    assert!(
        witness_failure.stderr.contains("action witness mismatch"),
        "{}",
        witness_failure.stderr
    );

    let mut stripped_row = rows[0].clone();
    let _ = stripped_row
        .as_object_mut()
        .unwrap()
        .remove("receipt_sha256");
    fs::write(&out, serde_json::to_string(&stripped_row).unwrap()).unwrap();
    let mut stripped_records = receipt_records.clone();
    for receipt in &mut stripped_records {
        let _ = receipt.as_object_mut().unwrap().remove("request_sha256");
    }
    let write_records = |records: &[Value]| {
        let lines: Vec<String> = records
            .iter()
            .map(|receipt| serde_json::to_string(receipt).unwrap())
            .collect();
        fs::write(&receipts_path, lines.join("\n")).unwrap();
    };
    write_records(&stripped_records);
    let bound_failure = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(bound_failure.code, 2);
    assert!(bound_failure.stderr.contains("cannot verify results"));

    let mut untagged_plan = plan.clone();
    let _ = untagged_plan
        .as_object_mut()
        .unwrap()
        .remove("receipt_binding");
    write_value(&plan_path, &untagged_plan);
    let partial_downgrade = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(partial_downgrade.code, 2);
    assert!(
        partial_downgrade
            .stderr
            .contains("action protocol disagrees with receipts"),
        "{}",
        partial_downgrade.stderr
    );

    let _ = untagged_plan
        .as_object_mut()
        .unwrap()
        .remove("action_protocol");
    for receipt in &mut stripped_records {
        let object = receipt.as_object_mut().unwrap();
        let _ = object.remove("strict_action");
        let _ = object.remove("action_link");
        let _ = object.remove("output_sha256");
    }
    write_records(&stripped_records);
    write_value(&plan_path, &untagged_plan);
    let unbound = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(unbound.code, 0, "{}", unbound.stderr);
    assert!(unbound.stderr.contains("unbound"));
    assert!(unbound.stdout.contains("Strict ACTION calls: unknown"));
    assert!(unbound.stdout.contains("Nous reported cost:"));
}

#[test]
fn cli_report_against_truncation_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let spec = tasks::load_split("replication", Some(1)).unwrap().remove(0);
    let idle = ScriptedAgent::new("reference", |_messages: &[ChatMessage]| {
        "ACTION: inspect".to_owned()
    });
    let full =
        runner::run_episode(&spec, "full", &reference_agent(&spec), &CallBudget::new(4)).unwrap();
    let tail = runner::run_episode(&spec, "tail", &idle, &CallBudget::new(4)).unwrap();
    let residual = runner::run_episode(
        &spec,
        "residual",
        &reference_agent(&spec),
        &CallBudget::new(4),
    )
    .unwrap();
    let data = dir.path().join("trial.jsonl");
    let lines: Vec<String> = [full, tail, residual]
        .iter()
        .map(Episode::to_stored_row_json)
        .collect();
    fs::write(&data, lines.join("\n")).unwrap();
    let plan_path = sibling(&data, ".plan.json");
    let plan = json!({
        "split": "replication",
        "per_family": 1,
        "policies": ["full", "tail", "residual"],
        "model": "reference",
    });
    write_value(&plan_path, &plan);
    let outcome = cli::run(&args(&["report", path_str(&data), "--reference", "tail"]));
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    assert!(outcome.stdout.contains("breaks/fixes vs tail"));
    assert!(outcome.stdout.contains("0/1"));
    let missing = cli::run(&args(&["report", path_str(&data), "--reference", "clear"]));
    assert_eq!(missing.code, 2);
    assert!(missing.stderr.contains("reference was not run"));

    let original_rows: Vec<Value> = fs::read_to_string(&data)
        .unwrap()
        .lines()
        .map(|line| runner::load_record(line).unwrap())
        .collect();
    let mut historical_rows = original_rows.clone();
    for row in &mut historical_rows {
        row.as_object_mut()
            .unwrap()
            .insert("model".to_owned(), json!("qwen4:35b"));
    }
    let historical_lines: Vec<String> = historical_rows
        .iter()
        .map(|row| serde_json::to_string(row).unwrap())
        .collect();
    fs::write(&data, historical_lines.join("\n")).unwrap();
    let mut historical_plan = plan.clone();
    historical_plan
        .as_object_mut()
        .unwrap()
        .insert("model".to_owned(), json!("qwen4:35b"));
    write_value(&plan_path, &historical_plan);
    let historical = cli::run(&args(&["report", path_str(&data)]));
    assert_eq!(historical.code, 0, "{}", historical.stderr);

    let receipts_path = sibling(&data, ".receipts.jsonl");
    fs::write(&receipts_path, "").unwrap();
    let unexpected = cli::run(&args(&["report", path_str(&data)]));
    assert_eq!(unexpected.code, 2);
    assert!(unexpected.stderr.contains("unexpected Nous receipts"));
    fs::remove_file(&receipts_path).unwrap();

    let mut unknown_plan = historical_plan.clone();
    unknown_plan
        .as_object_mut()
        .unwrap()
        .insert("model".to_owned(), json!("unregistered"));
    write_value(&plan_path, &unknown_plan);
    assert_eq!(cli::run(&args(&["report", path_str(&data)])).code, 2);
    let historical_plan_text = serde_json::to_string(&historical_plan).unwrap();
    fs::write(
        &plan_path,
        format!(
            "{{\"model\":\"openai/gpt-6.3-astra\",{}",
            &historical_plan_text[1..]
        ),
    )
    .unwrap();
    assert_eq!(cli::run(&args(&["report", path_str(&data)])).code, 2);
}

#[test]
fn replay_verification_contracts() {
    let specs = tasks::load_split("dev", Some(1)).unwrap();
    let mut rows = Vec::new();
    for spec in &specs {
        for policy in ["full", "tail"] {
            let episode =
                runner::run_episode(spec, policy, &reference_agent(spec), &CallBudget::new(4))
                    .unwrap();
            rows.push(episode.to_value().unwrap());
        }
    }
    let plan = VerifyPlan {
        split: "dev".to_owned(),
        per_family: 1,
        policies: command_tokens(&["full", "tail"]),
        model: "reference".to_owned(),
        family: None,
        alternate: false,
        num_predict: None,
        permute: false,
    };
    runner::verify_episodes(&rows, &plan).unwrap();
    let vault_rows = rows[rows.len() - 2..].to_vec();
    let vault_plan = VerifyPlan {
        family: Some("vault".to_owned()),
        alternate: true,
        ..plan.clone()
    };
    runner::verify_episodes(&vault_rows, &vault_plan).unwrap();
    let alternate_all = VerifyPlan {
        alternate: true,
        ..plan.clone()
    };
    let error = runner::verify_episodes(&rows, &alternate_all)
        .unwrap_err()
        .to_string();
    assert!(error.contains("replay"));
    let truncated = rows[..rows.len() - 1].to_vec();
    let error = runner::verify_episodes(&truncated, &plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("grid"));
    let mut forged = rows.clone();
    forged[0]
        .as_object_mut()
        .unwrap()
        .insert("success".to_owned(), json!(false));
    let error = runner::verify_episodes(&forged, &plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("replay"));
    let mut bad_actions = rows.clone();
    bad_actions[0].as_object_mut().unwrap().insert(
        "actions".to_owned(),
        json!(["inspect", "inspect", "inspect"]),
    );
    let error = runner::verify_episodes(&bad_actions, &plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("replay"));

    let base_row = rows[0].clone();
    let single_plan = VerifyPlan {
        policies: command_tokens(&["full"]),
        family: Some(specs[0].family.clone()),
        ..plan.clone()
    };
    for field in [
        "prompt_tokens",
        "output_tokens",
        "prompt_tokens_reported_calls",
    ] {
        for value in [json!(-1), json!(true), json!(1.0), json!("1"), Value::Null] {
            let mut changed = base_row.clone();
            changed
                .as_object_mut()
                .unwrap()
                .insert(field.to_owned(), value);
            let error = runner::verify_episodes(&[changed], &single_plan)
                .unwrap_err()
                .to_string();
            assert!(error.contains("usage"), "{field}: {error}");
        }
        let mut missing = base_row.clone();
        let _ = missing.as_object_mut().unwrap().remove(field);
        let error = runner::verify_episodes(&[missing], &single_plan)
            .unwrap_err()
            .to_string();
        assert!(error.contains("usage"));
    }
    let mut unbacked = base_row.clone();
    unbacked
        .as_object_mut()
        .unwrap()
        .insert("prompt_tokens".to_owned(), json!(1));
    let error = runner::verify_episodes(&[unbacked], &single_plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("usage"));
    let mut over_reported = base_row.clone();
    let reported = over_reported["calls"].as_u64().unwrap() + 1;
    over_reported
        .as_object_mut()
        .unwrap()
        .insert("prompt_tokens_reported_calls".to_owned(), json!(reported));
    let error = runner::verify_episodes(&[over_reported], &single_plan)
        .unwrap_err()
        .to_string();
    assert!(error.contains("usage"));
}

#[test]
fn replay_limit_contracts() {
    let specs = tasks::load_split("dev", Some(1)).unwrap();
    let reply = ollama_reply("qwen4:35b", "stop", "ACTION: inspect");
    let transport = FixtureTransport::new(reply.status, reply.body);
    let model = runner::OllamaLocal::with_transport("qwen4:35b", 1536, transport).unwrap();
    let spec = specs[0].clone();
    let mut limited_rows = Vec::new();
    for policy in ["full", "tail"] {
        let episode = runner::run_episode(
            &spec,
            policy,
            &model,
            &CallBudget::new(i64::try_from(spec.budget).unwrap()),
        )
        .unwrap();
        limited_rows.push(episode.to_value().unwrap());
    }
    let untagged = VerifyPlan {
        split: "dev".to_owned(),
        per_family: 1,
        policies: command_tokens(&["full", "tail"]),
        model: "qwen4:35b".to_owned(),
        family: Some(spec.family.clone()),
        alternate: false,
        num_predict: None,
        permute: false,
    };
    let error = runner::verify_episodes(&limited_rows, &untagged)
        .unwrap_err()
        .to_string();
    assert!(error.contains("num_predict"));
    let tagged = VerifyPlan {
        num_predict: Some(1536),
        ..untagged.clone()
    };
    runner::verify_episodes(&limited_rows, &tagged).unwrap();
    let mut mixed = limited_rows.clone();
    mixed[1]
        .as_object_mut()
        .unwrap()
        .insert("num_predict".to_owned(), json!(32));
    let error = stats::paired_report(&mixed, "full")
        .unwrap_err()
        .to_string();
    assert!(error.contains("num_predict"));
    let error = runner::verify_episodes(&mixed, &tagged)
        .unwrap_err()
        .to_string();
    assert!(error.contains("num_predict"));
    for row in &mut limited_rows {
        let _ = row.as_object_mut().unwrap().remove("num_predict");
    }
    let historical = VerifyPlan {
        num_predict: None,
        ..untagged
    };
    runner::verify_episodes(&limited_rows, &historical).unwrap();
}

#[test]
fn transport_loopback_and_guard_contracts() {
    let headers = BTreeMap::new();
    let remote_https = HttpRequest {
        scheme: "https",
        host: nous::NOUS_HOST,
        port: 443,
        path: nous::NOUS_PATH,
        headers: &headers,
        body: &b"{}"[..],
        timeout_seconds: 5.0,
    };
    let error = BuiltinTransport
        .send(&remote_https)
        .unwrap_err()
        .to_string();
    assert!(error.contains("HTTPS"));
    let remote_http = HttpRequest {
        scheme: "http",
        host: "10.0.0.5",
        port: 11_434,
        path: "/api/chat",
        headers: &headers,
        body: &b"{}"[..],
        timeout_seconds: 5.0,
    };
    let error = BuiltinTransport.send(&remote_http).unwrap_err().to_string();
    assert!(error.contains("loopback"));

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut received = Vec::new();
        let mut buffer = [0_u8; 1024];
        loop {
            let count = stream.read(&mut buffer).unwrap_or(0);
            if count == 0 {
                break;
            }
            received.extend_from_slice(&buffer[..count]);
            if received.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
    });
    let headers = BTreeMap::from([("Content-Type".to_owned(), "application/json".to_owned())]);
    let request = HttpRequest {
        scheme: "http",
        host: "127.0.0.1",
        port,
        path: "/api/chat",
        headers: &headers,
        body: &b""[..],
        timeout_seconds: 5.0,
    };
    let response = BuiltinTransport.send(&request).unwrap();
    assert_eq!(response.status, 200);
    assert_eq!(response.body, b"ok".to_vec());
    handle.join().unwrap();
}

fn spawn_single_ok_reply(listener: TcpListener) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut received = Vec::new();
        let mut buffer = [0_u8; 1024];
        loop {
            let count = stream.read(&mut buffer).unwrap_or(0);
            if count == 0 {
                break;
            }
            received.extend_from_slice(&buffer[..count]);
            if received.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
    })
}

#[test]
fn builtin_transport_loopback_host_contracts() {
    let headers = BTreeMap::new();
    for host in ["127.0.0.1", "localhost"] {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = spawn_single_ok_reply(listener);
        let request = HttpRequest {
            scheme: "http",
            host,
            port,
            path: "/api/chat",
            headers: &headers,
            body: &b""[..],
            timeout_seconds: 5.0,
        };
        let response = BuiltinTransport.send(&request).unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"ok".to_vec());
        handle.join().unwrap();
    }
    if let Ok(listener) = TcpListener::bind(("[::1]", 0)) {
        let port = listener.local_addr().unwrap().port();
        let handle = spawn_single_ok_reply(listener);
        let request = HttpRequest {
            scheme: "http",
            host: "[::1]",
            port,
            path: "/api/chat",
            headers: &headers,
            body: &b""[..],
            timeout_seconds: 5.0,
        };
        let response = BuiltinTransport.send(&request).unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"ok".to_vec());
        handle.join().unwrap();
    }
}

#[test]
fn cli_nous_remote_https_requires_explicit_opt_in() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("cli.jsonl");
    let model = nous::MODELS[0];
    let transport = FixtureTransport::new(200, b"{}".to_vec());
    let injected: Arc<dyn HttpTransport> = transport.clone();
    let environ = BTreeMap::from([(
        nous::NOUS_API_KEY_ENV.to_owned(),
        "offline-fixture".to_owned(),
    )]);
    let context = CliContext {
        environ: Some(environ),
        nous_transport: Some(injected),
        ..CliContext::default()
    };

    let outcome = cli::run_with_context(
        &args(&[
            "run",
            "--provider",
            "nous",
            "--model",
            model,
            "--family",
            "vault",
            "--policies",
            "full",
            "--max-calls",
            "4",
            "--out",
            path_str(&out),
        ]),
        &context,
    );

    assert_eq!(outcome.code, 2, "{outcome:?}");
    assert!(
        outcome.stderr.contains("--allow-remote-endpoint"),
        "{}",
        outcome.stderr
    );
    assert_eq!(transport.request_count(), 0);
    assert!(!out.exists());
    assert!(!sibling(&out, ".plan.json").exists());
    assert!(!sibling(&out, ".receipts.jsonl").exists());
}

#[test]
fn nous_builtin_transport_requires_caller_https_contract() {
    let dir = tempfile::tempdir().unwrap();
    let receipts = dir.path().join("run.receipts.jsonl");
    let model = nous::MODELS[0];
    let error = Nous::with_key(model, 1536, receipts, "key")
        .unwrap_err()
        .to_string();
    assert!(error.contains("HTTPS"), "{error}");
    assert!(error.contains("Transport"), "{error}");
    assert!(error.contains("supplied by the caller"), "{error}");
    assert!(error.contains("loopback"), "{error}");

    let out = dir.path().join("cli.jsonl");
    let environ = BTreeMap::from([(
        nous::NOUS_API_KEY_ENV.to_owned(),
        "offline-fixture".to_owned(),
    )]);
    let context = CliContext {
        environ: Some(environ),
        ..CliContext::default()
    };
    let outcome = cli::run_with_context(
        &args(&[
            "run",
            "--allow-remote-endpoint",
            "--provider",
            "nous",
            "--model",
            model,
            "--family",
            "vault",
            "--policies",
            "full",
            "--max-calls",
            "4",
            "--out",
            path_str(&out),
        ]),
        &context,
    );
    assert_eq!(outcome.code, 2, "{outcome:?}");
    assert!(outcome.stderr.contains("HTTPS"), "{}", outcome.stderr);
    assert!(
        outcome.stderr.contains("supplied by the caller"),
        "{}",
        outcome.stderr
    );
    assert!(!out.exists());
    assert!(!sibling(&out, ".plan.json").exists());
    assert!(!sibling(&out, ".receipts.jsonl").exists());
}

#[test]
fn bounded_reads_refuse_symlinks_and_non_regular_files() {
    let dir = tempfile::tempdir().unwrap();
    let valid = fs::read(tasks::manifest_path()).unwrap();
    let target = dir.path().join("manifest.json");
    fs::write(&target, &valid).unwrap();
    assert_eq!(
        tasks::verify_manifest_at(&target).unwrap().instances.len(),
        72
    );
    #[cfg(unix)]
    {
        let link = dir.path().join("manifest-link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let error = tasks::verify_manifest_at(&link).unwrap_err().to_string();
        assert!(error.contains("symlink"), "{error}");
    }
    let directory = dir.path().join("manifest-dir.json");
    fs::create_dir(&directory).unwrap();
    let error = tasks::verify_manifest_at(&directory)
        .unwrap_err()
        .to_string();
    assert!(error.contains("non-regular"), "{error}");
}

#[test]
fn request_size_limit_contract() {
    let huge_body = vec![b'x'; MAX_REQUEST_BYTES + 1];
    let headers = BTreeMap::new();
    let oversized = HttpRequest {
        scheme: "http",
        host: "127.0.0.1",
        port: 1,
        path: "/api/chat",
        headers: &headers,
        body: &huge_body,
        timeout_seconds: 5.0,
    };
    let error = BuiltinTransport.send(&oversized).unwrap_err().to_string();
    assert!(error.contains("exceeds"), "{error}");

    let transport = FixtureTransport::new(200, b"{}".to_vec());
    let injected: Arc<dyn HttpTransport> = transport.clone();
    let client = runner::OllamaLocal::with_options_and_transport(
        "qwen4:35b",
        runner::LOCAL_OLLAMA,
        runner::DEFAULT_TIMEOUT_SECONDS,
        32,
        injected,
    )
    .unwrap();
    let message = ChatMessage::user("x".repeat(MAX_REQUEST_BYTES));
    let error = client.call(&[message]).unwrap_err().to_string();
    assert!(error.contains("exceeds"), "{error}");
    assert_eq!(transport.request_count(), 0);
}

#[test]
fn cli_rejects_non_finite_aggregate_cost_contract() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("cost.jsonl");
    let model = nous::MODELS[1];
    let event = json!({
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": "ACTION: inspect"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 50, "completion_tokens": 1, "cost": 1.0e308},
    });
    let sse = format!("data: {event}\ndata: [DONE]\n");
    let transport = FixtureTransport::new(200, sse.into_bytes());
    let injected: Arc<dyn HttpTransport> = transport.clone();
    let environ = BTreeMap::from([(
        nous::NOUS_API_KEY_ENV.to_owned(),
        "offline-fixture".to_owned(),
    )]);
    let context = CliContext {
        environ: Some(environ),
        nous_transport: Some(injected),
        ..CliContext::default()
    };
    let outcome = cli::run_with_context(
        &args(&[
            "run",
            "--allow-remote-endpoint",
            "--provider",
            "nous",
            "--model",
            model,
            "--family",
            "vault",
            "--policies",
            "full",
            "--max-calls",
            "4",
            "--out",
            path_str(&out),
        ]),
        &context,
    );
    assert_eq!(outcome.code, 2, "{outcome:?}");
    assert!(outcome.stderr.contains("finite"), "{}", outcome.stderr);
    assert!(!outcome.stdout.contains("Nous reported cost:"));
    assert!(!sibling(&out, ".report.json").exists());

    let report_run = cli::run(&args(&["report", path_str(&out)]));
    assert_eq!(report_run.code, 2, "{report_run:?}");
    assert!(
        report_run.stderr.contains("finite"),
        "{}",
        report_run.stderr
    );
    assert!(!report_run.stdout.contains("Nous reported cost:"));
}

#[test]
fn embedded_manifest_verification_contract() {
    let embedded = tasks::verify_manifest().unwrap();
    let frozen = tasks::verify_manifest_at(&tasks::manifest_path()).unwrap();
    assert_eq!(embedded, frozen);
    assert_eq!(embedded.instances.len(), 72);
}
