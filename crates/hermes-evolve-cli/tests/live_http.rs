//! Live command integration against deterministic loopback-only HTTP fixtures.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use hermes_evolve_cli::{ExitCode, parse_args, run};
use serde_json::{Value, json};

const SECRET: &str = "synthetic-secret-never-print-this-value";
const KEY_NAME: &str = "LOCAL_EVOLVE_TEST_KEY";
/// Prompt marker identifying relevance-judge requests in the loopback mock.
const RELEVANCE_MARKER: &str = "<untrusted_user_message>";
/// Scenario marker driving the lesson-probe alternation test.
const PROBE_SCENARIO: &str = "probe alternation scenario for instability sampling";
const SKILL: &str = "---\nname: synthetic-skill\ndescription: Synthetic fixture skill\n---\n\n# Synthetic Skill\n\nReturn the baseline answer and preserve the synthetic checklist.\n";
const TARGET_SUITE: &str = r#"{
  "target": {
    "kind": "tool_description",
    "name": "synthetic_tool",
    "label": "target",
    "text": "Synthetic baseline tool description for validation.",
    "max_chars": 600,
    "max_growth": 1.0,
    "protected": []
  },
  "labels": {
    "target": "Synthetic baseline tool description for validation.",
    "other": "Synthetic alternative description."
  },
  "alternatives": {
    "other": "Synthetic alternative description."
  },
  "examples": [
    {"id": "synthetic-1", "request": "First synthetic request", "gold": "target"},
    {"id": "synthetic-2", "request": "Second synthetic request", "gold": "other"},
    {"id": "synthetic-3", "request": "Third synthetic request", "gold": "target"},
    {"id": "synthetic-4", "request": "Fourth synthetic request", "gold": "other"}
  ],
  "split": {"seed": 1, "train": 0.5, "val": 0.25}
}
"#;

struct Outcome {
    code: i32,
    stdout: String,
    stderr: String,
}

fn invoke(args: &[String]) -> Outcome {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = match parse_args(args) {
        Ok(cli) => run(&cli, &mut stdout, &mut stderr),
        Err(error) => {
            let exit = error.exit_code();
            let mut text = error.to_string().into_bytes();
            if !text.ends_with(b"\n") {
                text.push(b'\n');
            }
            if exit == ExitCode::Success {
                stdout = text;
            } else {
                stderr = text;
            }
            exit.code()
        }
    };
    Outcome {
        code,
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    }
}

fn temp_root() -> (tempfile::TempDir, PathBuf) {
    let temp = tempfile::tempdir().expect("temporary directory");
    let root = temp.path().canonicalize().expect("canonical fixture root");
    (temp, root)
}

fn write_fixture(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("fixture parent");
    }
    std::fs::write(path, text).expect("fixture file");
}

fn write_skill(root: &Path) -> PathBuf {
    let skill = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&skill, SKILL);
    skill
}

/// Write a lesson-probe sidecar with two A/A samples for the baseline anchor.
fn write_probe_sidecar(root: &Path) {
    let header = json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6}});
    let probe = json!({
        "lesson_id": "synthetic-checklist",
        "anchor": "preserve the synthetic checklist",
        "scenario": PROBE_SCENARIO,
        "must_include": ["checklist-token"]
    });
    let sidecar = root
        .join("skills")
        .join("synthetic-skill")
        .join("SKILL.probes.jsonl");
    write_fixture(&sidecar, &format!("{header}\n{probe}\n"));
}

/// Write a Hermes Agent `state.db` with thirty-two distinct CLI sessions.
///
/// The session identifiers hash deterministically across train, validation,
/// and holdout families with enough holdout units for the paired significance
/// gate to pass.
fn write_session_db(root: &Path) {
    let home = root.join("hermes-home");
    std::fs::create_dir_all(&home).expect("hermes home directory");
    let db_path = home.join("state.db");
    let connection = rusqlite::Connection::open(&db_path).expect("session state database");
    connection
        .execute_batch(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, started_at REAL);
             CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                active INTEGER NOT NULL DEFAULT 1
             );",
        )
        .expect("session schema");
    for index in 0..32_u32 {
        let session = format!("s{index}");
        connection
            .execute(
                "INSERT INTO sessions (id, source, started_at) VALUES (?1, 'cli', ?2)",
                rusqlite::params![session, f64::from(index)],
            )
            .expect("session row");
        connection
            .execute(
                "INSERT INTO messages (session_id, role, content, active) \
                 VALUES (?1, 'user', ?2, 1)",
                rusqlite::params![
                    session,
                    format!("synthetic checklist request number {index}")
                ],
            )
            .expect("user message");
        connection
            .execute(
                "INSERT INTO messages (session_id, role, content, active) \
                 VALUES (?1, 'assistant', ?2, 1)",
                rusqlite::params![
                    session,
                    format!("Here is the synthetic checklist summary {index}.")
                ],
            )
            .expect("assistant message");
    }
}

/// Count the JSONL rows persisted by one sessiondb import.
fn count_dataset_rows(root: &Path) -> usize {
    ["train.jsonl", "val.jsonl", "holdout.jsonl"]
        .iter()
        .map(|name| root.join("session-data").join(name))
        .map(|path| std::fs::read_to_string(path).unwrap_or_default())
        .map(|text| text.lines().filter(|line| !line.trim().is_empty()).count())
        .sum()
}

fn write_golden(root: &Path, judge: bool) -> PathBuf {
    let directory = root.join("golden");
    let tasks = [
        "alpha checklist",
        "beta inventory",
        "gamma summary",
        "delta translation",
        "epsilon planning",
        "zeta comparison",
        "eta arithmetic",
        "theta categorization",
        "iota proofreading",
        "kappa scheduling",
        "lambda extraction",
    ];
    let expected = if judge {
        "Return the single word correct with no other text."
    } else {
        "exact:correct"
    };
    for (split, range) in [("train", 0..2), ("val", 2..3), ("holdout", 3..11)] {
        let mut text = String::new();
        for index in range {
            let row = json!({
                "task_input": tasks[index],
                "expected_behavior": expected,
                "difficulty": "medium",
                "category": format!("category-{index}"),
                "source": "golden",
                "case_id": format!("case-{index}"),
            });
            text.push_str(&serde_json::to_string(&row).expect("golden row"));
            text.push('\n');
        }
        write_fixture(&directory.join(format!("{split}.jsonl")), &text);
    }
    directory
}

fn skill_args(root: &Path, base_url: &str, metric: &str, optimizer: &str) -> Vec<String> {
    let mut args = vec![
        "--json".to_owned(),
        "skill".to_owned(),
        "--skill".to_owned(),
        root.join("skills")
            .join("synthetic-skill")
            .join("SKILL.md")
            .to_string_lossy()
            .into_owned(),
        "--dataset-mode".to_owned(),
        "golden".to_owned(),
        "--dataset".to_owned(),
        root.join("golden").to_string_lossy().into_owned(),
        "--metric".to_owned(),
        metric.to_owned(),
        "--optimizer".to_owned(),
        optimizer.to_owned(),
        "--eval-model".to_owned(),
        "test/task".to_owned(),
        "--optimizer-model".to_owned(),
        "test/reflection".to_owned(),
        "--api-base".to_owned(),
        base_url.to_owned(),
        "--output-dir".to_owned(),
        root.join("runs").to_string_lossy().into_owned(),
        "--max-iterations".to_owned(),
        "3".to_owned(),
        "--request-timeout".to_owned(),
        "10".to_owned(),
        "--lm-retries".to_owned(),
        "0".to_owned(),
        "--max-lm-calls".to_owned(),
        "200".to_owned(),
        "--max-wall-seconds".to_owned(),
        "120".to_owned(),
        "--no-response-cache".to_owned(),
        "--no-lesson-probes".to_owned(),
    ];
    if metric == "judge" {
        args.extend(["--judge-model".to_owned(), "test/judge".to_owned()]);
    }
    args
}

#[derive(Debug)]
struct RecordedRequest {
    path: String,
    body: Value,
    authorization: Option<String>,
}

/// Shared response behavior of one loopback mock beyond request recording.
struct ServerPlan {
    /// HTTP status served to relevance-judge requests; 200 serves normally.
    relevance_status: u16,
    /// Lesson-probe scenario requests already answered, for alternation.
    probe_answers: AtomicUsize,
}

struct MockServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    plan: Arc<ServerPlan>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MockServer {
    fn start() -> Self {
        Self::start_with_relevance_status(200)
    }

    fn start_with_relevance_status(relevance_status: u16) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback listener");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let address = listener.local_addr().expect("listener address");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let plan = Arc::new(ServerPlan {
            relevance_status,
            probe_answers: AtomicUsize::new(0),
        });
        let behavior = Arc::clone(&plan);
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !stopping.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // Windows and BSD/macOS inherit O_NONBLOCK/FIONBIO on
                        // accepted sockets from a nonblocking listener.
                        stream
                            .set_nonblocking(false)
                            .expect("blocking loopback stream");
                        serve_connection(&mut stream, &recorded, &behavior);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(error) => panic!("loopback accept failed: {error}"),
                }
            }
        });
        Self {
            base_url: format!("http://{address}/v1"),
            requests,
            plan,
            stop,
            thread: Some(thread),
        }
    }

    fn count_model(&self, model: &str) -> usize {
        self.requests
            .lock()
            .expect("recorded requests")
            .iter()
            .filter(|request| request.body["model"].as_str() == Some(model))
            .count()
    }

    fn count_prompt(&self, marker: &str) -> usize {
        self.requests
            .lock()
            .expect("recorded requests")
            .iter()
            .filter(|request| request_prompt(&request.body).contains(marker))
            .count()
    }

    fn request_count(&self) -> usize {
        self.requests.lock().expect("recorded requests").len()
    }

    fn probe_answers(&self) -> usize {
        self.plan.probe_answers.load(Ordering::SeqCst)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let address = self
            .base_url
            .trim_start_matches("http://")
            .trim_end_matches("/v1")
            .parse::<std::net::SocketAddr>();
        if let Ok(address) = address {
            let _ = TcpStream::connect(address);
        }
        if let Some(thread) = self.thread.take() {
            if std::thread::panicking() {
                let _ = thread.join();
            } else {
                thread.join().expect("join loopback server");
            }
        }
    }
}

fn read_request(stream: &mut TcpStream) -> String {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("server read timeout");
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    let mut expected = None;
    loop {
        let count = match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error)
                if bytes.is_empty()
                    && matches!(
                        error.kind(),
                        std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::ConnectionAborted
                            | std::io::ErrorKind::BrokenPipe
                    ) =>
            {
                break;
            }
            Err(error) => panic!("read loopback request: {error}"),
        };
        bytes.extend_from_slice(&buffer[..count]);
        if expected.is_none()
            && let Some(body_start) = header_end(&bytes)
        {
            let head = String::from_utf8_lossy(&bytes[..body_start]);
            expected = Some(body_start.saturating_add(content_length(&head)));
        }
        if expected.is_some_and(|length| bytes.len() >= length) {
            break;
        }
    }
    String::from_utf8(bytes).expect("request is UTF-8")
}

fn header_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position.saturating_add(4))
}

fn content_length(head: &str) -> usize {
    head.split("\r\n")
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().expect("content length"))
        })
        .expect("request content length")
}

fn serve_connection(
    stream: &mut TcpStream,
    requests: &Arc<Mutex<Vec<RecordedRequest>>>,
    plan: &ServerPlan,
) {
    let raw = read_request(stream);
    if raw.is_empty() {
        return;
    }
    let (head, body) = raw.split_once("\r\n\r\n").expect("request body");
    let path = head
        .split_whitespace()
        .nth(1)
        .expect("request path")
        .to_owned();
    let authorization = head.split("\r\n").find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("authorization")
            .then(|| value.trim().to_owned())
    });
    let body: Value = serde_json::from_str(body).expect("request JSON");
    let prompt = request_prompt(&body);
    // The mock never rewrites the wire model: the request carries exactly the
    // identifier the client serialized, provider prefix or not.
    let status = if prompt.contains(RELEVANCE_MARKER) && plan.relevance_status != 200 {
        plan.relevance_status
    } else {
        200
    };
    let response_body = if status == 200 {
        json!({
            "model": body["model"].as_str().expect("request model"),
            "choices": [{
                "message": {"role": "assistant", "content": completion_text(&body, &prompt, plan)},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        })
    } else {
        json!({"error": "relevance judge unavailable"})
    };
    let response = serde_json::to_vec(&response_body).expect("response JSON");
    let reason = if status == 200 { "OK" } else { "Error" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.len()
    );
    stream.write_all(head.as_bytes()).expect("response headers");
    stream.write_all(&response).expect("response body");
    stream.flush().expect("flush response");
    requests
        .lock()
        .expect("recorded requests")
        .push(RecordedRequest {
            path,
            body,
            authorization,
        });
}

/// Concatenate every message content of one recorded request body.
fn request_prompt(body: &Value) -> String {
    body["messages"].as_array().map_or_default(|messages| {
        messages
            .iter()
            .filter_map(|message| message["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n")
    })
}

fn completion_text(request: &Value, prompt: &str, plan: &ServerPlan) -> String {
    let model = request["model"].as_str().unwrap_or_default();
    if prompt.contains(RELEVANCE_MARKER) {
        return json!({
            "relevant": true,
            "reason": "Synthetic match",
            "expected_behavior": "exact:correct",
            "difficulty": "medium",
            "category": "session"
        })
        .to_string();
    }
    match model {
        "test/task" | "task" => {
            if prompt.contains(PROBE_SCENARIO) {
                // The lesson-probe responder must observe fresh samples:
                // alternate a passing and a failing completion.
                let served = plan.probe_answers.fetch_add(1, Ordering::SeqCst);
                if served == 0 {
                    "checklist-token present".to_owned()
                } else {
                    "checklist token missing".to_owned()
                }
            } else if prompt.contains("improved answer") {
                "correct".to_owned()
            } else {
                "wrong".to_owned()
            }
        }
        "test/reflection" => "<skill># Synthetic Skill\n\nReturn the improved answer and preserve the synthetic checklist.</skill>".to_owned(),
        "test/judge" => {
            let score = if prompt.contains("agent_output:\ncorrect") {
                "1"
            } else {
                "0"
            };
            format!(
                "[[ ## correctness ## ]]\n{score}\n\n[[ ## procedure_following ## ]]\n{score}\n\n[[ ## conciseness ## ]]\n{score}\n\n[[ ## feedback ## ]]\nUse the improved answer."
            )
        }
        "test/target-task" => {
            if prompt.contains("Second synthetic request")
                || prompt.contains("Fourth synthetic request")
            {
                "other".to_owned()
            } else {
                "target".to_owned()
            }
        }
        "test/target-reflection" => {
            "<text>Synthetic revised tool description with clear routing instructions.</text>"
                .to_owned()
        }
        "test/dataset" => {
            let cases: Vec<Value> = (1..=32)
                .map(|index| {
                    json!({
                        "task_input": format!("synthetic dataset request number {index}"),
                        "expected_behavior": "exact:correct"
                    })
                })
                .collect();
            json!({"test_cases": cases}).to_string()
        }
        _ => "correct".to_owned(),
    }
}

fn assert_improved_skill_run(out: &Outcome, root: &Path) {
    assert_eq!(out.code, 0, "stdout={} stderr={}", out.stdout, out.stderr);
    assert_eq!(out.stderr, "");
    let value: Value = serde_json::from_str(&out.stdout).expect("skill JSON output");
    assert_eq!(value["status"].as_str(), Some("improved"));
    assert_eq!(value["baseline_score"].as_f64(), Some(0.0));
    assert_eq!(value["evolved_score"].as_f64(), Some(1.0));
    assert_eq!(value["improvement"].as_f64(), Some(1.0));
    let run_dir = PathBuf::from(value["output_dir"].as_str().expect("run directory"));
    assert!(run_dir.starts_with(root.join("runs")));
    for name in [
        "baseline_skill.md",
        "evolved_skill.md",
        "skill.diff",
        "metrics.json",
    ] {
        let path = run_dir.join(name);
        let metadata = std::fs::symlink_metadata(&path).expect("run artifact");
        assert!(metadata.file_type().is_file(), "missing artifact {name}");
        assert!(!metadata.file_type().is_symlink());
    }
    let evolved = std::fs::read_to_string(run_dir.join("evolved_skill.md")).expect("evolved skill");
    assert!(evolved.contains("improved answer"));
    let metrics = std::fs::read_to_string(run_dir.join("metrics.json")).expect("metrics artifact");
    let metrics: Value = serde_json::from_str(&metrics).expect("metrics JSON");
    assert_eq!(metrics["status"].as_str(), Some("improved"));
    assert!(!metrics.to_string().contains(SECRET));
    assert!(!out.stdout.contains(SECRET));
}

#[test]
fn live_skill_exact_improves_against_loopback() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);

    let out = invoke(&skill_args(&root, &server.base_url, "exact", "gepa"));

    assert_improved_skill_run(&out, &root);
    assert!(server.count_model("test/task") >= 8);
    assert_eq!(server.count_model("test/reflection"), 1);
    assert_eq!(server.count_model("test/judge"), 0);
    assert!(
        server
            .requests
            .lock()
            .expect("recorded requests")
            .iter()
            .all(|request| request.path == "/v1/chat/completions")
    );
}

#[test]
fn live_skill_judge_improves_and_never_prints_credential_values() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, true);
    let test_binary = std::env::current_exe().expect("current test binary");
    let output = ProcessCommand::new(test_binary)
        .args(["--exact", "live_skill_judge_child", "--nocapture"])
        .env("EVOLVE_TEST_CHILD", "judge")
        .env("EVOLVE_TEST_ROOT", &root)
        .env("EVOLVE_TEST_API_BASE", &server.base_url)
        .env(KEY_NAME, SECRET)
        .output()
        .expect("run isolated judge scenario");

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{combined}");
    assert!(!combined.contains(SECRET), "{combined}");
    assert!(server.count_model("test/task") >= 8);
    assert_eq!(server.count_model("test/reflection"), 1);
    assert!(server.count_model("test/judge") >= 8);
}

#[test]
fn live_skill_judge_child() {
    if std::env::var_os("EVOLVE_TEST_CHILD").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("EVOLVE_TEST_ROOT").expect("child fixture root"));
    let base_url = std::env::var("EVOLVE_TEST_API_BASE").expect("child API base");
    let mut args = skill_args(&root, &base_url, "judge", "mipro");
    args.extend(["--api-key-env".to_owned(), KEY_NAME.to_owned()]);
    let out = invoke(&args);
    assert_improved_skill_run(&out, &root);
}

#[test]
fn live_skill_strips_one_leading_openai_prefix_on_the_wire() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);

    let mut args = skill_args(&root, &server.base_url, "exact", "gepa");
    let eval_index = args
        .iter()
        .position(|argument| argument == "--eval-model")
        .expect("eval model option")
        + 1;
    args[eval_index] = "openai/task".to_owned();

    let out = invoke(&args);

    // The configured name keeps its provider hint for cache keys and pins,
    // while every physical request carries the stripped identifier.
    assert_improved_skill_run(&out, &root);
    assert!(
        server.count_model("task") >= 8,
        "the bare task model must reach the endpoint"
    );
    assert_eq!(
        server.count_model("openai/task"),
        0,
        "the openai/ prefix must never be sent on the wire"
    );
    assert_eq!(server.count_model("test/reflection"), 1);
}

#[test]
fn live_skill_lesson_probes_sample_two_fresh_answers_and_flag_instability() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    write_probe_sidecar(&root);

    // Caching stays enabled and the probe sidecar gates the run: the probe
    // responder must bypass the shared task cache so repeated samples of one
    // prompt are served as distinct physical requests.
    let mut args = skill_args(&root, &server.base_url, "exact", "gepa");
    args.retain(|argument| argument != "--no-response-cache" && argument != "--no-lesson-probes");

    let out = invoke(&args);

    assert_eq!(out.code, 3, "stdout={} stderr={}", out.stdout, out.stderr);
    let value: Value = serde_json::from_str(&out.stdout).expect("skill JSON output");
    assert_eq!(value["status"].as_str(), Some("constraints_failed"));
    assert_eq!(value["constraints_passed"].as_bool(), Some(false));
    let run_dir = PathBuf::from(value["output_dir"].as_str().expect("run directory"));
    let report = std::fs::read_to_string(run_dir.join("lesson_probes.json")).expect("probe report");
    assert!(report.contains("unstable"), "{report}");
    assert!(report.contains("baseline A/A samples disagree"), "{report}");
    // Exactly two probe samples reached the loopback server as two separate
    // HTTP requests, one passing and one failing, so the probe is unstable.
    assert_eq!(server.probe_answers(), 2);
    assert_eq!(server.count_prompt(PROBE_SCENARIO), 2);
}

#[test]
fn live_skill_session_history_yields_dataset_rows_from_sqlite() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_session_db(&root);
    let test_binary = std::env::current_exe().expect("current test binary");
    let output = ProcessCommand::new(test_binary)
        .args(["--exact", "live_skill_session_child", "--nocapture"])
        .env("EVOLVE_TEST_SESSION", "rows")
        .env("EVOLVE_TEST_ROOT", &root)
        .env("EVOLVE_TEST_API_BASE", &server.base_url)
        .env("HERMES_HOME", root.join("hermes-home"))
        .env("HOME", &root)
        .output()
        .expect("run isolated sessiondb scenario");

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{combined}");
    // The relevance judge was consulted over HTTP with the full extraction
    // prompt and its answer was mined into dataset split rows.
    assert!(server.count_prompt(RELEVANCE_MARKER) >= 1, "{combined}");
    let rows = count_dataset_rows(&root);
    assert!(
        rows >= 1,
        "sessiondb import must yield dataset rows, got {rows}"
    );
    let train =
        std::fs::read_to_string(root.join("session-data").join("train.jsonl")).unwrap_or_default();
    assert!(
        train.contains("expected_behavior"),
        "mined rows must carry the judge-provided rubric: {train}"
    );
}

#[test]
fn live_skill_session_history_exits_nonzero_when_the_judge_errors() {
    let server = MockServer::start_with_relevance_status(500);
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_session_db(&root);
    let test_binary = std::env::current_exe().expect("current test binary");
    let output = ProcessCommand::new(test_binary)
        .args(["--exact", "live_skill_session_child", "--nocapture"])
        .env("EVOLVE_TEST_SESSION", "judge500")
        .env("EVOLVE_TEST_ROOT", &root)
        .env("EVOLVE_TEST_API_BASE", &server.base_url)
        .env("HERMES_HOME", root.join("hermes-home"))
        .env("HOME", &root)
        .output()
        .expect("run isolated judge-failure scenario");

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{combined}");
    assert!(combined.contains("evaluation_failed"), "{combined}");
    assert!(combined.contains("RelevanceScoreError"), "{combined}");
    // The judge failure was propagated, not silently skipped: exactly one
    // relevance request was attempted and no dataset rows were written.
    assert_eq!(server.count_prompt(RELEVANCE_MARKER), 1);
    assert_eq!(server.request_count(), 1);
    assert_eq!(count_dataset_rows(&root), 0);
}

#[test]
fn live_skill_session_child() {
    let Some(mode) = std::env::var_os("EVOLVE_TEST_SESSION") else {
        return;
    };
    let root = PathBuf::from(std::env::var_os("EVOLVE_TEST_ROOT").expect("child fixture root"));
    let base_url = std::env::var("EVOLVE_TEST_API_BASE").expect("child API base");
    // Session rows carry judge-mined rubrics, and exact scoring is golden-only,
    // so the sessiondb import is evaluated with the judge metric.
    let mut args = skill_args(&root, &base_url, "judge", "gepa");
    let mode_index = args
        .iter()
        .position(|argument| argument == "--dataset-mode")
        .expect("dataset mode option")
        + 1;
    args[mode_index] = "sessiondb".to_owned();
    let dataset_index = args
        .iter()
        .position(|argument| argument == "--dataset")
        .expect("dataset option")
        + 1;
    args[dataset_index] = root.join("session-data").to_string_lossy().into_owned();
    args.push("--consent-sessions".to_owned());
    let out = invoke(&args);
    if mode == "judge500" {
        assert_eq!(out.code, 1, "{}", out.stderr);
        let value: Value = serde_json::from_str(&out.stdout).expect("skill JSON output");
        assert_eq!(value["status"].as_str(), Some("evaluation_failed"));
        assert_eq!(value["failure_stage"].as_str(), Some("dataset"));
        assert_eq!(value["failure_type"].as_str(), Some("RelevanceScoreError"));
        // Surface the failed-run JSON for the parent scenario.
        eprint!("{}", out.stdout);
        return;
    }
    assert_improved_skill_run(&out, &root);
    let value: Value = serde_json::from_str(&out.stdout).expect("skill JSON output");
    let total = ["train_examples", "val_examples", "holdout_examples"]
        .iter()
        .filter_map(|key| value[key].as_u64())
        .sum::<u64>();
    assert!(
        total >= 1,
        "metrics must report the mined examples: {}",
        out.stdout
    );
}

#[test]
fn live_skill_synthetic_dataset_improves_against_loopback() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);

    let mut args = skill_args(&root, &server.base_url, "judge", "gepa");
    let mode_index = args
        .iter()
        .position(|argument| argument == "--dataset-mode")
        .expect("dataset mode option")
        + 1;
    args[mode_index] = "synthetic".to_owned();
    let dataset_index = args
        .iter()
        .position(|argument| argument == "--dataset")
        .expect("dataset option")
        + 1;
    let synthetic_dir = root.join("synthetic-data");
    args[dataset_index] = synthetic_dir.to_string_lossy().into_owned();
    args.extend(["--dataset-model".to_owned(), "test/dataset".to_owned()]);

    let out = invoke(&args);

    assert_improved_skill_run(&out, &root);
    assert!(
        server.count_model("test/dataset") >= 1,
        "the dataset role must be served by the mock"
    );
    assert!(server.count_model("test/task") >= 8);
    assert_eq!(server.count_model("test/reflection"), 1);
    for name in ["train.jsonl", "val.jsonl", "holdout.jsonl"] {
        let path = synthetic_dir.join(name);
        let metadata = std::fs::symlink_metadata(&path).expect("synthetic split artifact");
        assert!(metadata.file_type().is_file(), "missing artifact {name}");
        assert!(!metadata.file_type().is_symlink());
    }
    let saved = std::fs::read_to_string(synthetic_dir.join("train.jsonl")).expect("train rows");
    assert!(saved.contains("\", \""));
    assert!(saved.contains("\": \""));
}

#[test]
fn live_skill_splits_task_and_reflection_endpoints_with_distinct_keys() {
    let task_server = MockServer::start();
    let reflection_server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let test_binary = std::env::current_exe().expect("current test binary");
    let output = ProcessCommand::new(test_binary)
        .args([
            "--exact",
            "live_skill_reflection_split_child",
            "--nocapture",
        ])
        .env("EVOLVE_TEST_SPLIT", "1")
        .env("EVOLVE_TEST_ROOT", &root)
        .env("EVOLVE_TEST_TASK_BASE", &task_server.base_url)
        .env("EVOLVE_TEST_REFLECTION_BASE", &reflection_server.base_url)
        .env("EVOLVE_TASK_KEY", "synthetic-task-credential-value")
        .env(
            "EVOLVE_REFLECTION_KEY",
            "synthetic-reflection-credential-value",
        )
        .output()
        .expect("run split-endpoint scenario");

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{combined}");
    assert!(
        !combined.contains("synthetic-task-credential-value"),
        "{combined}"
    );
    assert!(
        !combined.contains("synthetic-reflection-credential-value"),
        "{combined}"
    );

    // Task and reflection roles hit only their own endpoint, each presenting
    // its own bearer token: a local HTTP task endpoint stays usable together
    // with --allow-remote-endpoint for the reflection endpoint.
    assert!(task_server.count_model("test/task") >= 8);
    assert_eq!(task_server.count_model("test/reflection"), 0);
    assert_eq!(reflection_server.count_model("test/task"), 0);
    assert_eq!(reflection_server.count_model("test/reflection"), 1);
    for request in task_server
        .requests
        .lock()
        .expect("recorded task requests")
        .iter()
    {
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer synthetic-task-credential-value")
        );
    }
    for request in reflection_server
        .requests
        .lock()
        .expect("recorded reflection requests")
        .iter()
    {
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer synthetic-reflection-credential-value")
        );
    }
}

#[test]
fn live_skill_reflection_split_child() {
    if std::env::var_os("EVOLVE_TEST_SPLIT").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("EVOLVE_TEST_ROOT").expect("child fixture root"));
    let task_base = std::env::var("EVOLVE_TEST_TASK_BASE").expect("child task base");
    let reflection_base = std::env::var("EVOLVE_TEST_REFLECTION_BASE").expect("child reflection");
    let mut args = skill_args(&root, &task_base, "exact", "gepa");
    args.extend([
        "--allow-remote-endpoint".to_owned(),
        "--api-key-env".to_owned(),
        "EVOLVE_TASK_KEY".to_owned(),
        "--reflection-api-base".to_owned(),
        reflection_base,
        "--reflection-api-key-env".to_owned(),
        "EVOLVE_REFLECTION_KEY".to_owned(),
    ]);
    let out = invoke(&args);
    assert_improved_skill_run(&out, &root);
}

#[cfg(unix)]
#[test]
fn live_skill_tilde_output_dir_refused_before_http() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let real_output = root.join("real-output");
    std::fs::create_dir_all(&real_output).expect("real output directory");
    let home_link = root.join("home-link");
    std::os::unix::fs::symlink(&real_output, &home_link).expect("home-relative symlink");
    let test_binary = std::env::current_exe().expect("current test binary");
    let output = ProcessCommand::new(test_binary)
        .args(["--exact", "live_skill_tilde_child", "--nocapture"])
        .env("EVOLVE_TEST_TILDE", "1")
        .env("EVOLVE_TEST_ROOT", &root)
        .env("EVOLVE_TEST_API_BASE", &server.base_url)
        .env("HOME", &root)
        .output()
        .expect("run tilde expansion scenario");

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{combined}");
    assert!(combined.contains("refusing symlink"), "{combined}");
    assert_eq!(server.request_count(), 0);
}

#[test]
fn live_skill_tilde_child() {
    if std::env::var_os("EVOLVE_TEST_TILDE").is_none() {
        return;
    }
    let root = PathBuf::from(std::env::var_os("EVOLVE_TEST_ROOT").expect("child fixture root"));
    let base_url = std::env::var("EVOLVE_TEST_API_BASE").expect("child API base");
    let mut args = skill_args(&root, &base_url, "exact", "gepa");
    let output_index = args
        .iter()
        .position(|argument| argument == "--output-dir")
        .expect("output option")
        + 1;
    args[output_index] = "~/home-link".to_owned();
    let out = invoke(&args);
    assert_eq!(out.code, 1);
    assert!(out.stderr.contains("refusing symlink"), "{}", out.stderr);
    // Surface the refusal in the child process output for the parent test.
    eprint!("{}", out.stderr);
}

#[test]
fn live_commands_refuse_link_local_metadata_endpoints() {
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    for allow_remote in [false, true] {
        let mut args = skill_args(&root, "http://169.254.169.254/v1", "exact", "gepa");
        if allow_remote {
            args.push("--allow-remote-endpoint".to_owned());
        }
        let refused = invoke(&args);
        assert_eq!(refused.code, 1, "{}", refused.stderr);
        assert!(
            refused.stderr.contains("disallowed special-purpose"),
            "{}",
            refused.stderr
        );
    }

    let suite = root.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);
    let out = invoke(&[
        "targets".to_owned(),
        "--mode".to_owned(),
        "live".to_owned(),
        "--task-model".to_owned(),
        "test/target-task".to_owned(),
        "--reflection-model".to_owned(),
        "test/target-reflection".to_owned(),
        "--direct".to_owned(),
        "--max-metric-calls".to_owned(),
        "50".to_owned(),
        "--api-base".to_owned(),
        "http://169.254.169.254/v1".to_owned(),
        suite.to_string_lossy().into_owned(),
    ]);
    assert_eq!(out.code, 2);
    assert!(
        out.stdout.contains("disallowed special-purpose"),
        "{}",
        out.stdout
    );
}

#[test]
fn live_skill_refuses_remote_http_and_subprocesses_without_key_leaks() {
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let mut non_loopback = skill_args(&root, "http://192.0.2.1/v1", "exact", "gepa");
    let refused = invoke(&non_loopback);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("--allow-remote-endpoint"));

    non_loopback.push("--allow-remote-endpoint".to_owned());
    let refused = invoke(&non_loopback);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("remote endpoints must use https"));

    let server = MockServer::start();
    let mut tests = skill_args(&root, &server.base_url, "exact", "gepa");
    tests.push("--run-tests".to_owned());
    let refused = invoke(&tests);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("never executes subprocesses"));
    assert_eq!(server.request_count(), 0);

    let mut test_command = skill_args(&root, &server.base_url, "exact", "gepa");
    test_command.extend(["--test-cmd".to_owned(), "synthetic-command".to_owned()]);
    let refused = invoke(&test_command);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("--test-cmd"));
    assert_eq!(server.request_count(), 0);

    let mut accidental_secret = skill_args(&root, &server.base_url, "exact", "gepa");
    accidental_secret.extend(["--api-key-env".to_owned(), SECRET.to_owned()]);
    let refused = invoke(&accidental_secret);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("api_key_env"));
    assert!(!refused.stderr.contains(SECRET));
    assert!(!refused.stdout.contains(SECRET));
    assert_eq!(server.request_count(), 0);

    // Valid-identifier-shaped secrets are rejected before any lookup and never
    // echoed into stdout, stderr, or persisted metrics, on both key flags.
    for (flag, secret) in [
        ("--api-key-env", "sk_live_fake_12345"),
        ("--reflection-api-key-env", "sk_live_fake_12345"),
        ("--api-key-env", "ghp_fakeTokenValue123456"),
        ("--reflection-api-key-env", "ghp_fakeTokenValue123456"),
        ("--api-key-env", "AKIAIOSFODNN7EXAMPLE"),
        ("--reflection-api-key-env", "AKIAIOSFODNN7EXAMPLE"),
    ] {
        let mut leaked = skill_args(&root, &server.base_url, "exact", "gepa");
        leaked.extend([flag.to_owned(), secret.to_owned()]);
        let refused = invoke(&leaked);
        assert_eq!(refused.code, 1, "{flag} {secret}");
        assert!(refused.stderr.contains("api_key_env"), "{flag} {secret}");
        assert!(!refused.stderr.contains(secret), "{flag} {secret}");
        assert!(!refused.stdout.contains(secret), "{flag} {secret}");
        if let Ok(entries) = std::fs::read_dir(root.join("runs")) {
            for entry in entries.filter_map(std::result::Result::ok) {
                assert!(
                    !entry.path().join("metrics.json").exists(),
                    "{flag} {secret}: metrics must not persist refused credential values"
                );
            }
        }
        assert_eq!(server.request_count(), 0);
    }

    // Ambient CI credential variables are refused like host and cloud ones.
    for ci_name in ["CI_JOB_TOKEN", "CI_JOB_JWT", "CI_REGISTRY_PASSWORD"] {
        let mut ci_key = skill_args(&root, &server.base_url, "exact", "gepa");
        ci_key.extend(["--api-key-env".to_owned(), ci_name.to_owned()]);
        let refused = invoke(&ci_key);
        assert_eq!(refused.code, 1, "{ci_name}");
        assert!(refused.stderr.contains("CI"), "{ci_name}");
        assert_eq!(server.request_count(), 0);
    }
}

#[cfg(unix)]
#[test]
fn live_skill_refuses_symlinked_dataset_and_output_before_http() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let linked_dataset = root.join("linked-golden");
    std::os::unix::fs::symlink(root.join("golden"), &linked_dataset).expect("dataset symlink");
    let mut args = skill_args(&root, &server.base_url, "exact", "gepa");
    let dataset_index = args
        .iter()
        .position(|argument| argument == "--dataset")
        .expect("dataset option")
        + 1;
    args[dataset_index] = linked_dataset.to_string_lossy().into_owned();
    let refused = invoke(&args);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("refusing symlink"));

    let real_output = root.join("real-output");
    std::fs::create_dir_all(&real_output).expect("real output directory");
    let linked_output = root.join("linked-output");
    std::os::unix::fs::symlink(&real_output, &linked_output).expect("output symlink");
    let mut args = skill_args(&root, &server.base_url, "exact", "gepa");
    let output_index = args
        .iter()
        .position(|argument| argument == "--output-dir")
        .expect("output option")
        + 1;
    args[output_index] = linked_output.to_string_lossy().into_owned();
    let refused = invoke(&args);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("refusing symlink"));
    assert_eq!(server.request_count(), 0);
}

#[test]
fn live_targets_refuses_unsafe_endpoint_and_credential_values() {
    let (_temp, root) = temp_root();
    let suite = root.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);
    let base = vec![
        "targets".to_owned(),
        "--mode".to_owned(),
        "live".to_owned(),
        "--task-model".to_owned(),
        "test/target-task".to_owned(),
        "--reflection-model".to_owned(),
        "test/target-reflection".to_owned(),
        "--direct".to_owned(),
        "--max-metric-calls".to_owned(),
        "50".to_owned(),
        suite.to_string_lossy().into_owned(),
    ];
    let mut remote = base.clone();
    remote.extend(["--api-base".to_owned(), "http://192.0.2.1/v1".to_owned()]);
    let refused = invoke(&remote);
    assert_eq!(refused.code, 2);
    let report: Value = serde_json::from_str(&refused.stdout).expect("target error JSON");
    assert_eq!(report["decision"].as_str(), Some("incomplete"));
    assert!(
        report["error"]
            .as_str()
            .is_some_and(|error| error.contains("--allow-remote-endpoint"))
    );

    remote.push("--allow-remote-endpoint".to_owned());
    let refused = invoke(&remote);
    assert_eq!(refused.code, 2);
    assert!(refused.stdout.contains("remote endpoints must use https"));

    let mut secret = base;
    secret.extend([
        "--api-base".to_owned(),
        "http://127.0.0.1:9/v1".to_owned(),
        "--api-key-env".to_owned(),
        SECRET.to_owned(),
    ]);
    let refused = invoke(&secret);
    assert_eq!(refused.code, 2);
    assert!(!refused.stdout.contains(SECRET));
    assert!(!refused.stderr.contains(SECRET));
    assert!(refused.stdout.contains("api_key_env"));
}

const WORKLOAD_REACH_PANEL: &str = r#"{
  "unit": "synthetic_request",
  "total": 100,
  "eligible": 100,
  "matched": 10,
  "families": 2,
  "unknown": 0,
  "min_bps": 100,
  "min_families": 1
}
"#;

#[test]
fn offline_commands_make_no_http_requests() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let suite = root.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);

    let mut dry_run = skill_args(&root, &server.base_url, "heuristic", "gepa");
    let dataset_index = dry_run
        .iter()
        .position(|argument| argument == "--dataset-mode")
        .expect("dataset mode index");
    dry_run[dataset_index + 1] = "synthetic".to_owned();
    dry_run.push("--dry-run".to_owned());
    let dry = invoke(&dry_run);
    assert_eq!(dry.code, 0, "{}", dry.stderr);

    let offline = invoke(&[
        "targets".to_owned(),
        "--mode".to_owned(),
        "offline".to_owned(),
        "--max-metric-calls".to_owned(),
        "50".to_owned(),
        "--api-base".to_owned(),
        server.base_url.clone(),
        suite.to_string_lossy().into_owned(),
    ]);
    assert!(offline.code == 0 || offline.code == 1, "{}", offline.stdout);

    // Every remaining offline command surface stays network-free while the
    // loopback server is listening.
    let skill_path = root.join("skills").join("synthetic-skill").join("SKILL.md");
    let validated = invoke(&[
        "validate".to_owned(),
        "--file".to_owned(),
        skill_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(validated.code, 0, "{}", validated.stderr);

    let run_dir = root
        .join("output")
        .join("synthetic-skill")
        .join("20260101_000000_000000");
    write_fixture(
        &run_dir.join("metrics.json"),
        "{\"status\":\"no_change\",\"skill_name\":\"synthetic-skill\"}\n",
    );
    write_fixture(&run_dir.join("baseline_skill.md"), SKILL);
    write_fixture(&run_dir.join("evolved_skill.md"), SKILL);
    write_fixture(&run_dir.join("skill.diff"), "synthetic diff\n");
    let reported = invoke(&[
        "report".to_owned(),
        "--run-dir".to_owned(),
        run_dir.to_string_lossy().into_owned(),
    ]);
    assert_eq!(reported.code, 0, "{}", reported.stderr);

    let routed = invoke(&[
        "routing".to_owned(),
        "catalog".to_owned(),
        "--skills".to_owned(),
        root.join("skills").to_string_lossy().into_owned(),
    ]);
    assert_eq!(routed.code, 0, "{}", routed.stderr);

    let monitored = invoke(&[
        "monitor".to_owned(),
        "inventory".to_owned(),
        "--root".to_owned(),
        root.join("skills").to_string_lossy().into_owned(),
    ]);
    assert_eq!(monitored.code, 0, "{}", monitored.stderr);

    let audited = invoke(&[
        "dataset".to_owned(),
        "audit".to_owned(),
        root.join("golden").to_string_lossy().into_owned(),
    ]);
    assert_eq!(audited.code, 0, "{}", audited.stderr);

    let panel = root.join("workload-reach.json");
    write_fixture(&panel, WORKLOAD_REACH_PANEL);
    let verified = invoke(&[
        "verify".to_owned(),
        "workload-reach".to_owned(),
        panel.to_string_lossy().into_owned(),
    ]);
    assert_eq!(verified.code, 0, "{}", verified.stderr);

    assert_eq!(server.request_count(), 0);
}

#[test]
fn live_targets_uses_guarded_http_backend() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    let suite = root.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);
    let out_dir = root.join("target-output");

    let out = invoke(&[
        "targets".to_owned(),
        "--mode".to_owned(),
        "live".to_owned(),
        "--task-model".to_owned(),
        "test/target-task".to_owned(),
        "--reflection-model".to_owned(),
        "test/target-reflection".to_owned(),
        "--direct".to_owned(),
        "--direct-max-tokens".to_owned(),
        "16".to_owned(),
        "--reflection-max-tokens".to_owned(),
        "64".to_owned(),
        "--max-metric-calls".to_owned(),
        "50".to_owned(),
        "--api-base".to_owned(),
        server.base_url.clone(),
        "--request-timeout".to_owned(),
        "10".to_owned(),
        "--lm-retries".to_owned(),
        "0".to_owned(),
        "--max-lm-calls".to_owned(),
        "100".to_owned(),
        "--max-wall-seconds".to_owned(),
        "120".to_owned(),
        "--out".to_owned(),
        out_dir.to_string_lossy().into_owned(),
        suite.to_string_lossy().into_owned(),
    ]);

    assert!(
        out.code == 0 || out.code == 1,
        "stdout={} stderr={}",
        out.stdout,
        out.stderr
    );
    assert_eq!(out.stderr, "");
    let report: Value = serde_json::from_str(&out.stdout).expect("target JSON output");
    assert_eq!(report["mode"].as_str(), Some("live"));
    assert_eq!(report["policy"].as_str(), Some("direct"));
    assert_eq!(
        report["requested_models"]["task"].as_str(),
        Some("test/target-task")
    );
    assert!(report["decision"].is_string());
    assert!(server.count_model("test/target-task") >= 4);
    let written = std::fs::read_to_string(out_dir.join("report.json")).expect("target report");
    assert_eq!(written, out.stdout);
    assert!(!written.contains(SECRET));
}

#[test]
fn live_skill_gepa_budget_matches_actual_scoring_and_declared_limit() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);

    let out = invoke(&skill_args(&root, &server.base_url, "exact", "gepa"));

    assert_improved_skill_run(&out, &root);
    let value: Value = serde_json::from_str(&out.stdout).expect("skill JSON output");
    let train = value["train_examples"].as_u64().expect("train examples");
    let val = value["val_examples"].as_u64().expect("validation examples");
    let spent = &value["gepa_budget"];
    assert_eq!(spent["evaluation_limit"].as_u64(), Some(3 * (train + val)));
    let scoring = spent["metric_calls"]["scoring"]
        .as_u64()
        .expect("scoring calls");
    let charged = spent["evaluations_charged"]
        .as_u64()
        .expect("logical slots");
    assert!(scoring > 0);
    assert_eq!(scoring, charged);
    assert!(
        charged
            <= spent["evaluation_limit"]
                .as_u64()
                .expect("evaluation limit")
    );
    assert!(
        spent["metric_calls"]["feedback"]
            .as_u64()
            .expect("feedback calls")
            > 0
    );
}

#[test]
fn live_skill_task_start_cap_reconciles_and_excludes_holdout() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let mut args = skill_args(&root, &server.base_url, "exact", "gepa");
    args.push("--cap-task-starts".to_owned());

    let out = invoke(&args);

    assert_improved_skill_run(&out, &root);
    let value: Value = serde_json::from_str(&out.stdout).expect("skill JSON output");
    let spent = &value["gepa_budget"];
    let started = spent["task_starts"].as_u64().expect("task starts");
    assert!(started > 0);
    assert_eq!(spent["task_starts_refused"].as_u64(), Some(0));
    assert_eq!(spent["evaluations_charged"].as_u64(), Some(started));
    assert_eq!(spent["metric_calls"]["scoring"].as_u64(), Some(started));
}

#[test]
fn live_skill_gepa_refuses_insufficient_allowance_before_http() {
    let server = MockServer::start();
    let (_temp, root) = temp_root();
    write_skill(&root);
    write_golden(&root, false);
    let mut args = skill_args(&root, &server.base_url, "exact", "gepa");
    let index = args
        .iter()
        .position(|argument| argument == "--max-iterations")
        .expect("iteration option")
        + 1;
    args[index] = "1".to_owned();

    let out = invoke(&args);

    assert_eq!(out.code, 1, "stdout={} stderr={}", out.stdout, out.stderr);
    assert!(
        out.stderr
            .contains("allows 3 logical GEPA slots, but GEPA needs 8")
    );
    assert!(
        out.stderr.contains("Use --iterations 3 or more"),
        "stderr={}",
        out.stderr
    );
    assert_eq!(server.request_count(), 0);
    assert!(!root.join("runs").exists());
}
