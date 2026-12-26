//! Command line: evolve one tool description or prompt section against a frozen suite.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde_json::{Value, json};

use crate::contract::{Splits, Suite, load_suite, make_splits, validate_suite};
use crate::error::{Result, TargetsError};
use crate::fsutil;
use crate::gate::{CompleteReport, GateReport, INVALID, gate, gate_with_repick};
use crate::policy::{CheckedLm, DSPyPolicy, DirectPolicy, LexicalPolicy, Lm, Policy};
use crate::search::{
    DEFAULT_MINIBATCH, LMProposer, Proposer, SearchOptions, SearchResult, TermFeedbackProposer,
    iteration_reserve, run_gepa, select_complete_against,
};
use crate::source::extract_text;
use crate::util::{parse_py_float, parse_py_int, trim_py};

/// Program name shown in usage output.
pub const PROGRAM: &str = "evolution.targets.cli";

/// One-line command description.
pub const DESCRIPTION: &str =
    "CLI: evolve one tool description or prompt section against a frozen suite.";

/// Execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Deterministic lexical policy and term proposer.
    Offline,
    /// Backend-backed prediction and reflection.
    Live,
}

impl Mode {
    /// Return the lowercase mode name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Offline => "offline",
            Self::Live => "live",
        }
    }
}

/// Parsed command-line arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct CliArgs {
    /// Suite JSON path.
    pub suite: PathBuf,
    /// Execution mode.
    pub mode: Mode,
    /// Optional `PATH:SYMBOL` baseline override.
    pub from_source: Option<String>,
    /// Hard search decision budget.
    pub max_metric_calls: i64,
    /// Optional override of the suite split/search seed.
    pub seed: Option<i64>,
    /// Significance threshold.
    pub alpha: f64,
    /// Optional fresh output directory.
    pub out: Option<PathBuf>,
    /// Live task backend model identifier.
    pub task_model: Option<String>,
    /// Use one exact-label invocation per decision.
    pub direct: bool,
    /// Direct-policy output token cap.
    pub direct_max_tokens: Option<i64>,
    /// Exact task model identifier expected in every response.
    pub served_task_model: Option<String>,
    /// Exact reflection model identifier expected in every response.
    pub served_reflection_model: Option<String>,
    /// Live reflection backend model identifier.
    pub reflection_model: Option<String>,
    /// Reflection proposal output token cap.
    pub reflection_max_tokens: Option<i64>,
    /// Shared OpenAI-compatible live endpoint.
    pub api_base: Option<String>,
    /// Environment variable name holding the shared endpoint credential.
    pub api_key_env: Option<String>,
    /// Owner-only regular file holding the shared endpoint credential.
    pub api_key_file: Option<PathBuf>,
    /// Optional separate reflection endpoint.
    pub reflection_api_base: Option<String>,
    /// Environment variable name holding the reflection endpoint credential.
    pub reflection_api_key_env: Option<String>,
    /// Owner-only regular file holding the reflection endpoint credential.
    pub reflection_api_key_file: Option<PathBuf>,
    /// Permit remote HTTPS endpoints explicitly.
    pub allow_remote_endpoint: bool,
    /// Per-request timeout in seconds.
    pub request_timeout: f64,
    /// Retry count for transient request failures.
    pub lm_retries: u32,
    /// Optional shared live model call budget.
    pub max_lm_calls: Option<u64>,
    /// Optional shared wall-clock budget in seconds.
    pub max_wall_seconds: Option<f64>,
}

/// Command-line parser mirroring the reference options.
#[derive(Clone, Copy, Debug, Default)]
pub struct CliParser;

const USAGE: &str = "usage: evolution.targets.cli [-h] [--mode {offline,live}]\n\
               [--from-source PATH:SYMBOL] [--max-metric-calls MAX_METRIC_CALLS]\n\
               [--seed SEED] [--alpha ALPHA] [--out OUT] [--task-model TASK_MODEL]\n\
               [--direct] [--direct-max-tokens DIRECT_MAX_TOKENS]\n\
               [--served-task-model SERVED_TASK_MODEL]\n\
               [--served-reflection-model SERVED_REFLECTION_MODEL]\n\
               [--reflection-model REFLECTION_MODEL]\n\
               [--reflection-max-tokens REFLECTION_MAX_TOKENS]\n\
               [--api-base API_BASE] [--api-key-env API_KEY_ENV]\n\
               [--api-key-file API_KEY_FILE]\n\
               [--reflection-api-base REFLECTION_API_BASE]\n\
               [--reflection-api-key-env REFLECTION_API_KEY_ENV]\n\
               [--reflection-api-key-file REFLECTION_API_KEY_FILE]\n\
               [--allow-remote-endpoint] [--request-timeout REQUEST_TIMEOUT]\n\
               [--lm-retries LM_RETRIES] [--max-lm-calls MAX_LM_CALLS]\n\
               [--max-wall-seconds MAX_WALL_SECONDS]\n\
               suite";

impl CliParser {
    /// Parse an argument vector, excluding the program name.
    pub fn parse_args(&self, argv: &[String]) -> std::result::Result<CliArgs, String> {
        parse_cli(argv)
    }

    /// Return the one-line usage text.
    pub const fn usage(&self) -> &'static str {
        USAGE
    }

    /// Return the full help text.
    pub fn help(&self) -> String {
        format!(
            "{DESCRIPTION}\n\n{USAGE}\n\n\
             positional arguments:\n  suite\n\n\
             options:\n  -h, --help            show this help message and exit\n  \
             --mode {{offline,live}}  execution mode (default: offline)\n  \
             --from-source PATH:SYMBOL\n  \
             --max-metric-calls MAX_METRIC_CALLS\n  \
             --seed SEED\n  \
             --alpha ALPHA\n  \
             --out OUT\n  \
             --task-model TASK_MODEL\n  \
             --direct\n  \
             --direct-max-tokens DIRECT_MAX_TOKENS\n  \
             --served-task-model SERVED_TASK_MODEL\n  \
             --served-reflection-model SERVED_REFLECTION_MODEL\n  \
             --reflection-model REFLECTION_MODEL\n  \
             --reflection-max-tokens REFLECTION_MAX_TOKENS\n  \
             --api-base API_BASE\n  \
             --api-key-env API_KEY_ENV\n  \
             --api-key-file API_KEY_FILE\n  \
             --reflection-api-base REFLECTION_API_BASE\n  \
             --reflection-api-key-env REFLECTION_API_KEY_ENV\n  \
             --reflection-api-key-file REFLECTION_API_KEY_FILE\n  \
             --allow-remote-endpoint\n  \
             --request-timeout REQUEST_TIMEOUT\n  \
             --lm-retries LM_RETRIES\n  \
             --max-lm-calls MAX_LM_CALLS\n  \
             --max-wall-seconds MAX_WALL_SECONDS"
        )
    }
}

/// Build the command-line parser.
pub fn build_parser() -> CliParser {
    CliParser
}

fn take_option_value(
    name: &str,
    inline: Option<String>,
    argv: &[String],
    index: &mut usize,
) -> std::result::Result<String, String> {
    if let Some(value) = inline {
        return Ok(value);
    }
    let next = *index + 1;
    if next >= argv.len() {
        return Err(format!("argument {name}: expected one argument"));
    }
    *index = next;
    Ok(argv[next].clone())
}

fn parse_int_option(
    name: &str,
    inline: Option<String>,
    argv: &[String],
    index: &mut usize,
) -> std::result::Result<i64, String> {
    let raw = take_option_value(name, inline, argv, index)?;
    parse_py_int(&raw).ok_or_else(|| format!("argument {name}: invalid int value: '{raw}'"))
}

fn parse_float_option(
    name: &str,
    inline: Option<String>,
    argv: &[String],
    index: &mut usize,
) -> std::result::Result<f64, String> {
    let raw = take_option_value(name, inline, argv, index)?;
    parse_py_float(&raw).ok_or_else(|| format!("argument {name}: invalid float value: '{raw}'"))
}

fn parse_u64_option(
    name: &str,
    inline: Option<String>,
    argv: &[String],
    index: &mut usize,
) -> std::result::Result<u64, String> {
    let raw = take_option_value(name, inline, argv, index)?;
    raw.parse::<u64>()
        .map_err(|_| format!("argument {name}: invalid int value: '{raw}'"))
}

#[allow(clippy::too_many_lines)]
fn parse_cli(argv: &[String]) -> std::result::Result<CliArgs, String> {
    let mut suite: Option<PathBuf> = None;
    let mut parsed = CliArgs {
        suite: PathBuf::new(),
        mode: Mode::Offline,
        from_source: None,
        max_metric_calls: 200,
        seed: None,
        alpha: 0.05,
        out: None,
        task_model: None,
        direct: false,
        direct_max_tokens: None,
        served_task_model: None,
        served_reflection_model: None,
        reflection_model: None,
        reflection_max_tokens: None,
        api_base: None,
        api_key_env: None,
        api_key_file: None,
        reflection_api_base: None,
        reflection_api_key_env: None,
        reflection_api_key_file: None,
        allow_remote_endpoint: false,
        request_timeout: 120.0,
        lm_retries: 2,
        max_lm_calls: None,
        max_wall_seconds: None,
    };
    let mut index = 0_usize;
    let mut positional_only = false;
    while index < argv.len() {
        let argument = &argv[index];
        if !positional_only && argument == "--" {
            positional_only = true;
            index += 1;
            continue;
        }
        if !positional_only && argument.starts_with("--") {
            let (name, inline) = match argument.split_once('=') {
                Some((name, value)) => (name, Some(value.to_owned())),
                None => (argument.as_str(), None),
            };
            match name {
                "--mode" => {
                    let value = take_option_value(name, inline, argv, &mut index)?;
                    parsed.mode = match value.as_str() {
                        "offline" => Mode::Offline,
                        "live" => Mode::Live,
                        other => {
                            return Err(format!(
                                "argument --mode: invalid choice: '{other}' (choose from 'offline', 'live')"
                            ));
                        }
                    };
                }
                "--from-source" => {
                    parsed.from_source = Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--max-metric-calls" => {
                    parsed.max_metric_calls = parse_int_option(name, inline, argv, &mut index)?;
                }
                "--seed" => {
                    parsed.seed = Some(parse_int_option(name, inline, argv, &mut index)?);
                }
                "--alpha" => {
                    parsed.alpha = parse_float_option(name, inline, argv, &mut index)?;
                }
                "--out" => {
                    parsed.out = Some(PathBuf::from(take_option_value(
                        name, inline, argv, &mut index,
                    )?));
                }
                "--task-model" => {
                    parsed.task_model = Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--direct" => {
                    if inline.is_some() {
                        return Err("argument --direct: ignored explicit argument".to_owned());
                    }
                    parsed.direct = true;
                }
                "--direct-max-tokens" => {
                    parsed.direct_max_tokens =
                        Some(parse_int_option(name, inline, argv, &mut index)?);
                }
                "--served-task-model" => {
                    parsed.served_task_model =
                        Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--served-reflection-model" => {
                    parsed.served_reflection_model =
                        Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--reflection-model" => {
                    parsed.reflection_model =
                        Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--reflection-max-tokens" => {
                    parsed.reflection_max_tokens =
                        Some(parse_int_option(name, inline, argv, &mut index)?);
                }
                "--api-base" => {
                    parsed.api_base = Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--api-key-env" => {
                    parsed.api_key_env = Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--api-key-file" => {
                    parsed.api_key_file = Some(PathBuf::from(take_option_value(
                        name, inline, argv, &mut index,
                    )?));
                }
                "--reflection-api-base" => {
                    parsed.reflection_api_base =
                        Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--reflection-api-key-env" => {
                    parsed.reflection_api_key_env =
                        Some(take_option_value(name, inline, argv, &mut index)?);
                }
                "--reflection-api-key-file" => {
                    parsed.reflection_api_key_file = Some(PathBuf::from(take_option_value(
                        name, inline, argv, &mut index,
                    )?));
                }
                "--allow-remote-endpoint" => {
                    if inline.is_some() {
                        return Err(
                            "argument --allow-remote-endpoint: ignored explicit argument"
                                .to_owned(),
                        );
                    }
                    parsed.allow_remote_endpoint = true;
                }
                "--request-timeout" => {
                    parsed.request_timeout = parse_float_option(name, inline, argv, &mut index)?;
                }
                "--lm-retries" => {
                    parsed.lm_retries = parse_u64_option(name, inline, argv, &mut index)?
                        .try_into()
                        .map_err(|_| format!("argument {name}: value is out of range"))?;
                }
                "--max-lm-calls" => {
                    parsed.max_lm_calls = Some(parse_u64_option(name, inline, argv, &mut index)?);
                }
                "--max-wall-seconds" => {
                    parsed.max_wall_seconds =
                        Some(parse_float_option(name, inline, argv, &mut index)?);
                }
                _ => return Err(format!("unrecognized arguments: {argument}")),
            }
            index += 1;
            continue;
        }
        if !positional_only && argument.starts_with('-') && argument.len() > 1 {
            return Err(format!("unrecognized arguments: {argument}"));
        }
        if suite.is_none() {
            suite = Some(PathBuf::from(argument));
        } else {
            return Err(format!("unrecognized arguments: {argument}"));
        }
        index += 1;
    }
    for (env, file, message) in [
        (
            parsed.api_key_env.is_some(),
            parsed.api_key_file.is_some(),
            "--api-key-env and --api-key-file conflict; choose one",
        ),
        (
            parsed.reflection_api_key_env.is_some(),
            parsed.reflection_api_key_file.is_some(),
            "--reflection-api-key-env and --reflection-api-key-file conflict; choose one",
        ),
    ] {
        if env && file {
            return Err(message.to_owned());
        }
    }
    let Some(suite) = suite else {
        return Err("the following arguments are required: suite".to_owned());
    };
    parsed.suite = suite;
    Ok(parsed)
}

/// Backend factory used by live command execution.
pub trait LiveBackend {
    /// Build an unchecked task backend for the model identifier.
    fn base_task_lm(&self, model: &str, direct: bool) -> Result<Box<dyn Lm>>;
    /// Build an unchecked reflection backend for the model identifier.
    fn base_reflection_lm(&self, model: &str) -> Result<Box<dyn Lm>>;
}

#[derive(Serialize)]
struct SearchSummary {
    num_candidates: usize,
    val_scores: Vec<f64>,
    metric_calls: usize,
    metric_limit: usize,
    proposer_rejections: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    val_complete: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gepa_best_idx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_idx: Option<usize>,
}

#[derive(Serialize)]
struct RequestedModels {
    task: String,
    reflection: String,
}

#[derive(Serialize)]
#[serde(transparent)]
struct VerifiedReflectionModel(Option<String>);

#[derive(Serialize)]
struct ReportDocument<'a> {
    target: &'a str,
    kind: &'a str,
    mode: &'a str,
    policy: &'a str,
    search: SearchSummary,
    decision: &'a str,
    exit_code: i32,
    reasons: &'a [String],
    selected_on_val: &'a str,
    val: &'a std::collections::BTreeMap<String, f64>,
    test: &'a std::collections::BTreeMap<String, f64>,
    p_vs_baseline: f64,
    p_vs_alternatives: &'a std::collections::BTreeMap<String, f64>,
    n_train: usize,
    n_val: usize,
    n_test: usize,
    evolved_text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    complete: Option<&'a CompleteReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reflection_max_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    requested_models: Option<RequestedModels>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_task_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_reflection_model: Option<VerifiedReflectionModel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    direct_max_tokens: Option<i64>,
}

fn error_json(decision: &str, message: &str) -> Value {
    json!({"decision": decision, "error": message})
}

fn write_compact(writer: &mut dyn Write, value: &Value) -> bool {
    match serde_json::to_string(value) {
        Ok(text) => writeln!(writer, "{text}").is_ok(),
        Err(_) => false,
    }
}

fn invalid(writer: &mut dyn Write, message: &str) -> i32 {
    let value = error_json("invalid", message);
    let _ = write_compact(writer, &value);
    INVALID
}

fn incomplete(writer: &mut dyn Write, message: &str) -> i32 {
    let value = error_json("incomplete", message);
    let _ = write_compact(writer, &value);
    INVALID
}

fn prepare_suite(args: &CliArgs) -> Result<(Suite, Splits)> {
    if !(args.alpha > 0.0 && args.alpha < 1.0) || args.max_metric_calls <= 0 {
        return Err(TargetsError::Contract("invalid alpha or budget".to_owned()));
    }
    let mut suite = load_suite(&args.suite)?;
    if let Some(source) = &args.from_source {
        let (path, symbol) = source
            .rsplit_once(':')
            .map_or(("", source.as_str()), |(path, symbol)| (path, symbol));
        suite.target.text = extract_text(Path::new(path), symbol)?;
        validate_suite(&suite)?;
    }
    if let Some(seed) = args.seed {
        suite.seed = seed;
    }
    let splits = make_splits(&suite)?;
    let minimum = splits.val.len().saturating_add(iteration_reserve(
        splits.train.len(),
        splits.val.len(),
        DEFAULT_MINIBATCH,
    ));
    let budget = usize::try_from(args.max_metric_calls)
        .map_err(|_| TargetsError::Contract("invalid alpha or budget".to_owned()))?;
    if budget < minimum {
        return Err(TargetsError::Contract(format!(
            "Budget of {budget} cannot cover baseline validation and one search iteration. \
             Use --max-metric-calls {minimum} or higher for this split."
        )));
    }
    Ok((suite, splits))
}

fn validate_options(writer: &mut dyn Write, args: &CliArgs) -> Option<i32> {
    if let Some(out) = &args.out {
        let raw = out.as_os_str().to_string_lossy();
        if trim_py(raw.as_ref()).is_empty() {
            return Some(invalid(writer, "--out requires a non-empty path"));
        }
    }
    if !args.request_timeout.is_finite() || args.request_timeout <= 0.0 {
        return Some(invalid(
            writer,
            "--request-timeout requires a positive number of seconds",
        ));
    }
    if let Some(limit) = args.max_wall_seconds
        && (!limit.is_finite() || limit <= 0.0)
    {
        return Some(invalid(
            writer,
            "--max-wall-seconds requires a positive number of seconds",
        ));
    }
    for pin in [&args.served_task_model, &args.served_reflection_model] {
        if let Some(pin) = pin
            && (args.mode != Mode::Live || trim_py(pin).is_empty())
        {
            return Some(invalid(
                writer,
                "model pins require live mode and a model ID",
            ));
        }
    }
    if args.direct && args.mode != Mode::Live {
        return Some(invalid(writer, "--direct requires --mode live"));
    }
    if let Some(limit) = args.direct_max_tokens
        && (!args.direct || limit < 1)
    {
        return Some(invalid(
            writer,
            "--direct-max-tokens requires --direct and a positive count",
        ));
    }
    if let Some(limit) = args.reflection_max_tokens
        && (args.mode != Mode::Live || limit < 1)
    {
        return Some(invalid(
            writer,
            "--reflection-max-tokens requires live mode and a positive count",
        ));
    }
    None
}

struct LiveSetup {
    policy: Box<dyn Policy>,
    proposer: Box<dyn Proposer>,
    reflection_limit: Option<i64>,
    requested_models: Option<RequestedModels>,
    verified_task_model: Option<String>,
    reflection_audit: Option<Rc<CheckedLm>>,
    direct_max_tokens: Option<i64>,
}

fn setup_offline() -> LiveSetup {
    LiveSetup {
        policy: Box::new(LexicalPolicy::new()),
        proposer: Box::new(TermFeedbackProposer::default()),
        reflection_limit: None,
        requested_models: None,
        verified_task_model: None,
        reflection_audit: None,
        direct_max_tokens: None,
    }
}

fn setup_live(
    writer: &mut dyn Write,
    args: &CliArgs,
    backend: Option<&dyn LiveBackend>,
) -> std::result::Result<LiveSetup, i32> {
    let (Some(task_model), Some(reflection_model)) =
        (args.task_model.clone(), args.reflection_model.clone())
    else {
        return Err(invalid(
            writer,
            "live mode needs --task-model and --reflection-model",
        ));
    };
    if task_model.is_empty() || reflection_model.is_empty() {
        return Err(invalid(
            writer,
            "live mode needs --task-model and --reflection-model",
        ));
    }
    let Some(backend) = backend else {
        return Err(incomplete(writer, "live mode requires an LM backend"));
    };
    let task_raw = match backend.base_task_lm(&task_model, args.direct) {
        Ok(lm) => lm,
        Err(error) => return Err(incomplete(writer, &error.to_string())),
    };
    let reflection_raw = match backend.base_reflection_lm(&reflection_model) {
        Ok(lm) => lm,
        Err(error) => return Err(incomplete(writer, &error.to_string())),
    };
    let (policy, verified_task_model, direct_max_tokens): (
        Box<dyn Policy>,
        Option<String>,
        Option<i64>,
    ) = if args.direct {
        let max_tokens = args
            .direct_max_tokens
            .unwrap_or(DirectPolicy::DEFAULT_MAX_TOKENS);
        let direct = DirectPolicy::new(task_raw, max_tokens, args.served_task_model.clone());
        let verified = Some(direct.served_model().to_owned());
        (Box::new(direct), verified, Some(max_tokens))
    } else {
        let checked = Rc::new(CheckedLm::new(
            task_raw,
            "task",
            args.served_task_model.clone(),
        ));
        let verified = Some(checked.expected().to_owned());
        (
            Box::new(DSPyPolicy::new(Box::new(Rc::clone(&checked)), None)),
            verified,
            None,
        )
    };
    let reflection_checked = Rc::new(CheckedLm::new(
        reflection_raw,
        "reflection",
        args.served_reflection_model.clone(),
    ));
    let limit = args
        .reflection_max_tokens
        .unwrap_or(LMProposer::DEFAULT_MAX_TOKENS);
    let reflection_proposer =
        match LMProposer::with_options(Box::new(Rc::clone(&reflection_checked)), 2, limit) {
            Ok(proposer) => proposer,
            Err(error) => return Err(incomplete(writer, &error.to_string())),
        };
    Ok(LiveSetup {
        policy,
        proposer: Box::new(reflection_proposer),
        reflection_limit: Some(limit),
        requested_models: Some(RequestedModels {
            task: task_model,
            reflection: reflection_model,
        }),
        verified_task_model,
        reflection_audit: Some(reflection_checked),
        direct_max_tokens,
    })
}

fn execute_search(
    args: &CliArgs,
    suite: &Suite,
    splits: &Splits,
    setup: &mut LiveSetup,
    out_dir: Option<&Path>,
) -> Result<(SearchResult, GateReport)> {
    if let Some(out) = out_dir {
        fsutil::ensure_no_symlink_components(out)?;
        if let Err(error) = std::fs::create_dir(out) {
            return Err(TargetsError::Io(
                if error.kind() == std::io::ErrorKind::AlreadyExists {
                    std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!("[Errno 17] File exists: '{}'", out.display()),
                    )
                } else {
                    error
                },
            ));
        }
    }
    let max_calls = usize::try_from(args.max_metric_calls)
        .map_err(|_| TargetsError::Contract("invalid alpha or budget".to_owned()))?;
    let options = SearchOptions {
        max_metric_calls: max_calls,
        seed: suite.seed,
        run_dir: out_dir.map(|out| out.join("gepa")),
        minibatch: DEFAULT_MINIBATCH,
    };
    let mut search = run_gepa(
        suite,
        &*setup.policy,
        &mut *setup.proposer,
        &splits.train,
        &splits.val,
        &options,
    )?;
    let initial_text = search.best_text.clone();
    let report = if suite.required_variants.is_some() {
        gate_with_repick(
            suite,
            splits,
            &*setup.policy,
            &initial_text,
            args.alpha,
            |rivals| {
                let (chosen, _) = select_complete_against(&search, &splits.val, rivals);
                let text = search.candidate_texts.get(chosen).cloned().ok_or_else(|| {
                    TargetsError::Contract("selected candidate is missing".to_owned())
                })?;
                search.selected_idx = Some(chosen);
                Ok(text)
            },
        )?
    } else {
        gate(suite, splits, &*setup.policy, &initial_text, args.alpha)?
    };
    Ok((search, report))
}

/// Write one output document atomically after refusing symlinked components.
///
/// The document is written to an exclusive temporary file inside the verified
/// parent directory and renamed over the target, so a path swapped for a link
/// between validation and the write cannot be followed.
static STAGE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct StageDirGuard(PathBuf);

impl Drop for StageDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Publish output files through a staging directory inside `out` so incomplete
/// files are never visible and the final file (`report.json`) commits last.
fn publish_output_files(out: &Path, files: &[(&str, String)]) -> Result<()> {
    fsutil::ensure_no_symlink_components(out)?;
    for (name, _) in files {
        fsutil::ensure_no_symlink_components(&out.join(name))?;
    }
    std::fs::create_dir_all(out)?;
    fsutil::ensure_no_symlink_components(out)?;

    let pid = std::process::id();
    let mut stage_dir = None;
    for _ in 0..64 {
        let seq = STAGE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = out.join(format!(".targets-stage-{pid}-{seq}"));
        match std::fs::create_dir(&candidate) {
            Ok(()) => {
                stage_dir = Some(candidate);
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(TargetsError::Io(error)),
        }
    }
    let stage_dir = stage_dir.ok_or_else(|| {
        TargetsError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate staging directory",
        ))
    })?;
    let _guard = StageDirGuard(stage_dir.clone());

    for (name, content) in files {
        fsutil::write_atomic(&stage_dir.join(name), content.as_bytes())?;
    }
    for (name, _) in files {
        let destination = out.join(name);
        fsutil::ensure_no_symlink_components(&destination)?;
        if let Ok(metadata) = std::fs::symlink_metadata(&destination)
            && !metadata.file_type().is_file()
        {
            return Err(TargetsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{}: refusing non-regular file", destination.display()),
            )));
        }
    }
    for (name, _) in files {
        let destination = out.join(name);
        fsutil::ensure_no_symlink_components(&destination)?;
        std::fs::rename(stage_dir.join(name), &destination)?;
    }
    Ok(())
}

fn run_internal(argv: &[String], backend: Option<&dyn LiveBackend>, writer: &mut dyn Write) -> i32 {
    if argv
        .iter()
        .take_while(|argument| argument.as_str() != "--")
        .any(|argument| argument.as_str() == "-h" || argument.as_str() == "--help")
    {
        let text = build_parser().help();
        if writeln!(writer, "{text}").is_err() {
            return INVALID;
        }
        return 0;
    }
    let parsed = match build_parser().parse_args(argv) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("{message}");
            return INVALID;
        }
    };
    // Options are validated before the suite is loaded or split, so an
    // invalid flag combination can never trigger suite preparation or leave
    // side effects behind.
    if let Some(code) = validate_options(writer, &parsed) {
        return code;
    }
    let (suite, splits) = match prepare_suite(&parsed) {
        Ok(value) => value,
        Err(error) => return invalid(writer, &error.to_string()),
    };
    let mut setup = if parsed.mode == Mode::Live {
        match setup_live(writer, &parsed, backend) {
            Ok(setup) => setup,
            Err(code) => return code,
        }
    } else {
        setup_offline()
    };
    let out_dir = parsed.out.clone();
    let execution = execute_search(&parsed, &suite, &splits, &mut setup, out_dir.as_deref());
    let (search, report) = match execution {
        Ok(value) => value,
        Err(error) => return incomplete(writer, &error.to_string()),
    };
    let LiveSetup {
        policy,
        proposer: _,
        reflection_limit,
        requested_models,
        verified_task_model,
        reflection_audit,
        direct_max_tokens,
    } = setup;
    let verified_reflection_model = reflection_audit.as_ref().map(|checked| {
        VerifiedReflectionModel(if checked.checked() > 0 {
            Some(checked.expected().to_owned())
        } else {
            None
        })
    });
    let search_summary = SearchSummary {
        num_candidates: search.num_candidates,
        val_scores: search.val_scores,
        metric_calls: search.metric_calls,
        metric_limit: search.metric_limit,
        proposer_rejections: search.proposer_rejections,
        val_complete: search.val_complete,
        gepa_best_idx: search.gepa_best_idx,
        selected_idx: search.selected_idx,
    };
    let document = ReportDocument {
        target: &suite.target.name,
        kind: &suite.target.kind,
        mode: parsed.mode.as_str(),
        policy: policy.name(),
        search: search_summary,
        decision: &report.decision,
        exit_code: report.exit_code,
        reasons: &report.reasons,
        selected_on_val: &report.selected_on_val,
        val: &report.val,
        test: &report.test,
        p_vs_baseline: report.p_vs_baseline,
        p_vs_alternatives: &report.p_vs_alternatives,
        n_train: report.n_train,
        n_val: report.n_val,
        n_test: report.n_test,
        evolved_text: &report.evolved_text,
        complete: report.complete.as_ref(),
        reflection_max_tokens: reflection_limit,
        requested_models,
        verified_task_model,
        verified_reflection_model,
        direct_max_tokens,
    };
    let pretty = match serde_json::to_string_pretty(&document) {
        Ok(text) => text,
        Err(error) => return incomplete(writer, &error.to_string()),
    };
    if let Some(out) = &out_dir {
        let mut files: Vec<(&str, String)> = Vec::with_capacity(2);
        if report.decision == "improved" {
            files.push(("candidate.txt", format!("{}\n", report.evolved_text)));
        }
        files.push(("report.json", format!("{pretty}\n")));
        if let Err(error) = publish_output_files(out, &files) {
            return incomplete(writer, &format!("could not save results: {error}"));
        }
    }
    if writeln!(writer, "{pretty}").is_err() {
        return INVALID;
    }
    report.exit_code
}

/// Execute one command with output written to `writer`.
///
/// Exit codes follow the gate contract: `IMPROVED` (0) for a deployable
/// improvement, `NO_IMPROVEMENT` (1) for a completed run without one, and
/// `INVALID` (2) for help write failures, parse errors, invalid options,
/// suite contract and symlink refusals, and incomplete evaluations. A
/// symlinked suite is refused inside `prepare_suite` as a
/// `TargetsError::Contract` "refusing symlink" error, serialized into the
/// "invalid" report, and returned as code 2; the typed error itself does
/// not cross the boundary, the integer code does. The outer `evolve
/// targets` wrapper forwards that integer through its `from_i32` mapping,
/// where 2 is the invalid/usage code, so the delegated path already exits
/// 2. The wrapper still pre-checks symlinked inputs with its own plain
/// message error, which currently exits 1; aligning that pre-check with
/// this contract, and the contract tests that pin 1, belongs to the CLI
/// lane that owns the wrapper.
pub fn run_with_writer(argv: &[String], writer: &mut dyn Write) -> i32 {
    run_internal(argv, None, writer)
}

/// Execute one live command with an explicit backend factory.
pub fn run_with_live_backend(
    argv: &[String],
    backend: &dyn LiveBackend,
    writer: &mut dyn Write,
) -> i32 {
    run_internal(argv, Some(backend), writer)
}

/// Execute one command, writing output to standard output.
pub fn run(argv: &[String]) -> i32 {
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    run_with_writer(argv, &mut handle)
}

/// Run the command-line entry point from process arguments.
pub fn main() -> i32 {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    run(&arguments)
}

#[cfg(test)]
mod publish_tests {
    use super::publish_output_files;

    #[test]
    fn publish_output_files_stages_atomically_and_publishes_no_partials_on_error()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out");
        std::fs::create_dir_all(out.join("report.json"))?;
        let files = vec![
            ("candidate.txt", "evolved\n".to_owned()),
            ("report.json", "{\"decision\":\"improved\"}\n".to_owned()),
        ];
        let Err(error) = publish_output_files(&out, &files) else {
            return Err("expected publish_output_files to refuse directory target".into());
        };
        assert!(error.to_string().contains("refusing non-regular file"));
        assert!(!out.join("candidate.txt").exists());
        let entries: Vec<_> = std::fs::read_dir(&out)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["report.json".to_owned()]);
        Ok(())
    }

    #[test]
    fn publish_output_files_writes_candidate_and_report_cleanly()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out");
        std::fs::create_dir(&out)?;
        let files = vec![
            ("candidate.txt", "evolved\n".to_owned()),
            ("report.json", "{\"decision\":\"improved\"}\n".to_owned()),
        ];
        publish_output_files(&out, &files)?;
        assert_eq!(
            std::fs::read_to_string(out.join("candidate.txt"))?,
            "evolved\n"
        );
        assert_eq!(
            std::fs::read_to_string(out.join("report.json"))?,
            "{\"decision\":\"improved\"}\n"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&out)?
            .filter_map(std::result::Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".targets-stage-")
            })
            .collect();
        assert!(leftovers.is_empty());
        Ok(())
    }
}
