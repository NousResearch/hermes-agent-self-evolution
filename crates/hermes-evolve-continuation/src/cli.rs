//! Command surface: `freeze`, `verify`, `run`, and `report`.
//!
//! Exit codes mirror the reference interface: `0` success, `2` invalid usage or
//! verification failure, and `5` an underfunded grid cap.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_evolve_core::local_probe::LOCAL_MODELS;
use serde_json::Value;

use crate::error::{ContinuationError, Result};
use crate::nous::{self, MODELS, NOUS_API_KEY_ENV, Nous, PROTOCOL};
use crate::policies::{self, PolicyRegistry};
use crate::pyjson::{PyJson, python_float_repr};
use crate::pytext;
use crate::runner::{self, CallBudget, Model, NUM_PREDICT, OllamaLocal, VerifyPlan};
use crate::stats;
use crate::tasks::{self, Spec};
use crate::transport::HttpTransport;
use crate::util::{
    MAX_MANIFEST_BYTES, MAX_RECORD_BYTES, ensure_no_symlink_components, read_text_bounded,
};
use crate::visibility;

const MODEL_CHOICES: [&str; 4] = [LOCAL_MODELS[0], LOCAL_MODELS[1], MODELS[0], MODELS[1]];

/// Optional injected settings for the command surface.
#[derive(Clone, Default)]
pub struct CliContext {
    /// Explicit environment values used for credential lookup instead of the
    /// process environment.
    pub environ: Option<BTreeMap<String, String>>,
    /// Transport used for local loopback requests.
    pub ollama_transport: Option<Arc<dyn HttpTransport>>,
    /// Transport used for remote route requests.
    pub nous_transport: Option<Arc<dyn HttpTransport>>,
    /// Policy registry override used by verification and visibility checks.
    pub policies: Option<PolicyRegistry>,
}

/// Result of one command invocation, including captured output and exit code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliOutcome {
    /// Process exit code.
    pub code: i32,
    /// Standard output text.
    pub stdout: String,
    /// Standard error text.
    pub stderr: String,
}

impl CliOutcome {
    /// Create a successful empty outcome.
    fn success() -> Self {
        Self {
            code: 0,
            stdout: String::new(),
            stderr: String::new(),
        }
    }

    /// Append one line to standard output.
    fn line_out(&mut self, line: &str) {
        self.stdout.push_str(line);
        self.stdout.push('\n');
    }

    /// Append one line to standard error.
    fn line_err(&mut self, line: &str) {
        self.stderr.push_str(line);
        self.stderr.push('\n');
    }
}

/// Build a failed outcome with one error line.
fn fail(message: &str, code: i32) -> CliOutcome {
    let mut outcome = CliOutcome::success();
    outcome.code = code;
    outcome.line_err(message);
    outcome
}

/// Build a parse failure outcome with a usage line.
fn usage_fail(message: &str) -> CliOutcome {
    let mut outcome = CliOutcome::success();
    outcome.code = 2;
    outcome.line_err("usage: evolution.continuation {freeze,verify,run,report}");
    outcome.line_err(&format!("error: {message}"));
    outcome
}

/// Parsed `run` arguments.
struct RunArgs {
    provider: String,
    model: String,
    split: String,
    family: Option<String>,
    alternate: bool,
    permute: bool,
    per_family: i64,
    policies: String,
    max_calls: i64,
    num_predict: Option<i64>,
    out: PathBuf,
}

/// Parsed `report` arguments.
struct ReportArgs {
    results: PathBuf,
    reference: String,
}

/// One parsed subcommand.
enum ParsedCommand {
    Freeze,
    Verify,
    Run(RunArgs),
    Report(ReportArgs),
}

/// Split `--flag=value` tokens into their parts.
fn split_option(token: &str) -> (&str, Option<&str>) {
    match token.split_once('=') {
        Some((flag, value)) => (flag, Some(value)),
        None => (token, None),
    }
}

/// Consume the next argument value or an inline value.
fn option_value<'a>(
    flag: &str,
    inline: Option<&'a str>,
    argv: &'a [String],
    index: &mut usize,
) -> std::result::Result<&'a str, String> {
    if let Some(value) = inline {
        return Ok(value);
    }
    *index += 1;
    argv.get(*index)
        .map(String::as_str)
        .ok_or_else(|| format!("argument {flag}: expected one argument"))
}

/// Reject an inline value on a boolean flag.
fn reject_inline(flag: &str, inline: Option<&str>) -> std::result::Result<(), String> {
    if inline.is_some() {
        Err(format!("argument {flag}: unexpected value"))
    } else {
        Ok(())
    }
}

/// Parse an integer option value.
fn parse_i64_option(flag: &str, value: &str) -> std::result::Result<i64, String> {
    value
        .parse::<i64>()
        .map_err(|_| format!("argument {flag}: invalid int value: '{value}'"))
}

struct RawRunArgs {
    provider: Option<String>,
    model: Option<String>,
    split: Option<String>,
    family: Option<String>,
    alternate: bool,
    permute: bool,
    per_family: Option<i64>,
    policy_list: Option<String>,
    max_calls: Option<i64>,
    num_predict: Option<i64>,
    out: Option<PathBuf>,
    allow_remote_endpoint: bool,
}

/// Parse the `run` subcommand options.
fn parse_run(argv: &[String]) -> std::result::Result<ParsedCommand, String> {
    let mut raw = RawRunArgs {
        provider: None,
        model: None,
        split: None,
        family: None,
        alternate: false,
        permute: false,
        per_family: None,
        policy_list: None,
        max_calls: None,
        num_predict: None,
        out: None,
        allow_remote_endpoint: false,
    };
    let mut index = 0_usize;
    while index < argv.len() {
        let token = argv[index].as_str();
        if !token.starts_with("--") {
            return Err(format!("unrecognized arguments: {token}"));
        }
        let (flag, inline) = split_option(token);
        match flag {
            "--provider" => {
                raw.provider = Some(option_value(flag, inline, argv, &mut index)?.to_owned());
            }
            "--model" => {
                raw.model = Some(option_value(flag, inline, argv, &mut index)?.to_owned());
            }
            "--split" => {
                raw.split = Some(option_value(flag, inline, argv, &mut index)?.to_owned());
            }
            "--family" => {
                raw.family = Some(option_value(flag, inline, argv, &mut index)?.to_owned());
            }
            "--alternate" => {
                reject_inline(flag, inline)?;
                raw.alternate = true;
            }
            "--permute" => {
                reject_inline(flag, inline)?;
                raw.permute = true;
            }
            "--allow-remote-endpoint" => {
                reject_inline(flag, inline)?;
                raw.allow_remote_endpoint = true;
            }
            "--per-family" => {
                let value = option_value(flag, inline, argv, &mut index)?;
                raw.per_family = Some(parse_i64_option(flag, value)?);
            }
            "--policies" => {
                raw.policy_list = Some(option_value(flag, inline, argv, &mut index)?.to_owned());
            }
            "--max-calls" => {
                let value = option_value(flag, inline, argv, &mut index)?;
                raw.max_calls = Some(parse_i64_option(flag, value)?);
            }
            "--num-predict" => {
                let value = option_value(flag, inline, argv, &mut index)?;
                raw.num_predict = Some(parse_i64_option(flag, value)?);
            }
            "--out" => {
                raw.out = Some(PathBuf::from(option_value(flag, inline, argv, &mut index)?));
            }
            _ => return Err(format!("unrecognized arguments: {token}")),
        }
        index += 1;
    }
    build_run_args(raw)
}

/// Validate raw `run` options and construct the typed arguments.
fn build_run_args(raw: RawRunArgs) -> std::result::Result<ParsedCommand, String> {
    let mut missing = Vec::new();
    if raw.provider.is_none() {
        missing.push("--provider");
    }
    if raw.model.is_none() {
        missing.push("--model");
    }
    if raw.max_calls.is_none() {
        missing.push("--max-calls");
    }
    if raw.out.is_none() {
        missing.push("--out");
    }
    if !missing.is_empty() {
        return Err(format!(
            "the following arguments are required: {}",
            missing.join(", ")
        ));
    }
    let provider = raw
        .provider
        .ok_or_else(|| "missing --provider".to_owned())?;
    let model = raw.model.ok_or_else(|| "missing --model".to_owned())?;
    let max_calls = raw
        .max_calls
        .ok_or_else(|| "missing --max-calls".to_owned())?;
    let out = raw.out.ok_or_else(|| "missing --out".to_owned())?;
    if !matches!(provider.as_str(), "nous" | "ollama") {
        return Err(format!(
            "argument --provider: invalid choice: '{provider}' (choose from 'nous', 'ollama')"
        ));
    }
    if provider == "nous" && !raw.allow_remote_endpoint {
        return Err(
            "--provider nous requires --allow-remote-endpoint for the remote HTTPS endpoint"
                .to_owned(),
        );
    }
    if !MODEL_CHOICES.contains(&model.as_str()) {
        return Err(format!("argument --model: invalid choice: '{model}'"));
    }
    let split = raw.split.unwrap_or_else(|| "dev".to_owned());
    if !matches!(split.as_str(), "dev" | "test" | "replication") {
        return Err(format!("argument --split: invalid choice: '{split}'"));
    }
    if let Some(family_name) = &raw.family
        && !tasks::FAMILIES.contains(&family_name.as_str())
    {
        return Err(format!(
            "argument --family: invalid choice: '{family_name}'"
        ));
    }
    if raw.alternate && raw.permute {
        return Err("argument --permute: not allowed with argument --alternate".to_owned());
    }
    Ok(ParsedCommand::Run(RunArgs {
        provider,
        model,
        split,
        family: raw.family,
        alternate: raw.alternate,
        permute: raw.permute,
        per_family: raw.per_family.unwrap_or(1),
        policies: raw
            .policy_list
            .unwrap_or_else(|| policies::DEFAULT_POLICY_LIST.to_owned()),
        max_calls,
        num_predict: raw.num_predict,
        out,
    }))
}

/// Parse the `report` subcommand arguments.
fn parse_report(argv: &[String]) -> std::result::Result<ParsedCommand, String> {
    let mut results: Option<PathBuf> = None;
    let mut reference: Option<String> = None;
    let mut index = 0_usize;
    while index < argv.len() {
        let token = argv[index].as_str();
        if token.starts_with("--") {
            let (flag, inline) = split_option(token);
            match flag {
                "--reference" => {
                    reference = Some(option_value(flag, inline, argv, &mut index)?.to_owned());
                }
                _ => return Err(format!("unrecognized arguments: {token}")),
            }
        } else if results.is_none() {
            results = Some(PathBuf::from(token));
        } else {
            return Err(format!("unrecognized arguments: {token}"));
        }
        index += 1;
    }
    let results =
        results.ok_or_else(|| "the following arguments are required: results".to_owned())?;
    let reference = reference.unwrap_or_else(|| "full".to_owned());
    if !policies::POLICY_NAMES.contains(&reference.as_str()) {
        return Err(format!(
            "argument --reference: invalid choice: '{reference}'"
        ));
    }
    Ok(ParsedCommand::Report(ReportArgs { results, reference }))
}

/// Parse the full command line.
fn parse_args(argv: &[String]) -> std::result::Result<ParsedCommand, String> {
    let Some(command) = argv.first() else {
        return Err("the following arguments are required: cmd".to_owned());
    };
    match command.as_str() {
        "freeze" => {
            if argv.len() > 1 {
                return Err(format!(
                    "unrecognized arguments: {}",
                    argv.get(1..).unwrap_or(&[]).join(" ")
                ));
            }
            Ok(ParsedCommand::Freeze)
        }
        "verify" => {
            if argv.len() > 1 {
                return Err(format!(
                    "unrecognized arguments: {}",
                    argv.get(1..).unwrap_or(&[]).join(" ")
                ));
            }
            Ok(ParsedCommand::Verify)
        }
        "run" => parse_run(argv.get(1..).unwrap_or(&[])),
        "report" => parse_report(argv.get(1..).unwrap_or(&[])),
        other => Err(format!("invalid choice: '{other}'")),
    }
}

/// Execute one command line and capture its output and exit code.
pub fn run(argv: &[String]) -> CliOutcome {
    run_with_context(argv, &CliContext::default())
}

/// Execute one command line with optional injected settings.
pub fn run_with_context(argv: &[String], context: &CliContext) -> CliOutcome {
    match parse_args(argv) {
        Ok(ParsedCommand::Freeze) => freeze_at(&tasks::manifest_path()),
        Ok(ParsedCommand::Verify) => command_verify(context),
        Ok(ParsedCommand::Run(run_args)) => command_run(&run_args, context),
        Ok(ParsedCommand::Report(report_args)) => command_report(&report_args),
        Err(message) => usage_fail(&message),
    }
}

/// Print one outcome to the standard streams and return its exit code.
pub fn main(argv: &[String]) -> i32 {
    let outcome = run(argv);
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    let _ = stdout.write_all(outcome.stdout.as_bytes());
    let _ = stderr.write_all(outcome.stderr.as_bytes());
    outcome.code
}

/// Write a fresh file through the atomic no-replace helper.
fn write_fresh_file(path: &Path, content: &str) -> Result<()> {
    crate::util::write_fresh_atomic(path, content.as_bytes())?;
    Ok(())
}

/// Freeze the manifest at an explicit path.
pub fn freeze_at(path: &Path) -> CliOutcome {
    if let Err(error) = ensure_no_symlink_components(path) {
        return fail(&error.to_string(), 2);
    }
    let manifest = match tasks::build_manifest() {
        Ok(manifest) => manifest,
        Err(error) => return fail(&error.to_string(), 2),
    };
    let manifest_value = match serde_json::to_value(&manifest) {
        Ok(value) => value,
        Err(error) => return fail(&error.to_string(), 2),
    };
    if path.exists() {
        let existing_raw = match read_text_bounded(path, MAX_MANIFEST_BYTES) {
            Ok(raw) => raw,
            Err(error) => return fail(&error.to_string(), 2),
        };
        let existing: Value = match serde_json::from_str(&existing_raw) {
            Ok(value) => value,
            Err(error) => return fail(&error.to_string(), 2),
        };
        if existing != manifest_value {
            return fail(
                "refusing: manifest exists and differs; bump GENERATOR_VERSION and review",
                2,
            );
        }
    }
    let serialized = PyJson::from_value(&manifest_value).to_string_indented(true, 1);
    let contents = format!("{serialized}\n");
    if let Err(error) = crate::util::write_atomic(path, contents.as_bytes()) {
        return fail(&error.to_string(), 2);
    }
    let mut outcome = CliOutcome::success();
    outcome.line_out(&format!("frozen {} instances", manifest.instances.len()));
    outcome
}

/// Run the offline manifest and visibility checks.
fn command_verify(context: &CliContext) -> CliOutcome {
    let manifest = match tasks::verify_manifest() {
        Ok(manifest) => manifest,
        Err(error) => return fail(&error.to_string(), 2),
    };
    let registry = context
        .policies
        .clone()
        .unwrap_or_else(PolicyRegistry::default_registry);
    if let Err(error) = visibility::verify_vault_controls(&registry) {
        let mut outcome = CliOutcome::success();
        outcome.code = 2;
        outcome.line_err(&format!("visibility check failed: {error}"));
        return outcome;
    }
    let mut outcome = CliOutcome::success();
    outcome.line_out(&format!(
        "ok: {} instances match {}",
        manifest.instances.len(),
        manifest.generator
    ));
    outcome
}

/// Resolve and validate policy names for a `run` invocation.
fn resolve_run_policies(args: &RunArgs) -> std::result::Result<Vec<String>, CliOutcome> {
    let allowed: &[&str] = if args.provider == "nous" {
        &MODELS
    } else {
        &LOCAL_MODELS
    };
    if !allowed.contains(&args.model.as_str()) {
        return Err(fail(
            &format!(
                "--provider {} requires --model from: {}",
                args.provider,
                allowed.join(", ")
            ),
            2,
        ));
    }
    let policy_list: Vec<String> = args
        .policies
        .split(',')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    if args.permute && policy_list.len() != 3 {
        return Err(fail("--permute requires exactly three policies", 2));
    }
    let unknown: BTreeSet<String> = policy_list
        .iter()
        .filter(|name| !policies::POLICY_NAMES.contains(&name.as_str()))
        .cloned()
        .collect();
    let unique: BTreeSet<&str> = policy_list.iter().map(String::as_str).collect();
    if args.max_calls <= 0 || args.per_family <= 0 || unique.len() != policy_list.len() {
        return Err(fail("use positive counts and unique policies", 2));
    }
    if !unknown.is_empty() || !policy_list.iter().any(|name| name.as_str() == "full") {
        let unknown_list: Vec<String> = unknown.into_iter().collect();
        return Err(fail(
            &format!(
                "policies must include 'full' and be known: {}",
                pytext::python_list_repr(&unknown_list)
            ),
            2,
        ));
    }
    Ok(policy_list)
}

/// Load and family-filter the instances selected for a run.
fn load_run_specs(args: &RunArgs) -> std::result::Result<Vec<Spec>, CliOutcome> {
    let all_specs = tasks::load_split(&args.split, Some(args.per_family))
        .map_err(|error| fail(&error.to_string(), 2))?;
    let specs: Vec<Spec> = all_specs
        .into_iter()
        .filter(|spec| {
            args.family
                .as_deref()
                .is_none_or(|family| spec.family.as_str() == family)
        })
        .collect();
    if specs.is_empty() {
        return Err(fail("no instances for this family and split", 2));
    }
    Ok(specs)
}

/// Compute the worst-case call count with checked arithmetic.
fn worst_case_calls(specs: &[Spec], policy_count: usize) -> Result<i128> {
    let mut total = 0_i128;
    for spec in specs {
        total = total
            .checked_add(i128::from(spec.budget))
            .ok_or_else(|| ContinuationError::runtime("worst-case calls overflow"))?;
    }
    let count = i128::try_from(policy_count)
        .map_err(|_| ContinuationError::runtime("policy count overflow"))?;
    total
        .checked_mul(count)
        .ok_or_else(|| ContinuationError::runtime("worst-case calls overflow"))
}

/// Run visibility checks for any vault instance in the selected grid.
fn check_run_visibility(
    specs: &[Spec],
    policy_list: &[String],
    context: &CliContext,
    outcome: &mut CliOutcome,
) -> bool {
    if !specs.iter().any(|spec| spec.family.as_str() == "vault") {
        return true;
    }
    let registry = context
        .policies
        .clone()
        .unwrap_or_else(PolicyRegistry::default_registry);
    let selected = match registry.select_names(policy_list) {
        Ok(selected) => selected,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&format!("visibility check failed: {error}"));
            return false;
        }
    };
    if let Err(error) = visibility::verify_vault_controls(&selected) {
        outcome.code = 2;
        outcome.line_err(&format!("visibility check failed: {error}"));
        return false;
    }
    true
}

/// Refuse a run path when any existing component is a symbolic link.
fn reject_symlink_path(path: &Path, outcome: &mut CliOutcome) -> bool {
    match ensure_no_symlink_components(path) {
        Ok(()) => true,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            false
        }
    }
}

/// Prepare output, report, and plan paths with fresh-path checks.
fn prepare_run_paths(out: &Path, outcome: &mut CliOutcome) -> Option<(PathBuf, PathBuf)> {
    if !reject_symlink_path(out, outcome) {
        return None;
    }
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        if !reject_symlink_path(parent, outcome) {
            return None;
        }
        if let Err(error) = fs::create_dir_all(parent) {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            return None;
        }
    }
    let report_path = with_suffix(out, ".report.json");
    let plan_path = with_suffix(out, ".plan.json");
    if !reject_symlink_path(&report_path, outcome) || !reject_symlink_path(&plan_path, outcome) {
        return None;
    }
    if out == report_path.as_path()
        || out == plan_path.as_path()
        || report_path.exists()
        || out.exists()
        || plan_path.exists()
    {
        outcome.code = 2;
        outcome.line_err("choose a fresh output path");
        return None;
    }
    Some((report_path, plan_path))
}

/// Mirror `Path.with_suffix` for the fixed document suffixes used here.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return path.to_path_buf();
    };
    let stem = match file_name.rfind('.') {
        Some(index) if index > 0 => file_name.get(..index).unwrap_or(file_name),
        _ => file_name,
    };
    let mut new_name = String::with_capacity(stem.len() + suffix.len());
    new_name.push_str(stem);
    new_name.push_str(suffix);
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(new_name),
        _ => PathBuf::from(new_name),
    }
}

/// Check the adjacent receipt path is fresh.
fn check_receipt_path(out: &Path, receipts: &Path, outcome: &mut CliOutcome) -> bool {
    if receipts == out || receipts.exists() {
        outcome.code = 2;
        outcome.line_err("choose a fresh receipt path");
        return false;
    }
    true
}

/// Construct the route client for a run.
fn build_run_model(
    args: &RunArgs,
    remote: bool,
    limit: u32,
    receipts_path: &Path,
    context: &CliContext,
    outcome: &mut CliOutcome,
) -> Option<Box<dyn Model>> {
    if remote {
        let client = match prepare_nous(&args.model, limit, receipts_path, context) {
            Ok(client) => client.with_action_protocol(),
            Err(error) => {
                outcome.code = 2;
                outcome.line_err(&error.to_string());
                return None;
            }
        };
        if let Err(error) = write_fresh_file(receipts_path, "") {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            return None;
        }
        let boxed: Box<dyn Model> = Box::new(client);
        return Some(boxed);
    }
    let built = if let Some(transport) = context.ollama_transport.clone() {
        OllamaLocal::with_options_and_transport(
            &args.model,
            runner::LOCAL_OLLAMA,
            runner::DEFAULT_TIMEOUT_SECONDS,
            limit,
            transport,
        )
    } else {
        OllamaLocal::with_options(
            &args.model,
            runner::LOCAL_OLLAMA,
            runner::DEFAULT_TIMEOUT_SECONDS,
            limit,
        )
    };
    match built {
        Ok(client) => {
            let boxed: Box<dyn Model> = Box::new(client);
            Some(boxed)
        }
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            None
        }
    }
}

/// Resolve a Nous client using injected environment and transport settings.
///
/// The remote Nous endpoint requires HTTPS. Without an injected transport the
/// constructors validate the route and credential and then return an explicit
/// error because the built-in loopback transport is reserved for Ollama.
fn prepare_nous(model: &str, limit: u32, receipts: &Path, context: &CliContext) -> Result<Nous> {
    match (&context.environ, &context.nous_transport) {
        (Some(environ), Some(transport)) => {
            let key = environ.get(NOUS_API_KEY_ENV).map_or("", String::as_str);
            Nous::with_transport(
                model,
                limit,
                receipts.to_path_buf(),
                key,
                Arc::clone(transport),
            )
        }
        (Some(environ), None) => {
            let key = environ.get(NOUS_API_KEY_ENV).map_or("", String::as_str);
            Nous::with_key(model, limit, receipts.to_path_buf(), key)
        }
        (None, Some(transport)) => Nous::from_env_with_transport(
            model,
            limit,
            receipts.to_path_buf(),
            Arc::clone(transport),
        ),
        (None, None) => Nous::new(model, limit, receipts.to_path_buf()),
    }
}

/// Build and write the plan document before acquisition.
fn write_run_plan(
    plan_path: &Path,
    args: &RunArgs,
    remote: bool,
    policy_list: &[String],
    model_name: &str,
    model_limit: Option<u32>,
) -> Result<()> {
    let mut fields: Vec<(String, PyJson)> = vec![
        ("split".to_owned(), PyJson::Str(args.split.clone())),
        (
            "per_family".to_owned(),
            PyJson::Int(i128::from(args.per_family)),
        ),
        (
            "policies".to_owned(),
            PyJson::Array(
                policy_list
                    .iter()
                    .map(|name| PyJson::Str(name.clone()))
                    .collect(),
            ),
        ),
        ("model".to_owned(), PyJson::Str(model_name.to_owned())),
        (
            "family".to_owned(),
            args.family
                .as_ref()
                .map_or(PyJson::Null, |family| PyJson::Str(family.clone())),
        ),
        ("alternate".to_owned(), PyJson::Bool(args.alternate)),
        (
            "num_predict".to_owned(),
            model_limit.map_or(PyJson::Null, |limit| PyJson::Int(i128::from(limit))),
        ),
    ];
    if args.permute {
        fields.push(("permute".to_owned(), PyJson::Bool(true)));
    }
    fields.push(("provider".to_owned(), PyJson::Str(args.provider.clone())));
    if remote {
        fields.push((
            "action_protocol".to_owned(),
            PyJson::Str(PROTOCOL.to_owned()),
        ));
        fields.push((
            "receipt_binding".to_owned(),
            PyJson::Str("sha256-v1".to_owned()),
        ));
    }
    write_fresh_file(plan_path, &PyJson::Object(fields).to_string_unsorted())
}

/// Read JSONL records from a bounded file without skipping blank lines.
fn read_records(path: &Path) -> Result<Vec<Value>> {
    let raw = read_text_bounded(path, MAX_RECORD_BYTES)?;
    let mut rows = Vec::new();
    for line in pytext::split_lines(&raw) {
        rows.push(runner::load_record(line)?);
    }
    Ok(rows)
}

/// Execute the grid and verify recorded rows before report assembly.
fn execute_run_grid(
    args: &RunArgs,
    policy_list: &[String],
    specs: &[Spec],
    budget: &CallBudget,
    model: &dyn Model,
    receipts_path: &Path,
    outcome: &mut CliOutcome,
) -> Option<(stats::PairedReport, Option<nous::MeterSummary>)> {
    let remote = args.provider == "nous";
    let model_name = model.name().to_owned();
    let model_limit = model.num_predict();
    if let Err(error) = runner::run_grid(
        specs,
        policy_list,
        model,
        budget,
        Some(&args.out),
        args.alternate,
        args.permute,
    ) {
        outcome.code = 2;
        outcome.line_err(&error.to_string());
        return None;
    }
    let rows = match read_records(&args.out) {
        Ok(rows) => rows,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            return None;
        }
    };
    let verify_plan = VerifyPlan {
        split: args.split.clone(),
        per_family: args.per_family,
        policies: policy_list.to_vec(),
        model: model_name,
        family: args.family.clone(),
        alternate: args.alternate,
        num_predict: model_limit,
        permute: args.permute,
    };
    let rows = match runner::verify_episodes(&rows, &verify_plan) {
        Ok(rows) => rows,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            return None;
        }
    };
    let report = match stats::paired_report(&rows, "full") {
        Ok(report) => report,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            return None;
        }
    };
    let mut meter: Option<nous::MeterSummary> = None;
    if remote {
        match nous::verify_meter(&rows, receipts_path) {
            Ok(summary) => {
                let Some(format_pass_calls) = summary.format_pass_calls else {
                    outcome.code = 2;
                    outcome.line_err("missing action evidence");
                    return None;
                };
                if !summary.bound {
                    outcome.code = 2;
                    outcome.line_err("missing ordered receipt binding");
                    return None;
                }
                if !summary.cost.is_finite() {
                    outcome.code = 2;
                    outcome.line_err("Nous reported cost must be finite");
                    return None;
                }
                outcome.line_out(&format!(
                    "Strict ACTION calls: {format_pass_calls} / {}",
                    summary.requests
                ));
                outcome.line_out(&format!(
                    "Nous reported cost: {}",
                    python_float_repr(summary.cost)
                ));
                meter = Some(summary);
            }
            Err(error) => {
                outcome.code = 2;
                outcome.line_err(&error.to_string());
                return None;
            }
        }
    }
    Some((report, meter))
}

/// Write the report document and console summary for a finished grid.
fn write_run_report(
    args: &RunArgs,
    policy_list: &[String],
    spec_count: usize,
    budget: &CallBudget,
    report: &stats::PairedReport,
    meter: Option<&nous::MeterSummary>,
    outcome: &mut CliOutcome,
) -> bool {
    let report_path = with_suffix(&args.out, ".report.json");
    let mut report_fields = stats::report_fields(report);
    if let Some(summary) = meter {
        if !summary.cost.is_finite() {
            outcome.code = 2;
            outcome.line_err("Nous reported cost must be finite");
            return false;
        }
        report_fields.push((
            "nous".to_owned(),
            PyJson::Object(vec![
                (
                    "format_pass_calls".to_owned(),
                    summary.format_pass_calls.map_or(PyJson::Null, |passes| {
                        PyJson::Int(i128::try_from(passes).unwrap_or(i128::MAX))
                    }),
                ),
                ("cost".to_owned(), PyJson::Float(summary.cost)),
                (
                    "requests".to_owned(),
                    PyJson::Int(i128::try_from(summary.requests).unwrap_or(i128::MAX)),
                ),
                ("bound".to_owned(), PyJson::Bool(summary.bound)),
            ]),
        ));
    }
    report_fields.push(("model".to_owned(), PyJson::Str(args.model.clone())));
    report_fields.push(("split".to_owned(), PyJson::Str(args.split.clone())));
    report_fields.push((
        "calls_used".to_owned(),
        PyJson::Int(i128::from(budget.used())),
    ));
    report_fields.push((
        "call_cap".to_owned(),
        PyJson::Int(i128::from(args.max_calls)),
    ));
    report_fields.push((
        "instances".to_owned(),
        PyJson::Int(i128::try_from(spec_count).unwrap_or(i128::MAX)),
    ));
    report_fields.push((
        "policies".to_owned(),
        PyJson::Array(
            policy_list
                .iter()
                .map(|name| PyJson::Str(name.clone()))
                .collect(),
        ),
    ));
    let report_text = PyJson::Object(report_fields).to_string_indented(false, 1);
    if let Err(error) = write_fresh_file(&report_path, &report_text) {
        outcome.code = 2;
        outcome.line_err(&error.to_string());
        return false;
    }
    outcome.stdout.push_str(&stats::markdown(report));
    outcome.stdout.push('\n');
    outcome.line_out(&format!("calls used: {}/{}", budget.used(), args.max_calls));
    true
}

/// Refuse symlinked output and sibling document paths before a run starts.
fn check_run_output_paths(out: &Path) -> Result<()> {
    ensure_no_symlink_components(out)?;
    for suffix in [".report.json", ".plan.json", ".receipts.jsonl"] {
        ensure_no_symlink_components(&with_suffix(out, suffix))?;
    }
    Ok(())
}

/// Execute a `run` invocation.
fn command_run(args: &RunArgs, context: &CliContext) -> CliOutcome {
    if let Err(error) = check_run_output_paths(&args.out) {
        return fail(&error.to_string(), 2);
    }
    let policy_list = match resolve_run_policies(args) {
        Ok(policy_list) => policy_list,
        Err(outcome) => return outcome,
    };
    let specs = match load_run_specs(args) {
        Ok(specs) => specs,
        Err(outcome) => return outcome,
    };
    let budget = CallBudget::new(args.max_calls);
    let worst = match worst_case_calls(&specs, policy_list.len()) {
        Ok(worst) => worst,
        Err(error) => return fail(&error.to_string(), 2),
    };
    let mut outcome = CliOutcome::success();
    outcome.line_out(&format!(
        "{} instances x {} policies; worst-case calls {}; cap {}",
        specs.len(),
        policy_list.len(),
        worst,
        args.max_calls
    ));
    if i128::from(args.max_calls) < worst {
        outcome.code = 5;
        outcome.line_err("reduce --per-family or fund the entire grid");
        return outcome;
    }
    if !check_run_visibility(&specs, &policy_list, context, &mut outcome) {
        return outcome;
    }
    let Some((_, plan_path)) = prepare_run_paths(&args.out, &mut outcome) else {
        return outcome;
    };
    let remote = args.provider == "nous";
    let limit = args
        .num_predict
        .unwrap_or(if remote { 1536 } else { i64::from(NUM_PREDICT) });
    let receipts_path = with_suffix(&args.out, ".receipts.jsonl");
    if !reject_symlink_path(&receipts_path, &mut outcome)
        || !check_receipt_path(&args.out, &receipts_path, &mut outcome)
    {
        return outcome;
    }
    let limit_u32 = match runner::validate_num_predict(&Value::from(limit)) {
        Ok(value) => value,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&error.to_string());
            return outcome;
        }
    };
    let Some(model) = build_run_model(
        args,
        remote,
        limit_u32,
        &receipts_path,
        context,
        &mut outcome,
    ) else {
        return outcome;
    };
    let model_name = model.name().to_owned();
    let model_limit = model.num_predict();
    if let Err(error) = write_run_plan(
        &plan_path,
        args,
        remote,
        &policy_list,
        &model_name,
        model_limit,
    ) {
        outcome.code = 2;
        outcome.line_err(&error.to_string());
        return outcome;
    }
    if let Err(error) = write_fresh_file(&args.out, "") {
        outcome.code = 2;
        outcome.line_err(&error.to_string());
        return outcome;
    }
    let Some((report, meter)) = execute_run_grid(
        args,
        &policy_list,
        &specs,
        &budget,
        model.as_ref(),
        &receipts_path,
        &mut outcome,
    ) else {
        return outcome;
    };
    write_run_report(
        args,
        &policy_list,
        specs.len(),
        &budget,
        &report,
        meter.as_ref(),
        &mut outcome,
    );
    outcome
}

/// Verify plan, rows, and receipts for a `report` invocation.
fn verify_report_inputs(args: &ReportArgs, outcome: &mut CliOutcome) -> Result<(Vec<Value>, bool)> {
    ensure_no_symlink_components(&args.results)?;
    let plan_path = with_suffix(&args.results, ".plan.json");
    ensure_no_symlink_components(&plan_path)?;
    ensure_no_symlink_components(&with_suffix(&args.results, ".receipts.jsonl"))?;
    let raw = read_text_bounded(&plan_path, MAX_MANIFEST_BYTES)?;
    let mut plan = runner::load_record(&raw)?;
    let object = plan
        .as_object_mut()
        .ok_or_else(|| ContinuationError::value("expected a continuation plan"))?;
    let model_value = object
        .get("model")
        .cloned()
        .ok_or_else(|| ContinuationError::value("missing plan model"))?;
    let model_text = model_value.as_str();
    let remote = model_text.is_some_and(|name| MODELS.contains(&name));
    let expected = if remote {
        "nous"
    } else if model_text.is_some_and(|name| LOCAL_MODELS.contains(&name)) {
        "ollama"
    } else {
        "reference"
    };
    if expected == "reference" && model_text != Some("reference") {
        return Err(ContinuationError::value("unrecognized continuation model"));
    }
    if let Some(provider) = object.remove("provider")
        && provider.as_str() != Some(expected)
    {
        return Err(ContinuationError::value("plan provider and model disagree"));
    }
    let receipts_path = with_suffix(&args.results, ".receipts.jsonl");
    if !remote && receipts_path.exists() {
        return Err(ContinuationError::value(
            "unexpected Nous receipts for non-Nous replay",
        ));
    }
    if let Some(protocol) = object.get("action_protocol")
        && (!remote || protocol.as_str() != Some(PROTOCOL))
    {
        return Err(ContinuationError::value("unknown action protocol"));
    }
    let protocol = object.remove("action_protocol");
    let tagged = object.contains_key("receipt_binding");
    if tagged {
        let binding = object.remove("receipt_binding");
        if !remote || binding.as_ref().and_then(Value::as_str) != Some("sha256-v1") {
            return Err(ContinuationError::value(
                "unknown continuation receipt binding",
            ));
        }
    }
    let raw_rows = read_text_bounded(&args.results, MAX_RECORD_BYTES)?;
    let mut episodes = Vec::new();
    for line in pytext::split_lines(&raw_rows) {
        if !pytext::strip(line).is_empty() {
            episodes.push(runner::load_record(line)?);
        }
    }
    let episodes = runner::verify_episodes_value(&episodes, &Value::Object((*object).clone()))?;
    if remote {
        let meter = nous::verify_meter(&episodes, &receipts_path)?;
        if protocol.is_none() != meter.format_pass_calls.is_none() {
            return Err(ContinuationError::value(
                "action protocol disagrees with receipts",
            ));
        }
        if !meter.cost.is_finite() {
            return Err(ContinuationError::runtime(
                "Nous reported cost must be finite",
            ));
        }
        if tagged != meter.bound {
            return Err(ContinuationError::value(
                "receipt binding differs from plan",
            ));
        }
        if !tagged {
            outcome.line_err("legacy unbound receipts: request order not verified");
        }
        match (protocol.is_some(), meter.format_pass_calls) {
            (false, None) => outcome.line_out("Strict ACTION calls: unknown"),
            (true, Some(passes)) => outcome.line_out(&format!(
                "Strict ACTION calls: {passes} / {}",
                meter.requests
            )),
            _ => {
                return Err(ContinuationError::value(
                    "action protocol disagrees with receipts",
                ));
            }
        }
        outcome.line_out(&format!(
            "Nous reported cost: {}",
            python_float_repr(meter.cost)
        ));
    }
    let has_reference = object
        .get("policies")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.as_str() == Some(args.reference.as_str()))
        });
    Ok((episodes, has_reference))
}

/// Execute a `report` invocation over recorded results.
fn command_report(args: &ReportArgs) -> CliOutcome {
    let mut outcome = CliOutcome::success();
    let (episodes, has_reference) = match verify_report_inputs(args, &mut outcome) {
        Ok(result) => result,
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&format!("cannot verify results: {error}"));
            return outcome;
        }
    };
    if !has_reference {
        outcome.code = 2;
        outcome.line_err("reference was not run");
        return outcome;
    }
    match stats::paired_report(&episodes, &args.reference) {
        Ok(report) => {
            outcome.stdout.push_str(&stats::markdown(&report));
            outcome.stdout.push('\n');
            outcome
        }
        Err(error) => {
            outcome.code = 2;
            outcome.line_err(&format!("cannot verify results: {error}"));
            outcome
        }
    }
}
