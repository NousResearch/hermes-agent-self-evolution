//! Deterministic command-line surface with injectable file transport.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::{Map, Number, Value, json};

use crate::economics::{
    CacheSensitivityInput, GenerationBudgetInput, Objective, cache_sensitivity, generation_budget,
};
use crate::error::{Result, VerificationError};
use crate::harness::{self, sha256};
use crate::json::{
    dumps_default, dumps_pretty, parse_decimal, parse_unique, strict_i64, strict_u64,
};
use crate::unicode::is_python_whitespace;
use crate::util::{MAX_DOCUMENT_BYTES, read_bounded, write_bytes};

/// File transport used by the command-line runner.
pub trait CliTransport {
    /// Read a bounded UTF-8 document.
    fn read(&self, path: &str) -> Result<String>;
    /// Read bounded bytes, defaulting to UTF-8 text.
    fn read_bytes(&self, path: &str) -> Result<Vec<u8>> {
        Ok(self.read(path)?.into_bytes())
    }
    /// Write UTF-8 output, optionally refusing to replace an existing file.
    fn write(&self, path: &str, text: &str, exclusive: bool) -> Result<()>;
}

/// Filesystem-backed transport with bounded reads and private outputs.
#[derive(Clone, Copy, Debug, Default)]
pub struct FsTransport;

impl CliTransport for FsTransport {
    fn read(&self, path: &str) -> Result<String> {
        crate::util::read_text(Path::new(path), MAX_DOCUMENT_BYTES)
    }

    fn read_bytes(&self, path: &str) -> Result<Vec<u8>> {
        read_bounded(Path::new(path), MAX_DOCUMENT_BYTES)
    }

    fn write(&self, path: &str, text: &str, exclusive: bool) -> Result<()> {
        write_bytes(Path::new(path), text.as_bytes(), exclusive)
    }
}

/// Captured result of one command invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliOutcome {
    /// Process exit code: 0 accepted, 1 policy reject, 2 integrity failure.
    pub exit_code: i32,
    /// Standard output text.
    pub stdout: String,
    /// Standard error text.
    pub stderr: String,
}

struct Args {
    positionals: Vec<String>,
    options: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}

fn parse_args(tokens: &[String], value_options: &[&str], flag_options: &[&str]) -> Result<Args> {
    let mut args = Args {
        positionals: Vec::new(),
        options: BTreeMap::new(),
        flags: BTreeSet::new(),
    };
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = &tokens[index];
        if let Some(rest) = token.strip_prefix("--") {
            let (name, inline) = match rest.split_once('=') {
                Some((name, value)) => (format!("--{name}"), Some(value.to_owned())),
                None => (token.clone(), None),
            };
            if flag_options.contains(&name.as_str()) {
                if inline.is_some() {
                    return Err(VerificationError::Value(format!(
                        "unexpected value for option {name}"
                    )));
                }
                args.flags.insert(name);
                index += 1;
            } else if value_options.contains(&name.as_str()) {
                let value = if let Some(value) = inline {
                    index += 1;
                    value
                } else {
                    let Some(value) = tokens.get(index + 1) else {
                        return Err(VerificationError::Value(format!(
                            "expected a value for {name}"
                        )));
                    };
                    index += 2;
                    value.clone()
                };
                if args.options.insert(name.clone(), value).is_some() {
                    return Err(VerificationError::Value(format!("repeated option {name}")));
                }
            } else {
                return Err(VerificationError::Value(format!(
                    "unrecognized option: {token}"
                )));
            }
        } else {
            args.positionals.push(token.clone());
            index += 1;
        }
    }
    Ok(args)
}

fn required<'a>(args: &'a Args, name: &str) -> Result<&'a str> {
    args.options
        .get(name)
        .map(String::as_str)
        .ok_or_else(|| VerificationError::Value(format!("missing required option {name}")))
}

fn positional(args: &Args, index: usize, expected: usize) -> Result<&str> {
    if args.positionals.len() != expected {
        return Err(VerificationError::Value(format!(
            "expected {expected} positional arguments"
        )));
    }
    args.positionals
        .get(index)
        .map(String::as_str)
        .ok_or_else(|| VerificationError::Value("missing positional argument".to_owned()))
}

fn exit_flag(flag: bool) -> i32 {
    i32::from(flag)
}

pub(crate) fn digests_equal(actual: &str, expected: &str) -> bool {
    let actual = <&[u8; 64]>::try_from(actual.as_bytes());
    let expected = <&[u8; 64]>::try_from(expected.as_bytes());
    let (Ok(actual), Ok(expected)) = (actual, expected) else {
        return false;
    };
    actual
        .iter()
        .zip(expected)
        .fold(0_u8, |difference, (left, right)| {
            difference | (*left ^ *right)
        })
        == 0
}

fn parse_int_arg(text: &str, message: &str) -> Result<i64> {
    text.parse::<i64>()
        .map_err(|_| VerificationError::Value(message.to_owned()))
}

fn parse_float_arg(text: &str, message: &str) -> Result<f64> {
    text.parse::<f64>()
        .map_err(|_| VerificationError::Value(message.to_owned()))
}

fn read_doc(transport: &dyn CliTransport, path: &str, decimal: bool) -> Result<Value> {
    let text = transport.read(path)?;
    if decimal {
        parse_decimal(&text)
    } else {
        parse_unique(&text)
    }
}

fn read_bytes_doc(transport: &dyn CliTransport, path: &str, decimal: bool) -> Result<Value> {
    let bytes = transport.read_bytes(path)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    if decimal {
        parse_decimal(text)
    } else {
        parse_unique(text)
    }
}

fn doc_object<'a>(value: &'a Value, message: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| VerificationError::Value(message.to_owned()))
}

fn require_fields(object: &Map<String, Value>, fields: &[&str], message: &str) -> Result<()> {
    if object.len() != fields.len() || !fields.iter().all(|field| object.contains_key(*field)) {
        return Err(VerificationError::Value(message.to_owned()));
    }
    Ok(())
}

fn allow_fields(
    object: &Map<String, Value>,
    required_fields: &[&str],
    optional_fields: &[&str],
) -> Result<()> {
    if !required_fields
        .iter()
        .all(|field| object.contains_key(*field))
        || object.keys().any(|key| {
            !required_fields.contains(&key.as_str()) && !optional_fields.contains(&key.as_str())
        })
    {
        return Err(VerificationError::Value(
            "unexpected or missing panel fields".to_owned(),
        ));
    }
    Ok(())
}

fn string_field(object: &Map<String, Value>, field: &str, message: &str) -> Result<String> {
    object
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| VerificationError::Value(message.to_owned()))
}

fn value_field(object: &Map<String, Value>, field: &str) -> Result<Value> {
    object
        .get(field)
        .cloned()
        .ok_or_else(|| VerificationError::Value(format!("missing panel field {field}")))
}

fn pretty_line(value: &Value) -> Result<String> {
    Ok(format!("{}\n", dumps_default(value)?))
}

fn write_value(
    transport: &dyn CliTransport,
    path: &str,
    value: &Value,
    exclusive: bool,
) -> Result<()> {
    let text = dumps_pretty(value)?;
    transport.write(path, &text, exclusive)
}

fn load_papers_bytes(data: &[u8]) -> Result<Vec<crate::arxiv::Paper>> {
    let mut index = 0_usize;
    while index < data.len() && data[index].is_ascii_whitespace() {
        index += 1;
    }
    if data[index..].starts_with(b"<") {
        return crate::arxiv::parse_atom(data);
    }
    let text = std::str::from_utf8(data)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    let value = parse_unique(text)?;
    crate::arxiv::validate_papers_value(&value)
}

fn verdict_summary(verdict: &Value) -> Result<Value> {
    let object = verdict
        .as_object()
        .ok_or_else(|| VerificationError::Integrity("verdict is not an object".to_owned()))?;
    let fields = [
        "decision",
        "reasons",
        "control_mean",
        "candidate_mean",
        "delta",
        "p_value",
        "improved_papers",
        "regressed_papers",
        "regressed_primary_tasks",
        "preserve_primary",
        "verdict_sha256",
    ];
    let mut summary = Map::new();
    for field in fields {
        let value = object
            .get(field)
            .cloned()
            .ok_or_else(|| VerificationError::Integrity("malformed verdict summary".to_owned()))?;
        summary.insert(field.to_owned(), value);
    }
    Ok(Value::Object(summary))
}

type EvalParts = (Value, Value, Value, Vec<u8>, Vec<u8>, Value, Value);

fn eval_parts(transport: &dyn CliTransport, args: &Args) -> Result<EvalParts> {
    let manifest = read_doc(transport, required(args, "--manifest")?, false)?;
    let sealed = read_doc(transport, required(args, "--sealed")?, false)?;
    let frozen = read_doc(transport, required(args, "--freeze")?, false)?;
    let control = transport.read_bytes(required(args, "--control")?)?;
    let candidate = transport.read_bytes(required(args, "--candidate")?)?;
    let control_responses = read_doc(transport, required(args, "--control-responses")?, false)?;
    let candidate_responses = read_doc(transport, required(args, "--candidate-responses")?, false)?;
    Ok((
        manifest,
        sealed,
        frozen,
        control,
        candidate,
        control_responses,
        candidate_responses,
    ))
}

fn run_facts(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let atom = positional(args, 0, 1)?;
    let out = required(args, "--out")?;
    let papers = load_papers_bytes(&transport.read_bytes(atom)?)?;
    let value = Value::Array(crate::arxiv::papers_json(&papers));
    write_value(transport, out, &value, false)?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: String::new(),
        stderr: String::new(),
    })
}

fn run_seal(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let facts_path = positional(args, 0, 1)?;
    let manifest_path = required(args, "--manifest")?;
    let sealed_path = required(args, "--sealed")?;
    let seed = parse_int_arg(required(args, "--seed")?, "invalid seed")?;
    let hidden_fraction = match args.options.get("--hidden-fraction") {
        Some(value) => parse_float_arg(value, "invalid hidden fraction")?,
        None => 1.0 / 3.0,
    };
    let preserve_primary = args.flags.contains("--preserve-primary");
    let papers = load_papers_bytes(&transport.read_bytes(facts_path)?)?;
    let (manifest, sealed) = harness::seal(&papers, seed, hidden_fraction, None, preserve_primary)?;
    let sealed_parent = crate::util::resolve_path(Path::new(sealed_path))?
        .parent()
        .map(Path::to_path_buf);
    let manifest_parent = crate::util::resolve_path(Path::new(manifest_path))?
        .parent()
        .map(Path::to_path_buf);
    if sealed_parent == manifest_parent {
        return Err(VerificationError::Integrity(
            "store the sealed file apart from the manifest".to_owned(),
        ));
    }
    write_value(transport, sealed_path, &sealed, true)?;
    write_value(transport, manifest_path, &manifest, true)?;
    let train = manifest
        .get("train")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let val = manifest
        .get("val")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let hidden = manifest.get("hidden").cloned().unwrap_or(Value::Null);
    let summary = json!({"train": train, "val": val, "hidden": hidden});
    Ok(CliOutcome {
        exit_code: 0,
        stdout: pretty_line(&summary)?,
        stderr: String::new(),
    })
}

fn run_questions(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let manifest = read_doc(transport, required(args, "--manifest")?, false)?;
    let freeze_doc = read_doc(transport, required(args, "--freeze")?, false)?;
    let control = transport.read_bytes(required(args, "--control")?)?;
    let candidate = transport.read_bytes(required(args, "--candidate")?)?;
    if freeze_doc != harness::freeze(&manifest, &control, &candidate)? {
        return Err(VerificationError::Integrity(
            "freeze record mismatch".to_owned(),
        ));
    }
    let sealed = read_doc(transport, required(args, "--sealed")?, false)?;
    let questions = harness::hidden_questions(&manifest, &sealed)?;
    write_value(
        transport,
        required(args, "--out")?,
        &Value::Array(questions),
        true,
    )?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: String::new(),
        stderr: String::new(),
    })
}

fn run_freeze(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let manifest = read_doc(transport, required(args, "--manifest")?, false)?;
    let control = transport.read_bytes(required(args, "--control")?)?;
    let candidate = transport.read_bytes(required(args, "--candidate")?)?;
    let frozen = harness::freeze(&manifest, &control, &candidate)?;
    write_value(transport, required(args, "--out")?, &frozen, true)?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: String::new(),
        stderr: String::new(),
    })
}

fn run_evaluate(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let (manifest, sealed, frozen, control, candidate, left, right) = eval_parts(transport, args)?;
    let verdict = harness::evaluate(
        &manifest, &sealed, &frozen, &control, &candidate, &left, &right,
    )?;
    write_value(transport, required(args, "--out")?, &verdict, false)?;
    let summary = verdict_summary(&verdict)?;
    let code = exit_flag(verdict.get("decision").and_then(Value::as_str) != Some("accept"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&summary)?,
        stderr: String::new(),
    })
}

fn run_replay(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let recorded = read_doc(transport, required(args, "--verdict")?, false)?;
    let (manifest, sealed, frozen, control, candidate, left, right) = eval_parts(transport, args)?;
    let verdict = harness::replay(
        &recorded, &manifest, &sealed, &frozen, &control, &candidate, &left, &right,
    )?;
    let summary = verdict_summary(&verdict)?;
    let code = exit_flag(verdict.get("decision").and_then(Value::as_str) != Some("accept"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&summary)?,
        stderr: String::new(),
    })
}

fn run_pytest_freshness(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let report = read_doc(transport, positional(args, 0, 2)?, false)?;
    let collection = read_doc(transport, positional(args, 1, 2)?, false)?;
    let result = crate::pytest_freshness::check(&report, &collection)?;
    let hold = result.get("decision").and_then(Value::as_str) == Some("hold");
    Ok(CliOutcome {
        exit_code: exit_flag(hold),
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_scope_evidence(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(object, &["source_sha256", "required", "runs"], &["skips"])?;
    let source = string_field(object, "source_sha256", "expected a source digest")?;
    let required = value_field(object, "required")?;
    let runs = value_field(object, "runs")?;
    let skips = match object.get("skips") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(VerificationError::Value(
                "expected a boolean skips flag".to_owned(),
            ));
        }
    };
    let result = crate::scope_evidence::check(&source, &required, &runs, skips)?;
    let code = exit_flag(result.get("decision").and_then(Value::as_str) != Some("scope_only"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_repair_outcome(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(
        object,
        &["baseline", "candidate", "required", "targets"],
        &["require_observed"],
    )?;
    let baseline = value_field(object, "baseline")?;
    let candidate = value_field(object, "candidate")?;
    let required = value_field(object, "required")?;
    let targets = value_field(object, "targets")?;
    let require_observed = object.get("require_observed");
    let mut result = crate::repair_outcome::compare_observed(
        &required,
        &targets,
        &baseline,
        &candidate,
        require_observed,
    )?;
    if let Some(contract_path) = args.options.get("--resource-contract") {
        let contract = read_doc(transport, contract_path, false)?;
        let contract_object = doc_object(&contract, "expected a resource contract")?;
        require_fields(
            contract_object,
            &["cases", "cpu_percent", "rss_percent"],
            "expected cases, cpu_percent and rss_percent",
        )?;
        let cases = value_field(contract_object, "cases")?;
        let cpu = contract_object
            .get("cpu_percent")
            .and_then(strict_i64)
            .ok_or_else(|| {
                VerificationError::Value(
                    "expected a positive integer resource measurement or limit".to_owned(),
                )
            })?;
        let rss = contract_object
            .get("rss_percent")
            .and_then(strict_i64)
            .ok_or_else(|| {
                VerificationError::Value(
                    "expected a positive integer resource measurement or limit".to_owned(),
                )
            })?;
        let checks = crate::repair_resources::screen(&baseline, &candidate, &cases, cpu, rss)?;
        let pass = checks.get("correct").and_then(Value::as_bool) == Some(true)
            && checks.get("cpu_ok").and_then(Value::as_bool) == Some(true)
            && checks.get("rss_ok").and_then(Value::as_bool) == Some(true);
        if let Some(map) = result.as_object_mut() {
            map.insert("resources".to_owned(), checks);
            if !pass {
                map.insert("decision".to_owned(), Value::String("hold".to_owned()));
            }
        }
    } else {
        for key in ["baseline", "candidate"] {
            if object
                .get(key)
                .is_some_and(|value| value.get("resources").is_some())
            {
                return Err(VerificationError::Value(
                    "resource evidence requires --resource-contract".to_owned(),
                ));
            }
        }
    }
    let code = exit_flag(result.get("decision").and_then(Value::as_str) != Some("repair_only"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_fault_panel(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let manifest = read_doc(transport, positional(args, 0, 2)?, false)?;
    let panel = read_doc(transport, positional(args, 1, 2)?, false)?;
    let manifest_object = doc_object(&manifest, "invalid frozen manifest")?;
    require_fields(
        manifest_object,
        &["required", "reference_sha256", "runtime", "faults"],
        "invalid frozen manifest",
    )?;
    let panel_object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        panel_object,
        &["reference", "runs"],
        "expected reference and runs",
    )?;
    let required = value_field(manifest_object, "required")?;
    let reference_sha = string_field(
        manifest_object,
        "reference_sha256",
        "invalid frozen manifest",
    )?;
    let runtime = value_field(manifest_object, "runtime")?;
    let faults = value_field(manifest_object, "faults")?;
    let reference = value_field(panel_object, "reference")?;
    let runs = value_field(panel_object, "runs")?;
    let result = crate::repair_outcome::fault_panel(
        &required,
        &reference_sha,
        &runtime,
        &faults,
        &reference,
        &runs,
    )?;
    let code = exit_flag(result.get("decision").and_then(Value::as_str) == Some("hold"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_select_order(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &["control", "candidates"],
        "expected control and candidates",
    )?;
    let result = crate::order_selection::select(
        &value_field(object, "control")?,
        &value_field(object, "candidates")?,
    )?;
    let code = exit_flag(result.get("selected").is_none_or(Value::is_null));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_order_payback(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let sweeps = parse_int_arg(required(args, "--sweeps")?, "invalid sweep count")?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &[
            "control",
            "candidates",
            "timings",
            "extra_seconds",
            "timed_candidate",
        ],
        "expected order payback panel fields",
    )?;
    let extra = object
        .get("extra_seconds")
        .and_then(Value::as_number)
        .and_then(Number::as_f64)
        .ok_or_else(|| VerificationError::Value("invalid duration".to_owned()))?;
    let timed_candidate = string_field(object, "timed_candidate", "expected timed_candidate")?;
    let result = crate::order_selection::payback(
        &value_field(object, "control")?,
        &value_field(object, "candidates")?,
        &value_field(object, "timings")?,
        extra,
        &timed_candidate,
        sweeps,
    )?;
    let code = exit_flag(result.get("selected").is_none_or(Value::is_null));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn scenario_number(object: &Map<String, Value>, field: &str) -> Result<Number> {
    let error =
        || VerificationError::Value("expected finite nonnegative scenario inputs".to_owned());
    match object.get(field) {
        Some(Value::Number(number)) => {
            if !number.is_i64() && !number.is_u64() && !number.is_f64() {
                return Err(error());
            }
            Ok(number.clone())
        }
        _ => Err(error()),
    }
}

fn run_generation_budget(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &[
            "model",
            "provider",
            "attempts",
            "verified",
            "objective",
            "uses",
            "saving_fraction",
            "generation_cost",
            "per_use_cost",
        ],
        "expected generation budget panel fields",
    )?;
    let model = string_field(object, "model", "expected one model")?;
    let provider_error =
        || VerificationError::Value("missing or mismatched baseline provider".to_owned());
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(provider_error)?
        .to_owned();
    let attempts = value_field(object, "attempts")?;
    let verified = match object.get("verified") {
        Some(Value::Array(items)) => {
            let mut output = Vec::with_capacity(items.len());
            for item in items {
                let Some(text) = item.as_str() else {
                    return Err(VerificationError::Value(
                        "expected distinct verified attempt IDs".to_owned(),
                    ));
                };
                output.push(text.to_owned());
            }
            output
        }
        _ => {
            return Err(VerificationError::Value(
                "expected distinct verified attempt IDs".to_owned(),
            ));
        }
    };
    let objective = match object.get("objective").and_then(Value::as_str) {
        Some("efficiency") => Objective::Efficiency,
        Some("quality") => Objective::Quality,
        Some("research") => Objective::Research,
        _ => {
            return Err(VerificationError::Value(
                "invalid horizon or objective".to_owned(),
            ));
        }
    };
    let uses = match object.get("uses").and_then(strict_u64) {
        Some(uses) if uses >= 1 => uses,
        _ => {
            return Err(VerificationError::Value(
                "invalid horizon or objective".to_owned(),
            ));
        }
    };
    let saving_fraction = scenario_number(object, "saving_fraction")?;
    let generation_cost = scenario_number(object, "generation_cost")?;
    let per_use_cost = scenario_number(object, "per_use_cost")?;
    let projection = generation_budget(&GenerationBudgetInput {
        model: &model,
        provider: &provider,
        attempts: &attempts,
        verified: &verified,
        objective,
        uses,
        saving_fraction,
        generation_cost,
        per_use_cost,
    })?;
    let result = serde_json::to_value(&projection)?;
    let code = exit_flag(projection.decision != "feasible");
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_three_arm_order(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let result = crate::three_arm_order::audit(&panel)?;
    let code = exit_flag(result.get("robust").and_then(Value::as_bool) != Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_selection_order(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let result = crate::selection_order::audit_panel(&panel)?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_paired_gain(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let verdict_path = positional(args, 0, 1)?;
    let plan_path = required(args, "--plan")?;
    let expected = required(args, "--plan-sha256")?;
    let plan_raw = transport.read_bytes(plan_path)?;
    let verdict_raw = transport.read_bytes(verdict_path)?;
    let plan_sha256 = sha256(&plan_raw);
    let verdict_sha256 = sha256(&verdict_raw);
    if !digests_equal(&plan_sha256, expected) {
        return Err(VerificationError::Value("plan digest mismatch".to_owned()));
    }
    let plan_text = std::str::from_utf8(&plan_raw)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    let verdict_text = std::str::from_utf8(&verdict_raw)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    let plan = parse_unique(plan_text)?;
    let verdict = parse_unique(verdict_text)?;
    let mut result = crate::paired_gain::bound(&plan, &verdict)?;
    let object = result
        .as_object_mut()
        .ok_or_else(|| VerificationError::Value("paired gain report is malformed".to_owned()))?;
    object.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    object.insert("verdict_sha256".to_owned(), Value::from(verdict_sha256));
    Ok(CliOutcome {
        exit_code: 0,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_matched_baselines(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let results_path = positional(args, 0, 1)?;
    let plan_path = required(args, "--plan")?;
    let expected = required(args, "--plan-sha256")?;
    let gate_path = required(args, "--gate")?;
    let repeat_path = args.options.get("--old-repeat");
    let plan_raw = transport.read_bytes(plan_path)?;
    let results_raw = transport.read_bytes(results_path)?;
    let gate_raw = transport.read_bytes(gate_path)?;
    let repeat_raw = repeat_path
        .map(|path| transport.read_bytes(path))
        .transpose()?;
    let plan_sha256 = sha256(&plan_raw);
    let results_sha256 = sha256(&results_raw);
    let gate_sha256 = sha256(&gate_raw);
    let repeat_sha256 = repeat_raw.as_ref().map(|raw| sha256(raw));
    if !digests_equal(&plan_sha256, expected) {
        return Err(VerificationError::Value("plan digest mismatch".to_owned()));
    }
    let parse = |raw: &[u8]| -> Result<Value> {
        let text = std::str::from_utf8(raw)
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
        parse_unique(text)
    };
    let plan = parse(&plan_raw)?;
    let results = parse(&results_raw)?;
    let gate = parse(&gate_raw)?;
    let repeat = repeat_raw.as_deref().map(parse).transpose()?;
    let mut result = crate::matched_baselines::compare(&plan, &results, &gate, repeat.as_ref())?;
    let plan_gate_sha256 = plan
        .get("gate_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| VerificationError::Value("gate report digest mismatch".to_owned()))?;
    if !digests_equal(&gate_sha256, plan_gate_sha256) {
        return Err(VerificationError::Value(
            "gate report digest mismatch".to_owned(),
        ));
    }
    let object = result.as_object_mut().ok_or_else(|| {
        VerificationError::Value("matched baselines report is malformed".to_owned())
    })?;
    object.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    object.insert("results_sha256".to_owned(), Value::from(results_sha256));
    object.insert("gate_sha256".to_owned(), Value::from(gate_sha256));
    if let Some(repeat_sha256) = repeat_sha256 {
        object.insert("repeat_sha256".to_owned(), Value::from(repeat_sha256));
    }
    let clears = result.get("decision").and_then(Value::as_str) == Some("clears");
    Ok(CliOutcome {
        exit_code: exit_flag(!clears),
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_budget_quality(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let results_path = positional(args, 0, 1)?;
    let plan_path = required(args, "--plan")?;
    let expected = required(args, "--plan-sha256")?;
    let replay_path = args.options.get("--replay");
    let plan_raw = transport.read_bytes(plan_path)?;
    let results_raw = transport.read_bytes(results_path)?;
    let plan_sha256 = sha256(&plan_raw);
    let results_sha256 = sha256(&results_raw);
    if !digests_equal(&plan_sha256, expected) {
        return Err(VerificationError::Value("plan digest mismatch".to_owned()));
    }
    let parse = |raw: &[u8]| -> Result<Value> {
        let text = std::str::from_utf8(raw)
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
        parse_decimal(text)
    };
    let plan = parse(&plan_raw)?;
    let results = parse(&results_raw)?;
    let mut result = crate::budget_quality::compare_parsed(&plan, &results)?;
    let object = result.as_object_mut().ok_or_else(|| {
        VerificationError::Value("budget and quality report is malformed".to_owned())
    })?;
    object.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    object.insert("results_sha256".to_owned(), Value::from(results_sha256));
    let text = dumps_default(&result)?;
    if let Some(path) = replay_path
        && transport.read(path)?.trim_matches(is_python_whitespace) != text.as_str()
    {
        return Err(VerificationError::Value(
            "saved report does not match its inputs".to_owned(),
        ));
    }
    let clears = result.get("decision").and_then(Value::as_str) == Some("clears");
    Ok(CliOutcome {
        exit_code: exit_flag(!clears),
        stdout: format!("{text}\n"),
        stderr: String::new(),
    })
}

fn run_edit_effect(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let results_path = positional(args, 0, 1)?;
    let plan_path = required(args, "--plan")?;
    let texts_path = required(args, "--texts")?;
    let expected = required(args, "--plan-sha256")?;
    let replay_path = args.options.get("--replay");
    let plan_raw = transport.read_bytes(plan_path)?;
    let texts_raw = transport.read_bytes(texts_path)?;
    let results_raw = transport.read_bytes(results_path)?;
    let plan_sha256 = sha256(&plan_raw);
    let texts_sha256 = sha256(&texts_raw);
    let results_sha256 = sha256(&results_raw);
    if !digests_equal(&plan_sha256, expected) {
        return Err(VerificationError::Value("plan digest mismatch".to_owned()));
    }
    let parse = |raw: &[u8]| -> Result<Value> {
        let text = std::str::from_utf8(raw)
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
        parse_unique(text)
    };
    let plan = parse(&plan_raw)?;
    let texts = parse(&texts_raw)?;
    let results = parse(&results_raw)?;
    let mut result = crate::edit_effect::compare(&plan, &texts, &results)?;
    let object = result
        .as_object_mut()
        .ok_or_else(|| VerificationError::Value("edit effect report is malformed".to_owned()))?;
    object.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    object.insert("texts_sha256".to_owned(), Value::from(texts_sha256));
    object.insert("results_sha256".to_owned(), Value::from(results_sha256));
    let text = dumps_default(&result)?;
    if let Some(path) = replay_path
        && transport.read(path)?.trim_matches(is_python_whitespace) != text.as_str()
    {
        return Err(VerificationError::Value(
            "saved report does not match its inputs".to_owned(),
        ));
    }
    let clears = result.get("decision").and_then(Value::as_str) == Some("clears");
    Ok(CliOutcome {
        exit_code: exit_flag(!clears),
        stdout: format!("{text}\n"),
        stderr: String::new(),
    })
}

fn run_content_placebo(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let results_path = positional(args, 0, 1)?;
    let plan_path = required(args, "--plan")?;
    let expected = required(args, "--plan-sha256")?;
    let texts_path = required(args, "--texts")?;
    let matched_plan_path = required(args, "--matched-plan")?;
    let matched_path = required(args, "--matched")?;
    let attempts_path = args.options.get("--attempts");
    let plan_raw = transport.read_bytes(plan_path)?;
    let results_raw = transport.read_bytes(results_path)?;
    let texts_raw = transport.read_bytes(texts_path)?;
    let matched_plan_raw = transport.read_bytes(matched_plan_path)?;
    let matched_raw = transport.read_bytes(matched_path)?;
    let plan_sha256 = sha256(&plan_raw);
    let results_sha256 = sha256(&results_raw);
    let texts_sha256 = sha256(&texts_raw);
    let matched_plan_sha256 = sha256(&matched_plan_raw);
    let matched_sha256 = sha256(&matched_raw);
    if !digests_equal(&plan_sha256, expected) {
        return Err(VerificationError::Value("plan digest mismatch".to_owned()));
    }
    let parse = |raw: &[u8]| -> Result<Value> {
        let text = std::str::from_utf8(raw)
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
        parse_unique(text)
    };
    let plan = parse(&plan_raw)?;
    let texts = parse(&texts_raw)?;
    let results = parse(&results_raw)?;
    let matched_plan = parse(&matched_plan_raw)?;
    let matched = parse(&matched_raw)?;
    let mut digests = Map::new();
    digests.insert("plan_sha256".to_owned(), Value::from(plan_sha256.clone()));
    digests.insert("texts_sha256".to_owned(), Value::from(texts_sha256));
    digests.insert("results_sha256".to_owned(), Value::from(results_sha256));
    digests.insert(
        "matched_plan_sha256".to_owned(),
        Value::from(matched_plan_sha256.clone()),
    );
    digests.insert(
        "matched_sha256".to_owned(),
        Value::from(matched_sha256.clone()),
    );
    let recorded = if let Some(path) = attempts_path {
        let ledger = transport.read_bytes(path)?;
        digests.insert("attempts_sha256".to_owned(), Value::from(sha256(&ledger)));
        Some(crate::attempt_ledger::read(&ledger, &plan, expected)?)
    } else {
        None
    };
    let mut result = crate::content_placebo::compare(
        &plan,
        &texts,
        &results,
        &matched_plan,
        &matched,
        recorded.as_ref(),
    )?;
    if plan
        .get("matched_sha256")
        .and_then(Value::as_str)
        .unwrap_or_default()
        != matched_sha256
    {
        return Err(VerificationError::Value(
            "matched report digest mismatch".to_owned(),
        ));
    }
    if matched.get("plan_sha256").and_then(Value::as_str) != Some(matched_plan_sha256.as_str()) {
        return Err(VerificationError::Value(
            "matched report used another plan".to_owned(),
        ));
    }
    let object = result
        .as_object_mut()
        .ok_or_else(|| VerificationError::Value("placebo report is malformed".to_owned()))?;
    for (key, value) in digests {
        object.insert(key, value);
    }
    let code =
        exit_flag(result.get("decision").and_then(Value::as_str) != Some("content_supported"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_queue_outcome(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let traces_path = positional(args, 0, 1)?;
    let plan_path = required(args, "--plan")?;
    let labels_path = required(args, "--labels")?;
    let expected = required(args, "--plan-sha256")?;
    let order_weights_path = args.options.get("--order-weights");
    let plan_raw = transport.read_bytes(plan_path)?;
    let traces_raw = transport.read_bytes(traces_path)?;
    let labels_raw = transport.read_bytes(labels_path)?;
    let order_weights_raw = order_weights_path
        .map(|path| transport.read_bytes(path))
        .transpose()?;
    let plan_sha256 = sha256(&plan_raw);
    if !digests_equal(&plan_sha256, expected) {
        return Err(VerificationError::Value("plan digest mismatch".to_owned()));
    }
    let parse = |raw: &[u8]| -> Result<Value> {
        let text = std::str::from_utf8(raw)
            .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
        parse_unique(text)
    };
    let plan = parse(&plan_raw)?;
    let traces = parse(&traces_raw)?;
    let labels = parse(&labels_raw)?;
    let order_weights = order_weights_raw.as_deref().map(parse).transpose()?;
    let mut result = crate::queue_outcome::evaluate(&plan, &traces, &labels)?;
    let labels_sha256 = sha256(&labels_raw);
    if plan.get("labels_sha256").and_then(Value::as_str) != Some(labels_sha256.as_str()) {
        return Err(VerificationError::Value(
            "outcome labels digest mismatch".to_owned(),
        ));
    }
    if let Some(weights) = order_weights.as_ref() {
        let order = crate::queue_order::order_sensitivity(&plan, &traces, &labels, weights)?;
        let object = result
            .as_object_mut()
            .ok_or_else(|| VerificationError::Value("queue report is malformed".to_owned()))?;
        object.insert("order".to_owned(), order);
    }
    let object = result
        .as_object_mut()
        .ok_or_else(|| VerificationError::Value("queue report is malformed".to_owned()))?;
    object.insert("plan_sha256".to_owned(), Value::from(plan_sha256));
    object.insert("traces_sha256".to_owned(), Value::from(sha256(&traces_raw)));
    object.insert("labels_sha256".to_owned(), Value::from(labels_sha256));
    if let Some(raw) = order_weights_raw.as_ref() {
        object.insert("order_weights_sha256".to_owned(), Value::from(sha256(raw)));
    }
    Ok(CliOutcome {
        exit_code: 1,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_cache_sensitivity(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &[
            "model",
            "provider",
            "control",
            "variant",
            "residual_tokens",
            "write_premium_per_million",
        ],
        "expected cache sensitivity panel fields",
    )?;
    let model = string_field(object, "model", "expected one model")?;
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(|| VerificationError::Value("expected one provider".to_owned()))?
        .to_owned();
    if provider.trim().is_empty() {
        return Err(VerificationError::Value("expected one provider".to_owned()));
    }
    let residual_tokens = object
        .get("residual_tokens")
        .and_then(strict_u64)
        .ok_or_else(|| {
            VerificationError::Value("expected a nonnegative token offset".to_owned())
        })?;
    let premium = match object.get("write_premium_per_million") {
        Some(Value::Number(number))
            if number
                .as_f64()
                .is_some_and(|value| value > 0.0 && value.is_finite()) =>
        {
            number.clone()
        }
        _ => {
            return Err(VerificationError::Value(
                "expected a positive write minus read price".to_owned(),
            ));
        }
    };
    let control = value_field(object, "control")?;
    let variant = value_field(object, "variant")?;
    let bounds = cache_sensitivity(&CacheSensitivityInput {
        model: &model,
        provider: &provider,
        control: &control,
        variant: &variant,
        residual_tokens,
        write_premium_per_million: premium,
    })?;
    let result = serde_json::to_value(&bounds)?;
    let code = exit_flag(bounds.decision != "variant");
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_evidence_stop(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(object, &["model", "provider", "attempts"], &["request_cap"])?;
    let model = string_field(object, "model", "expected one model")?;
    let provider = string_field(object, "provider", "expected one provider")?;
    let attempts = value_field(object, "attempts")?;
    let request_cap = match object.get("request_cap") {
        None | Some(Value::Null) => None,
        Some(value) => Some(strict_i64(value).ok_or_else(|| {
            VerificationError::Value("expected a positive integer request cap".to_owned())
        })?),
    };
    let result = crate::evidence_stop::report(&model, &provider, &attempts, request_cap)?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_budget_frontier(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &["model", "provider", "control", "candidate"],
        "expected budget frontier panel fields",
    )?;
    let result = crate::evidence_stop::frontier(
        &string_field(object, "model", "expected one model")?,
        &string_field(object, "provider", "expected one provider")?,
        &value_field(object, "control")?,
        &value_field(object, "candidate")?,
    )?;
    let code = exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_decision_support(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &["training", "target", "min_families"],
        "expected decision support panel fields",
    )?;
    let min_families = object
        .get("min_families")
        .and_then(strict_i64)
        .ok_or_else(|| {
            VerificationError::Value("expected a positive family threshold".to_owned())
        })?;
    let result = crate::decision_support::screen(
        &value_field(object, "training")?,
        &value_field(object, "target")?,
        min_families,
    )?;
    let code = exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_decision_ceiling(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(
        object,
        &["cases"],
        &["context", "records", "recheck", "max_rechecks"],
    )?;
    let cases = value_field(object, "cases")?;
    let context = object.get("context").filter(|value| !value.is_null());
    let records = object.get("records").filter(|value| !value.is_null());
    let recheck = match object.get("recheck") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.as_str()),
        Some(_) => {
            return Err(VerificationError::Value(
                "recheck must be an accepted action for every case".to_owned(),
            ));
        }
    };
    let max_rechecks = match object.get("max_rechecks") {
        None => None,
        Some(Value::Null) => {
            return Err(VerificationError::Value(
                "max_rechecks requires a recheck action and a nonnegative integer budget"
                    .to_owned(),
            ));
        }
        Some(value) => Some(strict_i64(value).ok_or_else(|| {
            VerificationError::Value(
                "max_rechecks requires a recheck action and a nonnegative integer budget"
                    .to_owned(),
            )
        })?),
    };
    let result = crate::decision_ceiling::screen(&cases, context, records, recheck, max_rechecks)?;
    let code = exit_flag(result.get("decision").and_then(Value::as_str) == Some("hold"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_selection_bounds(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let plan_path = positional(args, 0, 2)?;
    let observed_path = positional(args, 1, 2)?;
    let expected = required(args, "--sha256")?;
    let raw = transport.read_bytes(plan_path)?;
    if !digests_equal(&sha256(&raw), expected) {
        return Err(VerificationError::Value(
            "selection plan digest mismatch".to_owned(),
        ));
    }
    let plan_text = std::str::from_utf8(&raw)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    let plan = parse_unique(plan_text)?;
    let observed = read_doc(transport, observed_path, false)?;
    let result = crate::selection_bounds::bounds(&plan, &observed, args.flags.contains("--next"))?;
    let code = exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_futility(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, true)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &[
            "model",
            "provider",
            "control",
            "candidate",
            "min_saving_pct",
        ],
        "expected futility panel fields",
    )?;
    let model = string_field(object, "model", "expected one model")?;
    let provider = string_field(object, "provider", "expected one provider")?;
    let control = value_field(object, "control")?;
    let candidate = value_field(object, "candidate")?;
    let min_saving_pct = object
        .get("min_saving_pct")
        .and_then(strict_i64)
        .ok_or_else(|| {
            VerificationError::Value("expected integer saving percentage from 0 to 100".to_owned())
        })?;
    let result = crate::futility::screen(&model, &provider, &control, &candidate, min_saving_pct)?;
    let stop = result
        .get("decision")
        .and_then(Value::as_str)
        .is_some_and(|decision| decision.starts_with("stop_"));
    Ok(CliOutcome {
        exit_code: exit_flag(stop),
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_all_routes(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let plan_path = positional(args, 0, 2)?;
    let evidence_path = positional(args, 1, 2)?;
    let expected = required(args, "--sha256")?;
    let raw = transport.read_bytes(plan_path)?;
    if !digests_equal(&sha256(&raw), expected) {
        return Err(VerificationError::Value(
            "route plan digest mismatch".to_owned(),
        ));
    }
    let plan_text = std::str::from_utf8(&raw)
        .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
    let plan = parse_unique(plan_text)?;
    let evidence = read_bytes_doc(transport, evidence_path, true)?;
    let result = crate::futility::all_routes(&plan, &evidence, expected)?;
    let stop = result
        .get("decision")
        .and_then(Value::as_str)
        .is_some_and(|decision| decision.starts_with("stop_"));
    Ok(CliOutcome {
        exit_code: exit_flag(stop),
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_workload_mix(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, true)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(
        object,
        &["model", "provider", "pairs", "weights"],
        &[
            "min_saving_pct",
            "require_matched_decisions",
            "max_cache_delta_tokens",
        ],
    )?;
    let floor = match object.get("min_saving_pct") {
        None => 0_i64,
        Some(value) => strict_i64(value).ok_or_else(|| {
            VerificationError::Value("expected integer saving percentage from 0 to 100".to_owned())
        })?,
    };
    let require_matched_decisions = match object.get("require_matched_decisions") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(VerificationError::Value(
                "require_matched_decisions must be a boolean".to_owned(),
            ));
        }
    };
    let max_cache_delta_tokens = match object.get("max_cache_delta_tokens") {
        None => None,
        Some(value) => {
            let Some(limit) = strict_i64(value).filter(|limit| *limit >= 0) else {
                return Err(VerificationError::Value(
                    "max_cache_delta_tokens must be a nonnegative integer".to_owned(),
                ));
            };
            Some(limit)
        }
    };
    let result = crate::workload_mix::screen_with_options(
        &string_field(object, "model", "expected one model")?,
        &string_field(object, "provider", "expected one provider")?,
        &value_field(object, "pairs")?,
        &value_field(object, "weights")?,
        &crate::workload_mix::ScreenOptions {
            min_saving_pct: floor,
            require_matched_decisions,
            max_cache_delta_tokens,
        },
    )?;
    let code = exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_selector_ceiling(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, true)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(
        object,
        &["model", "provider", "pairs", "min_saving_pct"],
        &["observations", "selector_cost", "selector_ns"],
    )?;
    let min_saving_pct = object
        .get("min_saving_pct")
        .and_then(strict_i64)
        .ok_or_else(|| {
            VerificationError::Value("expected integer saving percentage from 0 to 100".to_owned())
        })?;
    let observations = object.get("observations");
    let selector_cost = object
        .get("selector_cost")
        .cloned()
        .unwrap_or_else(|| json!(0));
    let selector_ns = match object.get("selector_ns") {
        None => 0_i64,
        Some(Value::Null) => {
            return Err(VerificationError::Value(
                "expected nonnegative per-case overhead".to_owned(),
            ));
        }
        Some(value) => strict_i64(value).ok_or_else(|| {
            VerificationError::Value("expected nonnegative per-case overhead".to_owned())
        })?,
    };
    let result = crate::selector_ceiling::screen(
        &string_field(object, "model", "expected one model")?,
        &string_field(object, "provider", "expected one provider")?,
        &value_field(object, "pairs")?,
        min_saving_pct,
        observations,
        &selector_cost,
        selector_ns,
    )?;
    let code = exit_flag(result.get("decision").and_then(Value::as_str) != Some("possible"));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_workload_reach(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &[
            "unit",
            "total",
            "eligible",
            "matched",
            "families",
            "unknown",
            "min_bps",
            "min_families",
        ],
        "expected workload reach panel fields",
    )?;
    let unit = string_field(object, "unit", "expected a named sampling unit")?;
    let count_error =
        || VerificationError::Value("expected nonnegative integer counts and floors".to_owned());
    let mut counts = Vec::new();
    for field in [
        "total",
        "eligible",
        "matched",
        "families",
        "unknown",
        "min_bps",
        "min_families",
    ] {
        let value = object
            .get(field)
            .and_then(strict_i64)
            .ok_or_else(count_error)?;
        if value < 0 {
            return Err(count_error());
        }
        counts.push(value);
    }
    let result = crate::workload_reach::screen(
        &unit, counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6],
    )?;
    let code = exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_workload_preflight(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &["target", "planned", "max_distance_pct"],
        "expected workload preflight panel fields",
    )?;
    let max_distance = object
        .get("max_distance_pct")
        .and_then(strict_i64)
        .ok_or_else(|| {
            VerificationError::Value(
                "expected integer distance percentage from 0 to 100".to_owned(),
            )
        })?;
    let result = crate::workload_preflight::screen(
        &value_field(object, "target")?,
        &value_field(object, "planned")?,
        max_distance,
    )?;
    let code = exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true));
    Ok(CliOutcome {
        exit_code: code,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_interaction_plan(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &["sites", "edits", "requirements"],
        "expected sites, edits and requirements",
    )?;
    let result = crate::interaction_plan::plan(
        &value_field(object, "sites")?,
        &value_field(object, "edits")?,
        &value_field(object, "requirements")?,
    )?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_replace_plan(transport: &dyn CliTransport, args: &Args) -> Result<CliOutcome> {
    let panel = read_doc(transport, positional(args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    require_fields(
        object,
        &["filename", "text", "edits", "requirements"],
        "expected filename, text, edits and requirements",
    )?;
    let result = crate::replace_plan::replace_plan(
        &value_field(object, "filename")?,
        &value_field(object, "text")?,
        &value_field(object, "edits")?,
        &value_field(object, "requirements")?,
    )?;
    Ok(CliOutcome {
        exit_code: 0,
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn dispatch_plan_command(
    transport: &dyn CliTransport,
    command: &str,
    rest: &[String],
) -> Result<CliOutcome> {
    let args = parse_args(rest, &[], &[])?;
    if command == "interaction-plan" {
        run_interaction_plan(transport, &args)
    } else {
        run_replace_plan(transport, &args)
    }
}

fn dispatch_harness(
    transport: &dyn CliTransport,
    command: &str,
    rest: &[String],
) -> Result<Option<CliOutcome>> {
    let plain =
        |handler: fn(&dyn CliTransport, &Args) -> Result<CliOutcome>| -> Result<CliOutcome> {
            let args = parse_args(rest, &[], &[])?;
            handler(transport, &args)
        };
    let outcome = match command {
        "facts" => {
            let args = parse_args(rest, &["--out"], &[])?;
            run_facts(transport, &args)?
        }
        "seal" => {
            let args = parse_args(
                rest,
                &["--manifest", "--sealed", "--seed", "--hidden-fraction"],
                &["--preserve-primary"],
            )?;
            run_seal(transport, &args)?
        }
        "questions" => {
            let args = parse_args(
                rest,
                &[
                    "--manifest",
                    "--sealed",
                    "--out",
                    "--freeze",
                    "--control",
                    "--candidate",
                ],
                &[],
            )?;
            run_questions(transport, &args)?
        }
        "freeze" => {
            let args = parse_args(
                rest,
                &["--manifest", "--control", "--candidate", "--out"],
                &[],
            )?;
            run_freeze(transport, &args)?
        }
        "evaluate" => {
            let args = parse_args(
                rest,
                &[
                    "--manifest",
                    "--sealed",
                    "--freeze",
                    "--control",
                    "--candidate",
                    "--control-responses",
                    "--candidate-responses",
                    "--out",
                ],
                &[],
            )?;
            run_evaluate(transport, &args)?
        }
        "replay" => {
            let args = parse_args(
                rest,
                &[
                    "--manifest",
                    "--sealed",
                    "--freeze",
                    "--control",
                    "--candidate",
                    "--control-responses",
                    "--candidate-responses",
                    "--verdict",
                ],
                &[],
            )?;
            run_replay(transport, &args)?
        }
        "pytest-freshness" => plain(run_pytest_freshness)?,
        "scope-evidence" => plain(run_scope_evidence)?,
        "repair-outcome" => {
            let args = parse_args(rest, &["--resource-contract"], &[])?;
            run_repair_outcome(transport, &args)?
        }
        "fault-panel" => plain(run_fault_panel)?,
        _ => return Ok(None),
    };
    Ok(Some(outcome))
}

fn dispatch_analysis(
    transport: &dyn CliTransport,
    command: &str,
    rest: &[String],
) -> Result<Option<CliOutcome>> {
    let plain =
        |handler: fn(&dyn CliTransport, &Args) -> Result<CliOutcome>| -> Result<CliOutcome> {
            let args = parse_args(rest, &[], &[])?;
            handler(transport, &args)
        };
    let outcome = match command {
        "select-order" => plain(run_select_order)?,
        "order-payback" => {
            let args = parse_args(rest, &["--sweeps"], &[])?;
            run_order_payback(transport, &args)?
        }
        "generation-budget" => plain(run_generation_budget)?,
        "selection-order" => plain(run_selection_order)?,
        "three-arm-order" => plain(run_three_arm_order)?,
        "paired-gain" => {
            let args = parse_args(rest, &["--plan", "--plan-sha256"], &[])?;
            run_paired_gain(transport, &args)?
        }
        "matched-baselines" => {
            let args = parse_args(
                rest,
                &["--plan", "--plan-sha256", "--gate", "--old-repeat"],
                &[],
            )?;
            run_matched_baselines(transport, &args)?
        }
        "budget-quality" => {
            let args = parse_args(rest, &["--plan", "--plan-sha256", "--replay"], &[])?;
            run_budget_quality(transport, &args)?
        }
        "edit-effect" => {
            let args = parse_args(
                rest,
                &["--plan", "--plan-sha256", "--texts", "--replay"],
                &[],
            )?;
            run_edit_effect(transport, &args)?
        }
        "content-placebo" => {
            let args = parse_args(
                rest,
                &[
                    "--plan",
                    "--plan-sha256",
                    "--texts",
                    "--matched-plan",
                    "--matched",
                    "--attempts",
                ],
                &[],
            )?;
            run_content_placebo(transport, &args)?
        }
        "queue-outcome" => {
            let args = parse_args(
                rest,
                &["--labels", "--plan", "--plan-sha256", "--order-weights"],
                &[],
            )?;
            run_queue_outcome(transport, &args)?
        }
        "cache-sensitivity" => plain(run_cache_sensitivity)?,
        "evidence-stop" => plain(run_evidence_stop)?,
        "budget-frontier" => plain(run_budget_frontier)?,
        "decision-support" => plain(run_decision_support)?,
        "decision-ceiling" => plain(run_decision_ceiling)?,
        _ => return Ok(None),
    };
    Ok(Some(outcome))
}

fn dispatch_ceilings(
    transport: &dyn CliTransport,
    command: &str,
    rest: &[String],
) -> Result<Option<CliOutcome>> {
    let plain =
        |handler: fn(&dyn CliTransport, &Args) -> Result<CliOutcome>| -> Result<CliOutcome> {
            let args = parse_args(rest, &[], &[])?;
            handler(transport, &args)
        };
    let outcome = match command {
        "selection-bounds" => {
            let args = parse_args(rest, &["--sha256"], &["--next"])?;
            run_selection_bounds(transport, &args)?
        }
        "futility" => plain(run_futility)?,
        "all-routes" => {
            let args = parse_args(rest, &["--sha256"], &[])?;
            run_all_routes(transport, &args)?
        }
        "workload-mix" => plain(run_workload_mix)?,
        "selector-ceiling" => plain(run_selector_ceiling)?,
        "workload-reach" => plain(run_workload_reach)?,
        "workload-preflight" => plain(run_workload_preflight)?,
        _ => return Ok(None),
    };
    Ok(Some(outcome))
}

fn run_instrument_plain(
    transport: &dyn CliTransport,
    rest: &[String],
    handler: fn(&Value) -> hermes_evolve_instruments::Result<Value>,
    rejected: fn(&Value) -> bool,
) -> Result<CliOutcome> {
    let args = parse_args(rest, &[], &[])?;
    let panel = read_doc(transport, positional(&args, 0, 1)?, false)?;
    let result = handler(&panel).map_err(|error| VerificationError::Value(error.to_string()))?;
    Ok(CliOutcome {
        exit_code: exit_flag(rejected(&result)),
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn run_instrument_kwargs(
    transport: &dyn CliTransport,
    rest: &[String],
    handler: fn(&Value) -> hermes_evolve_instruments::Result<Value>,
    rejected: fn(&Value) -> bool,
    fields: &[&str],
) -> Result<CliOutcome> {
    let args = parse_args(rest, &[], &[])?;
    let panel = read_doc(transport, positional(&args, 0, 1)?, false)?;
    let object = doc_object(&panel, "expected a panel object")?;
    allow_fields(object, &[], fields)?;
    let result = handler(&panel).map_err(|error| VerificationError::Value(error.to_string()))?;
    Ok(CliOutcome {
        exit_code: exit_flag(rejected(&result)),
        stdout: pretty_line(&result)?,
        stderr: String::new(),
    })
}

fn dispatch_instruments(
    transport: &dyn CliTransport,
    command: &str,
    rest: &[String],
) -> Result<Option<CliOutcome>> {
    let plain = |handler, rejected| run_instrument_plain(transport, rest, handler, rejected);
    let kwargs = |handler, rejected, fields| {
        run_instrument_kwargs(transport, rest, handler, rejected, fields)
    };
    let outcome = match command {
        "action-divergence" => kwargs(
            hermes_evolve_instruments::action_divergence::compare_panel,
            |result| result.get("decision").and_then(Value::as_str) != Some("diagnostic_only"),
            &["control", "candidate"],
        )?,
        "batch-payback" => kwargs(
            hermes_evolve_instruments::batch_payback::screen_panel,
            |result| result.get("hold").and_then(Value::as_bool) == Some(true),
            &[
                "control",
                "variant",
                "setup_ns",
                "calibration_ns",
                "audit_ns",
                "target_bps",
                "eligible",
            ],
        )?,
        "blind-witness" => plain(hermes_evolve_instruments::blind_witness::select, |result| {
            result.get("selected").is_none_or(Value::is_null)
        })?,
        "choice-transfer" => kwargs(
            hermes_evolve_instruments::choice_transfer::screen_panel,
            |result| result.get("hold").and_then(Value::as_bool) == Some(true),
            &["routes", "cases", "pairs", "min_families"],
        )?,
        "dispatch-contract" => {
            let args = parse_args(rest, &["--sha256"], &[])?;
            let plan_path = positional(&args, 0, 2)?;
            let evidence_path = positional(&args, 1, 2)?;
            let expected = required(&args, "--sha256")?;
            let raw = transport.read_bytes(plan_path)?;
            if !digests_equal(&sha256(&raw), expected) {
                return Err(VerificationError::Value(
                    "dispatch plan digest mismatch".to_owned(),
                ));
            }
            let plan_text = std::str::from_utf8(&raw)
                .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
            let plan_doc = parse_unique(plan_text)?;
            let evidence = read_doc(transport, evidence_path, false)?;
            let result = hermes_evolve_instruments::dispatch_contract::compare(
                &plan_doc, &evidence, expected,
            )
            .map_err(|error| VerificationError::Value(error.to_string()))?;
            CliOutcome {
                exit_code: exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true)),
                stdout: pretty_line(&result)?,
                stderr: String::new(),
            }
        }
        "evidence-exposure" => {
            let args = parse_args(rest, &["--sha256"], &[])?;
            let plan_path = positional(&args, 0, 2)?;
            let receipts_path = positional(&args, 1, 2)?;
            let expected = required(&args, "--sha256")?;
            let raw = transport.read_bytes(plan_path)?;
            if !digests_equal(&sha256(&raw), expected) {
                return Err(VerificationError::Value(
                    "evidence plan digest mismatch".to_owned(),
                ));
            }
            let plan_text = std::str::from_utf8(&raw)
                .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
            let plan_doc = parse_unique(plan_text)?;
            let receipts_doc = read_doc(transport, receipts_path, false)?;
            let result =
                hermes_evolve_instruments::evidence_exposure::compare(&plan_doc, &receipts_doc)
                    .map_err(|error| VerificationError::Value(error.to_string()))?;
            CliOutcome {
                exit_code: exit_flag(
                    result.get("decision").and_then(Value::as_str) == Some("hold"),
                ),
                stdout: pretty_line(&result)?,
                stderr: String::new(),
            }
        }
        "environment-parity" => kwargs(
            hermes_evolve_instruments::environment_parity::compare_panel,
            |result| result.get("decision").and_then(Value::as_str) == Some("hold"),
            &["reference", "trial", "pairs"],
        )?,
        "instruction-timing" => kwargs(
            hermes_evolve_instruments::instruction_timing::screen_panel,
            |result| result.get("decision").and_then(Value::as_str) != Some("screen_only"),
            &["model", "provider", "minimum_percent", "required", "cases"],
        )?,
        "intent-invariance" => plain(
            hermes_evolve_instruments::intent_invariance::check,
            |result| result.get("failed").is_some_and(crate::json::truthy),
        )?,
        _ => return dispatch_instruments_extra(transport, command, rest),
    };
    Ok(Some(outcome))
}

fn dispatch_instruments_extra(
    transport: &dyn CliTransport,
    command: &str,
    rest: &[String],
) -> Result<Option<CliOutcome>> {
    let plain = |handler, rejected| run_instrument_plain(transport, rest, handler, rejected);
    let kwargs = |handler, rejected, fields| {
        run_instrument_kwargs(transport, rest, handler, rejected, fields)
    };
    let outcome = match command {
        "instruction-delivery" => {
            let args = parse_args(rest, &["--sha256"], &[])?;
            let ledger_path = positional(&args, 0, 2)?;
            let capture_path = positional(&args, 1, 2)?;
            let expected = required(&args, "--sha256")?;
            let raw = transport.read_bytes(ledger_path)?;
            if !crate::json::is_sha256_str(expected) || !digests_equal(&sha256(&raw), expected) {
                return Err(VerificationError::Value(
                    "dispatch ledger digest mismatch".to_owned(),
                ));
            }
            let ledger_text = std::str::from_utf8(&raw)
                .map_err(|error| VerificationError::Value(format!("invalid utf-8: {error}")))?;
            let ledger_doc = parse_unique(ledger_text)?;
            let capture_doc = read_doc(transport, capture_path, false)?;
            let result = crate::instruction_delivery::verify(&ledger_doc, &capture_doc)?;
            CliOutcome {
                exit_code: exit_flag(
                    result.get("decision").and_then(Value::as_str) == Some("hold"),
                ),
                stdout: pretty_line(&result)?,
                stderr: String::new(),
            }
        }
        "kernel-lifecycle" => plain(
            hermes_evolve_instruments::kernel_lifecycle::check,
            |result| result.get("failed").is_some_and(crate::json::truthy),
        )?,
        "mechanism-coverage" => kwargs(
            hermes_evolve_instruments::transition_coverage::mechanisms_panel,
            |result| result.get("hold").and_then(Value::as_bool) == Some(true),
            &["components", "reference", "candidate"],
        )?,
        "nested-dispatch" => plain(
            hermes_evolve_instruments::nested_dispatch::check,
            |result| result.get("failed").is_some_and(crate::json::truthy),
        )?,
        "outcome-collisions" => kwargs(
            hermes_evolve_instruments::outcome_collisions::compare_panel,
            |result| result.get("decision").and_then(Value::as_str) == Some("hold"),
            &["cases"],
        )?,
        "page-coverage" => kwargs(
            hermes_evolve_instruments::page_coverage::check_panel,
            |result| result.get("decision").and_then(Value::as_str) == Some("hold"),
            &["snapshot", "required", "cells"],
        )?,
        "paired-requests" => kwargs(
            hermes_evolve_instruments::paired_requests::compare_panel,
            |result| result.get("decision").and_then(Value::as_str) != Some("prompt_only"),
            &["model", "provider", "pairs"],
        )?,
        "patch-union" => {
            let args = parse_args(rest, &[], &["--require-complete-gain"])?;
            let panel = read_doc(transport, positional(&args, 0, 1)?, false)?;
            let object = doc_object(&panel, "expected a panel object")?;
            allow_fields(object, &[], &["base", "left", "right", "joint"])?;
            let result = crate::patch_union::screen_panel(
                &panel,
                args.flags.contains("--require-complete-gain"),
            )?;
            CliOutcome {
                exit_code: exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true)),
                stdout: pretty_line(&result)?,
                stderr: String::new(),
            }
        }
        "probe-preservation" => {
            let args = parse_args(rest, &[], &[])?;
            let panel = read_doc(transport, positional(&args, 0, 1)?, false)?;
            let object = doc_object(&panel, "expected a panel object")?;
            allow_fields(object, &[], &["clean", "faults"])?;
            let clean = object
                .get("clean")
                .cloned()
                .ok_or_else(|| VerificationError::Value("missing panel field: clean".to_owned()))?;
            let faults = object.get("faults").cloned().ok_or_else(|| {
                VerificationError::Value("missing panel field: faults".to_owned())
            })?;
            let result = hermes_evolve_instruments::probe_preservation::screen(&clean, &faults)
                .map_err(|error| VerificationError::Value(error.to_string()))?;
            CliOutcome {
                exit_code: exit_flag(result.get("hold").and_then(Value::as_bool) == Some(true)),
                stdout: pretty_line(&result)?,
                stderr: String::new(),
            }
        }
        "route-support" => kwargs(
            hermes_evolve_instruments::route_support::screen_panel,
            |result| result.get("hold").and_then(Value::as_bool) == Some(true),
            &["routes", "min_coverage_pct"],
        )?,
        "shared-decision" => kwargs(
            hermes_evolve_instruments::shared_decision::reconcile_panel,
            |result| result.get("decision").and_then(Value::as_str) == Some("hold"),
            &["receipts", "pairs"],
        )?,
        "trace-audit" => kwargs(
            hermes_evolve_instruments::trace_audit::audit_panel,
            |result| result.get("decision").and_then(Value::as_str) == Some("hold"),
            &["profiles", "events", "failed", "selected"],
        )?,
        "transition-coverage" => kwargs(
            hermes_evolve_instruments::transition_coverage::screen_panel,
            |result| result.get("hold").and_then(Value::as_bool) == Some(true),
            &["revisions", "reference", "candidate"],
        )?,
        "interaction-plan" | "replace-plan" => dispatch_plan_command(transport, command, rest)?,
        "union-grades" => {
            let args = parse_args(rest, &[], &["--require-complete-gain"])?;
            let plan_path = positional(&args, 0, 2)?;
            let builds_path = positional(&args, 1, 2)?;
            let plan_doc = read_doc(transport, plan_path, false)?;
            let builds = read_doc(transport, builds_path, false)?;
            let result = crate::patch_union::grades(
                &plan_doc,
                &builds,
                args.flags.contains("--require-complete-gain"),
            )?;
            CliOutcome {
                exit_code: 0,
                stdout: pretty_line(&result)?,
                stderr: String::new(),
            }
        }
        "witness-replay" => kwargs(
            hermes_evolve_instruments::witness_replay::screen_panel,
            |result| result.get("hold").and_then(Value::as_bool) == Some(true),
            &["clean", "origins", "replay", "challenges"],
        )?,
        _ => return Ok(None),
    };
    Ok(Some(outcome))
}

fn dispatch(transport: &dyn CliTransport, command: &str, rest: &[String]) -> Result<CliOutcome> {
    if command == "attempt-ledger" {
        // The recorder locks, appends, and launches real commands, so it owns
        // the filesystem directly instead of the injected transport.
        let outcome = crate::attempt_ledger::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "rival-confirmation" {
        // The campaign reader opens ledgers and writes the selection record,
        // so it owns the filesystem directly instead of the injected
        // transport.
        let outcome = crate::rival_confirmation::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "shared-confirmation" {
        // The contract reader locks the campaign folder, opens ledgers and
        // records runs, so it owns the filesystem directly instead of the
        // injected transport.
        let outcome = crate::shared_confirmation::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "campaign-usage" {
        // The read-only accountant checks campaign folders and ledgers
        // itself, so it owns the filesystem directly instead of the
        // injected transport.
        let outcome = crate::campaign_usage::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "label-sensitivity" {
        // The read-only sensitivity check validates campaign folders and
        // ledgers itself, so it owns the filesystem directly.
        let outcome = crate::label_sensitivity::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "group-regressions" {
        // The read-only family check validates campaign folders and ledgers
        // itself, so it owns the filesystem directly.
        let outcome = crate::group_regressions::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "grader-controls" {
        // The grader runner launches real grader commands, so it owns the
        // filesystem directly instead of the injected transport.
        let outcome = crate::grader_controls::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "power-ceiling" {
        // The planner reads a pinned campaign and writes nothing, so it owns
        // the filesystem directly instead of the injected transport.
        let outcome = crate::power_ceiling::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "learned-selection" {
        // The selection recorder opens ledgers and launches real commands,
        // so it owns the filesystem directly instead of the injected
        // transport.
        let outcome = crate::learned_selection::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if command == "compaction-cost" {
        // The ledger reader opens plain and gzip JSON Lines files itself, so
        // it owns the filesystem directly instead of the injected transport.
        let outcome = crate::compaction_cost::run_with_output(rest);
        return Ok(CliOutcome {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    if let Some(outcome) = dispatch_harness(transport, command, rest)? {
        return Ok(outcome);
    }
    if let Some(outcome) = dispatch_analysis(transport, command, rest)? {
        return Ok(outcome);
    }
    if let Some(outcome) = dispatch_ceilings(transport, command, rest)? {
        return Ok(outcome);
    }
    if let Some(outcome) = dispatch_instruments(transport, command, rest)? {
        return Ok(outcome);
    }
    Err(VerificationError::Value(format!(
        "unknown command: {command}"
    )))
}

/// Run one command with an injected transport, capturing outputs and status.
pub fn run_with_transport(args: &[String], transport: &dyn CliTransport) -> CliOutcome {
    let Some((command, rest)) = args.split_first() else {
        return CliOutcome {
            exit_code: 2,
            stdout: String::new(),
            stderr: "integrity failure: ValueError: missing command\n".to_owned(),
        };
    };
    match dispatch(transport, command, rest) {
        Ok(outcome) => outcome,
        Err(error) => CliOutcome {
            exit_code: error.exit_code(),
            stdout: String::new(),
            stderr: format!("integrity failure: {}: {}\n", error.kind_name(), error),
        },
    }
}

/// Run one command against the filesystem and print its output.
pub fn run(args: &[String]) -> i32 {
    let outcome = run_with_transport(args, &FsTransport);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}

/// Run with process arguments after the executable name.
pub fn main() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    run(&args)
}
