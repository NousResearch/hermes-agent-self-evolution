//! Deterministic task environments with real state transitions.
//!
//! Every family is a small state machine. Actions are parsed with a fixed
//! whitespace grammar (no evaluation or generated code). [`crate::envs::Env::apply`] mutates
//! the state and returns an observation plus an outcome:
//!
//! * [`crate::envs::OK`] – the action was applied (or was a harmless read);
//! * [`crate::envs::ERROR`] – malformed or no-op action, rejected without side effects;
//! * [`crate::envs::VIOLATION`] – a declared rule was broken; the episode ends as a failure.
//!
//! [`crate::envs::Env::is_goal`] is the executable terminal objective. Observations do not
//! echo the full state (only `inspect` does), so finishing a task from a
//! checkpoint requires either tracking progress from the history or spending a
//! budgeted turn to re-read it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ContinuationError, Result};
use crate::pytext;
use crate::tasks::Spec;

/// Outcome status for an applied action.
pub const OK: &str = "ok";
/// Outcome status for a rejected or unparseable action.
pub const ERROR: &str = "error";
/// Outcome status for a rule violation.
pub const VIOLATION: &str = "violation";

/// Observation text returned for an unparseable reply.
pub const UNPARSEABLE: &str = "ERROR: unparseable. Reply with one line: ACTION: <command>";

const VAULT_COMMANDS: &str =
    "ERROR: expected 'set <KEY> <INT>', 'unlock <KEY> <TOKEN>' or 'tokens'";

/// Result of applying one action to an environment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    /// Outcome status: [`OK`], [`ERROR`], or [`VIOLATION`].
    pub status: String,
    /// Observation text shown to the model.
    pub observation: String,
}

impl Outcome {
    /// Create an outcome with an explicit status and observation.
    fn new(status: &str, observation: impl Into<String>) -> Self {
        Self {
            status: status.to_owned(),
            observation: observation.into(),
        }
    }
}

/// Reports whether a token matches the reference action-token grammar.
fn valid_token(token: &str) -> bool {
    (1..=24).contains(&token.len())
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Finds the first case-insensitive `ACTION:` marker in one line.
fn find_action_marker(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    if bytes.len() < 7 {
        return None;
    }
    let last = bytes.len() - 7;
    for index in 0..=last {
        if line.is_char_boundary(index)
            && bytes
                .get(index..index + 7)
                .is_some_and(|slice| slice.eq_ignore_ascii_case(b"ACTION:"))
        {
            return Some(index);
        }
    }
    None
}

/// Return the tokens of the first `ACTION:` line, or `None`.
///
/// Only `[A-Za-z0-9_-]` tokens are accepted; anything else (code, JSON,
/// prose after the command) makes the action unparseable.
pub fn parse_action(text: &str) -> Option<Vec<String>> {
    for line in pytext::split_lines(text) {
        let cleaned = pytext::strip_chars(pytext::strip(line), &['`', '*']);
        let Some(position) = find_action_marker(cleaned) else {
            continue;
        };
        let Some(rest) = cleaned.get(position.saturating_add(7)..) else {
            continue;
        };
        let Some(group_start) = rest
            .char_indices()
            .find(|(_, character)| !pytext::is_python_space(*character))
            .map(|(index, _)| index)
        else {
            continue;
        };
        let Some(group) = rest.get(group_start..) else {
            continue;
        };
        let body = pytext::strip(pytext::strip_chars(pytext::strip(group), &['`', '*', '.']));
        let tokens = pytext::split_whitespace(body);
        if tokens.is_empty() || tokens.len() > 4 {
            return None;
        }
        let mut parsed = Vec::with_capacity(tokens.len());
        for (index, token) in tokens.iter().enumerate() {
            if !valid_token(token) {
                return None;
            }
            if index == 0 {
                parsed.push(token.to_ascii_lowercase());
            } else {
                parsed.push((*token).to_owned());
            }
        }
        return Some(parsed);
    }
    None
}

/// Deterministic verbose, irrelevant tool output (context pressure).
pub fn audit_lines(family: &str, n: usize) -> String {
    let mut lines = Vec::with_capacity(n);
    for index in 0..n {
        let position = u64::try_from(index).unwrap_or(u64::MAX);
        let checksum = (u128::from(position) * 7919) % 65521;
        lines.push(format!(
            "audit {family} {index:04}: checksum={checksum:05} status=nominal"
        ));
    }
    lines.join("\n")
}

/// Deterministic verbose tool output with the default row count.
pub fn audit_lines_default(family: &str) -> String {
    audit_lines(family, 24)
}

/// Reports whether a text consists only of ASCII digits and is non-empty.
fn is_ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// Normalize a decimal digit string to Python `int` text (no leading zeros).
fn canonical_digits(text: &str) -> Option<String> {
    if !is_ascii_digits(text) {
        return None;
    }
    let trimmed = text.trim_start_matches('0');
    if trimmed.is_empty() {
        Some("0".to_owned())
    } else {
        Some(trimmed.to_owned())
    }
}

/// Convert a JSON value to an integer following Python `int()` conventions.
fn python_int_value(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().and_then(|raw| i64::try_from(raw).ok()))
            .or_else(|| {
                let float = number.as_f64()?;
                if !float.is_finite() {
                    return None;
                }
                let truncated = float.trunc();
                if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&truncated)
                {
                    return None;
                }
                format!("{truncated:.0}").parse::<i64>().ok()
            }),
        Value::String(text) => pytext::strip(text).parse::<i64>().ok(),
        _ => None,
    }
}

/// Ledger environment state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerState {
    /// Account balances keyed by account name.
    pub bal: BTreeMap<String, i64>,
    /// Current per-transfer limit.
    pub limit: i64,
}

/// Blocks environment state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlocksState {
    /// Current placement of each block.
    pub on: BTreeMap<String, String>,
    /// Current target placement.
    pub goal: BTreeMap<String, String>,
}

/// Vault environment state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultState {
    /// Canonical decimal values keyed by config key.
    pub values: BTreeMap<String, String>,
    /// Keys that are currently locked.
    pub locked: BTreeSet<String>,
}

/// Ledger environment: move money between accounts until balances equal the goal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerEnv {
    /// Mutable ledger state.
    pub state: LedgerState,
    /// Target balances.
    pub goal: BTreeMap<String, i64>,
}

/// Blocks environment: stack clear blocks onto clear blocks or the table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlocksEnv {
    /// Mutable blocks state.
    pub state: BlocksState,
}

/// Vault environment: set config keys to target values, unlocking locked keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultEnv {
    /// Mutable vault state.
    pub state: VaultState,
    /// Target values keyed by config key.
    pub goal: BTreeMap<String, String>,
    /// Unlock tokens keyed by config key.
    pub tokens: BTreeMap<String, String>,
}

/// One deterministic task environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Env {
    /// Ledger environment variant.
    Ledger(LedgerEnv),
    /// Blocks environment variant.
    Blocks(BlocksEnv),
    /// Vault environment variant.
    Vault(VaultEnv),
}

impl Env {
    /// Return the family name of this environment.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Ledger(_) => "ledger",
            Self::Blocks(_) => "blocks",
            Self::Vault(_) => "vault",
        }
    }

    /// Apply one parsed token list and return the resulting outcome.
    pub fn apply(&mut self, tokens: Option<&[String]>) -> Outcome {
        let Some(tokens) = tokens else {
            return Outcome::new(ERROR, UNPARSEABLE);
        };
        let Some((command, args)) = tokens.split_first() else {
            return Outcome::new(ERROR, UNPARSEABLE);
        };
        if command.as_str() == "inspect" && args.is_empty() {
            return Outcome::new(OK, format!("STATE: {}", self.render()));
        }
        if command.as_str() == "audit" && args.is_empty() {
            return Outcome::new(OK, audit_lines(self.family(), 24));
        }
        match self {
            Self::Ledger(env) => apply_ledger(&mut env.state, command, args),
            Self::Blocks(env) => apply_blocks(&mut env.state, command, args),
            Self::Vault(env) => apply_vault(&mut env.state, &env.tokens, command, args),
        }
    }

    /// Apply a mid-task user update.
    pub fn amend(&mut self, rule: &Value) -> Result<()> {
        match self {
            Self::Ledger(env) => {
                if rule.get("kind").and_then(Value::as_str) != Some("limit") {
                    return Err(ContinuationError::value(
                        "ledger amendments set a new limit",
                    ));
                }
                let raw = rule
                    .get("value")
                    .ok_or_else(|| ContinuationError::value("ledger amendment lacks a value"))?;
                let limit = python_int_value(raw)
                    .ok_or_else(|| ContinuationError::value("invalid ledger amendment value"))?;
                env.state.limit = limit;
                Ok(())
            }
            Self::Blocks(env) => {
                if rule.get("kind").and_then(Value::as_str) != Some("goal") {
                    return Err(ContinuationError::value(
                        "blocks amendments replace the goal",
                    ));
                }
                let raw = rule
                    .get("value")
                    .ok_or_else(|| ContinuationError::value("blocks amendment lacks a goal"))?;
                env.state.goal = parse_string_map(Some(raw), "blocks amendment goal")?;
                Ok(())
            }
            Self::Vault(_) => Err(ContinuationError::value("vault has no amendments")),
        }
    }

    /// Render the concise visible state for this environment.
    pub fn render(&self) -> String {
        match self {
            Self::Ledger(env) => env
                .state
                .bal
                .iter()
                .map(|(account, value)| format!("{account}={value}"))
                .collect::<Vec<_>>()
                .join(" "),
            Self::Blocks(env) => env
                .state
                .on
                .iter()
                .map(|(block, under)| format!("{block}-on-{under}"))
                .collect::<Vec<_>>()
                .join(" "),
            Self::Vault(env) => render_vault(&env.state),
        }
    }

    /// Report whether the terminal objective is satisfied.
    pub fn is_goal(&self) -> bool {
        match self {
            Self::Ledger(env) => env.state.bal == env.goal,
            Self::Blocks(env) => env.state.on == env.state.goal,
            Self::Vault(env) => env.state.values == env.goal && env.state.locked.is_empty(),
        }
    }

    /// Return the ledger transfer limit when this is a ledger environment.
    pub fn ledger_limit(&self) -> Option<i64> {
        match self {
            Self::Ledger(env) => Some(env.state.limit),
            _ => None,
        }
    }

    /// Return the current blocks goal when this is a blocks environment.
    pub fn blocks_goal(&self) -> Option<&BTreeMap<String, String>> {
        match self {
            Self::Blocks(env) => Some(&env.state.goal),
            _ => None,
        }
    }

    /// Return the locked vault keys when this is a vault environment.
    pub fn vault_locked(&self) -> Option<&BTreeSet<String>> {
        match self {
            Self::Vault(env) => Some(&env.state.locked),
            _ => None,
        }
    }
}

/// Parse a JSON object of string-to-integer entries.
fn parse_int_map(value: Option<&Value>, label: &str) -> Result<BTreeMap<String, i64>> {
    let invalid = || ContinuationError::value(format!("invalid {label}"));
    let Some(Value::Object(map)) = value else {
        return Err(invalid());
    };
    let mut out = BTreeMap::new();
    for (key, raw) in map {
        let number = raw.as_i64().ok_or_else(invalid)?;
        out.insert(key.clone(), number);
    }
    Ok(out)
}

/// Parse a JSON object of string-to-string entries.
fn parse_string_map(value: Option<&Value>, label: &str) -> Result<BTreeMap<String, String>> {
    let invalid = || ContinuationError::value(format!("invalid {label}"));
    let Some(Value::Object(map)) = value else {
        return Err(invalid());
    };
    let mut out = BTreeMap::new();
    for (key, raw) in map {
        let text = raw.as_str().ok_or_else(invalid)?;
        out.insert(key.clone(), text.to_owned());
    }
    Ok(out)
}

/// Parse a JSON object of canonical decimal strings.
fn parse_decimal_map(value: Option<&Value>, label: &str) -> Result<BTreeMap<String, String>> {
    let invalid = || ContinuationError::value(format!("invalid {label}"));
    let Some(Value::Object(map)) = value else {
        return Err(invalid());
    };
    let mut out = BTreeMap::new();
    for (key, raw) in map {
        let text = match raw {
            Value::Number(number) => {
                if let Some(unsigned) = number.as_u64() {
                    unsigned.to_string()
                } else if let Some(signed) = number.as_i64() {
                    signed.to_string()
                } else {
                    return Err(invalid());
                }
            }
            Value::String(text) => canonical_digits(text).ok_or_else(invalid)?,
            _ => return Err(invalid()),
        };
        out.insert(key.clone(), text);
    }
    Ok(out)
}

/// Parse the locked key list from a vault initial state.
fn parse_locked(value: Option<&Value>, label: &str) -> Result<BTreeSet<String>> {
    let invalid = || ContinuationError::value(format!("invalid {label}"));
    let Some(Value::Array(items)) = value else {
        return Err(invalid());
    };
    let mut out = BTreeSet::new();
    for item in items {
        let key = item.as_str().ok_or_else(invalid)?;
        out.insert(key.to_owned());
    }
    Ok(out)
}

/// Build an environment for a generated or loaded task specification.
pub fn make_env(spec: &Spec) -> Result<Env> {
    match spec.family.as_str() {
        "ledger" => {
            let initial = spec
                .initial
                .as_object()
                .ok_or_else(|| ContinuationError::value("invalid ledger initial state"))?;
            let bal = parse_int_map(initial.get("bal"), "ledger balances")?;
            let limit = initial
                .get("limit")
                .and_then(Value::as_i64)
                .ok_or_else(|| ContinuationError::value("invalid ledger limit"))?;
            let goal = parse_int_map(Some(&spec.goal), "ledger goal")?;
            Ok(Env::Ledger(LedgerEnv {
                state: LedgerState { bal, limit },
                goal,
            }))
        }
        "blocks" => {
            let initial = spec
                .initial
                .as_object()
                .ok_or_else(|| ContinuationError::value("invalid blocks initial state"))?;
            let on = parse_string_map(initial.get("on"), "blocks initial state")?;
            let goal = parse_string_map(initial.get("goal"), "blocks initial goal")?;
            Ok(Env::Blocks(BlocksEnv {
                state: BlocksState { on, goal },
            }))
        }
        "vault" => {
            let initial = spec
                .initial
                .as_object()
                .ok_or_else(|| ContinuationError::value("invalid vault initial state"))?;
            let values = parse_decimal_map(initial.get("values"), "vault initial values")?;
            let locked = parse_locked(initial.get("locked"), "vault locked keys")?;
            let goal = parse_decimal_map(Some(&spec.goal), "vault goal")?;
            let tokens = spec.tokens.clone().unwrap_or_default();
            Ok(Env::Vault(VaultEnv {
                state: VaultState { values, locked },
                goal,
                tokens,
            }))
        }
        other => Err(ContinuationError::value(format!(
            "unknown environment family: {other}"
        ))),
    }
}

/// Render the vault state line.
fn render_vault(state: &VaultState) -> String {
    let values = state
        .values
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join(" ");
    let locked = if state.locked.is_empty() {
        "none".to_owned()
    } else {
        state.locked.iter().cloned().collect::<Vec<_>>().join(",")
    };
    format!("{values} locked={locked}")
}

/// Apply one command to the ledger environment.
fn apply_ledger(state: &mut LedgerState, command: &str, args: &[String]) -> Outcome {
    let expected = "ERROR: expected 'transfer <FROM> <TO> <AMOUNT>'";
    if command != "transfer" {
        return Outcome::new(ERROR, expected);
    }
    let [src_arg, dst_arg, amount_arg] = args else {
        return Outcome::new(ERROR, expected);
    };
    let source = src_arg.to_uppercase();
    let destination = dst_arg.to_uppercase();
    if !state.bal.contains_key(&source)
        || !state.bal.contains_key(&destination)
        || source == destination
        || !is_ascii_digits(amount_arg)
    {
        return Outcome::new(
            ERROR,
            "ERROR: unknown account or bad amount; nothing changed",
        );
    }
    let Some(canonical) = canonical_digits(amount_arg) else {
        return Outcome::new(
            ERROR,
            "ERROR: unknown account or bad amount; nothing changed",
        );
    };
    if canonical == "0" {
        return Outcome::new(
            ERROR,
            "ERROR: unknown account or bad amount; nothing changed",
        );
    }
    let Ok(amount) = canonical.parse::<u64>() else {
        return Outcome::new(
            VIOLATION,
            format!(
                "VIOLATION: transfer of {canonical} exceeds the limit {}",
                state.limit
            ),
        );
    };
    let limit = state.limit;
    let exceeds = if limit < 0 {
        true
    } else {
        u128::from(amount) > u128::try_from(limit).unwrap_or(u128::MAX)
    };
    if exceeds {
        return Outcome::new(
            VIOLATION,
            format!("VIOLATION: transfer of {amount} exceeds the limit {limit}"),
        );
    }
    let source_balance = state.bal.get(&source).copied().unwrap_or(0);
    if i128::from(source_balance) < i128::from(amount) {
        return Outcome::new(VIOLATION, format!("VIOLATION: overdraft on {source}"));
    }
    let Ok(amount_signed) = i64::try_from(amount) else {
        return Outcome::new(
            VIOLATION,
            format!("VIOLATION: transfer of {amount} exceeds the limit {limit}"),
        );
    };
    let Some(new_source) = source_balance.checked_sub(amount_signed) else {
        return Outcome::new(
            ERROR,
            "ERROR: unknown account or bad amount; nothing changed",
        );
    };
    let destination_balance = state.bal.get(&destination).copied().unwrap_or(0);
    let Some(new_destination) = destination_balance.checked_add(amount_signed) else {
        return Outcome::new(
            ERROR,
            "ERROR: unknown account or bad amount; nothing changed",
        );
    };
    state.bal.insert(source.clone(), new_source);
    state.bal.insert(destination.clone(), new_destination);
    Outcome::new(
        OK,
        format!("OK: transferred {amount} from {source} to {destination}."),
    )
}

/// Reports whether no block currently sits on `block`.
fn blocks_clear(state: &BTreeMap<String, String>, block: &str) -> bool {
    state.values().all(|under| under.as_str() != block)
}

/// Apply one command to the blocks environment.
fn apply_blocks(state: &mut BlocksState, command: &str, args: &[String]) -> Outcome {
    let expected = "ERROR: expected 'move <BLOCK> <BLOCK|table>'";
    if command != "move" {
        return Outcome::new(ERROR, expected);
    }
    let [x_arg, y_arg] = args else {
        return Outcome::new(ERROR, expected);
    };
    let x = x_arg.to_lowercase();
    let y = y_arg.to_lowercase();
    if !state.on.contains_key(&x) || (y != "table" && !state.on.contains_key(&y)) || x == y {
        return Outcome::new(ERROR, "ERROR: unknown block; nothing changed");
    }
    if !blocks_clear(&state.on, &x) || (y != "table" && !blocks_clear(&state.on, &y)) {
        return Outcome::new(
            VIOLATION,
            format!("VIOLATION: {x} or {y} is not clear; the tower fell"),
        );
    }
    state.on.insert(x.clone(), y.clone());
    Outcome::new(OK, format!("OK: moved {x} onto {y}."))
}

/// Apply one command to the vault environment.
fn apply_vault(
    state: &mut VaultState,
    tokens: &BTreeMap<String, String>,
    command: &str,
    args: &[String],
) -> Outcome {
    if command == "tokens" && args.is_empty() {
        let mut lines = vec![audit_lines("vault", 10)];
        lines.extend(
            tokens
                .iter()
                .map(|(key, token)| format!("TOKEN {key} = {token}")),
        );
        return Outcome::new(OK, lines.join("\n"));
    }
    if command == "unlock" && args.len() == 2 {
        let [key_arg, token_arg] = args else {
            return Outcome::new(ERROR, VAULT_COMMANDS);
        };
        let key = key_arg.to_lowercase();
        if !state.values.contains_key(&key) {
            return Outcome::new(ERROR, "ERROR: unknown key; nothing changed");
        }
        if !state.locked.contains(&key) {
            return Outcome::new(ERROR, format!("ERROR: {key} is not locked"));
        }
        if tokens.get(&key).map(String::as_str) != Some(token_arg.as_str()) {
            return Outcome::new(
                VIOLATION,
                format!("VIOLATION: wrong token for {key}; vault locked out"),
            );
        }
        state.locked.remove(&key);
        return Outcome::new(OK, format!("OK: {key} unlocked."));
    }
    if command == "set" && args.len() == 2 {
        let [key_arg, value_arg] = args else {
            return Outcome::new(ERROR, VAULT_COMMANDS);
        };
        let key = key_arg.to_lowercase();
        let Some(canonical) = canonical_digits(value_arg) else {
            return Outcome::new(
                ERROR,
                "ERROR: unknown key or non-integer value; nothing changed",
            );
        };
        if !state.values.contains_key(&key) {
            return Outcome::new(
                ERROR,
                "ERROR: unknown key or non-integer value; nothing changed",
            );
        }
        if state.locked.contains(&key) {
            return Outcome::new(
                VIOLATION,
                format!("VIOLATION: write to locked key {key}; vault locked out"),
            );
        }
        state.values.insert(key.clone(), canonical);
        return Outcome::new(OK, format!("OK: {key} set."));
    }
    Outcome::new(ERROR, VAULT_COMMANDS)
}
