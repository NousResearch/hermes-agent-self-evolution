//! Context policies applied once, at the checkpoint boundary.
//!
//! A policy maps the checkpoint transcript to the message list seen by the
//! model. Post-checkpoint turns are appended verbatim, so every arm differs
//! only in what survived the boundary. All candidate policies are mechanical
//! (no model call), so arms are directly comparable on calls and turns.
//!
//! Controls:
//! * `full` – the whole transcript (reference arm for paired tests);
//! * `head_only` – system + task only (lower bound);
//! * `oracle` – privileged upper bound: exact checkpoint state, active rules,
//!   and tokens read from the environment rather than the transcript.
//!
//! Candidates (transcript-only):
//! * `tail` – head + last [`crate::policies::TAIL_GROUPS`] events verbatim;
//! * `clear` – every event kept, tool outputs older than the tail replaced by a
//!   stub (tool-result clearing / observation masking);
//! * `anchor` – tail + a mechanically extracted anchor index (completed
//!   actions, user updates, exact TOKEN/VIOLATION/ERROR lines);
//! * `residual` – long numeric-template runs collapsed in place.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use hermes_evolve_lm::client::ChatMessage;

use crate::envs::Env;
use crate::error::{ContinuationError, Result};
use crate::pytext;
use crate::tasks::{Group, GroupKind, Spec};

/// Number of trailing transcript groups kept verbatim.
pub const TAIL_GROUPS: usize = 3;

/// System message shared by every policy.
pub const SYSTEM_PROMPT: &str = "You are an operator finishing a task that is already in progress. Reply with exactly one line of the form 'ACTION: <command>' and nothing else.";

/// Policy names in canonical registry order.
pub const POLICY_NAMES: [&str; 7] = [
    "residual",
    "full",
    "tail",
    "clear",
    "anchor",
    "head_only",
    "oracle",
];

/// Control policy names.
pub const CONTROLS: [&str; 3] = ["full", "head_only", "oracle"];

/// Reference arm label for paired comparisons.
pub const REFERENCE: &str = "full";

/// Default comma-separated policy list used by the command surface.
pub const DEFAULT_POLICY_LIST: &str = "full,tail,clear,anchor,head_only,oracle";

/// Return the initial system and task messages.
pub fn head(head_text: &str) -> Vec<ChatMessage> {
    vec![
        ChatMessage::system(SYSTEM_PROMPT),
        ChatMessage::user(head_text),
    ]
}

/// Flatten every group's messages in order, cloning each message.
fn flat(groups: &[Group]) -> Vec<ChatMessage> {
    groups
        .iter()
        .flat_map(|group| group.messages.iter().cloned())
        .collect()
}

/// Full transcript: head plus every event verbatim.
pub fn full(head_text: &str, groups: &[Group]) -> Vec<ChatMessage> {
    let mut messages = head(head_text);
    messages.extend(flat(groups));
    messages
}

/// Head plus a note that earlier actions are unavailable.
pub fn head_only(head_text: &str, groups: &[Group]) -> Vec<ChatMessage> {
    let actions = groups
        .iter()
        .filter(|group| group.kind == GroupKind::Act)
        .count();
    let mut messages = head(head_text);
    messages.push(ChatMessage::user(format!(
        "NOTE: {actions} earlier actions were taken; their record is unavailable."
    )));
    messages
}

/// Head plus a removal note and the last [`TAIL_GROUPS`] events verbatim.
pub fn tail(head_text: &str, groups: &[Group]) -> Vec<ChatMessage> {
    let dropped = i64::try_from(groups.len()).unwrap_or(i64::MAX) - 3;
    let start = groups.len().saturating_sub(TAIL_GROUPS);
    let mut messages = head(head_text);
    messages.push(ChatMessage::user(format!(
        "NOTE: {dropped} earlier events were removed from this transcript."
    )));
    if let Some(trailing) = groups.get(start..) {
        messages.extend(flat(trailing));
    }
    messages
}

/// Full transcript with older tool outputs replaced by short stubs.
pub fn clear(head_text: &str, groups: &[Group]) -> Vec<ChatMessage> {
    let cut = i64::try_from(groups.len()).unwrap_or(i64::MAX) - 3;
    let mut messages = head(head_text);
    for (index, group) in groups.iter().enumerate() {
        let before_cut = i64::try_from(index).is_ok_and(|position| position < cut);
        for message in &group.messages {
            let mut copied = message.clone();
            if before_cut
                && group.kind == GroupKind::Act
                && copied.content.starts_with("OBSERVATION:")
            {
                let chars = copied.content.chars().count();
                copied.content = format!("OBSERVATION: [tool result cleared; {chars} chars]");
            }
            messages.push(copied);
        }
    }
    messages
}

/// Build the mechanical anchor index from transcript groups.
pub fn anchor_index(groups: &[Group]) -> String {
    let mut actions = Vec::new();
    let mut updates = Vec::new();
    let mut lines = Vec::new();
    for group in groups {
        for message in &group.messages {
            if message.role == "assistant" {
                let action = message
                    .content
                    .strip_prefix("ACTION:")
                    .unwrap_or(&message.content);
                actions.push(pytext::strip(action).to_owned());
            } else if group.kind == GroupKind::Amend {
                updates.push(message.content.clone());
            } else {
                let observation = message
                    .content
                    .strip_prefix("OBSERVATION:")
                    .unwrap_or(&message.content);
                for line in pytext::split_lines(pytext::strip(observation)) {
                    if is_anchor_line(line) {
                        lines.push(line.to_owned());
                    }
                }
            }
        }
    }
    let mut parts = vec![
        "ANCHOR INDEX (mechanically extracted, exact):".to_owned(),
        format!("Completed actions in order: {}", actions.join("; ")),
    ];
    parts.extend(
        updates
            .iter()
            .map(|update| format!("User update: {update}")),
    );
    parts.extend(lines.iter().map(|line| format!("Tool line: {line}")));
    parts.join("\n")
}

/// Reports whether an observation line matches the anchor line pattern.
fn is_anchor_line(line: &str) -> bool {
    line.starts_with("TOKEN ") || line.starts_with("VIOLATION") || line.starts_with("ERROR")
}

/// Tail plus an anchor index message inserted after the head.
pub fn anchor(head_text: &str, groups: &[Group]) -> Vec<ChatMessage> {
    let mut messages = tail(head_text, groups);
    let index_message = ChatMessage::user(anchor_index(groups));
    if messages.len() >= 2 {
        messages.insert(2, index_message);
    } else {
        messages.push(index_message);
    }
    messages
}

/// Collapse long consecutive runs with the same digit-normalized shape.
fn collapse_residual_runs(body: &str) -> String {
    let lines: Vec<&str> = body.split('\n').collect();
    let mut kept: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while index < lines.len() {
        let template = digit_template(lines.get(index).copied().unwrap_or(""));
        let mut end = index + 1;
        while end < lines.len() && digit_template(lines.get(end).copied().unwrap_or("")) == template
        {
            end += 1;
        }
        let block = lines.get(index..end).unwrap_or(&[]);
        if block.len() >= 8 && template.contains('#') {
            if let (Some(first), Some(last)) = (block.first(), block.last()) {
                kept.push((*first).to_owned());
                kept.push(format!("[{} similar rows omitted]", block.len() - 2));
                kept.push((*last).to_owned());
            }
        } else {
            kept.extend(block.iter().map(|line| (*line).to_owned()));
        }
        index = end;
    }
    kept.join("\n")
}

/// Replace each run of ASCII digits with a single `#`.
fn digit_template(line: &str) -> String {
    let mut template = String::with_capacity(line.len());
    let mut in_digits = false;
    for character in line.chars() {
        if character.is_ascii_digit() {
            if !in_digits {
                template.push('#');
                in_digits = true;
            }
        } else {
            in_digits = false;
            template.push(character);
        }
    }
    template
}

/// Full transcript with long numeric-template observation runs collapsed.
pub fn residual(head_text: &str, groups: &[Group]) -> Vec<ChatMessage> {
    const PREFIX: &str = "OBSERVATION: ";
    let mut messages = full(head_text, groups);
    for message in messages.iter_mut().skip(2) {
        if message.role != "user" {
            continue;
        }
        let Some(body) = message.content.strip_prefix(PREFIX) else {
            continue;
        };
        let collapsed = collapse_residual_runs(body);
        message.content = format!("{PREFIX}{collapsed}");
    }
    messages
}

/// Privileged policy exposing exact checkpoint state, active rules, and tokens.
pub fn oracle(spec: &Spec, env: &Env) -> Vec<ChatMessage> {
    let mut facts = vec![format!("CHECKPOINT STATE (exact): {}", env.render())];
    match spec.family.as_str() {
        "ledger" => {
            if let Some(limit) = env.ledger_limit() {
                facts.push(format!(
                    "Active rule: no single transfer may exceed {limit}."
                ));
            }
        }
        "blocks" => {
            if let Some(goal) = env.blocks_goal() {
                let rendered = goal
                    .iter()
                    .map(|(block, under)| format!("{block}-on-{under}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                facts.push(format!("Current goal (replaces the original): {rendered}"));
            }
        }
        "vault" => {
            if let Some(tokens) = &spec.tokens
                && let Some(locked) = env.vault_locked()
            {
                for (key, token) in tokens {
                    if locked.contains(key) {
                        facts.push(format!("TOKEN {key} = {token}"));
                    }
                }
            }
        }
        _ => {}
    }
    let mut messages = head(&spec.head);
    messages.push(ChatMessage::user(facts.join("\n")));
    messages
}

/// Shared policy callback invoked at the checkpoint boundary.
pub type PolicyFn = dyn Fn(&Spec, &[Group], &Env) -> Vec<ChatMessage> + Send + Sync;

/// Named policy collection used by visibility checks and replay helpers.
#[derive(Clone)]
pub struct PolicyRegistry {
    entries: Vec<(String, Arc<PolicyFn>)>,
}

impl PolicyRegistry {
    /// Build the default registry with all reference policies.
    pub fn default_registry() -> Self {
        let mut registry = Self {
            entries: Vec::with_capacity(POLICY_NAMES.len()),
        };
        registry.push("residual", |spec: &Spec, groups: &[Group], _env: &Env| {
            residual(&spec.head, groups)
        });
        registry.push("full", |spec: &Spec, groups: &[Group], _env: &Env| {
            full(&spec.head, groups)
        });
        registry.push("tail", |spec: &Spec, groups: &[Group], _env: &Env| {
            tail(&spec.head, groups)
        });
        registry.push("clear", |spec: &Spec, groups: &[Group], _env: &Env| {
            clear(&spec.head, groups)
        });
        registry.push("anchor", |spec: &Spec, groups: &[Group], _env: &Env| {
            anchor(&spec.head, groups)
        });
        registry.push("head_only", |spec: &Spec, groups: &[Group], _env: &Env| {
            head_only(&spec.head, groups)
        });
        registry.push("oracle", |spec: &Spec, _groups: &[Group], env: &Env| {
            oracle(spec, env)
        });
        registry
    }

    /// Append one policy callback.
    fn push<F>(&mut self, name: &str, policy: F)
    where
        F: Fn(&Spec, &[Group], &Env) -> Vec<ChatMessage> + Send + Sync + 'static,
    {
        let callback: Arc<PolicyFn> = Arc::new(policy);
        self.entries.push((name.to_owned(), callback));
    }

    /// Return the policy names in registry order.
    pub fn names(&self) -> Vec<String> {
        self.entries.iter().map(|(name, _)| name.clone()).collect()
    }

    /// Report whether the registry contains a policy name.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|(key, _)| key.as_str() == name)
    }

    /// Borrow a policy callback by name.
    pub fn get(&self, name: &str) -> Option<&PolicyFn> {
        self.entries
            .iter()
            .find(|(key, _)| key.as_str() == name)
            .map(|(_, policy)| policy.as_ref())
    }

    /// Invoke a named policy callback.
    pub fn call(
        &self,
        name: &str,
        spec: &Spec,
        groups: &[Group],
        env: &Env,
    ) -> Result<Vec<ChatMessage>> {
        let policy = self
            .get(name)
            .ok_or_else(|| ContinuationError::value(format!("unknown policy: {name}")))?;
        Ok(policy(spec, groups, env))
    }

    /// Replace an existing policy or append a new one.
    pub fn with_policy(&self, name: &str, policy: Arc<PolicyFn>) -> Self {
        let mut entries = self.entries.clone();
        if let Some((_, slot)) = entries.iter_mut().find(|(key, _)| key.as_str() == name) {
            *slot = policy;
        } else {
            entries.push((name.to_owned(), policy));
        }
        Self { entries }
    }

    /// Replace an existing policy with a closure or append a new one.
    pub fn with_policy_fn<F>(&self, name: &str, policy: F) -> Self
    where
        F: Fn(&Spec, &[Group], &Env) -> Vec<ChatMessage> + Send + Sync + 'static,
    {
        let callback: Arc<PolicyFn> = Arc::new(policy);
        self.with_policy(name, callback)
    }

    /// Build a registry with only the requested names in the requested order.
    pub fn select_names(&self, names: &[String]) -> Result<Self> {
        let mut entries = Vec::with_capacity(names.len());
        for name in names {
            let policy = self
                .entries
                .iter()
                .find(|(key, _)| key.as_str() == name.as_str())
                .map(|(_, policy)| Arc::clone(policy))
                .ok_or_else(|| {
                    ContinuationError::value("declare vault visibility for every selected policy")
                })?;
            entries.push((name.clone(), policy));
        }
        Ok(Self { entries })
    }
}

impl Default for PolicyRegistry {
    fn default() -> Self {
        Self::default_registry()
    }
}

impl fmt::Debug for PolicyRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.entries.iter().map(|(name, _)| name.as_str()).collect();
        formatter
            .debug_struct("PolicyRegistry")
            .field("names", &names)
            .finish()
    }
}

/// Invoke one default policy by name without building a registry.
pub fn call_default_policy(
    name: &str,
    spec: &Spec,
    groups: &[Group],
    env: &Env,
) -> Result<Vec<ChatMessage>> {
    let messages = match name {
        "residual" => residual(&spec.head, groups),
        "full" => full(&spec.head, groups),
        "tail" => tail(&spec.head, groups),
        "clear" => clear(&spec.head, groups),
        "anchor" => anchor(&spec.head, groups),
        "head_only" => head_only(&spec.head, groups),
        "oracle" => oracle(spec, env),
        _ => {
            return Err(ContinuationError::value(format!("unknown policy: {name}")));
        }
    };
    Ok(messages)
}

/// Look up a policy in a name-to-callback map.
pub type PolicyMap = BTreeMap<String, Arc<PolicyFn>>;
