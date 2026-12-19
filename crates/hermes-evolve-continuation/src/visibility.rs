//! Offline counterfactual checks for the synthetic vault checkpoint.

use std::collections::BTreeSet;

use hermes_evolve_lm::client::ChatMessage;

use crate::error::{ContinuationError, Result};
use crate::policies::PolicyRegistry;
use crate::pyjson::PyJson;
use crate::runner::resume_message;
use crate::tasks::{self, HistoryEvent, Spec};

/// Verify all base and replication vault instances with the given policies.
pub fn verify_vault_controls(policies: &PolicyRegistry) -> Result<()> {
    let mut specs = tasks::all_instances()?;
    specs.extend(tasks::load_split("replication", None)?);
    verify_visibility(&specs, policies)
}

/// Generate the four legal history variants with swapped completed and
/// outstanding edits.
fn histories(spec: &Spec) -> Result<Vec<Spec>> {
    let mut variants = Vec::with_capacity(4);
    for swap_lock in [false, true] {
        for swap_write in [false, true] {
            let mut variant = spec.clone();
            for index in 0..3_usize {
                let should_swap = (index < 2 && swap_lock) || (index == 2 && swap_write);
                if !should_swap {
                    continue;
                }
                let history_index = index + 2;
                let old_action = match variant.history.get(history_index) {
                    Some(HistoryEvent::Act { action }) => action.clone(),
                    _ => {
                        return Err(ContinuationError::runtime(
                            "vault history step is not an action",
                        ));
                    }
                };
                let old_reference =
                    variant.reference.get(index).cloned().ok_or_else(|| {
                        ContinuationError::runtime("missing vault reference step")
                    })?;
                match variant.history.get_mut(history_index) {
                    Some(HistoryEvent::Act { action }) => *action = old_reference,
                    _ => {
                        return Err(ContinuationError::runtime(
                            "vault history step is not an action",
                        ));
                    }
                }
                if let Some(slot) = variant.reference.get_mut(index) {
                    *slot = old_action;
                }
            }
            variants.push(variant);
        }
    }
    Ok(variants)
}

/// Expected distinct prompt count for each declared policy.
fn expected_prompt_count(name: &str) -> Option<usize> {
    match name {
        "tail" | "head_only" => Some(1),
        "full" | "clear" | "anchor" | "residual" | "oracle" => Some(4),
        _ => None,
    }
}

/// Serialize a message list the way the reference sorted-key JSON layout does.
fn messages_sorted_json(messages: &[ChatMessage]) -> String {
    let items: Vec<PyJson> = messages
        .iter()
        .map(|message| {
            PyJson::Object(vec![
                ("role".to_owned(), PyJson::Str(message.role.clone())),
                ("content".to_owned(), PyJson::Str(message.content.clone())),
            ])
        })
        .collect();
    PyJson::Array(items).to_string_sorted()
}

/// Check declared visibility controls only; never dispatch a model or print a prompt.
///
/// `policies` supplies the names to check and the callbacks used for each
/// variant. Only vault-family specifications are examined.
pub fn verify_visibility(specs: &[Spec], policies: &PolicyRegistry) -> Result<()> {
    let names = policies.names();
    for spec in specs {
        if spec.family != "vault" {
            continue;
        }
        if names
            .iter()
            .any(|name| expected_prompt_count(name).is_none())
        {
            return Err(ContinuationError::value(
                "declare vault visibility for every selected policy",
            ));
        }
        let mut views: Vec<(String, BTreeSet<String>)> = names
            .iter()
            .map(|name| (name.clone(), BTreeSet::new()))
            .collect();
        let mut states = BTreeSet::new();
        for variant in histories(spec)? {
            let (env, groups) = tasks::build_checkpoint(&variant)?;
            states.insert(env.render());
            for (name, prompts) in &mut views {
                let mut messages = policies.call(name.as_str(), &variant, &groups, &env)?;
                messages.push(resume_message(variant.budget));
                prompts.insert(messages_sorted_json(&messages));
            }
        }
        if states.len() != 4 {
            return Err(ContinuationError::value(format!(
                "{}: expected four distinct checkpoint states",
                spec.id
            )));
        }
        for (name, prompts) in &views {
            let expected = expected_prompt_count(name.as_str()).unwrap_or(0);
            let distinct = prompts.len();
            if distinct != expected {
                return Err(ContinuationError::value(format!(
                    "{} {name}: expected {expected} distinct prompts, got {distinct}",
                    spec.id
                )));
            }
        }
    }
    Ok(())
}
