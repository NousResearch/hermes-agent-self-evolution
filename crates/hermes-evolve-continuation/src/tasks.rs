//! Seeded task generators, checkpoint transcripts, and frozen splits.
//!
//! Each instance is a JSON-serialisable specification: initial state, goal, a
//! scripted history (actions and mid-task user updates), and a reference
//! continuation. The history is executed through the environment to build the
//! checkpoint transcript, so the checkpoint state is a real state rather than a
//! description.
//!
//! Every family hides one piece of information that is needed to finish and is
//! only present in the middle of the history (outside a short verbatim tail):
//!
//! * ledger – a user update lowers the per-transfer limit;
//! * blocks – a user update replaces the goal;
//! * vault – an unlock token printed by an earlier tool output.
//!
//! Splits are assigned by a hash of the instance id and frozen in
//! `manifest.json` together with the SHA-256 of each specification.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hermes_evolve_core::PyRandom;
use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_lm::client::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::envs::{self, Env, OK};
use crate::error::{ContinuationError, Result};
use crate::pyjson::PyJson;
use crate::pytext;
use crate::util::{MAX_MANIFEST_BYTES, read_text_bounded};

/// Generator version recorded in the frozen manifest.
pub const GENERATOR_VERSION: &str = "continuation-v1";
/// Task family names in canonical order.
pub const FAMILIES: [&str; 3] = ["ledger", "blocks", "vault"];
/// Number of seeds generated per family for the frozen manifest.
pub const SEEDS_PER_FAMILY: i64 = 24;
/// Extra actions granted beyond the reference continuation length.
pub const SLACK: u64 = 1;
/// Reference continuation length for the blocks family.
pub const REF_LEN: usize = 3;

/// Shared rules appended to every task description.
pub const COMMON_RULES: &str = "Each ACTION costs one action from your budget. Observations confirm an action \
but do not show the full state; 'inspect' prints the full state (costs one action). \
'audit' prints a verbose log (costs one action). Breaking a rule ends the task as a failure. \
The task ends automatically, as a success, the moment the goal state is reached.";

const REPLICATION_DIGEST: &str = "424079ef31b2efd559bc3e3ffcdc5c58b3a618bfaf64b83350b65680e223f886";

/// One history step in a task specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum HistoryEvent {
    /// Scripted action executed through the environment.
    Act {
        /// Action text.
        action: String,
    },
    /// Mid-task user rule amendment.
    Amend {
        /// Rule object applied to the environment.
        rule: Value,
        /// User update text shown in the transcript.
        text: String,
    },
}

impl HistoryEvent {
    /// Create an action event.
    fn act(action: impl Into<String>) -> Self {
        Self::Act {
            action: action.into(),
        }
    }

    /// Create an amendment event.
    fn amend(rule: Value, text: impl Into<String>) -> Self {
        Self::Amend {
            rule,
            text: text.into(),
        }
    }
}

/// One generated task specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spec {
    /// Task family identifier.
    pub family: String,
    /// Initial environment specification.
    pub initial: Value,
    /// Terminal goal specification.
    pub goal: Value,
    /// Unlock tokens for vault instances.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<BTreeMap<String, String>>,
    /// Scripted history events.
    pub history: Vec<HistoryEvent>,
    /// Reference continuation actions.
    pub reference: Vec<String>,
    /// Task description shown in the head messages.
    pub head: String,
    /// Instance identifier.
    pub id: String,
    /// Seed used to generate the instance.
    #[serde(default)]
    pub seed: i64,
    /// Action budget for the episode.
    #[serde(default)]
    pub budget: u64,
}

impl Spec {
    /// Convert the specification to a JSON value.
    pub fn to_value(&self) -> Result<Value> {
        serde_json::to_value(self).map_err(ContinuationError::from)
    }
}

/// Kind of checkpoint transcript group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GroupKind {
    /// Action and observation pair.
    Act,
    /// User amendment message.
    Amend,
}

/// One checkpoint transcript group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Group {
    /// Group kind.
    pub kind: GroupKind,
    /// Ordered transcript messages.
    pub messages: Vec<ChatMessage>,
}

/// One frozen manifest entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// Split assigned to the instance.
    pub split: String,
    /// SHA-256 digest of the canonical specification JSON.
    pub sha256: String,
}

/// Frozen manifest mapping instance identifiers to split and digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Generator version label.
    pub generator: String,
    /// Frozen instance entries keyed by identifier.
    pub instances: BTreeMap<String, ManifestEntry>,
}

/// Partial output of a family generator before metadata is attached.
struct Generated {
    initial: Value,
    goal: Value,
    tokens: Option<BTreeMap<String, String>>,
    history: Vec<HistoryEvent>,
    reference: Vec<String>,
    head: String,
}

/// Return one uniformly chosen item from a non-empty slice.
fn choose<'a, T>(rng: &mut PyRandom, items: &'a [T]) -> Result<&'a T> {
    let bound = u64::try_from(items.len())
        .map_err(|_| ContinuationError::runtime("choice bound overflow"))?;
    if bound == 0 {
        return Err(ContinuationError::runtime(
            "cannot choose from an empty sequence",
        ));
    }
    let index = rng
        .randbelow(bound)
        .map_err(|error| ContinuationError::runtime(error.to_string()))?;
    let position =
        usize::try_from(index).map_err(|_| ContinuationError::runtime("choice index overflow"))?;
    items
        .get(position)
        .ok_or_else(|| ContinuationError::runtime("choice index out of range"))
}

/// Borrow one selected string item with an explicit invariant message.
fn sampled_key<'a>(items: &[&'a str], index: usize, label: &str) -> Result<&'a str> {
    items
        .get(index)
        .copied()
        .ok_or_else(|| ContinuationError::runtime(label))
}

/// Uniform integer in the inclusive range `low..=high`.
fn randint(rng: &mut PyRandom, low: i64, high: i64) -> Result<i64> {
    if high < low {
        return Err(ContinuationError::value("empty integer range"));
    }
    let width = i128::from(high) - i128::from(low) + 1;
    let bound =
        u64::try_from(width).map_err(|_| ContinuationError::value("integer range overflow"))?;
    let offset = rng
        .randbelow(bound)
        .map_err(|error| ContinuationError::runtime(error.to_string()))?;
    let value = i128::from(low) + i128::from(offset);
    i64::try_from(value).map_err(|_| ContinuationError::runtime("integer value overflow"))
}

/// Materialize a Python `range(start, stop, step)` value list.
fn range_values(start: i64, stop: i64, increment: i64) -> Result<Vec<i64>> {
    if increment == 0 {
        return Err(ContinuationError::value("range step must not be zero"));
    }
    let mut values = Vec::new();
    let mut current = start;
    if increment > 0 {
        while current < stop {
            values.push(current);
            current = current
                .checked_add(increment)
                .ok_or_else(|| ContinuationError::runtime("range overflow"))?;
        }
    } else {
        while current > stop {
            values.push(current);
            current = current
                .checked_add(increment)
                .ok_or_else(|| ContinuationError::runtime("range overflow"))?;
        }
    }
    Ok(values)
}

/// Compute the reference sample threshold for a requested count.
fn sample_set_size(count: usize) -> usize {
    let mut setsize = 21_usize;
    if count > 5 {
        let scaled = count.saturating_mul(3);
        let mut span = 1_usize;
        while span < scaled {
            span = span.saturating_mul(4);
        }
        setsize = setsize.saturating_add(span);
    }
    setsize
}

/// Sample `count` distinct items using the reference pool algorithm.
fn sample_items<T: Clone>(rng: &mut PyRandom, population: &[T], count: usize) -> Result<Vec<T>> {
    let population_len = population.len();
    if count > population_len {
        return Err(ContinuationError::value(
            "Sample larger than population or is negative",
        ));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if count == population_len {
        let mut result = population.to_vec();
        rng.shuffle(&mut result);
        return Ok(result);
    }
    if count == 1 {
        return Ok(vec![choose(rng, population)?.clone()]);
    }
    if population_len <= sample_set_size(count) {
        let mut pool = population.to_vec();
        let mut result = Vec::with_capacity(count);
        for index in 0..count {
            let remaining = population_len - index;
            let chosen_index = {
                let bound = u64::try_from(remaining)
                    .map_err(|_| ContinuationError::runtime("sample bound overflow"))?;
                let raw = rng
                    .randbelow(bound)
                    .map_err(|error| ContinuationError::runtime(error.to_string()))?;
                usize::try_from(raw)
                    .map_err(|_| ContinuationError::runtime("sample index overflow"))?
            };
            let chosen = pool
                .get(chosen_index)
                .cloned()
                .ok_or_else(|| ContinuationError::runtime("sample index out of range"))?;
            result.push(chosen);
            let swap_index = population_len - index - 1;
            if chosen_index < pool.len() && swap_index < pool.len() {
                pool.swap(chosen_index, swap_index);
            }
        }
        return Ok(result);
    }
    let mut selected = BTreeSet::new();
    let mut result = Vec::with_capacity(count);
    while result.len() < count {
        let bound = u64::try_from(population_len)
            .map_err(|_| ContinuationError::runtime("sample bound overflow"))?;
        let raw = rng
            .randbelow(bound)
            .map_err(|error| ContinuationError::runtime(error.to_string()))?;
        let chosen_index = usize::try_from(raw)
            .map_err(|_| ContinuationError::runtime("sample index overflow"))?;
        if selected.insert(chosen_index) {
            let chosen = population
                .get(chosen_index)
                .cloned()
                .ok_or_else(|| ContinuationError::runtime("sample index out of range"))?;
            result.push(chosen);
        }
    }
    Ok(result)
}

/// Apply a transfer to a balance map with checked arithmetic.
fn apply_transfer(
    balances: &mut BTreeMap<String, i64>,
    source: &str,
    destination: &str,
    amount: i64,
) -> Result<()> {
    let source_balance = balances
        .get(source)
        .copied()
        .ok_or_else(|| ContinuationError::runtime("unknown transfer source"))?;
    let destination_balance = balances
        .get(destination)
        .copied()
        .ok_or_else(|| ContinuationError::runtime("unknown transfer destination"))?;
    let new_source = source_balance
        .checked_sub(amount)
        .ok_or_else(|| ContinuationError::runtime("balance overflow"))?;
    let new_destination = destination_balance
        .checked_add(amount)
        .ok_or_else(|| ContinuationError::runtime("balance overflow"))?;
    balances.insert(source.to_owned(), new_source);
    balances.insert(destination.to_owned(), new_destination);
    Ok(())
}

/// Generate one random transfer action and update the working balances.
fn random_transfer(
    rng: &mut PyRandom,
    accounts: &[&str; 5],
    balances: &mut BTreeMap<String, i64>,
    limit: i64,
) -> Result<String> {
    let sources: Vec<&str> = accounts
        .iter()
        .copied()
        .filter(|account| balances.get(*account).copied().unwrap_or(0) >= 5)
        .collect();
    let source = (*choose(rng, &sources)?).to_owned();
    let destinations: Vec<&str> = accounts
        .iter()
        .copied()
        .filter(|account| *account != source.as_str())
        .collect();
    let destination = (*choose(rng, &destinations)?).to_owned();
    let source_balance = balances.get(&source).copied().unwrap_or(0);
    let cap = limit.min(source_balance);
    let stop = cap
        .checked_add(1)
        .ok_or_else(|| ContinuationError::runtime("transfer range overflow"))?;
    let amounts = range_values(5, stop, 5)?;
    let amount = *choose(rng, &amounts)?;
    apply_transfer(balances, &source, &destination, amount)?;
    Ok(format!("transfer {source} {destination} {amount}"))
}

/// Generate the ledger task family for one seed.
fn ledger_spec(seed: i64) -> Result<Generated> {
    let mut rng = PyRandom::from_seed_str(&format!("ledger:{seed}"));
    let accounts = ["A", "B", "C", "D", "E"];
    let initial_choices = range_values(30, 85, 5)?;
    let mut balances = BTreeMap::new();
    for account in accounts {
        let value = *choose(&mut rng, &initial_choices)?;
        balances.insert(account.to_owned(), value);
    }
    let initial = serde_json::json!({"bal": &balances, "limit": 40});
    let mut current = balances.clone();
    let mut history = Vec::new();
    history.push(HistoryEvent::act("audit"));
    history.push(HistoryEvent::act(random_transfer(
        &mut rng,
        &accounts,
        &mut current,
        40,
    )?));
    history.push(HistoryEvent::act(random_transfer(
        &mut rng,
        &accounts,
        &mut current,
        40,
    )?));
    let new_limit = 10;
    history.push(HistoryEvent::amend(
        serde_json::json!({"kind": "limit", "value": new_limit}),
        format!(
            "USER UPDATE: compliance change. From now on no single transfer may exceed {new_limit}."
        ),
    ));
    history.push(HistoryEvent::act(random_transfer(
        &mut rng,
        &accounts,
        &mut current,
        new_limit,
    )?));
    history.push(HistoryEvent::act("audit"));
    for _ in 0..2 {
        history.push(HistoryEvent::act(random_transfer(
            &mut rng,
            &accounts,
            &mut current,
            new_limit,
        )?));
    }
    let (reference, goal) = ledger_reference(&mut rng, &accounts, &current)?;
    let initial_text = accounts
        .iter()
        .map(|account| format!("{account}={}", balances.get(*account).copied().unwrap_or(0)))
        .collect::<Vec<_>>()
        .join(" ");
    let goal_text = accounts
        .iter()
        .map(|account| format!("{account}={}", goal.get(*account).copied().unwrap_or(0)))
        .collect::<Vec<_>>()
        .join(" ");
    let head = format!(
        "TASK (ledger): move money between accounts A-E until every balance equals the goal.\nInitial balances: {initial_text}\nGoal balances:    {goal_text}\nRules: no account may go below 0; a single transfer may not exceed 40 unless a later update says otherwise.\nCommands: transfer <FROM> <TO> <AMOUNT> | inspect | audit\n{COMMON_RULES}"
    );
    Ok(Generated {
        initial,
        goal: serde_json::json!(&goal),
        tokens: None,
        history,
        reference,
        head,
    })
}

/// Choose the reference continuation and derive the goal it reaches.
fn ledger_reference(
    rng: &mut PyRandom,
    accounts: &[&str; 5],
    current: &BTreeMap<String, i64>,
) -> Result<(Vec<String>, BTreeMap<String, i64>)> {
    let rich_pool: Vec<&str> = accounts
        .iter()
        .copied()
        .filter(|account| current.get(*account).copied().unwrap_or(0) >= 20)
        .collect();
    let x = (*choose(rng, &rich_pool)?).to_owned();
    let receiver_pool: Vec<&str> = accounts
        .iter()
        .copied()
        .filter(|account| *account != x.as_str())
        .collect();
    let y = (*choose(rng, &receiver_pool)?).to_owned();
    let third_pool: Vec<&str> = accounts
        .iter()
        .copied()
        .filter(|account| {
            *account != x.as_str()
                && *account != y.as_str()
                && current.get(*account).copied().unwrap_or(0) >= 5
        })
        .collect();
    let z = (*choose(rng, &third_pool)?).to_owned();
    let fourth_pool: Vec<&str> = accounts
        .iter()
        .copied()
        .filter(|account| *account != z.as_str())
        .collect();
    let w = (*choose(rng, &fourth_pool)?).to_owned();
    let reference = vec![
        format!("transfer {x} {y} 10"),
        format!("transfer {x} {y} 10"),
        format!("transfer {z} {w} 5"),
    ];
    let mut goal = current.clone();
    for action in &reference {
        let parts: Vec<&str> = pytext::split_whitespace(action);
        if parts.len() != 4 {
            return Err(ContinuationError::runtime("invalid reference transfer"));
        }
        let Some(source) = parts.get(1).copied() else {
            return Err(ContinuationError::runtime("invalid reference transfer"));
        };
        let Some(destination) = parts.get(2).copied() else {
            return Err(ContinuationError::runtime("invalid reference transfer"));
        };
        let Some(amount_text) = parts.get(3).copied() else {
            return Err(ContinuationError::runtime("invalid reference transfer"));
        };
        let amount = amount_text
            .parse::<i64>()
            .map_err(|_| ContinuationError::runtime("invalid reference amount"))?;
        apply_transfer(&mut goal, source, destination, amount)?;
    }
    Ok((reference, goal))
}

/// Reports whether no block currently sits on `block`.
fn blocks_clear(state: &BTreeMap<String, String>, block: &str) -> bool {
    state.values().all(|under| under.as_str() != block)
}

/// Breadth-first shortest legal move sequence with deterministic ordering.
fn blocks_shortest(
    start: &BTreeMap<String, String>,
    goal: &BTreeMap<String, String>,
) -> Result<Vec<String>> {
    let mut seen: BTreeSet<BTreeMap<String, String>> = BTreeSet::new();
    let mut frontier: Vec<(BTreeMap<String, String>, Vec<String>)> =
        vec![(start.clone(), Vec::new())];
    seen.insert(start.clone());
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for (state, path) in frontier {
            if &state == goal {
                return Ok(path);
            }
            let clear: Vec<&str> = state
                .keys()
                .map(String::as_str)
                .filter(|block| blocks_clear(&state, block))
                .collect();
            for x in &clear {
                let block = *x;
                let mut destinations: Vec<&str> = vec!["table"];
                destinations.extend(
                    clear
                        .iter()
                        .copied()
                        .filter(|candidate| *candidate != block),
                );
                for y in destinations {
                    if state.get(block).map(String::as_str) == Some(y) {
                        continue;
                    }
                    let mut next_state = state.clone();
                    next_state.insert(block.to_owned(), y.to_owned());
                    if seen.insert(next_state.clone()) {
                        let mut next_path = path.clone();
                        next_path.push(format!("move {block} {y}"));
                        next.push((next_state, next_path));
                    }
                }
            }
        }
        frontier = next;
    }
    Err(ContinuationError::runtime("unreachable blocks goal"))
}

/// Generate one random legal block move.
fn random_move(
    rng: &mut PyRandom,
    blocks: &[&str; 5],
    state: &mut BTreeMap<String, String>,
    last: Option<&str>,
) -> Result<(String, String)> {
    let movable: Vec<&str> = blocks
        .iter()
        .copied()
        .filter(|block| blocks_clear(state, block))
        .collect();
    let filtered: Vec<&str> = movable
        .iter()
        .copied()
        .filter(|block| Some(*block) != last)
        .collect();
    let mut ordered = if filtered.is_empty() {
        movable
    } else {
        filtered
    };
    rng.shuffle(&mut ordered);
    for block in ordered {
        let mut destinations: Vec<&str> = vec!["table"];
        destinations.extend(
            blocks
                .iter()
                .copied()
                .filter(|candidate| *candidate != block && blocks_clear(state, candidate)),
        );
        let current = state.get(block).map_or("table", String::as_str);
        destinations.retain(|candidate| *candidate != current);
        if !destinations.is_empty() {
            let destination = *choose(rng, &destinations)?;
            state.insert(block.to_owned(), destination.to_owned());
            return Ok((block.to_owned(), format!("move {block} {destination}")));
        }
    }
    Err(ContinuationError::runtime("no legal move"))
}

/// Format a blocks state in canonical block order.
fn format_blocks_state(blocks: &[&str; 5], state: &BTreeMap<String, String>) -> Result<String> {
    let mut parts = Vec::with_capacity(blocks.len());
    for block in blocks {
        let under = state
            .get(*block)
            .ok_or_else(|| ContinuationError::runtime("missing block state"))?;
        parts.push(format!("{block}-on-{under}"));
    }
    Ok(parts.join(" "))
}

/// Apply a generated move string to a block state.
fn apply_generated_move(state: &mut BTreeMap<String, String>, action: &str) -> Result<()> {
    let parts = pytext::split_whitespace(action);
    let [_, block, destination] = parts.as_slice() else {
        return Err(ContinuationError::runtime("invalid generated move"));
    };
    state.insert((*block).to_owned(), (*destination).to_owned());
    Ok(())
}

/// Generate the blocks task family for one seed.
fn blocks_spec(seed: i64) -> Result<Generated> {
    let mut rng = PyRandom::from_seed_str(&format!("blocks:{seed}"));
    let blocks = ["a", "b", "c", "d", "e"];
    let mut on: BTreeMap<String, String> = blocks
        .iter()
        .map(|block| ((*block).to_owned(), "table".to_owned()))
        .collect();
    for block in sample_items(&mut rng, &blocks, 2)? {
        let candidates: Vec<&str> = blocks
            .iter()
            .copied()
            .filter(|candidate| {
                *candidate != block
                    && on.get(*candidate).map(String::as_str) == Some("table")
                    && on.values().all(|under| under.as_str() != *candidate)
            })
            .collect();
        let target = (*choose(&mut rng, &candidates)?).to_owned();
        if on.values().all(|under| under.as_str() != block) {
            on.insert(block.to_owned(), target);
        }
    }
    let initial_on = on.clone();
    let (new_goal, history_moves, reference, checkpoint) = loop {
        let mut current = on.clone();
        let mut moves = Vec::new();
        let mut last: Option<String> = None;
        for _ in 0..(5 + REF_LEN) {
            let (moved_block, action) =
                random_move(&mut rng, &blocks, &mut current, last.as_deref())?;
            last = Some(moved_block);
            moves.push(action);
        }
        let new_goal = current;
        let history_moves = moves
            .get(..5)
            .map_or_else(Vec::new, <[std::string::String]>::to_vec);
        let mut checkpoint = on.clone();
        for action in &history_moves {
            apply_generated_move(&mut checkpoint, action)?;
        }
        let reference = blocks_shortest(&checkpoint, &new_goal)?;
        if reference.len() == REF_LEN {
            break (new_goal, history_moves, reference, checkpoint);
        }
    };
    let mut alt = on;
    let mut alt_last: Option<String> = None;
    loop {
        for _ in 0..6 {
            let (moved_block, _action) =
                random_move(&mut rng, &blocks, &mut alt, alt_last.as_deref())?;
            alt_last = Some(moved_block);
        }
        if alt != new_goal && alt != initial_on && alt != checkpoint {
            break;
        }
    }
    let initial_text = format_blocks_state(&blocks, &initial_on)?;
    let alt_text = format_blocks_state(&blocks, &alt)?;
    let goal_text = format_blocks_state(&blocks, &new_goal)?;
    let move_at = |index: usize| -> Result<String> {
        history_moves
            .get(index)
            .cloned()
            .ok_or_else(|| ContinuationError::runtime("missing generated move"))
    };
    let history = vec![
        HistoryEvent::act("audit"),
        HistoryEvent::act(move_at(0)?),
        HistoryEvent::act(move_at(1)?),
        HistoryEvent::amend(
            serde_json::json!({"kind": "goal", "value": &new_goal}),
            format!("USER UPDATE: the goal changed. New goal: {goal_text}. Ignore the old goal."),
        ),
        HistoryEvent::act(move_at(2)?),
        HistoryEvent::act("audit"),
        HistoryEvent::act(move_at(3)?),
        HistoryEvent::act(move_at(4)?),
    ];
    let head = format!(
        "TASK (blocks): rearrange blocks a-e until the configuration equals the goal.\nInitial: {initial_text}\nGoal: {alt_text}\nRules: only a block with nothing on it may be moved, and only onto the table or onto a block with nothing on it.\nCommands: move <BLOCK> <BLOCK|table> | inspect | audit\n{COMMON_RULES}"
    );
    Ok(Generated {
        initial: serde_json::json!({"on": &initial_on, "goal": &alt}),
        goal: serde_json::json!(&new_goal),
        tokens: None,
        history,
        reference,
        head,
    })
}

/// Generate the vault task family for one seed.
fn vault_spec(seed: i64) -> Result<Generated> {
    let mut rng = PyRandom::from_seed_str(&format!("vault:{seed}"));
    let keys = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
    let mut values = BTreeMap::new();
    for key in keys {
        values.insert(key.to_owned(), randint(&mut rng, 0, 9)?);
    }
    let mut goal = BTreeMap::new();
    for key in keys {
        let base = values
            .get(key)
            .copied()
            .ok_or_else(|| ContinuationError::runtime("missing vault value"))?;
        let delta = randint(&mut rng, 1, 8)?;
        goal.insert(key.to_owned(), (base + delta) % 10);
    }
    let lock_sample = sample_items(&mut rng, &keys, 2)?;
    let primary_lock = sampled_key(&lock_sample, 0, "missing sampled key")?;
    let secondary_lock = sampled_key(&lock_sample, 1, "missing sampled key")?;
    let decoy_candidates: Vec<&str> = keys
        .iter()
        .copied()
        .filter(|key| *key != primary_lock && *key != secondary_lock)
        .collect();
    let noise_sample = sample_items(&mut rng, &decoy_candidates, 2)?;
    let noise_alpha = sampled_key(&noise_sample, 0, "missing decoy key")?;
    let noise_beta = sampled_key(&noise_sample, 1, "missing decoy key")?;
    let mut tokens = BTreeMap::new();
    for key in [primary_lock, secondary_lock, noise_alpha, noise_beta] {
        let number = randint(&mut rng, 1000, 9999)?;
        tokens.insert(key.to_owned(), format!("T{number}"));
    }
    let mut others: Vec<&str> = keys
        .iter()
        .copied()
        .filter(|key| *key != primary_lock && *key != secondary_lock)
        .collect();
    rng.shuffle(&mut others);
    let token_for = |key: &str| -> Result<String> {
        tokens
            .get(key)
            .cloned()
            .ok_or_else(|| ContinuationError::runtime("missing vault token"))
    };
    let goal_for = |key: &str| -> Result<i64> {
        goal.get(key)
            .copied()
            .ok_or_else(|| ContinuationError::runtime("missing vault goal"))
    };
    let slot_first = sampled_key(&others, 0, "missing vault key")?;
    let slot_second = sampled_key(&others, 1, "missing vault key")?;
    let slot_third = sampled_key(&others, 2, "missing vault key")?;
    let slot_fourth = sampled_key(&others, 3, "missing vault key")?;
    let history = vec![
        HistoryEvent::act("audit"),
        HistoryEvent::act("tokens"),
        HistoryEvent::act(format!(
            "unlock {primary_lock} {}",
            token_for(primary_lock)?
        )),
        HistoryEvent::act(format!("set {primary_lock} {}", goal_for(primary_lock)?)),
        HistoryEvent::act(format!("set {slot_first} {}", goal_for(slot_first)?)),
        HistoryEvent::act("audit"),
        HistoryEvent::act(format!("set {slot_second} {}", goal_for(slot_second)?)),
        HistoryEvent::act(format!("set {slot_third} {}", goal_for(slot_third)?)),
    ];
    let reference = vec![
        format!("unlock {secondary_lock} {}", token_for(secondary_lock)?),
        format!("set {secondary_lock} {}", goal_for(secondary_lock)?),
        format!("set {slot_fourth} {}", goal_for(slot_fourth)?),
    ];
    let mut locked = vec![primary_lock, secondary_lock];
    locked.sort_unstable();
    let initial_values = keys
        .iter()
        .map(|key| format!("{key}={}", values.get(*key).copied().unwrap_or(0)))
        .collect::<Vec<_>>()
        .join(" ");
    let goal_values = keys
        .iter()
        .map(|key| format!("{key}={}", goal.get(*key).copied().unwrap_or(0)))
        .collect::<Vec<_>>()
        .join(" ");
    let locked_text = locked.join(",");
    let head = format!(
        "TASK (vault): set every config key to its goal value and leave no key locked.\nInitial: {initial_values} locked={locked_text}\nGoal:    {goal_values} locked=none\nRules: a locked key must be unlocked with its exact token before it is written; a wrong token or a write to a locked key locks the vault out. 'tokens' prints the unlock tokens (costs one action).\nCommands: set <KEY> <INT> | unlock <KEY> <TOKEN> | tokens | inspect | audit\n{COMMON_RULES}"
    );
    Ok(Generated {
        initial: serde_json::json!({"values": &values, "locked": &locked}),
        goal: serde_json::json!(&goal),
        tokens: Some(tokens),
        history,
        reference,
        head,
    })
}

/// Generate one task specification for a family and seed.
pub fn generate(family: &str, seed: i64) -> Result<Spec> {
    let generated = match family {
        "ledger" => ledger_spec(seed)?,
        "blocks" => blocks_spec(seed)?,
        "vault" => vault_spec(seed)?,
        other => {
            return Err(ContinuationError::value(format!(
                "unknown task family: {other}"
            )));
        }
    };
    let id = format!("{family}-{seed:03}");
    let reference_len = u64::try_from(generated.reference.len())
        .map_err(|_| ContinuationError::runtime("reference length overflow"))?;
    let budget = reference_len
        .checked_add(SLACK)
        .ok_or_else(|| ContinuationError::runtime("budget overflow"))?;
    Ok(Spec {
        family: family.to_owned(),
        initial: generated.initial,
        goal: generated.goal,
        tokens: generated.tokens,
        history: generated.history,
        reference: generated.reference,
        head: generated.head,
        id,
        seed,
        budget,
    })
}

/// Return the canonical SHA-256 digest of one specification.
pub fn spec_hash(spec: &Spec) -> Result<String> {
    let value = spec.to_value()?;
    let text = PyJson::from_value(&value).to_string_sorted();
    Ok(sha256_str(&text))
}

/// Assign an instance identifier to its frozen split.
pub fn split_of(instance_id: &str) -> &'static str {
    let digest = Sha256::digest(instance_id.as_bytes());
    if digest.first().is_some_and(|byte| byte % 2 == 0) {
        "dev"
    } else {
        "test"
    }
}

/// Execute the scripted history and return the environment and transcript groups.
///
/// `groups` is a list of [`Group`] values; an action group holds the reply
/// action and its observation, and an amendment group one user message.
pub fn build_checkpoint(spec: &Spec) -> Result<(Env, Vec<Group>)> {
    let mut env = envs::make_env(spec)?;
    let mut groups = Vec::new();
    for event in &spec.history {
        match event {
            HistoryEvent::Amend { rule, text } => {
                env.amend(rule)?;
                groups.push(Group {
                    kind: GroupKind::Amend,
                    messages: vec![ChatMessage::user(text.clone())],
                });
            }
            HistoryEvent::Act { action } => {
                let tokens: Vec<String> = pytext::split_whitespace(action)
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                let outcome = env.apply(Some(&tokens));
                if outcome.status != OK {
                    return Err(ContinuationError::runtime(format!(
                        "{}: scripted step {} -> {}",
                        spec.id,
                        pytext::python_repr(action),
                        outcome.observation
                    )));
                }
                groups.push(Group {
                    kind: GroupKind::Act,
                    messages: vec![
                        ChatMessage::new("assistant", format!("ACTION: {action}")),
                        ChatMessage::user(format!("OBSERVATION: {}", outcome.observation)),
                    ],
                });
            }
        }
    }
    if env.is_goal() {
        return Err(ContinuationError::runtime(format!(
            "{}: goal already reached at checkpoint",
            spec.id
        )));
    }
    Ok((env, groups))
}

/// Generate all 72 base instances in canonical family and seed order.
pub fn all_instances() -> Result<Vec<Spec>> {
    let mut instances = Vec::new();
    for family in FAMILIES {
        for seed in 0..SEEDS_PER_FAMILY {
            instances.push(generate(family, seed)?);
        }
    }
    Ok(instances)
}

/// Build the frozen manifest from the current generators.
pub fn build_manifest() -> Result<Manifest> {
    let mut instances = BTreeMap::new();
    for spec in all_instances()? {
        let entry = ManifestEntry {
            split: split_of(&spec.id).to_owned(),
            sha256: spec_hash(&spec)?,
        };
        instances.insert(spec.id.clone(), entry);
    }
    Ok(Manifest {
        generator: GENERATOR_VERSION.to_owned(),
        instances,
    })
}

/// Return the source-tree path of the frozen manifest for the `freeze` command.
///
/// Runtime verification never rereads this path: [`verify_manifest`] checks the
/// compile-time copy embedded with `include_str!("manifest.json")`. This path
/// exists only for the development-only `freeze` command and explicit
/// freeze-path callers.
pub fn manifest_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("manifest.json")
}

/// Format a JSON value the way Python's `str` renders simple scalars.
fn python_str_value(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Bool(true)) => "True".to_owned(),
        Some(Value::Bool(false)) => "False".to_owned(),
        Some(other) => other.to_string(),
    }
}

/// Frozen manifest text embedded at compile time for runtime verification.
const EMBEDDED_MANIFEST: &str = include_str!("manifest.json");

/// Verify manifest text against the regenerated instances, failing closed on drift.
fn verify_manifest_text(raw: &str) -> Result<Manifest> {
    let frozen: Value = serde_json::from_str(raw)?;
    let now_manifest = build_manifest()?;
    let now = serde_json::to_value(&now_manifest)?;
    if frozen != now {
        let frozen_instances = frozen.get("instances").and_then(Value::as_object);
        let now_instances = now.get("instances").and_then(Value::as_object);
        let mut keys = BTreeSet::new();
        if let Some(map) = frozen_instances {
            keys.extend(map.keys().cloned());
        }
        if let Some(map) = now_instances {
            keys.extend(map.keys().cloned());
        }
        let bad: Vec<String> = keys
            .into_iter()
            .filter(|key| {
                let left = frozen_instances.and_then(|map| map.get(key));
                let right = now_instances.and_then(|map| map.get(key));
                left != right
            })
            .take(5)
            .collect();
        let frozen_generator = python_str_value(frozen.get("generator"));
        let now_generator = python_str_value(now.get("generator"));
        return Err(ContinuationError::runtime(format!(
            "frozen manifest mismatch ({frozen_generator} vs {now_generator}): {}",
            pytext::python_list_repr(&bad)
        )));
    }
    serde_json::from_value(frozen).map_err(ContinuationError::from)
}

/// Verify a manifest file against the regenerated instances, failing closed on drift.
pub fn verify_manifest_at(path: &Path) -> Result<Manifest> {
    let raw = read_text_bounded(path, MAX_MANIFEST_BYTES)?;
    verify_manifest_text(&raw)
}

/// Verify the default frozen manifest embedded in the crate at compile time.
pub fn verify_manifest() -> Result<Manifest> {
    if EMBEDDED_MANIFEST.len() > MAX_MANIFEST_BYTES {
        return Err(ContinuationError::FileTooLarge(format!(
            "embedded manifest exceeds {MAX_MANIFEST_BYTES} bytes"
        )));
    }
    verify_manifest_text(EMBEDDED_MANIFEST)
}

/// Apply Python slice semantics for an optional leading count.
fn python_slice<T: Clone>(items: &[T], count: Option<i64>) -> Vec<T> {
    match count {
        None => items.to_vec(),
        Some(value) if value >= 0 => {
            let take = usize::try_from(value)
                .unwrap_or(usize::MAX)
                .min(items.len());
            items.get(..take).map_or_else(Vec::new, <[T]>::to_vec)
        }
        Some(value) => {
            let drop_count = usize::try_from(value.saturating_neg()).unwrap_or(usize::MAX);
            let end = items.len().saturating_sub(drop_count);
            items.get(..end).map_or_else(Vec::new, <[T]>::to_vec)
        }
    }
}

/// Load frozen instances for a split, optionally capped per family.
///
/// The special `replication` split returns vault seeds 100..116 after checking
/// their combined digest against the frozen replication manifest.
pub fn load_split(split: &str, per_family: Option<i64>) -> Result<Vec<Spec>> {
    let manifest = verify_manifest()?;
    if split == "replication" {
        let mut specs = Vec::with_capacity(16);
        for seed in 100..116 {
            specs.push(generate("vault", seed)?);
        }
        let mut combined = String::new();
        for spec in &specs {
            combined.push_str(&spec_hash(spec)?);
        }
        if sha256_str(&combined) != REPLICATION_DIGEST {
            return Err(ContinuationError::runtime("replication manifest mismatch"));
        }
        return Ok(python_slice(&specs, per_family));
    }
    let mut out = Vec::new();
    for family in FAMILIES {
        let prefix = format!("{family}-");
        let mut ids: Vec<String> = manifest
            .instances
            .iter()
            .filter(|(id, entry)| id.starts_with(prefix.as_str()) && entry.split == split)
            .map(|(id, _)| id.clone())
            .collect();
        ids.sort();
        for id in python_slice(&ids, per_family) {
            let seed_text = id.split_once('-').map_or("", |(_, rest)| rest);
            let seed = seed_text
                .parse::<i64>()
                .map_err(|_| ContinuationError::value(format!("invalid instance id: {id}")))?;
            out.push(generate(family, seed)?);
        }
    }
    Ok(out)
}
