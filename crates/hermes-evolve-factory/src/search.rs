//! Bounded search over trusted, finite policy grammars.
//!
//! Policies are integer gene vectors. The search minimizes exact mean loss,
//! then worst loss, then Hamming distance from the baseline, recording every
//! attempted evaluation and a SHA-256 commitment chain.

use std::cmp::{Ordering, Reverse};

type Proposal = (Vec<u64>, Vec<Vec<u64>>, &'static str);

use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use serde::Serialize;
use serde_json::Value;

use crate::json::{PyJson, digest_pyjson, digest_value};
use crate::pyrandom::PythonRandom;
use crate::{FactoryError, Result};

/// Supported search operator names in reference order.
pub const METHODS: [&str; 7] = [
    "random", "walk", "hill", "archive", "no_cross", "flat", "static",
];

/// One loss value: integer or finite floating-point number.
#[derive(Clone, Debug, PartialEq)]
pub enum Loss {
    /// Exact integer loss.
    Int(i128),
    /// Floating-point loss (validated finite and non-negative by search).
    Float(f64),
}

impl Loss {
    /// Reject negative or non-finite grades exactly like the reference.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Int(value) if *value < 0 => Err(FactoryError::Value("invalid grade".to_owned())),
            Self::Float(value) if !value.is_finite() || *value < 0.0 => {
                Err(FactoryError::Value("invalid grade".to_owned()))
            }
            _ => Ok(()),
        }
    }

    /// Encode as Python JSON, preserving int versus float.
    pub fn to_pyjson(&self) -> PyJson {
        match self {
            Self::Int(value) => PyJson::Int(*value),
            Self::Float(value) => PyJson::Float(*value),
        }
    }

    fn to_rational(&self) -> BigRational {
        match self {
            Self::Int(value) => BigRational::new(BigInt::from(*value), BigInt::from(1)),
            Self::Float(value) => BigRational::from_float(*value).unwrap_or_else(BigRational::zero),
        }
    }

    fn exact_cmp(&self, other: &Self) -> Ordering {
        compare_rationals(&self.to_rational(), &other.to_rational())
    }
}

impl From<i64> for Loss {
    fn from(value: i64) -> Self {
        Self::Int(i128::from(value))
    }
}

impl From<i32> for Loss {
    fn from(value: i32) -> Self {
        Self::Int(i128::from(value))
    }
}

impl From<i128> for Loss {
    fn from(value: i128) -> Self {
        Self::Int(value)
    }
}

impl From<u64> for Loss {
    fn from(value: u64) -> Self {
        Self::Int(i128::from(value))
    }
}

impl From<u32> for Loss {
    fn from(value: u32) -> Self {
        Self::Int(i128::from(value))
    }
}

impl From<usize> for Loss {
    fn from(value: usize) -> Self {
        Self::Int(i128::try_from(value).unwrap_or(i128::MAX))
    }
}

impl From<f64> for Loss {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

fn compare_rationals(left: &BigRational, right: &BigRational) -> Ordering {
    let left_scaled = left.numer().clone() * right.denom().clone();
    let right_scaled = right.numer().clone() * left.denom().clone();
    left_scaled.cmp(&right_scaled)
}

/// Search configuration mirroring the keyword arguments of `search`.
#[derive(Clone, Debug)]
pub struct SearchConfig<T> {
    /// Per-gene alphabet sizes (each at least one).
    pub radices: Vec<u64>,
    /// Starting policy genes (each below its radix).
    pub baseline: Vec<u64>,
    /// Immutable, unique task identifiers.
    pub tasks: Vec<T>,
    /// Maximum number of grade calls.
    pub budget: u64,
    /// Signed integer seed for the MT19937 stream.
    pub seed: i64,
    /// Operator name from [`METHODS`].
    pub method: String,
    /// Optional Hamming radius around the baseline.
    pub radius: Option<u64>,
}

impl<T> SearchConfig<T> {
    /// Construct an archive-method configuration without a radius bound.
    pub fn new(
        radices: Vec<u64>,
        baseline: Vec<u64>,
        tasks: Vec<T>,
        budget: u64,
        seed: i64,
    ) -> Self {
        Self {
            radices,
            baseline,
            tasks,
            budget,
            seed,
            method: "archive".to_owned(),
            radius: None,
        }
    }

    /// Set the search operator name.
    pub fn with_method(mut self, method: impl Into<String>) -> Self {
        self.method = method.into();
        self
    }

    /// Set an optional Hamming radius bound.
    pub fn with_radius(mut self, radius: Option<u64>) -> Self {
        self.radius = radius;
        self
    }
}

/// One policy evaluation row in the search history.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryRow {
    /// Proposed gene vector.
    pub genes: Vec<u64>,
    /// Parent vectors (empty for controls, samples, and enumeration).
    pub parents: Vec<Vec<u64>>,
    /// Operator label.
    pub op: String,
    /// Task indices attempted, in evaluation order.
    pub order: Vec<usize>,
    /// Losses in task-index order; `None` for the witness and unattempted rows.
    pub losses: Vec<Option<Loss>>,
    /// `scored` or `refuted`.
    pub status: String,
    /// Chained SHA-256 commitment for this row.
    pub chain: String,
}

impl HistoryRow {
    fn genes_json(genes: &[u64]) -> PyJson {
        PyJson::Array(
            genes
                .iter()
                .map(|value| PyJson::Int(i128::from(*value)))
                .collect(),
        )
    }

    fn losses_json(losses: &[Option<Loss>]) -> PyJson {
        PyJson::Array(
            losses
                .iter()
                .map(|loss| match loss {
                    Some(value) => value.to_pyjson(),
                    None => PyJson::Null,
                })
                .collect(),
        )
    }

    /// Encode the row as a Python JSON object without its chain field.
    pub fn to_pyjson_without_chain(&self) -> PyJson {
        let parents = PyJson::Array(
            self.parents
                .iter()
                .map(|parent| Self::genes_json(parent))
                .collect(),
        );
        let order = PyJson::Array(
            self.order
                .iter()
                .map(|index| PyJson::Int(i128::try_from(*index).unwrap_or(i128::MAX)))
                .collect(),
        );
        PyJson::object(vec![
            ("genes", Self::genes_json(&self.genes)),
            ("parents", parents),
            ("op", PyJson::String(self.op.clone())),
            ("order", order),
            ("losses", Self::losses_json(&self.losses)),
            ("status", PyJson::String(self.status.clone())),
        ])
    }

    /// Encode the row as a Python JSON object including its chain field.
    pub fn to_pyjson(&self) -> PyJson {
        let parents = PyJson::Array(
            self.parents
                .iter()
                .map(|parent| Self::genes_json(parent))
                .collect(),
        );
        let order = PyJson::Array(
            self.order
                .iter()
                .map(|index| PyJson::Int(i128::try_from(*index).unwrap_or(i128::MAX)))
                .collect(),
        );
        PyJson::object(vec![
            ("genes", Self::genes_json(&self.genes)),
            ("parents", parents),
            ("op", PyJson::String(self.op.clone())),
            ("order", order),
            ("losses", Self::losses_json(&self.losses)),
            ("status", PyJson::String(self.status.clone())),
            ("chain", PyJson::String(self.chain.clone())),
        ])
    }

    /// Convert the row into a `serde_json` value.
    pub fn to_value(&self) -> Result<Value> {
        self.to_pyjson().to_value()
    }
}

/// Search outcome mirroring the reference record dictionary.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchResult {
    /// Best policy found (baseline if nothing improved).
    pub winner: Vec<u64>,
    /// Number of grade calls consumed, including refutations.
    pub calls: u64,
    /// Every attempted policy row in order.
    pub history: Vec<HistoryRow>,
    /// Number of archive niches populated.
    pub niches: usize,
    /// `exhaustive` or `budget`.
    pub stop: String,
    /// Final SHA-256 chain commitment.
    pub commitment: String,
}

impl SearchResult {
    /// Encode the result as a Python JSON object.
    pub fn to_pyjson(&self) -> PyJson {
        let history = PyJson::Array(self.history.iter().map(HistoryRow::to_pyjson).collect());
        PyJson::object(vec![
            ("winner", HistoryRow::genes_json(&self.winner)),
            ("calls", PyJson::Int(i128::from(self.calls))),
            ("history", history),
            (
                "niches",
                PyJson::Int(i128::try_from(self.niches).unwrap_or(i128::MAX)),
            ),
            ("stop", PyJson::String(self.stop.clone())),
            ("commitment", PyJson::String(self.commitment.clone())),
        ])
    }

    /// Convert the record into a `serde_json` value.
    pub fn to_value(&self) -> Result<Value> {
        self.to_pyjson().to_value()
    }

    /// SHA-256 digest of the full record JSON.
    pub fn digest(&self) -> Result<String> {
        digest_pyjson(&self.to_pyjson())
    }
}

/// Minimize mean loss over a bounded policy grammar.
///
/// The grader returns `Ok(None)` for a witnessed contract violation and
/// `Ok(Some(loss))` for a scored task; errors abort exactly like Python
/// exceptions.
pub fn search<T, F>(mut grade: F, config: &SearchConfig<T>) -> Result<SearchResult>
where
    T: Clone + Eq + std::hash::Hash + Serialize,
    F: FnMut(&[u64], &T) -> Result<Option<Loss>>,
{
    validate_contract(config)?;
    let task_count = u64::try_from(config.tasks.len()).unwrap_or(u64::MAX);
    let mut space = 1_u64;
    for radix in &config.radices {
        space = space.checked_mul(*radix).ok_or_else(|| {
            FactoryError::Value("search space exceeds supported range".to_owned())
        })?;
    }
    let task_json = config
        .tasks
        .iter()
        .map(|task| {
            serde_json::to_value(task)
                .map(|value| PyJson::from_value(&value))
                .map_err(FactoryError::Json)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut config_array = vec![
        PyJson::Array(
            config
                .radices
                .iter()
                .map(|value| PyJson::Int(i128::from(*value)))
                .collect(),
        ),
        PyJson::Array(
            config
                .baseline
                .iter()
                .map(|value| PyJson::Int(i128::from(*value)))
                .collect(),
        ),
        PyJson::Array(task_json),
        PyJson::Int(i128::from(config.budget)),
        PyJson::Int(i128::from(config.seed)),
        PyJson::String(config.method.clone()),
    ];
    if let Some(radius) = config.radius {
        config_array.push(PyJson::Int(i128::from(radius)));
    }
    let chain = digest_pyjson(&PyJson::Array(config_array))?;

    let mutable: Vec<usize> = config
        .radices
        .iter()
        .enumerate()
        .filter(|(_, radix)| **radix > 1)
        .map(|(index, _)| index)
        .collect();
    let mut effective_radius = None;
    if let Some(requested) = config.radius {
        let mutable_len = u64::try_from(mutable.len()).unwrap_or(u64::MAX);
        let clamped = requested.min(mutable_len);
        let radius_usize = usize::try_from(clamped).unwrap_or(usize::MAX);
        let mut counts = vec![0_u64; radius_usize.saturating_add(1)];
        counts[0] = 1;
        for &index in &mutable {
            let factor = config.radices[index] - 1;
            for k in (1..=radius_usize).rev() {
                let add = counts[k - 1].checked_mul(factor).ok_or_else(|| {
                    FactoryError::Value("search space exceeds supported range".to_owned())
                })?;
                counts[k] = counts[k].checked_add(add).ok_or_else(|| {
                    FactoryError::Value("search space exceeds supported range".to_owned())
                })?;
            }
        }
        space = counts
            .iter()
            .try_fold(0_u64, |total, value| total.checked_add(*value))
            .ok_or_else(|| {
                FactoryError::Value("search space exceeds supported range".to_owned())
            })?;
        effective_radius = Some(radius_usize);
    }

    let mut state = Searcher {
        radices: &config.radices,
        baseline: &config.baseline,
        method: &config.method,
        radius: effective_radius,
        mutable,
        space,
        rng: PythonRandom::from_seed(config.seed),
        archive: Vec::new(),
        archive_index: HashMap::new(),
        seen: HashSet::new(),
        cursor: 0,
        fallback_cursor: 0,
        winner: config.baseline.clone(),
        last: config.baseline.clone(),
        chain,
        has_history: false,
    };
    let mut calls = 0_u64;
    let mut failures = vec![0_u64; config.tasks.len()];
    let mut history = Vec::new();
    let mut reference: Option<Vec<Loss>> = None;
    let mut best: Option<Rank> = None;

    while u64::try_from(state.seen.len()).unwrap_or(u64::MAX) < state.space
        && config.budget.saturating_sub(calls) >= task_count
    {
        let (policy, parents, op) = state.propose()?;
        state.seen.insert(policy.clone());
        let mut losses: Vec<Option<Loss>> = vec![None; config.tasks.len()];
        let mut checked = Vec::new();
        let mut order: Vec<usize> = (0..config.tasks.len()).collect();
        order.sort_by_key(|&index| Reverse(failures[index]));
        let mut refuted = false;
        for index in order {
            calls = calls.saturating_add(1);
            checked.push(index);
            match grade(&policy, &config.tasks[index])? {
                None => {
                    if policy.as_slice() == config.baseline.as_slice() {
                        return Err(FactoryError::Value("invalid baseline".to_owned()));
                    }
                    if config.method != "static" {
                        failures[index] = failures[index].saturating_add(1);
                    }
                    refuted = true;
                    break;
                }
                Some(loss) => {
                    loss.validate()?;
                    losses[index] = Some(loss);
                }
            }
        }
        if !refuted {
            let losses_vec: Vec<Loss> =
                losses.iter().filter_map(std::clone::Clone::clone).collect();
            if policy.as_slice() == config.baseline.as_slice() {
                reference = Some(losses_vec.clone());
            }
            let reference_vec = reference
                .as_ref()
                .ok_or_else(|| FactoryError::Value("invalid baseline".to_owned()))?;
            let mut niche_indices = Vec::new();
            for (index, (value, reference_value)) in
                losses_vec.iter().zip(reference_vec.iter()).enumerate()
            {
                if value.exact_cmp(reference_value) == Ordering::Less {
                    niche_indices.push(index);
                }
            }
            state.last.clone_from(&policy);
            let mut total = BigRational::zero();
            let mut max_loss: Option<BigRational> = None;
            for value in &losses_vec {
                let rational = value.to_rational();
                total += rational.clone();
                if max_loss.as_ref().is_none_or(|current| {
                    compare_rationals(&rational, current) == Ordering::Greater
                }) {
                    max_loss = Some(rational);
                }
            }
            let max_loss = max_loss.unwrap_or_else(BigRational::zero);
            let hamming = policy
                .iter()
                .zip(config.baseline.iter())
                .filter(|(left, right)| left != right)
                .count();
            let rank = Rank {
                total,
                max_loss,
                hamming,
            };
            if best
                .as_ref()
                .is_none_or(|current| rank_less(&rank, current))
            {
                best = Some(rank.clone());
                state.winner.clone_from(&policy);
            }
            let key = if config.method == "flat" {
                ArchiveKey::Flat(policy.clone())
            } else {
                ArchiveKey::Tasks(niche_indices)
            };
            if let Some(index) = state.archive_index.get(&key).copied() {
                if rank_less(&rank, &state.archive[index].rank) {
                    state.archive[index] = ArchiveEntry {
                        rank,
                        policy: policy.clone(),
                    };
                }
            } else {
                let index = state.archive.len();
                state.archive.push(ArchiveEntry {
                    rank,
                    policy: policy.clone(),
                });
                state.archive_index.insert(key, index);
            }
        }
        let status = if losses.iter().any(std::option::Option::is_none) {
            "refuted"
        } else {
            "scored"
        };
        let mut row = HistoryRow {
            genes: policy,
            parents,
            op: op.to_owned(),
            order: checked,
            losses,
            status: status.to_owned(),
            chain: String::new(),
        };
        let row_json = row.to_pyjson_without_chain();
        let next_chain = digest_pyjson(&PyJson::Array(vec![
            PyJson::String(state.chain.clone()),
            row_json,
        ]))?;
        row.chain.clone_from(&next_chain);
        state.chain = next_chain;
        state.has_history = true;
        history.push(row);
    }

    let exhaustive = u64::try_from(state.seen.len()).unwrap_or(u64::MAX) == state.space;
    Ok(SearchResult {
        winner: state.winner,
        calls,
        history,
        niches: state.archive.len(),
        stop: if exhaustive { "exhaustive" } else { "budget" }.to_owned(),
        commitment: state.chain,
    })
}

/// Recompute a search and compare its canonical digest with `record`.
///
/// Hashes detect drift against a trusted copy; they are not signatures.
pub fn replay<T, F>(record: &Value, grade: F, config: &SearchConfig<T>) -> Result<()>
where
    T: Clone + Eq + std::hash::Hash + Serialize,
    F: FnMut(&[u64], &T) -> Result<Option<Loss>>,
{
    let result = search(grade, config)?;
    let expected = digest_value(record)?;
    let actual = digest_pyjson(&result.to_pyjson())?;
    if expected != actual {
        return Err(FactoryError::Value("replay mismatch".to_owned()));
    }
    Ok(())
}

/// Recompute a search and compare it with a typed result record.
pub fn replay_result<T, F>(record: &SearchResult, grade: F, config: &SearchConfig<T>) -> Result<()>
where
    T: Clone + Eq + std::hash::Hash + Serialize,
    F: FnMut(&[u64], &T) -> Result<Option<Loss>>,
{
    let result = search(grade, config)?;
    if digest_pyjson(&result.to_pyjson())? != digest_pyjson(&record.to_pyjson())? {
        return Err(FactoryError::Value("replay mismatch".to_owned()));
    }
    Ok(())
}

fn validate_contract<T: Eq + std::hash::Hash>(config: &SearchConfig<T>) -> Result<()> {
    let invalid = || FactoryError::Value("invalid search contract".to_owned());
    if config.radices.is_empty()
        || config.radices.len() != config.baseline.len()
        || config.tasks.is_empty()
        || config.radices.iter().any(|radix| *radix < 1)
        || config
            .baseline
            .iter()
            .zip(config.radices.iter())
            .any(|(value, radix)| value >= radix)
        || config.budget < u64::try_from(config.tasks.len()).unwrap_or(u64::MAX)
        || !METHODS.contains(&config.method.as_str())
    {
        return Err(invalid());
    }
    let mut unique = HashSet::new();
    for task in &config.tasks {
        if !unique.insert(task) {
            return Err(invalid());
        }
    }
    if let Some(radius) = config.radius
        && radius < 1
    {
        return Err(FactoryError::Value("invalid radius".to_owned()));
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Rank {
    total: BigRational,
    max_loss: BigRational,
    hamming: usize,
}

fn rank_less(left: &Rank, right: &Rank) -> bool {
    match compare_rationals(&left.total, &right.total) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match compare_rationals(&left.max_loss, &right.max_loss) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => left.hamming < right.hamming,
        },
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ArchiveKey {
    Tasks(Vec<usize>),
    Flat(Vec<u64>),
}

#[derive(Clone, Debug)]
struct ArchiveEntry {
    rank: Rank,
    policy: Vec<u64>,
}

struct Searcher<'a> {
    radices: &'a [u64],
    baseline: &'a [u64],
    method: &'a str,
    radius: Option<usize>,
    mutable: Vec<usize>,
    space: u64,
    rng: PythonRandom,
    archive: Vec<ArchiveEntry>,
    archive_index: HashMap<ArchiveKey, usize>,
    seen: HashSet<Vec<u64>>,
    cursor: u64,
    fallback_cursor: u64,
    winner: Vec<u64>,
    last: Vec<u64>,
    chain: String,
    has_history: bool,
}

impl Searcher<'_> {
    fn decode(&self, index: u64) -> Vec<u64> {
        let mut value = index;
        let mut genes = Vec::with_capacity(self.radices.len());
        for radix in self.radices {
            genes.push(value % *radix);
            value /= *radix;
        }
        genes
    }

    fn propose(&mut self) -> Result<Proposal> {
        if !self.has_history {
            return Ok((self.baseline.to_vec(), Vec::new(), "control"));
        }
        for _ in 0..32 {
            let global = self.method == "random" || self.rng.random() < 0.2;
            let (child, parents, operator);
            if global {
                if self.radius.is_none() {
                    let space = self.space;
                    let index = self.rng.randrange(space)?;
                    child = self.decode(index);
                } else {
                    let radius = self.radius.unwrap_or(1);
                    let radius_u64 = u64::try_from(radius).unwrap_or(u64::MAX);
                    let k_raw = self.rng.randint(1, radius_u64)?;
                    let k = usize::try_from(k_raw).unwrap_or(usize::MAX);
                    let mutable_len = self.mutable.len();
                    let positions = self.rng.sample_indices(mutable_len, k)?;
                    let mut sampled = self.baseline.to_vec();
                    for position in positions {
                        let gene_index = self.mutable[position];
                        let radix = self.radices[gene_index];
                        let offset = self.rng.randrange_one_to(radix)?;
                        sampled[gene_index] = u64::try_from(
                            (u128::from(sampled[gene_index]) + u128::from(offset))
                                % u128::from(radix),
                        )
                        .unwrap_or(0);
                    }
                    child = sampled;
                }
                parents = Vec::new();
                operator = "sample";
            } else {
                let parent = match self.method {
                    "walk" => self.last.clone(),
                    "hill" => self.winner.clone(),
                    _ => {
                        let archive_len = self.archive.len();
                        let index = self.rng.choice_index(archive_len)?;
                        self.archive[index].policy.clone()
                    }
                };
                let mut parent_list = vec![parent.clone()];
                let can_cross =
                    matches!(self.method, "archive" | "flat" | "static") && self.archive.len() > 1;
                if can_cross && self.rng.random() < 0.4 {
                    let archive_len = self.archive.len();
                    let second_index = self.rng.choice_index(archive_len)?;
                    let second = self.archive[second_index].policy.clone();
                    parent_list.push(second.clone());
                    let mut crossed = Vec::with_capacity(parent.len());
                    for position in 0..parent.len() {
                        let pick = self.rng.randbelow(2)?;
                        if pick == 0 {
                            crossed.push(parent[position]);
                        } else {
                            crossed.push(second[position]);
                        }
                    }
                    child = crossed;
                    operator = "cross";
                } else {
                    let radix_len = self.radices.len();
                    let gene_index = self.rng.choice_index(radix_len)?;
                    let radix = self.radices[gene_index];
                    let value = self.rng.randrange(radix)?;
                    let mut mutated = parent;
                    mutated[gene_index] = value;
                    child = mutated;
                    operator = "mutate";
                }
                parents = parent_list;
            }
            if let Some(radius) = self.radius {
                let distance = child
                    .iter()
                    .zip(self.baseline.iter())
                    .filter(|(left, right)| left != right)
                    .count();
                if distance > radius {
                    continue;
                }
            }
            if !self.seen.contains(&child) {
                return Ok((child, parents, operator));
            }
        }
        if let Some(radius) = self.radius {
            let mut cursor = self.fallback_cursor;
            let child = next_unseen_neighbor(
                &self.seen,
                &self.mutable,
                self.baseline,
                self.radices,
                radius,
                &mut cursor,
            )?;
            self.fallback_cursor = cursor;
            return Ok((child, Vec::new(), "enumerate"));
        }
        loop {
            let candidate = self.decode(self.cursor);
            if !self.seen.contains(&candidate) {
                return Ok((candidate, Vec::new(), "enumerate"));
            }
            self.cursor = self.cursor.saturating_add(1);
        }
    }
}

fn apply_offsets(
    indices: &[usize],
    offsets: &[u64],
    baseline: &[u64],
    radices: &[u64],
) -> Vec<u64> {
    let mut genes = baseline.to_vec();
    for (&index, &offset) in indices.iter().zip(offsets.iter()) {
        let radix = radices[index];
        genes[index] =
            u64::try_from((u128::from(genes[index]) + u128::from(offset)) % u128::from(radix))
                .unwrap_or(0);
    }
    genes
}

fn scan_offsets(
    indices: &[usize],
    offsets: &mut [u64],
    position: usize,
    radices: &[u64],
    baseline: &[u64],
    seen: &HashSet<Vec<u64>>,
    start: u64,
    visited: &mut u64,
) -> Option<Vec<u64>> {
    if position == indices.len() {
        let order = *visited;
        *visited = (*visited).saturating_add(1);
        if order < start {
            return None;
        }
        let child = apply_offsets(indices, offsets, baseline, radices);
        return if seen.contains(&child) {
            None
        } else {
            Some(child)
        };
    }
    let radix = radices[indices[position]];
    for step in 1..radix {
        offsets[position] = step;
        if let Some(found) = scan_offsets(
            indices,
            &mut *offsets,
            position + 1,
            radices,
            baseline,
            seen,
            start,
            &mut *visited,
        ) {
            return Some(found);
        }
    }
    None
}

fn advance_combination(combination: &mut [usize], population: usize) -> bool {
    let k = combination.len();
    if k == 0 {
        return false;
    }
    let mut index = k;
    while index > 0 {
        index -= 1;
        if combination[index] != index + population - k {
            combination[index] += 1;
            for position in (index + 1)..k {
                combination[position] = combination[position - 1] + 1;
            }
            return true;
        }
    }
    false
}

fn next_unseen_neighbor(
    seen: &HashSet<Vec<u64>>,
    mutable: &[usize],
    baseline: &[u64],
    radices: &[u64],
    radius: usize,
    cursor: &mut u64,
) -> Result<Vec<u64>> {
    let start = *cursor;
    let mut visited = 0_u64;
    let population = mutable.len();
    for size in 1..=radius.min(population) {
        let mut combination: Vec<usize> = (0..size).collect();
        loop {
            let indices: Vec<usize> = combination
                .iter()
                .map(|position| mutable[*position])
                .collect();
            let mut offsets = vec![1_u64; size];
            if let Some(found) = scan_offsets(
                &indices,
                &mut offsets,
                0,
                radices,
                baseline,
                seen,
                start,
                &mut visited,
            ) {
                *cursor = visited;
                return Ok(found);
            }
            if !advance_combination(&mut combination, population) {
                break;
            }
        }
    }
    *cursor = visited;
    Err(FactoryError::Value(
        "no unseen neighbor available".to_owned(),
    ))
}
