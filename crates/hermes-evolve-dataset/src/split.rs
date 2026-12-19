//! Deterministic, group-aware train/val/holdout splitting and group linking.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_core::pyrand::PyRandom;

use crate::audit::{NEAR_DUPLICATE_THRESHOLD, case_references_in, normalized_input, tokenize};
use crate::error::Result;
use crate::types::{DatasetSplit, EvalExample};

/// Default fraction of examples assigned to train.
pub const DEFAULT_TRAIN_RATIO: f64 = 0.5;
/// Default fraction of examples assigned to val.
pub const DEFAULT_VAL_RATIO: f64 = 0.25;

/// Deterministically split examples into train, val, and holdout partitions.
///
/// Examples with the same non-empty `group` always land in the same split.
/// Groups are shuffled with a seeded generator, the first three shuffled groups
/// seed train, val, and holdout so each is non-empty when at least three groups
/// exist, and every remaining group goes to the split furthest below its target
/// size. Ties prefer the earlier split in train, val, holdout order.
pub fn split_examples(
    examples: &[EvalExample],
    train_ratio: f64,
    val_ratio: f64,
    seed: i64,
) -> DatasetSplit {
    let mut groups: BTreeMap<String, Vec<EvalExample>> = BTreeMap::new();
    for (index, example) in examples.iter().enumerate() {
        let key = example.group_key(index);
        groups
            .entry(key)
            .or_default()
            .push(EvalExample::clone(example));
    }

    let mut ordered: Vec<Vec<EvalExample>> = groups.into_values().collect();
    let mut rng = PyRandom::from_seed_i64(seed);
    rng.shuffle(&mut ordered);
    ordered.sort_by_key(|group| Reverse(group.len()));

    let mut splits = DatasetSplit::default();
    let holdout_ratio = (1.0 - train_ratio - val_ratio).max(0.0);
    let targets = [
        target_count(examples.len(), train_ratio),
        target_count(examples.len(), val_ratio),
        target_count(examples.len(), holdout_ratio),
    ];

    for (slot, group) in ordered.iter().take(3).enumerate() {
        let destination = match slot {
            0 => &mut splits.train,
            1 => &mut splits.val,
            _ => &mut splits.holdout,
        };
        destination.extend(group.iter().cloned());
    }

    for group in ordered.iter().skip(3) {
        let mut best_index = 0usize;
        let mut best_deficit = deficit(targets[0], splits.train.len());
        let val_deficit = deficit(targets[1], splits.val.len());
        if val_deficit > best_deficit {
            best_deficit = val_deficit;
            best_index = 1;
        }
        let holdout_deficit = deficit(targets[2], splits.holdout.len());
        if holdout_deficit > best_deficit {
            best_index = 2;
        }
        let destination = match best_index {
            0 => &mut splits.train,
            1 => &mut splits.val,
            _ => &mut splits.holdout,
        };
        destination.extend(group.iter().cloned());
    }
    splits
}

/// Split examples with the default 50/25/25 ratios.
pub fn split_examples_default(examples: &[EvalExample], seed: i64) -> DatasetSplit {
    split_examples(examples, DEFAULT_TRAIN_RATIO, DEFAULT_VAL_RATIO, seed)
}

/// Return copies whose `group` ties together cases that would leak.
///
/// Cases are linked when they share an explicit group, have the same
/// normalized input, are near-duplicates at `threshold`, or one case's input
/// mentions another case identifier. Pass `None` to skip fuzzy near-duplicate
/// links.
pub fn link_related(examples: &[EvalExample], threshold: Option<f64>) -> Result<Vec<EvalExample>> {
    let mut parent: Vec<usize> = (0..examples.len()).collect();
    let mut first: BTreeMap<(char, String), usize> = BTreeMap::new();
    for (index, example) in examples.iter().enumerate() {
        if !example.group.is_empty() {
            let key = ('g', example.group.clone());
            if let Some(&first_index) = first.get(&key) {
                union(&mut parent, first_index, index);
            } else {
                first.insert(key, index);
            }
        }
        let key = ('t', normalized_input(&example.task_input));
        if let Some(&first_index) = first.get(&key) {
            union(&mut parent, first_index, index);
        } else {
            first.insert(key, index);
        }
    }
    if let Some(limit) = threshold {
        let tokens: Vec<BTreeSet<String>> = examples
            .iter()
            .map(|example| tokenize(&example.task_input))
            .collect();
        crate::audit::visit_near_pairs(&tokens, limit, |first_index, second_index, _| {
            union(&mut parent, first_index, second_index);
        })?;
    }
    let refs: Vec<&EvalExample> = examples.iter().collect();
    for (first_index, second_index) in case_references_in(&refs) {
        union(&mut parent, first_index, second_index);
    }

    let mut component_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for index in 0..examples.len() {
        let root = find(&mut parent, index);
        component_members.entry(root).or_default().push(index);
    }
    let reserved: BTreeSet<String> = examples
        .iter()
        .filter(|example| !example.group.is_empty())
        .map(|example| example.group.clone())
        .collect();
    let mut component_names: BTreeMap<usize, String> = BTreeMap::new();
    let mut output = Vec::with_capacity(examples.len());
    for (index, example) in examples.iter().enumerate() {
        let root = find(&mut parent, index);
        if component_members.get(&root).map_or(0, Vec::len) > 1 {
            let name = component_names.entry(root).or_insert_with(|| {
                let explicit: BTreeSet<String> =
                    component_members
                        .get(&root)
                        .map_or_else(BTreeSet::new, |indices| {
                            indices
                                .iter()
                                .filter(|&&member_index| !examples[member_index].group.is_empty())
                                .map(|&member_index| examples[member_index].group.clone())
                                .collect()
                        });
                if explicit.len() == 1 {
                    explicit.into_iter().next().unwrap_or_default()
                } else {
                    let mut generated = format!("linked:{root}");
                    while reserved.contains(&generated) {
                        generated.push(':');
                    }
                    generated
                }
            });
            let mut linked = EvalExample::clone(example);
            linked.group.clone_from(name);
            output.push(linked);
        } else {
            output.push(EvalExample::clone(example));
        }
    }
    Ok(output)
}

/// Link related examples using the default near-duplicate threshold.
pub fn link_related_default(examples: &[EvalExample]) -> Vec<EvalExample> {
    link_related(examples, Some(NEAR_DUPLICATE_THRESHOLD)).unwrap_or_else(|_| examples.to_vec())
}

#[allow(clippy::cast_precision_loss)]
fn target_count(total: usize, ratio: f64) -> f64 {
    total as f64 * ratio
}

#[allow(clippy::cast_precision_loss)]
fn deficit(target: f64, count: usize) -> f64 {
    target - count as f64
}

fn find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn union(parent: &mut [usize], first: usize, second: usize) {
    let first_root = find(parent, first);
    let second_root = find(parent, second);
    if first_root != second_root {
        let high = first_root.max(second_root);
        let low = first_root.min(second_root);
        parent[high] = low;
    }
}
