//! Select equal-cost fixture transformations on development faults only.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::bits::BitSet;
use crate::error::Result;
use crate::value::{exact_u64, has_content, invalid};

/// Maximum number of transformation rows accepted in one witness panel.
pub const MAX_WITNESS_ROWS: usize = 1_024;
/// Maximum number of swap rounds accepted during witness refinement.
pub const MAX_WITNESS_ROUNDS: usize = 64;

/// Validate a boolean fault panel and return masks plus the fault width.
fn coverage(rows: &Value) -> Result<(BTreeMap<String, BitSet>, usize)> {
    let message = "expected a nonempty panel";
    let Some(object) = rows.as_object() else {
        return invalid(message);
    };
    if object.is_empty() {
        return invalid(message);
    }
    if object.len() > MAX_WITNESS_ROWS {
        return invalid("expected a panel within witness row limit");
    }
    let mut remaining: BTreeMap<String, BitSet> = BTreeMap::new();
    let mut width: Option<usize> = None;
    for (name, hits_value) in object {
        if !has_content(name) {
            return invalid("expected named transformations");
        }
        let Some(hits) = hits_value.as_array() else {
            return invalid("expected complete boolean observations");
        };
        if hits.is_empty() {
            return invalid("expected complete boolean observations");
        }
        let mut mask = BitSet::new(hits.len());
        for (index, hit) in hits.iter().enumerate() {
            let Some(flag) = hit.as_bool() else {
                return invalid("expected complete boolean observations");
            };
            if flag {
                mask.set(index);
            }
        }
        if let Some(expected) = width
            && hits.len() != expected
        {
            return invalid("inconsistent fault count");
        }
        width = Some(hits.len());
        remaining.insert(name.clone(), mask);
    }
    Ok((remaining, width.unwrap_or(0)))
}

/// Greedily cover new fault columns; ties go to the lexically first name.
pub fn select(rows: &Value, budget: &Value) -> Result<Vec<String>> {
    let message = "expected a positive budget";
    let budget = exact_u64(budget, message)?;
    if budget < 1 {
        return invalid(message);
    }
    let budget = usize::try_from(budget).map_err(|_| {
        crate::error::InstrumentsError::Value("budget exceeds the supported range".to_owned())
    })?;
    let (map, width) = coverage(rows)?;
    let mut remaining: Vec<(String, BitSet)> = map.into_iter().collect();
    let mut covered = BitSet::new(width);
    let mut chosen = Vec::new();
    while !remaining.is_empty() && chosen.len() < budget {
        let mut best: Option<(usize, String)> = None;
        for (name, mask) in &remaining {
            let gain = mask.and_not(&covered).count_ones();
            if gain == 0 {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((best_gain, best_name)) => {
                    gain > *best_gain || (gain == *best_gain && name < best_name)
                }
            };
            if replace {
                best = Some((gain, name.clone()));
            }
        }
        let Some((_, best_name)) = best else {
            break;
        };
        let Some(index) = remaining.iter().position(|(name, _)| name == &best_name) else {
            break;
        };
        let (name, mask) = remaining.remove(index);
        covered.union_assign(&mask);
        chosen.push(name);
    }
    Ok(chosen)
}

/// Compare swap candidates by the reference tuple `(-gain, new, old)`.
fn better_swap(
    candidate: &(i128, String, String),
    current: Option<&(i128, String, String)>,
) -> bool {
    match current {
        None => true,
        Some(existing) => candidate < existing,
    }
}

/// Swap one template at a time, keeping all hits and gaining at least one.
pub fn refine(rows: &Value, baseline: &Value) -> Result<Vec<String>> {
    let (hits, width) = coverage(rows)?;
    let message = "expected distinct baseline names from the panel";
    let Some(baseline_items) = baseline.as_array() else {
        return invalid(message);
    };
    if baseline_items.is_empty() {
        return invalid(message);
    }
    let mut chosen: Vec<String> = Vec::with_capacity(baseline_items.len());
    let mut seen = BTreeSet::new();
    for item in baseline_items {
        let Some(name) = item.as_str() else {
            return invalid(message);
        };
        if !hits.contains_key(name) || !seen.insert(name.to_owned()) {
            return invalid(message);
        }
        chosen.push(name.to_owned());
    }
    let mut rounds = 0_usize;
    loop {
        let mut covered = BitSet::new(width);
        let mut shared = BitSet::new(width);
        for name in &chosen {
            let Some(mask) = hits.get(name) else {
                continue;
            };
            let overlap = covered.intersection(mask);
            shared.union_assign(&overlap);
            covered.union_assign(mask);
        }
        let mut best: Option<(i128, String, String)> = None;
        for (new_name, new_mask) in &hits {
            if seen.contains(new_name) {
                continue;
            }
            let raw_gain = new_mask.and_not(&covered).count_ones();
            if raw_gain == 0 {
                continue;
            }
            let gain = i128::try_from(raw_gain).unwrap_or(i128::MAX);
            for old_name in &chosen {
                let Some(old_mask) = hits.get(old_name) else {
                    continue;
                };
                let exclusive = old_mask.and_not(&shared).and_not(new_mask);
                if !exclusive.is_empty() {
                    continue;
                }
                let swap = (-gain, new_name.clone(), old_name.clone());
                if better_swap(&swap, best.as_ref()) {
                    best = Some(swap);
                }
            }
        }
        let Some((_, new_name, old_name)) = best else {
            return Ok(chosen);
        };
        if rounds >= MAX_WITNESS_ROUNDS {
            return invalid("witness refinement exceeded maximum rounds");
        }
        if let Some(position) = chosen.iter().position(|name| name == &old_name)
            && let Some(slot) = chosen.get_mut(position)
        {
            *slot = new_name;
        }
        rounds = rounds.saturating_add(1);
        seen = chosen.iter().cloned().collect();
    }
}
