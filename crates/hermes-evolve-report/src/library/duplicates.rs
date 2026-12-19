//! Exact and near-duplicate detection across a skill library.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{ReportError, Result};
use crate::library::types::{DuplicateReport, NearDuplicate, SameNameGroup, SkillEntry};

/// Number of words in each body shingle.
const SHINGLE_WORDS: usize = 5;
/// Default similarity threshold for reporting near duplicates.
const DEFAULT_THRESHOLD: f64 = 0.6;
/// Default maximum document frequency for indexed shingles.
const DEFAULT_MAX_DF: usize = 25;
/// Maximum inverted-index shingle postings stored while indexing one library.
pub const MAX_SHINGLE_POSTINGS: usize = 1_000_000;
/// Maximum distinct candidate body pairs collected for near-duplicate scoring.
pub const MAX_CANDIDATE_PAIRS: usize = 250_000;
/// Maximum candidate body pairs scored for near-duplicate similarity.
pub const MAX_PAIR_COMPARISONS: usize = 2_000_000;

/// Report exact and near duplicates across the library.
pub fn duplicate_report(skills: &[SkillEntry]) -> Result<DuplicateReport> {
    duplicate_report_with(skills, DEFAULT_THRESHOLD, DEFAULT_MAX_DF)
}

/// Report duplicates with an explicit similarity threshold and document cap.
///
/// Near duplicates use 5-word shingle Jaccard similarity on bodies. Candidate
/// pairs come from an inverted index whose shingles occur in at most `max_df`
/// distinct bodies, so shared boilerplate cannot make comparison quadratic.
/// Indexing fails closed when the shingle posting, candidate pair, or pair
/// comparison caps are exceeded.
pub fn duplicate_report_with(
    skills: &[SkillEntry],
    threshold: f64,
    max_df: usize,
) -> Result<DuplicateReport> {
    if !threshold.is_finite() {
        return Err(ReportError::value("similarity threshold must be finite"));
    }
    let (exact_body, same_name) = group_exact_and_names(skills);
    let representatives = representative_entries(skills);
    let shingle_sets: Vec<BTreeSet<String>> = representatives
        .iter()
        .map(|entry| body_shingles(&entry.body))
        .collect();
    let pairs = candidate_pairs(&shingle_sets, max_df)?;
    let near_body = near_duplicates(&representatives, &shingle_sets, &pairs, threshold)?;
    Ok(DuplicateReport {
        exact_body,
        same_name,
        near_body,
        candidate_pairs: pairs.len(),
    })
}

/// Group skills by stripped-body digest and case-folded name.
fn group_exact_and_names(skills: &[SkillEntry]) -> (Vec<Vec<String>>, Vec<SameNameGroup>) {
    let mut exact: Vec<(String, Vec<String>)> = Vec::new();
    let mut exact_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut name_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in skills {
        if let Some(&position) = exact_index.get(&entry.body_sha256) {
            if let Some((_, paths)) = exact.get_mut(position) {
                paths.push(entry.path.clone());
            }
        } else {
            exact_index.insert(entry.body_sha256.clone(), exact.len());
            exact.push((entry.body_sha256.clone(), vec![entry.path.clone()]));
        }
        if !entry.name.is_empty() {
            name_groups
                .entry(entry.name.to_lowercase())
                .or_default()
                .push(entry.path.clone());
        }
    }
    let mut exact_body: Vec<Vec<String>> = Vec::new();
    for (_, mut paths) in exact {
        if paths.len() > 1 {
            paths.sort();
            exact_body.push(paths);
        }
    }
    let mut same_name: Vec<SameNameGroup> = Vec::new();
    for (name, mut paths) in name_groups {
        if paths.len() > 1 {
            paths.sort();
            same_name.push(SameNameGroup { name, paths });
        }
    }
    (exact_body, same_name)
}

/// Select the first skill for every distinct stripped-body digest.
fn representative_entries(skills: &[SkillEntry]) -> Vec<&SkillEntry> {
    let mut representatives: Vec<&SkillEntry> = Vec::new();
    let mut seen_bodies: BTreeSet<&str> = BTreeSet::new();
    for entry in skills {
        if seen_bodies.insert(entry.body_sha256.as_str()) {
            representatives.push(entry);
        }
    }
    representatives
}

/// Enumerate candidate body pairs sharing a shingle below the document cap.
fn candidate_pairs(
    shingle_sets: &[BTreeSet<String>],
    max_df: usize,
) -> Result<BTreeSet<(usize, usize)>> {
    let mut index: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut postings: usize = 0;
    for (position, current_shingles) in shingle_sets.iter().enumerate() {
        for shingle in current_shingles {
            postings = postings
                .checked_add(1)
                .ok_or_else(|| ReportError::value("shingle posting count overflow"))?;
            if postings > MAX_SHINGLE_POSTINGS {
                return Err(ReportError::value("shingle postings limit exceeded"));
            }
            index.entry(shingle.as_str()).or_default().push(position);
        }
    }
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for members in index.values() {
        if members.len() > 1 && members.len() <= max_df {
            for (position, &left) in members.iter().enumerate() {
                for &right in members.iter().skip(position.saturating_add(1)) {
                    let candidate = (left.min(right), left.max(right));
                    if pairs.insert(candidate) && pairs.len() > MAX_CANDIDATE_PAIRS {
                        return Err(ReportError::value("candidate pair limit exceeded"));
                    }
                }
            }
        }
    }
    Ok(pairs)
}

/// Score candidate pairs and keep those at or above the threshold.
fn near_duplicates(
    representatives: &[&SkillEntry],
    shingle_sets: &[BTreeSet<String>],
    pairs: &BTreeSet<(usize, usize)>,
    threshold: f64,
) -> Result<Vec<NearDuplicate>> {
    let mut comparisons: usize = 0;
    let mut near_body: Vec<NearDuplicate> = Vec::new();
    for (left, right) in pairs {
        comparisons = comparisons
            .checked_add(1)
            .ok_or_else(|| ReportError::value("pair comparison count overflow"))?;
        if comparisons > MAX_PAIR_COMPARISONS {
            return Err(ReportError::value("pair comparison limit exceeded"));
        }
        let Some(left_set) = shingle_sets.get(*left) else {
            continue;
        };
        let Some(right_set) = shingle_sets.get(*right) else {
            continue;
        };
        let intersection = left_set.intersection(right_set).count();
        let union = left_set
            .len()
            .checked_add(right_set.len())
            .and_then(|sum| sum.checked_sub(intersection))
            .ok_or_else(|| ReportError::value("shingle count overflow"))?;
        let score = if union == 0 {
            0.0
        } else {
            ratio(intersection, union)?
        };
        if score < threshold {
            continue;
        }
        let rounded = format!("{score:.3}")
            .parse::<f64>()
            .map_err(|_| ReportError::value("unable to round similarity"))?;
        let first = representatives
            .get(*left)
            .map_or_else(String::new, |skill| skill.path.clone());
        let second = representatives
            .get(*right)
            .map_or_else(String::new, |skill| skill.path.clone());
        near_body.push(NearDuplicate {
            a: first,
            b: second,
            jaccard: rounded,
        });
    }
    near_body.sort_by(|left, right| {
        right
            .jaccard
            .total_cmp(&left.jaccard)
            .then_with(|| left.a.cmp(&right.a))
            .then_with(|| left.b.cmp(&right.b))
    });
    Ok(near_body)
}

/// Extract lower-case ASCII word tokens matching the reference word pattern.
fn ascii_words(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    let mut words: Vec<String> = Vec::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            current.push(character);
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// Build the 5-word shingle set for one skill body.
fn body_shingles(text: &str) -> BTreeSet<String> {
    let words = ascii_words(text);
    let mut shingles: BTreeSet<String> = BTreeSet::new();
    if words.len() < SHINGLE_WORDS {
        if !words.is_empty() {
            shingles.insert(words.join(" "));
        }
        return shingles;
    }
    for window in words.windows(SHINGLE_WORDS) {
        shingles.insert(window.join(" "));
    }
    shingles
}

/// Return an exact ratio as a float without lossy count casts.
fn ratio(numerator: usize, denominator: usize) -> Result<f64> {
    let top =
        u32::try_from(numerator).map_err(|_| ReportError::value("shingle count out of range"))?;
    let bottom =
        u32::try_from(denominator).map_err(|_| ReportError::value("shingle count out of range"))?;
    Ok(f64::from(top) / f64::from(bottom))
}
