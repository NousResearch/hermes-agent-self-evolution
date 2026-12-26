//! Pure dataset audits: leakage, repeated tasks, group overlap, and summaries.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_core::pyrand::PyRandom;

use crate::error::{DatasetError, Result};
use crate::types::{
    AuditReport, DatasetSplit, DiversityReport, EvalExample, KIND_AUDIT_ERROR, KIND_CASE_REFERENCE,
    KIND_DUPLICATE_ID, KIND_DUPLICATE_INPUT, KIND_NEAR_DUPLICATE, KIND_SHARED_GROUP, LabelCoverage,
    LabelKind, LeakageFinding, PreviousExposure, RepeatedTask, SamplingComparison, SamplingSummary,
    Split, SplitBalance, exact_target, label_kind,
};

/// Default token Jaccard threshold for near-duplicate detection.
pub const NEAR_DUPLICATE_THRESHOLD: f64 = 0.9;
/// Alias of [`NEAR_DUPLICATE_THRESHOLD`] matching the reference name.
pub const NEAR_DUPLICATE: f64 = NEAR_DUPLICATE_THRESHOLD;

/// Split text into lowercase Unicode word tokens using the shared case fold.
pub fn tokenize(text: &str) -> BTreeSet<String> {
    word_tokens(&casefold(text)).into_iter().collect()
}

/// Normalize text to case-folded word tokens joined by single spaces.
pub fn normalized_input(text: &str) -> String {
    word_tokens(&casefold(text)).join(" ")
}

/// Return the case-folded word sequence used to detect repeated tasks.
pub fn task_vote_key(text: &str) -> String {
    let folded = casefold(text);
    let tokens = word_tokens(&folded);
    if tokens.is_empty() {
        text.trim().to_owned()
    } else {
        tokens.join(" ")
    }
}

/// Return token Jaccard similarity; two empty sets score `1.0`.
#[allow(clippy::cast_precision_loss)]
pub fn similarity(left: &BTreeSet<String>, right: &BTreeSet<String>) -> f64 {
    if left.is_empty() && right.is_empty() {
        return 1.0;
    }
    let shared = left.intersection(right).count();
    let total = left.union(right).count();
    shared as f64 / total as f64
}

/// Maximum number of near-duplicate pairs materialized by [`near_pairs`].
pub const MAX_NEAR_PAIRS: usize = 250_000;

/// Maximum token-set similarity comparisons performed by [`visit_near_pairs`].
pub const MAX_NEAR_COMPARISONS: usize = 2_000_000;

/// Maximum case-reference pairs collected for one corpus.
pub const MAX_CASE_REFERENCES: usize = 1_000_000;

/// Maximum examples used for pairwise diversity distances.
///
/// Larger datasets still report total counts and category entropy; only the
/// quadratic pairwise metrics are bounded.
pub const MAX_DIVERSITY_PAIRWISE_ITEMS: usize = 2_000;

/// Stream candidate `(previous, current, score)` near-duplicate pairs without
/// materializing all pairs in memory.
pub(crate) fn visit_near_pairs(
    tokens: &[BTreeSet<String>],
    threshold: f64,
    mut on_pair: impl FnMut(usize, usize, f64),
) -> Result<()> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(DatasetError::Validation(
            "similarity threshold must be in [0, 1]".to_owned(),
        ));
    }
    let mut comparisons = 0usize;
    let mut frequency: BTreeMap<&str, usize> = BTreeMap::new();
    for row in tokens {
        for word in row {
            *frequency.entry(word.as_str()).or_default() += 1;
        }
    }
    let mut index: BTreeMap<Option<&str>, Vec<usize>> = BTreeMap::new();
    for (current, row) in tokens.iter().enumerate() {
        let required = prefix_required(threshold, row.len());
        let prefix_size = (row.len() + 1).saturating_sub(required);
        let mut ordered: Vec<&str> = row.iter().map(String::as_str).collect();
        ordered.sort_by(|left, right| {
            let left_frequency = frequency.get(left).copied().unwrap_or(0);
            let right_frequency = frequency.get(right).copied().unwrap_or(0);
            left_frequency
                .cmp(&right_frequency)
                .then_with(|| left.cmp(right))
        });
        let prefix: Vec<Option<&str>> = if prefix_size == 0 || ordered.is_empty() {
            vec![None]
        } else {
            ordered.into_iter().take(prefix_size).map(Some).collect()
        };
        let candidates: Vec<usize> = if threshold <= 0.0 {
            (0..current).collect()
        } else {
            let mut found = BTreeSet::new();
            for word in &prefix {
                if let Some(entries) = index.get(word) {
                    found.extend(entries.iter().copied());
                }
            }
            found.into_iter().collect()
        };
        comparisons = comparisons.saturating_add(candidates.len());
        if comparisons > MAX_NEAR_COMPARISONS {
            return Err(DatasetError::LimitExceeded(format!(
                "near-duplicate comparison count exceeds limit of {MAX_NEAR_COMPARISONS}"
            )));
        }
        for previous in candidates {
            let score = similarity(&tokens[previous], row);
            if score >= threshold {
                on_pair(previous, current, score);
            }
        }
        for word in prefix {
            index.entry(word).or_default().push(current);
        }
    }
    Ok(())
}

/// Find `(previous, current, score)` pairs meeting the Jaccard threshold.
///
/// # Errors
///
/// Returns [`DatasetError::LimitExceeded`] when the pair or comparison cap is
/// reached, and [`DatasetError::Validation`] when the threshold is outside
/// `[0, 1]`.
pub fn near_pairs(tokens: &[BTreeSet<String>], threshold: f64) -> Result<Vec<(usize, usize, f64)>> {
    let mut pairs = Vec::new();
    let mut overflow = false;
    visit_near_pairs(tokens, threshold, |previous, current, score| {
        if pairs.len() >= MAX_NEAR_PAIRS {
            overflow = true;
            return;
        }
        pairs.push((previous, current, score));
    })?;
    if overflow {
        return Err(DatasetError::LimitExceeded(format!(
            "near-duplicate pair count exceeds limit of {MAX_NEAR_PAIRS}"
        )));
    }
    Ok(pairs)
}

/// Return `(referenced, referring)` index pairs where an input mentions a case id.
///
/// Findings are capped at [`MAX_CASE_REFERENCES`]; use
/// [`case_references_checked`] when a truncated result must be an error.
pub fn case_references(examples: &[EvalExample]) -> Vec<(usize, usize)> {
    let refs: Vec<&EvalExample> = examples.iter().collect();
    case_references_in(&refs)
}

/// Return case-reference pairs, failing when [`MAX_CASE_REFERENCES`] is exceeded.
pub fn case_references_checked(examples: &[EvalExample]) -> Result<Vec<(usize, usize)>> {
    let refs: Vec<&EvalExample> = examples.iter().collect();
    case_references_internal(&refs, true)
}

pub(crate) fn case_references_in(examples: &[&EvalExample]) -> Vec<(usize, usize)> {
    case_references_internal(examples, false).unwrap_or_default()
}

/// Index case identifiers by their first character so scanning text only
/// probes identifiers that can start at the current position.
fn case_references_internal(
    examples: &[&EvalExample],
    enforce_limit: bool,
) -> Result<Vec<(usize, usize)>> {
    let mut ids: BTreeMap<String, usize> = BTreeMap::new();
    for (index, example) in examples.iter().enumerate() {
        if example.case_id.chars().count() >= 4 {
            ids.insert(example.case_id.clone(), index);
        }
    }
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut patterns: BTreeMap<char, Vec<(&str, usize)>> = BTreeMap::new();
    for (case_id, index) in &ids {
        let Some(first) = case_id.chars().next() else {
            continue;
        };
        patterns
            .entry(first)
            .or_default()
            .push((case_id.as_str(), *index));
    }
    for candidates in patterns.values_mut() {
        candidates.sort_by_key(|(case_id, _)| Reverse(case_id.chars().count()));
    }

    let mut references = Vec::new();
    'referring: for (referring, example) in examples.iter().enumerate() {
        let text = example.task_input.as_str();
        let mut start = 0usize;
        while start < text.len() {
            let Some(ch) = text[start..].chars().next() else {
                break;
            };
            let before = text[..start].chars().next_back();
            let before_ok = before.is_none_or(|ch| !word_or_hyphen(ch));
            let mut matched: Option<(usize, usize)> = None;
            if before_ok && let Some(candidates) = patterns.get(&ch) {
                for &(case_id, referenced) in candidates {
                    if text[start..].starts_with(case_id) {
                        let end = start + case_id.len();
                        let after = text[end..].chars().next();
                        if after.is_none_or(|ch| !word_or_hyphen(ch)) {
                            matched = Some((case_id.len(), referenced));
                            break;
                        }
                    }
                }
            }
            if let Some((length, referenced)) = matched {
                if referenced != referring {
                    references.push((referenced, referring));
                    if references.len() >= MAX_CASE_REFERENCES {
                        if enforce_limit {
                            return Err(DatasetError::LimitExceeded(format!(
                                "case-reference count exceeds limit of {MAX_CASE_REFERENCES}"
                            )));
                        }
                        break 'referring;
                    }
                }
                start += length;
            } else {
                start += ch.len_utf8();
            }
        }
    }
    Ok(references)
}

/// List cross-split leaks: shared identifiers or groups, identical or
/// near-identical inputs, and case references.
///
/// `kind` is one of `duplicate_id`, `shared_group`, `duplicate_input`,
/// `case_reference`, or `near_duplicate`. Near-duplicate findings are warnings;
/// the remaining kinds are hard errors.
pub fn audit_leakage(dataset: &DatasetSplit, threshold: f64) -> Result<Vec<LeakageFinding>> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(DatasetError::Validation(
            "similarity threshold must be in [0, 1]".to_owned(),
        ));
    }
    let mut named: Vec<(Split, &EvalExample)> = Vec::with_capacity(dataset.len());
    for split in Split::ALL {
        for example in dataset.split(split) {
            named.push((split, example));
        }
    }
    let starts = [
        0usize,
        dataset.train.len(),
        dataset.train.len() + dataset.val.len(),
    ];
    let location = |index: usize| -> String {
        let split = named[index].0;
        let offset = match split {
            Split::Train => index,
            Split::Val => index - starts[1],
            Split::Holdout => index - starts[2],
        };
        let name = split.as_str();
        format!("{name}:{}", offset + 1)
    };

    let mut findings = Vec::new();
    let mut seen: BTreeMap<(String, String), [Option<usize>; 3]> = BTreeMap::new();
    for (index, (split, example)) in named.iter().enumerate() {
        let slot = match split {
            Split::Train => 0usize,
            Split::Val => 1,
            Split::Holdout => 2,
        };
        let mut keys: Vec<(&str, String)> =
            vec![(KIND_DUPLICATE_INPUT, normalized_input(&example.task_input))];
        if !example.case_id.is_empty() {
            keys.push((KIND_DUPLICATE_ID, example.case_id.clone()));
        }
        if !example.group.is_empty() {
            keys.push((KIND_SHARED_GROUP, example.group.clone()));
        }
        for (kind, value) in keys {
            let map_key = (kind.to_owned(), value);
            let slots = seen.entry(map_key).or_insert([None; 3]);
            if slots[slot].is_some() {
                continue;
            }
            for (other, first) in slots.iter().enumerate() {
                if other == slot {
                    continue;
                }
                let Some(first) = *first else {
                    continue;
                };
                let (left, right) = if other < slot {
                    (first, index)
                } else {
                    (index, first)
                };
                let origin = named[left].0;
                let destination = named[right].0;
                findings.push(LeakageFinding {
                    kind: kind.to_owned(),
                    key: format!("{} / {}", location(left), location(right)),
                    splits: sorted_split_names(origin, destination),
                    similarity: None,
                });
            }
            slots[slot] = Some(index);
        }
    }

    let refs: Vec<&EvalExample> = named.iter().map(|(_, example)| *example).collect();
    for (first, second) in case_references_internal(&refs, true)? {
        let first_split = named[first].0;
        let second_split = named[second].0;
        if first_split != second_split {
            let left = location(first);
            let right = location(second);
            findings.push(LeakageFinding {
                kind: KIND_CASE_REFERENCE.to_owned(),
                key: format!("{left} / {right}"),
                splits: sorted_split_names(first_split, second_split),
                similarity: None,
            });
        }
    }

    let toks: Vec<BTreeSet<String>> = named
        .iter()
        .map(|(_, example)| tokenize(&example.task_input))
        .collect();
    for (first, second, score) in near_pairs(&toks, threshold)? {
        let (first_split, first_example) = named[first];
        let (second_split, second_example) = named[second];
        if first_split != second_split
            && normalized_input(&first_example.task_input)
                != normalized_input(&second_example.task_input)
        {
            let left = location(first);
            let right = location(second);
            findings.push(LeakageFinding {
                kind: KIND_NEAR_DUPLICATE.to_owned(),
                key: format!("{left} / {right}"),
                splits: sorted_split_names(first_split, second_split),
                similarity: Some(round3(score)),
            });
        }
    }
    Ok(findings)
}

/// List cross-split leaks with the default near-duplicate threshold.
///
/// Errors are represented as a single hard [`KIND_AUDIT_ERROR`] finding so a
/// caller that only renders a report still fails closed. Strict callers should
/// use [`audit_leakage_default_checked`], which returns the underlying error.
pub fn audit_leakage_default(dataset: &DatasetSplit) -> Vec<LeakageFinding> {
    audit_leakage_default_checked(dataset).unwrap_or_else(|error| vec![audit_error_finding(&error)])
}

/// List cross-split leaks with the default threshold, propagating audit errors.
pub fn audit_leakage_default_checked(dataset: &DatasetSplit) -> Result<Vec<LeakageFinding>> {
    audit_leakage(dataset, NEAR_DUPLICATE_THRESHOLD)
}

/// Represent a failed audit as a hard finding so clean-looking reports cannot
/// hide it.
fn audit_error_finding(error: &DatasetError) -> LeakageFinding {
    LeakageFinding {
        kind: KIND_AUDIT_ERROR.to_owned(),
        key: error.to_string(),
        splits: Vec::new(),
        similarity: None,
    }
}

/// Filter findings down to hard errors, excluding near-duplicate warnings.
pub fn leakage_errors(findings: &[LeakageFinding]) -> Vec<LeakageFinding> {
    findings
        .iter()
        .filter(|finding| finding.kind != KIND_NEAR_DUPLICATE)
        .cloned()
        .collect()
}

/// List repeated task identities across all splits.
pub fn repeated_tasks(dataset: &DatasetSplit) -> Vec<RepeatedTask> {
    let mut first: BTreeMap<String, (String, usize)> = BTreeMap::new();
    let mut repeats = Vec::new();
    for split in Split::ALL {
        let split_name = split.as_str();
        for (offset, example) in dataset.split(split).iter().enumerate() {
            let index = offset + 1;
            let key = task_vote_key(&example.task_input);
            if let Some((first_split, first_index)) = first.get(&key) {
                repeats.push(RepeatedTask {
                    first_split: first_split.clone(),
                    first: *first_index,
                    split: split_name.to_owned(),
                    repeat: index,
                });
            } else {
                first.insert(key, (split_name.to_owned(), index));
            }
        }
    }
    repeats
}

/// Compare the current holdout with actual prior train and validation rows.
///
/// Matching uses normalized task identity, case ID, and stable group. Generated
/// positional groups such as `linked:3` and `linked:3:` are ignored. Findings
/// contain only locations and key kinds, never the matched values.
pub fn previous_exposure(
    dataset: &DatasetSplit,
    previous: &DatasetSplit,
) -> Result<Vec<PreviousExposure>> {
    let mut seen: BTreeMap<(&'static str, String), String> = BTreeMap::new();
    for split in [Split::Train, Split::Val] {
        for (offset, example) in previous.split(split).iter().enumerate() {
            for (kind, value) in exposure_keys(example) {
                seen.entry((kind, value)).or_insert_with(|| {
                    let name = split.as_str();
                    format!("{name}:{}", offset + 1)
                });
            }
        }
    }
    if seen.is_empty() || dataset.holdout.is_empty() {
        return Err(DatasetError::Validation(
            "History audit needs previous development rows and a current holdout".to_owned(),
        ));
    }

    let mut findings = Vec::new();
    for (offset, example) in dataset.holdout.iter().enumerate() {
        for (kind, value) in exposure_keys(example) {
            if let Some(previous) = seen.get(&(kind, value)) {
                findings.push(PreviousExposure {
                    holdout: offset + 1,
                    previous: previous.clone(),
                    kind: kind.to_owned(),
                });
            }
        }
    }
    Ok(findings)
}

fn exposure_keys(example: &EvalExample) -> Vec<(&'static str, String)> {
    let mut keys = vec![("task", task_vote_key(&example.task_input))];
    if !example.case_id.is_empty() {
        keys.push(("id", example.case_id.clone()));
    }
    if !example.group.is_empty() && !is_positional_group(&example.group) {
        keys.push(("group", example.group.clone()));
    }
    keys
}

fn is_positional_group(group: &str) -> bool {
    let Some(suffix) = group.strip_prefix("linked:") else {
        return false;
    };
    let digits = suffix.trim_end_matches(':');
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Return explicit group names that appear in more than one split, sorted.
pub fn straddling_groups(dataset: &DatasetSplit) -> Vec<String> {
    let mut first_split: BTreeMap<String, Split> = BTreeMap::new();
    let mut overlaps: BTreeSet<String> = BTreeSet::new();
    for split in Split::ALL {
        for example in dataset.split(split) {
            if example.group.is_empty() {
                continue;
            }
            match first_split.get(&example.group) {
                Some(origin) if *origin != split => {
                    overlaps.insert(example.group.clone());
                }
                Some(_) => {}
                None => {
                    first_split.insert(example.group.clone(), split);
                }
            }
        }
    }
    overlaps.into_iter().collect()
}

/// Return cross-split `shared_group` findings for explicit groups.
///
/// A failed audit yields a hard [`KIND_AUDIT_ERROR`] finding instead of an
/// empty list; [`group_overlap_findings_checked`] returns the error.
pub fn group_overlap_findings(dataset: &DatasetSplit) -> Vec<LeakageFinding> {
    group_overlap_findings_checked(dataset)
        .unwrap_or_else(|error| vec![audit_error_finding(&error)])
}

/// Return cross-split `shared_group` findings, propagating audit errors.
pub fn group_overlap_findings_checked(dataset: &DatasetSplit) -> Result<Vec<LeakageFinding>> {
    Ok(audit_leakage_default_checked(dataset)?
        .into_iter()
        .filter(|finding| finding.kind == KIND_SHARED_GROUP)
        .collect())
}

/// Reject any explicit group that appears in more than one split.
pub fn validate_no_straddling_groups(dataset: &DatasetSplit) -> Result<()> {
    let overlaps = straddling_groups(dataset);
    if overlaps.is_empty() {
        Ok(())
    } else {
        Err(DatasetError::StraddlingGroup(format!(
            "groups straddle splits: {}",
            overlaps.join(", ")
        )))
    }
}

/// Summarize label distributions and literal answer labels across a dataset.
pub fn label_coverage(dataset: &DatasetSplit) -> LabelCoverage {
    let mut coverage = LabelCoverage::default();
    for split in Split::ALL {
        for example in dataset.split(split) {
            coverage.total += 1;
            *coverage
                .difficulties
                .entry(example.difficulty.clone())
                .or_default() += 1;
            *coverage
                .categories
                .entry(example.category.clone())
                .or_default() += 1;
            *coverage.sources.entry(example.source.clone()).or_default() += 1;
            match label_kind(&example.expected_behavior) {
                LabelKind::Exact => coverage.exact_labels += 1,
                LabelKind::Json => coverage.json_labels += 1,
                LabelKind::Prose => {}
            }
        }
    }
    coverage
}

/// Summarize split sizes and realized proportions.
pub fn balance_summary(dataset: &DatasetSplit) -> SplitBalance {
    let train = dataset.train.len();
    let val = dataset.val.len();
    let holdout = dataset.holdout.len();
    let total = train + val + holdout;
    SplitBalance {
        train,
        val,
        holdout,
        total,
        train_ratio: fraction(train, total),
        val_ratio: fraction(val, total),
        holdout_ratio: fraction(holdout, total),
    }
}

/// Return cheap diversity metrics for a set of examples.
pub fn diversity_report(examples: &[EvalExample]) -> DiversityReport {
    let refs: Vec<&EvalExample> = examples.iter().collect();
    diversity_for_refs(&refs)
}

/// Keep the first example of every near-duplicate cluster, preserving order.
pub fn dedupe_near_duplicates(examples: &[EvalExample], threshold: f64) -> Vec<EvalExample> {
    let mut kept: Vec<(BTreeSet<String>, EvalExample)> = Vec::new();
    for example in examples {
        let tokens = tokenize(&example.task_input);
        if kept
            .iter()
            .all(|(seen, _)| similarity(&tokens, seen) < threshold)
        {
            kept.push((tokens, EvalExample::clone(example)));
        }
    }
    kept.into_iter().map(|(_, example)| example).collect()
}

/// Keep near-duplicate clusters with the default similarity threshold.
pub fn dedupe_near_duplicates_default(examples: &[EvalExample]) -> Vec<EvalExample> {
    dedupe_near_duplicates(examples, NEAR_DUPLICATE_THRESHOLD)
}

/// Select `k` examples by seeded, category-stratified max-min diversity.
///
/// Categories are visited round-robin in a seed-shuffled order. Within a
/// category, the candidate farthest from everything already chosen wins;
/// ties fall back to the seed-shuffled order.
pub fn select_diverse(examples: &[EvalExample], k: usize, seed: i64) -> Vec<EvalExample> {
    if k == 0 || examples.is_empty() {
        return Vec::new();
    }
    let refs: Vec<&EvalExample> = examples.iter().collect();
    let mut rng = PyRandom::from_seed_i64(seed);
    let mut order: Vec<usize> = (0..refs.len()).collect();
    rng.shuffle(&mut order);
    let mut buckets: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut category_order: Vec<String> = Vec::new();
    for &index in &order {
        let category = refs[index].category.clone();
        if !buckets.contains_key(&category) {
            category_order.push(category.clone());
        }
        buckets.entry(category).or_default().push(index);
    }
    let toks: Vec<BTreeSet<String>> = refs
        .iter()
        .map(|example| tokenize(&example.task_input))
        .collect();
    let mut chosen: Vec<usize> = Vec::new();
    let mut min_dist = vec![1.0_f64; refs.len()];
    let limit = k.min(refs.len());
    while chosen.len() < limit {
        let mut progressed = false;
        for category in &category_order {
            if chosen.len() >= limit {
                break;
            }
            let Some(bucket) = buckets.get_mut(category) else {
                continue;
            };
            if bucket.is_empty() {
                continue;
            }
            let mut best_position = 0usize;
            let mut best_distance = min_dist[bucket[0]];
            for (position, &index) in bucket.iter().enumerate().skip(1) {
                if min_dist[index] > best_distance {
                    best_distance = min_dist[index];
                    best_position = position;
                }
            }
            let best = bucket.remove(best_position);
            chosen.push(best);
            progressed = true;
            for (index, distance) in min_dist.iter_mut().enumerate() {
                let candidate = 1.0 - similarity(&toks[index], &toks[best]);
                if candidate < *distance {
                    *distance = candidate;
                }
            }
        }
        if !progressed {
            break;
        }
    }
    chosen
        .into_iter()
        .map(|index| EvalExample::clone(refs[index]))
        .collect()
}

/// Average diversity of [`select_diverse`] against uniform seeded sampling.
pub fn compare_sampling(examples: &[EvalExample], k: usize, trials: usize) -> SamplingComparison {
    let refs: Vec<&EvalExample> = examples.iter().collect();
    let limit = k.min(refs.len());
    let mut diverse_reports = Vec::with_capacity(trials);
    let mut random_reports = Vec::with_capacity(trials);
    for seed in 0..trials {
        let seed_value = i64::try_from(seed).unwrap_or(0);
        let diverse = select_diverse(examples, limit, seed_value);
        diverse_reports.push(diversity_report(&diverse));
        let sampled: Vec<EvalExample> = sample_indices(refs.len(), limit, seed_value)
            .into_iter()
            .filter_map(|index| refs.get(index).map(|example| EvalExample::clone(*example)))
            .collect();
        random_reports.push(diversity_report(&sampled));
    }
    SamplingComparison {
        k: limit,
        trials,
        pool: refs.len(),
        diverse: average_reports(&diverse_reports),
        random: average_reports(&random_reports),
    }
}

/// Audit split sizes, groups, repeated tasks, leakage, and diversity.
///
/// A failed leakage audit is reported as a hard [`KIND_AUDIT_ERROR`] finding
/// with `ok == false`; [`audit_dataset_checked`] returns the underlying error.
pub fn audit_dataset(dataset: &DatasetSplit) -> AuditReport {
    audit_dataset_checked(dataset).unwrap_or_else(|error| AuditReport {
        ok: false,
        repeated_tasks: repeated_tasks(dataset),
        splits: dataset.counts(),
        linked_groups: dataset.linked_groups(),
        diversity: DiversityReport::default(),
        leakage: vec![audit_error_finding(&error)],
        previous_exposure: None,
    })
}

/// Audit split sizes, groups, repeated tasks, leakage, and diversity.
pub fn audit_dataset_checked(dataset: &DatasetSplit) -> Result<AuditReport> {
    let leakage = audit_leakage_default_checked(dataset)?;
    let repeats = repeated_tasks(dataset);
    let errors = leakage_errors(&leakage);
    let straddling = straddling_groups(dataset);
    Ok(AuditReport {
        ok: errors.is_empty() && repeats.is_empty() && straddling.is_empty(),
        repeated_tasks: repeats,
        splits: dataset.counts(),
        linked_groups: dataset.linked_groups(),
        diversity: diversity_report(&dataset.all_examples()),
        leakage,
        previous_exposure: None,
    })
}

/// Ensure every `exact:` or `json:` label in a dataset resolves to a target.
pub fn validate_exact_labels(dataset: &DatasetSplit) -> Result<()> {
    for split in Split::ALL {
        let name = split.as_str();
        for (offset, example) in dataset.split(split).iter().enumerate() {
            if label_kind(&example.expected_behavior) == LabelKind::Prose {
                continue;
            }
            if let Err(error) = exact_target(&example.expected_behavior) {
                return Err(DatasetError::Validation(format!(
                    "{name}:{}: {error}",
                    offset + 1
                )));
            }
        }
    }
    Ok(())
}

/// Reject a dataset with hard leakage, repeated tasks, or straddling groups.
pub fn validate_dataset(dataset: &DatasetSplit) -> Result<()> {
    validate_no_straddling_groups(dataset)?;
    let repeats = repeated_tasks(dataset);
    if !repeats.is_empty() {
        return Err(DatasetError::Validation(format!(
            "repeated tasks: {}",
            repeats.len()
        )));
    }
    let findings = audit_leakage_default_checked(dataset)?;
    let errors = leakage_errors(&findings);
    if !errors.is_empty() {
        let preview: Vec<String> = errors
            .iter()
            .take(3)
            .map(|finding| format!("{} {}", finding.kind, finding.key))
            .collect();
        return Err(DatasetError::Validation(format!(
            "train/val/holdout leak: [{}]",
            preview.join(", ")
        )));
    }
    Ok(())
}

fn is_word_char(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

fn word_or_hyphen(ch: char) -> bool {
    is_word_char(ch) || ch == '-'
}

fn word_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if is_word_char(ch) {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn casefold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            'ß' | 'ẞ' => folded.push_str("ss"),
            'ς' => folded.push('σ'),
            'ﬀ' => folded.push_str("ff"),
            'ﬁ' => folded.push_str("fi"),
            'ﬂ' => folded.push_str("fl"),
            'ﬃ' => folded.push_str("ffi"),
            'ﬄ' => folded.push_str("ffl"),
            'ﬅ' | 'ﬆ' => folded.push_str("st"),
            _ => folded.extend(ch.to_lowercase()),
        }
    }
    folded
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn prefix_required(threshold: f64, size: usize) -> usize {
    if threshold <= 0.0 || size == 0 {
        return 0;
    }
    #[allow(clippy::cast_precision_loss)]
    let value = threshold * size as f64;
    value.next_down().ceil() as usize
}

fn sorted_split_names(left: Split, right: Split) -> Vec<String> {
    let mut names = vec![left.as_str().to_owned(), right.as_str().to_owned()];
    names.sort();
    names
}

fn round3(value: f64) -> f64 {
    format!("{value:.3}").parse::<f64>().unwrap_or(value)
}

fn round4(value: f64) -> f64 {
    format!("{value:.4}").parse::<f64>().unwrap_or(value)
}

#[allow(clippy::cast_precision_loss)]
fn fraction(count: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        count as f64 / total as f64
    }
}

fn diversity_for_refs(examples: &[&EvalExample]) -> DiversityReport {
    let total = examples.len();
    let mut categories: BTreeMap<&str, usize> = BTreeMap::new();
    for example in examples {
        *categories.entry(example.category.as_str()).or_default() += 1;
    }
    let entropy = if total == 0 {
        0.0
    } else {
        let count = as_f64(total);
        categories
            .values()
            .map(|&category_count| {
                let share = as_f64(category_count) / count;
                -(share * share.ln())
            })
            .sum::<f64>()
    };
    let normalized_entropy = if categories.len() > 1 {
        entropy / as_f64(categories.len()).ln()
    } else {
        0.0
    };
    let toks: Vec<BTreeSet<String>> = examples
        .iter()
        .take(MAX_DIVERSITY_PAIRWISE_ITEMS)
        .map(|example| tokenize(&example.task_input))
        .collect();
    let pairwise = toks.len();
    let mut pair_count = 0usize;
    let mut sum = 0.0_f64;
    let mut min_distance = f64::INFINITY;
    let mut near_duplicate_pairs = 0usize;
    for left_index in 0..pairwise {
        for right_index in (left_index + 1)..pairwise {
            let distance = 1.0 - similarity(&toks[left_index], &toks[right_index]);
            pair_count += 1;
            sum += distance;
            if distance < min_distance {
                min_distance = distance;
            }
            if distance <= 1.0 - NEAR_DUPLICATE_THRESHOLD {
                near_duplicate_pairs += 1;
            }
        }
    }
    let (mean_distance, min_distance) = if pair_count == 0 {
        (0.0, 0.0)
    } else {
        (sum / as_f64(pair_count), min_distance)
    };
    let difficulties: Vec<String> = examples
        .iter()
        .map(|example| example.difficulty.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    DiversityReport {
        n: total,
        categories: categories.len(),
        category_entropy: round4(normalized_entropy),
        difficulties,
        mean_pairwise_distance: round4(mean_distance),
        min_pairwise_distance: round4(min_distance),
        near_duplicate_pairs,
    }
}

#[allow(clippy::cast_precision_loss)]
fn as_f64(value: usize) -> f64 {
    value as f64
}

fn sample_indices(population: usize, k: usize, seed: i64) -> Vec<usize> {
    if k == 0 || population == 0 {
        return Vec::new();
    }
    let count = k.min(population);
    let mut rng = PyRandom::from_seed_i64(seed);
    let mut setsize = 21usize;
    if count > 5 {
        let target = count.saturating_mul(3);
        let mut power = 4usize;
        while power < target {
            power = power.saturating_mul(4);
        }
        setsize = setsize.saturating_add(power);
    }
    let mut result = Vec::with_capacity(count);
    if population <= setsize {
        let mut pool: Vec<usize> = (0..population).collect();
        for index in 0..count {
            let bound = population - index;
            let Ok(limit) = u64::try_from(bound) else {
                break;
            };
            let Ok(raw) = rng.randbelow(limit) else {
                break;
            };
            let Ok(position) = usize::try_from(raw) else {
                break;
            };
            result.push(pool[position]);
            pool[position] = pool[bound - 1];
        }
        return result;
    }
    let mut selected = BTreeSet::new();
    for _ in 0..count {
        loop {
            let Ok(limit) = u64::try_from(population) else {
                return result;
            };
            let Ok(raw) = rng.randbelow(limit) else {
                return result;
            };
            let Ok(position) = usize::try_from(raw) else {
                return result;
            };
            if selected.insert(position) {
                result.push(position);
                break;
            }
        }
    }
    result
}

fn average_values<F>(reports: &[DiversityReport], select: F) -> f64
where
    F: Fn(&DiversityReport) -> f64,
{
    if reports.is_empty() {
        return 0.0;
    }
    let sum: f64 = reports.iter().map(select).sum();
    round4(sum / as_f64(reports.len()))
}

#[allow(clippy::cast_precision_loss)]
fn average_reports(reports: &[DiversityReport]) -> SamplingSummary {
    SamplingSummary {
        categories: average_values(reports, |report| report.categories as f64),
        category_entropy: average_values(reports, |report| report.category_entropy),
        mean_pairwise_distance: average_values(reports, |report| report.mean_pairwise_distance),
        min_pairwise_distance: average_values(reports, |report| report.min_pairwise_distance),
        near_duplicate_pairs: average_values(reports, |report| report.near_duplicate_pairs as f64),
    }
}
