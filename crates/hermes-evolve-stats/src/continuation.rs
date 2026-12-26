//! Paired, per-family statistics.
//!
//! Success is compared against the reference arm on identical instances:
//! exact two-sided McNemar on discordant pairs, plus Wilson 95% intervals
//! for each arm's rate and the mean paired difference in turns on
//! instances both arms finished. No pooling across families is used for
//! tests; pooled numbers are descriptive only.

use std::collections::{BTreeSet, HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};
use serde_json::Number;

use crate::error::{Result, StatsError};
use crate::numeric::{narrow_u64, repr_f64};

/// Default z-score for the Wilson score interval (95%).
pub const DEFAULT_WILSON_Z: f64 = 1.959_964;

/// Checked Wilson score interval for `k` successes out of `n` trials.
///
/// Returns `(0.0, 1.0)` when `n` and `k` are both zero.
///
/// # Errors
///
/// Rejects `k > n` and negative or non-finite z-scores.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
pub fn wilson_checked(k: u64, n: u64, z: f64) -> Result<(f64, f64)> {
    if k > n || !z.is_finite() || z < 0.0 {
        return Err(StatsError::Value(
            "invalid Wilson interval input".to_owned(),
        ));
    }
    if n == 0 {
        return Ok((0.0, 1.0));
    }
    let p = BigRational::new(BigInt::from(k), BigInt::from(n))
        .to_f64()
        .unwrap_or(0.0);
    let float_n = n as f64;
    let d = 1.0 + z * z / float_n;
    let c = (p + z * z / (2.0 * float_n)) / d;
    let four_nn = match (u128::from(n) * u128::from(n)).checked_mul(4) {
        Some(value) => value as f64,
        None => 4.0 * float_n * float_n,
    };
    let h = z * (p * (1.0 - p) / float_n + z * z / four_nn).sqrt() / d;
    let interval = ((c - h).max(0.0), (c + h).min(1.0));
    if interval.0.is_finite() && interval.1.is_finite() && interval.0 <= interval.1 {
        Ok(interval)
    } else {
        Err(StatsError::Value(
            "invalid Wilson interval input".to_owned(),
        ))
    }
}

/// Wilson score interval for `k` successes out of `n` trials.
///
/// Invalid inputs return the uninformative full interval instead of an inverted
/// or non-finite bound. Use [`wilson_checked`] to distinguish rejection.
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    wilson_checked(k, n, z).unwrap_or((0.0, 1.0))
}

/// Maximum discordant pair count accepted by [`mcnemar_exact`].
pub const MAX_MCNEMAR_DISCORDANT: u64 = 10_000;

/// Two-sided exact McNemar p (binomial on `b + c` discordant pairs, p = 0.5).
///
/// # Errors
///
/// Returns [`StatsError::Value`] when `b + c` overflows or exceeds
/// [`MAX_MCNEMAR_DISCORDANT`].
pub fn mcnemar_exact(b: u64, c: u64) -> Result<f64> {
    let n = b
        .checked_add(c)
        .ok_or_else(|| StatsError::Value("discordant pair count overflow".to_owned()))?;
    if n == 0 {
        return Ok(1.0);
    }
    if n > MAX_MCNEMAR_DISCORDANT {
        return Err(StatsError::Value(
            "discordant pair count exceeds supported exact limit".to_owned(),
        ));
    }
    let k = b.min(c);
    let mut term = BigInt::one();
    let mut tail = BigInt::one();
    for i in 0..k {
        term = term * BigInt::from(n - i) / BigInt::from(i + 1);
        tail += &term;
    }
    let exponent = usize::try_from(n).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
    Ok(
        BigRational::new(tail * BigInt::from(2), BigInt::one() << exponent)
            .to_f64()
            .unwrap_or(0.0)
            .min(1.0),
    )
}

/// One measured continuation episode.
#[derive(Clone, Debug, Deserialize)]
pub struct Episode {
    /// Terminal status; only `"ran"` episodes are scored.
    #[serde(default = "default_status")]
    pub status: String,
    /// Task family identifier.
    pub family: String,
    /// Arm label; the reference arm is `full` by default.
    pub policy: String,
    /// Instance identifier, unique within a policy.
    pub instance: String,
    /// Model identifier; all scored episodes must agree.
    #[serde(default)]
    pub model: Option<String>,
    /// Generation limit shared by all scored episodes.
    #[serde(default)]
    pub num_predict: Option<Number>,
    /// Whether the episode reached its goal.
    pub success: bool,
    /// Rule violations recorded for the episode.
    pub violation: u64,
    /// Parse failures recorded for the episode.
    pub parse_errors: u64,
    /// Recorded actions, used for stop-marker counts.
    #[serde(default)]
    pub actions: Vec<String>,
    /// Model calls issued by the episode.
    pub calls: u64,
    /// Turns taken by the episode.
    pub turns: u64,
    /// Checkpoint character count.
    pub checkpoint_chars: u64,
    /// Prompt tokens metered for the episode.
    pub prompt_tokens: u64,
    /// Output tokens metered for the episode.
    pub output_tokens: u64,
    /// Parsed actions rejected by the environment; absent in legacy rows.
    #[serde(default)]
    pub rejected_actions: Option<u64>,
}

/// Status applied when an episode does not carry one.
fn default_status() -> String {
    "ran".to_owned()
}

/// Per-policy statistics over complete instance pairs.
#[derive(Clone, Debug, Serialize)]
pub struct PolicyRow {
    /// Complete paired instances.
    pub n: u64,
    /// Successful instances.
    pub success: u64,
    /// Success rate rounded to three decimals (`None` without pairs).
    pub rate: Option<f64>,
    /// Wilson 95% interval for the rate, rounded to three decimals.
    pub wilson95: [f64; 2],
    /// Rule violations across paired instances.
    pub violations: u64,
    /// Parse failures across paired instances.
    pub parse_errors: u64,
    /// Length-stop markers across paired instances.
    pub length_stops: u64,
    /// Empty-stop markers across paired instances.
    pub empty_stops: u64,
    /// Model calls across paired instances.
    pub calls: u64,
    /// Turns across paired instances.
    pub turns: u64,
    /// Mean checkpoint characters, rounded to one decimal.
    pub checkpoint_chars_mean: Option<f64>,
    /// Prompt tokens across paired instances.
    pub prompt_tokens: u64,
    /// Output tokens across paired instances.
    pub output_tokens: u64,
    /// Parsed actions rejected by the environment, when every paired row reports them.
    pub rejected_actions: Option<u64>,
    /// Parse errors plus parsed rejections plus violations, when fully known.
    pub invalid_actions: Option<u64>,
    /// Successful instances with no parse errors, rejections, or violations.
    pub clean_success: Option<u64>,
    /// Clean success rate rounded to three decimals (`None` without pairs).
    pub clean_rate: Option<f64>,
    /// Reference breaks caused by the arm (non-reference policies only).
    pub breaks_vs_ref: Option<u64>,
    /// Reference failures fixed by the arm (non-reference policies only).
    pub fixes_vs_ref: Option<u64>,
    /// Exact McNemar p against the reference (non-reference policies only).
    pub mcnemar_p: Option<f64>,
    /// Rate difference against the reference, rounded to three decimals.
    pub delta_rate: Option<f64>,
    /// Mean turn delta on instances both arms succeeded.
    pub mean_turn_delta_both_success: Option<f64>,
}

/// Family rows plus the history-validity marker.
#[derive(Clone, Debug)]
pub struct FamilyReport {
    /// Policy rows in reporting order (reference arm first).
    pub rows: Vec<(String, PolicyRow)>,
    /// Whether the head-only arm regressed against the reference.
    pub history_needed: Option<bool>,
}

/// Marker nested under the `_validity` key.
#[derive(Serialize)]
struct ValidityMarker {
    history_needed: Option<bool>,
}

impl Serialize for FamilyReport {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.rows.len() + 1))?;
        for (policy, row) in &self.rows {
            map.serialize_entry(policy, row)?;
        }
        map.serialize_entry(
            "_validity",
            &ValidityMarker {
                history_needed: self.history_needed,
            },
        )?;
        map.end()
    }
}

/// Full paired report across families.
#[derive(Clone, Debug)]
pub struct PairedReport {
    /// The reference arm label.
    pub reference: String,
    /// Families with their rows, in sorted family order.
    pub families: Vec<(String, FamilyReport)>,
    /// Shared generation limit, when every scored episode reported one.
    pub num_predict: Option<Number>,
}

/// Adapter serializing family reports as a JSON object.
struct FamiliesView<'a>(&'a [(String, FamilyReport)]);

impl Serialize for FamiliesView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (family, report) in self.0 {
            map.serialize_entry(family, report)?;
        }
        map.end()
    }
}

impl Serialize for PairedReport {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("reference", &self.reference)?;
        if let Some(limit) = &self.num_predict {
            map.serialize_entry("num_predict", limit)?;
        }
        map.serialize_entry("families", &FamiliesView(&self.families))?;
        map.end()
    }
}

/// Paired, per-family report over continuation episodes.
///
/// Only `"ran"` episodes are scored, all of them must come from one model
/// and share one generation limit, and instances must be unique within a
/// policy. Every policy is compared to the `reference` arm on the
/// instances both arms completed.
///
/// # Errors
///
/// Returns [`StatsError::Value`] with the reference messages when the
/// generation limits are mixed or invalid, the models are mixed, an
/// instance repeats within a policy, or a summary overflows the supported
/// range.
pub fn paired_report(episodes: &[Episode], reference: &str) -> Result<PairedReport> {
    let eps: Vec<&Episode> = episodes.iter().filter(|ep| ep.status == "ran").collect();
    let limit = eps.first().and_then(|ep| ep.num_predict.clone());
    for ep in &eps {
        if let Some(value) = &ep.num_predict {
            validate_num_predict(value)?;
        }
        if ep.num_predict != limit {
            return Err(StatsError::Value("mixed num_predict limits".to_owned()));
        }
    }
    let models: HashSet<&Option<String>> = eps.iter().map(|ep| &ep.model).collect();
    if models.len() > 1 {
        return Err(StatsError::Value("mixed model results".to_owned()));
    }
    let mut by: HashMap<(String, String), HashMap<String, &Episode>> = HashMap::new();
    for ep in &eps {
        let arm = by
            .entry((ep.family.clone(), ep.policy.clone()))
            .or_default();
        if arm.contains_key(&ep.instance) {
            return Err(StatsError::Value(
                "duplicate instance within policy".to_owned(),
            ));
        }
        arm.insert(ep.instance.clone(), ep);
    }
    let families: BTreeSet<String> = by.keys().map(|(family, _)| family.clone()).collect();
    let mut policies: Vec<String> = by
        .keys()
        .map(|(_, policy)| policy.clone())
        .collect::<BTreeSet<String>>()
        .into_iter()
        .collect();
    policies.sort_by(|a, b| (a != reference, a.as_str()).cmp(&(b != reference, b.as_str())));
    let mut family_reports = Vec::with_capacity(families.len());
    for family in families {
        let reference_arm = by.get(&(family.clone(), reference.to_owned()));
        let mut rows = Vec::with_capacity(policies.len());
        for policy in &policies {
            let arm = by.get(&(family.clone(), policy.clone()));
            let row = policy_row(policy == reference, arm, reference_arm)?;
            rows.push((policy.clone(), row));
        }
        let history_needed = match reference {
            "full" => rows
                .iter()
                .find(|(name, _)| name == "head_only")
                .filter(|(_, row)| row.n > 0)
                .map(|(_, row)| row.breaks_vs_ref.unwrap_or(0) > row.fixes_vs_ref.unwrap_or(0)),
            _ => None,
        };
        family_reports.push((
            family.clone(),
            FamilyReport {
                rows,
                history_needed,
            },
        ));
    }
    Ok(PairedReport {
        reference: reference.to_owned(),
        families: family_reports,
        num_predict: limit,
    })
}

/// Build the row for one policy against the reference arm.
fn policy_row(
    is_reference: bool,
    arm: Option<&HashMap<String, &Episode>>,
    reference_arm: Option<&HashMap<String, &Episode>>,
) -> Result<PolicyRow> {
    let empty: HashMap<String, &Episode> = HashMap::new();
    let arm = arm.unwrap_or(&empty);
    let reference_arm = reference_arm.unwrap_or(&empty);
    let mut ids: Vec<&String> = arm
        .keys()
        .filter(|id| reference_arm.contains_key(*id))
        .collect();
    ids.sort();
    let n = ids.len() as u64;
    let mut success = 0u64;
    let mut violations = 0u128;
    let mut parse_errors = 0u128;
    let mut length_stops = 0u128;
    let mut empty_stops = 0u128;
    let mut calls = 0u128;
    let mut turns = 0u128;
    let mut checkpoint_chars = 0u128;
    let mut prompt_tokens = 0u128;
    let mut output_tokens = 0u128;
    let mut rejected_total = 0u128;
    let mut clean_total = 0u64;
    let mut rejected_known = true;
    for id in &ids {
        let episode = &arm[*id];
        if episode.success {
            success += 1;
        }
        violations += u128::from(episode.violation);
        parse_errors += u128::from(episode.parse_errors);
        match episode.rejected_actions {
            Some(rejected) => {
                rejected_total += u128::from(rejected);
                if episode.success
                    && episode.violation == 0
                    && episode.parse_errors == 0
                    && rejected == 0
                {
                    clean_total += 1;
                }
            }
            None => rejected_known = false,
        }
        length_stops += episode
            .actions
            .iter()
            .filter(|action| action.as_str() == "<incomplete:length>")
            .count() as u128;
        empty_stops += episode
            .actions
            .iter()
            .filter(|action| action.as_str() == "<incomplete:empty>")
            .count() as u128;
        calls += u128::from(episode.calls);
        turns += u128::from(episode.turns);
        checkpoint_chars += u128::from(episode.checkpoint_chars);
        prompt_tokens += u128::from(episode.prompt_tokens);
        output_tokens += u128::from(episode.output_tokens);
    }
    let rate = if ids.is_empty() {
        None
    } else {
        Some(round_places(exact_ratio(u128::from(success), n), 3))
    };
    let (low, high) = wilson(success, n, DEFAULT_WILSON_Z);
    let checkpoint_chars_mean = if ids.is_empty() {
        None
    } else {
        Some(round_places(exact_ratio(checkpoint_chars, n), 1))
    };
    // Legacy summaries without replay cannot establish a clean trajectory.
    let (rejected_actions, invalid_actions, clean_success, clean_rate) = if rejected_known {
        let rejected = narrow_u64(rejected_total)?;
        let invalid = narrow_u64(parse_errors + rejected_total + violations)?;
        let clean_rate = if ids.is_empty() {
            None
        } else {
            Some(round_places(exact_ratio(u128::from(clean_total), n), 3))
        };
        (Some(rejected), Some(invalid), Some(clean_total), clean_rate)
    } else {
        (None, None, None, None)
    };
    let extras = if is_reference {
        (None, None, None, None, None)
    } else {
        discordant_extras(&ids, arm, reference_arm)?
    };
    Ok(PolicyRow {
        n,
        success,
        rate,
        wilson95: [round_places(low, 3), round_places(high, 3)],
        violations: narrow_u64(violations)?,
        parse_errors: narrow_u64(parse_errors)?,
        length_stops: narrow_u64(length_stops)?,
        empty_stops: narrow_u64(empty_stops)?,
        calls: narrow_u64(calls)?,
        turns: narrow_u64(turns)?,
        checkpoint_chars_mean,
        prompt_tokens: narrow_u64(prompt_tokens)?,
        output_tokens: narrow_u64(output_tokens)?,
        rejected_actions,
        invalid_actions,
        clean_success,
        clean_rate,
        breaks_vs_ref: extras.0,
        fixes_vs_ref: extras.1,
        mcnemar_p: extras.2,
        delta_rate: extras.3,
        mean_turn_delta_both_success: extras.4,
    })
}

type DiscordantExtras = (
    Option<u64>,
    Option<u64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
);

/// Discordant-pair extras of a non-reference policy row.
fn discordant_extras(
    ids: &[&String],
    arm: &HashMap<String, &Episode>,
    reference_arm: &HashMap<String, &Episode>,
) -> Result<DiscordantExtras> {
    let mut breaks = 0u64;
    let mut fixes = 0u64;
    let mut both_sum = 0i128;
    let mut both_count = 0u64;
    for id in ids {
        let episode = &arm[*id];
        let reference_episode = &reference_arm[*id];
        if reference_episode.success && !episode.success {
            breaks += 1;
        }
        if episode.success && !reference_episode.success {
            fixes += 1;
        }
        if reference_episode.success && episode.success {
            both_count += 1;
            both_sum += i128::from(episode.turns) - i128::from(reference_episode.turns);
        }
    }
    let delta_rate = if ids.is_empty() {
        None
    } else {
        Some(round_places(
            exact_ratio(i128::from(fixes) - i128::from(breaks), ids.len() as u64),
            3,
        ))
    };
    let mean_turn_delta = if both_count == 0 {
        None
    } else {
        Some(round_places(exact_ratio(both_sum, both_count), 3))
    };
    Ok((
        Some(breaks),
        Some(fixes),
        Some(mcnemar_exact(breaks, fixes)?),
        delta_rate,
        mean_turn_delta,
    ))
}

/// Reject generation limits outside the supported window.
fn validate_num_predict(value: &Number) -> Result<()> {
    if value
        .as_u64()
        .is_some_and(|limit| (1..=4096).contains(&limit))
    {
        Ok(())
    } else {
        Err(StatsError::Value(
            "num_predict must be an integer from 1 to 4096".to_owned(),
        ))
    }
}

/// Correctly rounded integer ratio, matching reference division.
fn exact_ratio(numer: impl Into<BigInt>, denom: u64) -> f64 {
    BigRational::new(numer.into(), BigInt::from(denom))
        .to_f64()
        .unwrap_or(0.0)
}

/// Round to `places` decimals, half to even, like the reference `round`.
fn round_places(value: f64, places: usize) -> f64 {
    let text = format!("{value:.places$}");
    text.parse().unwrap_or(value)
}

/// Render a paired report as a Markdown document.
pub fn markdown(report: &PairedReport) -> String {
    let mut lines: Vec<String> = Vec::new();
    if let Some(limit) = &report.num_predict {
        lines.push(format!("Requested num_predict: {limit}"));
    }
    for (family, family_report) in &report.families {
        lines.push(format!("### {family}"));
        lines.push(format!(
            "| policy | n | success | rate [Wilson95] | breaks/fixes vs {} | McNemar p | \
             Δturns (both ok) | violations | parse err | length | empty | calls | ckpt chars | \
             rejected | invalid | clean/n |",
            report.reference
        ));
        lines.push(format!("|{}", "---|".repeat(16)));
        for (policy, row) in &family_report.rows {
            lines.push(policy_line(policy, row));
        }
        if report.reference == "full" {
            let needed = match family_report.history_needed {
                Some(true) => "True",
                Some(false) => "False",
                None => "None",
            };
            lines.push(format!("history needed (head_only < full): {needed}\n"));
        }
    }
    if !report.families.is_empty() {
        lines.push(
            "Invalid actions = parse errors + parsed rejections + violations. Clean wins have none."
                .to_owned(),
        );
        lines.push(
            "Length and empty stops are included in parse errors; older traces may lack \
             these markers."
                .to_owned(),
        );
    }
    lines.join("\n")
}

/// One Markdown table line for a policy row.
fn policy_line(policy: &str, row: &PolicyRow) -> String {
    let lo = repr_f64(row.wilson95[0]);
    let hi = repr_f64(row.wilson95[1]);
    let rate = match row.rate {
        Some(value) => repr_f64(value),
        None => "None".to_owned(),
    };
    let chars = match row.checkpoint_chars_mean {
        Some(value) => repr_f64(value),
        None => "None".to_owned(),
    };
    let bf = match (row.breaks_vs_ref, row.fixes_vs_ref) {
        (Some(breaks), Some(fixes)) => format!("{breaks}/{fixes}"),
        _ => "ref".to_owned(),
    };
    let p = match row.mcnemar_p {
        Some(value) if 0.0 < value && value < 0.0001 => format_g(value, 4),
        Some(value) => repr_f64(value),
        None => String::new(),
    };
    let dt = match (&row.breaks_vs_ref, &row.mean_turn_delta_both_success) {
        (None, _) => String::new(),
        (Some(_), Some(value)) => repr_f64(*value),
        (Some(_), None) => "None".to_owned(),
    };
    let n = row.n;
    let extra = match (row.rejected_actions, row.invalid_actions, row.clean_success) {
        (Some(rejected), Some(invalid), Some(clean)) if n > 0 => {
            format!("{rejected} | {invalid} | {clean}/{n}")
        }
        _ => "— | — | —".to_owned(),
    };
    format!(
        "| {policy} | {} | {} | {rate} [{lo}, {hi}] | {bf} | {p} | {dt} | {} | {} | {} | {} | \
         {} | {chars} | {extra} |",
        n,
        row.success,
        row.violations,
        row.parse_errors,
        row.length_stops,
        row.empty_stops,
        row.calls
    )
}

/// Format a float with the reference general format at `precision`
/// significant digits, stripping trailing zeros.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_g(value: f64, precision: usize) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_owned()
        } else {
            "0".to_owned()
        };
    }
    let negative = value < 0.0;
    let magnitude = if negative { -value } else { value };
    let scientific = format!("{magnitude:e}");
    let Some((mantissa, exponent_text)) = scientific.split_once('e') else {
        return repr_f64(value);
    };
    let Ok(exponent) = exponent_text.parse::<i64>() else {
        return repr_f64(value);
    };
    let mut digits: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).collect();
    while digits.len() > 1 && digits.last() == Some(&b'0') {
        digits.pop();
    }
    let mut decpt = exponent + 1;
    if digits.len() > precision {
        let cut = precision;
        let mut round_up = false;
        if digits[cut] > b'5' {
            round_up = true;
        } else if digits[cut] == b'5' {
            if digits[cut + 1..].iter().any(|digit| *digit != b'0') {
                round_up = true;
            } else {
                round_up = (digits[cut - 1] - b'0') % 2 == 1;
            }
        }
        digits.truncate(cut);
        if round_up {
            let mut index = digits.len();
            loop {
                if index == 0 {
                    digits.insert(0, b'1');
                    decpt += 1;
                    break;
                }
                index -= 1;
                if digits[index] == b'9' {
                    digits[index] = b'0';
                } else {
                    digits[index] += 1;
                    break;
                }
            }
        }
        while digits.len() > 1 && digits.last() == Some(&b'0') {
            digits.pop();
        }
    }
    let text = digits
        .iter()
        .map(|digit| (*digit as char).to_string())
        .collect::<String>();
    let precision_i64 = i64::try_from(precision).unwrap_or(i64::MAX);
    let body = if decpt < -3 || decpt > precision_i64 {
        let mut out = String::new();
        out.push_str(&text[..1]);
        if text.len() > 1 {
            out.push('.');
            out.push_str(&text[1..]);
        }
        out.push('e');
        let exp = decpt - 1;
        if exp < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        if exp.abs() < 10 {
            out.push('0');
        }
        out.push_str(&exp.abs().to_string());
        out
    } else if decpt <= 0 {
        format!("0.{}{}", "0".repeat((-decpt) as usize), text)
    } else if decpt as usize >= text.len() {
        format!("{}{}", text, "0".repeat(decpt as usize - text.len()))
    } else {
        format!("{}.{}", &text[..decpt as usize], &text[decpt as usize..])
    };
    if negative { format!("-{body}") } else { body }
}
