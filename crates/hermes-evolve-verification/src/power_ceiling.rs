//! Opt-in, before a campaign: are there enough independent origins to show a
//! positive average gain?
//!
//! `DIR --campaign-sha256 DIGEST --gain-points N [--max-loss-points N]
//! [--promotion-attempts M]` reads a campaign that `rival-confirmation check`
//! accepts, changes nothing and runs no model. It bounds tests of "no origin
//! gains on average", which is not the null of the campaign's own sign-flip
//! test. With `--promotion-attempts M`, the 5% cutoff is shared by M
//! confirmations. Exit codes: 0 not ruled out; 1 too few origins; 2 refused.

use std::path::PathBuf;

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use serde_json::{Map, Value};

use crate::attempt_ledger::LedgerOutcome;
use crate::content_placebo::ALPHA;
use crate::error::{Result, VerificationError};
use crate::json::dumps_default;
use crate::rival_confirmation;
use crate::util::{finite_f64_value, rational_to_f64, u64_value};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "planning limit only; not a forecast, a score or permission to spend";

/// Smallest whole-point gain or loss accepted for one origin.
const MIN_POINTS: i64 = 1;
/// Largest whole-point gain or loss accepted for one origin.
const MAX_POINTS: i64 = 100;
/// Denominator of the significance level: 0.05 is one in twenty.
const ALPHA_DENOMINATOR: i64 = 20;
/// Smallest number of planned promotion attempts accepted.
const MIN_PROMOTION_ATTEMPTS: u64 = 1;
/// Largest number of planned promotion attempts accepted.
const MAX_PROMOTION_ATTEMPTS: u64 = 10_000;
/// Hard stop for the origin search. Every valid point pair clears well before
/// this bound, so reaching it means the request is unusable.
const MAX_ORIGIN_SEARCH: usize = 10_000;

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// The refusal shared by every unusable promotion-attempt count.
fn attempts_error() -> VerificationError {
    value_error("promotion attempts must be a whole number from 1 to 10000")
}

/// Refuse a gain or loss that is not a whole point from 1 to 100.
fn checked_points(value: i64) -> Result<()> {
    if (MIN_POINTS..=MAX_POINTS).contains(&value) {
        Ok(())
    } else {
        Err(value_error(
            "gain and loss must be whole points from 1 to 100",
        ))
    }
}

/// Refuse a promotion-attempt count outside the supported bound.
fn checked_attempt_count(attempts: u64) -> Result<u64> {
    if (MIN_PROMOTION_ATTEMPTS..=MAX_PROMOTION_ATTEMPTS).contains(&attempts) {
        Ok(attempts)
    } else {
        Err(attempts_error())
    }
}

/// Validate a signed promotion-attempt count before any unsigned use.
fn checked_attempts(value: i64) -> Result<u64> {
    let attempts = u64::try_from(value).map_err(|_| attempts_error())?;
    checked_attempt_count(attempts)
}

/// Fewest independent origins at which a valid 5% test of the mean can reach
/// full power at a steady gain. Exact.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] unless `gain` and `loss` are whole
/// points from 1 to 100.
pub fn origins_needed(gain: i64, loss: i64) -> Result<usize> {
    origins_needed_with_attempts(gain, loss, 1)
}

/// Fewest independent origins at which a valid test of the mean can reach
/// full power at a steady gain when `attempts` confirmations share the 5%
/// cutoff. Exact.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] unless `gain` and `loss` are whole
/// points from 1 to 100 and `attempts` is from 1 to 10000.
pub fn origins_needed_with_attempts(gain: i64, loss: i64, attempts: u64) -> Result<usize> {
    checked_points(gain)?;
    checked_points(loss)?;
    checked_attempt_count(attempts)?;
    let numerator_step = BigInt::from(loss) + BigInt::from(gain);
    let denominator_step = BigInt::from(loss);
    let threshold_multiplier = BigInt::from(ALPHA_DENOMINATOR) * BigInt::from(attempts);
    let mut numerator = BigInt::one();
    let mut denominator = BigInt::one();
    for origins in 1..=MAX_ORIGIN_SEARCH {
        numerator *= &numerator_step;
        denominator *= &denominator_step;
        let threshold = &denominator * &threshold_multiplier;
        if numerator >= threshold {
            return Ok(origins);
        }
    }
    Err(value_error(
        "origin requirement exceeds the supported bound",
    ))
}

/// Most power any valid test of the mean can have if no origin's average gain
/// exceeds `gain`. Exact, and bounded by one.
///
/// At a steady gain, a yes/no test can pass only once this reaches one; below
/// that, no valid test ever passes.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] unless `gain` and `loss` are whole
/// points from 1 to 100.
pub fn ceiling(origins: usize, gain: i64, loss: i64) -> Result<BigRational> {
    ceiling_with_attempts(origins, gain, loss, 1)
}

/// Most power any valid test of the mean can have when `attempts`
/// confirmations share the 5% cutoff. Exact, and bounded by one.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] unless `gain` and `loss` are whole
/// points from 1 to 100 and `attempts` is from 1 to 10000.
pub fn ceiling_with_attempts(
    origins: usize,
    gain: i64,
    loss: i64,
    attempts: u64,
) -> Result<BigRational> {
    checked_points(gain)?;
    checked_points(loss)?;
    checked_attempt_count(attempts)?;
    let needed = origins_needed_with_attempts(gain, loss, attempts)?;
    if origins >= needed {
        return Ok(BigRational::one());
    }
    let exponent = u32::try_from(origins)
        .map_err(|_| value_error("origin count exceeds the supported bound"))?;
    let numerator = (BigInt::from(loss) + BigInt::from(gain)).pow(exponent);
    let denominator =
        BigInt::from(loss).pow(exponent) * BigInt::from(ALPHA_DENOMINATOR) * BigInt::from(attempts);
    let limit = BigRational::new(numerator, denominator);
    if limit >= BigRational::one() {
        Ok(BigRational::one())
    } else {
        Ok(limit)
    }
}

/// The exact per-confirmation cutoff when `attempts` share the 5%.
fn promotion_cutoff(attempts: u64) -> BigRational {
    BigRational::new(
        BigInt::one(),
        BigInt::from(ALPHA_DENOMINATOR) * BigInt::from(attempts),
    )
}

/// Compare a reported p-value with an exact cutoff. Non-finite values never
/// pass.
fn below_cutoff(p_value: f64, cutoff: &BigRational) -> bool {
    match BigRational::from_float(p_value) {
        Some(value) => &value < cutoff,
        None => false,
    }
}

/// Fewest origins at which the shipped scorer can go below `cutoff` on a
/// unanimous gain.
fn flip_origins_needed(cutoff: &BigRational) -> Result<usize> {
    for origins in 1..=MAX_ORIGIN_SEARCH {
        let p_value = paired_permutation_pvalue(
            &vec![0.0_f64; origins],
            &vec![1.0_f64; origins],
            PairedPermutationOptions::default(),
        )?;
        if below_cutoff(p_value, cutoff) {
            return Ok(origins);
        }
    }
    Err(value_error(
        "sign-flip origin requirement exceeds the supported bound",
    ))
}

/// The shared-cutoff limits and the reachable sign-flip null.
fn promotion_attempts_report(
    origins: usize,
    gain: i64,
    loss: i64,
    minimum_gain: i64,
    attempts: u64,
) -> Result<Value> {
    let cutoff = promotion_cutoff(attempts);
    let limit = ceiling_with_attempts(origins, gain, loss, attempts)?;
    let limit_is_full = limit == BigRational::one();
    let needed = origins_needed_with_attempts(gain, loss, attempts)?;
    let needed = u64::try_from(needed)
        .map_err(|_| value_error("origin requirement exceeds the JSON integer range"))?;
    let baseline = vec![0.0_f64; origins];
    let best = paired_permutation_pvalue(
        &baseline,
        &vec![1.0_f64; origins],
        PairedPermutationOptions::default(),
    )?;
    let mixed_count = origins
        .checked_sub(1)
        .ok_or_else(|| value_error("promotion attempts need at least one origin"))?;
    let mut mixed = vec![2.0_f64; mixed_count];
    mixed.push(-1.0_f64);
    let mixed_p = paired_permutation_pvalue(
        &baseline,
        &mixed,
        PairedPermutationOptions {
            exact_max_n: 24,
            ..PairedPermutationOptions::default()
        },
    )?;
    let flip_needed = flip_origins_needed(&cutoff)?;
    let flip_needed = u64::try_from(flip_needed)
        .map_err(|_| value_error("origin requirement exceeds the JSON integer range"))?;
    let steady_gain_passes = below_cutoff(best, &cutoff) && gain >= minimum_gain;
    let no_ties_below = below_cutoff(mixed_p, &cutoff);

    let mut mean_fields = Map::new();
    mean_fields.insert(
        "max_power".to_owned(),
        finite_f64_value(rational_to_f64(&limit)?)?,
    );
    mean_fields.insert("max_power_exact".to_owned(), Value::from(limit.to_string()));
    mean_fields.insert(
        "steady_gain_can_pass".to_owned(),
        Value::from(limit_is_full),
    );
    mean_fields.insert("origins_needed".to_owned(), u64_value(needed));

    let mut flip_fields = Map::new();
    flip_fields.insert("smallest_p_value".to_owned(), finite_f64_value(best)?);
    flip_fields.insert("origins_needed".to_owned(), u64_value(flip_needed));
    flip_fields.insert(
        "steady_gain_passes".to_owned(),
        Value::from(steady_gain_passes),
    );
    flip_fields.insert(
        "no_ties_example_p_value".to_owned(),
        finite_f64_value(mixed_p)?,
    );
    flip_fields.insert(
        "no_ties_example_below_cutoff".to_owned(),
        Value::from(no_ties_below),
    );

    let mut report = Map::new();
    report.insert("declared".to_owned(), u64_value(attempts));
    report.insert("cutoff".to_owned(), Value::from(cutoff.to_string()));
    report.insert("used_by_campaign".to_owned(), Value::from(false));
    report.insert("mean_null".to_owned(), Value::Object(mean_fields));
    report.insert("flip_null".to_owned(), Value::Object(flip_fields));
    Ok(Value::Object(report))
}

/// Report whether a confirmation panel has enough independent origins to rule
/// out a test of the mean with the given steady gain and maximum loss.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for a plan without named families or a
/// usable minimum gain, and for a gain or loss outside whole points from 1 to
/// 100.
pub fn plan_power(plan: &Value, units: &[Vec<String>], gain: i64, loss: i64) -> Result<Value> {
    plan_power_with_attempts(plan, units, gain, loss, None)
}

/// Report whether a confirmation panel has enough independent origins when
/// `attempts` planned confirmations share the 5%. `None` leaves the report
/// unchanged.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for a plan without named families or a
/// usable minimum gain, a gain or loss outside whole points from 1 to 100, or
/// an attempt count outside 1 to 10000.
pub fn plan_power_with_attempts(
    plan: &Value,
    units: &[Vec<String>],
    gain: i64,
    loss: i64,
    attempts: Option<i64>,
) -> Result<Value> {
    checked_points(gain)?;
    checked_points(loss)?;
    let attempts = attempts.map(checked_attempts).transpose()?;
    let families = plan
        .get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named task families"))?;
    let minimum_gain = plan
        .get("min_gain_points")
        .and_then(Value::as_i64)
        .filter(|minimum| (MIN_POINTS..=MAX_POINTS).contains(minimum))
        .ok_or_else(|| value_error("plan needs a whole minimum gain"))?;
    let family_count = u64::try_from(families.len())
        .map_err(|_| value_error("family count exceeds the JSON integer range"))?;
    let unit_len = units.len();
    let limit = ceiling(unit_len, gain, loss)?;
    let unit_count = u64::try_from(unit_len)
        .map_err(|_| value_error("unit count exceeds the JSON integer range"))?;
    let needed = origins_needed(gain, loss)?;
    let needed = u64::try_from(needed)
        .map_err(|_| value_error("origin requirement exceeds the JSON integer range"))?;
    let smallest_p = paired_permutation_pvalue(
        &vec![0.0_f64; unit_len],
        &vec![1.0_f64; unit_len],
        PairedPermutationOptions::default(),
    )?;
    let mean_power_full = limit == BigRational::one();
    let flip_gain_passes = smallest_p < ALPHA && gain >= minimum_gain;

    let mut mean_fields = Map::new();
    mean_fields.insert("null".to_owned(), Value::from("no origin gains on average"));
    mean_fields.insert("used_by_campaign".to_owned(), Value::from(false));
    mean_fields.insert(
        "max_power".to_owned(),
        finite_f64_value(rational_to_f64(&limit)?)?,
    );
    mean_fields.insert(
        "steady_gain_can_pass".to_owned(),
        Value::from(mean_power_full),
    );
    mean_fields.insert("origins_needed".to_owned(), u64_value(needed));

    let mut flip_fields = Map::new();
    flip_fields.insert(
        "null".to_owned(),
        Value::from("in each origin, a gain and an equal loss are equally likely"),
    );
    flip_fields.insert("used_by_campaign".to_owned(), Value::from(true));
    flip_fields.insert("smallest_p_value".to_owned(), finite_f64_value(smallest_p)?);
    flip_fields.insert(
        "steady_gain_passes".to_owned(),
        Value::from(flip_gain_passes),
    );

    let shared = match attempts {
        Some(value) => Some(promotion_attempts_report(
            unit_len,
            gain,
            loss,
            minimum_gain,
            value,
        )?),
        None => None,
    };
    let decision_attempts = attempts.unwrap_or(1);
    let decision_limit = ceiling_with_attempts(unit_len, gain, loss, decision_attempts)?;
    let decision = if decision_limit == BigRational::one() {
        "not_ruled_out"
    } else {
        "too_few_origins"
    };
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("stage".to_owned(), Value::from("confirm"));
    report.insert("families".to_owned(), u64_value(family_count));
    report.insert("independent_units".to_owned(), u64_value(unit_count));
    report.insert("gain_points".to_owned(), Value::from(gain));
    report.insert("max_loss_points".to_owned(), Value::from(loss));
    report.insert("mean_null".to_owned(), Value::Object(mean_fields));
    report.insert("flip_null".to_owned(), Value::Object(flip_fields));
    if let Some(shared) = shared {
        report.insert("promotion_attempts".to_owned(), shared);
    }
    report.insert("decision".to_owned(), Value::from(decision));
    Ok(Value::Object(report))
}

/// Parsed arguments of the power-ceiling command.
struct PowerArgs {
    folder: PathBuf,
    campaign_sha256: String,
    gain_points: i64,
    max_loss_points: i64,
    promotion_attempts: Option<i64>,
}

fn parse_power_args(tokens: &[String]) -> Result<PowerArgs> {
    let mut folder: Option<String> = None;
    let mut campaign: Option<String> = None;
    let mut gain: Option<String> = None;
    let mut loss: Option<String> = None;
    let mut attempts: Option<String> = None;
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = &tokens[index];
        if let Some(rest) = token.strip_prefix("--") {
            let (name, inline) = match rest.split_once('=') {
                Some((name, value)) => (format!("--{name}"), Some(value.to_owned())),
                None => (token.clone(), None),
            };
            if !matches!(
                name.as_str(),
                "--campaign-sha256"
                    | "--gain-points"
                    | "--max-loss-points"
                    | "--promotion-attempts"
            ) {
                return Err(value_error(format!("unrecognized option: {token}")));
            }
            let value = if let Some(value) = inline {
                index += 1;
                value
            } else {
                let Some(value) = tokens.get(index + 1) else {
                    return Err(value_error(format!("expected a value for {name}")));
                };
                index += 2;
                value.clone()
            };
            let slot = match name.as_str() {
                "--campaign-sha256" => &mut campaign,
                "--gain-points" => &mut gain,
                "--max-loss-points" => &mut loss,
                _ => &mut attempts,
            };
            if slot.replace(value).is_some() {
                return Err(value_error(format!("repeated option {name}")));
            }
        } else {
            if folder.is_some() {
                return Err(value_error("expected one campaign folder"));
            }
            folder = Some(token.clone());
            index += 1;
        }
    }
    let folder = folder.ok_or_else(|| value_error("missing required campaign folder"))?;
    let campaign =
        campaign.ok_or_else(|| value_error("missing required option --campaign-sha256"))?;
    let gain = gain
        .ok_or_else(|| value_error("missing required option --gain-points"))?
        .parse::<i64>()
        .map_err(|_| value_error("--gain-points must be a whole number"))?;
    let loss = match loss {
        Some(text) => text
            .parse::<i64>()
            .map_err(|_| value_error("--max-loss-points must be a whole number"))?,
        None => MAX_POINTS,
    };
    let promotion_attempts = match attempts {
        Some(text) => Some(
            text.parse::<i64>()
                .map_err(|_| value_error("--promotion-attempts must be a whole number"))?,
        ),
        None => None,
    };
    Ok(PowerArgs {
        folder: PathBuf::from(folder),
        campaign_sha256: campaign,
        gain_points: gain,
        max_loss_points: loss,
        promotion_attempts,
    })
}

/// Run the power-ceiling command and capture its output.
///
/// `DIR --campaign-sha256 DIGEST --gain-points N [--max-loss-points N]
/// [--promotion-attempts M]` prints one report and exits 0 when the panel is
/// not ruled out, 1 when it has too few origins, and 2 on refusal.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let parsed = parse_power_args(args)?;
        let rivals = rival_confirmation::load(&parsed.folder, &parsed.campaign_sha256)?;
        let rival = rivals
            .first()
            .ok_or_else(|| value_error("campaign must list at least two rivals"))?;
        let units = rival.confirm_units().ok_or_else(|| {
            value_error("campaign records no origins, so its independent origins cannot be counted")
        })?;
        let report = plan_power_with_attempts(
            rival.plan("confirm"),
            units,
            parsed.gain_points,
            parsed.max_loss_points,
            parsed.promotion_attempts,
        )?;
        let decision = report
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(LedgerOutcome {
            exit_code: i32::from(decision != "not_ruled_out"),
            stdout: format!("{}\n", dumps_default(&report)?),
            stderr: String::new(),
        })
    })();
    match result {
        Ok(outcome) => outcome,
        Err(error) => LedgerOutcome {
            exit_code: 2,
            stdout: String::new(),
            stderr: format!("integrity failure: {}: {}\n", error.kind_name(), error),
        },
    }
}

/// Run the power-ceiling command, print its output, and return the code.
pub fn main(args: &[String]) -> i32 {
    let outcome = run_with_output(args);
    print!("{}", outcome.stdout);
    eprint!("{}", outcome.stderr);
    outcome.exit_code
}
