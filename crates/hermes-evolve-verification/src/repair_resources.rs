//! Optional resource veto for a paired, externally measured repair panel.

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, strict_i64};
use crate::util::{StringList, rational_to_f64};

fn positive_measure(value: Option<&Value>) -> Result<u64> {
    let Some(value) = value.and_then(strict_i64).filter(|number| *number > 0) else {
        return Err(VerificationError::Value(
            "expected a positive integer resource measurement or limit".to_owned(),
        ));
    };
    u64::try_from(value)
        .map_err(|_| VerificationError::Value("resource measurement overflow".to_owned()))
}

fn read_run(run: &Value, cases: &[String]) -> Result<(Vec<u64>, u64, bool)> {
    let Some(run_object) = run.as_object() else {
        return Err(VerificationError::Value(
            "resource evidence differs from tested source or runtime".to_owned(),
        ));
    };
    let Some(data) = run_object.get("resources").and_then(Value::as_object) else {
        return Err(VerificationError::Value(
            "resource evidence differs from tested source or runtime".to_owned(),
        ));
    };
    let report = run_object.get("report").and_then(Value::as_object);
    for key in ["source_sha256", "runtime"] {
        let Some(value) = data.get(key) else {
            return Err(VerificationError::Value(
                "resource evidence differs from tested source or runtime".to_owned(),
            ));
        };
        let matching = report.and_then(|object| object.get(key)) == Some(value);
        if !matching {
            return Err(VerificationError::Value(
                "resource evidence differs from tested source or runtime".to_owned(),
            ));
        }
    }
    let Some(rows) = data.get("samples").and_then(Value::as_array) else {
        return Err(VerificationError::Value(
            "incomplete resource observations".to_owned(),
        ));
    };
    if rows.len() != cases.len() {
        return Err(VerificationError::Value(
            "incomplete resource observations".to_owned(),
        ));
    }
    let mut cpu = Vec::with_capacity(cases.len());
    let mut all_correct = true;
    for (digest, row) in cases.iter().zip(rows) {
        let Some(parts) = row.as_array().filter(|parts| parts.len() == 3) else {
            return Err(VerificationError::Value(
                "expected ordered [case digest, output correct, median CPU ns] rows".to_owned(),
            ));
        };
        let correct = match parts.get(1) {
            Some(Value::Bool(flag)) => *flag,
            _ => {
                return Err(VerificationError::Value(
                    "expected ordered [case digest, output correct, median CPU ns] rows".to_owned(),
                ));
            }
        };
        if parts[0].as_str() != Some(digest.as_str()) {
            return Err(VerificationError::Value(
                "expected ordered [case digest, output correct, median CPU ns] rows".to_owned(),
            ));
        }
        cpu.push(positive_measure(parts.get(2))?);
        all_correct &= correct;
    }
    let peak = positive_measure(data.get("peak_rss_bytes"))?;
    Ok((cpu, peak, all_correct))
}

fn median(mut values: Vec<BigRational>) -> BigRational {
    values.sort();
    let count = values.len();
    if count % 2 == 1 {
        values[count / 2].clone()
    } else {
        (values[count / 2 - 1].clone() + values[count / 2].clone())
            / BigRational::from_integer(BigInt::from(2))
    }
}

/// Apply exact inclusive CPU and RSS ceilings to a measured repair panel.
pub fn screen<S>(
    baseline: &Value,
    candidate: &Value,
    cases: &S,
    cpu_percent: i64,
    rss_percent: i64,
) -> Result<Value>
where
    S: StringList + ?Sized,
{
    let case_list = cases.strings()?;
    if case_list.is_empty() || !case_list.iter().all(|case| is_sha256_str(case)) {
        return Err(VerificationError::Value(
            "expected distinct frozen case digests".to_owned(),
        ));
    }
    let unique: std::collections::BTreeSet<&String> = case_list.iter().collect();
    if unique.len() != case_list.len() {
        return Err(VerificationError::Value(
            "expected distinct frozen case digests".to_owned(),
        ));
    }
    let (before, base_peak, clean) = read_run(baseline, &case_list)?;
    if !clean {
        return Err(VerificationError::Value(
            "resource controls must already succeed on baseline".to_owned(),
        ));
    }
    let (after, peak, correct) = read_run(candidate, &case_list)?;
    let ratios: Vec<BigRational> = before
        .iter()
        .zip(&after)
        .filter_map(|(base, current)| {
            if *base == 0 {
                None
            } else {
                Some(BigRational::new(
                    BigInt::from(*current),
                    BigInt::from(*base),
                ))
            }
        })
        .collect();
    if ratios.len() != case_list.len() {
        return Err(VerificationError::Value(
            "expected a positive integer resource measurement or limit".to_owned(),
        ));
    }
    let cpu_ratio = median(ratios);
    let rss = if base_peak == 0 {
        return Err(VerificationError::Value(
            "expected a positive integer resource measurement or limit".to_owned(),
        ));
    } else {
        BigRational::new(BigInt::from(peak), BigInt::from(base_peak))
    };
    if cpu_percent <= 0 || rss_percent <= 0 {
        return Err(VerificationError::Value(
            "expected a positive integer resource measurement or limit".to_owned(),
        ));
    }
    let hundred = BigRational::from_integer(BigInt::from(100));
    let cpu_ok =
        cpu_ratio.clone() * hundred.clone() <= BigRational::from_integer(BigInt::from(cpu_percent));
    let rss_ok = rss.clone() * hundred <= BigRational::from_integer(BigInt::from(rss_percent));
    Ok(json!({
        "cases": case_list.len(),
        "correct": correct,
        "median_cpu_ratio": rational_to_f64(&cpu_ratio)?,
        "peak_rss_ratio": rational_to_f64(&rss)?,
        "cpu_ok": cpu_ok,
        "rss_ok": rss_ok,
    }))
}
