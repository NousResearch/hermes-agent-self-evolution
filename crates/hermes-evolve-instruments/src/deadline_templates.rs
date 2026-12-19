//! Compile proposed Kanban test data, never model-supplied Python or format strings.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_array, invalid, json_int, keys_equal};

/// Check whether a year is a leap year in the proleptic Gregorian calendar.
fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Return the number of days in the given month.
fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Compute days since the Unix epoch for a civil date.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = (month + 9) % 12;
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Parse a two-digit ASCII number at a byte range.
fn two_digits(bytes: &[u8], start: usize, end: usize) -> Option<i64> {
    let slice = bytes.get(start..end)?;
    if slice.len() != 2 || !slice.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let tens = i64::from(slice.first()?.checked_sub(b'0')?);
    let ones = i64::from(slice.get(1)?.checked_sub(b'0')?);
    Some(tens * 10 + ones)
}

/// Validate a canonical UTC offset and return its offset seconds.
fn offset_seconds(remainder: &str) -> Option<i64> {
    let bytes = remainder.as_bytes();
    let sign = match bytes.first()? {
        b'+' => 1_i64,
        b'-' => -1_i64,
        _ => return None,
    };
    let hours = two_digits(bytes, 1, 3)?;
    if bytes.get(3) != Some(&b':') {
        return None;
    }
    let minutes = two_digits(bytes, 4, 6)?;
    if hours > 23 || minutes > 59 {
        return None;
    }
    let mut total = sign * (hours * 3600 + minutes * 60);
    let canonical = if bytes.len() == 9 {
        if bytes.get(6) != Some(&b':') {
            return None;
        }
        let seconds = two_digits(bytes, 7, 9)?;
        if seconds > 59 {
            return None;
        }
        if seconds == 0 {
            return None;
        }
        total += sign * seconds;
        let display_sign = if total < 0 { '-' } else { '+' };
        format!("{display_sign}{hours:02}:{minutes:02}:{seconds:02}")
    } else if bytes.len() == 6 {
        let display_sign = if total < 0 { '-' } else { '+' };
        format!("{display_sign}{hours:02}:{minutes:02}")
    } else {
        return None;
    };
    if canonical == remainder {
        Some(total)
    } else {
        None
    }
}

/// Classify a host date as naive epoch seconds or a rejected offset form.
fn parse_host_date(date: &str) -> std::result::Result<std::result::Result<i64, ()>, ()> {
    let bytes = date.as_bytes();
    if bytes.len() < 19 {
        return Err(());
    }
    if bytes.get(4) != Some(&b'-')
        || bytes.get(7) != Some(&b'-')
        || bytes.get(10) != Some(&b'T')
        || bytes.get(13) != Some(&b':')
        || bytes.get(16) != Some(&b':')
    {
        return Err(());
    }
    let year_bytes = bytes.get(..4).ok_or(())?;
    if !year_bytes.iter().all(u8::is_ascii_digit) {
        return Err(());
    }
    let year_text = std::str::from_utf8(year_bytes).map_err(|_| ())?;
    let year = year_text.parse::<i64>().map_err(|_| ())?;
    let month = two_digits(bytes, 5, 7).ok_or(())?;
    let day = two_digits(bytes, 8, 10).ok_or(())?;
    let hour = two_digits(bytes, 11, 13).ok_or(())?;
    let minute = two_digits(bytes, 14, 16).ok_or(())?;
    let second = two_digits(bytes, 17, 19).ok_or(())?;
    if !(1..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(());
    }
    let epoch = days_from_civil(year, month, day)
        .checked_mul(86_400)
        .and_then(|days| days.checked_add(hour * 3600 + minute * 60 + second))
        .ok_or(())?;
    let remainder = date.get(19..).unwrap_or("");
    if remainder.is_empty() {
        return Ok(Ok(epoch));
    }
    if offset_seconds(remainder).is_some() {
        return Ok(Err(()));
    }
    Err(())
}

/// Return the integer timestamp for one stamp, truncating positive fractions.
fn stamp_epoch(naive: i64, offset: i64, fraction: bool) -> Result<i64> {
    let base = naive
        .checked_sub(offset)
        .ok_or_else(|| crate::error::InstrumentsError::Value("timestamp overflow".to_owned()))?;
    if !fraction || base >= 0 {
        Ok(base)
    } else {
        base.checked_add(1)
            .ok_or_else(|| crate::error::InstrumentsError::Value("timestamp overflow".to_owned()))
    }
}

/// Expand proposed templates and host dates into a reason expectation map.
pub fn expand(templates: &Value, dates: &Value) -> Result<Value> {
    let template_list = as_array(templates, "expected 1–64 templates")?;
    if template_list.is_empty() || template_list.len() > 64 {
        return invalid("expected 1–64 templates");
    }
    let date_list = as_array(dates, "expected 1–32 host dates")?;
    if date_list.is_empty() || date_list.len() > 32 {
        return invalid("expected 1–32 host dates");
    }
    let mut parsed_dates = Vec::with_capacity(date_list.len());
    for date_value in date_list {
        let Some(date) = date_value.as_str() else {
            return invalid("expected YYYY-MM-DDTHH:MM:SS");
        };
        match parse_host_date(date) {
            Ok(Ok(epoch)) => {
                if date.len() != 19 {
                    return invalid("host dates must have no offset");
                }
                parsed_dates.push((date.to_owned(), epoch));
            }
            Ok(Err(())) => return invalid("host dates must have no offset"),
            Err(()) => return invalid("expected YYYY-MM-DDTHH:MM:SS"),
        }
    }
    let zones = [("Z", 0_i64), ("+05:30", 19_800), ("-07:00", -25_200)];
    let fractions = [("", false), (".125", true), (",125", true)];
    let mut stamps: BTreeMap<String, i64> = BTreeMap::new();
    for (date, naive) in &parsed_dates {
        for (zone, offset) in zones {
            for (fraction, fractional) in fractions {
                let epoch = stamp_epoch(*naive, offset, fractional)?;
                stamps.insert(format!("{date}{fraction}{zone}"), epoch);
            }
        }
    }
    let mut panel: BTreeMap<String, Value> = BTreeMap::new();
    for template in template_list {
        let template_message = "invalid deadline template";
        let Some(object) = template.as_object() else {
            return invalid(template_message);
        };
        if !keys_equal(object, &["pattern", "expect"]) {
            return invalid(template_message);
        }
        let Some(pattern) = object.get("pattern").and_then(Value::as_str) else {
            return invalid(template_message);
        };
        let Some(expected) = object.get("expect").and_then(Value::as_str) else {
            return invalid(template_message);
        };
        let pattern_chars = pattern.chars().count();
        let placeholder_count = pattern.matches("{STAMP}").count();
        if pattern_chars > 400
            || placeholder_count != 1
            || !matches!(expected, "deadline" | "absent" | "reject")
        {
            return invalid("expected one literal {STAMP} and a known outcome");
        }
        for (stamp, epoch) in &stamps {
            let text = pattern.replace("{STAMP}", stamp);
            let value = if expected == "deadline" {
                json_int(i128::from(*epoch))?
            } else {
                Value::String(expected.to_owned())
            };
            if let Some(existing) = panel.get(&text) {
                if existing != &value {
                    return invalid("conflicting expectations for the same reason");
                }
            } else {
                panel.insert(text, value);
            }
        }
    }
    Ok(Value::Object(
        panel.into_iter().collect::<Map<String, Value>>(),
    ))
}
