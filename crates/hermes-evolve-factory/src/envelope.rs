//! Search completion checks for Hermes Desktop's single-member gzip protocol.
//!
//! The module is self-contained: no Hermes import, no arbitrary code execution,
//! and no runtime Python. Only `eof`, `unconsumed_tail`, and `unused_data` are
//! mutable switches in the three-gene policy.

use serde_json::Value;

pub use crate::gzip::HARD_MAX_DECOMPRESSED_BYTES;
use crate::gzip::{gzip_compress, inflate_gzip};
use crate::json::{DumpOptions, PyJson, dump_python, mean_integral};
use crate::pyrandom::PythonRandom;
use crate::search::{Loss, METHODS, SearchConfig, replay_result, search};
use crate::{FactoryError, Result};

/// Observable fault switches: `(not eof, unconsumed_tail, unused_data)`.
pub type Faults = (bool, bool, bool);

/// Result of one fixture: `(valid JSON object, fault switches)`.
pub type FixtureResult = (bool, Faults);

/// One graded envelope task: `(fixture result, expected acceptance)`.
pub type EnvelopeTask = (FixtureResult, bool);

/// Feed a gzip payload to a fresh capped inflater and classify JSON validity.
///
/// Negative `cap` mirrors `zlib.decompress` raising `ValueError` for
/// `max_length < 0`; zero means no caller-side limit, matching Python `zlib`,
/// while [`HARD_MAX_DECOMPRESSED_BYTES`] is always enforced.
pub fn fixture(payload: &[u8], cap: i64) -> FixtureResult {
    if cap < 0 {
        return (false, (true, false, false));
    }
    let limit = if cap == 0 {
        HARD_MAX_DECOMPRESSED_BYTES
    } else {
        usize::try_from(cap)
            .unwrap_or(usize::MAX)
            .min(HARD_MAX_DECOMPRESSED_BYTES)
    };
    let outcome = inflate_gzip(payload, Some(limit));
    let valid = outcome.error.is_none() && json_bytes_is_object(&outcome.output);
    let faults = (
        !outcome.eof,
        !outcome.unconsumed_tail.is_empty(),
        !outcome.unused_data.is_empty(),
    );
    (valid, faults)
}

/// Build the standard positive and negative fixture suite for one payload.
pub fn cases(raw: &[u8], level: i32, exhaustive: bool) -> Result<Vec<EnvelopeTask>> {
    let packed = gzip_compress(raw, level)?;
    let raw_len = i64::try_from(raw.len()).unwrap_or(i64::MAX);
    let cap = raw_len.saturating_add(1);
    let mut tasks = Vec::new();
    tasks.push((fixture(&packed, cap), true));
    tasks.push((fixture(&packed, raw_len), true));
    tasks.push((fixture(&packed, raw_len.saturating_sub(1)), false));

    let mut appended_junk = packed.clone();
    appended_junk.extend_from_slice(b"junk");
    tasks.push((fixture(&appended_junk, cap), false));

    let mut appended_member = packed.clone();
    appended_member.extend_from_slice(&packed);
    tasks.push((fixture(&appended_member, cap), false));

    let truncations: Vec<usize> = if exhaustive {
        (1..=packed.len()).collect()
    } else {
        let mut values = vec![1_usize];
        if packed.len() >= 8 {
            values.push(8);
        }
        values
    };
    for cut in truncations {
        if cut <= packed.len() {
            tasks.push((fixture(&packed[..packed.len() - cut], cap), false));
        }
    }
    for index in 1..=8_usize.min(packed.len()) {
        let mut mutated = packed.clone();
        let position = mutated.len() - index;
        mutated[position] ^= 1;
        tasks.push((fixture(&mutated, cap), false));
    }
    Ok(tasks)
}

/// Grade one three-gene policy against one envelope task.
///
/// Returns `None` when an accepted expected task is rejected (a witnessed
/// contract violation), otherwise `0` or `1`.
pub fn grade(policy: &[u64], task: &EnvelopeTask) -> Option<Loss> {
    let (fixture, expected) = task;
    let valid = fixture.0;
    let faults = fixture.1;
    let mut accepted = valid;
    if accepted {
        let flags = [faults.0, faults.1, faults.2];
        for (switch, fault) in policy.iter().zip(flags.iter()) {
            if *switch != 0 && *fault {
                accepted = false;
                break;
            }
        }
    }
    if *expected && !accepted {
        return None;
    }
    let loss = i128::from(accepted != *expected);
    Some(Loss::Int(loss))
}

/// Run the complete envelope search benchmark and stress sweep.
pub fn benchmark() -> Result<Value> {
    let train = cases(br#"{"ok":true}"#, 6, false)?;
    let tasks: Vec<i64> = (0..train.len())
        .map(|index| i64::try_from(index).unwrap_or(i64::MAX))
        .collect();
    let task_count = u64::try_from(train.len()).unwrap_or(u64::MAX);

    let mut rates: Vec<(String, PyJson)> = Vec::new();
    for method in METHODS {
        let mut wins = 0_u64;
        for seed in 0..100_i64 {
            let config = SearchConfig {
                radices: vec![2, 2, 2],
                baseline: vec![0, 1, 0],
                tasks: tasks.clone(),
                budget: 4 * task_count,
                seed,
                method: method.to_owned(),
                radius: None,
            };
            let result = search(
                |policy: &[u64], index: &i64| -> Result<Option<Loss>> {
                    let position = usize::try_from(*index).unwrap_or(0);
                    let task = train
                        .get(position)
                        .ok_or_else(|| FactoryError::Value("task index out of range".to_owned()))?;
                    Ok(grade(policy, task))
                },
                &config,
            )?;
            let solved = train
                .iter()
                .all(|task| matches!(grade(&result.winner, task), Some(Loss::Int(0))));
            if solved {
                wins += 1;
            }
        }
        rates.push((method.to_owned(), mean_integral(i128::from(wins), 100)));
    }

    let exhaustive_config = SearchConfig {
        radices: vec![2, 2, 2],
        baseline: vec![0, 1, 0],
        tasks: tasks.clone(),
        budget: 8 * task_count,
        seed: 0,
        method: "archive".to_owned(),
        radius: None,
    };
    let record = search(
        |policy: &[u64], index: &i64| -> Result<Option<Loss>> {
            let position = usize::try_from(*index).unwrap_or(0);
            let task = train
                .get(position)
                .ok_or_else(|| FactoryError::Value("task index out of range".to_owned()))?;
            Ok(grade(policy, task))
        },
        &exhaustive_config,
    )?;
    replay_result(
        &record,
        |policy: &[u64], index: &i64| -> Result<Option<Loss>> {
            let position = usize::try_from(*index).unwrap_or(0);
            let task = train
                .get(position)
                .ok_or_else(|| FactoryError::Value("task index out of range".to_owned()))?;
            Ok(grade(policy, task))
        },
        &exhaustive_config,
    )?;
    if record.stop != "exhaustive" {
        return Err(FactoryError::Value(
            "envelope search did not exhaust".to_owned(),
        ));
    }

    let mut rng = PythonRandom::from_seed(412);
    let mut case_count = 0_u64;
    let mut baseline_errors = 0_u64;
    let mut winner_errors = 0_u64;
    let mut regressions = 0_u64;
    for level in [0_i32, 1, 6, 9] {
        for size in [0_usize, 1, 7, 63, 255, 1024] {
            let random_bytes = rng.randbytes(size)?;
            let hex = hex_lower(&random_bytes);
            let payload = PyJson::object(vec![(
                "paths",
                PyJson::Array(vec![
                    PyJson::String("é/資料".to_owned()),
                    PyJson::String(hex),
                ]),
            )]);
            let raw = dump_python(&payload, &DumpOptions::python_default(false))?;
            for task in cases(raw.as_bytes(), level, true)? {
                let before = grade_is_error(&[0, 1, 0], task);
                let after = grade_is_error(&record.winner, task);
                case_count += 1;
                if before {
                    baseline_errors += 1;
                }
                if after {
                    winner_errors += 1;
                }
                if after && !before {
                    regressions += 1;
                }
            }
        }
    }

    PyJson::object(vec![
        ("four_policy_success_rate", PyJson::Object(rates)),
        ("exhaustive", record.to_pyjson()),
        (
            "stress",
            PyJson::object(vec![
                ("cases", PyJson::Int(i128::from(case_count))),
                ("baseline_errors", PyJson::Int(i128::from(baseline_errors))),
                ("winner_errors", PyJson::Int(i128::from(winner_errors))),
                ("regressions", PyJson::Int(i128::from(regressions))),
            ]),
        ),
    ])
    .to_value()
}

fn grade_is_error(policy: &[u64], task: EnvelopeTask) -> bool {
    !matches!(grade(policy, &task), Some(Loss::Int(0)))
}

fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        output.push(char::from(DIGITS[usize::from(byte >> 4)]));
        output.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    output
}

fn json_bytes_is_object(raw: &[u8]) -> bool {
    let Some(text) = decode_json_bytes(raw) else {
        return false;
    };
    let normalized = normalize_json_tokens(&text);
    serde_json::from_str::<Value>(&normalized).is_ok_and(|value| value.is_object())
}

fn decode_json_bytes(raw: &[u8]) -> Option<String> {
    if raw.starts_with(&[0x00, 0x00, 0xfe, 0xff]) {
        return decode_utf32(&raw[4..], true);
    }
    if raw.starts_with(&[0xff, 0xfe, 0x00, 0x00]) {
        return decode_utf32(&raw[4..], false);
    }
    if raw.starts_with(&[0xfe, 0xff]) {
        return decode_utf16(&raw[2..], true);
    }
    if raw.starts_with(&[0xff, 0xfe]) {
        return decode_utf16(&raw[2..], false);
    }
    if raw.starts_with(&[0xef, 0xbb, 0xbf]) {
        return std::str::from_utf8(&raw[3..]).ok().map(ToOwned::to_owned);
    }
    if raw.len() >= 4 {
        if raw[0] == 0 {
            return if raw[1] == 0 {
                decode_utf32(raw, true)
            } else {
                decode_utf16(raw, true)
            };
        }
        if raw[1] == 0 {
            return if raw[2] != 0 || raw[3] != 0 {
                decode_utf16(raw, false)
            } else {
                decode_utf32(raw, false)
            };
        }
    } else if raw.len() == 2 {
        if raw[0] == 0 {
            return decode_utf16(raw, true);
        }
        if raw[1] == 0 {
            return decode_utf16(raw, false);
        }
    }
    std::str::from_utf8(raw).ok().map(ToOwned::to_owned)
}

fn decode_utf16(bytes: &[u8], big_endian: bool) -> Option<String> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| {
            if big_endian {
                u16::from_be_bytes([chunk[0], chunk[1]])
            } else {
                u16::from_le_bytes([chunk[0], chunk[1]])
            }
        })
        .collect();
    let mut output = String::new();
    for decoded in char::decode_utf16(units) {
        output.push(decoded.ok()?);
    }
    Some(output)
}

fn decode_utf32(bytes: &[u8], big_endian: bool) -> Option<String> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut output = String::new();
    for chunk in bytes.as_chunks::<4>().0 {
        let value = if big_endian {
            u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        } else {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        };
        output.push(char::from_u32(value)?);
    }
    Some(output)
}

fn normalize_json_tokens(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            output.push(byte);
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if byte == b'"' {
            in_string = true;
            output.push(byte);
            index += 1;
            continue;
        }
        if bytes[index..].starts_with(b"NaN") {
            output.extend_from_slice(b"null");
            index += 3;
            continue;
        }
        if bytes[index..].starts_with(b"-Infinity") {
            output.extend_from_slice(b"null");
            index += 9;
            continue;
        }
        if bytes[index..].starts_with(b"Infinity") {
            output.extend_from_slice(b"null");
            index += 8;
            continue;
        }
        output.push(byte);
        index += 1;
    }
    String::from_utf8(output).unwrap_or_default()
}
