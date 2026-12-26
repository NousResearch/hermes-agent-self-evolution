//! Propose matched prose perturbations, not parser-derived expectations.

use crate::pyjson::is_printable_char;

/// ASCII punctuation characters in reference order.
const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// Split a suffix into space run, initial, rest and optional tail.
fn split_suffix(suffix: &str) -> Option<(&str, char, &str, &str)> {
    let bytes = suffix.as_bytes();
    let mut index = 0_usize;
    while bytes.get(index) == Some(&b' ') {
        index += 1;
    }
    if index == 0 {
        return None;
    }
    let space = suffix.get(..index)?;
    let initial_byte = *bytes.get(index)?;
    if !initial_byte.is_ascii_alphabetic() {
        return None;
    }
    let initial = char::from(initial_byte);
    index += 1;
    let rest_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_alphabetic) {
        index += 1;
    }
    if index == rest_start {
        return None;
    }
    let rest = suffix.get(rest_start..index)?;
    let tail = suffix.get(index..)?;
    if !tail.is_empty() && !tail.starts_with(' ') {
        return None;
    }
    Some((space, initial, rest, tail))
}

/// Cross a prose initial after one timestamp slot with a neutral control.
pub fn contrasts(pattern: &str) -> Vec<(String, String)> {
    if pattern.chars().count() > 400
        || pattern.matches("{STAMP}").count() != 1
        || !pattern.chars().all(is_printable_char)
    {
        return Vec::new();
    }
    let Some((prefix, suffix)) = pattern.split_once("{STAMP}") else {
        return Vec::new();
    };
    let Some((space, initial, rest, tail)) = split_suffix(suffix) else {
        return Vec::new();
    };
    let stem = format!("{prefix}{{STAMP}}{space}");
    let lower_initial = initial.to_ascii_lowercase();
    let control = if lower_initial == 'q' { "r" } else { "q" };
    let mut endings: Vec<String> = Vec::with_capacity(37);
    endings.push(rest.to_owned());
    let mut accented = String::from("é");
    accented.push_str(rest.get(1..).unwrap_or(""));
    endings.push(accented);
    endings.push(format!("-{rest}"));
    endings.push("—".to_owned());
    endings.push("’s".to_owned());
    for mark in PUNCTUATION.chars() {
        endings.push(mark.to_string());
    }
    let mut pairs = Vec::with_capacity(74);
    for letter in [lower_initial, initial.to_ascii_uppercase()] {
        let peer = if letter.is_ascii_uppercase() {
            control.to_ascii_uppercase()
        } else {
            control.to_owned()
        };
        for ending in &endings {
            let end = format!("{ending}{tail}");
            pairs.push((format!("{stem}{letter}{end}"), format!("{stem}{peer}{end}")));
        }
    }
    pairs
}
