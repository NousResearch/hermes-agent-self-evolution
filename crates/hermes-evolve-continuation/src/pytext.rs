//! Internal helpers replicating Python string behavior used by the reference.

use std::fmt::Write as _;

/// Reports whether a character counts as whitespace for Python `str.isspace`.
pub(crate) fn is_python_space(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

/// Strips leading and trailing Python whitespace.
pub(crate) fn strip(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

/// Strips any of the given characters from both ends of a string.
pub(crate) fn strip_chars<'a>(text: &'a str, chars: &[char]) -> &'a str {
    text.trim_matches(|character| chars.contains(&character))
}

/// Splits on runs of Python whitespace, dropping empty parts.
pub(crate) fn split_whitespace(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start: Option<usize> = None;
    for (index, character) in text.char_indices() {
        if is_python_space(character) {
            if let Some(begin) = start.take() {
                parts.push(&text[begin..index]);
            }
        } else if start.is_none() {
            start = Some(index);
        }
    }
    if let Some(begin) = start {
        parts.push(&text[begin..]);
    }
    parts
}

/// Splits text on the line boundaries recognized by Python `str.splitlines`.
pub(crate) fn split_lines(input: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut skip = 0;
    for (index, character) in input.char_indices() {
        if index >= skip && is_line_break(character) {
            lines.push(&input[start..index]);
            let mut next = index.saturating_add(character.len_utf8());
            if character == '\r' && input.get(next..).is_some_and(|rest| rest.starts_with('\n')) {
                next = next.saturating_add(1);
                skip = next;
            }
            start = next;
        }
    }
    if start < input.len() {
        lines.push(&input[start..]);
    }
    lines
}

/// Reports whether a character ends a line for Python `str.splitlines`.
fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{001C}'
            | '\u{001D}'
            | '\u{001E}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Formats a string the way Python's `repr` formats ordinary text.
pub(crate) fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if character == quote => {
                out.push('\\');
                out.push(character);
            }
            character if character.is_control() => push_repr_escape(character, &mut out),
            character => out.push(character),
        }
    }
    out.push(quote);
    out
}

/// Appends the Python repr escape for a control character.
fn push_repr_escape(character: char, out: &mut String) {
    let code = u32::from(character);
    if code < 0x100 {
        let _ = write!(out, "\\x{code:02x}");
    } else if code < 0x1_0000 {
        let _ = write!(out, "\\u{code:04x}");
    } else {
        let _ = write!(out, "\\U{code:08x}");
    }
}

/// Formats a list of strings the way Python's `repr` formats a list.
pub(crate) fn python_list_repr(items: &[String]) -> String {
    let rendered: Vec<String> = items.iter().map(String::as_str).map(python_repr).collect();
    let joined = rendered.join(", ");
    format!("[{joined}]")
}
