//! Shared text helpers that mirror reference string formatting.

use std::fmt::Write as _;

/// Split text on every line boundary recognised by the reference runtime.
///
/// A trailing line break does not produce an empty final line.
pub(crate) fn split_python_lines(input: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut skip = 0;
    for (index, character) in input.char_indices() {
        if index >= skip && is_line_break(character) {
            lines.push(&input[start..index]);
            let mut next = index + character.len_utf8();
            if character == '\r' && input[index + 1..].starts_with('\n') {
                next += 1;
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

/// Report whether a character ends a line for `str.splitlines` semantics.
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

/// Return the last `limit` characters of `text`.
pub(crate) fn tail_chars(text: &str, limit: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let start = chars.len().saturating_sub(limit);
    chars.into_iter().skip(start).collect()
}

/// Render a string using the reference `repr` quoting and escaping rules.
pub(crate) fn python_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut output = String::new();
    output.push(quote);
    for character in text.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if character == quote => {
                output.push('\\');
                output.push(character);
            }
            character
                if character.is_control() || (character.is_whitespace() && character != ' ') =>
            {
                let code = u32::from(character);
                if code <= 0xff {
                    let _ = write!(output, "\\x{code:02x}");
                } else if code <= 0xffff {
                    let _ = write!(output, "\\u{code:04x}");
                } else {
                    let _ = write!(output, "\\U{code:08x}");
                }
            }
            character => output.push(character),
        }
    }
    output.push(quote);
    output
}

/// Render a byte string using the reference `repr` quoting rules.
pub(crate) fn python_repr_bytes(bytes: &[u8]) -> String {
    let has_single = bytes.contains(&b'\'');
    let has_double = bytes.contains(&b'"');
    let quote = if has_single && !has_double {
        b'"'
    } else {
        b'\''
    };
    let mut output = String::from("b");
    output.push(char::from(quote));
    for &byte in bytes {
        match byte {
            b'\\' => output.push_str("\\\\"),
            b'\n' => output.push_str("\\n"),
            b'\r' => output.push_str("\\r"),
            b'\t' => output.push_str("\\t"),
            byte if byte == quote => {
                output.push('\\');
                output.push(char::from(byte));
            }
            byte if (0x20..=0x7e).contains(&byte) => output.push(char::from(byte)),
            byte => {
                let _ = write!(output, "\\x{byte:02x}");
            }
        }
    }
    output.push(char::from(quote));
    output
}
