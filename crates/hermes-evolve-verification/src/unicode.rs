//! Restricted Unicode normalization helpers matching the grading rules.

/// Return whether a character is whitespace for Python's `str.strip()`.
///
/// Rust's [`char::is_whitespace`] omits the ASCII information separators
/// `U+001C..=U+001F`, which Python's text-mode stripping removes as whitespace.
pub(crate) fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

/// Return whether a character is a combining mark.
pub(crate) fn is_combining_mark(character: char) -> bool {
    matches!(
        character,
        '\u{0300}'..='\u{036f}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05bd}'
            | '\u{05bf}'
            | '\u{05c1}'..='\u{05c2}'
            | '\u{05c4}'..='\u{05c5}'
            | '\u{05c7}'
            | '\u{0610}'..='\u{061a}'
            | '\u{064b}'..='\u{065f}'
            | '\u{0670}'
            | '\u{06d6}'..='\u{06dc}'
            | '\u{06df}'..='\u{06e4}'
            | '\u{06e7}'..='\u{06e8}'
            | '\u{06ea}'..='\u{06ed}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

/// Return whether a character carries a Latin script letter identity.
fn is_latin_letter(character: char) -> bool {
    matches!(
        character,
        'A'..='Z'
            | 'a'..='z'
            | '\u{00c0}'..='\u{00d6}'
            | '\u{00d8}'..='\u{00f6}'
            | '\u{00f8}'..='\u{02af}'
            | '\u{1e00}'..='\u{1eff}'
            | '\u{2c60}'..='\u{2c7f}'
            | '\u{a720}'..='\u{a7ff}'
            | '\u{ab30}'..='\u{ab6f}'
    )
}

/// Apply compatibility decompositions for common Latin and symbol characters.
fn compatibility_decomposition(character: char) -> Option<&'static str> {
    Some(match character {
        '\u{00a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => " ",
        '\u{00aa}' => "a",
        '\u{00ba}' => "o",
        '\u{00b2}' => "2",
        '\u{00b3}' => "3",
        '\u{00b9}' => "1",
        '\u{00bd}' => "1\u{2044}2",
        '\u{00bc}' => "1\u{2044}4",
        '\u{00be}' => "3\u{2044}4",
        '\u{2070}' => "0",
        '\u{2074}'..='\u{2079}' => match character {
            '\u{2074}' => "4",
            '\u{2075}' => "5",
            '\u{2076}' => "6",
            '\u{2077}' => "7",
            '\u{2078}' => "8",
            _ => "9",
        },
        '\u{2080}'..='\u{2089}' => match character {
            '\u{2080}' => "0",
            '\u{2081}' => "1",
            '\u{2082}' => "2",
            '\u{2083}' => "3",
            '\u{2084}' => "4",
            '\u{2085}' => "5",
            '\u{2086}' => "6",
            '\u{2087}' => "7",
            '\u{2088}' => "8",
            _ => "9",
        },
        '\u{fb00}' => "ff",
        '\u{fb01}' => "fi",
        '\u{fb02}' => "fl",
        '\u{fb03}' => "ffi",
        '\u{fb04}' => "ffl",
        '\u{fb05}' | '\u{fb06}' => "st",
        _ => return None,
    })
}

/// Decompose one character into base and combining parts.
fn latin_decomposition(character: char) -> Option<&'static str> {
    latin_decomposition_1(character).or_else(|| latin_decomposition_2(character))
}

fn latin_decomposition_1(character: char) -> Option<&'static str> {
    Some(match character {
        'À' => "A\u{300}",
        'Á' => "A\u{301}",
        'Â' => "A\u{302}",
        'Ã' => "A\u{303}",
        'Ä' => "A\u{308}",
        'Å' => "A\u{30a}",
        'Ç' => "C\u{327}",
        'È' => "E\u{300}",
        'É' => "E\u{301}",
        'Ê' => "E\u{302}",
        'Ë' => "E\u{308}",
        'Ì' => "I\u{300}",
        'Í' => "I\u{301}",
        'Î' => "I\u{302}",
        'Ï' => "I\u{308}",
        'Ñ' => "N\u{303}",
        'Ò' => "O\u{300}",
        'Ó' => "O\u{301}",
        'Ô' => "O\u{302}",
        'Õ' => "O\u{303}",
        'Ö' => "O\u{308}",
        'Ù' => "U\u{300}",
        'Ú' => "U\u{301}",
        'Û' => "U\u{302}",
        'Ü' => "U\u{308}",
        'Ý' => "Y\u{301}",
        'à' => "a\u{300}",
        'á' => "a\u{301}",
        'â' => "a\u{302}",
        'ã' => "a\u{303}",
        'ä' => "a\u{308}",
        'å' => "a\u{30a}",
        'ç' => "c\u{327}",
        'è' => "e\u{300}",
        'é' => "e\u{301}",
        'ê' => "e\u{302}",
        'ë' => "e\u{308}",
        'ì' => "i\u{300}",
        'í' => "i\u{301}",
        'î' => "i\u{302}",
        'ï' => "i\u{308}",
        'ñ' => "n\u{303}",
        'ò' => "o\u{300}",
        'ó' => "o\u{301}",
        'ô' => "o\u{302}",
        'õ' => "o\u{303}",
        'ö' => "o\u{308}",
        'ù' => "u\u{300}",
        'ú' => "u\u{301}",
        'û' => "u\u{302}",
        'ü' => "u\u{308}",
        'ý' => "y\u{301}",
        'ÿ' => "y\u{308}",
        _ => return None,
    })
}

fn latin_decomposition_2(character: char) -> Option<&'static str> {
    if let Some(mapped) = latin_decomposition_3(character) {
        return Some(mapped);
    }
    Some(match character {
        'Ā' => "A\u{304}",
        'ā' => "a\u{304}",
        'Ă' => "A\u{306}",
        'ă' => "a\u{306}",
        'Ą' => "A\u{328}",
        'ą' => "a\u{328}",
        'Ć' => "C\u{301}",
        'ć' => "c\u{301}",
        'Ĉ' => "C\u{302}",
        'ĉ' => "c\u{302}",
        'Ċ' => "C\u{307}",
        'ċ' => "c\u{307}",
        'Č' => "C\u{30c}",
        'č' => "c\u{30c}",
        'Ď' => "D\u{30c}",
        'ď' => "d\u{30c}",
        'Ē' => "E\u{304}",
        'ē' => "e\u{304}",
        'Ĕ' => "E\u{306}",
        'ĕ' => "e\u{306}",
        'Ė' => "E\u{307}",
        'ė' => "e\u{307}",
        'Ę' => "E\u{328}",
        'ę' => "e\u{328}",
        'Ě' => "E\u{30c}",
        'ě' => "e\u{30c}",
        'Ĝ' => "G\u{302}",
        'ĝ' => "g\u{302}",
        'Ğ' => "G\u{306}",
        'ğ' => "g\u{306}",
        'Ġ' => "G\u{307}",
        'ġ' => "g\u{307}",
        'Ģ' => "G\u{327}",
        'ģ' => "g\u{327}",
        'Ĥ' => "H\u{302}",
        'ĥ' => "h\u{302}",
        'Ĩ' => "I\u{303}",
        'ĩ' => "i\u{303}",
        'Ī' => "I\u{304}",
        'ī' => "i\u{304}",
        'Ĭ' => "I\u{306}",
        'ĭ' => "i\u{306}",
        'Į' => "I\u{328}",
        'į' => "i\u{328}",
        'İ' => "I\u{307}",
        'Ĵ' => "J\u{302}",
        'ĵ' => "j\u{302}",
        'Ķ' => "K\u{327}",
        'ķ' => "k\u{327}",
        'Ĺ' => "L\u{301}",
        'ĺ' => "l\u{301}",
        'Ļ' => "L\u{327}",
        'ļ' => "l\u{327}",
        'Ľ' => "L\u{30c}",
        'ľ' => "l\u{30c}",
        'Ń' => "N\u{301}",
        'ń' => "n\u{301}",
        'Ņ' => "N\u{327}",
        'ņ' => "n\u{327}",
        'Ň' => "N\u{30c}",
        'ň' => "n\u{30c}",
        'Ō' => "O\u{304}",
        'ō' => "o\u{304}",
        'Ŏ' => "O\u{306}",
        'ŏ' => "o\u{306}",
        'Ő' => "O\u{30b}",
        'ő' => "o\u{30b}",
        _ => return None,
    })
}

fn latin_decomposition_3(character: char) -> Option<&'static str> {
    Some(match character {
        'Ŕ' => "R\u{301}",
        'ŕ' => "r\u{301}",
        'Ŗ' => "R\u{327}",
        'ŗ' => "r\u{327}",
        'Ř' => "R\u{30c}",
        'ř' => "r\u{30c}",
        'Ś' => "S\u{301}",
        'ś' => "s\u{301}",
        'Ŝ' => "S\u{302}",
        'ŝ' => "s\u{302}",
        'Ş' => "S\u{327}",
        'ş' => "s\u{327}",
        'Š' => "S\u{30c}",
        'š' => "s\u{30c}",
        'Ţ' => "T\u{327}",
        'ţ' => "t\u{327}",
        'Ť' => "T\u{30c}",
        'ť' => "t\u{30c}",
        'Ũ' => "U\u{303}",
        'ũ' => "u\u{303}",
        'Ū' => "U\u{304}",
        'ū' => "u\u{304}",
        'Ŭ' => "U\u{306}",
        'ŭ' => "u\u{306}",
        'Ů' => "U\u{30a}",
        'ů' => "u\u{30a}",
        'Ű' => "U\u{30b}",
        'ű' => "u\u{30b}",
        'Ų' => "U\u{328}",
        'ų' => "u\u{328}",
        'Ŵ' => "W\u{302}",
        'ŵ' => "w\u{302}",
        'Ŷ' => "Y\u{302}",
        'ŷ' => "y\u{302}",
        'Ÿ' => "Y\u{308}",
        'Ź' => "Z\u{301}",
        'ź' => "z\u{301}",
        'Ż' => "Z\u{307}",
        'ż' => "z\u{307}",
        'Ž' => "Z\u{30c}",
        'ž' => "z\u{30c}",
        'ſ' => "s",
        _ => return None,
    })
}

/// Emit the compatibility decomposition of one character.
pub(crate) fn decompose_char(character: char, output: &mut Vec<char>) {
    if ('\u{ff01}'..='\u{ff5e}').contains(&character)
        && let Some(ascii) = char::from_u32(u32::from(character) - 0xfee0)
    {
        output.push(ascii);
        return;
    }
    if let Some(mapped) = compatibility_decomposition(character) {
        output.extend(mapped.chars());
        return;
    }
    if let Some(mapped) = latin_decomposition(character) {
        output.extend(mapped.chars());
        return;
    }
    output.push(character);
}

/// Normalize text to lowercase ASCII words separated by single spaces.
pub(crate) fn normalize(text: &str) -> String {
    let mut decomposed = Vec::new();
    for character in text.chars() {
        decompose_char(character, &mut decomposed);
    }
    let mut ascii = String::with_capacity(decomposed.len());
    for character in decomposed {
        if character.is_ascii() {
            ascii.push(character);
        }
    }
    let lowered = ascii.to_ascii_lowercase();
    let mut output = String::new();
    let mut pending_space = false;
    for character in lowered.chars() {
        if character.is_ascii_lowercase() || character.is_ascii_digit() {
            if pending_space && !output.is_empty() {
                output.push(' ');
            }
            pending_space = false;
            output.push(character);
        } else {
            pending_space = true;
        }
    }
    output
}

/// Compact title equivalence key.
pub(crate) fn title_key(text: &str) -> String {
    normalize(text).replace(' ', "")
}

/// Full Unicode case folding for the characters relevant to author names.
pub(crate) fn casefold(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            'ß' | 'ẞ' => output.push_str("ss"),
            'ς' => output.push('σ'),
            'ﬀ' => output.push_str("ff"),
            'ﬁ' => output.push_str("fi"),
            'ﬂ' => output.push_str("fl"),
            'ﬃ' => output.push_str("ffi"),
            'ﬄ' => output.push_str("ffl"),
            'ﬅ' | 'ﬆ' => output.push_str("st"),
            _ => output.extend(character.to_lowercase()),
        }
    }
    output
}

/// Accent-insensitive author key preserving non-Latin scripts and marks.
pub(crate) fn author_key(text: &str) -> String {
    let folded = casefold(text);
    let mut decomposed = Vec::new();
    for character in folded.chars() {
        decompose_char(character, &mut decomposed);
    }
    let mut latin = false;
    let mut chars: Vec<char> = Vec::new();
    for character in decomposed {
        if is_combining_mark(character) {
            if !latin && chars.last().is_some_and(|last| *last != ' ') {
                chars.push(character);
            }
        } else {
            latin = is_latin_letter(character);
            if character.is_alphanumeric() {
                chars.push(character);
            } else {
                chars.push(' ');
            }
        }
    }
    chars
        .into_iter()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
