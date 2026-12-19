//! Unicode full case folding matching Python `str.casefold()`.

const CASE_FOLD_TABLE: &[(char, &str)] = &[
    ('\u{b5}', "\u{3bc}"),
    ('\u{df}', "ss"),
    ('\u{130}', "i\u{307}"),
    ('\u{149}', "\u{2bc}n"),
    ('\u{17f}', "s"),
    ('\u{1f0}', "j\u{30c}"),
    ('\u{345}', "\u{3b9}"),
    ('\u{390}', "\u{3b9}\u{308}\u{301}"),
    ('\u{3b0}', "\u{3c5}\u{308}\u{301}"),
    ('\u{3c2}', "\u{3c3}"),
    ('\u{3d0}', "\u{3b2}"),
    ('\u{3d1}', "\u{3b8}"),
    ('\u{3d5}', "\u{3c6}"),
    ('\u{3d6}', "\u{3c0}"),
    ('\u{3f0}', "\u{3ba}"),
    ('\u{3f1}', "\u{3c1}"),
    ('\u{3f5}', "\u{3b5}"),
    ('\u{587}', "\u{565}\u{582}"),
    ('\u{1c80}', "\u{432}"),
    ('\u{1c81}', "\u{434}"),
    ('\u{1c82}', "\u{43e}"),
    ('\u{1c83}', "\u{441}"),
    ('\u{1c84}', "\u{442}"),
    ('\u{1c85}', "\u{442}"),
    ('\u{1c86}', "\u{44a}"),
    ('\u{1c87}', "\u{463}"),
    ('\u{1c88}', "\u{a64b}"),
    ('\u{1e96}', "h\u{331}"),
    ('\u{1e97}', "t\u{308}"),
    ('\u{1e98}', "w\u{30a}"),
    ('\u{1e99}', "y\u{30a}"),
    ('\u{1e9a}', "a\u{2be}"),
    ('\u{1e9b}', "\u{1e61}"),
    ('\u{1e9e}', "ss"),
    ('\u{1f50}', "\u{3c5}\u{313}"),
    ('\u{1f52}', "\u{3c5}\u{313}\u{300}"),
    ('\u{1f54}', "\u{3c5}\u{313}\u{301}"),
    ('\u{1f56}', "\u{3c5}\u{313}\u{342}"),
    ('\u{1fb2}', "\u{1f70}\u{3b9}"),
    ('\u{1fb3}', "\u{3b1}\u{3b9}"),
    ('\u{1fb4}', "\u{3ac}\u{3b9}"),
    ('\u{1fb6}', "\u{3b1}\u{342}"),
    ('\u{1fb7}', "\u{3b1}\u{342}\u{3b9}"),
    ('\u{1fbc}', "\u{3b1}\u{3b9}"),
    ('\u{1fbe}', "\u{3b9}"),
    ('\u{1fc2}', "\u{1f74}\u{3b9}"),
    ('\u{1fc3}', "\u{3b7}\u{3b9}"),
    ('\u{1fc4}', "\u{3ae}\u{3b9}"),
    ('\u{1fc6}', "\u{3b7}\u{342}"),
    ('\u{1fc7}', "\u{3b7}\u{342}\u{3b9}"),
    ('\u{1fcc}', "\u{3b7}\u{3b9}"),
    ('\u{1fd2}', "\u{3b9}\u{308}\u{300}"),
    ('\u{1fd3}', "\u{3b9}\u{308}\u{301}"),
    ('\u{1fd6}', "\u{3b9}\u{342}"),
    ('\u{1fd7}', "\u{3b9}\u{308}\u{342}"),
    ('\u{1fe2}', "\u{3c5}\u{308}\u{300}"),
    ('\u{1fe3}', "\u{3c5}\u{308}\u{301}"),
    ('\u{1fe4}', "\u{3c1}\u{313}"),
    ('\u{1fe6}', "\u{3c5}\u{342}"),
    ('\u{1fe7}', "\u{3c5}\u{308}\u{342}"),
    ('\u{1ff2}', "\u{1f7c}\u{3b9}"),
    ('\u{1ff3}', "\u{3c9}\u{3b9}"),
    ('\u{1ff4}', "\u{3ce}\u{3b9}"),
    ('\u{1ff6}', "\u{3c9}\u{342}"),
    ('\u{1ff7}', "\u{3c9}\u{342}\u{3b9}"),
    ('\u{1ffc}', "\u{3c9}\u{3b9}"),
    ('\u{fb00}', "ff"),
    ('\u{fb01}', "fi"),
    ('\u{fb02}', "fl"),
    ('\u{fb03}', "ffi"),
    ('\u{fb04}', "ffl"),
    ('\u{fb05}', "st"),
    ('\u{fb06}', "st"),
    ('\u{fb13}', "\u{574}\u{576}"),
    ('\u{fb14}', "\u{574}\u{565}"),
    ('\u{fb15}', "\u{574}\u{56b}"),
    ('\u{fb16}', "\u{57e}\u{576}"),
    ('\u{fb17}', "\u{574}\u{56d}"),
];

fn push_pair(output: &mut String, first: u32, second: u32) {
    if let Some(character) = char::from_u32(first) {
        output.push(character);
    }
    if let Some(character) = char::from_u32(second) {
        output.push(character);
    }
}

/// Returns the full Unicode case fold of `text`, matching Python `str.casefold()`.
pub(crate) fn casefold(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        let code = u32::from(character);
        if (0x13A0..=0x13F5).contains(&code) {
            output.push(character);
        } else if (0x13F8..=0x13FD).contains(&code) {
            if let Some(mapped) = char::from_u32(code - 8) {
                output.push(mapped);
            }
        } else if (0xAB70..=0xABBF).contains(&code) {
            if let Some(mapped) = char::from_u32(code - 0x97D0) {
                output.push(mapped);
            }
        } else if (0x1F80..=0x1F87).contains(&code) {
            push_pair(&mut output, 0x1F00 + (code - 0x1F80), 0x3B9);
        } else if (0x1F88..=0x1F8F).contains(&code) {
            push_pair(&mut output, 0x1F00 + (code - 0x1F88), 0x3B9);
        } else if (0x1F90..=0x1F97).contains(&code) {
            push_pair(&mut output, 0x1F20 + (code - 0x1F90), 0x3B9);
        } else if (0x1F98..=0x1F9F).contains(&code) {
            push_pair(&mut output, 0x1F20 + (code - 0x1F98), 0x3B9);
        } else if (0x1FA0..=0x1FA7).contains(&code) {
            push_pair(&mut output, 0x1F60 + (code - 0x1FA0), 0x3B9);
        } else if (0x1FA8..=0x1FAF).contains(&code) {
            push_pair(&mut output, 0x1F60 + (code - 0x1FA8), 0x3B9);
        } else if let Ok(index) =
            CASE_FOLD_TABLE.binary_search_by_key(&character, |(source, _)| *source)
        {
            if let Some((_, replacement)) = CASE_FOLD_TABLE.get(index) {
                output.push_str(replacement);
            }
        } else {
            output.extend(character.to_lowercase());
        }
    }
    output
}
