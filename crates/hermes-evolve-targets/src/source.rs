//! Read-only extraction of target text from Python source literals.
//!
//! Supports module-level `NAME = {"description": "..."}` tool schemas
//! (including a nested `"function"` mapping) and `NAME = "..."` string
//! constants such as prompt sections. Source is parsed lexically (brackets,
//! strings, indentation, and compound-header colons rather than a full CPython
//! `ast.parse` grammar), never imported or executed.
//!
//! See [`extract_text`] for the exact assignment forms, accepted literal
//! values, and rejected constructs.

use std::io::Read;
use std::path::Path;

use crate::error::{Result, TargetsError};
use crate::fsutil;

/// Maximum accepted source file size in bytes.
pub const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum accepted nesting depth of `"function"` mappings in a schema.
pub const MAX_DICT_DEPTH: usize = 64;

/// Extract the literal text assigned to a module-level symbol.
///
/// Only statements that begin in column zero are inspected. A statement is a
/// single `=` assignment whose target is `symbol` (plain, parenthesized,
/// annotated as `symbol: type = ...`, or one target of a chained
/// `first = symbol = ...` assignment); several `;`-separated statements on one
/// line are each examined. Lines that begin with a compound header are skipped
/// as a whole, and statements inside compound blocks (`def`, `class`,
/// `if`/`elif`/`else`, `for`, `while`, `with`, `try`/`except`/`finally`,
/// `async def`/`async for`/`async with`, and `match`/`case`) are skipped
/// together with their bodies. Imports, decorators, bare expression statements,
/// augmented assignments (`+=` and friends), annotation-only statements, and
/// tuple, attribute, or subscript assignment targets never assign to `symbol`
/// and are ignored. The file is only read as text: it is never imported,
/// compiled, or executed.
///
/// Accepted values:
///
/// - String literals: single, double, and triple quotes; `r` and `u` prefixes;
///   adjacent implicit concatenation (`"a" "b"`); redundant parentheses; and
///   escape sequences decoded by this module (`\n`, `\xNN`, `\uNNNN`,
///   `\UNNNNNNNN`, octal, and `\N{NAME}`). Unknown escapes are kept verbatim.
/// - Dictionary literals containing a literal `"description"` string, either
///   at the outer level or inside a nested `"function"` mapping (at most
///   [`MAX_DICT_DEPTH`] nested `"function"` mappings). Entries are scanned left
///   to right; values under any other key, and `**name` unpacking entries, are
///   skipped without being evaluated.
///
/// Rejected values make this function return a source error when the
/// assignment targets `symbol`:
///
/// - `f`-strings and bytes literals (`f`, `b`, `rb`, `br`, `fr`, and `rf`
///   prefixes).
/// - Function calls, method calls, attribute or index access, slices,
///   arithmetic, `%` formatting, and conditional expressions.
/// - List, set, and dict comprehensions, generator expressions, and lambdas.
/// - Named expressions (`:=`), including inside an assigned value.
/// - List, set, tuple, and empty dictionary literals.
/// - Dictionaries whose `"description"` value (including one inside a nested
///   `"function"` mapping) is not a literal string. Because entries are
///   scanned left to right, an outer `"description"` entry reached first
///   decides the result: if its value is not a literal string, the assignment
///   is rejected even when a later `"function"` entry has a literal
///   description; conversely, a `"function"` entry that yields no literal
///   description is skipped so a later `"description"` entry can still apply.
/// - Bare names (including `None`, `True`, and `False`), numbers, and `...`.
pub fn extract_text(path: impl AsRef<Path>, symbol: &str) -> Result<String> {
    let path = path.as_ref();
    let raw = read_source(path)?;
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let tokens = tokenize(&normalized)?;
    for statement in top_level_statements(&tokens) {
        match parse_statement(&statement, symbol)? {
            StatementMatch::NoMatch => {}
            StatementMatch::Text(text) => return Ok(text),
            StatementMatch::Invalid => {
                return Err(TargetsError::Source(format!(
                    "{symbol} in {} is neither a string constant nor a schema with a literal description",
                    path.display()
                )));
            }
        }
    }
    Err(TargetsError::Source(format!(
        "{symbol} not found at module level in {}",
        path.display()
    )))
}

fn source_too_large(path: &Path) -> TargetsError {
    TargetsError::Source(format!(
        "{} exceeds maximum source size of {MAX_SOURCE_BYTES} bytes",
        path.display()
    ))
}

fn read_source(path: &Path) -> Result<String> {
    let file = fsutil::open_regular_file(path)?;
    let metadata = file.metadata()?;
    if metadata.len() > MAX_SOURCE_BYTES {
        return Err(source_too_large(path));
    }
    let mut limited = file.take(MAX_SOURCE_BYTES + 1);
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    let cap = usize::try_from(MAX_SOURCE_BYTES).unwrap_or(usize::MAX);
    if bytes.len() > cap {
        return Err(source_too_large(path));
    }
    String::from_utf8(bytes).map_err(|error| {
        TargetsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    })
}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Name(String),
    Str(String),
    NonTextString,
    Number,
    Op(String),
    Newline,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    indent_zero: bool,
}

enum StatementMatch {
    NoMatch,
    Text(String),
    Invalid,
}

fn char_at(source: &str, index: usize) -> Option<(char, usize)> {
    let character = source.get(index..)?.chars().next()?;
    Some((character, character.len_utf8()))
}

fn is_ident_start(character: char) -> bool {
    character == '_' || character.is_alphabetic()
}

fn is_ident_continue(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

fn is_string_prefix(identifier: &str) -> bool {
    matches!(
        identifier.to_ascii_lowercase().as_str(),
        "r" | "u" | "b" | "f" | "rb" | "br" | "fr" | "rf"
    )
}

fn update_paren_stack(stack: &mut Vec<char>, operator: &str) -> Result<()> {
    match operator {
        "(" | "[" | "{" => stack.push(operator.chars().next().unwrap_or('(')),
        ")" | "]" | "}" => {
            let Some(open) = stack.pop() else {
                return Err(TargetsError::Source(format!(
                    "unmatched closing bracket '{operator}' in source"
                )));
            };
            let expected = match open {
                '(' => ")",
                '[' => "]",
                _ => "}",
            };
            if operator != expected {
                return Err(TargetsError::Source(format!(
                    "mismatched closing bracket '{operator}' in source"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

fn lex_operator(source: &str, index: usize) -> String {
    const MULTI_OPS: [&str; 24] = [
        "**=", "//=", ">>=", "<<=", "...", "==", "!=", "<=", ">=", ":=", "->", "+=", "-=", "*=",
        "/=", "%=", "&=", "|=", "^=", "**", "//", ">>", "<<", "@=",
    ];
    let tail = source.get(index..).unwrap_or("");
    for operator in MULTI_OPS {
        if tail.starts_with(operator) {
            return operator.to_owned();
        }
    }
    tail.chars()
        .next()
        .map_or_else(String::new, |character| character.to_string())
}

fn skip_comment(source: &str, start: usize) -> usize {
    let mut index = start;
    while index < source.len() {
        let Some((next, next_size)) = char_at(source, index) else {
            break;
        };
        if next == '\n' {
            break;
        }
        index += next_size;
    }
    index
}

fn lex_number(source: &str, start: usize) -> usize {
    let mut end = start;
    let mut after_exponent = false;
    while end < source.len() {
        let Some((next, next_size)) = char_at(source, end) else {
            break;
        };
        if next.is_ascii_alphanumeric() || next == '_' || next == '.' {
            after_exponent = next == 'e' || next == 'E';
            end += next_size;
        } else if (next == '+' || next == '-') && after_exponent {
            after_exponent = false;
            end += next_size;
        } else {
            break;
        }
    }
    end
}

fn starts_number(source: &str, index: usize, character: char) -> bool {
    character.is_ascii_digit()
        || (character == '.'
            && source
                .get(index + 1..)
                .and_then(|rest| rest.chars().next())
                .is_some_and(|next| next.is_ascii_digit()))
}

fn lex_identifier(
    source: &str,
    start: usize,
    size: usize,
    tokens: &mut Vec<Token>,
    indent_zero: bool,
) -> Result<usize> {
    let mut end = start + size;
    while end < source.len() {
        let Some((next, next_size)) = char_at(source, end) else {
            break;
        };
        if is_ident_continue(next) {
            end += next_size;
        } else {
            break;
        }
    }
    let identifier = &source[start..end];
    let next_is_quote = source
        .get(end..)
        .and_then(|rest| rest.chars().next())
        .is_some_and(|next| next == '\'' || next == '"');
    if next_is_quote && is_string_prefix(identifier) {
        let (kind, next) = lex_string(source, end, identifier)?;
        tokens.push(Token { kind, indent_zero });
        return Ok(next);
    }
    tokens.push(Token {
        kind: TokenKind::Name(identifier.to_owned()),
        indent_zero,
    });
    Ok(end)
}

fn tokenize(source: &str) -> Result<Vec<Token>> {
    let mut tokens = Vec::new();
    let mut parens: Vec<char> = Vec::new();
    let mut index = 0_usize;
    let mut at_line_start = true;
    let mut column = 0_usize;
    let mut alternate = 0_usize;
    let mut indent_stack: Vec<(usize, usize)> = vec![(0, 0)];
    let mut pending_block = false;
    let mut have_token = false;
    let mut line_token_start = 0_usize;
    while index < source.len() {
        let Some((character, size)) = char_at(source, index) else {
            break;
        };
        if matches!(character, ' ' | '\t' | '\u{000c}') {
            if at_line_start {
                match character {
                    ' ' => {
                        column += 1;
                        alternate += 1;
                    }
                    '\t' => {
                        column = (column / 8 + 1) * 8;
                        alternate += 1;
                    }
                    _ => {
                        column = 0;
                        alternate = 0;
                    }
                }
            }
            index += size;
            continue;
        }
        if character == '#' {
            index = skip_comment(source, index);
            continue;
        }
        if character == '\n' {
            if parens.is_empty() {
                if have_token {
                    let line = &tokens[line_token_start..];
                    validate_logical_line(line)?;
                    pending_block = is_compound_header(line)
                        && line.last().is_some_and(|token| is_op(token, ":"));
                    have_token = false;
                }
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    indent_zero: false,
                });
                at_line_start = true;
                column = 0;
                alternate = 0;
            }
            index += size;
            continue;
        }
        if character == '\r' {
            index += size;
            continue;
        }
        if character == '\\' {
            let next_index = index + size;
            if source
                .get(next_index..)
                .is_some_and(|rest| rest.starts_with('\n'))
            {
                index = next_index + 1;
                continue;
            }
            return Err(TargetsError::Source(
                "unexpected character after line continuation".to_owned(),
            ));
        }
        if at_line_start {
            apply_indentation(&mut indent_stack, pending_block, column, alternate)?;
            pending_block = false;
            line_token_start = tokens.len();
        }
        let indent_zero = at_line_start && column == 0;
        at_line_start = false;
        if character == '\'' || character == '"' {
            let (kind, next) = lex_string(source, index, "")?;
            tokens.push(Token { kind, indent_zero });
            index = next;
        } else if is_ident_start(character) {
            index = lex_identifier(source, index, size, &mut tokens, indent_zero)?;
        } else if starts_number(source, index, character) {
            let end = lex_number(source, index);
            tokens.push(Token {
                kind: TokenKind::Number,
                indent_zero,
            });
            index = end;
        } else {
            let operator = lex_operator(source, index);
            update_paren_stack(&mut parens, &operator)?;
            let operator_length = operator.len();
            tokens.push(Token {
                kind: TokenKind::Op(operator),
                indent_zero,
            });
            index += operator_length;
        }
        have_token = true;
    }
    if let Some(open) = parens.last().copied() {
        return Err(TargetsError::Source(format!(
            "unclosed bracket '{open}' in source"
        )));
    }
    if have_token {
        let line = &tokens[line_token_start..];
        validate_logical_line(line)?;
        pending_block =
            is_compound_header(line) && line.last().is_some_and(|token| is_op(token, ":"));
    }
    if pending_block {
        return Err(TargetsError::Source(
            "expected an indented block after ':'".to_owned(),
        ));
    }
    Ok(tokens)
}

fn apply_indentation(
    indent_stack: &mut Vec<(usize, usize)>,
    pending_block: bool,
    column: usize,
    alternate: usize,
) -> Result<()> {
    let (top_column, top_alternate) = indent_stack.last().copied().unwrap_or((0, 0));
    if column == top_column {
        if alternate != top_alternate {
            return Err(TargetsError::Source(
                "inconsistent use of tabs and spaces in indentation".to_owned(),
            ));
        }
        if pending_block {
            return Err(TargetsError::Source(
                "expected an indented block after ':'".to_owned(),
            ));
        }
        return Ok(());
    }
    if column > top_column {
        if alternate <= top_alternate {
            return Err(TargetsError::Source(
                "inconsistent use of tabs and spaces in indentation".to_owned(),
            ));
        }
        if !pending_block {
            return Err(TargetsError::Source("unexpected indent".to_owned()));
        }
        indent_stack.push((column, alternate));
        return Ok(());
    }
    if pending_block {
        return Err(TargetsError::Source(
            "expected an indented block after ':'".to_owned(),
        ));
    }
    while indent_stack.len() > 1 && column < indent_stack.last().map_or(0, |&(level, _)| level) {
        indent_stack.pop();
    }
    let Some(&(matched_column, matched_alternate)) = indent_stack.last() else {
        return Err(TargetsError::Source(
            "unindent does not match any outer indentation level".to_owned(),
        ));
    };
    if matched_column != column {
        return Err(TargetsError::Source(
            "unindent does not match any outer indentation level".to_owned(),
        ));
    }
    if matched_alternate != alternate {
        return Err(TargetsError::Source(
            "inconsistent use of tabs and spaces in indentation".to_owned(),
        ));
    }
    Ok(())
}

fn is_compound_header(tokens: &[Token]) -> bool {
    let Some(Token {
        kind: TokenKind::Name(word),
        ..
    }) = tokens.first()
    else {
        return false;
    };
    match word.as_str() {
        "def" | "class" | "if" | "elif" | "else" | "for" | "while" | "with" | "try" | "except"
        | "finally" => true,
        "match" | "case" => {
            let header = find_top_level(tokens, ":").map_or(tokens, |index| &tokens[..index]);
            header.len() > 1 && !has_top_level_assignment(header)
        }
        "async" => matches!(
            tokens.get(1).map(|token| &token.kind),
            Some(TokenKind::Name(next)) if matches!(next.as_str(), "def" | "for" | "with")
        ),
        _ => false,
    }
}

fn is_assignment_operator(token: &Token) -> bool {
    matches!(
        &token.kind,
        TokenKind::Op(operator)
            if matches!(
                operator.as_str(),
                "=" | "+="
                    | "-="
                    | "*="
                    | "/="
                    | "//="
                    | "%="
                    | "**="
                    | "&="
                    | "|="
                    | "^="
                    | "@="
                    | ">>="
                    | "<<="
            )
    )
}

fn has_top_level_assignment(tokens: &[Token]) -> bool {
    let mut depth = 0_i32;
    for token in tokens {
        if depth == 0 && is_assignment_operator(token) {
            return true;
        }
        update_depth(token, &mut depth);
    }
    false
}

fn validate_logical_line(tokens: &[Token]) -> Result<()> {
    if is_compound_header(tokens) && find_top_level(tokens, ":").is_none() {
        let name = match tokens.first().map(|token| &token.kind) {
            Some(TokenKind::Name(name)) => name.as_str(),
            _ => "statement",
        };
        return Err(TargetsError::Source(format!(
            "expected ':' after compound statement header '{name}'"
        )));
    }
    Ok(())
}

fn lex_string(source: &str, quote_index: usize, prefix: &str) -> Result<(TokenKind, usize)> {
    let tail = source
        .get(quote_index..)
        .ok_or_else(|| TargetsError::Source("unterminated string literal".to_owned()))?;
    let triple = tail.starts_with("'''") || tail.starts_with("\"\"\"");
    let delimiter_length = if triple { 3 } else { 1 };
    let Some(delimiter) = tail.get(..delimiter_length) else {
        return Err(TargetsError::Source(
            "unterminated string literal".to_owned(),
        ));
    };
    let content_start = quote_index + delimiter_length;
    let mut cursor = content_start;
    let mut closed: Option<usize> = None;
    while cursor < source.len() {
        let Some((character, size)) = char_at(source, cursor) else {
            break;
        };
        if character == '\\' {
            let escaped = cursor + size;
            if escaped < source.len() {
                let Some((_, escaped_size)) = char_at(source, escaped) else {
                    break;
                };
                cursor = escaped + escaped_size;
            } else {
                cursor = escaped;
            }
            continue;
        }
        if source
            .get(cursor..)
            .is_some_and(|rest| rest.starts_with(delimiter))
        {
            closed = Some(cursor);
            cursor += delimiter_length;
            break;
        }
        if !triple && (character == '\n' || character == '\r') {
            return Err(TargetsError::Source(format!(
                "unterminated string literal at byte {quote_index}"
            )));
        }
        cursor += size;
    }
    let Some(close_index) = closed else {
        return Err(TargetsError::Source(format!(
            "unterminated string literal at byte {quote_index}"
        )));
    };
    let raw_content = source.get(content_start..close_index).unwrap_or("");
    let lower = prefix.to_ascii_lowercase();
    let has_f = lower.contains('f');
    let has_b = lower.contains('b');
    let has_r = lower.contains('r');
    if has_f || has_b {
        return Ok((TokenKind::NonTextString, cursor));
    }
    if has_r {
        return Ok((TokenKind::Str(raw_content.to_owned()), cursor));
    }
    let value = decode_escapes(raw_content)?;
    Ok((TokenKind::Str(value), cursor))
}

fn push_code_point(output: &mut String, value: u32) -> Result<()> {
    let character = char::from_u32(value).ok_or_else(|| {
        TargetsError::Source("invalid Unicode escape in string literal".to_owned())
    })?;
    output.push(character);
    Ok(())
}

fn take_hex(characters: &[char], index: &mut usize, count: usize) -> Result<u32> {
    let mut value = 0_u32;
    for _ in 0..count {
        let Some(&character) = characters.get(*index) else {
            return Err(TargetsError::Source(
                "truncated escape sequence in string literal".to_owned(),
            ));
        };
        let Some(digit) = character.to_digit(16) else {
            return Err(TargetsError::Source(
                "invalid hexadecimal escape in string literal".to_owned(),
            ));
        };
        value = value.saturating_mul(16).saturating_add(digit);
        *index += 1;
    }
    Ok(value)
}

fn decode_escapes(raw: &str) -> Result<String> {
    let characters: Vec<char> = raw.chars().collect();
    let mut output = String::new();
    let mut index = 0_usize;
    while index < characters.len() {
        let Some(&character) = characters.get(index) else {
            break;
        };
        index += 1;
        if character != '\\' {
            output.push(character);
            continue;
        }
        let Some(&escape) = characters.get(index) else {
            output.push('\\');
            break;
        };
        index += 1;
        match escape {
            '\n' => {}
            '\\' => output.push('\\'),
            '\'' => output.push('\''),
            '"' => output.push('"'),
            'a' => output.push('\u{0007}'),
            'b' => output.push('\u{0008}'),
            'f' => output.push('\u{000c}'),
            'n' => output.push('\n'),
            'r' => output.push('\r'),
            't' => output.push('\t'),
            'v' => output.push('\u{000b}'),
            'x' => {
                let value = take_hex(&characters, &mut index, 2)?;
                push_code_point(&mut output, value)?;
            }
            'u' => {
                let value = take_hex(&characters, &mut index, 4)?;
                push_code_point(&mut output, value)?;
            }
            'U' => {
                let value = take_hex(&characters, &mut index, 8)?;
                push_code_point(&mut output, value)?;
            }
            '0'..='7' => {
                let mut value = escape.to_digit(8).unwrap_or(0);
                let mut count = 1_usize;
                while count < 3 {
                    let Some(&next) = characters.get(index) else {
                        break;
                    };
                    let Some(digit) = next.to_digit(8) else {
                        break;
                    };
                    value = value * 8 + digit;
                    index += 1;
                    count += 1;
                }
                push_code_point(&mut output, value)?;
            }
            'N' => {
                if characters.get(index) == Some(&'{') {
                    index += 1;
                    let mut name = String::new();
                    let mut closed = false;
                    while let Some(&next) = characters.get(index) {
                        index += 1;
                        if next == '}' {
                            closed = true;
                            break;
                        }
                        if matches!(next, '{' | '\n' | '\r') {
                            return Err(TargetsError::Source(
                                "malformed Unicode name escape in string literal".to_owned(),
                            ));
                        }
                        name.push(next);
                    }
                    if !closed || name.is_empty() {
                        return Err(TargetsError::Source(
                            "malformed Unicode name escape in string literal".to_owned(),
                        ));
                    }
                    let character = unicode_names2::character(&name.to_ascii_uppercase())
                        .ok_or_else(|| {
                            TargetsError::Source(
                                "unknown Unicode character name in string literal".to_owned(),
                            )
                        })?;
                    output.push(character);
                } else {
                    output.push('\\');
                    output.push('N');
                }
            }
            other => {
                output.push('\\');
                output.push(other);
            }
        }
    }
    Ok(output)
}

fn is_op(token: &Token, operator: &str) -> bool {
    matches!(&token.kind, TokenKind::Op(value) if value == operator)
}

fn update_depth(token: &Token, depth: &mut i32) {
    if let TokenKind::Op(operator) = &token.kind {
        match operator.as_str() {
            "(" | "[" | "{" => *depth += 1,
            ")" | "]" | "}" => *depth = (*depth - 1).max(0),
            _ => {}
        }
    }
}

fn split_top_level<'a>(tokens: &'a [Token], separator: &str) -> Vec<&'a [Token]> {
    let mut parts = Vec::new();
    let mut start = 0_usize;
    let mut depth = 0_i32;
    for (index, token) in tokens.iter().enumerate() {
        if depth == 0 && is_op(token, separator) {
            parts.push(&tokens[start..index]);
            start = index + 1;
            continue;
        }
        update_depth(token, &mut depth);
    }
    parts.push(&tokens[start..]);
    parts
}

fn find_top_level(tokens: &[Token], target: &str) -> Option<usize> {
    let mut depth = 0_i32;
    for (index, token) in tokens.iter().enumerate() {
        if depth == 0 && is_op(token, target) {
            return Some(index);
        }
        update_depth(token, &mut depth);
    }
    None
}

fn matching_close(tokens: &[Token], start: usize) -> Option<usize> {
    let first = tokens.get(start)?;
    if !matches!(&first.kind, TokenKind::Op(operator) if matches!(operator.as_str(), "(" | "[" | "{"))
    {
        return None;
    }
    let mut depth = 0_i32;
    for (index, token) in tokens.iter().enumerate().skip(start) {
        if let TokenKind::Op(operator) = &token.kind {
            if matches!(operator.as_str(), "(" | "[" | "{") {
                depth += 1;
            } else if matches!(operator.as_str(), ")" | "]" | "}") {
                depth -= 1;
                if depth == 0 {
                    return Some(index);
                }
                if depth < 0 {
                    return None;
                }
            }
        }
    }
    None
}

fn strip_outer_parens(mut tokens: &[Token]) -> &[Token] {
    loop {
        if tokens.len() >= 2
            && is_op(&tokens[0], "(")
            && matching_close(tokens, 0) == Some(tokens.len() - 1)
        {
            tokens = &tokens[1..tokens.len() - 1];
            continue;
        }
        break;
    }
    tokens
}

fn parse_literal_string_expr(tokens: &[Token]) -> Option<String> {
    let inner = strip_outer_parens(tokens);
    if inner.is_empty() {
        return None;
    }
    let mut value = String::new();
    for token in inner {
        if let TokenKind::Str(piece) = &token.kind {
            value.push_str(piece);
        } else {
            return None;
        }
    }
    Some(value)
}

fn parse_dict_description(tokens: &[Token], depth: usize) -> Result<Option<String>> {
    if depth > MAX_DICT_DEPTH {
        return Err(TargetsError::Source(format!(
            "schema dictionary exceeds maximum nesting depth of {MAX_DICT_DEPTH}"
        )));
    }
    let inner = strip_outer_parens(tokens);
    if inner.len() < 2
        || !is_op(&inner[0], "{")
        || !is_op(&inner[inner.len() - 1], "}")
        || matching_close(inner, 0) != Some(inner.len() - 1)
    {
        return Ok(None);
    }
    let body = &inner[1..inner.len() - 1];
    for entry in split_top_level(body, ",") {
        if entry.is_empty() || is_op(&entry[0], "**") {
            continue;
        }
        let Some(colon) = find_top_level(entry, ":") else {
            continue;
        };
        let key = parse_literal_string_expr(&entry[..colon]);
        let value_tokens = &entry[colon + 1..];
        if key.as_deref() == Some("description") {
            return Ok(parse_literal_string_expr(value_tokens));
        }
        if key.as_deref() == Some("function")
            && let Some(found) = parse_dict_description(value_tokens, depth + 1)?
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

fn top_level_statements(tokens: &[Token]) -> Vec<Vec<Token>> {
    let mut statements = Vec::new();
    let mut index = 0_usize;
    while index < tokens.len() {
        while index < tokens.len() && matches!(&tokens[index].kind, TokenKind::Newline) {
            index += 1;
        }
        if index >= tokens.len() {
            break;
        }
        let mut end = index;
        while end < tokens.len() && !matches!(&tokens[end].kind, TokenKind::Newline) {
            end += 1;
        }
        let line = &tokens[index..end];
        if tokens[index].indent_zero && !is_compound_header(line) {
            for segment in split_top_level(line, ";") {
                if !segment.is_empty() && !is_compound_header(segment) {
                    statements.push(segment.to_vec());
                }
            }
        }
        index = end + 1;
    }
    statements
}

fn target_matches(target_parts: &[&[Token]], symbol: &str) -> bool {
    for part in target_parts {
        let target = strip_outer_parens(part);
        if target.len() == 1
            && let TokenKind::Name(name) = &target[0].kind
            && name == symbol
        {
            return true;
        }
    }
    false
}

fn parse_statement(tokens: &[Token], symbol: &str) -> Result<StatementMatch> {
    let parts = split_top_level(tokens, "=");
    if parts.len() < 2 {
        return Ok(StatementMatch::NoMatch);
    }
    let target_parts = &parts[..parts.len() - 1];
    let value_tokens = parts[parts.len() - 1];
    let matched = if parts.len() == 2 {
        let target = strip_outer_parens(target_parts[0]);
        let annotated = target.len() >= 2
            && matches!(&target[0].kind, TokenKind::Name(_))
            && is_op(&target[1], ":");
        if annotated {
            matches!(&target[0].kind, TokenKind::Name(name) if name == symbol)
        } else {
            target_matches(target_parts, symbol)
        }
    } else {
        target_matches(target_parts, symbol)
    };
    if !matched {
        return Ok(StatementMatch::NoMatch);
    }
    let text = match parse_literal_string_expr(value_tokens) {
        Some(value) => Some(value),
        None => parse_dict_description(value_tokens, 0)?,
    };
    Ok(match text {
        Some(value) => StatementMatch::Text(value),
        None => StatementMatch::Invalid,
    })
}
