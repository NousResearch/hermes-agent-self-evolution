//! Read-only extraction of target text from Python sources.
//!
//! Supported module-level forms are `NAME = {"description": "...", ...}`
//! schemas (also nested under `"function"`) and `NAME = "..."` string
//! constants, including annotated targets (`NAME: str = "..."`). Sources are
//! scanned, never imported or executed. Write-back is deliberately not
//! provided: this lane emits candidate text for review, not source edits.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use hermes_evolve_core::digest::sha256_str;

use crate::lexer::{self, BlockKind, Span, Token, TokenKind, bracket_delta, is_keyword};
use crate::{PySrcError, Result};

/// Maximum size in bytes of a Python source file accepted by [`read_source`].
pub const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

/// Read a Python source file as UTF-8 text.
///
/// Reading errors and invalid UTF-8 are reported as
/// [`PySrcError::Io`](crate::PySrcError) and
/// [`PySrcError::InvalidUtf8`](crate::PySrcError) respectively. Files larger
/// than [`MAX_SOURCE_BYTES`] are rejected from their reported length before
/// reading, and the read itself is capped at `MAX_SOURCE_BYTES + 1` bytes so
/// growing files and non-regular files cannot exceed the limit.
pub fn read_source(path: &Path) -> Result<String> {
    let file = File::open(path)?;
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
        PySrcError::InvalidUtf8(format!("{}: {}", path.display(), error.utf8_error()))
    })
}

/// Build the error reported when a source exceeds the byte limit.
fn source_too_large(path: &Path) -> PySrcError {
    PySrcError::Source(format!(
        "{} exceeds maximum source size of {MAX_SOURCE_BYTES} bytes",
        path.display()
    ))
}

/// Extract the target text of `symbol` from the file at `path`.
///
/// This is a restricted-parser port of the reference behavior: the first
/// module-level assignment (or annotated assignment) binding `symbol` is
/// evaluated as a string constant or as a schema carrying a literal
/// `"description"` (directly or nested under `"function"`).
pub fn extract_text(path: &Path, symbol: &str) -> Result<String> {
    let label = path.display().to_string();
    let source = read_source(path)?;
    extract_text_from_source(&source, &label, symbol)
}

/// Extract the target text of `symbol` from `source`.
///
/// `label` names the origin in error messages, mirroring the file path used
/// by [`extract_text`]. Error messages match the reference implementation.
pub fn extract_text_from_source(source: &str, label: &str, symbol: &str) -> Result<String> {
    let tokens = lexer::scan(source);
    for statement in module_statements(&tokens) {
        let Some(assignment) = parse_assignment(&statement) else {
            continue;
        };
        if !assignment.targets.contains(&symbol) {
            continue;
        }
        let value = eval_literal(assignment.value);
        if let LiteralValue::Str(text) = &value {
            return Ok(text.clone());
        }
        if let Some(text) = schema_description(&value) {
            return Ok(text);
        }
        return Err(PySrcError::Source(format!(
            "{symbol} in {label} is neither a string constant nor a schema with a literal description"
        )));
    }
    Err(PySrcError::Source(format!(
        "{symbol} not found at module level in {label}"
    )))
}

/// A module-level assignment or annotated assignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolAssignment {
    /// Bound name.
    pub name: String,
    /// Span of the statement, from its first to its last token.
    pub span: Span,
    /// 1-based line of the first token.
    pub line: usize,
    /// True for annotated assignments (`NAME: T = value`).
    pub annotated: bool,
}

/// List module-level assignments and annotated assignments.
///
/// Multi-target statements (`A = B = value`) produce one entry per target.
pub fn module_symbols(source: &str) -> Vec<SymbolAssignment> {
    let tokens = lexer::scan(source);
    let mut symbols = Vec::new();
    for statement in module_statements(&tokens) {
        let Some(assignment) = parse_assignment(&statement) else {
            continue;
        };
        let span = Span {
            start: statement.first().map_or(0, |token| token.span.start),
            end: statement.last().map_or(0, |token| token.span.end),
        };
        let line = statement.first().map_or(0, |token| token.line);
        for target in assignment.targets {
            symbols.push(SymbolAssignment {
                name: target.to_owned(),
                span,
                line,
                annotated: assignment.annotated,
            });
        }
    }
    symbols
}

/// Return the statement span of the first module-level assignment to `symbol`.
pub fn symbol_span(source: &str, symbol: &str) -> Option<Span> {
    module_symbols(source)
        .into_iter()
        .find(|entry| entry.name == symbol)
        .map(|entry| entry.span)
}

/// A `def` or `async def` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionDef {
    /// Declared function name.
    pub name: String,
    /// True for `async def`.
    pub is_async: bool,
    /// Span from the introducing keyword through the header colon.
    pub header: Span,
    /// Span of the body, from its first token to its last.
    pub body: Span,
    /// 1-based line of the introducing keyword.
    pub line: usize,
}

/// List `def` and `async def` blocks, including nested ones.
pub fn functions(source: &str) -> Vec<FunctionDef> {
    lexer::scan_blocks(source)
        .into_iter()
        .filter_map(|block| match block.kind {
            BlockKind::Function | BlockKind::AsyncFunction => Some(FunctionDef {
                name: block.name,
                is_async: block.kind == BlockKind::AsyncFunction,
                header: block.header,
                body: block.body,
                line: block.line,
            }),
            BlockKind::Class => None,
        })
        .collect()
}

/// Return the normalized form of a source text.
///
/// Normalization maps every line end to `\n`, removes trailing whitespace
/// from each line, drops trailing blank lines, and terminates the result
/// with exactly one newline when any content remains.
pub fn normalized_source(source: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut pending_cr = false;
    for character in source.chars() {
        match character {
            '\r' => {
                lines.push(std::mem::take(&mut current));
                pending_cr = true;
            }
            '\n' => {
                if !pending_cr {
                    lines.push(std::mem::take(&mut current));
                }
                pending_cr = false;
            }
            _ => {
                pending_cr = false;
                current.push(character);
            }
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    let mut normalized: Vec<String> = lines
        .iter()
        .map(|line| line.trim_end().to_owned())
        .collect();
    while normalized.last().is_some_and(std::string::String::is_empty) {
        normalized.pop();
    }
    if normalized.is_empty() {
        String::new()
    } else {
        let mut text = normalized.join("\n");
        text.push('\n');
        text
    }
}

/// Return the lowercase SHA-256 digest of the normalized source.
pub fn normalized_hash(source: &str) -> String {
    sha256_str(&normalized_source(source))
}

/// Targets and value tokens of a module-level assignment.
struct Assignment<'a> {
    targets: Vec<&'a str>,
    value: &'a [&'a Token],
    annotated: bool,
}

/// Restricted literal value used for schema lookups.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LiteralValue {
    /// A plain string constant, possibly from implicit concatenation.
    Str(String),
    /// A dict literal with constant string keys where available.
    Dict(Vec<(Option<String>, LiteralValue)>),
    /// Anything else.
    Other,
}

/// Split module-level logical lines into statements on top-level semicolons.
///
/// Semicolons after a compound-statement header colon at bracket depth zero
/// remain part of that inline suite, so suite assignments are not reported as
/// module-level symbols.
fn module_statements(tokens: &[Token]) -> Vec<Vec<&Token>> {
    let mut statements = Vec::new();
    let mut level = 0usize;
    let mut depth = 0i64;
    let mut current: Vec<&Token> = Vec::new();
    let mut inline_suite = false;
    for token in tokens {
        match &token.kind {
            TokenKind::Indent => {
                level += 1;
            }
            TokenKind::Dedent => {
                level = level.saturating_sub(1);
            }
            TokenKind::Newline => {
                if level == 0 {
                    if !current.is_empty() {
                        statements.push(std::mem::take(&mut current));
                    }
                    inline_suite = false;
                }
            }
            TokenKind::Comment(_) => {}
            TokenKind::Op(";") if level == 0 && depth == 0 && !inline_suite => {
                if !current.is_empty() {
                    statements.push(std::mem::take(&mut current));
                }
            }
            TokenKind::Bracket(bracket) if level == 0 => {
                depth += bracket_delta(*bracket);
                if depth < 0 {
                    depth = 0;
                }
                current.push(token);
            }
            TokenKind::Op(":") if level == 0 && depth == 0 && is_compound_header(&current) => {
                inline_suite = true;
                current.push(token);
            }
            _ if level == 0 => current.push(token),
            _ => {}
        }
    }
    if !current.is_empty() {
        statements.push(current);
    }
    statements
}

/// Return true when `tokens` starts a compound-statement header.
fn is_compound_header(tokens: &[&Token]) -> bool {
    let Some(TokenKind::Name(word)) = tokens.first().map(|token| &token.kind) else {
        return false;
    };
    match word.as_str() {
        "def" | "class" | "if" | "elif" | "else" | "for" | "while" | "with" | "try" | "except"
        | "finally" => true,
        "match" | "case" => tokens.len() > 1 && !has_top_level_assignment(tokens),
        "async" => matches!(
            tokens.get(1).map(|token| &token.kind),
            Some(TokenKind::Name(next)) if matches!(next.as_str(), "def" | "for" | "with")
        ),
        _ => false,
    }
}

/// Return true when a token slice contains a top-level binding assignment.
fn has_top_level_assignment(tokens: &[&Token]) -> bool {
    let mut depth = 0i64;
    for token in tokens {
        if let TokenKind::Bracket(bracket) = &token.kind {
            depth += bracket_delta(*bracket);
            if depth < 0 {
                depth = 0;
            }
        } else if depth == 0 && is_assignment_operator(&token.kind) {
            return true;
        }
    }
    false
}

/// Return true when a token kind is a binding assignment operator.
fn is_assignment_operator(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Op(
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

/// Parse a statement as an assignment, or return `None`.
fn parse_assignment<'a>(statement: &'a [&'a Token]) -> Option<Assignment<'a>> {
    let TokenKind::Name(first) = &statement.first()?.kind else {
        return None;
    };
    if is_keyword(first) {
        return None;
    }
    let is_assign = |index: usize| {
        matches!(
            statement.get(index).map(|token| &token.kind),
            Some(TokenKind::Op("="))
        )
    };
    if is_assign(1) {
        let mut targets = vec![first.as_str()];
        let mut index = 2usize;
        while matches!(
            statement.get(index).map(|token| &token.kind),
            Some(TokenKind::Name(_))
        ) && is_assign(index + 1)
        {
            if let TokenKind::Name(name) = &statement[index].kind {
                targets.push(name.as_str());
            }
            index += 2;
        }
        return Some(Assignment {
            targets,
            value: &statement[index..],
            annotated: false,
        });
    }
    if matches!(
        statement.get(1).map(|token| &token.kind),
        Some(TokenKind::Op(":"))
    ) {
        let mut depth = 0i64;
        let mut scan = 2usize;
        while scan < statement.len() {
            match &statement[scan].kind {
                TokenKind::Bracket(bracket) => {
                    depth += bracket_delta(*bracket);
                    if depth < 0 {
                        depth = 0;
                    }
                }
                TokenKind::Op("=") if depth == 0 => {
                    return Some(Assignment {
                        targets: vec![first.as_str()],
                        value: &statement[scan + 1..],
                        annotated: true,
                    });
                }
                _ => {}
            }
            scan += 1;
        }
    }
    None
}

/// Pair opening and closing brackets of a token slice by nesting depth.
fn bracket_pairs(tokens: &[&Token]) -> Vec<Option<usize>> {
    let mut pairs = vec![None; tokens.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let TokenKind::Bracket(bracket) = &token.kind else {
            continue;
        };
        if matches!(bracket, '(' | '[' | '{') {
            stack.push(index);
        } else if let Some(open) = stack.pop() {
            pairs[open] = Some(index);
            pairs[index] = Some(open);
        }
    }
    pairs
}

/// Return true for string literals that are neither f-strings nor bytes.
fn is_plain_string(token: &Token) -> bool {
    matches!(&token.kind, TokenKind::Str(literal) if !literal.f_string && !literal.bytes)
}

/// Maximum nesting depth evaluated for literal dictionaries.
const MAX_LITERAL_DEPTH: usize = 64;

/// Evaluate a token slice as a restricted literal.
fn eval_literal(tokens: &[&Token]) -> LiteralValue {
    eval_literal_at(tokens, 0)
}

/// Evaluate a token slice at the given dictionary nesting depth.
fn eval_literal_at(tokens: &[&Token], depth: usize) -> LiteralValue {
    if tokens.is_empty() {
        return LiteralValue::Other;
    }
    let pairs = bracket_pairs(tokens);
    let mut start = 0usize;
    let mut end = tokens.len();
    while end.saturating_sub(start) >= 2
        && matches!(&tokens[start].kind, TokenKind::Bracket('('))
        && matches!(&tokens[end - 1].kind, TokenKind::Bracket(')'))
        && pairs[start] == Some(end - 1)
    {
        start += 1;
        end -= 1;
    }
    if start >= end {
        return LiteralValue::Other;
    }
    let inner = &tokens[start..end];
    if inner.iter().copied().all(is_plain_string) {
        let mut text = String::new();
        for token in inner {
            if let TokenKind::Str(literal) = &token.kind {
                text.push_str(&literal.value);
            }
        }
        return LiteralValue::Str(text);
    }
    if matches!(&inner[0].kind, TokenKind::Bracket('{'))
        && matches!(&inner[inner.len() - 1].kind, TokenKind::Bracket('}'))
    {
        if depth >= MAX_LITERAL_DEPTH {
            return LiteralValue::Other;
        }
        return LiteralValue::Dict(parse_dict_entries(&inner[1..inner.len() - 1], depth + 1));
    }
    LiteralValue::Other
}

/// Parse the entries between dict braces, split on top-level commas.
fn parse_dict_entries(inner: &[&Token], nesting: usize) -> Vec<(Option<String>, LiteralValue)> {
    let mut entries = Vec::new();
    let mut segment: Vec<&Token> = Vec::new();
    let mut bracket_depth = 0i64;
    for token in inner {
        match &token.kind {
            TokenKind::Op(",") if bracket_depth == 0 => {
                push_entry(&mut entries, &mut segment, nesting);
            }
            TokenKind::Bracket(bracket) => {
                bracket_depth += bracket_delta(*bracket);
                if bracket_depth < 0 {
                    bracket_depth = 0;
                }
                segment.push(token);
            }
            _ => segment.push(token),
        }
    }
    push_entry(&mut entries, &mut segment, nesting);
    entries
}

/// Flush one dict entry segment, skipping empty segments.
fn push_entry(
    entries: &mut Vec<(Option<String>, LiteralValue)>,
    segment: &mut Vec<&Token>,
    nesting: usize,
) {
    if segment.is_empty() {
        return;
    }
    let entry = parse_dict_entry(segment, nesting);
    entries.push(entry);
    segment.clear();
}

/// Parse one dict entry into its key and value.
fn parse_dict_entry(segment: &[&Token], nesting: usize) -> (Option<String>, LiteralValue) {
    if matches!(&segment[0].kind, TokenKind::Op("**")) {
        return (None, LiteralValue::Other);
    }
    let mut bracket_depth = 0i64;
    let mut scan = 0usize;
    while scan < segment.len() {
        match &segment[scan].kind {
            TokenKind::Bracket(bracket) => {
                bracket_depth += bracket_delta(*bracket);
                if bracket_depth < 0 {
                    bracket_depth = 0;
                }
            }
            TokenKind::Op(":") if bracket_depth == 0 => break,
            _ => {}
        }
        scan += 1;
    }
    if scan == segment.len() {
        return (None, LiteralValue::Other);
    }
    let key = if let LiteralValue::Str(text) = eval_literal_at(&segment[..scan], nesting) {
        Some(text)
    } else {
        None
    };
    let value = eval_literal_at(&segment[scan + 1..], nesting);
    (key, value)
}

/// Return the literal description of a schema value, or `None`.
fn schema_description(value: &LiteralValue) -> Option<String> {
    let LiteralValue::Dict(entries) = value else {
        return None;
    };
    for (key, entry) in entries {
        let Some(key) = key else {
            continue;
        };
        if key == "description" {
            if let LiteralValue::Str(text) = entry {
                return Some(text.clone());
            }
            return None;
        }
        if key == "function"
            && let Some(found) = schema_description(entry)
        {
            return Some(found);
        }
    }
    None
}
