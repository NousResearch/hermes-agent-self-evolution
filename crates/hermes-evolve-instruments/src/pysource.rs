//! Bounded lexical helpers over Python source text.
//!
//! These helpers use the shared Python lexer and block scanner rather than a
//! full grammar, so every input scans deterministically and never executes.

use hermes_evolve_core::digest::sha256_hex;
use hermes_evolve_python_src::lexer::{self, Block, BlockKind, Span, Token, TokenKind, is_keyword};

use crate::error::Result;
use crate::pyjson::python_str_repr;
use crate::value::invalid;

/// Maximum source text length accepted by the lexical scanners.
pub(crate) const MAX_SOURCE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum scan work units spent per lexical helper call.
const MAX_SCAN_OPS: usize = 5_000_000;

/// Remaining work budget for bounded lexical scans.
struct ScanBudget {
    /// Work units left before failing closed.
    remaining: usize,
    /// Whether an operation requested more work than remained.
    exhausted: bool,
}

impl ScanBudget {
    /// Start a fresh scan budget.
    fn new() -> Self {
        Self {
            remaining: MAX_SCAN_OPS,
            exhausted: false,
        }
    }

    /// Spend one unit of scan work, returning false when exhausted.
    fn step(&mut self) -> bool {
        self.spend(1)
    }

    /// Spend `ops` units of scan work, returning false when exhausted.
    fn spend(&mut self, ops: usize) -> bool {
        let Some(remaining) = self.remaining.checked_sub(ops) else {
            self.exhausted = true;
            return false;
        };
        self.remaining = remaining;
        true
    }

    /// Return true when an operation exceeded the budget.
    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
}

/// Return the matching closing bracket for an opening bracket.
fn closing_bracket(bracket: char) -> Option<char> {
    match bracket {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        _ => None,
    }
}

/// Return true when a word introduces a statement header that needs a colon.
fn needs_colon(word: &str) -> bool {
    is_compound_word(word) || word == "async"
}

/// Check whether a compound statement header contains a depth-zero colon.
fn header_has_colon(tokens: &[Token], start: usize, budget: &mut ScanBudget) -> Option<bool> {
    let mut depth = 0_i64;
    for token in tokens.iter().skip(start.saturating_add(1)) {
        if !budget.step() {
            return None;
        }
        match &token.kind {
            TokenKind::Newline => return Some(false),
            TokenKind::Bracket(bracket) => {
                depth += bracket_delta(*bracket);
                depth = depth.max(0);
            }
            TokenKind::Op(":") if depth == 0 => return Some(true),
            _ => {}
        }
    }
    Some(false)
}

/// Reject lexically or structurally invalid Python source before scanning it.
pub(crate) fn validate_syntax(source: &str) -> Result<()> {
    if source.len() > MAX_SOURCE_BYTES {
        return invalid("source exceeds maximum size");
    }
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let tokens = lexer::scan(source);
    let mut budget = ScanBudget::new();
    let mut expected_closes: Vec<char> = Vec::new();
    let mut previous_name: Option<&str> = None;
    let mut line_start = true;
    let mut depth = 0_usize;
    for (index, token) in tokens.iter().enumerate() {
        if !budget.step() {
            return invalid("scan operation limit exceeded");
        }
        match &token.kind {
            TokenKind::Other(_) => return invalid("syntax error"),
            TokenKind::Comment(_) => {}
            TokenKind::Newline => {
                previous_name = None;
                line_start = depth == 0;
            }
            TokenKind::Indent | TokenKind::Dedent => {
                previous_name = None;
                line_start = true;
            }
            TokenKind::Bracket(bracket) => {
                previous_name = None;
                line_start = false;
                if let Some(close) = closing_bracket(*bracket) {
                    expected_closes.push(close);
                    depth = depth.saturating_add(1);
                } else {
                    let Some(expected) = expected_closes.pop() else {
                        return invalid("syntax error");
                    };
                    if expected != *bracket {
                        return invalid("syntax error");
                    }
                    depth = depth.saturating_sub(1);
                }
            }
            TokenKind::Op(operator) => {
                if matches!(*operator, "!" | "?" | "$") {
                    return invalid("syntax error");
                }
                previous_name = None;
                line_start = *operator == ";" && depth == 0;
            }
            TokenKind::Name(word) => {
                if line_start && depth == 0 && needs_colon(word) {
                    match header_has_colon(&tokens, index, &mut budget) {
                        Some(true) => {}
                        Some(false) => return invalid("syntax error"),
                        None => return invalid("scan operation limit exceeded"),
                    }
                }
                if let Some(previous) = previous_name
                    && !is_keyword(previous)
                    && !matches!(previous, "match" | "case" | "type")
                    && !is_keyword(word)
                {
                    return invalid("syntax error");
                }
                previous_name = Some(word.as_str());
                line_start = false;
            }
            TokenKind::Number(_) | TokenKind::Str(_) => {
                previous_name = None;
                line_start = false;
            }
        }
    }
    if !expected_closes.is_empty() {
        return invalid("syntax error");
    }
    Ok(())
}

/// Return the bracket depth delta for a bracket character.
fn bracket_delta(bracket: char) -> i64 {
    match bracket {
        '(' | '[' | '{' => 1,
        ')' | ']' | '}' => -1,
        _ => 0,
    }
}

/// Return true when a token word introduces a compound statement header.
fn is_compound_word(word: &str) -> bool {
    matches!(
        word,
        "def"
            | "class"
            | "if"
            | "elif"
            | "else"
            | "for"
            | "while"
            | "with"
            | "try"
            | "except"
            | "finally"
    )
}

/// Return true when a statement starts with a compound header keyword.
fn starts_compound(tokens: &[Token], statement: &[usize], budget: &mut ScanBudget) -> Option<bool> {
    let Some(&first) = statement.first() else {
        return Some(false);
    };
    let Some(TokenKind::Name(word)) = tokens.get(first).map(|token| &token.kind) else {
        return Some(false);
    };
    if is_compound_word(word) {
        return Some(true);
    }
    if word == "async" {
        return Some(matches!(
            statement
                .get(1)
                .and_then(|index| tokens.get(*index))
                .map(|token| &token.kind),
            Some(TokenKind::Name(next)) if matches!(next.as_str(), "def" | "for" | "with")
        ));
    }
    if matches!(word.as_str(), "match" | "case") {
        if statement.len() <= 1 {
            return Some(false);
        }
        return has_top_level_assignment(tokens, statement, budget).map(|has| !has);
    }
    Some(false)
}

/// Return true when a statement contains a top-level binding assignment.
fn has_top_level_assignment(
    tokens: &[Token],
    statement: &[usize],
    budget: &mut ScanBudget,
) -> Option<bool> {
    let mut depth = 0_i64;
    for &index in statement {
        if !budget.step() {
            return None;
        }
        match tokens.get(index).map(|token| &token.kind) {
            Some(TokenKind::Bracket(bracket)) => {
                depth += bracket_delta(*bracket);
                depth = depth.max(0);
            }
            Some(TokenKind::Op(operator))
                if depth == 0
                    && matches!(
                        *operator,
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
                    ) =>
            {
                return Some(true);
            }
            _ => {}
        }
    }
    Some(false)
}

/// Split module-level logical lines into top-level statement token indices.
fn top_level_statements(tokens: &[Token], budget: &mut ScanBudget) -> Option<Vec<Vec<usize>>> {
    let mut statements = Vec::new();
    let mut level = 0_usize;
    let mut depth = 0_i64;
    let mut current: Vec<usize> = Vec::new();
    let mut inline_suite = false;
    for (index, token) in tokens.iter().enumerate() {
        if !budget.step() {
            return None;
        }
        match &token.kind {
            TokenKind::Indent => level += 1,
            TokenKind::Dedent => level = level.saturating_sub(1),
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
                depth = depth.max(0);
                current.push(index);
            }
            TokenKind::Op(":") if level == 0 && depth == 0 => {
                if !starts_compound(tokens, &current, budget)? {
                    current.push(index);
                    continue;
                }
                inline_suite = true;
                current.push(index);
            }
            _ if level == 0 => current.push(index),
            _ => {}
        }
    }
    if !current.is_empty() {
        statements.push(current);
    }
    Some(statements)
}

/// Pair opening and closing bracket positions over a token slice.
fn bracket_pairs(tokens: &[&Token], budget: &mut ScanBudget) -> Option<Vec<Option<usize>>> {
    let mut pairs = vec![None; tokens.len()];
    let mut stack: Vec<(char, usize)> = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if !budget.step() {
            return None;
        }
        let TokenKind::Bracket(bracket) = &token.kind else {
            continue;
        };
        let bracket = *bracket;
        match bracket {
            '(' | '[' | '{' => stack.push((bracket, index)),
            ')' | ']' | '}' => {
                let opener = match bracket {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                while let Some((open, position)) = stack.pop() {
                    if !budget.step() {
                        return None;
                    }
                    if open == opener {
                        if let Some(left) = pairs.get_mut(position) {
                            *left = Some(index);
                        }
                        if let Some(right) = pairs.get_mut(index) {
                            *right = Some(position);
                        }
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    Some(pairs)
}

/// Return true when a token range starts and ends with a matched parenthesis.
fn wrapped_in_range(tokens: &[&Token], pairs: &[Option<usize>], start: usize, end: usize) -> bool {
    end.saturating_sub(start) >= 2
        && matches!(
            tokens.get(start).map(|token| &token.kind),
            Some(TokenKind::Bracket('('))
        )
        && matches!(
            tokens.get(end.saturating_sub(1)).map(|token| &token.kind),
            Some(TokenKind::Bracket(')'))
        )
        && pairs.get(start).copied().flatten() == Some(end.saturating_sub(1))
}

/// Return true when the token range contains a top-level comma.
fn has_top_level_comma_in(
    tokens: &[&Token],
    pairs: &[Option<usize>],
    start: usize,
    end: usize,
    budget: &mut ScanBudget,
) -> Option<bool> {
    let mut index = start;
    while index < end {
        if !budget.step() {
            return None;
        }
        if matches!(
            tokens.get(index).map(|token| &token.kind),
            Some(TokenKind::Bracket('(' | '[' | '{'))
        ) && let Some(close) = pairs.get(index).copied().flatten()
            && close < end
        {
            index = close.saturating_add(1);
            continue;
        }
        if matches!(
            tokens.get(index).map(|token| &token.kind),
            Some(TokenKind::Op(","))
        ) {
            return Some(true);
        }
        index = index.saturating_add(1);
    }
    Some(false)
}

/// Trim redundant outer parentheses, keeping a parenthesised tuple intact.
fn trim_redundant_parens<'a>(tokens: &'a [&'a Token], budget: &mut ScanBudget) -> &'a [&'a Token] {
    let Some(pairs) = bracket_pairs(tokens, budget) else {
        return &[];
    };
    let mut start = 0_usize;
    let mut end = tokens.len();
    loop {
        if !wrapped_in_range(tokens, &pairs, start, end) {
            break;
        }
        let inner_start = start.saturating_add(1);
        let inner_end = end.saturating_sub(1);
        if inner_start > inner_end {
            break;
        }
        match has_top_level_comma_in(tokens, &pairs, inner_start, inner_end, budget) {
            Some(true) => break,
            Some(false) => {}
            None => return &[],
        }
        start = inner_start;
        end = inner_end;
    }
    tokens.get(start..end).unwrap_or(&[])
}

/// Evaluate a token slice as a plain string constant and report its span.
fn const_string_span(tokens: &[&Token], budget: &mut ScanBudget) -> Option<(String, Span)> {
    let trimmed = trim_redundant_parens(tokens, budget);
    let first = trimmed.first()?;
    let last = trimmed.last()?;
    let mut text = String::new();
    for token in trimmed {
        if !budget.step() {
            return None;
        }
        let TokenKind::Str(literal) = &token.kind else {
            return None;
        };
        if literal.f_string || literal.bytes {
            return None;
        }
        text.push_str(&literal.value);
    }
    Some((
        text,
        Span {
            start: first.span.start,
            end: last.span.end,
        },
    ))
}

/// List module-level string-constant assignments in source order.
pub(crate) fn module_string_fixtures(source: &str) -> Vec<String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Vec::new();
    }
    let mut budget = ScanBudget::new();
    let tokens = lexer::scan(source);
    let Some(statements) = top_level_statements(&tokens, &mut budget) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for statement in statements {
        if !budget.step() {
            return Vec::new();
        }
        let Some(&first) = statement.first() else {
            continue;
        };
        if let Some(TokenKind::Name(word)) = tokens.get(first).map(|token| &token.kind)
            && is_keyword(word)
        {
            continue;
        }
        let type_alias = matches!(
            tokens.get(first).map(|token| &token.kind),
            Some(TokenKind::Name(word)) if word == "type"
        ) && matches!(
            statement
                .get(1)
                .and_then(|index| tokens.get(*index))
                .map(|token| &token.kind),
            Some(TokenKind::Name(_))
        );
        if type_alias {
            continue;
        }
        let mut depth = 0_i64;
        let mut equals = Vec::new();
        for (position, &index) in statement.iter().enumerate() {
            if !budget.step() {
                return Vec::new();
            }
            match tokens.get(index).map(|token| &token.kind) {
                Some(TokenKind::Bracket(bracket)) => {
                    depth += bracket_delta(*bracket);
                    depth = depth.max(0);
                }
                Some(TokenKind::Op("=")) if depth == 0 => equals.push(position),
                _ => {}
            }
        }
        let Some(&last_equal) = equals.last() else {
            continue;
        };
        let Some(value_indices) = statement.get(last_equal.saturating_add(1)..) else {
            continue;
        };
        let value_tokens: Vec<&Token> = value_indices
            .iter()
            .filter_map(|index| tokens.get(*index))
            .collect();
        let parsed = const_string_span(&value_tokens, &mut budget);
        if budget.is_exhausted() {
            return Vec::new();
        }
        if let Some((text, _)) = parsed {
            found.push(text);
        }
    }
    found
}

/// Compute the byte span of an assignment value using reference node bounds.
fn expression_span(tokens: &[&Token], budget: &mut ScanBudget) -> Option<Span> {
    let trimmed = trim_redundant_parens(tokens, budget);
    if budget.is_exhausted() {
        return None;
    }
    let first = trimmed.first()?;
    let last = trimmed.last()?;
    Some(Span {
        start: first.span.start,
        end: last.span.end,
    })
}

/// List top-level single-target assignment value spans.
pub(crate) fn assignment_value_spans(source: &str) -> Vec<(String, Span)> {
    if source.len() > MAX_SOURCE_BYTES {
        return Vec::new();
    }
    let mut budget = ScanBudget::new();
    let tokens = lexer::scan(source);
    let Some(statements) = top_level_statements(&tokens, &mut budget) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for statement in statements {
        if !budget.step() {
            return Vec::new();
        }
        let Some(&first) = statement.first() else {
            continue;
        };
        if let Some(TokenKind::Name(word)) = tokens.get(first).map(|token| &token.kind)
            && is_keyword(word)
        {
            continue;
        }
        let mut depth = 0_i64;
        let mut colon_before = false;
        let mut equals = Vec::new();
        for (position, &index) in statement.iter().enumerate() {
            if !budget.step() {
                return Vec::new();
            }
            match tokens.get(index).map(|token| &token.kind) {
                Some(TokenKind::Bracket(bracket)) => {
                    depth += bracket_delta(*bracket);
                    depth = depth.max(0);
                }
                Some(TokenKind::Op(":")) if depth == 0 && equals.is_empty() => {
                    colon_before = true;
                }
                Some(TokenKind::Op("=")) if depth == 0 => equals.push(position),
                _ => {}
            }
        }
        if colon_before || equals.len() != 1 {
            continue;
        }
        let Some(&equal_position) = equals.first() else {
            continue;
        };
        let target_indices = statement.get(..equal_position).unwrap_or(&[]);
        let target_tokens: Vec<&Token> = target_indices
            .iter()
            .filter_map(|index| tokens.get(*index))
            .collect();
        let trimmed_target = trim_redundant_parens(&target_tokens, &mut budget);
        if budget.is_exhausted() {
            return Vec::new();
        }
        let Some(TokenKind::Name(name)) = trimmed_target
            .first()
            .filter(|_| trimmed_target.len() == 1)
            .map(|token| &token.kind)
        else {
            continue;
        };
        if is_keyword(name) {
            continue;
        }
        let value_indices = statement
            .get(equal_position.saturating_add(1)..)
            .unwrap_or(&[]);
        let value_tokens: Vec<&Token> = value_indices
            .iter()
            .filter_map(|index| tokens.get(*index))
            .collect();
        let span = expression_span(&value_tokens, &mut budget);
        if budget.is_exhausted() {
            return Vec::new();
        }
        if let Some(span) = span {
            found.push((name.clone(), span));
        }
    }
    found
}

/// Return the byte offset of the first character of the line containing `offset`.
fn line_start(source: &str, offset: usize) -> usize {
    let Some(prefix) = source.get(..offset) else {
        return 0;
    };
    prefix
        .as_bytes()
        .iter()
        .rev()
        .position(|byte| *byte == b'\n')
        .map_or(0, |distance| prefix.len().saturating_sub(distance))
}

/// Extend a block start backwards across contiguous decorator lines.
fn decorator_start(source: &str, block: &Block, budget: &mut ScanBudget) -> Option<usize> {
    let mut start = line_start(source, block.header.start);
    loop {
        if !budget.step() {
            return None;
        }
        if start == 0 {
            return Some(start);
        }
        let previous_end = start.saturating_sub(1);
        if source.as_bytes().get(previous_end) != Some(&b'\n') {
            return Some(start);
        }
        let previous_start = line_start(source, previous_end);
        let line = source
            .get(previous_start..previous_end)
            .unwrap_or("")
            .trim_end_matches('\r');
        if !budget.spend(line.len().saturating_add(1)) {
            return None;
        }
        let trimmed = line.trim_start_matches([' ', '\t']);
        let indent = line.len().saturating_sub(trimmed.len());
        if indent == block.indent && trimmed.starts_with('@') {
            start = previous_start;
            continue;
        }
        return Some(start);
    }
}

/// Return true when a token kind can end a postfix callee expression.
fn is_postfix_end(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Name(_)
            | TokenKind::Number(_)
            | TokenKind::Str(_)
            | TokenKind::Bracket(')' | ']' | '}')
    )
}

/// Walk backwards from a terminal atom to the start of its postfix expression.
fn postfix_start(
    tokens: &[&Token],
    pairs: &[Option<usize>],
    mut start: usize,
    budget: &mut ScanBudget,
) -> Option<usize> {
    loop {
        if !budget.step() {
            return None;
        }
        if let Some(TokenKind::Bracket(')' | ']' | '}')) =
            tokens.get(start).map(|token| &token.kind)
        {
            let Some(open) = pairs.get(start).copied().flatten() else {
                break;
            };
            if open == 0 {
                return Some(0);
            }
            if tokens
                .get(open.saturating_sub(1))
                .is_some_and(|token| is_postfix_end(&token.kind))
            {
                start = open.saturating_sub(1);
                continue;
            }
            return Some(open);
        }
        if start >= 2
            && matches!(
                tokens.get(start - 1).map(|token| &token.kind),
                Some(TokenKind::Op("."))
            )
        {
            start -= 2;
            continue;
        }
        break;
    }
    Some(start)
}

/// Normalise a numeric literal the way Python's literal evaluator renders it.
fn normalize_number(text: &str) -> String {
    let cleaned: String = text.chars().filter(|character| *character != '_').collect();
    let lower = cleaned.to_ascii_lowercase();
    if let Some(hex) = lower.strip_prefix("0x")
        && let Ok(value) = i128::from_str_radix(hex, 16)
    {
        return value.to_string();
    }
    if let Some(octal) = lower.strip_prefix("0o")
        && let Ok(value) = i128::from_str_radix(octal, 8)
    {
        return value.to_string();
    }
    if let Some(binary) = lower.strip_prefix("0b")
        && let Ok(value) = i128::from_str_radix(binary, 2)
    {
        return value.to_string();
    }
    if lower.ends_with('j') {
        return lower;
    }
    if lower.contains('.') || lower.contains('e') {
        if let Ok(value) = cleaned.parse::<f64>()
            && value.is_finite()
        {
            return crate::pyjson::repr_f64(value);
        }
        return lower;
    }
    if !cleaned.is_empty()
        && cleaned.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(value) = cleaned.parse::<u128>()
    {
        return value.to_string();
    }
    lower
}

/// Render a callee token slice using compact Python unparse spacing.
fn unparse_tokens(tokens: &[&Token], budget: &mut ScanBudget) -> Option<String> {
    let mut output = String::new();
    for token in tokens {
        if !budget.step() {
            return None;
        }
        match &token.kind {
            TokenKind::Name(word) => output.push_str(word),
            TokenKind::Number(text) => output.push_str(&normalize_number(text)),
            TokenKind::Str(literal) => {
                if literal.f_string {
                    output.push('f');
                } else if literal.bytes {
                    output.push('b');
                }
                output.push_str(&python_str_repr(&literal.value));
            }
            TokenKind::Bracket(bracket) => output.push(*bracket),
            TokenKind::Op(".") => output.push('.'),
            TokenKind::Op(",") => output.push_str(", "),
            TokenKind::Op(":") => output.push(':'),
            TokenKind::Op(operator) => {
                output.push(' ');
                output.push_str(operator);
                output.push(' ');
            }
            TokenKind::Other(character) => output.push(*character),
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent | TokenKind::Comment(_) => {}
        }
    }
    Some(output)
}

/// Locate the first opening parenthesis after a block name within its header.
fn block_header_opener(tokens: &[Token], block: &Block, budget: &mut ScanBudget) -> Option<usize> {
    let start = tokens.partition_point(|token| token.span.start < block.name_span.end);
    for token in tokens.get(start..).unwrap_or(&[]) {
        if !budget.step() {
            return None;
        }
        if token.span.start > block.header.end {
            break;
        }
        if token.span.end <= block.header.end && matches!(&token.kind, TokenKind::Bracket('(')) {
            return Some(token.span.start);
        }
    }
    None
}

/// List string-constant positional call arguments inside top-level functions.
pub(crate) fn call_string_spans(source: &str) -> Vec<(String, Span)> {
    if source.len() > MAX_SOURCE_BYTES {
        return Vec::new();
    }
    let mut budget = ScanBudget::new();
    let tokens = lexer::scan(source);
    let blocks = lexer::scan_blocks(source);
    let mut header_skips: Vec<usize> = Vec::with_capacity(blocks.len());
    for inner in &blocks {
        let opener = block_header_opener(&tokens, inner, &mut budget);
        if budget.is_exhausted() {
            return Vec::new();
        }
        if let Some(opener) = opener {
            header_skips.push(opener);
        }
    }
    header_skips.sort_unstable();
    header_skips.dedup();
    let mut found = Vec::new();
    for block in &blocks {
        if block.indent != 0
            || !matches!(block.kind, BlockKind::Function | BlockKind::AsyncFunction)
        {
            continue;
        }
        let Some(start) = decorator_start(source, block, &mut budget) else {
            return Vec::new();
        };
        let span = Span {
            start,
            end: block.body.end,
        };
        let token_lo = tokens.partition_point(|token| token.span.start < span.start);
        let token_hi = tokens.partition_point(|token| token.span.start <= span.end);
        let definition_tokens: Vec<&Token> = tokens
            .get(token_lo..token_hi)
            .unwrap_or(&[])
            .iter()
            .filter(|token| token.span.start >= span.start && token.span.end <= span.end)
            .collect();
        let Some(pairs) = bracket_pairs(&definition_tokens, &mut budget) else {
            return Vec::new();
        };
        for (index, token) in definition_tokens.iter().enumerate() {
            if !budget.step() {
                return Vec::new();
            }
            if !matches!(&token.kind, TokenKind::Bracket('(')) || index == 0 {
                continue;
            }
            if header_skips.binary_search(&token.span.start).is_ok() {
                continue;
            }
            let Some(previous) = definition_tokens.get(index.saturating_sub(1)) else {
                continue;
            };
            let callable = match &previous.kind {
                TokenKind::Name(word) => !is_keyword(word),
                TokenKind::Number(_) | TokenKind::Str(_) | TokenKind::Bracket(')' | ']' | '}') => {
                    true
                }
                _ => false,
            };
            if !callable {
                continue;
            }
            let Some(close) = pairs.get(index).copied().flatten() else {
                continue;
            };
            let Some(arguments) = definition_tokens.get(index.saturating_add(1)..close) else {
                continue;
            };
            let first_argument = first_argument_slice(arguments, &mut budget);
            if budget.is_exhausted() {
                return Vec::new();
            }
            let Some(first_argument) = first_argument else {
                continue;
            };
            let const_string = const_string_span(first_argument, &mut budget);
            if budget.is_exhausted() {
                return Vec::new();
            }
            let Some((_, arg_span)) = const_string else {
                continue;
            };
            let callee_start = postfix_start(
                &definition_tokens,
                &pairs,
                index.saturating_sub(1),
                &mut budget,
            );
            if budget.is_exhausted() {
                return Vec::new();
            }
            let Some(callee_start) = callee_start else {
                continue;
            };
            let callee_tokens = definition_tokens.get(callee_start..index).unwrap_or(&[]);
            let callee = unparse_tokens(callee_tokens, &mut budget);
            if budget.is_exhausted() {
                return Vec::new();
            }
            let Some(callee) = callee else {
                continue;
            };
            found.push((format!("{}:{}:0", block.name, callee), arg_span));
        }
    }
    found
}

/// Return the tokens of the first positional argument before a top-level comma.
fn first_argument_slice<'a>(
    arguments: &'a [&'a Token],
    budget: &mut ScanBudget,
) -> Option<&'a [&'a Token]> {
    let mut depth = 0_i64;
    for (index, token) in arguments.iter().enumerate() {
        if !budget.step() {
            return None;
        }
        match &token.kind {
            TokenKind::Bracket(bracket) => {
                depth += bracket_delta(*bracket);
                depth = depth.max(0);
            }
            TokenKind::Op(",") if depth == 0 => {
                return arguments.get(..index);
            }
            _ => {}
        }
    }
    Some(arguments)
}

/// Locate a top-level function block and its owning class, if direct.
pub(crate) fn enclosing_class(blocks: &[Block], index: usize) -> Option<String> {
    let block = blocks.get(index)?;
    let mut budget = ScanBudget::new();
    let mut best: Option<&Block> = None;
    for (other_index, candidate) in blocks.iter().enumerate() {
        if !budget.step() {
            return None;
        }
        if other_index == index || !candidate.body.contains(block.header) {
            continue;
        }
        let size = candidate.body.end.saturating_sub(candidate.body.start);
        let better =
            best.is_none_or(|current| size < current.body.end.saturating_sub(current.body.start));
        if better {
            best = Some(candidate);
        }
    }
    let parent = best?;
    if parent.kind == BlockKind::Class && parent.indent == 0 {
        Some(parent.name.clone())
    } else {
        None
    }
}

/// Append canonical token text for structural comparison.
fn append_canonical(
    out: &mut String,
    tokens: &[&Token],
    last_was_separator: &mut bool,
    budget: &mut ScanBudget,
) -> bool {
    for token in tokens {
        if !budget.step() {
            return false;
        }
        match &token.kind {
            TokenKind::Comment(_) => {}
            TokenKind::Indent => {
                out.push_str("{I} ");
                *last_was_separator = false;
            }
            TokenKind::Dedent => {
                out.push_str("{D} ");
                *last_was_separator = false;
            }
            TokenKind::Newline | TokenKind::Op(";") => {
                if !*last_was_separator && !out.is_empty() {
                    out.push_str("; ");
                }
                *last_was_separator = true;
            }
            TokenKind::Name(word) => {
                out.push('N');
                out.push_str(word);
                out.push(' ');
                *last_was_separator = false;
            }
            TokenKind::Number(text) => {
                out.push('C');
                out.push_str(&normalize_number(text));
                out.push(' ');
                *last_was_separator = false;
            }
            TokenKind::Str(literal) => {
                if literal.f_string {
                    out.push('F');
                } else if literal.bytes {
                    out.push('B');
                } else {
                    out.push('S');
                }
                out.push_str(&python_str_repr(&literal.value));
                for field in &literal.fields {
                    out.push('{');
                    let refs: Vec<&Token> = field.iter().collect();
                    *last_was_separator = false;
                    if !append_canonical(out, &refs, last_was_separator, budget) {
                        return false;
                    }
                    out.push('}');
                }
                out.push(' ');
                *last_was_separator = false;
            }
            TokenKind::Bracket(bracket) => {
                out.push('K');
                out.push(*bracket);
                out.push(' ');
                *last_was_separator = false;
            }
            TokenKind::Op(operator) => {
                out.push('O');
                out.push_str(operator);
                out.push(' ');
                *last_was_separator = false;
            }
            TokenKind::Other(character) => {
                out.push('X');
                out.push(*character);
                out.push(' ');
                *last_was_separator = false;
            }
        }
    }
    true
}

/// Return true when a token range is one atom with optional postfix access.
fn is_single_atom(
    tokens: &[&Token],
    pairs: &[Option<usize>],
    start: usize,
    end: usize,
    budget: &mut ScanBudget,
) -> Option<bool> {
    if start >= end {
        return Some(false);
    }
    let Some(first) = tokens.get(start) else {
        return Some(false);
    };
    let mut index = match &first.kind {
        TokenKind::Name(_) | TokenKind::Number(_) | TokenKind::Str(_) => start.saturating_add(1),
        TokenKind::Bracket('(' | '[' | '{') => {
            let Some(close) = pairs.get(start).copied().flatten() else {
                return Some(false);
            };
            if close >= end {
                return Some(false);
            }
            close.saturating_add(1)
        }
        _ => return Some(false),
    };
    while index < end {
        if !budget.step() {
            return None;
        }
        let Some(token) = tokens.get(index) else {
            return Some(false);
        };
        match &token.kind {
            TokenKind::Bracket('(' | '[') => {
                let Some(close) = pairs.get(index).copied().flatten() else {
                    return Some(false);
                };
                if close >= end {
                    return Some(false);
                }
                index = close.saturating_add(1);
            }
            TokenKind::Op(".") => {
                let Some(name) = tokens.get(index.saturating_add(1)) else {
                    return Some(false);
                };
                if index.saturating_add(1) >= end || !matches!(&name.kind, TokenKind::Name(_)) {
                    return Some(false);
                }
                index = index.saturating_add(2);
            }
            _ => return Some(false),
        }
    }
    Some(index == end)
}

/// Drop grouping parentheses around single atoms, matching parsed-node shape.
fn normalize_parens<'a>(tokens: &[&'a Token], budget: &mut ScanBudget) -> Option<Vec<&'a Token>> {
    let pairs = bracket_pairs(tokens, budget)?;
    let mut drop = vec![false; tokens.len()];
    for (index, token) in tokens.iter().enumerate() {
        if !budget.step() {
            return None;
        }
        if !matches!(&token.kind, TokenKind::Bracket('(')) {
            continue;
        }
        let Some(close) = pairs.get(index).copied().flatten() else {
            continue;
        };
        if index > 0 {
            let is_call = match tokens.get(index - 1).map(|previous| &previous.kind) {
                Some(TokenKind::Name(word)) => !is_keyword(word),
                Some(
                    TokenKind::Number(_) | TokenKind::Str(_) | TokenKind::Bracket(')' | ']' | '}'),
                ) => true,
                _ => false,
            };
            if is_call {
                continue;
            }
        }
        if is_single_atom(tokens, &pairs, index.saturating_add(1), close, budget)? {
            if let Some(slot) = drop.get_mut(index) {
                *slot = true;
            }
            if let Some(slot) = drop.get_mut(close) {
                *slot = true;
            }
        }
    }
    Some(
        tokens
            .iter()
            .enumerate()
            .filter(|(index, _)| !drop.get(*index).copied().unwrap_or(false))
            .map(|(_, token)| *token)
            .collect(),
    )
}

/// Render canonical structural text for a token list.
fn canonical_text(tokens: &[&Token], budget: &mut ScanBudget) -> Option<String> {
    let mut output = String::new();
    let mut last_was_separator = false;
    if !append_canonical(&mut output, tokens, &mut last_was_separator, budget) {
        return None;
    }
    let trimmed = output.trim_end_matches([' ', ';']);
    Some(trimmed.to_owned())
}

/// Remove a leading docstring statement from a function body token list.
fn strip_docstring<'a>(body: &[&'a Token], budget: &mut ScanBudget) -> Option<Vec<&'a Token>> {
    let mut start = 0_usize;
    while let Some(token) = body.get(start) {
        if !budget.step() {
            return None;
        }
        if matches!(
            &token.kind,
            TokenKind::Indent | TokenKind::Newline | TokenKind::Comment(_)
        ) {
            start += 1;
        } else {
            break;
        }
    }
    if start >= body.len() {
        return Some(body.to_vec());
    }
    let mut depth = 0_i64;
    let mut end = start;
    while let Some(token) = body.get(end) {
        if !budget.step() {
            return None;
        }
        match &token.kind {
            TokenKind::Bracket(bracket) => {
                depth += bracket_delta(*bracket);
                depth = depth.max(0);
                end += 1;
            }
            TokenKind::Op(";") | TokenKind::Newline if depth == 0 => break,
            TokenKind::Comment(_) => {
                end += 1;
            }
            _ => end += 1,
        }
    }
    let statement: Vec<&Token> = body
        .get(start..end)
        .unwrap_or(&[])
        .iter()
        .filter(|token| !matches!(&token.kind, TokenKind::Comment(_)))
        .copied()
        .collect();
    if const_string_span(&statement, budget).is_none() {
        if budget.is_exhausted() {
            return None;
        }
        return Some(body.to_vec());
    }
    let mut remaining = Vec::with_capacity(body.len());
    remaining.extend_from_slice(body.get(..start).unwrap_or(&[]));
    let skip_separator = body
        .get(end)
        .filter(|token| matches!(&token.kind, TokenKind::Newline | TokenKind::Op(";")));
    let resume = if skip_separator.is_some() {
        end.saturating_add(1)
    } else {
        end
    };
    remaining.extend_from_slice(body.get(resume..).unwrap_or(&[]));
    Some(remaining)
}

/// Return a stable structural digest of one function or method definition.
pub(crate) fn function_fingerprint(
    source: &str,
    tokens: &[Token],
    block: &Block,
    strip_leading_docstring: bool,
) -> String {
    fingerprint(source, tokens, block, strip_leading_docstring).unwrap_or_else(|| sha256_hex(b""))
}

/// Compute a structural digest, failing closed on scan limits.
fn fingerprint(
    source: &str,
    tokens: &[Token],
    block: &Block,
    strip_leading_docstring: bool,
) -> Option<String> {
    if source.len() > MAX_SOURCE_BYTES {
        return None;
    }
    let mut budget = ScanBudget::new();
    let start = decorator_start(source, block, &mut budget)?;
    let span = Span {
        start,
        end: block.body.end,
    };
    let token_lo = tokens.partition_point(|token| token.span.start < span.start);
    let token_hi = tokens.partition_point(|token| token.span.start <= span.end);
    let in_span: Vec<&Token> = tokens
        .get(token_lo..token_hi)
        .unwrap_or(&[])
        .iter()
        .filter(|token| token.span.start >= span.start && token.span.end <= span.end)
        .collect();
    if !budget.spend(in_span.len()) {
        return None;
    }
    let header: Vec<&Token> = in_span
        .iter()
        .copied()
        .filter(|token| token.span.end <= block.header.end)
        .collect();
    let mut body: Vec<&Token> = in_span
        .iter()
        .copied()
        .filter(|token| token.span.start >= block.body.start && token.span.end <= block.body.end)
        .collect();
    if strip_leading_docstring {
        body = strip_docstring(&body, &mut budget)?;
    }
    let header = normalize_parens(&header, &mut budget)?;
    let body = normalize_parens(&body, &mut budget)?;
    let mut combined = canonical_text(&header, &mut budget)?;
    combined.push_str(" || ");
    combined.push_str(&canonical_text(&body, &mut budget)?);
    Some(sha256_hex(combined.as_bytes()))
}
