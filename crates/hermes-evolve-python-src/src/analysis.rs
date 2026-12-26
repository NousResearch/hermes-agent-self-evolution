//! Restricted-parser ports of the consumer-role and string-neighbor checks.
//!
//! [`sites`] lists likely serialization and compatibility call sites without
//! importing the scanned sources. [`neighbors`] suggests synthetic inputs,
//! not expected answers, from whitespace-sensitive edits. Both ports walk
//! flattened token streams: replacement-field tokens of f-strings are
//! spliced in behind their string token, and syntax roles are approximated
//! lexically rather than through a full grammar.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::ops::ControlFlow;

use crate::lexer::{self, Block, Span, Token, TokenKind, is_keyword};
use crate::{PySrcError, Result};

/// Syntax role of a consumer call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CallRole {
    /// The call is a direct operand of a comparison.
    Comparison,
    /// The call fills an f-string replacement field.
    Interpolation,
    /// Any other position.
    Other,
}

/// A located consumer call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSite {
    /// 1-based line of the call.
    pub line: usize,
    /// Name of the innermost enclosing definition, or `"<module>"`.
    pub owner: String,
    /// Syntax role of the call.
    pub role: CallRole,
}

/// List direct named-import call sites. Hints only, not binding or reach proof.
///
/// Follows direct absolute `from <module> import <symbol>` bindings through
/// enclosing scopes and reports each matching call as a line, an owner name,
/// and a role. Results are sorted by line, owner, then role.
pub fn sites(source: &str, module: &str, symbol: &str) -> Vec<CallSite> {
    let tokens = lexer::scan(source);
    let blocks = lexer::scan_blocks(source);
    let bindings = collect_bindings(&tokens, &blocks, module, symbol);
    if bindings.is_empty() {
        return Vec::new();
    }
    let (flat, fields) = flatten_with_fields(&tokens);
    let pairs = bracket_matches(&flat);
    let mut found = Vec::new();
    for (name_index, bounds) in call_candidates(&flat, &pairs, &fields) {
        let TokenKind::Name(name) = &flat[name_index].kind else {
            continue;
        };
        let chain = scope_chain(&blocks, flat[name_index].span);
        let bound = chain.iter().any(|scope| {
            bindings
                .get(scope)
                .is_some_and(|names| names.contains(name))
        });
        if !bound {
            continue;
        }
        let owner = match chain.first().copied().flatten() {
            Some(index) => blocks[index].name.clone(),
            None => "<module>".to_owned(),
        };
        let role = call_role(&flat, &pairs, &fields, bounds);
        found.push(CallSite {
            line: flat[name_index].line,
            owner,
            role,
        });
    }
    found.sort_by(|left, right| {
        (left.line, &left.owner, left.role).cmp(&(right.line, &right.owner, right.role))
    });
    found
}

/// Whitespace replacement variants, mirroring the referenced menu.
const SPACES: [&str; 7] = [" ", "\t", "", "\u{a0}", "\u{3000}", "\n", "\r\n"];

/// String methods counted as whitespace-sensitive.
const SPACE_METHODS: [&str; 7] = [
    "strip",
    "rstrip",
    "lstrip",
    "isspace",
    "split",
    "rsplit",
    "splitlines",
];

/// Methods whose first string argument is treated as a whitespace pattern.
const PATTERN_METHODS: [&str; 8] = [
    "compile",
    "finditer",
    "match",
    "search",
    "sub",
    "fullmatch",
    "startswith",
    "endswith",
];

/// Yield a deterministic prefix of distinct edits; use only on synthetic text.
///
/// When the recognized whitespace-sensitive constructs of `before` and
/// `after` differ, distinct variants of `seed` are returned in the reference
/// order: whitespace-run replacements first, then single-run replacements
/// and word-edge insertions. `limit` must be positive.
pub fn neighbors(before: &str, after: &str, seed: &str, limit: usize) -> Result<Vec<String>> {
    if limit < 1 {
        return Err(PySrcError::Source(
            "expected a positive input limit".to_owned(),
        ));
    }
    let mut before_signals = signals(before);
    let mut after_signals = signals(after);
    before_signals.sort();
    after_signals.sort();
    if before_signals == after_signals {
        return Ok(Vec::new());
    }
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(seed.to_owned());
    let mut output = Vec::new();
    visit_variants(seed, |variant| {
        if visited.insert(variant.clone()) {
            output.push(variant);
            if output.len() >= limit {
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    });
    Ok(output)
}

/// Scope identity: index into a block list, or the module.
type ScopeId = Option<usize>;

/// An import statement restricted to its module path and aliases.
struct ImportStatement {
    module: String,
    relative: bool,
    aliases: Vec<(String, Option<String>)>,
}

/// Collect the local names bound by matching imports, keyed by scope.
fn collect_bindings(
    tokens: &[Token],
    blocks: &[Block],
    module: &str,
    symbol: &str,
) -> HashMap<ScopeId, HashSet<String>> {
    let mut bindings: HashMap<ScopeId, HashSet<String>> = HashMap::new();
    for (index, token) in tokens.iter().enumerate() {
        if !is_name(token, "from") || !starts_logical_line(tokens, index) {
            continue;
        }
        let Some(import) = parse_import(tokens, index) else {
            continue;
        };
        if import.relative || import.module != module {
            continue;
        }
        for (name, alias) in import.aliases {
            if name != symbol {
                continue;
            }
            let local = alias.unwrap_or(name);
            let scope = innermost_scope(blocks, token.span);
            bindings.entry(scope).or_default().insert(local);
        }
    }
    bindings
}

/// Parse an import statement starting at a `from` keyword.
fn parse_import(tokens: &[Token], start: usize) -> Option<ImportStatement> {
    let mut index = start + 1;
    let mut relative = false;
    while matches!(
        tokens.get(index).map(|token| &token.kind),
        Some(TokenKind::Op("."))
    ) {
        relative = true;
        index += 1;
    }
    let mut module = String::new();
    if let Some(TokenKind::Name(part)) = tokens.get(index).map(|token| &token.kind) {
        module.push_str(part);
        index += 1;
    } else {
        return Some(ImportStatement {
            module,
            relative,
            aliases: Vec::new(),
        });
    }
    while matches!(
        tokens.get(index).map(|token| &token.kind),
        Some(TokenKind::Op("."))
    ) && matches!(
        tokens.get(index + 1).map(|token| &token.kind),
        Some(TokenKind::Name(_))
    ) {
        if let Some(TokenKind::Name(part)) = tokens.get(index + 1).map(|token| &token.kind) {
            module.push('.');
            module.push_str(part);
        }
        index += 2;
    }
    if !is_name_at(tokens, index, "import") {
        return None;
    }
    index += 1;
    let mut aliases = Vec::new();
    let mut parenthesized = false;
    if matches!(
        tokens.get(index).map(|token| &token.kind),
        Some(TokenKind::Bracket('('))
    ) {
        parenthesized = true;
        index += 1;
    }
    while let Some(token) = tokens.get(index) {
        match &token.kind {
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent | TokenKind::Op(";") => {
                break;
            }
            TokenKind::Bracket(')') if parenthesized => {
                break;
            }
            TokenKind::Name(name) => {
                let mut alias = (name.clone(), None);
                if is_name_at(tokens, index + 1, "as")
                    && let Some(TokenKind::Name(renamed)) =
                        tokens.get(index + 2).map(|token| &token.kind)
                {
                    alias = (name.clone(), Some(renamed.clone()));
                    index += 2;
                }
                aliases.push(alias);
                index += 1;
            }
            _ => {
                index += 1;
            }
        }
    }
    Some(ImportStatement {
        module,
        relative,
        aliases,
    })
}

/// Return true when the token at `index` is `word`.
fn is_name_at(tokens: &[Token], index: usize, word: &str) -> bool {
    matches!(
        tokens.get(index).map(|token| &token.kind),
        Some(TokenKind::Name(name)) if name == word
    )
}

/// Return true when the token is `word` as a name.
fn is_name(token: &Token, word: &str) -> bool {
    matches!(&token.kind, TokenKind::Name(name) if name == word)
}

/// Return true when `index` starts a logical line.
fn starts_logical_line(tokens: &[Token], index: usize) -> bool {
    matches!(
        index
            .checked_sub(1)
            .and_then(|previous| tokens.get(previous))
            .map(|token| &token.kind),
        None | Some(
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent | TokenKind::Op(";")
        )
    )
}

/// Return the innermost block containing `span`, or the module.
fn innermost_scope(blocks: &[Block], span: Span) -> ScopeId {
    containing_blocks(blocks, span)
        .into_iter()
        .min_by_key(|index| blocks[*index].body.end - blocks[*index].body.start)
}

/// List block indices whose body contains `span`.
fn containing_blocks(blocks: &[Block], span: Span) -> Vec<usize> {
    blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| block.body.contains(span))
        .map(|(index, _)| index)
        .collect()
}

/// Return the enclosing scopes of `span`, innermost first, ending at the module.
fn scope_chain(blocks: &[Block], span: Span) -> Vec<ScopeId> {
    let mut chain: Vec<ScopeId> = containing_blocks(blocks, span)
        .into_iter()
        .map(Some)
        .collect();
    chain.sort_by_key(|scope| {
        scope.map_or(usize::MAX, |index| {
            blocks[index].body.end - blocks[index].body.start
        })
    });
    chain.push(None);
    chain
}

/// Maximum nesting depth followed while flattening replacement fields.
const MAX_FLATTEN_DEPTH: usize = lexer::MAX_FSTRING_DEPTH + 1;

/// Pending step for the iterative token flattening pass.
enum FlatWork<'a> {
    /// Continue appending a token slice from `index` onward at `depth`.
    Tokens {
        tokens: &'a [Token],
        index: usize,
        depth: usize,
    },
    /// Begin a replacement-field expression at `depth`.
    BeginField { tokens: &'a [Token], depth: usize },
    /// Close a replacement-field expression that began at `start`.
    EndField { start: usize },
}

/// Flatten a token stream, splicing replacement-field tokens behind strings.
fn flatten_with_fields(tokens: &[Token]) -> (Vec<&Token>, Vec<(usize, usize)>) {
    let mut flat = Vec::new();
    let mut fields = Vec::new();
    let mut stack = vec![FlatWork::Tokens {
        tokens,
        index: 0,
        depth: 0,
    }];
    while let Some(work) = stack.pop() {
        match work {
            FlatWork::Tokens {
                tokens,
                index,
                depth,
            } => {
                let Some(token) = tokens.get(index) else {
                    continue;
                };
                flat.push(token);
                stack.push(FlatWork::Tokens {
                    tokens,
                    index: index + 1,
                    depth,
                });
                if let TokenKind::Str(literal) = &token.kind
                    && depth < MAX_FLATTEN_DEPTH
                {
                    for field in literal.fields.iter().rev() {
                        stack.push(FlatWork::BeginField {
                            tokens: field,
                            depth: depth + 1,
                        });
                    }
                }
            }
            FlatWork::BeginField { tokens, depth } => {
                stack.push(FlatWork::EndField { start: flat.len() });
                stack.push(FlatWork::Tokens {
                    tokens,
                    index: 0,
                    depth,
                });
            }
            FlatWork::EndField { start } => {
                if flat.len() > start {
                    fields.push((start, flat.len() - 1));
                }
            }
        }
    }
    (flat, fields)
}

/// Compute the bracket partner index of every bracket in a flat stream.
fn bracket_matches(flat: &[&Token]) -> Vec<Option<usize>> {
    let mut pairs = vec![None; flat.len()];
    let mut stack: Vec<(char, usize)> = Vec::new();
    for (index, token) in flat.iter().enumerate() {
        if let TokenKind::Bracket(bracket) = &token.kind {
            match bracket {
                '(' | '[' | '{' => stack.push((*bracket, index)),
                closer @ (')' | ']' | '}') => {
                    let opener = match closer {
                        ')' => '(',
                        ']' => '[',
                        _ => '{',
                    };
                    while let Some((open, top)) = stack.pop() {
                        if open == opener {
                            pairs[top] = Some(index);
                            pairs[index] = Some(top);
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    pairs
}

/// Token bounds of a call whose callee is a bare name.
#[derive(Clone, Copy, Debug)]
struct CallBounds {
    /// First token of the callee expression, including grouping parentheses.
    start: usize,
    /// Token index of the call-closing parenthesis.
    close: usize,
}

/// List call candidates with their distinct bounds.
fn call_candidates(
    flat: &[&Token],
    pairs: &[Option<usize>],
    fields: &[(usize, usize)],
) -> Vec<(usize, CallBounds)> {
    let mut candidates = Vec::new();
    for (index, token) in flat.iter().enumerate() {
        let TokenKind::Name(name) = &token.kind else {
            continue;
        };
        if is_keyword(name) || is_excluded_callee(flat, index) {
            continue;
        }
        if let Some(bounds) = call_bounds(flat, pairs, fields, index) {
            candidates.push((index, bounds));
        }
    }
    candidates
}

/// Return true when a name cannot be a call callee in its token context.
fn is_excluded_callee(flat: &[&Token], index: usize) -> bool {
    let Some(previous) = index.checked_sub(1).and_then(|position| flat.get(position)) else {
        return false;
    };
    match &previous.kind {
        TokenKind::Op(".") => true,
        TokenKind::Name(word) => matches!(word.as_str(), "def" | "class" | "import"),
        _ => false,
    }
}

/// Return the bounds of the call whose callee name is at `name_index`.
fn call_bounds(
    flat: &[&Token],
    pairs: &[Option<usize>],
    fields: &[(usize, usize)],
    name_index: usize,
) -> Option<CallBounds> {
    let mut start = name_index;
    let mut end = name_index;
    loop {
        if matches!(
            flat.get(end + 1).map(|token| &token.kind),
            Some(TokenKind::Bracket('('))
        ) {
            let open = end + 1;
            let close = pairs.get(open).copied().flatten()?;
            return Some(CallBounds { start, close });
        }
        if start == 0 {
            return None;
        }
        let open = start - 1;
        if !matches!(&flat[open].kind, TokenKind::Bracket('('))
            || pairs.get(open).copied().flatten() != Some(end + 1)
            || !is_grouping_open(flat, fields, open)
        {
            return None;
        }
        start = open;
        end += 1;
    }
}

/// Return true when the `(` at `open` groups an expression rather than opening
/// an argument list.
fn is_grouping_open(flat: &[&Token], fields: &[(usize, usize)], open: usize) -> bool {
    is_field_start(fields, open) || !has_callable_predecessor(flat, open)
}

/// Return true when `index` starts a replacement-field expression.
fn is_field_start(fields: &[(usize, usize)], index: usize) -> bool {
    fields.iter().any(|&(start, _)| start == index)
}

/// Return true when a callable expression ends immediately before `open`.
fn has_callable_predecessor(flat: &[&Token], open: usize) -> bool {
    let Some(previous) = open.checked_sub(1).and_then(|position| flat.get(position)) else {
        return false;
    };
    match &previous.kind {
        TokenKind::Name(word) => !is_keyword(word),
        TokenKind::Number(_) | TokenKind::Str(_) | TokenKind::Bracket(')' | ']' | '}') => true,
        _ => false,
    }
}

/// Determine the syntax role of the call described by `bounds`.
fn call_role(
    flat: &[&Token],
    pairs: &[Option<usize>],
    fields: &[(usize, usize)],
    bounds: CallBounds,
) -> CallRole {
    let mut first = bounds.start;
    let mut last = bounds.close;
    while first > 0
        && matches!(&flat[first - 1].kind, TokenKind::Bracket('('))
        && pairs.get(first - 1).copied().flatten() == Some(last + 1)
        && is_grouping_open(flat, fields, first - 1)
    {
        first -= 1;
        last += 1;
    }
    if is_comparison_neighbor(flat, first.checked_sub(1), true)
        || is_comparison_neighbor(flat, last.checked_add(1), false)
    {
        return CallRole::Comparison;
    }
    if is_outermost_field_expression(flat, pairs, fields, bounds.start, bounds.close) {
        return CallRole::Interpolation;
    }
    CallRole::Other
}

/// Return true when the neighbor token at `index` acts as a comparison.
fn is_comparison_neighbor(flat: &[&Token], index: Option<usize>, before: bool) -> bool {
    let Some(index) = index else { return false };
    let Some(token) = flat.get(index) else {
        return false;
    };
    match &token.kind {
        TokenKind::Op("==" | "!=" | "<" | ">" | "<=" | ">=") => true,
        TokenKind::Name(word) if word == "is" => true,
        TokenKind::Name(word) if word == "in" => {
            if before {
                !inside_for_header(flat, index)
            } else {
                true
            }
        }
        TokenKind::Name(word) if word == "not" => {
            if before {
                index
                    .checked_sub(1)
                    .is_some_and(|previous| flat_name_is(flat, previous, "is"))
            } else {
                flat_name_is(flat, index + 1, "in")
            }
        }
        _ => false,
    }
}

/// Return true when the flat token at `index` is the name `word`.
fn flat_name_is(flat: &[&Token], index: usize, word: &str) -> bool {
    matches!(
        flat.get(index).map(|token| &token.kind),
        Some(TokenKind::Name(name)) if name == word
    )
}

/// Return true when the `in` at `index` belongs to a `for` header.
fn inside_for_header(flat: &[&Token], index: usize) -> bool {
    let mut scan = index;
    while scan > 0 {
        scan -= 1;
        if let TokenKind::Name(word) = &flat[scan].kind {
            match word.as_str() {
                "for" => return true,
                "if" | "elif" | "while" => return false,
                _ => {}
            }
        }
        if matches!(
            flat[scan].kind,
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent
        ) {
            return false;
        }
    }
    false
}

/// Return true when a call spans a whole replacement-field expression.
fn is_outermost_field_expression(
    flat: &[&Token],
    pairs: &[Option<usize>],
    fields: &[(usize, usize)],
    start: usize,
    close: usize,
) -> bool {
    fields.iter().any(|&(field_start, field_end)| {
        let mut first = field_start;
        let mut last = field_end;
        while first < last
            && matches!(&flat[first].kind, TokenKind::Bracket('('))
            && pairs.get(first).copied().flatten() == Some(last)
        {
            first += 1;
            last -= 1;
        }
        first == start && last == close
    })
}

/// List the recognized whitespace-sensitive constructs of a source text.
fn signals(source: &str) -> Vec<String> {
    let tokens = lexer::scan(source);
    let (flat, _) = flatten_with_fields(&tokens);
    let pairs = bracket_matches(&flat);
    let mut found = Vec::new();
    for index in 0..flat.len() {
        let token = flat[index];
        if let TokenKind::Str(literal) = &token.kind
            && !literal.f_string
            && !literal.bytes
            && is_whitespace_text(&literal.value)
            && (is_comparison_neighbor(&flat, index.checked_sub(1), true)
                || is_comparison_neighbor(&flat, index.checked_add(1), false))
        {
            let (start, end) = region_bounds(&flat, index);
            found.push(format!("compare:{}", canonical_region(&flat, start, end)));
        }
        if let TokenKind::Name(name) = &token.kind
            && is_dot_call(&flat, &pairs, index)
            && (SPACE_METHODS.contains(&name.as_str())
                || (PATTERN_METHODS.contains(&name.as_str())
                    && has_whitespace_pattern(&flat, &pairs, index)))
            && let Some((start, end)) = method_region(&flat, &pairs, index)
        {
            found.push(format!("call:{}", canonical_region(&flat, start, end)));
        }
    }
    found
}

/// Return true for code points that Python `str.isspace` treats as whitespace.
fn is_py_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

/// Return true for non-empty text made only of whitespace.
fn is_whitespace_text(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_py_whitespace)
}

/// Return true when `index` is a method name followed by a balanced call.
fn is_dot_call(flat: &[&Token], pairs: &[Option<usize>], index: usize) -> bool {
    if !matches!(
        flat.get(index + 1).map(|token| &token.kind),
        Some(TokenKind::Bracket('('))
    ) {
        return false;
    }
    if pairs.get(index + 1).copied().flatten().is_none() {
        return false;
    }
    matches!(
        index
            .checked_sub(1)
            .and_then(|previous| flat.get(previous))
            .map(|token| &token.kind),
        Some(TokenKind::Op("."))
    )
}

/// Return true when the first argument of a pattern call is a matching literal.
fn has_whitespace_pattern(flat: &[&Token], pairs: &[Option<usize>], name_index: usize) -> bool {
    let open = name_index + 1;
    let Some(close) = pairs.get(open).copied().flatten() else {
        return false;
    };
    let Some((mut start, mut end)) = first_argument_bounds(flat, pairs, open, close) else {
        return false;
    };
    while start < end
        && matches!(&flat[start].kind, TokenKind::Bracket('('))
        && pairs.get(start).copied().flatten() == Some(end)
    {
        start += 1;
        end -= 1;
    }
    if start > end {
        return false;
    }
    let mut pattern = String::new();
    for token in &flat[start..=end] {
        let TokenKind::Str(literal) = &token.kind else {
            return false;
        };
        if literal.f_string || literal.bytes {
            return false;
        }
        pattern.push_str(&literal.value);
    }
    pattern.contains("\\s") || pattern.chars().any(is_py_whitespace)
}

/// Return the flat-index bounds of the first argument of a balanced call.
fn first_argument_bounds(
    flat: &[&Token],
    pairs: &[Option<usize>],
    open: usize,
    close: usize,
) -> Option<(usize, usize)> {
    let start = open + 1;
    if start >= close {
        return None;
    }
    let mut index = start;
    while index < close {
        match &flat[index].kind {
            TokenKind::Bracket('(' | '[' | '{') => {
                let matched = pairs.get(index).copied().flatten()?;
                index = matched.saturating_add(1);
            }
            TokenKind::Op(",") | TokenKind::Bracket(_) => {
                return (index > start).then_some((start, index - 1));
            }
            _ => index += 1,
        }
    }
    Some((start, close - 1))
}

/// Return the flat-index bounds of the expression containing `index`.
fn region_bounds(flat: &[&Token], index: usize) -> (usize, usize) {
    let mut start = index;
    while start > 0 && !is_region_boundary(flat[start - 1]) {
        start -= 1;
    }
    let mut end = index;
    while end + 1 < flat.len() && !is_region_boundary(flat[end + 1]) {
        end += 1;
    }
    (start, end)
}

/// Return the object-to-call bounds of a method call.
fn method_region(
    flat: &[&Token],
    pairs: &[Option<usize>],
    name_index: usize,
) -> Option<(usize, usize)> {
    let open = name_index + 1;
    let close = pairs.get(open).copied().flatten()?;
    let dot = name_index.checked_sub(1)?;
    let mut start = dot;
    while start > 0 && !is_region_boundary(flat[start - 1]) {
        start -= 1;
    }
    Some((start, close))
}

/// Return true when a token ends a comparison or operand region.
fn is_region_boundary(token: &Token) -> bool {
    match &token.kind {
        TokenKind::Newline
        | TokenKind::Indent
        | TokenKind::Dedent
        | TokenKind::Comment(_)
        | TokenKind::Bracket(_) => true,
        TokenKind::Op(operator) => matches!(
            *operator,
            ";" | ","
                | ":"
                | "="
                | "+="
                | "-="
                | "*="
                | "/="
                | "%="
                | "&="
                | "|="
                | "^="
                | "@="
                | "//="
                | "**="
                | ">>="
                | "<<="
                | "->"
                | ":="
        ),
        TokenKind::Name(word) => matches!(
            word.as_str(),
            "and"
                | "or"
                | "not"
                | "lambda"
                | "if"
                | "else"
                | "elif"
                | "while"
                | "for"
                | "return"
                | "yield"
                | "assert"
                | "raise"
                | "del"
                | "import"
                | "from"
                | "as"
                | "with"
                | "try"
                | "except"
                | "finally"
                | "global"
                | "nonlocal"
                | "pass"
                | "break"
                | "continue"
                | "async"
                | "class"
                | "def"
        ),
        _ => false,
    }
}

/// Render a flat-index range as a canonical, spacing-insensitive text.
fn canonical_region(flat: &[&Token], start: usize, end: usize) -> String {
    let mut text = String::new();
    for token in flat[start..=end].iter().copied() {
        match &token.kind {
            TokenKind::Name(word) | TokenKind::Number(word) => {
                text.push_str(word);
                text.push(' ');
            }
            TokenKind::Op(operator) => {
                text.push_str(operator);
                text.push(' ');
            }
            TokenKind::Bracket(bracket) => {
                text.push(*bracket);
                text.push(' ');
            }
            TokenKind::Str(literal) => {
                let _ = write!(text, "{:?}", literal.value);
                text.push(' ');
            }
            _ => {}
        }
    }
    text.trim_end().to_owned()
}

/// Visit edit variants of a seed lazily, stopping when `visit` breaks.
fn visit_variants(seed: &str, mut visit: impl FnMut(String) -> ControlFlow<()>) {
    for space in SPACES {
        if visit(replace_whitespace_runs(seed, space)).is_break() {
            return;
        }
    }
    for (start, end, is_space) in char_runs(seed) {
        if is_space {
            for space in SPACES {
                if visit(replace_run(seed, start, end, space)).is_break() {
                    return;
                }
            }
        } else {
            for position in [start, end] {
                for space in SPACES.iter().filter(|space| !space.is_empty()) {
                    if visit(insert_at(seed, position, space)).is_break() {
                        return;
                    }
                }
            }
        }
    }
}

/// Replace every whitespace run of `seed` with `space`.
fn replace_whitespace_runs(seed: &str, space: &str) -> String {
    let mut output = String::new();
    let mut in_run = false;
    for character in seed.chars() {
        if is_py_whitespace(character) {
            if !in_run {
                output.push_str(space);
                in_run = true;
            }
        } else {
            output.push(character);
            in_run = false;
        }
    }
    output
}

/// Split `seed` into maximal runs of whitespace or non-whitespace.
fn char_runs(seed: &str) -> Vec<(usize, usize, bool)> {
    let mut runs = Vec::new();
    let mut start = None;
    let mut current_is_space = false;
    for (offset, character) in seed.char_indices() {
        let is_space = is_py_whitespace(character);
        match start {
            Some(_) if is_space == current_is_space => {}
            Some(found) => {
                runs.push((found, offset, current_is_space));
                start = Some(offset);
                current_is_space = is_space;
            }
            None => {
                start = Some(offset);
                current_is_space = is_space;
            }
        }
    }
    if let Some(found) = start {
        runs.push((found, seed.len(), current_is_space));
    }
    runs
}

/// Replace the byte range `start..end` of `seed` with `space`.
fn replace_run(seed: &str, start: usize, end: usize, space: &str) -> String {
    let mut output = String::new();
    output.push_str(seed.get(..start).unwrap_or(""));
    output.push_str(space);
    output.push_str(seed.get(end..).unwrap_or(""));
    output
}

/// Insert `space` at the byte offset `position` of `seed`.
fn insert_at(seed: &str, position: usize, space: &str) -> String {
    let mut output = String::new();
    output.push_str(seed.get(..position).unwrap_or(""));
    output.push_str(space);
    output.push_str(seed.get(position..).unwrap_or(""));
    output
}
