//! Splitting, parsing, and rendering of skill frontmatter.
//!
//! A skill document is a YAML frontmatter block delimited by `---` lines
//! followed by a Markdown body. The helpers here port the reference
//! implementation one-to-one:
//!
//! - [`split_frontmatter`] splits on the full set of line boundaries that
//!   `str.splitlines` recognises, so CRLF and LF documents behave the same.
//! - [`parse_frontmatter`] returns an empty object for missing, invalid, or
//!   non-mapping YAML, like `yaml.safe_load` followed by a mapping check.
//! - [`skill_search_dirs_with`] keeps search order and de-duplicates entries
//!   without mutating process state.
//!
//! YAML handling differences from PyYAML's `safe_load` are deliberate:
//!
//! - Scalars follow the YAML 1.2 core schema, so `yes` and `on` stay text and
//!   timestamps stay text instead of becoming YAML 1.1 booleans and dates.
//! - Anchors, aliases, and merge keys (`<<`) are rejected before the YAML
//!   parser runs, preventing recursive expansion and ambiguous mappings.
//! - Duplicate keys are left to the YAML parser; a parser error makes the
//!   block invalid, otherwise the last value is kept.
//!
//! Conversion into JSON is bounded by a nesting depth and a node count, so a
//! hostile document cannot exhaust the stack or memory.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use serde_yaml_ng::{Mapping, Number, Value as YamlValue};

use crate::error::{Result, TextError};

/// Maximum nesting depth accepted when converting YAML into JSON.
const MAX_DEPTH: usize = 128;
/// Maximum number of JSON nodes produced from one frontmatter block.
const MAX_NODES: usize = 100_000;
/// Maximum directory depth visited when collecting `SKILL.md` files.
const MAX_DIRECTORY_DEPTH: usize = 64;
/// Maximum catalog entries collected from one search root.
const MAX_SKILL_FILES: usize = 10_000;
/// Name of the document that defines a skill directory.
const SKILL_FILE: &str = "SKILL.md";

/// Byte offsets of one logical line: content bounds plus the next line start.
#[derive(Clone, Copy)]
struct LineSpan {
    /// First byte of the line content.
    start: usize,
    /// One past the last byte of the line content, before the break.
    end: usize,
    /// First byte of the following line.
    next: usize,
}

/// Zero-allocation iterator over the lines of a string.
struct LineSpans<'a> {
    input: &'a str,
    cursor: usize,
}

impl Iterator for LineSpans<'_> {
    type Item = LineSpan;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.input.len() {
            return None;
        }
        let start = self.cursor;
        for (offset, character) in self.input[start..].char_indices() {
            if is_line_break(character) {
                let end = start + offset;
                let mut next = end + character.len_utf8();
                if character == '\r' && self.input[next..].starts_with('\n') {
                    // A CRLF pair is a single break.
                    next += 1;
                }
                self.cursor = next;
                return Some(LineSpan { start, end, next });
            }
        }
        let end = self.input.len();
        self.cursor = end;
        Some(LineSpan {
            start,
            end,
            next: end,
        })
    }
}

/// Returns an iterator over logical line spans in `input`.
fn line_spans(input: &str) -> LineSpans<'_> {
    LineSpans { input, cursor: 0 }
}

/// Splits text on the line boundaries that Python's `str.splitlines`
/// recognises: LF, CRLF, CR, VT, FF, FS, GS, RS, NEL, LINE SEPARATOR, and
/// PARAGRAPH SEPARATOR.
///
/// A trailing break does not produce an empty final line.
pub fn split_lines(input: &str) -> Vec<&str> {
    line_spans(input)
        .map(|span| &input[span.start..span.end])
        .collect()
}

/// Reports whether a character ends a line for `str.splitlines` purposes.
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

/// Normalizes every logical line break in `text` to `\n`.
fn normalize_lines(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    for (index, span) in line_spans(text).enumerate() {
        if index > 0 {
            normalized.push('\n');
        }
        normalized.push_str(&text[span.start..span.end]);
    }
    normalized
}

/// Splits a skill document into `(frontmatter, body)`.
///
/// Only a line that trims to exactly `---` can open the block, and only such a
/// line closes it. Leading blank lines before the opening fence are skipped,
/// so `---` rules inside the body never split the document. An unclosed block
/// is reported as empty frontmatter with the trimmed document as the body.
///
/// Fence detection scans line spans without allocating a line index first, so
/// oversized or unterminated documents cannot force allocations before a fence
/// is found.
pub fn split_frontmatter(raw: &str) -> (String, String) {
    let mut lines = line_spans(raw);
    let opener = loop {
        let Some(span) = lines.next() else {
            return (String::new(), raw.trim().to_owned());
        };
        let line = &raw[span.start..span.end];
        if line.trim().is_empty() {
            continue;
        }
        if line.trim() == "---" {
            break span;
        }
        return (String::new(), raw.trim().to_owned());
    };
    let frontmatter_start = opener.next;
    let mut closing = None;
    for span in &mut lines {
        if raw[span.start..span.end].trim() == "---" {
            closing = Some(span);
            break;
        }
    }
    let Some(closing) = closing else {
        return (String::new(), raw.trim().to_owned());
    };
    let frontmatter = normalize_lines(&raw[frontmatter_start..closing.start])
        .trim()
        .to_owned();
    let body = normalize_lines(&raw[closing.next..]).trim().to_owned();
    (frontmatter, body)
}

/// Maximum raw frontmatter byte length accepted before YAML parsing.
const MAX_FRONTMATTER_BYTES: usize = 256 * 1024;

/// Active block-scalar tracking for the pre-parse alias scanner.
struct BlockScalar {
    /// Indentation of the enclosing block collection, or `None` for a
    /// block scalar opened at the document root with no enclosing collection.
    header_indent: Option<usize>,
    /// Content indentation once discovered, or the explicit indicator value.
    content_indent: Option<usize>,
}

/// Parsed details of a valid YAML block-scalar header.
struct BlockScalarHeader {
    /// Explicit indentation digit (`1`..=`9`), when supplied.
    explicit_indent: Option<usize>,
}

/// Parses the remainder of a line after a `|` or `>` block-scalar marker.
///
/// A valid header consists of an optional chomping indicator (`+` or `-`) and
/// an optional explicit indentation digit (`1`..=`9`) in either order,
/// followed only by spaces/tabs and an optional `# comment`.
fn block_scalar_header(rest: &[u8]) -> Option<BlockScalarHeader> {
    let mut chomping = false;
    let mut explicit_indent = None;
    let mut index = 0;
    while let Some(&byte) = rest.get(index) {
        match byte {
            b'+' | b'-' if !chomping => {
                chomping = true;
                index += 1;
            }
            b'1'..=b'9' if explicit_indent.is_none() => {
                explicit_indent = Some(usize::from(byte - b'0'));
                index += 1;
            }
            _ => break,
        }
    }
    while matches!(rest.get(index), Some(b' ' | b'\t')) {
        index += 1;
    }
    match rest.get(index) {
        None | Some(b'#') => Some(BlockScalarHeader { explicit_indent }),
        Some(_) => None,
    }
}

/// Computes the effective indentation of a YAML node header line.
///
/// Compact nested collections indent the enclosed node past each leading
/// block indicator: `  - description: |` indents the mapping key at column 4,
/// not at the column of the `-` indicator (2), and `? key: |`, `: key: |`, or
/// `- ? key: |` indent the key past the explicit-key, value, and entry
/// indicators the same way. Each leading `-`, `?`, or `:` indicator followed
/// by spaces, a tab, or end of line advances the effective indentation to the
/// column where the following node begins.
///
/// Block-context mapping colons track the key column directly while scanning,
/// so this approximation is only consulted for colons inside multi-line flow
/// collections, where it bounds plain-scalar continuation lines.
fn effective_header_indent(line: &str) -> usize {
    let bytes = line.as_bytes();
    let mut index = bytes.iter().take_while(|&&byte| byte == b' ').count();
    while matches!(bytes.get(index), Some(b'-' | b'?' | b':')) {
        let next = index + 1;
        match bytes.get(next) {
            None => {
                index = next;
                break;
            }
            Some(b' ' | b'\t') => {
                let mut after = next;
                while matches!(bytes.get(after), Some(b' ' | b'\t')) {
                    after += 1;
                }
                index = after;
            }
            Some(_) => break,
        }
    }
    index
}

/// Reports whether `bytes` is a YAML document marker (`---` or `...`) at
/// column 0 followed by a space, a tab, or the end of the line.
fn is_document_marker(bytes: &[u8]) -> bool {
    let marker: &[u8] = match bytes.first() {
        Some(b'-') => b"---",
        Some(b'.') => b"...",
        _ => return false,
    };
    bytes.starts_with(marker) && matches!(bytes.get(3), None | Some(b' ' | b'\t'))
}

/// Returns the end of the YAML node tag token starting at `bytes[index]`.
///
/// A verbatim tag (`!<...>`) ends after its closing `>` or at the end of the
/// line when the angle bracket is never closed. A shorthand tag ends at the
/// first whitespace or flow indicator, since neither can appear inside a
/// shorthand tag.
fn tag_token_end(bytes: &[u8], index: usize) -> usize {
    if bytes.get(index + 1) == Some(&b'<') {
        let mut end = index + 2;
        while end < bytes.len() && bytes[end] != b'>' {
            end += 1;
        }
        return if end < bytes.len() {
            end + 1
        } else {
            bytes.len()
        };
    }
    let mut end = index;
    while end < bytes.len()
        && !matches!(bytes[end], b' ' | b'\t' | b',' | b'[' | b']' | b'{' | b'}')
    {
        end += 1;
    }
    end
}

/// Reports whether a line contains only spaces and tabs.
fn blank_line(bytes: &[u8]) -> bool {
    bytes.iter().all(|&byte| matches!(byte, b' ' | b'\t'))
}

/// Returns the number of leading spaces in a line.
fn line_indent(bytes: &[u8]) -> usize {
    bytes.iter().take_while(|&&byte| byte == b' ').count()
}

/// Reports whether a `:` followed by `next` is a YAML mapping delimiter.
fn is_mapping_colon(next: Option<&u8>) -> bool {
    matches!(
        next,
        None | Some(b' ' | b'\t' | b'\r' | b'\n' | b',' | b'[' | b']' | b'{' | b'}')
    )
}

/// Reports whether `bytes[index]` is a whitespace-delimited block sequence
/// indicator (`-`).
fn is_block_sequence_indicator(bytes: &[u8], index: usize) -> bool {
    let preceded_by_ws = index == 0 || matches!(bytes.get(index - 1), Some(b' ' | b'\t'));
    let followed_by_ws = matches!(bytes.get(index + 1), None | Some(b' ' | b'\t'));
    preceded_by_ws && followed_by_ws
}

/// Rejects an anchor or alias beginning at `bytes[index]`.
fn reject_anchor_or_alias(bytes: &[u8], index: usize) -> Result<()> {
    if let Some(&next) = bytes.get(index + 1)
        && !matches!(next, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}')
    {
        return Err(TextError::InvalidYaml(
            "YAML anchors and aliases are not allowed".to_owned(),
        ));
    }
    Ok(())
}

/// Rejects a YAML merge key (`<<:`) beginning at `bytes[index]`.
fn reject_merge_key(bytes: &[u8], index: usize) -> Result<()> {
    let mut j = index + 2;
    while matches!(bytes.get(j), Some(b' ' | b'\t')) {
        j += 1;
    }
    if bytes.get(j) == Some(&b':') {
        return Err(TextError::InvalidYaml(
            "YAML merge keys are not allowed".to_owned(),
        ));
    }
    Ok(())
}

/// Scalar context of the pre-parse alias scanner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarMode {
    /// Outside any scalar.
    None,
    /// Inside a plain scalar.
    Plain,
    /// Inside a single-quoted scalar.
    Single,
    /// Inside a double-quoted scalar.
    Double,
}

/// Lexical boundary immediately before the current byte of the alias scanner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Boundary {
    /// Start of line or immediately after whitespace (allows `#` comments and delimiters).
    Whitespace,
    /// Immediately after a structural delimiter such as `:`, `-`, `,`, `[`, `{`, `]`, `}` (not whitespace, so `#` is plain text).
    Delimiter,
    /// Immediately after ordinary scalar content.
    Content,
}

impl Boundary {
    /// Reports whether the boundary is whitespace or a line start.
    fn is_ws(self) -> bool {
        self == Self::Whitespace
    }

    /// Reports whether the boundary permits anchors, aliases, or merge keys.
    fn is_delim(self) -> bool {
        self != Self::Content
    }
}

/// Mutable state of the pre-parse alias scanner.
struct AliasScanner {
    /// Active scalar context.
    scalar: ScalarMode,
    /// Whether the next byte in a double-quoted scalar is escaped.
    escaped: bool,
    /// Lexical boundary immediately before the current byte.
    boundary: Boundary,
    /// Whether a quoted scalar may start at the current byte.
    can_start_quote: bool,
    /// Current flow collection nesting depth.
    flow_depth: usize,
    /// Mapping indentation of a plain scalar that may continue on the next
    /// line.
    plain_continuation: Option<usize>,
    /// Active block scalar, when one has been opened.
    block_scalar: Option<BlockScalar>,
    /// Indentation a block scalar inherits when its `|` or `>` header opens on
    /// a later line than the `:`, `-`, `?`, or tag that expects its value.
    pending_block_indent: Option<usize>,
    /// Indentation of the enclosing collection for a block scalar opened later
    /// on the current line: the mapping key column after a `:`, the explicit
    /// value indicator's own column when it leads the line, or the column of
    /// the last `-`/`?` block indicator.
    line_block_parent: Option<usize>,
    /// Whether a mapping colon or block indicator appeared on the current line.
    line_has_indicator: bool,
    /// Column of the first non-indicator node token on the current line, or
    /// `None` while only whitespace and leading block indicators (`- `, `? `,
    /// `: `) have been scanned.
    first_key_col: Option<usize>,
}

impl Default for AliasScanner {
    fn default() -> Self {
        Self {
            scalar: ScalarMode::None,
            escaped: false,
            boundary: Boundary::Whitespace,
            can_start_quote: true,
            flow_depth: 0,
            plain_continuation: None,
            block_scalar: None,
            pending_block_indent: None,
            line_block_parent: None,
            line_has_indicator: false,
            first_key_col: None,
        }
    }
}

impl AliasScanner {
    /// Scans every line of `input`, rejecting anchors, aliases, and merge keys.
    ///
    /// A document that ends inside an unterminated quoted scalar or flow
    /// collection fails closed, because the remainder it swallowed cannot be
    /// proven free of anchors and aliases.
    fn scan(&mut self, input: &str) -> Result<()> {
        for span in line_spans(input) {
            let line = &input[span.start..span.end];
            if self.skip_block_scalar_line(line) {
                continue;
            }
            self.scan_line(line)?;
        }
        if matches!(self.scalar, ScalarMode::Single | ScalarMode::Double) {
            return Err(TextError::InvalidYaml(
                "unterminated quoted scalar in frontmatter".to_owned(),
            ));
        }
        if self.flow_depth > 0 {
            return Err(TextError::InvalidYaml(
                "unterminated flow collection in frontmatter".to_owned(),
            ));
        }
        Ok(())
    }

    /// Reports whether `line` belongs to the active block scalar body.
    ///
    /// The first non-blank line after a block-scalar header determines the
    /// content indentation. For a block scalar nested in a collection at column
    /// `n`, that line must be indented past `n`; a document-root block scalar
    /// accepts any first non-blank line and can then only be closed by a YAML
    /// document marker (`---` or `...` at column 0). When a line is not part of
    /// the body, the block scalar ends and the line is scanned normally.
    fn skip_block_scalar_line(&mut self, line: &str) -> bool {
        let bytes = line.as_bytes();
        let keep = match self.block_scalar.as_mut() {
            None => return false,
            Some(_) if is_document_marker(bytes) => false,
            Some(_) if blank_line(bytes) => true,
            Some(active) => match active.content_indent {
                None => match active.header_indent {
                    None => {
                        active.content_indent = Some(line_indent(bytes));
                        true
                    }
                    Some(parent) if line_indent(bytes) > parent => {
                        active.content_indent = Some(line_indent(bytes));
                        true
                    }
                    Some(_) => false,
                },
                Some(min_indent) => line_indent(bytes) >= min_indent,
            },
        };
        if !keep {
            self.block_scalar = None;
        }
        self.boundary = Boundary::Whitespace;
        keep
    }

    /// Scans one logical line outside an active block scalar.
    fn scan_line(&mut self, line: &str) -> Result<()> {
        let bytes = line.as_bytes();
        if blank_line(bytes) {
            if self.scalar == ScalarMode::Double {
                self.escaped = false;
            } else if self.scalar == ScalarMode::None {
                self.boundary = Boundary::Whitespace;
            }
            return Ok(());
        }
        let indent = line_indent(bytes);
        let continuation_base = self.plain_continuation.filter(|&base| indent > base);
        if continuation_base.is_none() && self.scalar == ScalarMode::Plain {
            self.scalar = ScalarMode::None;
        }
        self.can_start_quote = continuation_base.is_none();
        let mut value_base_indent = continuation_base.unwrap_or(indent);
        self.plain_continuation = None;
        let header_indent = effective_header_indent(line);
        self.line_block_parent = self.pending_block_indent;
        self.line_has_indicator = false;
        self.first_key_col = None;
        let mut index = 0;
        while index < bytes.len() {
            if self.advance_quote(bytes, &mut index) {
                continue;
            }
            if self.advance_tag(bytes, &mut index)? {
                continue;
            }
            if self.handle_unquoted(bytes, index, header_indent, &mut value_base_indent)? {
                break;
            }
            index += 1;
        }
        if self.scalar == ScalarMode::Double {
            self.escaped = false;
        } else if self.scalar != ScalarMode::Single {
            self.boundary = Boundary::Whitespace;
        }
        if self.scalar == ScalarMode::Plain {
            self.plain_continuation = Some(value_base_indent);
        }
        self.pending_block_indent = if self.block_scalar.is_some()
            || matches!(
                self.scalar,
                ScalarMode::Plain | ScalarMode::Single | ScalarMode::Double
            )
            || self.flow_depth > 0
        {
            None
        } else {
            self.line_block_parent
        };
        Ok(())
    }

    /// Advances `index` while inside a quoted scalar.
    ///
    /// Returns `true` when the byte at `index` was handled inside a quote and
    /// the caller should continue scanning at the updated `index`.
    fn advance_quote(&mut self, bytes: &[u8], index: &mut usize) -> bool {
        let byte = bytes[*index];
        match self.scalar {
            ScalarMode::Single => {
                if byte == b'\'' {
                    if bytes.get(*index + 1) == Some(&b'\'') {
                        *index += 2;
                        return true;
                    }
                    self.scalar = ScalarMode::None;
                    self.boundary = Boundary::Content;
                    self.can_start_quote = false;
                }
                *index += 1;
                true
            }
            ScalarMode::Double => {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.scalar = ScalarMode::None;
                    self.boundary = Boundary::Content;
                    self.can_start_quote = false;
                }
                *index += 1;
                true
            }
            ScalarMode::None | ScalarMode::Plain => false,
        }
    }

    /// Consumes a YAML node tag starting at `bytes[*index]`.
    ///
    /// A tag is recognized only at value-start position, so `!` inside plain
    /// scalar text stays plain. The `!!merge` tag — in shorthand or verbatim
    /// `!<tag:yaml.org,2002:merge>` form — is rejected outright; any other tag
    /// is consumed so the node it marks — a quoted scalar, a flow collection,
    /// an anchor, or a block scalar header — still scans accurately.
    /// Returns `true` when a tag token was consumed.
    fn advance_tag(&mut self, bytes: &[u8], index: &mut usize) -> Result<bool> {
        if bytes[*index] != b'!' || !self.boundary.is_delim() || !self.can_start_quote {
            return Ok(false);
        }
        let end = tag_token_end(bytes, *index);
        let tag = &bytes[*index..end];
        if tag == b"!!merge".as_slice() || tag == b"!<tag:yaml.org,2002:merge>".as_slice() {
            return Err(TextError::InvalidYaml(
                "YAML merge tags are not allowed".to_owned(),
            ));
        }
        self.note_key_token(*index);
        *index = end;
        self.scalar = ScalarMode::None;
        self.can_start_quote = true;
        self.boundary = Boundary::Delimiter;
        Ok(true)
    }

    /// Updates flow nesting and scalar state for a flow indicator byte.
    ///
    /// Entering a flow collection deeper than [`MAX_DEPTH`] is rejected here,
    /// before the YAML parser recurses into the collection, so hostile
    /// nesting cannot exhaust the stack ahead of the depth accounting that
    /// runs after parsing. A flow collection that opens at the top level of
    /// the line records its column as the line's first key token, so
    /// `[key]: |` parents its block scalar at the collection's column.
    fn apply_flow_indicator(&mut self, byte: u8, index: usize) -> Result<()> {
        let structural = match byte {
            b'[' | b'{' => {
                let structural = self.can_start_quote || self.flow_depth > 0;
                if structural {
                    self.note_key_token(index);
                    self.flow_depth = self.flow_depth.saturating_add(1);
                    if self.flow_depth > MAX_DEPTH {
                        return Err(TextError::InvalidYaml(
                            "YAML frontmatter exceeds maximum nesting depth".to_owned(),
                        ));
                    }
                }
                structural
            }
            b']' | b'}' => {
                let structural = self.flow_depth > 0;
                if structural {
                    self.flow_depth = self.flow_depth.saturating_sub(1);
                }
                structural
            }
            _ => self.flow_depth > 0,
        };
        if structural {
            self.scalar = ScalarMode::None;
        } else {
            self.scalar = ScalarMode::Plain;
        }
        self.can_start_quote = structural;
        self.line_block_parent = None;
        self.boundary = Boundary::Delimiter;
        Ok(())
    }

    /// Updates mapping colon state at `bytes[index]`.
    ///
    /// In block context the enclosing column for a block scalar opened later
    /// on the line is the first key token's column, or the colon's own column
    /// when the colon itself is the leading explicit value indicator, so
    /// `: |` parents at column 0 while `: key: |` and `? key: |` parent at
    /// the key's column. Inside flow collections the line's effective header
    /// indentation keeps bounding plain-scalar continuation lines.
    fn handle_colon(
        &mut self,
        bytes: &[u8],
        index: usize,
        header_indent: usize,
        value_base_indent: &mut usize,
    ) {
        self.boundary = Boundary::Delimiter;
        let next = bytes.get(index + 1);
        let mapping =
            is_mapping_colon(next) || (self.flow_depth > 0 && matches!(next, Some(b'"' | b'\'')));
        if mapping {
            let parent = if self.flow_depth == 0 {
                self.first_key_col.unwrap_or(index)
            } else {
                header_indent
            };
            *value_base_indent = parent;
            self.line_block_parent = Some(parent);
            self.line_has_indicator = true;
        }
        self.scalar = if mapping {
            ScalarMode::None
        } else {
            ScalarMode::Plain
        };
        self.can_start_quote = mapping;
    }

    /// Updates block sequence indicator state at `bytes[index]`.
    ///
    /// A structural `-` records its own column: a block scalar opened later on
    /// this line belongs to the sequence starting at that column.
    fn handle_dash(&mut self, bytes: &[u8], index: usize) {
        if self.scalar == ScalarMode::Plain || !is_block_sequence_indicator(bytes, index) {
            self.scalar = ScalarMode::Plain;
            self.can_start_quote = false;
            self.line_block_parent = None;
        } else {
            self.line_block_parent = Some(index);
            self.line_has_indicator = true;
        }
        self.boundary = Boundary::Delimiter;
    }

    /// Updates explicit key indicator state at `bytes[index]`.
    ///
    /// A structural `?` records its own column: a block scalar opened later on
    /// this line belongs to the mapping starting at that column.
    fn handle_question(&mut self, bytes: &[u8], index: usize) {
        let structural = self.scalar != ScalarMode::Plain
            && matches!(bytes.get(index + 1), None | Some(b' ' | b'\t'));
        if structural {
            self.line_block_parent = Some(index);
            self.line_has_indicator = true;
        } else {
            self.scalar = ScalarMode::Plain;
            self.can_start_quote = false;
            self.line_block_parent = None;
        }
        self.boundary = Boundary::Content;
    }

    /// Opens a block scalar at `bytes[index]` when its header is valid.
    ///
    /// `parent` is the column of the enclosing block collection, or `None` for
    /// a document-root block scalar. An explicit indentation digit counts from
    /// that parent column, or from column zero at the document root.
    fn open_block_scalar(&mut self, bytes: &[u8], index: usize, parent: Option<usize>) -> bool {
        let Some(header) = block_scalar_header(&bytes[index + 1..]) else {
            return false;
        };
        self.scalar = ScalarMode::None;
        self.block_scalar = Some(BlockScalar {
            header_indent: parent,
            content_indent: header
                .explicit_indent
                .map(|digit| parent.map_or(digit, |base| base.saturating_add(digit))),
        });
        true
    }

    /// Records `index` as the column of the first node token on the line.
    ///
    /// A plain or quoted key, a tag, or a flow collection that opens the
    /// line all anchor later block-context mapping colons at their column.
    fn note_key_token(&mut self, index: usize) {
        if self.flow_depth == 0 && self.first_key_col.is_none() {
            self.first_key_col = Some(index);
        }
    }

    /// Starts or continues a plain scalar at `bytes[index]`.
    fn start_plain_scalar(&mut self, index: usize) {
        self.note_key_token(index);
        self.scalar = ScalarMode::Plain;
        self.boundary = Boundary::Content;
        self.can_start_quote = false;
        self.line_block_parent = None;
    }

    /// Processes one byte outside a quoted scalar.
    ///
    /// `value_base_indent` tracks the indentation of the enclosing mapping key
    /// so continuation lines of a plain scalar value cannot start quotes.
    ///
    /// Returns `true` when the rest of the line must be ignored, either after
    /// a comment starts or a block scalar opens.
    fn handle_unquoted(
        &mut self,
        bytes: &[u8],
        index: usize,
        header_indent: usize,
        value_base_indent: &mut usize,
    ) -> Result<bool> {
        let byte = bytes[index];
        match byte {
            b'#' if self.boundary.is_ws() => return Ok(true),
            b'\'' if self.can_start_quote => {
                self.note_key_token(index);
                self.scalar = ScalarMode::Single;
                self.boundary = Boundary::Content;
                self.can_start_quote = false;
                self.line_block_parent = None;
            }
            b'"' if self.can_start_quote => {
                self.note_key_token(index);
                self.scalar = ScalarMode::Double;
                self.boundary = Boundary::Content;
                self.can_start_quote = false;
                self.line_block_parent = None;
            }
            b'&' | b'*' if self.boundary.is_delim() => {
                reject_anchor_or_alias(bytes, index)?;
                self.start_plain_scalar(index);
            }
            b'<' if self.boundary.is_delim() && bytes.get(index + 1) == Some(&b'<') => {
                reject_merge_key(bytes, index)?;
                self.start_plain_scalar(index);
            }
            b'|' | b'>'
                if self.boundary.is_delim() && self.can_start_quote && self.flow_depth == 0 =>
            {
                let parent = if self.line_has_indicator {
                    self.line_block_parent
                } else {
                    self.pending_block_indent
                };
                if self.open_block_scalar(bytes, index, parent) {
                    return Ok(true);
                }
                self.start_plain_scalar(index);
            }
            b':' => self.handle_colon(bytes, index, header_indent, value_base_indent),
            b'-' => self.handle_dash(bytes, index),
            b'?' => self.handle_question(bytes, index),
            b'[' | b'{' | b']' | b'}' | b',' => self.apply_flow_indicator(byte, index)?,
            b' ' | b'\t' | b'\r' | b'\n' => {
                self.boundary = Boundary::Whitespace;
            }
            _ => self.start_plain_scalar(index),
        }
        Ok(false)
    }
}

/// Rejects YAML anchors, aliases, and merge keys before deserialization so
/// alias expansion cannot allocate unbounded memory prior to structural checks.
///
/// Comments follow YAML 1.2: `#` only starts a comment at the beginning of a
/// line or directly after whitespace, never directly after a delimiter such as
/// `:`, so `value#tag` keeps scanning as plain scalar text and cannot hide an
/// anchor in the remainder of the line.
///
/// YAML block scalars (`|` and `>`) are tracked so quote characters and
/// comments inside raw block content cannot desynchronize the quote state and
/// hide anchors or aliases in later lines. The enclosing collection's column —
/// the mapping key after a `:`, the explicit value indicator itself when it
/// leads the line, the last `-`/`?` block indicator, or the pending value
/// position on an earlier line — bounds the block body, and a document-root
/// block scalar only ends at a document marker.
///
/// Node tags (`!...`) are consumed at value-start position so the tagged node
/// still scans accurately; the `!!merge` tag and its verbatim form
/// `!<tag:yaml.org,2002:merge>` are rejected outright. A document that ends
/// inside an unterminated quoted scalar or flow collection is rejected,
/// because the swallowed remainder cannot be proven anchor-free.
fn reject_yaml_aliases_and_merges(input: &str) -> Result<()> {
    if input.len() > MAX_FRONTMATTER_BYTES {
        return Err(TextError::InvalidYaml(format!(
            "frontmatter exceeds maximum size of {MAX_FRONTMATTER_BYTES} bytes"
        )));
    }
    AliasScanner::default().scan(input)
}

/// Parses frontmatter YAML into a JSON object.
///
/// Rejects YAML anchors, aliases, and merge keys before deserialization to
/// bound memory usage.
///
/// # Errors
///
/// Returns [`TextError::NotAMapping`] when the document is empty or its root is
/// not a mapping, and [`TextError::InvalidYaml`] when the YAML does not parse,
/// exceeds structural limits, or uses anchors, aliases, or merge keys.
pub fn parse_frontmatter_strict(frontmatter: &str) -> Result<Value> {
    reject_yaml_aliases_and_merges(frontmatter)?;
    let parsed: YamlValue = serde_yaml_ng::from_str(frontmatter)
        .map_err(|error| TextError::InvalidYaml(error.to_string()))?;
    if !matches!(parsed, YamlValue::Mapping(_)) {
        return Err(TextError::NotAMapping);
    }
    let mut converter = Converter::default();
    converter.convert(&parsed, 0)
}

/// Parses frontmatter YAML, returning an empty object when it is missing,
/// invalid, or not a mapping.
pub fn parse_frontmatter(frontmatter: &str) -> Value {
    let empty = Value::Object(serde_json::Map::new());
    parse_frontmatter_strict(frontmatter).unwrap_or(empty)
}

/// Renders a frontmatter field the way the reference implementation formats
/// `str(value or "")`.
///
/// Missing fields, null, `false`, numeric zero, empty strings, and empty
/// containers render as an empty string. Numbers use their plain form and
/// containers use compact JSON text.
pub fn frontmatter_field_text(value: Option<&Value>) -> String {
    let Some(value) = value else {
        return String::new();
    };
    match value {
        Value::Null | Value::Bool(false) => String::new(),
        Value::Number(number) if number_is_zero(number) => String::new(),
        Value::String(text) if text.is_empty() => String::new(),
        Value::Array(items) if items.is_empty() => String::new(),
        Value::Object(entries) if entries.is_empty() => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Collapses every whitespace run to a single space and trims the ends.
pub fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Rebuilds a skill document from frontmatter text and an edited body.
///
/// The frontmatter is preserved verbatim (trimmed); only the body changes. An
/// empty frontmatter yields a body-only document.
pub fn reassemble_skill(frontmatter: &str, evolved_body: &str) -> String {
    let body = evolved_body.trim();
    if frontmatter.is_empty() {
        return format!("{body}\n");
    }
    format!("---\n{}\n---\n\n{body}\n", frontmatter.trim())
}

/// Directories searched for skills, in priority order.
///
/// The order is the repository's bundled `skills` directory, its
/// `optional-skills` directory, then `$HERMES_HOME/skills`, which defaults to
/// `~/.hermes/skills`. Duplicates are removed while preserving order.
pub fn skill_search_dirs(repo_path: Option<&Path>) -> Vec<PathBuf> {
    let hermes_home = std::env::var_os("HERMES_HOME").map(PathBuf::from);
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    skill_search_dirs_with(repo_path, hermes_home.as_deref(), home_dir.as_deref())
}

/// Environment-free form of [`skill_search_dirs`]: the installation home and
/// user home are passed in instead of read from the process environment.
///
/// `hermes_home` is used as given except for a leading `~`, which is expanded
/// with `home_dir`; an empty value falls back to `<home_dir>/.hermes`. When
/// both are absent only the repository directories are returned.
pub fn skill_search_dirs_with(
    repo_path: Option<&Path>,
    hermes_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut directories = Vec::new();
    if let Some(repo) = repo_path {
        directories.push(repo.join("skills"));
        directories.push(repo.join("optional-skills"));
    }
    let base = hermes_home
        .filter(|path| !path.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| home_dir.map(|home| home.join(".hermes")));
    if let Some(base) = base {
        directories.push(expand_tilde(&base, home_dir).join("skills"));
    }
    deduplicate(directories)
}

/// Directory names never entered while collecting `SKILL.md` files.
///
/// Archives, version-control state, and dependency or tool caches can hold
/// copies of a skill that must never answer a lookup or shadow an active
/// skill. The names are matched against the components of a path relative to
/// the search root, so an explicit path is unaffected.
pub const EXCLUDED_SKILL_DIRS: &[&str] = &[
    ".git",
    ".github",
    ".hub",
    ".archive",
    ".curator_backups",
    ".locks",
    ".hermes-dist",
    ".venv",
    "venv",
    "node_modules",
    "site-packages",
    "__pycache__",
    ".tox",
    ".nox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
];

/// Reports whether `name` is listed in [`EXCLUDED_SKILL_DIRS`].
pub fn is_excluded_skill_dir(name: &OsStr) -> bool {
    name.to_str()
        .is_some_and(|text| EXCLUDED_SKILL_DIRS.contains(&text))
}

/// Finds a skill's `SKILL.md` by path, directory name, or frontmatter name.
///
/// `repo_path` supplies the bundled search directories and `$HERMES_HOME` the
/// installed one. A leading `~` in `skill_name` is expanded using the user's
/// home directory. Discovery never enters the directories listed in
/// [`EXCLUDED_SKILL_DIRS`], while an explicit path is honored as given.
pub fn find_skill(skill_name: &str, repo_path: Option<&Path>) -> Option<PathBuf> {
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let candidate = expand_tilde(Path::new(skill_name), home_dir.as_deref());
    find_skill_in_path(&candidate, skill_name, &skill_search_dirs(repo_path))
}

/// Finds a skill inside an explicit list of search directories.
///
/// Behaves like [`find_skill`] but takes its search directories as an argument
/// and does not expand a leading `~` in `skill_name`.
pub fn find_skill_in(skill_name: &str, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    find_skill_in_path(Path::new(skill_name), skill_name, search_dirs)
}

/// A skill document loaded from disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillDocument {
    /// Path of the `SKILL.md` file that was read.
    pub path: PathBuf,
    /// Full file contents.
    pub raw: String,
    /// YAML text between the frontmatter fences; empty when absent.
    pub frontmatter: String,
    /// Markdown body following the frontmatter.
    pub body: String,
    /// `name` field from the frontmatter, or an empty string.
    pub name: String,
    /// `description` field from the frontmatter, whitespace-collapsed.
    pub description: String,
}

/// Maximum size in bytes of a skill document accepted by [`load_skill`].
const MAX_SKILL_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Reads a regular, non-symlink UTF-8 skill file within the byte cap.
fn read_regular_skill_bounded(path: &Path) -> Result<String> {
    let lstat_meta = std::fs::symlink_metadata(path)?;
    if !lstat_meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill path must be a regular non-symlink file",
        )
        .into());
    }
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(path)?;
    let fd_meta = file.metadata()?;
    if !fd_meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill path must be a regular non-symlink file",
        )
        .into());
    }
    #[cfg(unix)]
    {
        if (lstat_meta.dev(), lstat_meta.ino()) != (fd_meta.dev(), fd_meta.ino()) {
            return Err(
                io::Error::new(io::ErrorKind::InvalidInput, "file changed during open").into(),
            );
        }
    }
    if fd_meta.len() > MAX_SKILL_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill file exceeds maximum size",
        )
        .into());
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(MAX_SKILL_FILE_BYTES + 1);
    reader.read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_SKILL_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill file exceeds maximum size",
        )
        .into());
    }
    String::from_utf8(bytes)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error).into())
}

/// Trusted macOS operating-system symlinks: the literal prefix and the exact
/// Apple destinations accepted for it.
///
/// macOS exposes `/var`, `/tmp`, and `/etc` as root-owned symlinks into
/// `/private`, so every system temporary directory under `/var/folders` and
/// every `/tmp` path traverses one of them. This is a local mirror of the
/// canonical helper in `hermes-evolve-core`, kept for skill-specific path
/// resolution; both tables must stay identical.
#[cfg(any(target_os = "macos", test))]
const TRUSTED_MACOS_OS_SYMLINKS: [(&str, [&str; 2]); 3] = [
    ("/var", ["private/var", "/private/var"]),
    ("/tmp", ["private/tmp", "/private/tmp"]),
    ("/etc", ["private/etc", "/private/etc"]),
];

/// Reports whether `(path, target)` names a trusted macOS OS ancestor symlink.
///
/// Pure predicate over [`TRUSTED_MACOS_OS_SYMLINKS`]: it accepts only a
/// non-leaf `path` that is literally `/var`, `/tmp`, or `/etc` whose `target`
/// is the exact Apple destination recorded for that prefix. Leaf paths,
/// longer or shorter prefixes, and every other destination are rejected, so
/// the table is testable on any platform and fails closed everywhere.
#[cfg(any(target_os = "macos", test))]
fn is_trusted_macos_os_ancestor_target(path: &Path, target: &Path, is_leaf: bool) -> bool {
    if is_leaf {
        return false;
    }
    let (Some(path_text), Some(target_text)) =
        (path.as_os_str().to_str(), target.as_os_str().to_str())
    else {
        return false;
    };
    TRUSTED_MACOS_OS_SYMLINKS
        .iter()
        .any(|(prefix, destinations)| *prefix == path_text && destinations.contains(&target_text))
}

/// Reports whether `path` is a macOS operating-system symlink trusted as a
/// strict ancestor of a longer path.
///
/// The trust contract holds only when every condition is verified on disk:
/// `is_leaf` is false (the leaf target itself is never trusted), `path` is
/// literally `/var`, `/tmp`, or `/etc`, the link is owned by root (`uid` 0),
/// and `read_link` returns the exact Apple destination for that prefix.
/// Every other platform, owner, prefix, or destination fails closed, so
/// user-planted symlinks keep being refused.
#[cfg(target_os = "macos")]
fn is_trusted_os_symlink(path: &Path, is_leaf: bool) -> bool {
    if is_leaf {
        return false;
    }
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !metadata.file_type().is_symlink() {
        return false;
    }
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.uid() != 0 {
            return false;
        }
    }
    let Ok(target) = std::fs::read_link(path) else {
        return false;
    };
    is_trusted_macos_os_ancestor_target(path, &target, is_leaf)
}

/// Non-macOS targets have no trusted operating-system symlinks.
#[cfg(not(target_os = "macos"))]
fn is_trusted_os_symlink(_path: &Path, _is_leaf: bool) -> bool {
    false
}

/// Rejects a path that traverses a symbolic link in any ancestor component.
///
/// Every clean lexical prefix of the anchored path is inspected without
/// following its final component, so a symlinked directory in the middle of
/// the path cannot redirect a skill lookup to a tree outside the caller's
/// control. `.` and a trailing separator never reach the filesystem, a `..`
/// component pops the walked prefix and re-probes the physical prefix it
/// resolves through, and a trailing `..` re-checks the popped prefix as the
/// effective leaf, so `/var/`, `/var/.`, and `/var/folders/..` refuse the
/// root-owned link as a leaf. The root-owned macOS operating-system links
/// `/var`, `/tmp`, and `/etc` are the sole exception, and only while checked
/// as a strict prefix of a longer path; the final component itself is always
/// refused.
fn reject_symlink_components(path: &Path) -> io::Result<()> {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut accumulated = PathBuf::new();
    let mut components = anchored.components().peekable();
    while let Some(component) = components.next() {
        let is_leaf = components.peek().is_none();
        match component {
            Component::ParentDir => {
                refuse_discarded_traversal_symlink(&accumulated)?;
                if !accumulated.pop() && !accumulated.has_root() {
                    return Err(traversal_refusal());
                }
                refuse_traversal_symlink(&accumulated, false)?;
            }
            Component::CurDir => {}
            component => accumulated.push(component.as_os_str()),
        }
        if matches!(component, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        if matches!(component, Component::Normal(_))
            && matches!(components.peek(), Some(Component::ParentDir))
        {
            refuse_discarded_traversal_symlink(&accumulated)?;
        } else {
            refuse_traversal_symlink(&accumulated, is_leaf)?;
        }
    }
    Ok(())
}

/// Checks a component that `..` will discard without letting its absence hide
/// a symbolic link in the effective leaf exposed by the pop.
fn refuse_discarded_traversal_symlink(path: &Path) -> io::Result<()> {
    match refuse_traversal_symlink(path, false) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// Fail with [`io::ErrorKind::InvalidInput`] when `path` is an untrusted
/// symbolic link, propagating lookup failures for missing prefixes.
fn refuse_traversal_symlink(path: &Path, is_leaf: bool) -> io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() && !is_trusted_os_symlink(path, is_leaf) {
        return Err(traversal_refusal());
    }
    Ok(())
}

/// Build the error reported when a skill path traverses a symbolic link.
fn traversal_refusal() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "skill path must not traverse a symbolic link",
    )
}

/// Resolves `path` to a regular non-symlink `SKILL.md` file within the byte
/// cap.
///
/// Symbolic links are refused before examining the target — both in the final
/// component and in every ancestor directory — so neither a symlinked
/// directory nor a symlinked `SKILL.md` can redirect a skill load, and files
/// over [`MAX_SKILL_FILE_BYTES`] are refused before any read.
fn resolve_skill_file(path: &Path) -> io::Result<PathBuf> {
    reject_symlink_components(path)?;
    let metadata = std::fs::symlink_metadata(path)?;
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill path must not be a symbolic link",
        ));
    }
    if file_type.is_dir() {
        let entry = path.join(SKILL_FILE);
        let entry_metadata = std::fs::symlink_metadata(&entry)?;
        if !entry_metadata.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "skill directory must contain a regular non-symlink SKILL.md",
            ));
        }
        if entry_metadata.len() > MAX_SKILL_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "skill file exceeds maximum size",
            ));
        }
        return Ok(entry);
    }
    if !file_type.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill path must be a regular non-symlink SKILL.md file or directory",
        ));
    }
    if path.file_name() != Some(OsStr::new(SKILL_FILE)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill path must end in SKILL.md",
        ));
    }
    if metadata.len() > MAX_SKILL_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "skill file exceeds maximum size",
        ));
    }
    Ok(path.to_path_buf())
}

/// Reads a skill document from a `SKILL.md` path or its containing directory.
///
/// The path must resolve to a regular non-symlink `SKILL.md` file within
/// `MAX_SKILL_FILE_BYTES`.
///
/// # Errors
///
/// Returns [`TextError::Io`] when the file is not a bounded, regular,
/// non-symlink `SKILL.md` or cannot be read.
pub fn load_skill(skill_path: &Path) -> Result<SkillDocument> {
    let path = resolve_skill_file(skill_path)?;
    let raw = read_regular_skill_bounded(&path)?;
    let (frontmatter, body) = split_frontmatter(&raw);
    let meta = parse_frontmatter(&frontmatter);
    Ok(SkillDocument {
        path,
        name: frontmatter_field_text(meta.get("name")),
        description: collapse_whitespace(&frontmatter_field_text(meta.get("description"))),
        raw,
        frontmatter,
        body,
    })
}

/// Expands a leading `~` component using `home_dir`.
fn expand_tilde(path: &Path, home_dir: Option<&Path>) -> PathBuf {
    let mut components = path.components();
    let Some(first) = components.next() else {
        return path.to_path_buf();
    };
    match (first, home_dir) {
        (Component::Normal(name), Some(home)) if name == "~" => home.join(components.as_path()),
        _ => path.to_path_buf(),
    }
}

/// Removes duplicate directories, comparing resolved paths when they exist.
fn deduplicate(directories: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut unique = Vec::with_capacity(directories.len());
    for directory in directories {
        let key = if directory.exists() {
            directory
                .canonicalize()
                .unwrap_or_else(|_| directory.clone())
        } else {
            directory.clone()
        };
        if seen.insert(key) {
            unique.push(directory);
        }
    }
    unique
}

/// Reports whether `candidate` canonically resolves inside a search directory.
///
/// Parent-directory components are rejected outright so `..` traversal never
/// reaches an explicit-path lookup when search directories are in force.
fn candidate_within_search_dirs(candidate: &Path, search_dirs: &[PathBuf]) -> bool {
    if candidate
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return false;
    }
    let Ok(canonical_candidate) = candidate.canonicalize() else {
        return false;
    };
    search_dirs.iter().any(|directory| {
        directory
            .canonicalize()
            .is_ok_and(|canonical_dir| canonical_candidate.starts_with(&canonical_dir))
    })
}

/// Returns an explicit file or directory candidate without following symlinks
/// or accepting oversized skill files.
fn direct_skill_candidate(candidate: &Path) -> Option<PathBuf> {
    resolve_skill_file(candidate).ok()
}

/// Resolves a skill reference, then scans search directories in order.
fn find_skill_in_path(
    candidate: &Path,
    skill_name: &str,
    search_dirs: &[PathBuf],
) -> Option<PathBuf> {
    let direct_allowed =
        search_dirs.is_empty() || candidate_within_search_dirs(candidate, search_dirs);
    if direct_allowed && let Some(found) = direct_skill_candidate(candidate) {
        return Some(found);
    }
    let mut catalog = Vec::new();
    for directory in search_dirs {
        catalog.extend(skill_files(directory));
    }
    let by_directory = catalog.iter().find(|skill_md| {
        skill_md.parent().and_then(Path::file_name) == Some(OsStr::new(skill_name))
    });
    if let Some(skill_md) = by_directory {
        return Some(skill_md.clone());
    }
    catalog.into_iter().find(|skill_md| {
        read_regular_skill_bounded(skill_md).is_ok_and(|raw| {
            let (frontmatter, _) = split_frontmatter(&raw);
            frontmatter_field_text(parse_frontmatter(&frontmatter).get("name")) == skill_name
        })
    })
}

/// Collects `SKILL.md` files under `root`, sorted by path.
///
/// Candidates that traverse a symbolic link — including a symlinked search
/// root — or exceed [`MAX_SKILL_FILE_BYTES`] are refused, so they can neither
/// leak skills from outside the root nor enter the catalog oversized.
/// Subdirectories listed in [`EXCLUDED_SKILL_DIRS`] are never entered, so
/// archived and dependency copies stay out of the catalog.
fn skill_files(root: &Path) -> Vec<PathBuf> {
    let Ok(canonical_root) = root.canonicalize() else {
        return Vec::new();
    };
    let mut files = Vec::new();
    collect_skill_files(root, 0, &canonical_root, &mut files);
    files.retain(|skill_md| resolve_skill_file(skill_md).is_ok());
    files.sort();
    files
}

/// Walks a directory tree without following symbolic links.
///
/// Symbolic `SKILL.md` files and symbolic subdirectories are skipped
/// unconditionally in every root, and each collected file must canonicalize
/// inside `canonical_root` so no linked ancestor or mount escape can leak
/// candidates from outside it. Subdirectories listed in
/// [`EXCLUDED_SKILL_DIRS`] are never entered.
fn collect_skill_files(
    directory: &Path,
    depth: usize,
    canonical_root: &Path,
    files: &mut Vec<PathBuf>,
) {
    if depth > MAX_DIRECTORY_DEPTH || files.len() >= MAX_SKILL_FILES {
        return;
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut entries: Vec<std::fs::DirEntry> = entries.filter_map(std::result::Result::ok).collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in &entries {
        if files.len() >= MAX_SKILL_FILES {
            return;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_file() && entry.file_name().as_os_str() == OsStr::new(SKILL_FILE) {
            let path = entry.path();
            if let Ok(canonical) = path.canonicalize()
                && canonical.starts_with(canonical_root)
            {
                files.push(path);
            }
        } else if file_type.is_dir() {
            if is_excluded_skill_dir(&entry.file_name()) {
                continue;
            }
            collect_skill_files(&entry.path(), depth + 1, canonical_root, files);
        }
    }
}

/// Converts one YAML document into JSON while enforcing structural limits.
#[derive(Default)]
struct Converter {
    nodes: usize,
}

impl Converter {
    /// Converts `value`, tracking depth and the number of produced nodes.
    fn convert(&mut self, value: &YamlValue, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH {
            return Err(TextError::InvalidYaml(format!(
                "nesting exceeds {MAX_DEPTH} levels"
            )));
        }
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_NODES {
            return Err(TextError::InvalidYaml(format!(
                "document exceeds {MAX_NODES} values"
            )));
        }
        match value {
            YamlValue::Null => Ok(Value::Null),
            YamlValue::Bool(flag) => Ok(Value::Bool(*flag)),
            YamlValue::Number(number) => Ok(convert_number(number)),
            YamlValue::String(text) => Ok(Value::String(text.clone())),
            YamlValue::Sequence(items) => self.convert_sequence(items, depth),
            YamlValue::Mapping(entries) => self.convert_mapping(entries, depth),
            YamlValue::Tagged(tagged) => self.convert(&tagged.value, depth + 1),
        }
    }

    /// Converts a YAML sequence into a JSON array.
    fn convert_sequence(&mut self, items: &[YamlValue], depth: usize) -> Result<Value> {
        let mut values = Vec::with_capacity(items.len());
        for item in items {
            values.push(self.convert(item, depth + 1)?);
        }
        Ok(Value::Array(values))
    }

    /// Converts a YAML mapping into a JSON object, rejecting merge keys.
    fn convert_mapping(&mut self, entries: &Mapping, depth: usize) -> Result<Value> {
        let mut object = serde_json::Map::new();
        for (key, value) in entries {
            if is_merge_key(key) {
                return Err(TextError::InvalidYaml(
                    "YAML merge keys are forbidden".to_owned(),
                ));
            }
            if let Some(name) = key_to_string(key) {
                object.insert(name, self.convert(value, depth + 1)?);
            }
        }
        Ok(Value::Object(object))
    }
}

/// Converts a YAML number into a JSON number, falling back to null.
fn convert_number(number: &Number) -> Value {
    if let Some(value) = number.as_i64() {
        return Value::from(value);
    }
    if let Some(value) = number.as_u64() {
        return Value::from(value);
    }
    number
        .as_f64()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// Reports whether a key is the YAML merge key `<<`.
fn is_merge_key(key: &YamlValue) -> bool {
    match key {
        YamlValue::String(text) => text == "<<",
        YamlValue::Tagged(tagged) => is_merge_key(&tagged.value),
        _ => false,
    }
}

/// Renders a mapping key as text, dropping keys that cannot be represented.
fn key_to_string(key: &YamlValue) -> Option<String> {
    match key {
        YamlValue::String(text) => Some(text.clone()),
        YamlValue::Bool(flag) => Some(flag.to_string()),
        YamlValue::Number(number) => number_text(number),
        YamlValue::Null => Some("null".to_owned()),
        YamlValue::Tagged(tagged) => key_to_string(&tagged.value),
        YamlValue::Sequence(_) | YamlValue::Mapping(_) => None,
    }
}

/// Renders a YAML number as plain text.
fn number_text(number: &Number) -> Option<String> {
    if let Some(value) = number.as_i64() {
        return Some(format!("{value}"));
    }
    if let Some(value) = number.as_u64() {
        return Some(format!("{value}"));
    }
    number.as_f64().map(|value| format!("{value}"))
}

/// Reports whether a JSON number is exactly zero.
#[allow(clippy::float_cmp)]
fn number_is_zero(number: &serde_json::Number) -> bool {
    number.as_f64().is_some_and(|value| value == 0.0)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::path::Path;

    use super::{
        MAX_DEPTH, parse_frontmatter, parse_frontmatter_strict, reject_yaml_aliases_and_merges,
        split_lines,
    };
    use serde_json::json;

    #[test]
    fn skill_collection_stops_at_the_total_cap() {
        let temp = tempfile::tempdir().unwrap();
        let mut files = vec![temp.path().join("placeholder"); super::MAX_SKILL_FILES];
        super::collect_skill_files(temp.path(), 0, temp.path(), &mut files);
        assert_eq!(files.len(), super::MAX_SKILL_FILES);
    }

    #[test]
    fn trusted_macos_table_matches_the_shared_contract() {
        for (prefix, target) in [
            ("/var", "private/var"),
            ("/var", "/private/var"),
            ("/tmp", "private/tmp"),
            ("/tmp", "/private/tmp"),
            ("/etc", "private/etc"),
            ("/etc", "/private/etc"),
        ] {
            assert!(super::is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                false
            ));
        }
        for (prefix, target) in [
            ("/var", "private/var"),
            ("/tmp", "private/tmp"),
            ("/etc", "private/etc"),
        ] {
            assert!(!super::is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                true
            ));
        }
        for (prefix, target) in [
            ("/var", "/evil"),
            ("/var/foo", "private/var"),
            ("/tmp/evil", "private/tmp"),
            ("/var", "private/tmp"),
            ("/home", "private/var"),
            ("/var/", "private/var"),
        ] {
            assert!(!super::is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                false
            ));
        }
        for prefix in ["/var", "/tmp", "/etc"] {
            assert!(!super::is_trusted_os_symlink(Path::new(prefix), true));
        }
    }

    #[cfg(unix)]
    #[test]
    fn reject_symlink_components_refuses_trailing_separator_and_dot_leaves() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("actual")).unwrap();
        std::fs::write(temp.path().join("actual").join("SKILL.md"), "ok").unwrap();
        symlink("actual", temp.path().join("linked")).unwrap();

        let clean = super::reject_symlink_components(&temp.path().join("actual").join("SKILL.md"));
        assert!(clean.is_ok());
        for leaf in ["linked/", "linked/."] {
            let error = super::reject_symlink_components(&temp.path().join(leaf)).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{leaf}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn reject_symlink_components_refuses_terminal_dotdot_effective_leaf() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("actual")).unwrap();
        std::fs::create_dir(temp.path().join("actual").join("child")).unwrap();
        symlink("actual", temp.path().join("linked")).unwrap();
        symlink("actual", temp.path().join("parent_link")).unwrap();

        for tail in [
            "linked/child/..",
            "linked/missing/..",
            "parent_link/nonexistent/..",
        ] {
            let error = super::reject_symlink_components(&temp.path().join(tail)).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{tail}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn reject_symlink_components_refuses_discarded_symlink_before_dotdot() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("actual")).unwrap();
        symlink(".", temp.path().join("actual").join("child_link")).unwrap();

        let path = temp.path().join("actual").join("child_link").join("..");
        let error = super::reject_symlink_components(&path).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn reject_symlink_components_refuses_trusted_os_prefixes_as_effective_leaves() {
        for leaf in [
            "/var/",
            "/var/.",
            "/var/folders/..",
            "/tmp/foo/..",
            "/etc/foo/..",
        ] {
            let error = super::reject_symlink_components(Path::new(leaf)).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{leaf}");
        }
    }

    #[test]
    fn split_lines_matches_reference_boundaries() {
        assert_eq!(split_lines(""), Vec::<&str>::new());
        assert_eq!(split_lines("\n"), vec![""]);
        assert_eq!(split_lines("a\r\nb\rc\nd"), vec!["a", "b", "c", "d"]);
        assert_eq!(
            split_lines("a\u{0085}b\u{2028}c\u{2029}d\u{000B}e\u{000C}f"),
            vec!["a", "b", "c", "d", "e", "f"]
        );
        assert_eq!(split_lines("a\n\n"), vec!["a", ""]);
    }

    fn assert_anchor_rejected(input: &str) {
        let error = reject_yaml_aliases_and_merges(input).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid YAML: YAML anchors and aliases are not allowed"
        );
    }

    #[test]
    fn sequence_block_scalar_quote_cannot_hide_anchor() {
        assert_anchor_rejected("items:\n- |\n  \"\n- &a [1, 2]\n- *a");
        assert_anchor_rejected("items:\n- |\n  \"\"\n- &a [1, 2]\n- *a");
    }

    #[test]
    fn sequence_block_scalar_explicit_indent_cannot_hide_anchor() {
        assert_anchor_rejected("- |2\n  \"\n- &a [1, 2]\n- *a");
    }

    #[test]
    fn nested_sequence_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("- - |\n   \"\n  - &a [1, 2]\n  - *a");
    }

    #[test]
    fn block_scalar_header_on_next_line_cannot_hide_anchor() {
        assert_anchor_rejected("foo:\n  |\n  \"\nbar: &a [1, 2]\nbaz: *a");
    }

    #[test]
    fn tagged_block_scalar_header_scans_accurately() {
        assert_anchor_rejected("foo: !!str |\n  \"\nbar: &a [1, 2]\nbaz: *a");
        assert_anchor_rejected("- !!str |\n  \"\n- &a [1, 2]\n- *a");
        assert_anchor_rejected("foo: !!str &a");
        let parsed = parse_frontmatter_strict("foo: !!str \"a & b\"\nbar: 1\n").unwrap();
        assert_eq!(parsed["foo"], json!("a & b"));
        assert_eq!(parsed["bar"], json!(1));
    }

    #[test]
    fn explicit_key_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("? |\n  \"\n: &a [1, 2]");
    }

    #[test]
    fn explicit_key_compact_mapping_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("? key: |\n  &a x: 1\n  &b y: *a\n: 1");
    }

    #[test]
    fn indented_explicit_key_compact_mapping_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("  ? key: |1\n   &a x: 1\n   &b y: *a\n  : 1");
    }

    #[test]
    fn sequence_explicit_key_compact_mapping_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("- ? key: |\n    &a x: 1\n    &b y: *a\n  : 1");
    }

    #[test]
    fn value_indicator_compact_mapping_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected(": key: |\n  &a x: 1\n  &b y: *a");
    }

    #[test]
    fn bare_value_indicator_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("? key\n: |\n  \"\nbar: &a [1, 2]\nbaz: *a");
        assert_anchor_rejected(": |\n  \"\n- &a [1, 2]");
    }

    #[test]
    fn bare_value_indicator_block_scalar_keeps_literal_anchor_text() {
        let parsed = parse_frontmatter_strict("? description\n: |\n  literal & and *\n").unwrap();
        assert_eq!(parsed, json!({"description": "literal & and *\n"}));
    }

    #[test]
    fn compact_mapping_block_scalar_cannot_hide_anchor() {
        assert_anchor_rejected("  - a: |\n      \"\n  - b: &a [1, 2]");
    }

    #[test]
    fn merge_tag_is_rejected() {
        let error = reject_yaml_aliases_and_merges("foo: !!merge").unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid YAML: YAML merge tags are not allowed"
        );
        assert!(parse_frontmatter_strict("foo: !!merge").is_err());
        assert_eq!(
            parse_frontmatter_strict("foo: !!str merge\n").unwrap()["foo"],
            json!("merge")
        );
    }

    #[test]
    fn verbatim_merge_tag_is_rejected() {
        let input = "foo: !<tag:yaml.org,2002:merge>";
        let error = reject_yaml_aliases_and_merges(input).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid YAML: YAML merge tags are not allowed"
        );
        assert!(parse_frontmatter_strict(input).is_err());
    }

    #[test]
    fn sequence_block_scalar_body_keeps_literal_anchor_text() {
        let input = concat!(
            "items:\n",
            "- |\n",
            "  keeps & anchor, * alias, and <<: merge markers as text\n",
            "- plain\n"
        );
        let parsed = parse_frontmatter_strict(input).unwrap();
        assert_eq!(
            parsed["items"][0],
            json!("keeps & anchor, * alias, and <<: merge markers as text\n")
        );
        assert_eq!(parsed["items"][1], json!("plain"));
    }

    #[test]
    fn mapping_block_scalar_body_keeps_literal_anchor_text() {
        let input =
            "description: |\n  holds & anchors, * aliases, and <<: merge keys\nname: demo\n";
        let parsed = parse_frontmatter_strict(input).unwrap();
        assert_eq!(parsed["name"], json!("demo"));
        assert_eq!(
            parsed["description"].as_str().unwrap().trim(),
            "holds & anchors, * aliases, and <<: merge keys"
        );
    }

    #[test]
    fn explicit_indent_block_scalar_bounds_the_body() {
        let input = "text: |2\n  keeps & and * inside\nnext: 1\n";
        let parsed = parse_frontmatter_strict(input).unwrap();
        assert_eq!(
            parsed["text"].as_str().unwrap().trim(),
            "keeps & and * inside"
        );
        assert_eq!(parsed["next"], json!(1));
    }

    #[test]
    fn root_block_scalar_ends_at_document_marker() {
        let input = "|\ncontent & stays raw\n--- # next document\n&a [1, 2]\n";
        assert_anchor_rejected(input);
    }

    #[test]
    fn unterminated_quote_or_flow_fails_closed() {
        let quote = reject_yaml_aliases_and_merges("name: \"unclosed\nvalue: &a [1]").unwrap_err();
        assert_eq!(
            quote.to_string(),
            "invalid YAML: unterminated quoted scalar in frontmatter"
        );
        let flow = reject_yaml_aliases_and_merges("list: [1,\n2").unwrap_err();
        assert_eq!(
            flow.to_string(),
            "invalid YAML: unterminated flow collection in frontmatter"
        );
        let parsed = parse_frontmatter_strict("list: [1,\n  2]\ntext: \"a\n  b\"\n").unwrap();
        assert_eq!(parsed["list"], json!([1, 2]));
        assert_eq!(parsed["text"], json!("a b"));
    }

    #[test]
    fn deeply_nested_flow_collection_is_rejected_before_parsing() {
        let input = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        let error = reject_yaml_aliases_and_merges(&input).unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid YAML: YAML frontmatter exceeds maximum nesting depth"
        );
        assert!(parse_frontmatter_strict(&input).is_err());
        assert_eq!(parse_frontmatter(&input), json!({}));
    }
}
