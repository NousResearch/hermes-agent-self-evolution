//! Lexer for the restricted Python subset, including node-kind detection.

use num_bigint::BigInt;

use crate::{CodeError, Result};

/// Maximum nesting depth allowed by the lexer.
pub(crate) const MAX_NESTING: usize = 128;

/// Reserved words recognised by the lexer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Keyword {
    False,
    None,
    True,
    And,
    As,
    Assert,
    Async,
    Await,
    Break,
    Class,
    Continue,
    Def,
    Del,
    Elif,
    Else,
    Except,
    Finally,
    For,
    From,
    Global,
    If,
    Import,
    In,
    Is,
    Lambda,
    Nonlocal,
    Not,
    Or,
    Pass,
    Raise,
    Return,
    Try,
    While,
    With,
    Yield,
}

impl Keyword {
    /// Map an identifier spelling to its reserved word.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "False" => Self::False,
            "None" => Self::None,
            "True" => Self::True,
            "and" => Self::And,
            "as" => Self::As,
            "assert" => Self::Assert,
            "async" => Self::Async,
            "await" => Self::Await,
            "break" => Self::Break,
            "class" => Self::Class,
            "continue" => Self::Continue,
            "def" => Self::Def,
            "del" => Self::Del,
            "elif" => Self::Elif,
            "else" => Self::Else,
            "except" => Self::Except,
            "finally" => Self::Finally,
            "for" => Self::For,
            "from" => Self::From,
            "global" => Self::Global,
            "if" => Self::If,
            "import" => Self::Import,
            "in" => Self::In,
            "is" => Self::Is,
            "lambda" => Self::Lambda,
            "nonlocal" => Self::Nonlocal,
            "not" => Self::Not,
            "or" => Self::Or,
            "pass" => Self::Pass,
            "raise" => Self::Raise,
            "return" => Self::Return,
            "try" => Self::Try,
            "while" => Self::While,
            "with" => Self::With,
            "yield" => Self::Yield,
            _ => return None,
        })
    }
}

/// Decoded string literal value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StringLiteral {
    /// Decoded text for non-byte strings.
    pub text: String,
    /// Decoded bytes for byte strings.
    pub bytes: Option<Vec<u8>>,
    /// True for formatted string literals.
    pub is_fstring: bool,
}

/// Token kinds produced by the lexer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TokenKind {
    Name(String),
    Int(BigInt),
    Float(f64),
    Str(StringLiteral),
    Op(&'static str),
    Keyword(Keyword),
    Newline,
    Indent,
    Dedent,
    Eof,
}

/// A token with source byte offsets and a 1-based line number.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Token {
    pub kind: TokenKind,
    pub start: usize,
    pub end: usize,
    pub line: usize,
}

/// Fallback token returned when reading past the token stream.
pub(crate) const EOF_TOKEN: Token = Token {
    kind: TokenKind::Eof,
    start: 0,
    end: 0,
    line: 0,
};

#[derive(Clone, Copy, Debug, Default)]
struct StringFlags {
    raw: bool,
    bytes: bool,
    fstring: bool,
}

struct StringCollector {
    text: String,
    bytes: Option<Vec<u8>>,
}

impl StringCollector {
    fn new(is_bytes: bool) -> Self {
        Self {
            text: String::new(),
            bytes: is_bytes.then(Vec::new),
        }
    }

    fn push_char(&mut self, character: char) {
        if let Some(bytes) = &mut self.bytes {
            if let Ok(byte) = u8::try_from(u32::from(character)) {
                bytes.push(byte);
            } else {
                let mut buffer = [0_u8; 4];
                bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
            }
        } else {
            self.text.push(character);
        }
    }

    fn push_byte(&mut self, byte: u8) {
        if let Some(bytes) = &mut self.bytes {
            bytes.push(byte);
        } else {
            self.text.push(char::from(byte));
        }
    }

    fn push_codepoint(&mut self, value: u32) {
        match char::from_u32(value) {
            Some(character) => self.push_char(character),
            None => self.push_char('\u{fffd}'),
        }
    }
}

const OPERATORS: &[&str] = &[
    "**=", "//=", "<<=", ">>=", "...", "->", ":=", "==", "!=", "<=", ">=", "**", "//", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@=", "+", "-", "*", "/", "%", "@", "&", "|",
    "^", "~", "<", ">", "=", "(", ")", "[", "]", "{", "}", ",", ":", ".", ";",
];

/// Tokenize source text into a flat token stream with indentation markers.
pub(crate) fn tokenize(source: &str) -> Result<Vec<Token>> {
    let mut lexer = Lexer {
        source,
        index: 0,
        line: 1,
        tokens: Vec::new(),
        indent_stack: vec![0],
        brackets: 0,
    };
    lexer.run()?;
    Ok(lexer.tokens)
}

struct Lexer<'a> {
    source: &'a str,
    index: usize,
    line: usize,
    tokens: Vec<Token>,
    indent_stack: Vec<usize>,
    brackets: usize,
}

impl Lexer<'_> {
    fn run(&mut self) -> Result<()> {
        let mut at_line_start = true;
        while self.index < self.source.len() {
            if at_line_start && self.brackets == 0 {
                if !self.handle_line_start()? {
                    continue;
                }
                at_line_start = false;
            }
            let Some(character) = char_at(self.source, self.index) else {
                break;
            };
            if matches!(character, ' ' | '\t' | '\u{0c}') {
                self.index += character.len_utf8();
                continue;
            }
            if character == '#' {
                self.skip_comment();
                continue;
            }
            if character == '\\' {
                self.consume_line_continuation()?;
                continue;
            }
            if character == '\n' || character == '\r' {
                let start = self.index;
                let line = self.line;
                self.consume_physical_newline();
                if self.brackets == 0 {
                    self.tokens.push(Token {
                        kind: TokenKind::Newline,
                        start,
                        end: self.index,
                        line,
                    });
                    at_line_start = true;
                }
                continue;
            }
            self.scan_token(character)?;
        }
        while self.indent_stack.len() > 1 {
            self.indent_stack.pop();
            self.tokens.push(Token {
                kind: TokenKind::Dedent,
                start: self.source.len(),
                end: self.source.len(),
                line: self.line,
            });
        }
        self.tokens.push(Token {
            kind: TokenKind::Eof,
            start: self.source.len(),
            end: self.source.len(),
            line: self.line,
        });
        Ok(())
    }

    fn handle_line_start(&mut self) -> Result<bool> {
        let line_start = self.index;
        let mut column = 0_usize;
        loop {
            match char_at(self.source, self.index) {
                Some(' ') => {
                    column += 1;
                    self.index += 1;
                }
                Some('\t') => {
                    column = (column / 8 + 1) * 8;
                    self.index += 1;
                }
                Some('\u{0c}') => {
                    column = 0;
                    self.index += 1;
                }
                _ => break,
            }
        }
        let Some(character) = char_at(self.source, self.index) else {
            return Ok(false);
        };
        if character == '#' {
            self.skip_comment();
            if self.index < self.source.len() {
                self.consume_physical_newline();
            }
            return Ok(false);
        }
        if character == '\n' || character == '\r' {
            self.consume_physical_newline();
            return Ok(false);
        }
        let current = self.indent_stack.last().copied().unwrap_or(0);
        if column > current {
            self.indent_stack.push(column);
            if self.indent_stack.len() > MAX_NESTING {
                return Err(self.syntax("too many indentation levels"));
            }
            self.tokens.push(Token {
                kind: TokenKind::Indent,
                start: line_start,
                end: self.index,
                line: self.line,
            });
        } else if column < current {
            while let Some(&top) = self.indent_stack.last() {
                if column < top {
                    self.indent_stack.pop();
                    self.tokens.push(Token {
                        kind: TokenKind::Dedent,
                        start: line_start,
                        end: self.index,
                        line: self.line,
                    });
                } else {
                    break;
                }
            }
            if self.indent_stack.last().copied() != Some(column) {
                return Err(self.syntax("unindent does not match any outer indentation level"));
            }
        }
        Ok(true)
    }

    #[allow(clippy::cognitive_complexity)]
    fn scan_token(&mut self, character: char) -> Result<()> {
        if character == '\'' || character == '"' {
            return self.lex_string(0, character, StringFlags::default());
        }
        if let Some((prefix_len, quote, flags)) = detect_string_prefix(self.source, self.index) {
            return self.lex_string(prefix_len, quote, flags);
        }
        if character == '_' || character.is_alphabetic() {
            self.lex_identifier();
            return Ok(());
        }
        if character.is_ascii_digit()
            || (character == '.'
                && char_at(self.source, self.index + 1).is_some_and(|next| next.is_ascii_digit()))
        {
            return self.lex_number();
        }
        for operator in OPERATORS {
            if starts_at(self.source, self.index, operator) {
                let start = self.index;
                let line = self.line;
                self.index += operator.len();
                self.update_brackets(operator)?;
                self.tokens.push(Token {
                    kind: TokenKind::Op(operator),
                    start,
                    end: self.index,
                    line,
                });
                return Ok(());
            }
        }
        Err(self.syntax(&format!("invalid character {character:?}")))
    }

    fn update_brackets(&mut self, operator: &str) -> Result<()> {
        match operator {
            "(" | "[" | "{" => {
                self.brackets = self
                    .brackets
                    .checked_add(1)
                    .ok_or_else(|| self.syntax("too many nested brackets"))?;
                if self.brackets > MAX_NESTING {
                    return Err(self.syntax("too many nested brackets"));
                }
            }
            ")" | "]" | "}" => {
                if self.brackets == 0 {
                    return Err(self.syntax("unmatched closing bracket"));
                }
                self.brackets -= 1;
            }
            _ => {}
        }
        Ok(())
    }

    fn lex_identifier(&mut self) {
        let start = self.index;
        let line = self.line;
        while let Some(character) = char_at(self.source, self.index) {
            if character == '_' || character.is_alphanumeric() {
                self.index += character.len_utf8();
            } else {
                break;
            }
        }
        let text = &self.source[start..self.index];
        let kind = match Keyword::from_name(text) {
            Some(keyword) => TokenKind::Keyword(keyword),
            None => TokenKind::Name(text.to_owned()),
        };
        self.tokens.push(Token {
            kind,
            start,
            end: self.index,
            line,
        });
    }

    fn lex_number(&mut self) -> Result<()> {
        let start = self.index;
        let line = self.line;
        if starts_at(self.source, start, "0x")
            || starts_at(self.source, start, "0X")
            || starts_at(self.source, start, "0o")
            || starts_at(self.source, start, "0O")
            || starts_at(self.source, start, "0b")
            || starts_at(self.source, start, "0B")
        {
            return self.lex_radix_number(start, line);
        }
        let mut is_float = false;
        self.consume_digits();
        if starts_at(self.source, self.index, ".") {
            is_float = true;
            self.index += 1;
            self.consume_digits();
        }
        if let Some(exponent) = char_at(self.source, self.index)
            && (exponent == 'e' || exponent == 'E')
        {
            is_float = true;
            self.index += 1;
            if matches!(char_at(self.source, self.index), Some('+' | '-')) {
                self.index += 1;
            }
            let digits_start = self.index;
            self.consume_digits();
            if self.index == digits_start {
                return Err(self.syntax("invalid exponent"));
            }
        }
        let raw = &self.source[start..self.index];
        let mut cleaned: String = raw.chars().filter(|&character| character != '_').collect();
        if is_float {
            if cleaned.starts_with('.') {
                cleaned.insert(0, '0');
            }
            if cleaned.ends_with('.') {
                cleaned.push('0');
            }
        }
        if is_float {
            let value = cleaned
                .parse::<f64>()
                .map_err(|_| self.syntax("invalid float literal"))?;
            self.tokens.push(Token {
                kind: TokenKind::Float(value),
                start,
                end: self.index,
                line,
            });
        } else {
            let value = BigInt::parse_bytes(cleaned.as_bytes(), 10)
                .ok_or_else(|| self.syntax("invalid integer literal"))?;
            self.tokens.push(Token {
                kind: TokenKind::Int(value),
                start,
                end: self.index,
                line,
            });
        }
        Ok(())
    }

    fn lex_radix_number(&mut self, start: usize, line: usize) -> Result<()> {
        let prefix = &self.source[start..start + 2];
        let (radix, valid): (u32, fn(char) -> bool) = match prefix {
            "0x" | "0X" => (16, |character: char| character.is_ascii_hexdigit()),
            "0o" | "0O" => (8, |character: char| ('0'..='7').contains(&character)),
            _ => (2, |character: char| character == '0' || character == '1'),
        };
        self.index = start + 2;
        let digits_start = self.index;
        while let Some(character) = char_at(self.source, self.index) {
            if valid(character) || character == '_' {
                self.index += 1;
            } else {
                break;
            }
        }
        let raw = &self.source[digits_start..self.index];
        let cleaned: String = raw.chars().filter(|&character| character != '_').collect();
        if cleaned.is_empty() {
            return Err(self.syntax("invalid integer literal"));
        }
        let value = BigInt::parse_bytes(cleaned.as_bytes(), radix)
            .ok_or_else(|| self.syntax("invalid integer literal"))?;
        self.tokens.push(Token {
            kind: TokenKind::Int(value),
            start,
            end: self.index,
            line,
        });
        Ok(())
    }

    fn consume_digits(&mut self) {
        while let Some(character) = char_at(self.source, self.index) {
            if character.is_ascii_digit() || character == '_' {
                self.index += 1;
            } else {
                break;
            }
        }
    }

    fn lex_string(&mut self, prefix_len: usize, quote: char, flags: StringFlags) -> Result<()> {
        let start = self.index;
        let line = self.line;
        let quote_pos = start + prefix_len;
        let triple = starts_at(self.source, quote_pos, &format!("{quote}{quote}{quote}"));
        self.index = quote_pos + if triple { 3 } else { 1 };
        let mut collector = StringCollector::new(flags.bytes);
        self.scan_string_body(&mut collector, quote, triple, flags)?;
        let end = self.index;
        let literal = if flags.bytes {
            StringLiteral {
                text: String::new(),
                bytes: Some(collector.bytes.unwrap_or_default()),
                is_fstring: false,
            }
        } else {
            StringLiteral {
                text: collector.text,
                bytes: None,
                is_fstring: flags.fstring,
            }
        };
        self.tokens.push(Token {
            kind: TokenKind::Str(literal),
            start,
            end,
            line,
        });
        Ok(())
    }

    #[allow(clippy::cognitive_complexity)]
    fn scan_string_body(
        &mut self,
        collector: &mut StringCollector,
        quote: char,
        triple: bool,
        flags: StringFlags,
    ) -> Result<()> {
        let mut brace_depth = 0_usize;
        loop {
            let Some(character) = char_at(self.source, self.index) else {
                return Err(self.syntax("unterminated string literal"));
            };
            if brace_depth == 0 && character == quote {
                if triple {
                    if starts_at(self.source, self.index, &format!("{quote}{quote}{quote}")) {
                        self.index += 3;
                        return Ok(());
                    }
                } else {
                    self.index += 1;
                    return Ok(());
                }
            }
            if character == '\n' || character == '\r' {
                if !triple {
                    return Err(self.syntax("unterminated string literal"));
                }
                collector.push_char('\n');
                self.consume_physical_newline();
                continue;
            }
            if flags.fstring && brace_depth == 0 && character == '{' {
                if starts_at(self.source, self.index + 1, "{") {
                    self.index += 2;
                    collector.push_char('{');
                } else {
                    brace_depth = 1;
                    self.index += 1;
                    collector.push_char('{');
                }
                continue;
            }
            if flags.fstring && brace_depth == 0 && character == '}' {
                if starts_at(self.source, self.index + 1, "}") {
                    self.index += 2;
                    collector.push_char('}');
                } else {
                    self.index += 1;
                    collector.push_char('}');
                }
                continue;
            }
            if brace_depth > 0 {
                if character == '{' {
                    brace_depth = brace_depth
                        .checked_add(1)
                        .ok_or_else(|| self.syntax("too many nested braces"))?;
                    if brace_depth > MAX_NESTING {
                        return Err(self.syntax("too many nested braces"));
                    }
                    self.index += 1;
                    collector.push_char('{');
                    continue;
                }
                if character == '}' {
                    brace_depth -= 1;
                    self.index += 1;
                    collector.push_char('}');
                    continue;
                }
                if character == '\'' || character == '"' {
                    self.skip_inner_string(character)?;
                    continue;
                }
                if character == '\\' {
                    self.index += 1;
                    let Some(next) = char_at(self.source, self.index) else {
                        return Err(self.syntax("unterminated string literal"));
                    };
                    self.index += next.len_utf8();
                    continue;
                }
            }
            if character == '\\' {
                self.consume_escape(collector, flags)?;
                continue;
            }
            collector.push_char(character);
            self.index += character.len_utf8();
        }
    }

    fn skip_inner_string(&mut self, quote: char) -> Result<()> {
        let triple = starts_at(self.source, self.index, &format!("{quote}{quote}{quote}"));
        self.index += if triple { 3 } else { 1 };
        loop {
            let Some(character) = char_at(self.source, self.index) else {
                return Err(self.syntax("unterminated string literal"));
            };
            if character == quote {
                if triple {
                    if starts_at(self.source, self.index, &format!("{quote}{quote}{quote}")) {
                        self.index += 3;
                        return Ok(());
                    }
                } else {
                    self.index += 1;
                    return Ok(());
                }
            }
            if character == '\n' || character == '\r' {
                if !triple {
                    return Err(self.syntax("unterminated string literal"));
                }
                self.consume_physical_newline();
                continue;
            }
            if character == '\\' {
                self.index += 1;
                let Some(next) = char_at(self.source, self.index) else {
                    return Err(self.syntax("unterminated string literal"));
                };
                if next == '\n' || next == '\r' {
                    self.consume_physical_newline();
                } else {
                    self.index += next.len_utf8();
                }
                continue;
            }
            self.index += character.len_utf8();
        }
    }

    fn consume_escape(
        &mut self,
        collector: &mut StringCollector,
        flags: StringFlags,
    ) -> Result<()> {
        self.index += 1;
        let Some(next) = char_at(self.source, self.index) else {
            return Err(self.syntax("unterminated string literal"));
        };
        if flags.raw {
            collector.push_char('\\');
            if next == '\n' || next == '\r' {
                collector.push_char('\n');
                self.consume_physical_newline();
            } else {
                collector.push_char(next);
                self.index += next.len_utf8();
            }
            return Ok(());
        }
        if next == '\n' || next == '\r' {
            self.consume_physical_newline();
            return Ok(());
        }
        self.index += next.len_utf8();
        if flags.fstring {
            collector.push_char('\\');
            collector.push_char(next);
            return Ok(());
        }
        match next {
            '\\' => collector.push_char('\\'),
            '\'' => collector.push_char('\''),
            '"' => collector.push_char('"'),
            'a' => collector.push_byte(0x07),
            'b' => collector.push_byte(0x08),
            'f' => collector.push_byte(0x0c),
            'n' => collector.push_char('\n'),
            'r' => collector.push_char('\r'),
            't' => collector.push_char('\t'),
            'v' => collector.push_byte(0x0b),
            '0'..='7' => self.consume_octal(collector, next)?,
            'x' => {
                let value = self.take_hex(2)?;
                collector.push_byte(u8::try_from(value).unwrap_or(0));
            }
            'u' => {
                let value = self.take_hex(4)?;
                collector.push_codepoint(value);
            }
            'U' => {
                let value = self.take_hex(8)?;
                collector.push_codepoint(value);
            }
            'N' => {
                if starts_at(self.source, self.index, "{") {
                    while let Some(character) = char_at(self.source, self.index) {
                        self.index += character.len_utf8();
                        if character == '}' {
                            break;
                        }
                    }
                }
                collector.push_char('N');
            }
            other => {
                collector.push_char('\\');
                collector.push_char(other);
            }
        }
        Ok(())
    }

    fn consume_octal(&mut self, collector: &mut StringCollector, first: char) -> Result<()> {
        let mut digits = String::new();
        digits.push(first);
        for _ in 0..2 {
            let Some(character) = char_at(self.source, self.index) else {
                break;
            };
            if ('0'..='7').contains(&character) {
                digits.push(character);
                self.index += 1;
            } else {
                break;
            }
        }
        let value =
            u32::from_str_radix(&digits, 8).map_err(|_| self.syntax("invalid octal escape"))?;
        collector.push_codepoint(value);
        Ok(())
    }

    fn take_hex(&mut self, digits: usize) -> Result<u32> {
        let start = self.index;
        let mut count = 0_usize;
        while count < digits {
            let Some(character) = char_at(self.source, self.index) else {
                return Err(self.syntax("invalid hex escape"));
            };
            if !character.is_ascii_hexdigit() {
                return Err(self.syntax("invalid hex escape"));
            }
            self.index += 1;
            count += 1;
        }
        let text = &self.source[start..self.index];
        u32::from_str_radix(text, 16).map_err(|_| self.syntax("invalid hex escape"))
    }

    fn consume_line_continuation(&mut self) -> Result<()> {
        let next = self.index + 1;
        if starts_at(self.source, next, "\r\n") {
            self.index = next + 2;
            self.line += 1;
            Ok(())
        } else if starts_at(self.source, next, "\n") || starts_at(self.source, next, "\r") {
            self.index = next + 1;
            self.line += 1;
            Ok(())
        } else {
            Err(self.syntax("unexpected character after line continuation"))
        }
    }

    fn consume_physical_newline(&mut self) {
        if self.index >= self.source.len() {
            return;
        }
        if starts_at(self.source, self.index, "\r\n") {
            self.index += 2;
        } else {
            self.index += 1;
        }
        self.line += 1;
    }

    fn skip_comment(&mut self) {
        while let Some(character) = char_at(self.source, self.index) {
            if character == '\n' || character == '\r' {
                break;
            }
            self.index += character.len_utf8();
        }
    }

    fn syntax(&self, message: &str) -> CodeError {
        CodeError::Syntax(format!("{message} (line {})", self.line))
    }
}

fn char_at(source: &str, index: usize) -> Option<char> {
    source.get(index..).and_then(|rest| rest.chars().next())
}

fn starts_at(source: &str, index: usize, pattern: &str) -> bool {
    source
        .get(index..)
        .is_some_and(|rest| rest.starts_with(pattern))
}

fn string_flags(prefix: &[u8]) -> Option<StringFlags> {
    let lower: Vec<u8> = prefix.iter().map(u8::to_ascii_lowercase).collect();
    Some(match lower.as_slice() {
        [b'r'] => StringFlags {
            raw: true,
            ..StringFlags::default()
        },
        [b'u'] => StringFlags::default(),
        [b'b'] => StringFlags {
            bytes: true,
            ..StringFlags::default()
        },
        [b'f'] => StringFlags {
            fstring: true,
            ..StringFlags::default()
        },
        [b'r', b'b'] | [b'b', b'r'] => StringFlags {
            raw: true,
            bytes: true,
            fstring: false,
        },
        [b'r', b'f'] | [b'f', b'r'] => StringFlags {
            raw: true,
            bytes: false,
            fstring: true,
        },
        _ => return None,
    })
}

fn detect_string_prefix(source: &str, index: usize) -> Option<(usize, char, StringFlags)> {
    let bytes = source.as_bytes();
    if let (Some(&first), Some(&second)) = (bytes.get(index), bytes.get(index + 1))
        && (second == b'\'' || second == b'"')
        && string_flags(&[first]).is_some()
    {
        let flags = string_flags(&[first])?;
        return Some((1, char::from(second), flags));
    }
    if let (Some(&first), Some(&second), Some(&third)) =
        (bytes.get(index), bytes.get(index + 1), bytes.get(index + 2))
        && (third == b'\'' || third == b'"')
        && string_flags(&[first, second]).is_some()
    {
        let flags = string_flags(&[first, second])?;
        return Some((2, char::from(third), flags));
    }
    None
}
