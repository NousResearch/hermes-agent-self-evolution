//! Panic-free lexical scanning of Python source text.
//!
//! The scanner tracks byte spans with 1-based lines and character columns,
//! decodes string literals (including triple-quoted, raw, bytes, and f-string
//! forms together with their replacement-field expressions), records comments
//! and brackets, and derives indentation blocks for `def`, `async def`, and
//! `class` statements. Scanning is total: any input text produces a
//! deterministic token stream instead of failing.

/// Byte range within the scanned source text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Offset of the first byte.
    pub start: usize,
    /// Offset one past the last byte.
    pub end: usize,
}

impl Span {
    /// Return true when `other` lies fully inside this span.
    pub fn contains(&self, other: Span) -> bool {
        self.start <= other.start && other.end <= self.end
    }
}

/// A string literal with decoded contents and prefix flags.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrLiteral {
    /// Decoded literal text; escape sequences are resolved unless `raw`.
    ///
    /// For f-strings this is a best-effort rendering: literal chunks are
    /// decoded and brace escapes are collapsed, while replacement fields are
    /// embedded verbatim and also exposed as token lists in `fields`.
    pub value: String,
    /// The literal carries an `r` prefix.
    pub raw: bool,
    /// The literal carries an `f` prefix.
    pub f_string: bool,
    /// The literal carries a `b` prefix.
    pub bytes: bool,
    /// The literal is triple quoted.
    pub triple: bool,
    /// Replacement-field expression token lists of an f-string, in order.
    pub fields: Vec<Vec<Token>>,
}

/// Lexical kind of a scanned token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    /// End of a logical line outside brackets.
    Newline,
    /// Start of a deeper indentation level.
    Indent,
    /// Close of one indentation level.
    Dedent,
    /// Identifier or keyword text.
    Name(String),
    /// Numeric literal text.
    Number(String),
    /// String literal.
    Str(StrLiteral),
    /// Comment text without the leading `#` and the trailing line end.
    Comment(String),
    /// One of `(`, `)`, `[`, `]`, `{`, `}`.
    Bracket(char),
    /// Operator or punctuation text.
    Op(&'static str),
    /// Any other single character, including unusual input bytes.
    Other(char),
}

/// A token with its byte span and 1-based line and column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    /// Lexical kind.
    pub kind: TokenKind,
    /// Byte range in the scanned text.
    pub span: Span,
    /// 1-based line of the token start.
    pub line: usize,
    /// 1-based column in characters of the token start.
    pub column: usize,
}

/// The statement keyword that introduces a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// A `def` statement.
    Function,
    /// An `async def` statement.
    AsyncFunction,
    /// A `class` statement.
    Class,
}

/// A `def`, `async def`, or `class` block with header and body spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// Statement keyword that introduces the block.
    pub kind: BlockKind,
    /// Declared name of the function or class.
    pub name: String,
    /// Span of the declared name.
    pub name_span: Span,
    /// Span from the introducing keyword through the header colon.
    pub header: Span,
    /// Span of the block body, from its first token to its last.
    pub body: Span,
    /// 1-based line of the introducing keyword.
    pub line: usize,
    /// Indentation width of the header in characters.
    pub indent: usize,
}

/// Operators and punctuation, ordered longest first for longest-match scanning.
const OPERATORS: &[&str] = &[
    "...", "**=", "//=", ">>=", "<<=", "==", "!=", "<=", ">=", "->", ":=", "+=", "-=", "*=", "/=",
    "%=", "&=", "|=", "^=", "@=", "**", "//", "<<", ">>", "+", "-", "*", "/", "%", "@", "&", "|",
    "^", "~", "<", ">", "=", ",", ":", ";", ".", "!", "$", "?", "\\",
];

/// Return true when `word` is a Python keyword.
pub fn is_keyword(word: &str) -> bool {
    matches!(
        word,
        "False"
            | "None"
            | "True"
            | "and"
            | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
    )
}

/// Maximum nesting depth of f-string replacement fields scanned before
/// additional braces are treated as plain text.
pub const MAX_FSTRING_DEPTH: usize = 64;

/// Scan Python source text into a token stream.
///
/// Scanning never fails: unterminated strings extend to the end of input,
/// inconsistent indentation is normalized to the nearest enclosing level, and
/// stray characters become [`TokenKind::Other`] tokens. Newlines inside
/// brackets do not end logical lines, and indentation changes are reported as
/// [`TokenKind::Indent`] and [`TokenKind::Dedent`] tokens.
pub fn scan(source: &str) -> Vec<Token> {
    Scanner::new(source).run()
}

/// Locate `def`, `async def`, and `class` blocks, including nested ones.
///
/// Header spans reach from the introducing keyword through the first colon
/// at bracket depth zero of the header line; body spans reach from the first
/// body token to the last token before the block closes. One-line bodies are
/// supported. Results are deterministic and never fail.
pub fn scan_blocks(source: &str) -> Vec<Block> {
    blocks_from_tokens(&scan(source))
}

/// String prefix flags recognized before a quote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Prefix {
    raw: bool,
    bytes: bool,
    f_string: bool,
}

impl Prefix {
    /// Parse a scanned word as a string prefix, or return `None`.
    fn parse(word: &str) -> Option<Prefix> {
        let mut prefix = Prefix::default();
        let mut count = 0usize;
        for character in word.chars() {
            if count == 2 {
                return None;
            }
            match character {
                'r' | 'R' if !prefix.raw => prefix.raw = true,
                'b' | 'B' if !prefix.bytes && !prefix.f_string => prefix.bytes = true,
                'f' | 'F' if !prefix.f_string && !prefix.bytes => prefix.f_string = true,
                'u' | 'U' if count == 0 => {}
                _ => return None,
            }
            count += 1;
        }
        (count > 0).then_some(prefix)
    }
}

/// Position recorded before scanning a token.
#[derive(Clone, Copy)]
struct Mark {
    pos: usize,
    line: usize,
    column: usize,
}

/// Total scanner over Python source text.
struct Scanner<'a> {
    source: &'a str,
    pos: usize,
    line: usize,
    column: usize,
    at_line_start: bool,
    paren_depth: usize,
    saw_token: bool,
    indents: Vec<usize>,
    tokens: Vec<Token>,
}

impl<'a> Scanner<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            pos: 0,
            line: 1,
            column: 1,
            at_line_start: true,
            paren_depth: 0,
            saw_token: false,
            indents: vec![0],
            tokens: Vec::new(),
        }
    }

    fn peek(&self) -> Option<char> {
        self.source
            .get(self.pos..)
            .and_then(|rest| rest.chars().next())
    }

    fn second(&self) -> Option<char> {
        let mut chars = self.source.get(self.pos..)?.chars();
        chars.next();
        chars.next()
    }

    fn rest(&self) -> &str {
        self.source.get(self.pos..).unwrap_or("")
    }

    fn mark(&self) -> Mark {
        Mark {
            pos: self.pos,
            line: self.line,
            column: self.column,
        }
    }

    fn advance_char(&mut self) {
        if let Some(character) = self.peek() {
            if matches!(character, '\n' | '\r') {
                self.advance_line_end();
            } else {
                self.pos += character.len_utf8();
                self.column += 1;
            }
        }
    }

    /// Consume one line end, returning true for a two-character `\r\n`.
    fn advance_line_end(&mut self) -> bool {
        let mut paired = false;
        match self.peek() {
            Some('\r') => {
                self.pos += 1;
                if self.peek() == Some('\n') {
                    self.pos += 1;
                    paired = true;
                }
                self.next_line();
            }
            Some('\n') => {
                self.pos += 1;
                self.next_line();
            }
            _ => {}
        }
        paired
    }

    fn next_line(&mut self) {
        self.line += 1;
        self.column = 1;
    }

    fn emit(&mut self, kind: TokenKind, mark: Mark) {
        let logical = !matches!(
            kind,
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent | TokenKind::Comment(_)
        );
        if logical {
            self.saw_token = true;
        }
        self.tokens.push(Token {
            kind,
            span: Span {
                start: mark.pos,
                end: self.pos,
            },
            line: mark.line,
            column: mark.column,
        });
    }

    fn run(mut self) -> Vec<Token> {
        while let Some(character) = self.peek() {
            if self.at_line_start && self.paren_depth == 0 {
                self.handle_line_start();
                continue;
            }
            let mark = self.mark();
            match character {
                ' ' | '\t' | '\u{c}' => {
                    self.advance_char();
                }
                '\n' | '\r' => {
                    self.advance_line_end();
                    if self.paren_depth == 0 {
                        if self.saw_token {
                            self.emit(TokenKind::Newline, mark);
                            self.saw_token = false;
                        }
                        self.at_line_start = true;
                    }
                }
                '#' => {
                    self.scan_comment();
                }
                '\'' | '"' => {
                    let kind = self.scan_string(mark.pos, Prefix::default(), character, 0);
                    self.emit(kind, mark);
                }
                '\\' if matches!(self.second(), Some('\n' | '\r')) => {
                    self.advance_char();
                    self.advance_line_end();
                }
                '0'..='9' | '.' if self.starts_number(character) => {
                    let text = self.scan_number();
                    self.emit(TokenKind::Number(text), mark);
                }
                c if c.is_alphabetic() || c == '_' => {
                    self.scan_name_or_string(mark);
                }
                '(' | '[' | '{' => {
                    self.paren_depth += 1;
                    self.advance_char();
                    self.emit(TokenKind::Bracket(character), mark);
                }
                ')' | ']' | '}' => {
                    self.paren_depth = self.paren_depth.saturating_sub(1);
                    self.advance_char();
                    self.emit(TokenKind::Bracket(character), mark);
                }
                c if is_operator_start(c) => {
                    if let Some(operator) = self.scan_operator() {
                        self.emit(TokenKind::Op(operator), mark);
                    } else {
                        self.advance_char();
                        self.emit(TokenKind::Other(c), mark);
                    }
                }
                c => {
                    self.advance_char();
                    self.emit(TokenKind::Other(c), mark);
                }
            }
        }
        if self.saw_token {
            self.emit(TokenKind::Newline, self.mark());
        }
        while self.indents.len() > 1 {
            self.indents.pop();
            self.emit(TokenKind::Dedent, self.mark());
        }
        self.tokens
    }

    fn starts_number(&self, character: char) -> bool {
        character.is_ascii_digit()
            || (character == '.' && matches!(self.second(), Some(d) if d.is_ascii_digit()))
    }

    fn handle_line_start(&mut self) {
        let indent_start = self.pos;
        let mut width = 0usize;
        while let Some(character) = self.peek() {
            match character {
                ' ' => {
                    width += 1;
                    self.advance_char();
                }
                '\t' => {
                    width = (width / 8 + 1) * 8;
                    self.advance_char();
                }
                '\u{c}' => {
                    width = 0;
                    self.advance_char();
                }
                _ => break,
            }
        }
        match self.peek() {
            None => {}
            Some('\n' | '\r') => {
                self.advance_line_end();
            }
            Some('#') => {
                self.at_line_start = false;
                self.scan_comment();
            }
            Some(_) => {
                self.at_line_start = false;
                self.apply_indent(width, indent_start);
            }
        }
    }

    fn apply_indent(&mut self, width: usize, indent_start: usize) {
        let current = self.current_indent();
        if width > current {
            self.indents.push(width);
            self.emit(TokenKind::Indent, Mark::from(indent_start, self.line, 1));
        } else if width < current {
            while self.indents.len() > 1 && self.current_indent() > width {
                self.indents.pop();
                self.emit(TokenKind::Dedent, self.mark());
            }
            if self.current_indent() < width {
                self.indents.push(width);
                self.emit(TokenKind::Indent, Mark::from(indent_start, self.line, 1));
            }
        }
    }

    fn current_indent(&self) -> usize {
        *self.indents.last().unwrap_or(&0)
    }

    fn scan_comment(&mut self) {
        let mark = self.mark();
        self.advance_char();
        let text_start = self.pos;
        while let Some(character) = self.peek() {
            if matches!(character, '\n' | '\r') {
                break;
            }
            self.advance_char();
        }
        let text = self.source[text_start..self.pos].to_owned();
        self.emit(TokenKind::Comment(text), mark);
    }

    fn scan_word(&mut self) -> String {
        let mut word = String::new();
        while let Some(character) = self.peek() {
            if character.is_alphanumeric() || character == '_' {
                word.push(character);
                self.advance_char();
            } else {
                break;
            }
        }
        word
    }

    fn scan_number(&mut self) -> String {
        let mut text = String::new();
        if self.peek() == Some('.') {
            text.push('.');
            self.advance_char();
        }
        let mut radix_prefixed = false;
        if text.is_empty()
            && self.peek() == Some('0')
            && let Some(digit) = self.second()
            && matches!(digit, 'x' | 'X' | 'o' | 'O' | 'b' | 'B')
        {
            radix_prefixed = matches!(digit, 'x' | 'X');
            text.push('0');
            text.push(digit);
            self.advance_char();
            self.advance_char();
        }
        while let Some(character) = self.peek() {
            let take = match character {
                '0'..='9' | 'a'..='z' | 'A'..='Z' | '_' => true,
                '.' => matches!(self.second(), Some(d) if d.is_alphanumeric() || d == '_'),
                '+' | '-' => {
                    !radix_prefixed
                        && matches!(text.chars().last(), Some('e' | 'E'))
                        && matches!(self.second(), Some(d) if d.is_ascii_digit())
                }
                _ => false,
            };
            if !take {
                break;
            }
            text.push(character);
            self.advance_char();
        }
        text
    }

    fn scan_operator(&mut self) -> Option<&'static str> {
        let matched = OPERATORS
            .iter()
            .copied()
            .find(|operator| self.source[self.pos..].starts_with(operator));
        if let Some(operator) = matched {
            for _ in 0..operator.len() {
                self.advance_char();
            }
        }
        matched
    }

    fn scan_name_or_string(&mut self, mark: Mark) {
        let word = self.scan_word();
        if let Some(prefix) = Prefix::parse(&word)
            && let Some(quote) = self.peek()
            && matches!(quote, '\'' | '"')
        {
            let kind = self.scan_string(mark.pos, prefix, quote, 0);
            self.emit(kind, mark);
            return;
        }
        self.emit(TokenKind::Name(word), mark);
    }

    fn scan_string(
        &mut self,
        _start: usize,
        prefix: Prefix,
        quote: char,
        nesting: usize,
    ) -> TokenKind {
        let opener = if quote == '\'' { "'''" } else { "\"\"\"" };
        let triple = self.rest().starts_with(opener);
        let quote_count = if triple { 3 } else { 1 };
        for _ in 0..quote_count {
            self.advance_char();
        }
        let mut literal = StrLiteral {
            value: String::new(),
            raw: prefix.raw,
            f_string: prefix.f_string,
            bytes: prefix.bytes,
            triple,
            fields: Vec::new(),
        };
        let mut escaped = false;
        while let Some(character) = self.peek() {
            if escaped {
                escaped = false;
                if prefix.raw {
                    literal.value.push(character);
                    self.advance_char();
                } else {
                    self.decode_escape(character, prefix.bytes, &mut literal.value);
                }
                continue;
            }
            if character == '\\' {
                escaped = true;
                if prefix.raw {
                    literal.value.push('\\');
                }
                self.advance_char();
                continue;
            }
            if character == quote {
                if triple && !self.rest().starts_with(opener) {
                    literal.value.push(character);
                    self.advance_char();
                    continue;
                }
                for _ in 0..quote_count {
                    self.advance_char();
                }
                break;
            }
            if prefix.f_string && character == '{' && self.second() == Some('{') {
                literal.value.push('{');
                self.advance_char();
                self.advance_char();
                continue;
            }
            if prefix.f_string && character == '{' {
                if nesting >= MAX_FSTRING_DEPTH {
                    literal.value.push('{');
                    self.advance_char();
                    continue;
                }
                let field_start = self.pos;
                self.advance_char();
                self.scan_replacement_field(&mut literal, nesting + 1);
                literal
                    .value
                    .push_str(self.source.get(field_start..self.pos).unwrap_or(""));
                continue;
            }
            if prefix.f_string && character == '}' && self.second() == Some('}') {
                literal.value.push('}');
                self.advance_char();
                self.advance_char();
                continue;
            }
            if matches!(character, '\n' | '\r') {
                let paired = self.advance_line_end();
                literal.value.push(character);
                if character == '\r' && paired {
                    literal.value.push('\n');
                }
                continue;
            }
            literal.value.push(character);
            self.advance_char();
        }
        TokenKind::Str(literal)
    }

    /// Decode the escape sequence whose introducing character is next.
    fn decode_escape(&mut self, character: char, bytes: bool, out: &mut String) {
        match character {
            '\n' => {
                self.advance_char();
            }
            '\r' => {
                self.advance_line_end();
            }
            '\\' => {
                out.push('\\');
                self.advance_char();
            }
            '\'' => {
                out.push('\'');
                self.advance_char();
            }
            '"' => {
                out.push('"');
                self.advance_char();
            }
            'a' => {
                out.push('\u{7}');
                self.advance_char();
            }
            'b' => {
                out.push('\u{8}');
                self.advance_char();
            }
            'f' => {
                out.push('\u{c}');
                self.advance_char();
            }
            'n' => {
                out.push('\n');
                self.advance_char();
            }
            'r' => {
                out.push('\r');
                self.advance_char();
            }
            't' => {
                out.push('\t');
                self.advance_char();
            }
            'v' => {
                out.push('\u{b}');
                self.advance_char();
            }
            'N' if !bytes => self.decode_named_escape(out),
            '0'..='7' => {
                let mut code = u32::from(character) - u32::from('0');
                self.advance_char();
                for _ in 0..2 {
                    let Some(digit @ '0'..='7') = self.peek() else {
                        break;
                    };
                    code = code * 8 + (u32::from(digit) - u32::from('0'));
                    self.advance_char();
                }
                push_code_point(code, out);
            }
            'x' | 'u' | 'U' => {
                let digits = match character {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                self.advance_char();
                let mut code = 0u32;
                let mut count = 0usize;
                while count < digits {
                    match self.peek().and_then(|hex| hex.to_digit(16)) {
                        Some(value) => {
                            code = code.wrapping_mul(16).wrapping_add(value);
                            self.advance_char();
                            count += 1;
                        }
                        None => break,
                    }
                }
                if count == digits {
                    push_code_point(code, out);
                } else {
                    out.push('\\');
                    out.push(character);
                }
            }
            _ => {
                out.push('\\');
                out.push(character);
                self.advance_char();
            }
        }
    }

    /// Decode a `\N{...}` escape, preserving the literal text when malformed.
    fn decode_named_escape(&mut self, out: &mut String) {
        self.advance_char();
        if self.peek() != Some('{') {
            out.push_str("\\N");
            return;
        }
        let closing = self
            .rest()
            .char_indices()
            .skip(1)
            .find(|&(_, character)| matches!(character, '}' | '\n' | '\r' | '\'' | '"' | '{'));
        let Some((name_end, terminator)) = closing else {
            let literal = self.rest().to_owned();
            out.push_str("\\N");
            out.push_str(&literal);
            for _ in literal.chars() {
                self.advance_char();
            }
            return;
        };
        let (decoded, literal) = {
            let tail = self.rest();
            let literal = if terminator == '}' {
                tail.get(..=name_end).unwrap_or("")
            } else {
                tail.get(..name_end).unwrap_or("")
            };
            let decoded = if terminator == '}' {
                let name = tail.get(1..name_end).unwrap_or("");
                unicode_names2::character(&name.trim().to_ascii_uppercase())
            } else {
                None
            };
            (decoded, literal.to_owned())
        };
        if let Some(character) = decoded {
            out.push(character);
        } else {
            out.push_str("\\N");
            out.push_str(&literal);
        }
        for _ in literal.chars() {
            self.advance_char();
        }
    }

    /// Scan a replacement field of an f-string; the `{` is already consumed.
    fn scan_replacement_field(&mut self, literal: &mut StrLiteral, nesting: usize) {
        let mut field: Vec<Token> = Vec::new();
        let mut bracket_depth = 0usize;
        loop {
            while matches!(self.peek(), Some(' ' | '\t' | '\u{c}' | '\n' | '\r')) {
                self.advance_char();
            }
            let Some(character) = self.peek() else { break };
            if bracket_depth == 0 {
                match character {
                    '}' => {
                        self.advance_char();
                        break;
                    }
                    '!' if self.second() != Some('=') => {
                        self.advance_char();
                        if matches!(self.peek(), Some('a'..='z' | 'A'..='Z')) {
                            self.advance_char();
                        }
                        continue;
                    }
                    ':' => {
                        self.advance_char();
                        push_field(literal, &mut field);
                        self.scan_format_spec(literal, nesting);
                        return;
                    }
                    '=' if self.second() != Some('=') => {
                        self.advance_char();
                        push_field(literal, &mut field);
                        self.skip_field_tail(literal, nesting);
                        return;
                    }
                    _ => {}
                }
            }
            self.scan_inner_token(&mut field, &mut bracket_depth, nesting);
        }
        push_field(literal, &mut field);
    }

    /// Consume the display suffix of a self-documenting field.
    fn skip_field_tail(&mut self, literal: &mut StrLiteral, nesting: usize) {
        while let Some(character) = self.peek() {
            match character {
                ':' => {
                    self.advance_char();
                    self.scan_format_spec(literal, nesting);
                    return;
                }
                '}' => {
                    self.advance_char();
                    return;
                }
                '\n' | '\r' => {
                    self.advance_line_end();
                }
                _ => {
                    self.advance_char();
                }
            }
        }
    }

    /// Consume a format specification, descending into nested fields.
    fn scan_format_spec(&mut self, literal: &mut StrLiteral, nesting: usize) {
        while let Some(character) = self.peek() {
            match character {
                '}' => {
                    self.advance_char();
                    return;
                }
                '{' if self.second() == Some('{') => {
                    self.advance_char();
                    self.advance_char();
                }
                '{' if nesting >= MAX_FSTRING_DEPTH => {
                    self.advance_char();
                }
                '{' => {
                    self.advance_char();
                    self.scan_replacement_field(literal, nesting + 1);
                }
                '\n' | '\r' => {
                    self.advance_line_end();
                }
                _ => {
                    self.advance_char();
                }
            }
        }
    }

    /// Lex one token inside a replacement field expression.
    fn scan_inner_token(
        &mut self,
        out: &mut Vec<Token>,
        bracket_depth: &mut usize,
        nesting: usize,
    ) {
        let Some(character) = self.peek() else {
            return;
        };
        let mark = self.mark();
        let kind = match character {
            '\'' | '"' => self.scan_string(mark.pos, Prefix::default(), character, nesting),
            '(' | '[' | '{' => {
                *bracket_depth += 1;
                self.advance_char();
                TokenKind::Bracket(character)
            }
            ')' | ']' | '}' => {
                *bracket_depth = (*bracket_depth).saturating_sub(1);
                self.advance_char();
                TokenKind::Bracket(character)
            }
            '0'..='9' | '.' if self.starts_number(character) => {
                TokenKind::Number(self.scan_number())
            }
            c if c.is_alphabetic() || c == '_' => {
                let word = self.scan_word();
                if let Some(prefix) = Prefix::parse(&word)
                    && let Some(quote) = self.peek()
                    && matches!(quote, '\'' | '"')
                {
                    self.scan_string(mark.pos, prefix, quote, nesting)
                } else {
                    TokenKind::Name(word)
                }
            }
            c if is_operator_start(c) => {
                if let Some(operator) = self.scan_operator() {
                    TokenKind::Op(operator)
                } else {
                    self.advance_char();
                    TokenKind::Other(c)
                }
            }
            c => {
                self.advance_char();
                TokenKind::Other(c)
            }
        };
        out.push(Token {
            kind,
            span: Span {
                start: mark.pos,
                end: self.pos,
            },
            line: mark.line,
            column: mark.column,
        });
    }
}

/// Push a code point, substituting the replacement character when invalid.
fn push_code_point(code: u32, out: &mut String) {
    match char::from_u32(code) {
        Some(character) => out.push(character),
        None => out.push('\u{fffd}'),
    }
}

/// Append a completed field expression to `fields`, preserving document order.
fn push_field(literal: &mut StrLiteral, field: &mut Vec<Token>) {
    if !field.is_empty() {
        literal.fields.push(std::mem::take(field));
    }
}

impl Mark {
    fn from(pos: usize, line: usize, column: usize) -> Self {
        Self { pos, line, column }
    }
}

fn is_operator_start(character: char) -> bool {
    OPERATORS
        .iter()
        .any(|operator| operator.starts_with(character))
}

fn is_name_at(tokens: &[Token], index: usize, word: &str) -> bool {
    matches!(
        tokens.get(index).map(|token| &token.kind),
        Some(TokenKind::Name(name)) if name == word
    )
}

fn block_header(tokens: &[Token], index: usize) -> Option<(BlockKind, usize)> {
    let TokenKind::Name(word) = &tokens[index].kind else {
        return None;
    };
    let name_index = index + 1;
    match word.as_str() {
        "def"
            if matches!(
                tokens.get(name_index).map(|t| &t.kind),
                Some(TokenKind::Name(_))
            ) =>
        {
            Some((BlockKind::Function, name_index))
        }
        "class"
            if matches!(
                tokens.get(name_index).map(|t| &t.kind),
                Some(TokenKind::Name(_))
            ) =>
        {
            Some((BlockKind::Class, name_index))
        }
        "async" if is_name_at(tokens, name_index, "def") => {
            let async_name_index = index + 2;
            if matches!(
                tokens.get(async_name_index).map(|t| &t.kind),
                Some(TokenKind::Name(_))
            ) {
                Some((BlockKind::AsyncFunction, async_name_index))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(crate) fn bracket_delta(bracket: char) -> i64 {
    match bracket {
        '(' | '[' | '{' => 1,
        _ => -1,
    }
}

fn blocks_from_tokens(tokens: &[Token]) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut level = 0usize;
    let mut index = 0usize;
    while index < tokens.len() {
        match &tokens[index].kind {
            TokenKind::Indent => {
                level += 1;
                index += 1;
                continue;
            }
            TokenKind::Dedent => {
                level = level.saturating_sub(1);
                index += 1;
                continue;
            }
            _ => {}
        }
        if let Some((kind, name_index)) = block_header(tokens, index) {
            if let Some(block) = build_block(tokens, index, name_index, kind, level) {
                blocks.push(block);
            }
            index = name_index + 1;
            continue;
        }
        index += 1;
    }
    blocks
}

fn build_block(
    tokens: &[Token],
    keyword_index: usize,
    name_index: usize,
    kind: BlockKind,
    level: usize,
) -> Option<Block> {
    let TokenKind::Name(name) = &tokens[name_index].kind else {
        return None;
    };
    let mut depth = 0i64;
    let mut colon_index = None;
    let mut scan = name_index + 1;
    while scan < tokens.len() {
        match &tokens[scan].kind {
            TokenKind::Newline => break,
            TokenKind::Bracket(bracket) => {
                depth += bracket_delta(*bracket);
                if depth < 0 {
                    depth = 0;
                }
            }
            TokenKind::Op(":") if depth == 0 => {
                colon_index = Some(scan);
                break;
            }
            _ => {}
        }
        scan += 1;
    }
    let boundary = colon_index.unwrap_or(scan.saturating_sub(1));
    let header_end = tokens[boundary].span.end;
    let (first_body, indented) = find_body_start(tokens, boundary);
    let body = match first_body {
        Some(first) => block_body_span(tokens, first, level, indented),
        None => Span {
            start: header_end,
            end: header_end,
        },
    };
    let keyword_token = &tokens[keyword_index];
    Some(Block {
        kind,
        name: name.clone(),
        name_span: tokens[name_index].span,
        header: Span {
            start: keyword_token.span.start,
            end: header_end,
        },
        body,
        line: keyword_token.line,
        indent: keyword_token.column.saturating_sub(1),
    })
}

/// Find the first body token after a block header boundary.
fn find_body_start(tokens: &[Token], boundary: usize) -> (Option<usize>, bool) {
    let mut scan = boundary + 1;
    while scan < tokens.len() {
        match &tokens[scan].kind {
            TokenKind::Comment(_) => {
                scan += 1;
            }
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent => break,
            _ => return (Some(scan), false),
        }
    }
    let mut scan = boundary + 1;
    while scan < tokens.len()
        && matches!(
            &tokens[scan].kind,
            TokenKind::Comment(_) | TokenKind::Newline
        )
    {
        scan += 1;
    }
    if !matches!(
        tokens.get(scan).map(|token| &token.kind),
        Some(TokenKind::Indent)
    ) {
        return (None, false);
    }
    scan += 1;
    while scan < tokens.len()
        && matches!(
            &tokens[scan].kind,
            TokenKind::Comment(_) | TokenKind::Newline
        )
    {
        scan += 1;
    }
    if scan < tokens.len() {
        (Some(scan), true)
    } else {
        (None, true)
    }
}

fn block_body_span(tokens: &[Token], first: usize, header_level: usize, indented: bool) -> Span {
    let mut last_end = tokens[first].span.end;
    let mut scan = first;
    if indented {
        let mut level = header_level + 1;
        while scan < tokens.len() {
            match tokens[scan].kind {
                TokenKind::Indent => {
                    level += 1;
                }
                TokenKind::Dedent => {
                    level = level.saturating_sub(1);
                    if level <= header_level {
                        break;
                    }
                }
                _ => {
                    last_end = tokens[scan].span.end;
                }
            }
            scan += 1;
        }
    } else {
        while scan < tokens.len() {
            if matches!(&tokens[scan].kind, TokenKind::Newline) {
                break;
            }
            last_end = tokens[scan].span.end;
            scan += 1;
        }
    }
    Span {
        start: tokens[first].span.start,
        end: last_end,
    }
}
