//! Recursive-descent parser for the restricted integer bridge subset.
//!
//! Unsupported constructs are still parsed into marker nodes so the closed
//! node filter reports the same node type names as the reference parser.

use crate::int_bridge::ast::{
    Arg, Arguments, BinOpKind, BoolOpKind, CompareOp, Comprehension, Constant, Expr, FunctionDef,
    Keyword as AstKeyword, Stmt, UnaryOp,
};
use crate::int_bridge::lexer::{EOF_TOKEN, Keyword, MAX_NESTING, Token, TokenKind, tokenize};
use crate::{CodeError, Result};

/// Parse source text that must contain exactly one top-level function def.
pub(crate) fn parse_single(source: &str) -> Result<FunctionDef> {
    let tokens = tokenize(source)?;
    let mut parser = Parser::new(tokens);
    let body = parser.parse_module()?;
    if body.len() != 1 {
        return Err(CodeError::Reject(
            "source must be exactly one top-level def".to_owned(),
        ));
    }
    match body.into_iter().next() {
        Some(Stmt::FunctionDef(function)) => Ok(*function),
        _ => Err(CodeError::Reject(
            "source must be exactly one top-level def".to_owned(),
        )),
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(mut tokens: Vec<Token>) -> Self {
        if tokens.is_empty() {
            tokens.push(EOF_TOKEN);
        }
        Self { tokens, pos: 0 }
    }

    fn current(&self) -> &Token {
        match self.tokens.get(self.pos) {
            Some(token) => token,
            None => &EOF_TOKEN,
        }
    }

    fn kind_at(&self, offset: usize) -> &TokenKind {
        match self.tokens.get(self.pos.saturating_add(offset)) {
            Some(token) => &token.kind,
            None => &EOF_TOKEN.kind,
        }
    }

    fn advance(&mut self) -> Token {
        let token = self.current().clone();
        if token.kind != TokenKind::Eof {
            self.pos = self.pos.saturating_add(1);
        }
        token
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.kind_at(0), TokenKind::Op(value) if *value == op)
    }

    fn is_keyword(&self, keyword: Keyword) -> bool {
        matches!(self.kind_at(0), TokenKind::Keyword(value) if *value == keyword)
    }

    fn is_name(&self, name: &str) -> bool {
        matches!(self.kind_at(0), TokenKind::Name(value) if value == name)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if self.is_op(op) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn eat_keyword(&mut self, keyword: Keyword) -> bool {
        if self.is_keyword(keyword) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect_op(&mut self, op: &str) -> Result<()> {
        if self.eat_op(op) {
            Ok(())
        } else {
            Err(self.syntax(&format!("expected '{op}'")))
        }
    }

    fn expect_keyword(&mut self, keyword: Keyword) -> Result<()> {
        if self.eat_keyword(keyword) {
            Ok(())
        } else {
            Err(self.syntax("expected keyword"))
        }
    }

    fn expect_name(&mut self) -> Result<String> {
        let TokenKind::Name(value) = self.kind_at(0) else {
            return Err(self.syntax("expected name"));
        };
        let name = value.clone();
        self.advance();
        Ok(name)
    }

    fn expect_newline(&mut self) -> Result<()> {
        if matches!(self.kind_at(0), TokenKind::Newline) {
            self.advance();
            return Ok(());
        }
        if matches!(self.kind_at(0), TokenKind::Eof | TokenKind::Dedent) {
            return Ok(());
        }
        Err(self.syntax("expected newline"))
    }

    fn skip_newlines(&mut self) {
        while matches!(self.kind_at(0), TokenKind::Newline) {
            self.advance();
        }
    }

    fn syntax(&self, message: &str) -> CodeError {
        CodeError::Syntax(format!("{message} (line {})", self.current().line))
    }

    fn bump_chain(&self, count: &mut usize) -> Result<()> {
        *count = count
            .checked_add(1)
            .ok_or_else(|| self.syntax("maximum recursion depth exceeded"))?;
        if *count > MAX_NESTING {
            return Err(self.syntax("maximum recursion depth exceeded"));
        }
        Ok(())
    }

    fn parse_module(&mut self) -> Result<Vec<Stmt>> {
        let mut body = Vec::new();
        loop {
            self.skip_newlines();
            if matches!(self.kind_at(0), TokenKind::Eof) {
                break;
            }
            if matches!(self.kind_at(0), TokenKind::Indent) {
                return Err(self.syntax("unexpected indent"));
            }
            body.extend(self.parse_statement(0)?);
        }
        Ok(body)
    }

    fn parse_statement(&mut self, depth: usize) -> Result<Vec<Stmt>> {
        if depth > MAX_NESTING {
            return Err(self.syntax("maximum recursion depth exceeded"));
        }
        if self.is_op("@") {
            return self.parse_decorated(depth);
        }
        if self.is_keyword(Keyword::Async) {
            if matches!(self.kind_at(1), TokenKind::Keyword(Keyword::Def)) {
                return Ok(vec![self.parse_def_statement(Vec::new(), depth)?]);
            }
            self.advance();
            if self.is_keyword(Keyword::For) {
                self.parse_for_statement(true, depth)?;
                return Ok(vec![Stmt::Banned { name: "AsyncFor" }]);
            }
            if self.is_keyword(Keyword::With) {
                self.parse_with_statement(true, depth)?;
                return Ok(vec![Stmt::Banned { name: "AsyncWith" }]);
            }
            return Err(self.syntax("invalid async statement"));
        }
        if self.is_keyword(Keyword::Def) {
            return Ok(vec![self.parse_def_statement(Vec::new(), depth)?]);
        }
        if self.is_keyword(Keyword::Class) {
            self.parse_class(Vec::new(), depth)?;
            return Ok(vec![Stmt::Banned { name: "ClassDef" }]);
        }
        if self.is_keyword(Keyword::If) {
            return self.parse_if_statement(depth);
        }
        if self.is_keyword(Keyword::While) {
            self.parse_while_statement(depth)?;
            return Ok(vec![Stmt::Banned { name: "While" }]);
        }
        if self.is_keyword(Keyword::For) {
            self.parse_for_statement(false, depth)?;
            return Ok(vec![Stmt::Banned { name: "For" }]);
        }
        if self.is_keyword(Keyword::Try) {
            self.parse_try_statement(depth)?;
            return Ok(vec![Stmt::Banned { name: "Try" }]);
        }
        if self.is_keyword(Keyword::With) {
            self.parse_with_statement(false, depth)?;
            return Ok(vec![Stmt::Banned { name: "With" }]);
        }
        if self.is_name("match") && self.try_parse_match_statement(depth) {
            return Ok(vec![Stmt::Banned { name: "Match" }]);
        }
        self.parse_simple_line(depth)
    }

    fn parse_decorated(&mut self, depth: usize) -> Result<Vec<Stmt>> {
        let mut decorators = Vec::new();
        while self.eat_op("@") {
            decorators.push(self.parse_named_expression(depth)?);
            self.expect_newline()?;
            self.skip_newlines();
        }
        if self.is_keyword(Keyword::Def)
            || (self.is_keyword(Keyword::Async)
                && matches!(self.kind_at(1), TokenKind::Keyword(Keyword::Def)))
        {
            return Ok(vec![self.parse_def_statement(decorators, depth)?]);
        }
        if self.is_keyword(Keyword::Class) {
            self.parse_class(decorators, depth)?;
            return Ok(vec![Stmt::Banned { name: "ClassDef" }]);
        }
        Err(self.syntax("expected definition after decorator"))
    }

    fn parse_def_statement(&mut self, decorators: Vec<Expr>, depth: usize) -> Result<Stmt> {
        if self.eat_keyword(Keyword::Async) {
            self.expect_keyword(Keyword::Def)?;
            let function = self.parse_function(decorators, depth)?;
            Ok(Stmt::AsyncFunctionDef(Box::new(function)))
        } else {
            self.expect_keyword(Keyword::Def)?;
            let function = self.parse_function(decorators, depth)?;
            Ok(Stmt::FunctionDef(Box::new(function)))
        }
    }

    fn parse_function(&mut self, decorators: Vec<Expr>, depth: usize) -> Result<FunctionDef> {
        let name = self.expect_name()?;
        let has_type_params = if self.eat_op("[") {
            self.skip_balanced()?;
            true
        } else {
            false
        };
        self.expect_op("(")?;
        let args = self.parse_arguments(depth)?;
        self.expect_op(")")?;
        let returns = if self.eat_op("->") {
            Some(self.parse_named_expression(depth)?)
        } else {
            None
        };
        self.expect_op(":")?;
        let body = self.parse_suite(depth)?;
        Ok(FunctionDef {
            name,
            args,
            body,
            decorators,
            returns,
            has_type_params,
        })
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_arguments(&mut self, depth: usize) -> Result<Arguments> {
        let mut positional: Vec<Arg> = Vec::new();
        let mut posonly: Vec<Arg> = Vec::new();
        let mut kwonly: Vec<Arg> = Vec::new();
        let mut kw_defaults: Vec<Option<Expr>> = Vec::new();
        let mut defaults: Vec<Expr> = Vec::new();
        let mut vararg: Option<Arg> = None;
        let mut kwarg: Option<Arg> = None;
        let mut after_star = false;
        while !self.is_op(")") {
            if self.eat_op("**") {
                kwarg = Some(self.parse_parameter(depth)?);
            } else if self.eat_op("*") {
                after_star = true;
                if !self.is_op(",") && !self.is_op(")") {
                    vararg = Some(self.parse_parameter(depth)?);
                }
            } else if self.eat_op("/") {
                posonly.append(&mut positional);
            } else {
                let arg = self.parse_parameter(depth)?;
                if self.eat_op("=") {
                    let default = self.parse_named_expression(depth)?;
                    if after_star {
                        kw_defaults.push(Some(default));
                    } else {
                        defaults.push(default);
                    }
                } else if after_star {
                    kw_defaults.push(None);
                }
                if after_star {
                    kwonly.push(arg);
                } else {
                    positional.push(arg);
                }
            }
            if !self.eat_op(",") {
                break;
            }
        }
        Ok(Arguments {
            posonlyargs: posonly,
            args: positional,
            vararg,
            kwonlyargs: kwonly,
            kw_defaults,
            kwarg,
            defaults,
        })
    }

    fn parse_parameter(&mut self, depth: usize) -> Result<Arg> {
        let name = self.expect_name()?;
        let annotation = if self.eat_op(":") {
            Some(self.parse_named_expression(depth)?)
        } else {
            None
        };
        Ok(Arg { name, annotation })
    }

    fn parse_suite(&mut self, depth: usize) -> Result<Vec<Stmt>> {
        if depth > MAX_NESTING {
            return Err(self.syntax("maximum recursion depth exceeded"));
        }
        if matches!(self.kind_at(0), TokenKind::Newline) {
            self.advance();
            self.skip_newlines();
            if !matches!(self.kind_at(0), TokenKind::Indent) {
                return Err(self.syntax("expected an indented block"));
            }
            self.advance();
            let mut body = Vec::new();
            loop {
                self.skip_newlines();
                if matches!(self.kind_at(0), TokenKind::Dedent) {
                    self.advance();
                    break;
                }
                if matches!(self.kind_at(0), TokenKind::Eof) {
                    break;
                }
                if matches!(self.kind_at(0), TokenKind::Indent) {
                    return Err(self.syntax("unexpected indent"));
                }
                body.extend(self.parse_statement(depth.saturating_add(1))?);
            }
            if body.is_empty() {
                return Err(self.syntax("expected an indented block"));
            }
            Ok(body)
        } else if matches!(self.kind_at(0), TokenKind::Eof) {
            Err(self.syntax("expected an indented block"))
        } else {
            let body = self.parse_simple_line(depth)?;
            if body.is_empty() {
                return Err(self.syntax("expected a statement"));
            }
            Ok(body)
        }
    }

    fn parse_simple_line(&mut self, depth: usize) -> Result<Vec<Stmt>> {
        let mut statements = Vec::new();
        loop {
            if matches!(
                self.kind_at(0),
                TokenKind::Newline | TokenKind::Eof | TokenKind::Dedent
            ) {
                break;
            }
            statements.push(self.parse_small_statement(depth)?);
            if self.eat_op(";") {
                continue;
            }
            break;
        }
        self.expect_newline()?;
        Ok(statements)
    }

    fn parse_small_statement(&mut self, depth: usize) -> Result<Stmt> {
        if self.eat_keyword(Keyword::Pass) {
            return Ok(Stmt::Pass);
        }
        if self.eat_keyword(Keyword::Break) {
            return Ok(Stmt::Unsupported { name: "Break" });
        }
        if self.eat_keyword(Keyword::Continue) {
            return Ok(Stmt::Unsupported { name: "Continue" });
        }
        if self.eat_keyword(Keyword::Return) {
            let value = if self.at_simple_statement_end() {
                None
            } else {
                Some(self.parse_testlist(depth)?)
            };
            return Ok(Stmt::Return(value));
        }
        if self.eat_keyword(Keyword::Assert) {
            let test = self.parse_expression(depth)?;
            let msg = if self.eat_op(",") {
                Some(self.parse_expression(depth)?)
            } else {
                None
            };
            return Ok(Stmt::Assert { test, msg });
        }
        if self.eat_keyword(Keyword::Import) {
            self.skip_to_simple_statement_end();
            return Ok(Stmt::Banned { name: "Import" });
        }
        if self.eat_keyword(Keyword::From) {
            self.skip_to_simple_statement_end();
            return Ok(Stmt::Banned { name: "ImportFrom" });
        }
        if self.eat_keyword(Keyword::Global) {
            self.skip_to_simple_statement_end();
            return Ok(Stmt::Banned { name: "Global" });
        }
        if self.eat_keyword(Keyword::Nonlocal) {
            self.skip_to_simple_statement_end();
            return Ok(Stmt::Banned { name: "Nonlocal" });
        }
        if self.eat_keyword(Keyword::Del) {
            self.skip_to_simple_statement_end();
            return Ok(Stmt::Banned { name: "Delete" });
        }
        if self.eat_keyword(Keyword::Raise) {
            self.skip_to_simple_statement_end();
            return Ok(Stmt::Banned { name: "Raise" });
        }
        self.parse_expression_statement(depth)
    }

    fn at_simple_statement_end(&self) -> bool {
        matches!(
            self.kind_at(0),
            TokenKind::Newline | TokenKind::Eof | TokenKind::Dedent
        ) || self.is_op(";")
    }

    fn skip_to_simple_statement_end(&mut self) {
        while !self.at_simple_statement_end() {
            self.advance();
        }
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_expression_statement(&mut self, depth: usize) -> Result<Stmt> {
        let first = self.parse_testlist(depth)?;
        if self.eat_op("=") {
            let mut targets = vec![first];
            loop {
                let right = self.parse_testlist(depth)?;
                if self.eat_op("=") {
                    targets.push(right);
                } else {
                    return Ok(Stmt::Assign {
                        targets,
                        value: right,
                    });
                }
            }
        }
        if let Some(op) = augmented_operator(self.kind_at(0)) {
            self.advance();
            let value = self.parse_testlist(depth)?;
            return Ok(Stmt::AugAssign {
                target: first,
                op,
                value,
            });
        }
        if self.eat_op(":") {
            let annotation = self.parse_expression(depth)?;
            let value = if self.eat_op("=") {
                Some(self.parse_testlist(depth)?)
            } else {
                None
            };
            return Ok(Stmt::AnnAssign {
                target: first,
                annotation,
                value,
            });
        }
        Ok(Stmt::Expr(first))
    }

    fn parse_testlist(&mut self, depth: usize) -> Result<Expr> {
        let first = self.parse_expression(depth)?;
        if !self.is_op(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.is_testlist_terminator() {
                break;
            }
            items.push(self.parse_expression(depth)?);
        }
        Ok(Expr::Tuple(items))
    }

    fn is_testlist_terminator(&self) -> bool {
        if matches!(
            self.kind_at(0),
            TokenKind::Newline | TokenKind::Eof | TokenKind::Dedent
        ) {
            return true;
        }
        match self.kind_at(0) {
            TokenKind::Op(op) => {
                matches!(*op, "=" | ";" | ")" | "]" | "}" | ":")
                    || augmented_operator(self.kind_at(0)).is_some()
            }
            _ => false,
        }
    }

    fn parse_named_expression(&mut self, depth: usize) -> Result<Expr> {
        self.parse_expression(depth)
    }

    fn parse_expression(&mut self, depth: usize) -> Result<Expr> {
        if depth > MAX_NESTING {
            return Err(self.syntax("maximum recursion depth exceeded"));
        }
        if self.is_keyword(Keyword::Lambda) {
            return self.parse_lambda(depth);
        }
        let body = self.parse_or(depth)?;
        if self.eat_keyword(Keyword::If) {
            let test = self.parse_or(depth)?;
            self.expect_keyword(Keyword::Else)?;
            let orelse = self.parse_expression(depth.saturating_add(1))?;
            return Ok(Expr::IfExp {
                test: Box::new(test),
                body: Box::new(body),
                orelse: Box::new(orelse),
            });
        }
        if self.eat_op(":=") {
            let value = self.parse_expression(depth.saturating_add(1))?;
            return Ok(Expr::Named {
                target: Box::new(body),
                value: Box::new(value),
            });
        }
        Ok(body)
    }

    fn parse_lambda(&mut self, depth: usize) -> Result<Expr> {
        self.advance();
        self.skip_until_colon()?;
        self.expect_op(":")?;
        let body = self.parse_expression(depth.saturating_add(1))?;
        Ok(Expr::Lambda {
            defaults: Vec::new(),
            body: Box::new(body),
        })
    }

    fn parse_or(&mut self, depth: usize) -> Result<Expr> {
        let first = self.parse_and(depth)?;
        if !self.is_keyword(Keyword::Or) {
            return Ok(first);
        }
        let mut values = vec![first];
        let mut chain = 0_usize;
        while self.eat_keyword(Keyword::Or) {
            self.bump_chain(&mut chain)?;
            values.push(self.parse_and(depth)?);
        }
        Ok(Expr::BoolOp {
            op: BoolOpKind::Or,
            values,
        })
    }

    fn parse_and(&mut self, depth: usize) -> Result<Expr> {
        let first = self.parse_not(depth)?;
        if !self.is_keyword(Keyword::And) {
            return Ok(first);
        }
        let mut values = vec![first];
        let mut chain = 0_usize;
        while self.eat_keyword(Keyword::And) {
            self.bump_chain(&mut chain)?;
            values.push(self.parse_not(depth)?);
        }
        Ok(Expr::BoolOp {
            op: BoolOpKind::And,
            values,
        })
    }

    fn parse_not(&mut self, depth: usize) -> Result<Expr> {
        if self.eat_keyword(Keyword::Not) {
            let operand = self.parse_not(depth.saturating_add(1))?;
            return Ok(Expr::Unary {
                op: UnaryOp::Not,
                operand: Box::new(operand),
            });
        }
        self.parse_comparison(depth)
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_comparison(&mut self, depth: usize) -> Result<Expr> {
        let left = self.parse_bit_or(depth)?;
        let mut ops = Vec::new();
        let mut comparators = Vec::new();
        let mut chain = 0_usize;
        loop {
            let op = if self.eat_op("<") {
                Some(CompareOp::Lt)
            } else if self.eat_op("<=") {
                Some(CompareOp::LtE)
            } else if self.eat_op(">") {
                Some(CompareOp::Gt)
            } else if self.eat_op(">=") {
                Some(CompareOp::GtE)
            } else if self.eat_op("==") {
                Some(CompareOp::Eq)
            } else if self.eat_op("!=") {
                Some(CompareOp::NotEq)
            } else if self.eat_keyword(Keyword::In) {
                Some(CompareOp::In)
            } else if self.is_keyword(Keyword::Not)
                && matches!(self.kind_at(1), TokenKind::Keyword(Keyword::In))
            {
                self.advance();
                self.advance();
                Some(CompareOp::NotIn)
            } else if self.eat_keyword(Keyword::Is) {
                if self.eat_keyword(Keyword::Not) {
                    Some(CompareOp::IsNot)
                } else {
                    Some(CompareOp::Is)
                }
            } else {
                None
            };
            let Some(op) = op else {
                break;
            };
            self.bump_chain(&mut chain)?;
            ops.push(op);
            comparators.push(self.parse_bit_or(depth)?);
        }
        if ops.is_empty() {
            Ok(left)
        } else {
            Ok(Expr::Compare {
                left: Box::new(left),
                ops,
                comparators,
            })
        }
    }

    fn parse_bit_or(&mut self, depth: usize) -> Result<Expr> {
        let mut left = self.parse_bit_xor(depth)?;
        let mut chain = 0_usize;
        while self.eat_op("|") {
            self.bump_chain(&mut chain)?;
            let right = self.parse_bit_xor(depth)?;
            left = binary(left, BinOpKind::BitOr, right);
        }
        Ok(left)
    }

    fn parse_bit_xor(&mut self, depth: usize) -> Result<Expr> {
        let mut left = self.parse_bit_and(depth)?;
        let mut chain = 0_usize;
        while self.eat_op("^") {
            self.bump_chain(&mut chain)?;
            let right = self.parse_bit_and(depth)?;
            left = binary(left, BinOpKind::BitXor, right);
        }
        Ok(left)
    }

    fn parse_bit_and(&mut self, depth: usize) -> Result<Expr> {
        let mut left = self.parse_shift(depth)?;
        let mut chain = 0_usize;
        while self.eat_op("&") {
            self.bump_chain(&mut chain)?;
            let right = self.parse_shift(depth)?;
            left = binary(left, BinOpKind::BitAnd, right);
        }
        Ok(left)
    }

    fn parse_shift(&mut self, depth: usize) -> Result<Expr> {
        let mut left = self.parse_arith(depth)?;
        let mut chain = 0_usize;
        loop {
            let op = if self.eat_op("<<") {
                Some(BinOpKind::LShift)
            } else if self.eat_op(">>") {
                Some(BinOpKind::RShift)
            } else {
                None
            };
            let Some(op) = op else {
                break;
            };
            self.bump_chain(&mut chain)?;
            let right = self.parse_arith(depth)?;
            left = binary(left, op, right);
        }
        Ok(left)
    }

    fn parse_arith(&mut self, depth: usize) -> Result<Expr> {
        let mut left = self.parse_term(depth)?;
        let mut chain = 0_usize;
        loop {
            let op = if self.eat_op("+") {
                Some(BinOpKind::Add)
            } else if self.eat_op("-") {
                Some(BinOpKind::Sub)
            } else {
                None
            };
            let Some(op) = op else {
                break;
            };
            self.bump_chain(&mut chain)?;
            let right = self.parse_term(depth)?;
            left = binary(left, op, right);
        }
        Ok(left)
    }

    fn parse_term(&mut self, depth: usize) -> Result<Expr> {
        let mut left = self.parse_factor(depth)?;
        let mut chain = 0_usize;
        loop {
            let op = if self.eat_op("*") {
                Some(BinOpKind::Mult)
            } else if self.eat_op("//") {
                Some(BinOpKind::FloorDiv)
            } else if self.eat_op("/") {
                Some(BinOpKind::Div)
            } else if self.eat_op("%") {
                Some(BinOpKind::Mod)
            } else if self.eat_op("@") {
                Some(BinOpKind::MatMult)
            } else {
                None
            };
            let Some(op) = op else {
                break;
            };
            self.bump_chain(&mut chain)?;
            let right = self.parse_factor(depth)?;
            left = binary(left, op, right);
        }
        Ok(left)
    }

    fn parse_factor(&mut self, depth: usize) -> Result<Expr> {
        if depth > MAX_NESTING {
            return Err(self.syntax("maximum recursion depth exceeded"));
        }
        let op = if self.eat_op("+") {
            Some(UnaryOp::UAdd)
        } else if self.eat_op("-") {
            Some(UnaryOp::USub)
        } else if self.eat_op("~") {
            Some(UnaryOp::Invert)
        } else {
            None
        };
        if let Some(op) = op {
            let operand = self.parse_factor(depth.saturating_add(1))?;
            return Ok(Expr::Unary {
                op,
                operand: Box::new(operand),
            });
        }
        self.parse_power(depth)
    }

    fn parse_power(&mut self, depth: usize) -> Result<Expr> {
        let base = self.parse_await_primary(depth)?;
        if self.eat_op("**") {
            let exponent = self.parse_factor(depth.saturating_add(1))?;
            return Ok(binary(base, BinOpKind::Pow, exponent));
        }
        Ok(base)
    }

    fn parse_await_primary(&mut self, depth: usize) -> Result<Expr> {
        if self.eat_keyword(Keyword::Await) {
            let value = self.parse_primary(depth.saturating_add(1))?;
            return Ok(Expr::Await(Box::new(value)));
        }
        self.parse_primary(depth)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr> {
        let mut expr = self.parse_atom(depth)?;
        let mut chain = 0_usize;
        loop {
            if self.eat_op("(") {
                self.bump_chain(&mut chain)?;
                let (args, keywords) = self.parse_call_arguments(depth.saturating_add(1))?;
                expr = Expr::Call {
                    func: Box::new(expr),
                    args,
                    keywords,
                };
            } else if self.eat_op("[") {
                self.bump_chain(&mut chain)?;
                let slice = self.parse_subscript(depth.saturating_add(1))?;
                self.expect_op("]")?;
                expr = Expr::Subscript {
                    value: Box::new(expr),
                    slice: Box::new(slice),
                };
            } else if self.eat_op(".") {
                self.bump_chain(&mut chain)?;
                let attr = self.expect_name()?;
                expr = Expr::Attribute {
                    value: Box::new(expr),
                    attr,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_call_arguments(&mut self, depth: usize) -> Result<(Vec<Expr>, Vec<AstKeyword>)> {
        let mut args = Vec::new();
        let mut keywords = Vec::new();
        if self.eat_op(")") {
            return Ok((args, keywords));
        }
        loop {
            if self.eat_op("**") {
                let value = self.parse_expression(depth)?;
                keywords.push(AstKeyword { value });
            } else if self.eat_op("*") {
                let value = self.parse_expression(depth)?;
                args.push(Expr::Starred(Box::new(value)));
            } else {
                let expr = self.parse_expression(depth)?;
                if self.is_keyword(Keyword::For) && args.is_empty() && keywords.is_empty() {
                    let generators = self.parse_comprehensions(depth)?;
                    self.expect_op(")")?;
                    return Ok((
                        vec![Expr::GeneratorExp {
                            element: Box::new(expr),
                            generators,
                        }],
                        keywords,
                    ));
                }
                if self.eat_op("=") {
                    if !matches!(&expr, Expr::Name(_)) {
                        return Err(self.syntax("keyword argument must be a name"));
                    }
                    let value = self.parse_expression(depth)?;
                    keywords.push(AstKeyword { value });
                } else {
                    args.push(expr);
                }
            }
            if self.eat_op(",") {
                if self.is_op(")") {
                    break;
                }
                continue;
            }
            break;
        }
        self.expect_op(")")?;
        Ok((args, keywords))
    }

    fn parse_subscript(&mut self, depth: usize) -> Result<Expr> {
        let first = self.parse_slice_item(depth)?;
        if !self.is_op(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.is_op("]") {
                break;
            }
            items.push(self.parse_slice_item(depth)?);
        }
        Ok(Expr::Tuple(items))
    }

    fn parse_slice_item(&mut self, depth: usize) -> Result<Expr> {
        let first = if self.is_op(":") || self.is_op(",") || self.is_op("]") {
            None
        } else if self.eat_op("*") {
            let operand = self.parse_expression(depth)?;
            Some(Expr::Starred(Box::new(operand)))
        } else {
            Some(self.parse_expression(depth)?)
        };
        if self.eat_op(":") {
            let lower = first.map(Box::new);
            let upper = if self.is_op(":") || self.is_op(",") || self.is_op("]") {
                None
            } else {
                Some(Box::new(self.parse_expression(depth)?))
            };
            let step = if self.eat_op(":") {
                if self.is_op(",") || self.is_op("]") {
                    None
                } else {
                    Some(Box::new(self.parse_expression(depth)?))
                }
            } else {
                None
            };
            return Ok(Expr::Slice { lower, upper, step });
        }
        match first {
            Some(expr) => Ok(expr),
            None => Err(self.syntax("invalid slice")),
        }
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_atom(&mut self, depth: usize) -> Result<Expr> {
        if depth > MAX_NESTING {
            return Err(self.syntax("maximum recursion depth exceeded"));
        }
        let token = self.current().clone();
        match token.kind {
            TokenKind::Int(value) => {
                self.advance();
                Ok(Expr::Constant(Constant::Int(value)))
            }
            TokenKind::Float(value) => {
                self.advance();
                Ok(Expr::Constant(Constant::Float(value)))
            }
            TokenKind::Str(_) => Ok(self.parse_string_atom()),
            TokenKind::Keyword(Keyword::True) => {
                self.advance();
                Ok(Expr::Constant(Constant::Bool(true)))
            }
            TokenKind::Keyword(Keyword::False) => {
                self.advance();
                Ok(Expr::Constant(Constant::Bool(false)))
            }
            TokenKind::Keyword(Keyword::None) => {
                self.advance();
                Ok(Expr::Constant(Constant::None))
            }
            TokenKind::Keyword(Keyword::Lambda) => self.parse_lambda(depth),
            TokenKind::Keyword(Keyword::Yield) => self.parse_yield(depth),
            TokenKind::Keyword(Keyword::Await) => {
                self.advance();
                let value = self.parse_primary(depth.saturating_add(1))?;
                Ok(Expr::Await(Box::new(value)))
            }
            TokenKind::Name(name) => {
                self.advance();
                Ok(Expr::Name(name))
            }
            TokenKind::Op("...") => {
                self.advance();
                Ok(Expr::Constant(Constant::Ellipsis))
            }
            TokenKind::Op("(") => self.parse_parenthesized(depth),
            TokenKind::Op("[") => self.parse_list_display(depth),
            TokenKind::Op("{") => self.parse_dict_or_set(depth),
            _ => Err(self.syntax("invalid syntax")),
        }
    }

    fn parse_string_atom(&mut self) -> Expr {
        let mut text = String::new();
        let mut byte_values = Vec::new();
        let mut saw_bytes = false;
        let mut is_fstring = false;
        while let TokenKind::Str(literal) = self.kind_at(0) {
            let literal = literal.clone();
            self.advance();
            if literal.is_fstring {
                is_fstring = true;
            }
            if let Some(part) = literal.bytes {
                saw_bytes = true;
                byte_values.extend_from_slice(&part);
            } else {
                text.push_str(&literal.text);
            }
        }
        if is_fstring {
            return Expr::JoinedStr;
        }
        if saw_bytes {
            return Expr::Constant(Constant::Bytes(byte_values));
        }
        Expr::Constant(Constant::Str(text))
    }

    fn parse_parenthesized(&mut self, depth: usize) -> Result<Expr> {
        self.advance();
        if self.eat_op(")") {
            return Ok(Expr::Tuple(Vec::new()));
        }
        let first = self.parse_starred_expression(depth.saturating_add(1))?;
        if self.is_keyword(Keyword::For) {
            let generators = self.parse_comprehensions(depth.saturating_add(1))?;
            self.expect_op(")")?;
            return Ok(Expr::GeneratorExp {
                element: Box::new(first),
                generators,
            });
        }
        if self.eat_op(",") {
            let mut items = vec![first];
            while !self.is_op(")") {
                items.push(self.parse_starred_expression(depth.saturating_add(1))?);
                if !self.eat_op(",") {
                    break;
                }
            }
            self.expect_op(")")?;
            return Ok(Expr::Tuple(items));
        }
        self.expect_op(")")?;
        Ok(first)
    }

    fn parse_starred_expression(&mut self, depth: usize) -> Result<Expr> {
        if self.eat_op("*") {
            let operand = self.parse_expression(depth)?;
            return Ok(Expr::Starred(Box::new(operand)));
        }
        self.parse_named_expression(depth)
    }

    fn parse_list_display(&mut self, depth: usize) -> Result<Expr> {
        self.advance();
        if self.eat_op("]") {
            return Ok(Expr::List(Vec::new()));
        }
        let first = self.parse_starred_expression(depth.saturating_add(1))?;
        if self.is_keyword(Keyword::For) {
            let generators = self.parse_comprehensions(depth.saturating_add(1))?;
            self.expect_op("]")?;
            return Ok(Expr::ListComp {
                element: Box::new(first),
                generators,
            });
        }
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.is_op("]") {
                break;
            }
            items.push(self.parse_starred_expression(depth.saturating_add(1))?);
        }
        self.expect_op("]")?;
        Ok(Expr::List(items))
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_dict_or_set(&mut self, depth: usize) -> Result<Expr> {
        self.advance();
        if self.eat_op("}") {
            return Ok(Expr::Dict(Vec::new()));
        }
        let mut entries = Vec::new();
        let mut set_items = Vec::new();
        let mut is_dict = false;
        loop {
            if self.is_op("}") {
                break;
            }
            if self.eat_op("**") {
                let value = self.parse_expression(depth.saturating_add(1))?;
                entries.push((None, value));
                is_dict = true;
            } else {
                let first = self.parse_starred_expression(depth.saturating_add(1))?;
                if self.eat_op(":") {
                    let value = self.parse_expression(depth.saturating_add(1))?;
                    if !is_dict
                        && entries.is_empty()
                        && set_items.is_empty()
                        && self.is_keyword(Keyword::For)
                    {
                        let generators = self.parse_comprehensions(depth.saturating_add(1))?;
                        self.expect_op("}")?;
                        return Ok(Expr::DictComp {
                            key: Box::new(first),
                            value: Box::new(value),
                            generators,
                        });
                    }
                    entries.push((Some(first), value));
                    is_dict = true;
                } else if !is_dict
                    && entries.is_empty()
                    && set_items.is_empty()
                    && self.is_keyword(Keyword::For)
                {
                    let generators = self.parse_comprehensions(depth.saturating_add(1))?;
                    self.expect_op("}")?;
                    return Ok(Expr::SetComp {
                        element: Box::new(first),
                        generators,
                    });
                } else {
                    set_items.push(first);
                }
            }
            if !self.eat_op(",") {
                break;
            }
        }
        self.expect_op("}")?;
        if is_dict {
            Ok(Expr::Dict(entries))
        } else {
            Ok(Expr::Set(set_items))
        }
    }

    fn parse_yield(&mut self, depth: usize) -> Result<Expr> {
        self.advance();
        if self.eat_keyword(Keyword::From) {
            let value = self.parse_expression(depth.saturating_add(1))?;
            return Ok(Expr::Yield {
                value: Some(Box::new(value)),
                from: true,
            });
        }
        if self.at_yield_terminator() {
            return Ok(Expr::Yield {
                value: None,
                from: false,
            });
        }
        let value = self.parse_expression(depth.saturating_add(1))?;
        Ok(Expr::Yield {
            value: Some(Box::new(value)),
            from: false,
        })
    }

    fn at_yield_terminator(&self) -> bool {
        if matches!(
            self.kind_at(0),
            TokenKind::Newline | TokenKind::Eof | TokenKind::Dedent
        ) {
            return true;
        }
        matches!(self.kind_at(0), TokenKind::Op(op) if matches!(*op, ";" | ")" | "]" | "}" | ","))
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_comprehensions(&mut self, depth: usize) -> Result<Vec<Comprehension>> {
        let mut generators = Vec::new();
        while self.eat_keyword(Keyword::For) {
            self.eat_keyword(Keyword::Async);
            let target = self.parse_target_list(depth)?;
            self.expect_keyword(Keyword::In)?;
            let iter = self.parse_or(depth)?;
            let mut ifs = Vec::new();
            while self.eat_keyword(Keyword::If) {
                ifs.push(self.parse_or(depth)?);
            }
            generators.push(Comprehension { target, iter, ifs });
        }
        if generators.is_empty() {
            return Err(self.syntax("expected comprehension clause"));
        }
        Ok(generators)
    }

    fn parse_target_list(&mut self, depth: usize) -> Result<Expr> {
        let mut items = Vec::new();
        loop {
            if self.eat_op("*") {
                let primary = self.parse_primary(depth)?;
                items.push(Expr::Starred(Box::new(primary)));
            } else {
                items.push(self.parse_primary(depth)?);
            }
            if self.is_keyword(Keyword::In) {
                break;
            }
            if !self.eat_op(",") {
                break;
            }
            if self.is_keyword(Keyword::In) {
                break;
            }
        }
        match items.len() {
            0 => Err(self.syntax("expected target")),
            1 => match items.into_iter().next() {
                Some(item) => Ok(item),
                None => Err(self.syntax("expected target")),
            },
            _ => Ok(Expr::Tuple(items)),
        }
    }

    fn parse_if_statement(&mut self, depth: usize) -> Result<Vec<Stmt>> {
        self.advance();
        let test = self.parse_named_expression(depth)?;
        self.expect_op(":")?;
        let body = self.parse_suite(depth)?;
        let mut branches = vec![(test, body)];
        let mut chain = 0_usize;
        while self.eat_keyword(Keyword::Elif) {
            self.bump_chain(&mut chain)?;
            let test = self.parse_named_expression(depth)?;
            self.expect_op(":")?;
            let body = self.parse_suite(depth)?;
            branches.push((test, body));
        }
        let mut tail = if self.eat_keyword(Keyword::Else) {
            self.expect_op(":")?;
            self.parse_suite(depth)?
        } else {
            Vec::new()
        };
        while let Some((test, body)) = branches.pop() {
            tail = vec![Stmt::If {
                test,
                body,
                orelse: tail,
            }];
        }
        Ok(tail)
    }

    fn parse_while_statement(&mut self, depth: usize) -> Result<()> {
        self.advance();
        let _test = self.parse_named_expression(depth)?;
        self.expect_op(":")?;
        let _body = self.parse_suite(depth)?;
        if self.eat_keyword(Keyword::Else) {
            self.expect_op(":")?;
            let _orelse = self.parse_suite(depth)?;
        }
        Ok(())
    }

    fn parse_for_statement(&mut self, _is_async: bool, depth: usize) -> Result<()> {
        self.advance();
        let _target = self.parse_target_list(depth)?;
        self.expect_keyword(Keyword::In)?;
        let _iter = self.parse_testlist(depth)?;
        self.expect_op(":")?;
        let _body = self.parse_suite(depth)?;
        if self.eat_keyword(Keyword::Else) {
            self.expect_op(":")?;
            let _orelse = self.parse_suite(depth)?;
        }
        Ok(())
    }

    fn parse_try_statement(&mut self, depth: usize) -> Result<()> {
        self.advance();
        self.expect_op(":")?;
        let _body = self.parse_suite(depth)?;
        while self.eat_keyword(Keyword::Except) {
            if !self.is_op(":") {
                self.skip_until_colon()?;
            }
            self.expect_op(":")?;
            let _handler = self.parse_suite(depth)?;
        }
        if self.eat_keyword(Keyword::Else) {
            self.expect_op(":")?;
            let _orelse = self.parse_suite(depth)?;
        }
        if self.eat_keyword(Keyword::Finally) {
            self.expect_op(":")?;
            let _final = self.parse_suite(depth)?;
        }
        Ok(())
    }

    fn parse_with_statement(&mut self, _is_async: bool, depth: usize) -> Result<()> {
        self.advance();
        self.skip_until_colon()?;
        self.expect_op(":")?;
        let _body = self.parse_suite(depth)?;
        Ok(())
    }

    fn parse_class(&mut self, _decorators: Vec<Expr>, depth: usize) -> Result<()> {
        self.advance();
        let _name = self.expect_name()?;
        if self.eat_op("[") {
            self.skip_balanced()?;
        }
        if self.eat_op("(") {
            self.skip_balanced()?;
        }
        self.expect_op(":")?;
        let _body = self.parse_suite(depth)?;
        Ok(())
    }

    fn try_parse_match_statement(&mut self, depth: usize) -> bool {
        let saved = self.pos;
        if let Ok(()) = self.parse_match_candidate(depth) {
            true
        } else {
            self.pos = saved;
            false
        }
    }

    #[allow(clippy::cognitive_complexity)]
    fn parse_match_candidate(&mut self, depth: usize) -> Result<()> {
        self.advance();
        let _subject = self.parse_testlist(depth)?;
        self.expect_op(":")?;
        if matches!(self.kind_at(0), TokenKind::Newline) {
            self.advance();
            self.skip_newlines();
            if !matches!(self.kind_at(0), TokenKind::Indent) {
                return Err(self.syntax("expected indented match body"));
            }
            self.advance();
            let mut level = 1_usize;
            loop {
                if matches!(self.kind_at(0), TokenKind::Indent) {
                    level = level
                        .checked_add(1)
                        .ok_or_else(|| self.syntax("too many indentation levels"))?;
                    self.advance();
                } else if matches!(self.kind_at(0), TokenKind::Dedent) {
                    level = level
                        .checked_sub(1)
                        .ok_or_else(|| self.syntax("unbalanced dedent"))?;
                    self.advance();
                    if level == 0 {
                        return Ok(());
                    }
                } else if matches!(self.kind_at(0), TokenKind::Eof) {
                    return Ok(());
                } else {
                    self.advance();
                }
            }
        }
        self.expect_newline()?;
        Ok(())
    }

    fn skip_balanced(&mut self) -> Result<()> {
        let mut depth = 1_usize;
        loop {
            let op = match self.kind_at(0) {
                TokenKind::Op(value) => Some(*value),
                _ => None,
            };
            match op {
                Some("(" | "[" | "{") => {
                    depth = depth
                        .checked_add(1)
                        .ok_or_else(|| self.syntax("too many nested brackets"))?;
                }
                Some(")" | "]" | "}") => {
                    depth = depth
                        .checked_sub(1)
                        .ok_or_else(|| self.syntax("unmatched closing bracket"))?;
                    if depth == 0 {
                        self.advance();
                        return Ok(());
                    }
                }
                _ => {}
            }
            if matches!(self.kind_at(0), TokenKind::Eof) {
                return Err(self.syntax("unclosed bracket"));
            }
            self.advance();
        }
    }

    fn skip_until_colon(&mut self) -> Result<()> {
        let mut depth = 0_usize;
        loop {
            let token = self.current().clone();
            match token.kind {
                TokenKind::Op("(" | "[" | "{") => {
                    depth = depth
                        .checked_add(1)
                        .ok_or_else(|| self.syntax("too many nested brackets"))?;
                    self.advance();
                }
                TokenKind::Op(")" | "]" | "}") => {
                    depth = depth.saturating_sub(1);
                    self.advance();
                }
                TokenKind::Op(":") if depth == 0 => return Ok(()),
                TokenKind::Newline | TokenKind::Eof | TokenKind::Dedent if depth == 0 => {
                    return Err(self.syntax("expected ':'"));
                }
                _ => {
                    self.advance();
                }
            }
        }
    }
}

fn binary(left: Expr, op: BinOpKind, right: Expr) -> Expr {
    Expr::BinOp {
        left: Box::new(left),
        op,
        right: Box::new(right),
    }
}

fn augmented_operator(kind: &TokenKind) -> Option<BinOpKind> {
    let TokenKind::Op(operator) = kind else {
        return None;
    };
    match *operator {
        "+=" => Some(BinOpKind::Add),
        "-=" => Some(BinOpKind::Sub),
        "*=" => Some(BinOpKind::Mult),
        "/=" => Some(BinOpKind::Div),
        "//=" => Some(BinOpKind::FloorDiv),
        "%=" => Some(BinOpKind::Mod),
        "**=" => Some(BinOpKind::Pow),
        "@=" => Some(BinOpKind::MatMult),
        "<<=" => Some(BinOpKind::LShift),
        ">>=" => Some(BinOpKind::RShift),
        "&=" => Some(BinOpKind::BitAnd),
        "^=" => Some(BinOpKind::BitXor),
        "|=" => Some(BinOpKind::BitOr),
        _ => None,
    }
}
