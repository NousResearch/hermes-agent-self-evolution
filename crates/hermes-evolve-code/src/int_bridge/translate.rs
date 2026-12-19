//! Translation of restricted Python functions into executable Lean 4.

use std::collections::BTreeMap;
use std::path::Path;

use num_bigint::{BigInt, Sign};

use crate::fsutil::{MAX_SOURCE_BYTES, read_text};
use crate::int_bridge::ast::{
    self, BinOpKind, BoolOpKind, CompareOp, Constant, Expr, FunctionDef, Stmt, UnaryOp,
};
use crate::int_bridge::lexer::{Keyword, Token, TokenKind, tokenize};
use crate::int_bridge::parser;
use crate::json::python_float_repr;
use crate::util::{python_repr_bytes, python_repr_str};
use crate::{CodeError, Result};

/// A translated function plus the source and signature metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    /// Original Python source text of the function.
    pub src: String,
    /// Python function name.
    pub fn_name: String,
    /// Generated Lean 4 function body.
    pub lean: String,
    /// `(lean_parameter, lean_type)` pairs in declaration order.
    pub params: Vec<(String, String)>,
    /// Lean return type, `Int` or `Bool`.
    pub ret: String,
}

/// Translate one restricted function into a Lean 4 unit.
pub fn translate(
    src: &str,
    lean_name: &str,
    consts: Option<&BTreeMap<String, BigInt>>,
) -> Result<Unit> {
    let function = parser::parse_single(src)?;
    let fn_name = function.name.clone();
    let constants = consts.cloned().unwrap_or_default();
    let mut translator = Translator {
        function: &function,
        lean_name: lean_name.to_owned(),
        consts: constants,
        env: BTreeMap::new(),
        counter: 0,
        lines: Vec::new(),
        ret: "Int",
    };
    let (lean, params, ret) = translator.run()?;
    Ok(Unit {
        src: src.to_owned(),
        fn_name,
        lean,
        params,
        ret,
    })
}

/// Extract a def source segment and module-level integer constants from a file.
///
/// The file is read without following symlinks and with a fixed byte limit.
pub fn extract_function<P: AsRef<Path>>(
    path: P,
    name: &str,
) -> Result<(String, BTreeMap<String, BigInt>)> {
    let path = path.as_ref();
    let label = path.display().to_string();
    let source = read_text(path, MAX_SOURCE_BYTES)?;
    extract_function_from_source(&source, name, &label)
}

/// Extract a def source segment and integer constants from source text.
///
/// `label` is used in the not-found error message and mirrors the file path
/// spelling used by [`extract_function`].
#[allow(clippy::cognitive_complexity)]
pub fn extract_function_from_source(
    source: &str,
    name: &str,
    label: &str,
) -> Result<(String, BTreeMap<String, BigInt>)> {
    let tokens = tokenize(source)?;
    let mut consts = BTreeMap::new();
    let mut found: Option<(usize, usize)> = None;
    let mut pending_decorator = false;
    let mut index = 0_usize;
    while index < tokens.len() {
        let Some(token) = tokens.get(index) else {
            break;
        };
        match &token.kind {
            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent => {
                index += 1;
            }
            TokenKind::Eof => break,
            TokenKind::Op("@") => {
                pending_decorator = true;
                index = skip_to_newline(&tokens, index);
            }
            TokenKind::Keyword(Keyword::Async) => {
                index = if has_header_colon(&tokens, index) {
                    skip_compound(&tokens, index)?
                } else {
                    skip_simple_tokens(&tokens, index)
                };
                pending_decorator = false;
            }
            TokenKind::Keyword(Keyword::Def) => {
                let is_target = matches!(
                    tokens.get(index + 1).map(|token| &token.kind),
                    Some(TokenKind::Name(value)) if value == name
                );
                if is_target {
                    if pending_decorator || found.is_some() {
                        return Err(CodeError::Reject(
                            "decorated or duplicate reference function".to_owned(),
                        ));
                    }
                    let start = token.start;
                    let (next, end) = scan_function_span(&tokens, index)?;
                    found = Some((start, end));
                    index = next;
                    pending_decorator = false;
                    continue;
                }
                index = skip_compound(&tokens, index)?;
                pending_decorator = false;
            }
            TokenKind::Keyword(keyword)
                if matches!(
                    *keyword,
                    Keyword::Class
                        | Keyword::If
                        | Keyword::While
                        | Keyword::For
                        | Keyword::With
                        | Keyword::Try
                ) =>
            {
                index = skip_compound(&tokens, index)?;
                pending_decorator = false;
            }
            TokenKind::Name(value) if value == "match" && has_header_colon(&tokens, index) => {
                index = skip_compound(&tokens, index)?;
                pending_decorator = false;
            }
            _ => {
                pending_decorator = false;
                let (statements, next) = split_simple_line(&tokens, index);
                for (start, end) in statements {
                    if let Some((target, value)) = parse_int_assignment(&tokens[start..end]) {
                        consts.insert(target, value);
                    }
                }
                index = next;
            }
        }
    }
    match found {
        Some((start, end)) => {
            let segment = source
                .get(start..end)
                .ok_or_else(|| CodeError::Reject("invalid source segment".to_owned()))?
                .to_owned();
            Ok((segment, consts))
        }
        None => Err(CodeError::Reject(format!(
            "no top-level def {} in {label}",
            python_repr_str(name)
        ))),
    }
}

type Params = Vec<(String, String)>;
type RunOutput = (String, Params, String);

struct Translator<'a> {
    function: &'a FunctionDef,
    lean_name: String,
    consts: BTreeMap<String, BigInt>,
    env: BTreeMap<String, &'static str>,
    counter: usize,
    lines: Vec<String>,
    ret: &'static str,
}

impl Translator<'_> {
    #[allow(clippy::cognitive_complexity)]
    fn run(&mut self) -> Result<RunOutput> {
        let function = self.function;
        if matches!(
            function.name.as_str(),
            "abs" | "min" | "max" | "__builtins__"
        ) || self.consts.contains_key(&function.name)
        {
            return Err(CodeError::Reject(
                "function name shadows a modeled builtin or constant".to_owned(),
            ));
        }
        let arguments = function.args.clone();
        if arguments.vararg.is_some()
            || arguments.kwarg.is_some()
            || !arguments.kwonlyargs.is_empty()
            || !arguments.defaults.is_empty()
            || !arguments.kw_defaults.is_empty()
            || !arguments.posonlyargs.is_empty()
            || !function.decorators.is_empty()
            || function.has_type_params
        {
            return Err(CodeError::Reject(
                "only plain positional annotated params; no decorators/defaults".to_owned(),
            ));
        }
        if let Some(name) = ast::banned_node(function) {
            return Err(CodeError::Reject(format!("construct not allowed: {name}")));
        }
        let mut params = Vec::new();
        for arg in &arguments.args {
            if self.env.contains_key(&arg.name) {
                return Err(CodeError::Reject("duplicate parameter".to_owned()));
            }
            let ty = annotation_type(arg.annotation.as_ref())?;
            let var = lean_var(&arg.name)?;
            self.env.insert(arg.name.clone(), ty);
            params.push((var, ty.to_owned()));
        }
        self.ret = annotation_type(function.returns.as_ref())?;
        if !ends_with_return(&function.body) {
            return Err(CodeError::Reject(
                "function must end with return on every path (no implicit None)".to_owned(),
            ));
        }
        self.stmts(&function.body, "  ")?;
        let signature = params
            .iter()
            .map(|(name, ty)| format!("({name} : {ty})"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut output = vec![format!(
            "def {} {} : Except PyErr {} := do",
            self.lean_name, signature, self.ret
        )];
        for (name, _) in &params {
            let needle = format!("{name} :=");
            if self.lines.iter().any(|line| line.contains(needle.as_str())) {
                output.push(format!("  let mut {name} := {name}"));
            }
        }
        output.extend(self.lines.iter().cloned());
        Ok((output.join("\n"), params, self.ret.to_owned()))
    }

    fn stmts(&mut self, body: &[Stmt], ind: &str) -> Result<()> {
        for statement in body {
            self.stmt(statement, ind)?;
        }
        Ok(())
    }

    fn stmt(&mut self, statement: &Stmt, ind: &str) -> Result<()> {
        match statement {
            Stmt::Expr(Expr::Constant(Constant::Str(_))) | Stmt::Pass => Ok(()),
            Stmt::Assign { targets, value } => self.stmt_assign(targets, value, ind),
            Stmt::AnnAssign { .. } => Err(CodeError::Reject(
                "annotated assignment not supported".to_owned(),
            )),
            Stmt::AugAssign { target, op, value } => self.stmt_augassign(target, *op, value, ind),
            Stmt::Return(value) => self.stmt_return(value.as_ref(), ind),
            Stmt::Assert { test, msg } => self.stmt_assert(test, msg.as_ref(), ind),
            Stmt::If { test, body, orelse } => self.stmt_if(test, body, orelse, ind),
            other => Err(CodeError::Reject(format!(
                "statement not allowed: {}",
                ast::stmt_type_name(other)
            ))),
        }
    }

    fn stmt_assign(&mut self, targets: &[Expr], value: &Expr, ind: &str) -> Result<()> {
        if targets.len() != 1 {
            return Err(CodeError::Reject(
                "only `name = expr` assignment".to_owned(),
            ));
        }
        let Some(Expr::Name(name)) = targets.first() else {
            return Err(CodeError::Reject(
                "only `name = expr` assignment".to_owned(),
            ));
        };
        let name = name.clone();
        let (translated, ty) = self.expr(value, ind)?;
        self.assign(&name, translated.as_str(), ty, ind)
    }

    fn stmt_augassign(
        &mut self,
        target: &Expr,
        op: BinOpKind,
        value: &Expr,
        ind: &str,
    ) -> Result<()> {
        let Expr::Name(name) = target else {
            return Err(CodeError::Reject(
                "augassign target must be a bound local name".to_owned(),
            ));
        };
        if !self.env.contains_key(name) {
            return Err(CodeError::Reject(
                "augassign target must be a bound local name".to_owned(),
            ));
        }
        let synthetic = Expr::BinOp {
            left: Box::new(Expr::Name(name.clone())),
            op,
            right: Box::new(value.clone()),
        };
        let (translated, ty) = self.expr(&synthetic, ind)?;
        let name = name.clone();
        self.assign(&name, translated.as_str(), ty, ind)
    }

    fn stmt_return(&mut self, value: Option<&Expr>, ind: &str) -> Result<()> {
        let Some(value) = value else {
            return Err(CodeError::Reject(
                "bare return (None) not supported".to_owned(),
            ));
        };
        let (translated, ty) = self.expr(value, ind)?;
        if ty != self.ret {
            return Err(CodeError::Reject(format!(
                "return type {ty} != annotated {}",
                self.ret
            )));
        }
        self.lines.push(format!("{ind}return {translated}"));
        Ok(())
    }

    fn stmt_assert(&mut self, test: &Expr, msg: Option<&Expr>, ind: &str) -> Result<()> {
        if msg.is_some() {
            return Err(CodeError::Reject("assert message not supported".to_owned()));
        }
        let (translated, ty) = self.expr(test, ind)?;
        if ty != "Bool" {
            return Err(CodeError::Reject("assert needs a bool".to_owned()));
        }
        self.lines
            .push(format!("{ind}if !{translated} then throw PyErr.assertion"));
        Ok(())
    }

    fn stmt_if(&mut self, test: &Expr, body: &[Stmt], orelse: &[Stmt], ind: &str) -> Result<()> {
        let (condition, ty) = self.expr(test, ind)?;
        if ty != "Bool" {
            return Err(CodeError::Reject(
                "if test must be bool (no truthiness)".to_owned(),
            ));
        }
        let snapshot = self.env.clone();
        self.lines.push(format!("{ind}if {condition} then"));
        let child_indent = format!("{ind}  ");
        let before = self.lines.len();
        self.stmts(body, &child_indent)?;
        if self.lines.len() == before {
            self.lines.push(format!("{ind}  pure ()"));
        }
        self.env = snapshot.clone();
        if !orelse.is_empty() {
            self.lines.push(format!("{ind}else"));
            let before_else = self.lines.len();
            self.stmts(orelse, &child_indent)?;
            if self.lines.len() == before_else {
                self.lines.push(format!("{ind}  pure ()"));
            }
        }
        self.env = snapshot;
        Ok(())
    }

    fn assign(&mut self, name: &str, value: &str, ty: &'static str, ind: &str) -> Result<()> {
        if self.consts.contains_key(name) || matches!(name, "min" | "max" | "abs") {
            return Err(CodeError::Reject(format!(
                "assignment shadows constant/builtin {}",
                python_repr_str(name)
            )));
        }
        if let Some(existing) = self.env.get(name).copied() {
            if existing != ty {
                return Err(CodeError::Reject(format!(
                    "variable {} changes type",
                    python_repr_str(name)
                )));
            }
            let variable = lean_var(name)?;
            self.lines.push(format!("{ind}{variable} := {value}"));
        } else {
            let variable = lean_var(name)?;
            self.env.insert(name.to_owned(), ty);
            self.lines
                .push(format!("{ind}let mut {variable} : {ty} := {value}"));
        }
        Ok(())
    }

    fn bind(&mut self, term: &str, ind: &str) -> String {
        let name = format!("t{}", self.counter);
        self.counter = self.counter.saturating_add(1);
        self.lines.push(format!("{ind}let {name} ← {term}"));
        name
    }

    fn sub(&mut self, expr: &Expr, ind: &str) -> Result<(String, &'static str)> {
        let saved = std::mem::take(&mut self.lines);
        let result = self.expr(expr, ind);
        let mut body = std::mem::take(&mut self.lines);
        self.lines = saved;
        let (value, ty) = result?;
        body.push(format!("{ind}pure {value}"));
        Ok((format!("do\n{}", body.join("\n")), ty))
    }

    #[allow(clippy::cognitive_complexity)]
    fn expr(&mut self, expr: &Expr, ind: &str) -> Result<(String, &'static str)> {
        match expr {
            Expr::Constant(constant) => Self::expr_constant(constant),
            Expr::Name(name) => self.expr_name(name),
            Expr::Unary { op, operand } => self.expr_unary(*op, operand, ind),
            Expr::BoolOp { op, values } => self.expr_boolop(*op, values, ind),
            Expr::BinOp { left, op, right } => self.expr_binop(left, *op, right, ind),
            Expr::Compare {
                left,
                ops,
                comparators,
            } => self.expr_compare(left, ops, comparators, ind),
            Expr::IfExp { test, body, orelse } => self.expr_ifexp(test, body, orelse, ind),
            Expr::Call {
                func,
                args,
                keywords,
            } => self.expr_call(func, args, keywords, ind),
            other => Err(CodeError::Reject(format!(
                "expression not allowed: {}",
                ast::expr_type_name(other)
            ))),
        }
    }

    fn expr_constant(constant: &Constant) -> Result<(String, &'static str)> {
        match constant {
            Constant::Bool(true) => Ok(("true".to_owned(), "Bool")),
            Constant::Bool(false) => Ok(("false".to_owned(), "Bool")),
            Constant::Int(value) => Ok((format!("({value} : Int)"), "Int")),
            Constant::Float(value) => Err(CodeError::Reject(format!(
                "literal not allowed: {}",
                python_float_repr(*value)
            ))),
            Constant::Str(value) => Err(CodeError::Reject(format!(
                "literal not allowed: {}",
                python_repr_str(value)
            ))),
            Constant::Bytes(value) => Err(CodeError::Reject(format!(
                "literal not allowed: {}",
                python_repr_bytes(value)
            ))),
            Constant::None => Err(CodeError::Reject("literal not allowed: None".to_owned())),
            Constant::Ellipsis => Err(CodeError::Reject(
                "literal not allowed: Ellipsis".to_owned(),
            )),
        }
    }

    fn expr_name(&self, name: &str) -> Result<(String, &'static str)> {
        if let Some(ty) = self.env.get(name).copied() {
            return Ok((format!("v_{name}"), ty));
        }
        if let Some(value) = self.consts.get(name) {
            return Ok((format!("({value} : Int)"), "Int"));
        }
        Err(CodeError::Reject(format!(
            "unbound or unsupported name {}",
            python_repr_str(name)
        )))
    }

    fn expr_unary(
        &mut self,
        op: UnaryOp,
        operand: &Expr,
        ind: &str,
    ) -> Result<(String, &'static str)> {
        let (value, ty) = self.expr(operand, ind)?;
        if op == UnaryOp::USub && ty == "Int" {
            return Ok((format!("(-{value})"), "Int"));
        }
        if op == UnaryOp::Not && ty == "Bool" {
            return Ok((format!("(!{value})"), "Bool"));
        }
        Err(CodeError::Reject(format!(
            "unsupported unary {} on {ty}",
            op.type_name()
        )))
    }

    fn expr_boolop(
        &mut self,
        op: BoolOpKind,
        values: &[Expr],
        ind: &str,
    ) -> Result<(String, &'static str)> {
        let Some(first) = values.first() else {
            return Err(CodeError::Reject("and/or needs operands".to_owned()));
        };
        let (mut accumulator, ty) = self.expr(first, ind)?;
        if ty != "Bool" {
            return Err(CodeError::Reject(
                "and/or on non-bool (Python value semantics not modelled)".to_owned(),
            ));
        }
        let nested_indent = format!("{ind}    ");
        for rhs in values.iter().skip(1) {
            let (block, rhs_ty) = self.sub(rhs, &nested_indent)?;
            if rhs_ty != "Bool" {
                return Err(CodeError::Reject("and/or on non-bool".to_owned()));
            }
            let term = match op {
                BoolOpKind::And => {
                    format!("(if {accumulator} then {block}\n{ind}  else pure false)")
                }
                BoolOpKind::Or => {
                    format!("(if {accumulator} then pure true else {block})")
                }
            };
            accumulator = self.bind(&term, ind);
        }
        Ok((accumulator, "Bool"))
    }

    fn expr_binop(
        &mut self,
        left: &Expr,
        op: BinOpKind,
        right: &Expr,
        ind: &str,
    ) -> Result<(String, &'static str)> {
        if op == BinOpKind::Pow {
            let Expr::Constant(Constant::Int(exponent)) = right else {
                return Err(CodeError::Reject(
                    "** needs a literal exponent in [0, 64] (negative -> float in Python)"
                        .to_owned(),
                ));
            };
            if exponent.sign() == Sign::Minus || exponent > &BigInt::from(super::MAX_POW) {
                return Err(CodeError::Reject(
                    "** needs a literal exponent in [0, 64] (negative -> float in Python)"
                        .to_owned(),
                ));
            }
            let (value, ty) = self.expr(left, ind)?;
            if ty != "Int" {
                return Err(CodeError::Reject("** on non-int".to_owned()));
            }
            return Ok((format!("({value} ^ ({exponent} : Nat))"), "Int"));
        }
        let (left_value, left_ty) = self.expr(left, ind)?;
        let (right_value, right_ty) = self.expr(right, ind)?;
        if !(left_ty == right_ty && left_ty == "Int") {
            return Err(CodeError::Reject(format!(
                "arithmetic on {left_ty},{right_ty} (bool arithmetic not modelled)"
            )));
        }
        match op {
            BinOpKind::Add => Ok((format!("({left_value} + {right_value})"), "Int")),
            BinOpKind::Sub => Ok((format!("({left_value} - {right_value})"), "Int")),
            BinOpKind::Mult => Ok((format!("({left_value} * {right_value})"), "Int")),
            BinOpKind::FloorDiv | BinOpKind::Mod => {
                let positive_literal = matches!(
                    right,
                    Expr::Constant(Constant::Int(value)) if value.sign() == Sign::Plus
                );
                if positive_literal {
                    let symbol = if op == BinOpKind::FloorDiv { "/" } else { "%" };
                    Ok((format!("({left_value} {symbol} {right_value})"), "Int"))
                } else {
                    let function = if op == BinOpKind::FloorDiv {
                        "Py.floordiv"
                    } else {
                        "Py.mod"
                    };
                    let name = self.bind(&format!("{function} {left_value} {right_value}"), ind);
                    Ok((name, "Int"))
                }
            }
            other => Err(CodeError::Reject(format!(
                "unsupported binop {}",
                other.type_name()
            ))),
        }
    }

    fn expr_compare(
        &mut self,
        left: &Expr,
        ops: &[CompareOp],
        comparators: &[Expr],
        ind: &str,
    ) -> Result<(String, &'static str)> {
        if ops.len() != 1 {
            return Err(CodeError::Reject(
                "chained comparisons not supported".to_owned(),
            ));
        }
        let Some(op) = ops.first().copied() else {
            return Err(CodeError::Reject(
                "chained comparisons not supported".to_owned(),
            ));
        };
        let Some(right) = comparators.first() else {
            return Err(CodeError::Reject("unsupported comparison".to_owned()));
        };
        let (left_value, left_ty) = self.expr(left, ind)?;
        let (right_value, right_ty) = self.expr(right, ind)?;
        let symbol = compare_symbol(op);
        let bool_ordered = left_ty == "Bool" && symbol != Some("=") && symbol != Some("≠");
        if left_ty != right_ty || symbol.is_none() || bool_ordered {
            return Err(CodeError::Reject("unsupported comparison".to_owned()));
        }
        match symbol {
            Some(symbol) => Ok((
                format!("(decide ({left_value} {symbol} {right_value}))"),
                "Bool",
            )),
            None => Err(CodeError::Reject("unsupported comparison".to_owned())),
        }
    }

    fn expr_ifexp(
        &mut self,
        test: &Expr,
        body: &Expr,
        orelse: &Expr,
        ind: &str,
    ) -> Result<(String, &'static str)> {
        let (condition, test_ty) = self.expr(test, ind)?;
        if test_ty != "Bool" {
            return Err(CodeError::Reject(
                "ternary test must be bool (no truthiness)".to_owned(),
            ));
        }
        let nested_indent = format!("{ind}    ");
        let (then_block, then_ty) = self.sub(body, &nested_indent)?;
        let (else_block, else_ty) = self.sub(orelse, &nested_indent)?;
        if then_ty != else_ty {
            return Err(CodeError::Reject("ternary branch types differ".to_owned()));
        }
        let term = format!("(if {condition} then {then_block}\n{ind}  else {else_block})");
        let name = self.bind(&term, ind);
        Ok((name, then_ty))
    }

    fn expr_call(
        &mut self,
        func: &Expr,
        args: &[Expr],
        keywords: &[ast::Keyword],
        ind: &str,
    ) -> Result<(String, &'static str)> {
        let Expr::Name(name) = func else {
            return Err(CodeError::Reject("expression not allowed: Call".to_owned()));
        };
        if !keywords.is_empty() {
            return Err(CodeError::Reject("expression not allowed: Call".to_owned()));
        }
        if self.env.contains_key(name) || self.consts.contains_key(name) {
            return Err(CodeError::Reject(format!(
                "{} shadows a builtin",
                python_repr_str(name)
            )));
        }
        let mut translated = Vec::new();
        for arg in args {
            translated.push(self.expr(arg, ind)?);
        }
        if translated.iter().any(|(_, ty)| *ty != "Int") {
            return Err(CodeError::Reject(format!("{name}() on non-int")));
        }
        let values: Vec<String> = translated.into_iter().map(|(value, _)| value).collect();
        let count = values.len();
        if name == "abs"
            && count == 1
            && let Some(value) = values.first()
        {
            return Ok((format!("(Py.abs {value})"), "Int"));
        }
        if (name == "min" || name == "max") && count >= 2 {
            let mut iter = values.iter();
            let Some(first) = iter.next() else {
                return Err(CodeError::Reject(format!(
                    "call not whitelisted: {name}/{count}"
                )));
            };
            let mut accumulator = (*first).clone();
            for value in iter {
                accumulator = format!("({name} {accumulator} {value})");
            }
            return Ok((accumulator, "Int"));
        }
        Err(CodeError::Reject(format!(
            "call not whitelisted: {name}/{count}"
        )))
    }
}

fn annotation_type(annotation: Option<&Expr>) -> Result<&'static str> {
    match annotation {
        Some(Expr::Name(name)) if name == "int" => Ok("Int"),
        Some(Expr::Name(name)) if name == "bool" => Ok("Bool"),
        Some(expr) => Err(CodeError::Reject(format!(
            "unsupported annotation: {}",
            unparse(expr)
        ))),
        None => Err(CodeError::Reject("unsupported annotation: None".to_owned())),
    }
}

fn lean_var(name: &str) -> Result<String> {
    let mut characters = name.chars();
    let valid_start = match characters.next() {
        Some(character) => character == '_' || character.is_ascii_alphabetic(),
        None => false,
    };
    let valid_rest =
        characters.all(|character| character == '_' || character.is_ascii_alphanumeric());
    if !(valid_start && valid_rest) {
        return Err(CodeError::Reject(format!(
            "identifier not allowed: {}",
            python_repr_str(name)
        )));
    }
    Ok(format!("v_{name}"))
}

fn ends_with_return(body: &[Stmt]) -> bool {
    match body.last() {
        Some(Stmt::Return(_)) => true,
        Some(Stmt::If { body, orelse, .. }) => {
            !orelse.is_empty() && ends_with_return(body) && ends_with_return(orelse)
        }
        _ => false,
    }
}

fn compare_symbol(op: CompareOp) -> Option<&'static str> {
    match op {
        CompareOp::Lt => Some("<"),
        CompareOp::LtE => Some("≤"),
        CompareOp::Gt => Some(">"),
        CompareOp::GtE => Some("≥"),
        CompareOp::Eq => Some("="),
        CompareOp::NotEq => Some("≠"),
        CompareOp::Is | CompareOp::IsNot | CompareOp::In | CompareOp::NotIn => None,
    }
}

fn binop_symbol(op: BinOpKind) -> &'static str {
    match op {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mult => "*",
        BinOpKind::FloorDiv => "//",
        BinOpKind::Mod => "%",
        BinOpKind::Pow => "**",
        BinOpKind::Div => "/",
        BinOpKind::MatMult => "@",
        BinOpKind::LShift => "<<",
        BinOpKind::RShift => ">>",
        BinOpKind::BitAnd => "&",
        BinOpKind::BitXor => "^",
        BinOpKind::BitOr => "|",
    }
}

fn compare_unparse_symbol(op: CompareOp) -> &'static str {
    match op {
        CompareOp::Lt => "<",
        CompareOp::LtE => "<=",
        CompareOp::Gt => ">",
        CompareOp::GtE => ">=",
        CompareOp::Eq => "==",
        CompareOp::NotEq => "!=",
        CompareOp::Is => "is",
        CompareOp::IsNot => "is not",
        CompareOp::In => "in",
        CompareOp::NotIn => "not in",
    }
}

fn unparse(expr: &Expr) -> String {
    match expr {
        Expr::Constant(constant) => match constant {
            Constant::Bool(true) => "True".to_owned(),
            Constant::Bool(false) => "False".to_owned(),
            Constant::Int(value) => value.to_string(),
            Constant::Float(value) => python_float_repr(*value),
            Constant::Str(value) => python_repr_str(value),
            Constant::Bytes(value) => python_repr_bytes(value),
            Constant::None => "None".to_owned(),
            Constant::Ellipsis => "...".to_owned(),
        },
        Expr::Name(name) => name.clone(),
        Expr::Unary { op, operand } => match op {
            UnaryOp::Not => format!("not {}", unparse(operand)),
            UnaryOp::USub => format!("-{}", unparse(operand)),
            UnaryOp::UAdd => format!("+{}", unparse(operand)),
            UnaryOp::Invert => format!("~{}", unparse(operand)),
        },
        Expr::BinOp { left, op, right } => {
            format!("{} {} {}", unparse(left), binop_symbol(*op), unparse(right))
        }
        Expr::BoolOp { op, values } => {
            let word = match op {
                BoolOpKind::And => " and ",
                BoolOpKind::Or => " or ",
            };
            values.iter().map(unparse).collect::<Vec<_>>().join(word)
        }
        Expr::Compare {
            left,
            ops,
            comparators,
        } => {
            let mut text = unparse(left);
            for (op, comparator) in ops.iter().zip(comparators.iter()) {
                text.push(' ');
                text.push_str(compare_unparse_symbol(*op));
                text.push(' ');
                text.push_str(&unparse(comparator));
            }
            text
        }
        Expr::Call { func, args, .. } => {
            let arguments = args.iter().map(unparse).collect::<Vec<_>>().join(", ");
            format!("{}({arguments})", unparse(func))
        }
        Expr::IfExp { test, body, orelse } => format!(
            "{} if {} else {}",
            unparse(body),
            unparse(test),
            unparse(orelse)
        ),
        Expr::Attribute { value, attr } => format!("{}.{attr}", unparse(value)),
        Expr::Subscript { value, slice } => unparse_subscript(value, slice),
        Expr::Slice { lower, upper, step } => {
            unparse_slice(lower.as_deref(), upper.as_deref(), step.as_deref())
        }
        Expr::Starred(value) => format!("*{}", unparse(value)),
        Expr::List(items) => unparse_sequence(items, "[", "]", false),
        Expr::Tuple(items) => unparse_sequence(items, "(", ")", true),
        Expr::Set(items) => unparse_sequence(items, "{", "}", false),
        Expr::Dict(entries) => {
            let parts = entries
                .iter()
                .map(|(key, value)| match key {
                    Some(key) => format!("{}: {}", unparse(key), unparse(value)),
                    None => format!("**{}", unparse(value)),
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{parts}}}")
        }
        Expr::Lambda { body, .. } => format!("lambda: {}", unparse(body)),
        Expr::Await(value) => format!("await {}", unparse(value)),
        Expr::Yield { value, from } => match value {
            Some(value) if *from => format!("yield from {}", unparse(value)),
            Some(value) => format!("yield {}", unparse(value)),
            None => "yield".to_owned(),
        },
        Expr::Named { target, value } => {
            format!("{} := {}", unparse(target), unparse(value))
        }
        Expr::ListComp { .. }
        | Expr::SetComp { .. }
        | Expr::DictComp { .. }
        | Expr::GeneratorExp { .. }
        | Expr::JoinedStr => ast::expr_type_name(expr).to_owned(),
    }
}

fn unparse_subscript(value: &Expr, slice: &Expr) -> String {
    let rendered = match slice {
        Expr::Tuple(items) if items.is_empty() => "()".to_owned(),
        Expr::Tuple(items) => {
            let joined = items.iter().map(unparse).collect::<Vec<_>>().join(", ");
            if items.len() == 1 {
                format!("{joined},")
            } else {
                joined
            }
        }
        other => unparse(other),
    };
    format!("{}[{rendered}]", unparse(value))
}

fn unparse_slice(lower: Option<&Expr>, upper: Option<&Expr>, step: Option<&Expr>) -> String {
    let lower = lower.map_or_else(String::new, unparse);
    let upper = upper.map_or_else(String::new, unparse);
    match step {
        Some(step) => format!("{lower}:{upper}:{}", unparse(step)),
        None => format!("{lower}:{upper}"),
    }
}

fn unparse_sequence(items: &[Expr], open: &str, close: &str, singleton_comma: bool) -> String {
    let joined = items.iter().map(unparse).collect::<Vec<_>>().join(", ");
    if singleton_comma && items.len() == 1 {
        format!("{open}{joined},{close}")
    } else {
        format!("{open}{joined}{close}")
    }
}

fn has_header_colon(tokens: &[Token], start: usize) -> bool {
    find_header_colon(tokens, start).is_some()
}

fn find_header_colon(tokens: &[Token], start: usize) -> Option<usize> {
    let mut depth = 0_usize;
    let mut index = start;
    while index < tokens.len() {
        match &tokens[index].kind {
            TokenKind::Op(op) if matches!(*op, "(" | "[" | "{") => {
                depth = depth.saturating_add(1);
            }
            TokenKind::Op(op) if matches!(*op, ")" | "]" | "}") => {
                depth = depth.saturating_sub(1);
            }
            TokenKind::Op(":") if depth == 0 => return Some(index),
            TokenKind::Newline | TokenKind::Eof if depth == 0 => return None,
            _ => {}
        }
        index += 1;
    }
    None
}

fn skip_to_newline(tokens: &[Token], start: usize) -> usize {
    let mut index = start;
    while index < tokens.len() {
        if matches!(tokens[index].kind, TokenKind::Newline | TokenKind::Eof) {
            break;
        }
        index += 1;
    }
    index
}

fn skip_simple_tokens(tokens: &[Token], start: usize) -> usize {
    let mut index = start;
    while index < tokens.len() {
        if matches!(tokens[index].kind, TokenKind::Newline | TokenKind::Eof) {
            if matches!(tokens[index].kind, TokenKind::Newline) {
                index += 1;
            }
            break;
        }
        index += 1;
    }
    index
}

fn skip_compound(tokens: &[Token], start: usize) -> Result<usize> {
    let Some(colon) = find_header_colon(tokens, start) else {
        return Ok(skip_simple_tokens(tokens, start));
    };
    let (mut next, _) = scan_suite_block(tokens, colon + 1)?;
    loop {
        let clause = tokens
            .get(next)
            .map(|token| &token.kind)
            .is_some_and(|kind| {
                matches!(
                    kind,
                    TokenKind::Keyword(keyword)
                        if matches!(
                            *keyword,
                            Keyword::Elif | Keyword::Else | Keyword::Except | Keyword::Finally
                        )
                )
            });
        if !clause {
            break;
        }
        let Some(clause_colon) = find_header_colon(tokens, next) else {
            break;
        };
        let (following, _) = scan_suite_block(tokens, clause_colon + 1)?;
        next = following;
    }
    Ok(next)
}

fn scan_function_span(tokens: &[Token], def_index: usize) -> Result<(usize, usize)> {
    let colon = find_header_colon(tokens, def_index)
        .ok_or_else(|| CodeError::Syntax("expected ':' in function definition".to_owned()))?;
    scan_suite_block(tokens, colon + 1)
}

fn scan_suite_block(tokens: &[Token], after_colon: usize) -> Result<(usize, usize)> {
    let mut index = after_colon;
    let mut last_end = after_colon
        .checked_sub(1)
        .and_then(|i| tokens.get(i))
        .map_or(0, |token| token.end);
    if matches!(
        tokens.get(index).map(|token| &token.kind),
        Some(TokenKind::Newline)
    ) {
        index += 1;
        while matches!(
            tokens.get(index).map(|token| &token.kind),
            Some(TokenKind::Newline)
        ) {
            index += 1;
        }
        if !matches!(
            tokens.get(index).map(|token| &token.kind),
            Some(TokenKind::Indent)
        ) {
            return Err(CodeError::Syntax("expected an indented block".to_owned()));
        }
        index += 1;
        let mut depth = 1_usize;
        while index < tokens.len() {
            let Some(token) = tokens.get(index) else {
                break;
            };
            match &token.kind {
                TokenKind::Indent => {
                    depth = depth.saturating_add(1);
                    index += 1;
                }
                TokenKind::Dedent => {
                    depth = depth.saturating_sub(1);
                    index += 1;
                    if depth == 0 {
                        break;
                    }
                }
                TokenKind::Eof => {
                    index += 1;
                    break;
                }
                TokenKind::Newline => index += 1,
                _ => {
                    last_end = token.end;
                    index += 1;
                }
            }
        }
        return Ok((index, last_end));
    }
    while index < tokens.len() {
        let Some(token) = tokens.get(index) else {
            break;
        };
        match &token.kind {
            TokenKind::Newline => {
                index += 1;
                break;
            }
            TokenKind::Eof => break,
            TokenKind::Indent | TokenKind::Dedent => index += 1,
            _ => {
                last_end = token.end;
                index += 1;
            }
        }
    }
    Ok((index, last_end))
}

fn split_simple_line(tokens: &[Token], start: usize) -> (Vec<(usize, usize)>, usize) {
    let mut ranges = Vec::new();
    let mut slice_start = start;
    let mut index = start;
    let mut depth = 0_usize;
    while index < tokens.len() {
        let Some(token) = tokens.get(index) else {
            break;
        };
        match &token.kind {
            TokenKind::Newline if depth == 0 => {
                if index > slice_start {
                    ranges.push((slice_start, index));
                }
                return (ranges, index + 1);
            }
            TokenKind::Eof | TokenKind::Indent | TokenKind::Dedent if depth == 0 => {
                if index > slice_start {
                    ranges.push((slice_start, index));
                }
                return (ranges, index);
            }
            TokenKind::Op(op) if matches!(*op, "(" | "[" | "{") => {
                depth = depth.saturating_add(1);
                index += 1;
            }
            TokenKind::Op(op) if matches!(*op, ")" | "]" | "}") => {
                depth = depth.saturating_sub(1);
                index += 1;
            }
            TokenKind::Op(";") if depth == 0 => {
                if index > slice_start {
                    ranges.push((slice_start, index));
                }
                index += 1;
                slice_start = index;
            }
            _ => index += 1,
        }
    }
    if index > slice_start {
        ranges.push((slice_start, index));
    }
    (ranges, index)
}

fn parse_int_assignment(tokens: &[Token]) -> Option<(String, BigInt)> {
    if tokens.len() < 3 {
        return None;
    }
    let Some(TokenKind::Name(value)) = tokens.first().map(|token| &token.kind) else {
        return None;
    };
    let name = value.clone();
    if !matches!(
        tokens.get(1).map(|token| &token.kind),
        Some(TokenKind::Op("="))
    ) {
        return None;
    }
    let mut value_tokens = tokens.get(2..)?;
    loop {
        let first = value_tokens.first().map(|token| &token.kind);
        let last = value_tokens.last().map(|token| &token.kind);
        if matches!(first, Some(TokenKind::Op("(")))
            && matches!(last, Some(TokenKind::Op(")")))
            && parens_enclose_all(value_tokens)
            && value_tokens.len() >= 2
        {
            value_tokens = &value_tokens[1..value_tokens.len() - 1];
        } else {
            break;
        }
    }
    if value_tokens.len() == 1
        && let TokenKind::Int(value) = &value_tokens[0].kind
    {
        return Some((name, value.clone()));
    }
    None
}

fn parens_enclose_all(tokens: &[Token]) -> bool {
    let mut depth = 0_i64;
    for (index, token) in tokens.iter().enumerate() {
        match &token.kind {
            TokenKind::Op("(") => depth = depth.saturating_add(1),
            TokenKind::Op(")") => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
                if depth == 0 && index + 1 < tokens.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}
