//! Restricted syntax tree used by the bridge translator and its node filter.

use std::collections::VecDeque;

use num_bigint::BigInt;

/// One top-level or nested function definition.
#[derive(Clone, Debug)]
pub(crate) struct FunctionDef {
    pub name: String,
    pub args: Arguments,
    pub body: Vec<Stmt>,
    pub decorators: Vec<Expr>,
    pub returns: Option<Expr>,
    pub has_type_params: bool,
}

/// Parameter lists for a function definition.
#[derive(Clone, Debug, Default)]
pub(crate) struct Arguments {
    pub posonlyargs: Vec<Arg>,
    pub args: Vec<Arg>,
    pub vararg: Option<Arg>,
    pub kwonlyargs: Vec<Arg>,
    pub kw_defaults: Vec<Option<Expr>>,
    pub kwarg: Option<Arg>,
    pub defaults: Vec<Expr>,
}

/// One annotated or unannotated parameter.
#[derive(Clone, Debug)]
pub(crate) struct Arg {
    pub name: String,
    pub annotation: Option<Expr>,
}

/// Constant literal values.
#[derive(Clone, Debug)]
pub(crate) enum Constant {
    Bool(bool),
    Int(BigInt),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    None,
    Ellipsis,
}

/// Unary operator kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    USub,
    UAdd,
    Not,
    Invert,
}

impl UnaryOp {
    /// Return the reference node type name.
    pub(crate) fn type_name(self) -> &'static str {
        match self {
            Self::USub => "USub",
            Self::UAdd => "UAdd",
            Self::Not => "Not",
            Self::Invert => "Invert",
        }
    }
}

/// Binary operator kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinOpKind {
    Add,
    Sub,
    Mult,
    FloorDiv,
    Mod,
    Pow,
    Div,
    MatMult,
    LShift,
    RShift,
    BitAnd,
    BitXor,
    BitOr,
}

impl BinOpKind {
    /// Return the reference node type name.
    pub(crate) fn type_name(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mult => "Mult",
            Self::FloorDiv => "FloorDiv",
            Self::Mod => "Mod",
            Self::Pow => "Pow",
            Self::Div => "Div",
            Self::MatMult => "MatMult",
            Self::LShift => "LShift",
            Self::RShift => "RShift",
            Self::BitAnd => "BitAnd",
            Self::BitXor => "BitXor",
            Self::BitOr => "BitOr",
        }
    }
}

/// Comparison operator kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompareOp {
    Lt,
    LtE,
    Gt,
    GtE,
    Eq,
    NotEq,
    Is,
    IsNot,
    In,
    NotIn,
}

/// Boolean operator kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoolOpKind {
    And,
    Or,
}

/// One keyword argument in a call or class definition.
#[derive(Clone, Debug)]
pub(crate) struct Keyword {
    pub value: Expr,
}

/// One comprehension clause.
#[derive(Clone, Debug)]
pub(crate) struct Comprehension {
    pub target: Expr,
    pub iter: Expr,
    pub ifs: Vec<Expr>,
}

/// Expression nodes in the restricted syntax tree.
#[derive(Clone, Debug)]
pub(crate) enum Expr {
    Constant(Constant),
    Name(String),
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    BoolOp {
        op: BoolOpKind,
        values: Vec<Expr>,
    },
    BinOp {
        left: Box<Expr>,
        op: BinOpKind,
        right: Box<Expr>,
    },
    Compare {
        left: Box<Expr>,
        ops: Vec<CompareOp>,
        comparators: Vec<Expr>,
    },
    Call {
        func: Box<Expr>,
        args: Vec<Expr>,
        keywords: Vec<Keyword>,
    },
    IfExp {
        test: Box<Expr>,
        body: Box<Expr>,
        orelse: Box<Expr>,
    },
    Attribute {
        value: Box<Expr>,
        attr: String,
    },
    Subscript {
        value: Box<Expr>,
        slice: Box<Expr>,
    },
    Slice {
        lower: Option<Box<Expr>>,
        upper: Option<Box<Expr>>,
        step: Option<Box<Expr>>,
    },
    Starred(Box<Expr>),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Set(Vec<Expr>),
    Dict(Vec<(Option<Expr>, Expr)>),
    ListComp {
        element: Box<Expr>,
        generators: Vec<Comprehension>,
    },
    SetComp {
        element: Box<Expr>,
        generators: Vec<Comprehension>,
    },
    DictComp {
        key: Box<Expr>,
        value: Box<Expr>,
        generators: Vec<Comprehension>,
    },
    GeneratorExp {
        element: Box<Expr>,
        generators: Vec<Comprehension>,
    },
    Lambda {
        defaults: Vec<Expr>,
        body: Box<Expr>,
    },
    Named {
        target: Box<Expr>,
        value: Box<Expr>,
    },
    Await(Box<Expr>),
    Yield {
        value: Option<Box<Expr>>,
        from: bool,
    },
    JoinedStr,
}

/// Statement nodes in the restricted syntax tree.
#[derive(Clone, Debug)]
pub(crate) enum Stmt {
    FunctionDef(Box<FunctionDef>),
    AsyncFunctionDef(Box<FunctionDef>),
    Expr(Expr),
    Assign {
        targets: Vec<Expr>,
        value: Expr,
    },
    AnnAssign {
        target: Expr,
        annotation: Expr,
        value: Option<Expr>,
    },
    AugAssign {
        target: Expr,
        op: BinOpKind,
        value: Expr,
    },
    Return(Option<Expr>),
    Assert {
        test: Expr,
        msg: Option<Expr>,
    },
    If {
        test: Expr,
        body: Vec<Stmt>,
        orelse: Vec<Stmt>,
    },
    Pass,
    Banned {
        name: &'static str,
    },
    Unsupported {
        name: &'static str,
    },
}

/// Return the reference node type name for an expression.
pub(crate) fn expr_type_name(expr: &Expr) -> &'static str {
    match expr {
        Expr::Constant(_) => "Constant",
        Expr::Name(_) => "Name",
        Expr::Unary { .. } => "UnaryOp",
        Expr::BoolOp { .. } => "BoolOp",
        Expr::BinOp { .. } => "BinOp",
        Expr::Compare { .. } => "Compare",
        Expr::Call { .. } => "Call",
        Expr::IfExp { .. } => "IfExp",
        Expr::Attribute { .. } => "Attribute",
        Expr::Subscript { .. } => "Subscript",
        Expr::Slice { .. } => "Slice",
        Expr::Starred(_) => "Starred",
        Expr::List(_) => "List",
        Expr::Tuple(_) => "Tuple",
        Expr::Set(_) => "Set",
        Expr::Dict(_) => "Dict",
        Expr::ListComp { .. } => "ListComp",
        Expr::SetComp { .. } => "SetComp",
        Expr::DictComp { .. } => "DictComp",
        Expr::GeneratorExp { .. } => "GeneratorExp",
        Expr::Lambda { .. } => "Lambda",
        Expr::Named { .. } => "NamedExpr",
        Expr::Await(_) => "Await",
        Expr::Yield { from: false, .. } => "Yield",
        Expr::Yield { from: true, .. } => "YieldFrom",
        Expr::JoinedStr => "JoinedStr",
    }
}

/// Return the reference node type name for a statement.
pub(crate) fn stmt_type_name(stmt: &Stmt) -> &'static str {
    match stmt {
        Stmt::FunctionDef(_) => "FunctionDef",
        Stmt::AsyncFunctionDef(_) => "AsyncFunctionDef",
        Stmt::Expr(_) => "Expr",
        Stmt::Assign { .. } => "Assign",
        Stmt::AnnAssign { .. } => "AnnAssign",
        Stmt::AugAssign { .. } => "AugAssign",
        Stmt::Return(_) => "Return",
        Stmt::Assert { .. } => "Assert",
        Stmt::If { .. } => "If",
        Stmt::Pass => "Pass",
        Stmt::Banned { name } | Stmt::Unsupported { name } => name,
    }
}

/// Return whether a node type name is rejected by the closed whitelist.
fn is_banned(name: &str) -> bool {
    matches!(
        name,
        "While"
            | "For"
            | "AsyncFor"
            | "Lambda"
            | "FunctionDef"
            | "AsyncFunctionDef"
            | "ClassDef"
            | "Global"
            | "Nonlocal"
            | "Try"
            | "With"
            | "AsyncWith"
            | "Import"
            | "ImportFrom"
            | "Attribute"
            | "Starred"
            | "Yield"
            | "YieldFrom"
            | "Await"
            | "ListComp"
            | "SetComp"
            | "DictComp"
            | "GeneratorExp"
            | "Slice"
            | "Subscript"
            | "NamedExpr"
            | "JoinedStr"
            | "Delete"
            | "Raise"
            | "Match"
    )
}

enum WalkItem<'a> {
    Arguments(&'a Arguments),
    Arg(&'a Arg),
    Stmt(&'a Stmt),
    Expr(&'a Expr),
    Keyword(&'a Keyword),
    Comprehension(&'a Comprehension),
}

impl WalkItem<'_> {
    fn type_name(&self) -> &'static str {
        match self {
            Self::Arguments(_) => "arguments",
            Self::Arg(_) => "arg",
            Self::Stmt(stmt) => stmt_type_name(stmt),
            Self::Expr(expr) => expr_type_name(expr),
            Self::Keyword(_) => "keyword",
            Self::Comprehension(_) => "comprehension",
        }
    }
}

/// Find the first banned node type in breadth-first traversal order.
pub(crate) fn banned_node(function: &FunctionDef) -> Option<&'static str> {
    let mut queue: VecDeque<WalkItem<'_>> = VecDeque::new();
    queue.push_back(WalkItem::Arguments(&function.args));
    for statement in &function.body {
        queue.push_back(WalkItem::Stmt(statement));
    }
    for decorator in &function.decorators {
        queue.push_back(WalkItem::Expr(decorator));
    }
    if let Some(returns) = &function.returns {
        queue.push_back(WalkItem::Expr(returns));
    }
    while let Some(item) = queue.pop_front() {
        let name = item.type_name();
        if is_banned(name) {
            return Some(name);
        }
        push_children(&item, &mut queue);
    }
    None
}

/// Enqueue the child nodes of one walk item in field order.
fn push_children<'a>(item: &WalkItem<'a>, queue: &mut VecDeque<WalkItem<'a>>) {
    match *item {
        WalkItem::Arguments(arguments) => push_arguments(arguments, queue),
        WalkItem::Arg(arg) => {
            if let Some(annotation) = &arg.annotation {
                queue.push_back(WalkItem::Expr(annotation));
            }
        }
        WalkItem::Keyword(keyword) => queue.push_back(WalkItem::Expr(&keyword.value)),
        WalkItem::Comprehension(comprehension) => {
            queue.push_back(WalkItem::Expr(&comprehension.target));
            queue.push_back(WalkItem::Expr(&comprehension.iter));
            for condition in &comprehension.ifs {
                queue.push_back(WalkItem::Expr(condition));
            }
        }
        WalkItem::Stmt(statement) => push_stmt_children(statement, queue),
        WalkItem::Expr(expr) => push_expr_children(expr, queue),
    }
}

/// Enqueue argument nodes in reference field order.
fn push_arguments<'a>(arguments: &'a Arguments, queue: &mut VecDeque<WalkItem<'a>>) {
    for arg in &arguments.posonlyargs {
        queue.push_back(WalkItem::Arg(arg));
    }
    for arg in &arguments.args {
        queue.push_back(WalkItem::Arg(arg));
    }
    if let Some(arg) = &arguments.vararg {
        queue.push_back(WalkItem::Arg(arg));
    }
    for arg in &arguments.kwonlyargs {
        queue.push_back(WalkItem::Arg(arg));
    }
    for default in arguments.kw_defaults.iter().flatten() {
        queue.push_back(WalkItem::Expr(default));
    }
    if let Some(arg) = &arguments.kwarg {
        queue.push_back(WalkItem::Arg(arg));
    }
    for default in &arguments.defaults {
        queue.push_back(WalkItem::Expr(default));
    }
}

/// Enqueue statement children in reference field order.
fn push_stmt_children<'a>(statement: &'a Stmt, queue: &mut VecDeque<WalkItem<'a>>) {
    match statement {
        Stmt::Expr(value) => queue.push_back(WalkItem::Expr(value)),
        Stmt::Assign { targets, value } => {
            for target in targets {
                queue.push_back(WalkItem::Expr(target));
            }
            queue.push_back(WalkItem::Expr(value));
        }
        Stmt::AnnAssign {
            target,
            annotation,
            value,
        } => {
            queue.push_back(WalkItem::Expr(target));
            queue.push_back(WalkItem::Expr(annotation));
            if let Some(value) = value {
                queue.push_back(WalkItem::Expr(value));
            }
        }
        Stmt::AugAssign { target, value, .. } => {
            queue.push_back(WalkItem::Expr(target));
            queue.push_back(WalkItem::Expr(value));
        }
        Stmt::Return(value) => {
            if let Some(value) = value {
                queue.push_back(WalkItem::Expr(value));
            }
        }
        Stmt::Assert { test, msg } => {
            queue.push_back(WalkItem::Expr(test));
            if let Some(msg) = msg {
                queue.push_back(WalkItem::Expr(msg));
            }
        }
        Stmt::If { test, body, orelse } => {
            queue.push_back(WalkItem::Expr(test));
            for statement in body {
                queue.push_back(WalkItem::Stmt(statement));
            }
            for statement in orelse {
                queue.push_back(WalkItem::Stmt(statement));
            }
        }
        Stmt::FunctionDef(function) | Stmt::AsyncFunctionDef(function) => {
            queue.push_back(WalkItem::Arguments(&function.args));
            for statement in &function.body {
                queue.push_back(WalkItem::Stmt(statement));
            }
            for decorator in &function.decorators {
                queue.push_back(WalkItem::Expr(decorator));
            }
            if let Some(returns) = &function.returns {
                queue.push_back(WalkItem::Expr(returns));
            }
        }
        Stmt::Pass | Stmt::Banned { .. } | Stmt::Unsupported { .. } => {}
    }
}

/// Enqueue expression children in reference field order.
fn push_expr_children<'a>(expr: &'a Expr, queue: &mut VecDeque<WalkItem<'a>>) {
    match expr {
        Expr::Constant(_) | Expr::Name(_) | Expr::JoinedStr => {}
        Expr::Unary { operand, .. } | Expr::Await(operand) | Expr::Starred(operand) => {
            queue.push_back(WalkItem::Expr(operand));
        }
        Expr::BoolOp { values, .. }
        | Expr::List(values)
        | Expr::Tuple(values)
        | Expr::Set(values) => {
            for value in values {
                queue.push_back(WalkItem::Expr(value));
            }
        }
        Expr::BinOp { left, right, .. } => {
            queue.push_back(WalkItem::Expr(left));
            queue.push_back(WalkItem::Expr(right));
        }
        Expr::Compare {
            left, comparators, ..
        } => {
            queue.push_back(WalkItem::Expr(left));
            for comparator in comparators {
                queue.push_back(WalkItem::Expr(comparator));
            }
        }
        Expr::Call {
            func,
            args,
            keywords,
        } => {
            queue.push_back(WalkItem::Expr(func));
            for arg in args {
                queue.push_back(WalkItem::Expr(arg));
            }
            for keyword in keywords {
                queue.push_back(WalkItem::Keyword(keyword));
            }
        }
        Expr::IfExp { test, body, orelse } => {
            queue.push_back(WalkItem::Expr(test));
            queue.push_back(WalkItem::Expr(body));
            queue.push_back(WalkItem::Expr(orelse));
        }
        Expr::Attribute { value, .. } => queue.push_back(WalkItem::Expr(value)),
        Expr::Subscript { value, slice } => {
            queue.push_back(WalkItem::Expr(value));
            queue.push_back(WalkItem::Expr(slice));
        }
        Expr::Slice { lower, upper, step } => {
            if let Some(lower) = lower {
                queue.push_back(WalkItem::Expr(lower));
            }
            if let Some(upper) = upper {
                queue.push_back(WalkItem::Expr(upper));
            }
            if let Some(step) = step {
                queue.push_back(WalkItem::Expr(step));
            }
        }
        Expr::Dict(entries) => {
            for (key, _) in entries {
                if let Some(key) = key {
                    queue.push_back(WalkItem::Expr(key));
                }
            }
            for (_, value) in entries {
                queue.push_back(WalkItem::Expr(value));
            }
        }
        Expr::ListComp {
            element,
            generators,
        }
        | Expr::SetComp {
            element,
            generators,
        }
        | Expr::GeneratorExp {
            element,
            generators,
        } => {
            queue.push_back(WalkItem::Expr(element));
            for generator in generators {
                queue.push_back(WalkItem::Comprehension(generator));
            }
        }
        Expr::DictComp {
            key,
            value,
            generators,
        } => {
            queue.push_back(WalkItem::Expr(key));
            queue.push_back(WalkItem::Expr(value));
            for generator in generators {
                queue.push_back(WalkItem::Comprehension(generator));
            }
        }
        Expr::Lambda { defaults, body } => {
            for default in defaults {
                queue.push_back(WalkItem::Expr(default));
            }
            queue.push_back(WalkItem::Expr(body));
        }
        Expr::Named { target, value } => {
            queue.push_back(WalkItem::Expr(target));
            queue.push_back(WalkItem::Expr(value));
        }
        Expr::Yield { value, .. } => {
            if let Some(value) = value {
                queue.push_back(WalkItem::Expr(value));
            }
        }
    }
}
