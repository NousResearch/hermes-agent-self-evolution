"""Verified restricted-integer bridge: Python ``def`` -> Lean 4, plus an equivalence checker.

Pure stdlib, deterministic and fail-closed. The input is only ever ``ast.parse``d for
translation; anything outside the whitelist raises :class:`Reject` (no silent no-ops).

Subset (int/bool only, loop-free):
  * ``def f(a: int, b: bool, ...) -> int|bool:`` (plain positional annotated params)
  * statements: ``x = e``, ``x op= e`` (+ - * // %), ``if/elif/else``, ``return e``,
    ``assert e`` (modelled as AssertionError; see limits: ``python -O`` strips it), docstring
  * expressions: int/bool literals, names, module-level int constants (inlined),
    ``+ - * // %``, ``e ** k`` (literal 0 <= k <= 64), unary ``-``/``not``, one comparison,
    ``and``/``or`` on bools (short-circuit kept), ``x if c else y``, ``min``/``max`` (2+ int
    args), ``abs``.
  * rejected: loops, comprehensions, calls to anything else, attributes, floats, strings,
    chained comparisons, truthiness of ints, names first bound inside a branch and used after.

Semantics: Python ``int`` -> Lean ``Int`` (unbounded), ``bool`` -> ``Bool``; every function
returns ``Except PyErr τ`` so equality also proves identical ZeroDivision/Assertion behaviour.
``//``/``%`` are ``Int.fdiv``/``Int.fmod`` (floor semantics) behind an explicit zero check; a
positive literal divisor uses ``/``/``%`` (Euclidean), justified by kernel-checked prelude lemmas.

Equivalence pipeline (``check``): translate -> differential (CPython vs executable Lean on the
same random inputs; any CPython != Lean is a BRIDGE_MISMATCH and stops) -> REFUTED with a
CPython counterexample also confirmed by the Lean kernel (``decide``) -> else closed proof
templates -> VERIFIED only if Lean exits 0 with no errors and the positioned
``#print axioms`` message lists only {propext, Classical.choice, Quot.sound}.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "int_bridge/1"
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
DEFAULT_LEAN = Path(shutil.which("lean") or "/nonexistent/lean")
MAX_POW = 64

PRELUDE = r'''
set_option linter.unusedSimpArgs false

inductive PyErr where
  | zeroDiv | assertion
  deriving Repr, DecidableEq

deriving instance DecidableEq for Except

namespace Py
/-- Python `//` (floor division). -/
def floordiv (a b : Int) : Except PyErr Int :=
  if b = 0 then .error .zeroDiv else .ok (Int.fdiv a b)
/-- Python `%` (sign of divisor). -/
def mod (a b : Int) : Except PyErr Int :=
  if b = 0 then .error .zeroDiv else .ok (Int.fmod a b)
/-- Python `abs` on int. -/
def abs (a : Int) : Int := if a < 0 then -a else a
/-- Justifies translating `a // c` for a positive literal `c` to Euclidean `a / c`. -/
theorem floordiv_lit (a : Int) (c : Nat) (h : 0 < c) : floordiv a c = .ok (a / c) := by
  have h1 : ¬ c = 0 := by omega
  have h2 : (0 : Int) ≤ c := by omega
  simp [floordiv, h1, Int.fdiv_eq_ediv, h2]
/-- Justifies translating `a % c` for a positive literal `c` to Euclidean `a % c`. -/
theorem mod_lit (a : Int) (c : Nat) (h : 0 < c) : mod a c = .ok (a % c) := by
  have h1 : ¬ c = 0 := by omega
  have h2 : (0 : Int) ≤ c := by omega
  simp [mod, h1, Int.fmod_eq_emod, h2]
def showI : Except PyErr Int → String
  | .ok v => s!"ok {v}" | .error .zeroDiv => "err zeroDiv" | .error .assertion => "err assertion"
def showB : Except PyErr Bool → String
  | .ok v => s!"ok {if v then "True" else "False"}"
  | .error .zeroDiv => "err zeroDiv" | .error .assertion => "err assertion"
end Py
'''.strip()


def prelude_guards() -> str:
    """Builtin models #guard-checked against CPython values computed now (sign combinations)."""
    out = []
    for a in (-7, -6, -1, 0, 1, 3, 8, 10**20 + 1, -(10**20) - 3):
        for b in (-3, -1, 1, 4, 7):
            out.append(f"#guard Py.floordiv ({a}) ({b}) = .ok ({a // b})")
            out.append(f"#guard Py.mod ({a}) ({b}) = .ok ({a % b})")
        out.append(f"#guard Py.abs ({a}) = {abs(a)}")
    out.append("#guard Py.floordiv 5 0 = .error .zeroDiv")
    out.append("#guard Py.mod 5 0 = .error .zeroDiv")
    return "\n".join(out)


class Reject(Exception):
    """Input is outside the whitelisted subset; translation fails closed."""


TYPES = {"int": "Int", "bool": "Bool"}
_BANNED_NODES = (ast.While, ast.For, ast.AsyncFor, ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef,
                 ast.ClassDef, ast.Global, ast.Nonlocal, ast.Try, ast.With, ast.AsyncWith,
                 ast.Import, ast.ImportFrom, ast.Attribute, ast.Starred, ast.Yield, ast.YieldFrom,
                 ast.Await, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Slice,
                 ast.Subscript, ast.NamedExpr, ast.JoinedStr, ast.Delete, ast.Raise, ast.Match)


def _ty(node) -> str:
    if isinstance(node, ast.Name) and node.id in TYPES:
        return TYPES[node.id]
    raise Reject(f"unsupported annotation: {ast.unparse(node) if node else None}")


def _v(name: str) -> str:
    if not (name.isidentifier() and name.isascii()):
        raise Reject(f"identifier not allowed: {name!r}")
    return "v_" + name  # prefix: no clash with Lean keywords or prelude names


class _Fn:
    def __init__(self, fn: ast.FunctionDef, lean_name: str, consts: dict[str, int]):
        self.fn, self.lean_name, self.consts = fn, lean_name, consts
        self.env: dict[str, str] = {}
        self.n = 0
        self.lines: list[str] = []

    def bind(self, term: str, ind: str) -> str:
        t = f"t{self.n}"
        self.n += 1
        self.lines.append(f"{ind}let {t} ← {term}")
        return t

    def sub(self, e: ast.expr, ind: str) -> tuple[str, str]:
        """Translate `e` into a self-contained `do` block (for lazily evaluated operands)."""
        saved, self.lines = self.lines, []
        v, t = self.expr(e, ind)
        body, self.lines = self.lines + [f"{ind}pure {v}"], saved
        return "do\n" + "\n".join(body), t

    def expr(self, e: ast.expr, ind: str) -> tuple[str, str]:
        if isinstance(e, ast.Constant):
            if isinstance(e.value, bool):
                return ("true" if e.value else "false", "Bool")
            if type(e.value) is int:
                return (f"({e.value} : Int)", "Int")
            raise Reject(f"literal not allowed: {e.value!r}")
        if isinstance(e, ast.Name):
            if e.id in self.env:
                return (_v(e.id), self.env[e.id])
            if e.id in self.consts:
                return (f"({self.consts[e.id]} : Int)", "Int")
            raise Reject(f"unbound or unsupported name {e.id!r}")
        if isinstance(e, ast.UnaryOp):
            v, t = self.expr(e.operand, ind)
            if isinstance(e.op, ast.USub) and t == "Int":
                return (f"(-{v})", "Int")
            if isinstance(e.op, ast.Not) and t == "Bool":
                return (f"(!{v})", "Bool")
            raise Reject(f"unsupported unary {type(e.op).__name__} on {t}")
        if isinstance(e, ast.BinOp):
            if isinstance(e.op, ast.Pow):
                k = e.right
                if not (isinstance(k, ast.Constant) and type(k.value) is int and 0 <= k.value <= MAX_POW):
                    raise Reject("** needs a literal exponent in [0, 64] (negative -> float in Python)")
                a, ta = self.expr(e.left, ind)
                if ta != "Int":
                    raise Reject("** on non-int")
                return (f"({a} ^ ({k.value} : Nat))", "Int")
            a, ta = self.expr(e.left, ind)
            b, tb = self.expr(e.right, ind)
            if not ta == tb == "Int":
                raise Reject(f"arithmetic on {ta},{tb} (bool arithmetic not modelled)")
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}.get(type(e.op))
            if op:
                return (f"({a} {op} {b})", "Int")
            if isinstance(e.op, (ast.FloorDiv, ast.Mod)):
                lit = e.right
                if isinstance(lit, ast.Constant) and type(lit.value) is int and lit.value > 0:
                    return (f"({a} {'/' if isinstance(e.op, ast.FloorDiv) else '%'} {b})", "Int")
                fn = "Py.floordiv" if isinstance(e.op, ast.FloorDiv) else "Py.mod"
                return (self.bind(f"{fn} {a} {b}", ind), "Int")
            raise Reject(f"unsupported binop {type(e.op).__name__}")
        if isinstance(e, ast.Compare):
            if len(e.ops) != 1:
                raise Reject("chained comparisons not supported")
            a, ta = self.expr(e.left, ind)
            b, tb = self.expr(e.comparators[0], ind)
            op = {ast.Lt: "<", ast.LtE: "≤", ast.Gt: ">", ast.GtE: "≥", ast.Eq: "=",
                  ast.NotEq: "≠"}.get(type(e.ops[0]))
            if ta != tb or op is None or (ta == "Bool" and op not in ("=", "≠")):
                raise Reject("unsupported comparison")
            return (f"(decide ({a} {op} {b}))", "Bool")
        if isinstance(e, ast.BoolOp):
            acc, t = self.expr(e.values[0], ind)
            if t != "Bool":
                raise Reject("and/or on non-bool (Python value semantics not modelled)")
            for rhs in e.values[1:]:
                blk, tr = self.sub(rhs, ind + "    ")
                if tr != "Bool":
                    raise Reject("and/or on non-bool")
                if isinstance(e.op, ast.And):
                    acc = self.bind(f"(if {acc} then {blk}\n{ind}  else pure false)", ind)
                else:
                    acc = self.bind(f"(if {acc} then pure true else {blk})", ind)
            return (acc, "Bool")
        if isinstance(e, ast.IfExp):
            c, tc = self.expr(e.test, ind)
            if tc != "Bool":
                raise Reject("ternary test must be bool (no truthiness)")
            b1, t1 = self.sub(e.body, ind + "    ")
            b2, t2 = self.sub(e.orelse, ind + "    ")
            if t1 != t2:
                raise Reject("ternary branch types differ")
            return (self.bind(f"(if {c} then {b1}\n{ind}  else {b2})", ind), t1)
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and not e.keywords:
            name = e.func.id
            if name in self.env or name in self.consts:
                raise Reject(f"{name!r} shadows a builtin")
            args = [self.expr(a, ind) for a in e.args]
            if any(t != "Int" for _, t in args):
                raise Reject(f"{name}() on non-int")
            vs = [v for v, _ in args]
            if name == "abs" and len(vs) == 1:
                return (f"(Py.abs {vs[0]})", "Int")
            if name in ("min", "max") and len(vs) >= 2:
                acc = vs[0]
                for v in vs[1:]:  # Python folds left; for ints the value is order-insensitive
                    acc = f"({name} {acc} {v})"
                return (acc, "Int")
            raise Reject(f"call not whitelisted: {name}/{len(vs)}")
        raise Reject(f"expression not allowed: {type(e).__name__}")

    def stmts(self, body, ind: str) -> None:
        for s in body:
            self.stmt(s, ind)

    def assign(self, name: str, value: str, ty: str, ind: str) -> None:
        if name in self.consts or name in ("min", "max", "abs"):
            raise Reject(f"assignment shadows constant/builtin {name!r}")
        if name in self.env:
            if self.env[name] != ty:
                raise Reject(f"variable {name!r} changes type")
            self.lines.append(f"{ind}{_v(name)} := {value}")
        else:
            self.env[name] = ty
            self.lines.append(f"{ind}let mut {_v(name)} : {ty} := {value}")

    def stmt(self, s: ast.stmt, ind: str) -> None:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            return
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
                raise Reject("only `name = expr` assignment")
            v, t = self.expr(s.value, ind)
            return self.assign(s.targets[0].id, v, t, ind)
        if isinstance(s, ast.AnnAssign):
            raise Reject("annotated assignment not supported")
        if isinstance(s, ast.AugAssign):
            if not isinstance(s.target, ast.Name) or s.target.id not in self.env:
                raise Reject("augassign target must be a bound local name")
            v, t = self.expr(ast.BinOp(ast.Name(s.target.id, ast.Load()), s.op, s.value), ind)
            return self.assign(s.target.id, v, t, ind)
        if isinstance(s, ast.Return):
            if s.value is None:
                raise Reject("bare return (None) not supported")
            v, t = self.expr(s.value, ind)
            if t != self.ret:
                raise Reject(f"return type {t} != annotated {self.ret}")
            self.lines.append(f"{ind}return {v}")
            return
        if isinstance(s, ast.Assert):
            if s.msg is not None:
                raise Reject("assert message not supported")
            c, t = self.expr(s.test, ind)
            if t != "Bool":
                raise Reject("assert needs a bool")
            self.lines.append(f"{ind}if !{c} then throw PyErr.assertion")
            return
        if isinstance(s, ast.If):
            c, t = self.expr(s.test, ind)
            if t != "Bool":
                raise Reject("if test must be bool (no truthiness)")
            snap = dict(self.env)
            self.lines.append(f"{ind}if {c} then")
            n0 = len(self.lines)
            self.stmts(s.body, ind + "  ")
            if len(self.lines) == n0:
                self.lines.append(f"{ind}  pure ()")
            self.env = dict(snap)
            if s.orelse:
                self.lines.append(f"{ind}else")
                n0 = len(self.lines)
                self.stmts(s.orelse, ind + "  ")
                if len(self.lines) == n0:
                    self.lines.append(f"{ind}  pure ()")
            self.env = snap  # names first bound in a branch are not visible after it (else Reject)
            return
        if isinstance(s, ast.Pass):
            return
        raise Reject(f"statement not allowed: {type(s).__name__}")

    def run(self):
        fn, a = self.fn, self.fn.args
        if fn.name in {"abs", "min", "max", "__builtins__"} or fn.name in self.consts:
            raise Reject("function name shadows a modeled builtin or constant")
        if a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.kw_defaults or a.posonlyargs \
                or fn.decorator_list or getattr(fn, "type_params", None):
            raise Reject("only plain positional annotated params; no decorators/defaults")
        for node in ast.walk(fn):
            if node is not fn and isinstance(node, _BANNED_NODES):
                raise Reject(f"construct not allowed: {type(node).__name__}")
        params = []
        for p in a.args:
            if p.arg in self.env:
                raise Reject("duplicate parameter")
            self.env[p.arg] = _ty(p.annotation)
            params.append((_v(p.arg), self.env[p.arg]))
        self.ret = _ty(fn.returns)

        def returns(body) -> bool:
            last = body[-1] if body else None
            return isinstance(last, ast.Return) or (
                isinstance(last, ast.If) and bool(last.orelse) and returns(last.body) and returns(last.orelse))
        if not returns(fn.body):
            raise Reject("function must end with return on every path (no implicit None)")
        self.stmts(fn.body, "  ")
        sig = " ".join(f"({n} : {t})" for n, t in params)
        head = [f"def {self.lean_name} {sig} : Except PyErr {self.ret} := do"]
        reb = [f"  let mut {n} := {n}" for n, _ in params if any(f"{n} :=" in ln for ln in self.lines)]
        return "\n".join(head + reb + self.lines), params, self.ret


def parse_single(src: str) -> ast.FunctionDef:
    tree = ast.parse(src, mode="exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Reject("source must be exactly one top-level def")
    return tree.body[0]


def _int_literal(node: ast.expr | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _int_literal(node.operand)
        return None if val is None else (-val if isinstance(node.op, ast.USub) else val)
    return None


def _module_writes(node: ast.AST) -> tuple[set[str], bool]:
    """Module-scope names bound or deleted by `node`, plus wildcard-import flag."""
    names: set[str] = set()
    star = False

    def walk(n: ast.AST) -> None:
        nonlocal star
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if not isinstance(n, ast.Lambda):
                names.add(n.name)
            outer = ((*n.decorator_list, *n.bases, *(kw.value for kw in n.keywords)) if isinstance(n, ast.ClassDef)
                     else (*getattr(n, "decorator_list", ()), *n.args.defaults,
                           *(d for d in n.args.kw_defaults if d is not None)))
            for sub in outer:
                walk(sub)
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            names.update(s.target.id for s in ast.walk(n)
                         if isinstance(s, ast.NamedExpr) and isinstance(s.target, ast.Name))
            return
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                star = star or a.name == "*"
                if a.name != "*":
                    names.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            names.add(n.rest)
        for child in ast.iter_child_nodes(n):
            walk(child)

    walk(node)
    return names, star


def extract_function(path: str | Path, name: str) -> tuple[str, dict[str, int]]:
    """Pull one top-level def plus module-level `NAME = <int literal>` constants from a file
    (parsed, never imported)."""
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    globals_used = {g for n in ast.walk(tree) if isinstance(n, ast.Global) for g in n.names}
    if name in globals_used:
        raise Reject(f"reference function {name!r} declared global")
    consts: dict[str, int] = {}
    src = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            if node.decorator_list or src is not None:
                raise Reject("decorated or duplicate reference function")
            consts.pop(name, None)
            src = ast.get_source_segment(source, node)
            continue
        writes, star = _module_writes(node)
        if src is not None and (star or name in writes):
            raise Reject(f"reference function {name!r} rebound or deleted after def")
        if star:
            consts.clear()
        else:
            for k in writes:
                consts.pop(k, None)
        target = (node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1
                  else node.target if isinstance(node, ast.AnnAssign) and node.simple else None)
        val = _int_literal(node.value) if isinstance(target, ast.Name) else None
        if val is not None and target.id not in globals_used:
            consts[target.id] = val
    if src is None:
        raise Reject(f"no top-level def {name!r} in {path}")
    return src, consts


@dataclass
class Unit:
    src: str
    fn: ast.FunctionDef
    lean: str
    params: list
    ret: str


def translate(src: str, lean_name: str, consts: dict[str, int] | None = None) -> Unit:
    fn = parse_single(src)
    lean, params, ret = _Fn(fn, lean_name, dict(consts or {})).run()
    return Unit(src, fn, lean, params, ret)


# ------------------------------------------------------------------ CPython side (sandboxed)
_RUNNER = r'''
# compile() inherits this flag: validated type names need not be sandbox builtins.
from __future__ import annotations
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
job = json.load(sys.stdin)
out = {}
for key, (src, name, consts) in job["fns"].items():
    g = {"__builtins__": {"min": min, "max": max, "abs": abs}}
    g.update(consts)
    exec(compile(src, "<bridge:" + key + ">", "exec"), g)
    f, res = g[name], []
    for case in job["cases"]:
        try:
            v = f(*case)
            res.append("ok " + (str(v) if type(v) in (int, bool) else "BADTYPE:" + type(v).__name__))
        except ZeroDivisionError:
            res.append("err zeroDiv")
        except AssertionError:
            res.append("err assertion")
        except Exception as e:
            res.append("err other:" + type(e).__name__)
    out[key] = res
json.dump(out, sys.stdout)
'''


def run_cpython(units: dict[str, tuple[Unit, dict]], cases: list[list]) -> dict[str, list[str]]:
    """Run *validated* sources in an isolated child (-I -S, empty builtins except min/max/abs,
    CPU/memory rlimits, timeout). Only whitelisted ASTs reach here."""
    job = {"fns": {k: (u.src, u.fn.name, consts) for k, (u, consts) in units.items()}, "cases": cases}
    r = subprocess.run([sys.executable, "-I", "-S", "-c", _RUNNER], input=json.dumps(job), text=True,
                       capture_output=True, timeout=60, env={"PATH": "/usr/bin:/bin"}, cwd="/")
    if r.returncode != 0:
        raise RuntimeError(f"cpython runner failed: {r.stderr[-500:]}")
    return json.loads(r.stdout)


def _lean_lit(v, ty: str) -> str:
    return ("true" if v else "false") if ty == "Bool" else f"({v} : Int)"


def run_lean_exec(units: dict[str, Unit], cases: list[list], lean: Path, workdir: Path) -> dict[str, list[str]]:
    """Execute the translations with `lean --run` on the same inputs."""
    prints = []
    for key, u in units.items():
        show = "Py.showI" if u.ret == "Int" else "Py.showB"
        for case in cases:
            args = " ".join(_lean_lit(v, t) for v, (_, t) in zip(case, u.params))
            prints.append(f'  IO.println s!"{key}|{{{show} ({u.lean.split()[1]} {args})}}"')
    chunks = [prints[i:i + 40] for i in range(0, len(prints), 40)]  # keep do-blocks small
    parts = [PRELUDE, *(u.lean for u in units.values())]
    parts += [f"def chunk{i} : IO Unit := do\n" + "\n".join(c) for i, c in enumerate(chunks)]
    parts.append("def main : IO Unit := do\n" + "\n".join(f"  chunk{i}" for i in range(len(chunks))))
    f = workdir / "Diff.lean"
    f.write_text("\n\n".join(parts) + "\n")
    r = subprocess.run([str(lean), "--run", str(f)], capture_output=True, text=True, timeout=600, cwd=workdir)
    if r.returncode != 0:
        raise RuntimeError(f"lean --run failed: {(r.stdout + r.stderr)[-800:]}")
    out: dict[str, list[str]] = {k: [] for k in units}
    for line in r.stdout.splitlines():
        k, _, v = line.partition("|")
        if k in out:
            out[k].append(v)
    return out


def random_cases(params: list, n: int, seed: int) -> list[list]:
    rng = random.Random(seed)
    edge = [0, 1, -1, 2, -2, 3, -3, 7, -7, 8, -8, 2**64, -(2**64) - 1, 10**30 + 7]

    def one(ty):
        if ty == "Bool":
            return rng.random() < 0.5
        r = rng.random()
        if r < 0.35:
            return rng.choice(edge)
        if r < 0.85:
            return rng.randint(-50, 50)
        return rng.randint(-10**6, 10**6)
    cases = [[one(t) for _, t in params] for _ in range(n)]
    if all(t == "Int" for _, t in params):  # exhaustive small grid for low arity
        grid = range(-4, 5)
        if len(params) == 1:
            cases += [[a] for a in grid]
        elif len(params) == 2:
            cases += [[a, b] for a in grid for b in grid]
    return cases


# ------------------------------------------------------------------ proof side
TEMPLATES = {  # closed: fixed tactic scripts, no user text, tried in order
    "simp_omega": "unfold {fns} at *\nsimp [Py.abs, Py.floordiv, Py.mod, bind, Except.bind, pure, Except.pure] at *\n"
                  "all_goals omega",
    "split_omega": "unfold {fns} at *\nsimp only [Py.abs, bind, Except.bind, pure, Except.pure] at *\n"
                   "repeat' split\nall_goals (try simp_all)\nall_goals omega",
    "split_minmax": "unfold {fns} at *\nsimp only [Py.abs, bind, Except.bind, pure, Except.pure,\n"
                    "  Int.min_def, Int.max_def] at *\nrepeat' split\nall_goals (try simp_all)\nall_goals omega",
}
_BANNED_PROOF = re.compile(
    r"sorry|admit|native_decide|ofReduceBool|trustCompiler|implemented_by|extern|csimp|unsafe|partial|"
    r"\baxiom\b|\btheorem\b|\blemma\b|\bdef\b|\binstance\b|\bopaque\b|\babbrev\b|\bexample\b|\bstructure\b|"
    r"\binductive\b|\bclass\b|\bnamespace\b|\bsection\b|\bend\b|\bopen\b|\bimport\b|\bnotation\b|"
    r"\binfix|\bprefix|\bpostfix|\bmacro|\bsyntax\b|\belab|\brun_tac|\brun_cmd|\bset_option\b|"
    r"\battribute\b|\bpriority\b|@\[|#|\bdbg|\btrace|logInfo|\bIO\b|\bunsafe|\bderiving\b|\bvariable\b|"
    r"\buniverse\b|\bmutual\b|\binitialize\b|\bbuiltin")


def screen_proof(tactics: str) -> None:
    """Prefilter for user-supplied tactic text (defence in depth; the axiom gate still decides)."""
    if not tactics.strip() or "\x00" in tactics:
        raise Reject("empty proof")
    m = _BANNED_PROOF.search(tactics)
    if m:
        raise Reject(f"proof token not allowed: {m.group(0)!r}")


def _sha(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


_AUDIT_LEAN = r'''
import Lean.CoreM
import Lean.Util.CollectAxioms
open Lean

def main (args : List String) : IO Unit := do
  let modName := args.head!.toName
  initSearchPath (← findSysroot) ["."]
  let env ← importModules #[{ module := modName }] {} (trustLevel := 0)
  let some sIdx := env.getModuleIdxFor? `opt_equiv_stmt | throw (IO.userError "missing spec")
  if env.header.moduleNames[sIdx.toNat]! != `Spec then throw (IO.userError "wrong spec module")
  let some (.defnInfo spec) := env.checked.get.find? `opt_equiv_stmt | throw (IO.userError "missing spec def")
  let some tIdx := env.getModuleIdxFor? `opt_equiv | throw (IO.userError "missing opt_equiv")
  if env.header.moduleNames[tIdx.toNat]! != modName then throw (IO.userError "wrong proof module")
  let some (.thmInfo thm) := env.checked.get.find? `opt_equiv | throw (IO.userError "opt_equiv is not a theorem")
  if !thm.levelParams.isEmpty then throw (IO.userError "unexpected universe params")
  if thm.type != spec.value then throw (IO.userError "type mismatch")
  let (axs, _) ← ((collectAxioms `opt_equiv : CoreM _).toIO { fileName := "", fileMap := default } { env })
  IO.println ("AXIOMS:" ++ String.intercalate "," (axs.toList.map toString))
'''.strip() + "\n"


def challenge(ref: Unit, opt: Unit, pre: Unit | None, witness: list | None) -> tuple[str, str]:
    """Frozen Spec.lean source and Proof module theorem header."""
    binders = " ".join(f"(x{i} : {t})" for i, (_, t) in enumerate(ref.params))
    args = " ".join(f"x{i}" for i in range(len(ref.params)))
    hyp = f" (h : pre_fn {args} = .ok true)" if pre else ""
    stmt = f"opt_fn {args} = ref_fn {args}"
    stmt_type = f"∀ {binders}{hyp}, {stmt}" if (binders or hyp) else stmt
    parts = [f"-- {VERSION} sha256={_sha(ref.src, opt.src, pre.src if pre else '', PRELUDE)}",
             PRELUDE, prelude_guards(), ref.lean, opt.lean]
    if pre:
        parts.append(pre.lean)
        lits = " ".join(_lean_lit(v, t) for v, (_, t) in zip(witness, ref.params))
        parts.append(f"-- precondition is satisfiable (non-vacuity, kernel-checked)\n"
                     f"example : pre_fn {lits} = .ok true := by decide")
    parts.append(f"set_option linter.unusedVariables false in\ndef opt_equiv_stmt : Prop := {stmt_type}")
    header = f"import Spec\n\ntheorem opt_equiv {binders}{hyp} :\n    {stmt} := by\n"
    return "\n\n".join(parts) + "\n", header


def _lean_env(workdir: Path) -> dict[str, str]:
    env = dict(os.environ)
    prev = env.get("LEAN_PATH", "")
    env["LEAN_PATH"] = f"{workdir}{os.pathsep}{prev}" if prev else str(workdir)
    return env


def lean_messages(lean: Path, path: Path, *, olean: Path | None = None) -> tuple[int, list[dict]]:
    cmd = [str(lean), "--json"]
    if olean is not None:
        cmd += ["--trust=0", "-o", str(olean)]
    cmd.append(str(path))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                       cwd=path.parent, env=_lean_env(path.parent))
    msgs = []
    for line in r.stdout.splitlines():
        try:
            msgs.append(json.loads(line))
        except json.JSONDecodeError:
            msgs.append({"severity": "error", "data": "unparsable: " + line, "pos": {"line": -1}})
    return r.returncode, msgs


def audit(lean: Path, mod: str, proof_text: str, spec_olean: Path, spec_hash: str,
          audit_file: Path, workdir: Path) -> dict:
    """Compile proof against frozen Spec.olean and audit the resulting .olean in a fresh Lean process."""
    proof_file = workdir / f"{mod}.lean"
    proof_olean = workdir / f"{mod}.olean"
    proof_olean.unlink(missing_ok=True)
    proof_file.write_text(proof_text, encoding="utf-8")
    rc, msgs = lean_messages(lean, proof_file, olean=proof_olean)
    errors = [m.get("data", "")[:300] for m in msgs if m.get("severity") not in ("information", "warning")]
    warnings = [m.get("data", "")[:120] for m in msgs if m.get("severity") == "warning"]
    axioms = None
    if not spec_olean.is_file() or hashlib.sha256(spec_olean.read_bytes()).hexdigest() != spec_hash:
        errors.append("frozen Spec.olean changed during proof compilation")
    elif rc == 0 and not errors and proof_olean.is_file():
        r = subprocess.run([str(lean), "--run", str(audit_file), mod], capture_output=True, text=True,
                           timeout=300, cwd=workdir, env=_lean_env(workdir))
        lines = r.stdout.splitlines()
        if r.returncode == 0 and len(lines) == 1 and lines[0].startswith("AXIOMS:"):
            axioms = sorted(a for a in lines[0].removeprefix("AXIOMS:").split(",") if a)
        else:
            errors.append((r.stderr or r.stdout or f"audit rc={r.returncode}").strip()[:300])
    ok = rc == 0 and not errors and axioms is not None and set(axioms) <= STANDARD_AXIOMS
    return {"ok": ok, "rc": rc, "errors": errors[:3], "warnings": len(warnings), "axioms": axioms}


@dataclass
class Verdict:
    status: str  # VERIFIED | REFUTED | UNVERIFIED | BRIDGE_MISMATCH | BRIDGE_ERROR | UNSUPPORTED
    detail: dict = field(default_factory=dict)


def check(ref_src: str, opt_src: str, *, pre_src: str | None = None, consts: dict[str, int] | None = None,
          n_cases: int = 300, seed: int = 0, lean: Path | str = DEFAULT_LEAN,
          user_tactics: str | None = None, workdir: Path | None = None, _skip_screen: bool = False) -> Verdict:
    if type(n_cases) is not int or not 1 <= n_cases <= 10000:
        return Verdict("UNSUPPORTED", {"reason": "cases must be in 1..10000"})
    lean = Path(lean).absolute()
    try:
        ref = translate(ref_src, "ref_fn", consts)
        opt = translate(opt_src, "opt_fn", consts)
        pre = translate(pre_src, "pre_fn", consts) if pre_src else None
        if [t for _, t in ref.params] != [t for _, t in opt.params] or ref.ret != opt.ret:
            raise Reject("ref/opt signatures differ")
        if pre and ([t for _, t in pre.params] != [t for _, t in ref.params] or pre.ret != "Bool"):
            raise Reject("precondition must take the same params and return bool")
        if user_tactics is not None and not _skip_screen:
            screen_proof(user_tactics)
    except (Reject, SyntaxError) as exc:
        return Verdict("UNSUPPORTED", {"reason": str(exc)})
    cases = random_cases(ref.params, n_cases, seed)
    units = {"ref": ref, "opt": opt, **({"pre": pre} if pre else {})}
    tmp = tempfile.TemporaryDirectory(prefix="intbridge-") if workdir is None else None
    wd = (Path(tmp.name) if tmp else Path(workdir)).resolve()
    try:
        try:
            py = run_cpython({k: (u, dict(consts or {})) for k, u in units.items()}, cases)
            lv = run_lean_exec(units, cases, lean, wd)
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
            return Verdict("BRIDGE_ERROR", {"reason": str(exc)[-600:]})  # fail closed
        for k in units:
            if len(py[k]) != len(cases) or len(lv[k]) != len(cases):
                return Verdict("BRIDGE_ERROR", {"reason": "incomplete differential output"})
            for i, (a, b) in enumerate(zip(py[k], lv[k])):
                if a != b:
                    return Verdict("BRIDGE_MISMATCH", {"fn": k, "case": cases[i], "cpython": a, "lean": b})
        live = [i for i in range(len(cases)) if not pre or py["pre"][i] == "ok True"]
        diff = {"cases": len(cases), "in_precondition": len(live), "cpython_eq_lean": True}
        for i in live:
            if py["ref"][i] != py["opt"][i]:
                c = cases[i]
                lits = " ".join(_lean_lit(v, t) for v, (_, t) in zip(c, ref.params))
                txt = PRELUDE + "\n\n" + ref.lean + "\n\n" + opt.lean + "\n\n" + \
                    f"theorem refuted : opt_fn {lits} ≠ ref_fn {lits} := by decide\n#print axioms refuted\n"
                f = wd / "Refute.lean"
                f.write_text(txt)
                rc, msgs = lean_messages(lean, f)
                kernel = rc == 0 and not [m for m in msgs if m.get("severity") == "error"]
                return Verdict("REFUTED", {"counterexample": c, "ref": py["ref"][i], "opt": py["opt"][i],
                                           "kernel_confirmed": kernel, **diff})
        if pre and not live:
            return Verdict("UNVERIFIED", {"reason": "no sampled input satisfies precondition", **diff})
        spec_text, header = challenge(ref, opt, pre, cases[live[0]] if pre else None)
        spec_file, spec_olean, audit_file = wd / "Spec.lean", wd / "Spec.olean", wd / "Audit.lean"
        spec_file.write_text(spec_text, encoding="utf-8")
        spec_olean.unlink(missing_ok=True)
        s_rc, s_msgs = lean_messages(lean, spec_file, olean=spec_olean)
        s_errs = [m.get("data", "")[:300] for m in s_msgs if m.get("severity") not in ("information", "warning")]
        if s_rc != 0 or s_errs or not spec_olean.is_file():
            return Verdict("BRIDGE_ERROR", {"reason": "frozen spec failed to compile", "errors": s_errs[:3], **diff})
        spec_hash = hashlib.sha256(spec_olean.read_bytes()).hexdigest()
        audit_file.write_text(_AUDIT_LEAN, encoding="utf-8")
        fns = "ref_fn opt_fn" + (" pre_fn" if pre else "")
        attempts = []
        tries = [("user", user_tactics)] if user_tactics is not None else \
            [(k, v.format(fns=fns)) for k, v in TEMPLATES.items()]
        for idx, (name, tac) in enumerate(tries):
            body = "\n".join("  " + ln for ln in textwrap.dedent("\n".join(tac.splitlines())).strip("\n").splitlines())
            res = audit(lean, f"Proof{idx}", header + body + "\n", spec_olean, spec_hash, audit_file, wd)
            attempts.append({"template": name, **res})
            if res["ok"]:
                return Verdict("VERIFIED", {"template": name, "axioms": res["axioms"],
                                            "challenge_sha256": _sha(spec_text + header), **diff,
                                            "attempts": attempts})
        return Verdict("UNVERIFIED", {"reason": "no closed template proved it (tested equal only)",
                                      **diff, "attempts": attempts})
    finally:
        if tmp:
            tmp.cleanup()


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Prove/refute equivalence of two restricted int Python fns")
    ap.add_argument("ref")
    ap.add_argument("opt")
    ap.add_argument("--ref-name", help="extract this def from REF (e.g. a Hermes module); constants inlined")
    ap.add_argument("--pre", help="file with `def pre(...) -> bool` precondition")
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lean", default=str(DEFAULT_LEAN))
    ap.add_argument("--tactics", help="file with a user tactic block (screened + audited)")
    a = ap.parse_args(argv)
    consts = None
    if a.ref_name:
        ref_src, consts = extract_function(a.ref, a.ref_name)
    else:
        ref_src = Path(a.ref).read_text()
    v = check(ref_src, Path(a.opt).read_text(), pre_src=Path(a.pre).read_text() if a.pre else None,
              consts=consts, n_cases=a.cases, seed=a.seed, lean=a.lean,
              user_tactics=Path(a.tactics).read_text() if a.tactics else None)
    print(json.dumps({"status": v.status, **v.detail}, indent=1, default=str))
    return {"VERIFIED": 0, "REFUTED": 2}.get(v.status, 1)


if __name__ == "__main__":
    sys.exit(main())