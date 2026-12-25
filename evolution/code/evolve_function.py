"""Focused Phase 4 single-function code evolution with isolated pytest gates.

Implements a minimal, fail-closed loop for evolving one Python function in a
trusted git repository:

    target function -> bounded mutation -> isolated pytest -> local review branch

Safety invariants:
* Candidate Python is NEVER imported or executed in the optimizer process.
  Every baseline and candidate check runs in a fresh disposable git clone in a
  separate subprocess.
* Edits are strictly restricted to one declared function (`path/to/file.py::qualname`).
  The function's signature, decorators, async/sync kind, and every line outside
  that function in the module are AST-verified unchanged.
* Docstring-, comment-, or formatting-only edits are rejected.
* Pytest is a hard binary gate with a mandatory red baseline (target tests must
  fail on baseline and pass 100% on candidate with zero dropped or newly skipped
  tests; optional regression tests must pass on both).
* Test files, `conftest.py`, and the candidate source file are SHA-256 verified
  unchanged across pytest execution.
* Optional `--repair-evidence` (CPython 3.12+) collects `pytest_evidence` reports
  and requires `evolution.verification.repair_outcome.compare` to return `repair_only`.
* Default runs write review artifacts only. `--create-branch` creates a new local
  git branch in `--repo` via `git fetch` from a disposable clone without ever
  checking out over the caller's working tree or pushing upstream.

Trust boundary: running pytest executes repository code inside a disposable local
clone using the selected Python interpreter. This is process/tree isolation for
trusted repositories, not a hostile-code sandbox.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import tokenize
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Protocol, Sequence

import click

from evolution.core.config import resolve_hermes_agent_path
from evolution.core.models import (
    DEFAULT_NUM_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    BudgetExhausted,
    CallBudget,
    Endpoint,
    IncompleteGeneration,
    ModelConfigError,
    ModelFactory,
    RoleSpec,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NO_SOLUTION = 3
EXIT_SKIPPED = 4
EXIT_BUDGET = 5

STATUS_EXIT_CODES: dict[str, int] = {
    "improved": EXIT_OK,
    "dry_run": EXIT_OK,
    "error": EXIT_ERROR,
    "no_solution": EXIT_NO_SOLUTION,
    "baseline_not_red": EXIT_SKIPPED,
    "baseline_regression_failed": EXIT_SKIPPED,
    "budget_exhausted": EXIT_BUDGET,
}

_CODE_OPEN_RE = re.compile(r"<code>[ \t]*(?:\r\n|\r|\n)?")
_CODE_CLOSE_RE = re.compile(r"</code>")
_OPEN_FENCE_LINE_RE = re.compile(r"^([ \t]*)```(?:python|py)?[ \t]*$")
_CLOSE_FENCE_LINE_RE = re.compile(r"^([ \t]*)```[ \t]*$")
_OUTER_FENCE_RE = re.compile(
    r"^\s*```(?:python|py)?[ \t]*(?:\r\n|\r|\n)(.*)(?:\r\n|\r|\n)[ \t]*```\s*$",
    re.DOTALL,
)
_DEDICATED_PYTEST_CONFIGS = ("pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml")
_AST_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
_ALLOWED_PYTEST_ENV_KEYS = frozenset({
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TZ",
    "USER",
    "LOGNAME",
    "SHELL",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "WINDIR",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
    "NO_COLOR",
    "FORCE_COLOR",
    "CI",
})
_VERIFICATION_DIR = Path(__file__).resolve().parent.parent / "verification"
_DEFAULT_REFLECTION_MAX_TOKENS = 32_000


class CodeEvolutionError(Exception):
    """Fatal, user-facing configuration or integrity error (exit code 1)."""


@dataclass(frozen=True)
class TargetSpec:
    """Resolved, verified single-function target inside a git repository."""

    repo: Path
    base_sha: str
    rel_path: str
    qualname: str
    baseline_source: str
    baseline_sha256: str
    function_source: str
    start_lineno: int
    decorator_start_lineno: int
    end_lineno: int
    indent: str
    is_async: bool


@dataclass(frozen=True)
class PytestOutcome:
    """Structured result from one isolated pytest invocation."""

    passed: bool
    returncode: int
    total: int
    failures: int
    errors: int
    skipped: int
    node_outcomes: dict[str, str]
    failure_summary: str
    evidence_report: Optional[dict[str, Any]] = None
    tamper_reason: Optional[str] = None


@dataclass
class AttemptRecord:
    """Audit record for a single mutation attempt."""

    iteration: int
    stage: str
    accepted: bool
    reason: str
    candidate_sha256: Optional[str] = None
    target_tests_passed: Optional[bool] = None
    regression_tests_passed: Optional[bool] = None
    repair_decision: Optional[str] = None


class CodeProposer(Protocol):
    """Proposes a replacement Python function definition for one target."""

    def propose(
        self,
        *,
        target: TargetSpec,
        current_function: str,
        module_context: str,
        failure_feedback: str,
        previous_rejections: list[str],
        iteration: int,
        last_candidate: Optional[str] = None,
    ) -> str: ...


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "function"


def _split_ast_lines(text: str) -> list[str]:
    """Split lines on CR/LF only, matching Python AST line numbering (not \f/\v/\u2028)."""
    return _AST_LINE_RE.findall(text)


def _string_continuation_lines(source: str) -> set[int]:
    """Return 1-indexed line numbers whose start falls inside a multiline string literal."""
    protected: set[int] = set()
    interp_stack: list[int] = []
    starts = {
        t for t in (getattr(tokenize, "FSTRING_START", None), getattr(tokenize, "TSTRING_START", None))
        if t is not None
    }
    middles = {
        t for t in (getattr(tokenize, "FSTRING_MIDDLE", None), getattr(tokenize, "TSTRING_MIDDLE", None))
        if t is not None
    }
    ends = {
        t for t in (getattr(tokenize, "FSTRING_END", None), getattr(tokenize, "TSTRING_END", None))
        if t is not None
    }
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            ttype = tok.type
            if ttype == tokenize.STRING:
                for ln in range(tok.start[0] + 1, tok.end[0] + 1):
                    protected.add(ln)
            elif ttype in starts:
                interp_stack.append(0)
            elif ttype in middles:
                if tok.start[1] == 0 and interp_stack and interp_stack[-1] == 0:
                    protected.add(tok.start[0])
                for ln in range(tok.start[0] + 1, tok.end[0] + 1):
                    protected.add(ln)
            elif ttype in ends:
                if tok.start[1] == 0 and interp_stack and interp_stack[-1] == 0:
                    protected.add(tok.start[0])
                if interp_stack:
                    interp_stack.pop()
            elif interp_stack and ttype == tokenize.OP:
                if tok.string == "{":
                    interp_stack[-1] += 1
                elif tok.string == "}" and interp_stack[-1] > 0:
                    interp_stack[-1] -= 1
    except (tokenize.TokenError, IndentationError):
        pass
    return protected


def _clean_git_env() -> dict[str, str]:
    """Strip inherited GIT_* env vars so git -C never redirects into another repo."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _run_git(
    repo: Path,
    args: Sequence[str],
    *,
    timeout: int = 60,
    text: bool = True,
) -> subprocess.CompletedProcess[Any]:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": text,
        "env": _clean_git_env(),
        "timeout": timeout,
    }
    if text:
        kwargs["encoding"] = "utf-8"
        kwargs["errors"] = "replace"
    try:
        return subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CodeEvolutionError(f"git {args[0] if args else ''} failed: {exc}") from exc


def _clone_repo_pinned(source_repo: Path, dest: Path, base_sha: str, *, timeout: int = 90) -> None:
    """Clone ``source_repo`` locally with hooks disabled and pin detached HEAD to ``base_sha``."""
    try:
        clone = subprocess.run(
            [
                "git",
                "-c", "core.hooksPath=/dev/null",
                "clone", "--quiet", "--no-checkout", "--local", "--shared",
                "--", str(source_repo), str(dest),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_git_env(),
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CodeEvolutionError(f"Failed to create disposable clone: {exc}") from exc
    if clone.returncode != 0:
        raise CodeEvolutionError(f"Failed to create disposable clone: {clone.stderr.strip()}")
    checkout = _run_git(dest, ["checkout", "--quiet", "--detach", base_sha], timeout=timeout)
    if checkout.returncode != 0:
        raise CodeEvolutionError(f"Failed to pin disposable clone to {base_sha}: {checkout.stderr.strip()}")
    clone_head = _run_git(dest, ["rev-parse", "HEAD"])
    if clone_head.returncode != 0 or clone_head.stdout.strip() != base_sha:
        raise CodeEvolutionError("Disposable clone HEAD did not match pinned base SHA")


def _validate_rel_posix_path(raw: str, *, require_py: bool = False) -> str:
    if not raw or "\\" in raw:
        raise CodeEvolutionError(f"Expected a relative POSIX path, got {raw!r}")
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or str(path) != raw:
        raise CodeEvolutionError(f"Path must be a normalized relative path without '..': {raw!r}")
    if path.parts and path.parts[0] == ".git":
        raise CodeEvolutionError(f"Path inside .git is forbidden: {raw!r}")
    if require_py and path.suffix != ".py":
        raise CodeEvolutionError(f"Target must be a .py file: {raw!r}")
    return raw


def _assert_no_symlinks(root: Path, rel: str) -> Path:
    resolved_root = root.resolve()
    current = root
    for part in PurePosixPath(rel).parts:
        current = current / part
        if current.is_symlink():
            raise CodeEvolutionError(f"Symlink not permitted in path: {rel!r}")
    if not current.exists():
        raise CodeEvolutionError(f"Path does not exist: {rel!r}")
    if not current.resolve().is_relative_to(resolved_root):
        raise CodeEvolutionError(f"Path escapes repository root: {rel!r}")
    return current


def _is_test_file_path(rel_path: str) -> bool:
    parts = PurePosixPath(rel_path).parts
    name = parts[-1]
    return (
        any(p in ("tests", "test") for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _find_function_node(
    tree: ast.Module,
    qualname: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Find a unique top-level function or class method matching ``qualname``."""
    parts = qualname.split(".")
    if not parts or any(not p.isidentifier() for p in parts):
        raise CodeEvolutionError(f"Invalid function qualname: {qualname!r}")

    body: Sequence[ast.stmt] = tree.body
    for cls_name in parts[:-1]:
        classes = [node for node in body if isinstance(node, ast.ClassDef) and node.name == cls_name]
        if len(classes) != 1:
            raise CodeEvolutionError(
                f"Expected unique class {cls_name!r} while resolving {qualname!r}, found {len(classes)}"
            )
        body = classes[0].body

    fn_name = parts[-1]
    funcs = [
        node
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name
    ]
    if len(funcs) != 1:
        raise CodeEvolutionError(
            f"Expected unique function {qualname!r}, found {len(funcs)}"
        )
    return funcs[0]


def _strip_docstring_stmts(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return stmts[1:]
    return stmts


def _function_body_ast_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """AST dump of a function's executable body with any leading docstring removed."""
    stripped = _strip_docstring_stmts(list(node.body))
    return ast.dump(ast.Module(body=stripped, type_ignores=[]))


def _module_skeleton_without_target_body(source: str, qualname: str) -> str:
    """AST dump of ``source`` with only the target function's body replaced by `pass`."""
    tree = ast.parse(source)
    node = _find_function_node(tree, qualname)
    node.body = [ast.Pass()]
    return ast.dump(tree)


def parse_target_arg(target_arg: str) -> tuple[str, str]:
    if "::" not in target_arg:
        raise CodeEvolutionError("Target must use 'path/to/file.py::qualname' syntax")
    rel_raw, qualname = target_arg.split("::", 1)
    rel_path = _validate_rel_posix_path(rel_raw.strip(), require_py=True)
    qualname = qualname.strip()
    if not qualname or any(not p.isidentifier() for p in qualname.split(".")):
        raise CodeEvolutionError(f"Invalid target function qualname: {qualname!r}")
    return rel_path, qualname


def _dedent_preserving_strings(source: str, indent: str) -> str:
    """Strip leading ``indent`` from lines that are not inside multiline strings."""
    if not indent:
        return source
    protected = _string_continuation_lines(source)
    out: list[str] = []
    for idx, line in enumerate(_split_ast_lines(source), start=1):
        if idx not in protected and line.startswith(indent):
            out.append(line[len(indent) :])
        else:
            out.append(line)
    return "".join(out)


def _trim_blank_outer_lines(text: str) -> str:
    lines = _split_ast_lines(text)
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "".join(lines[start:end]).rstrip("\r\n")


def resolve_target(repo: Path, target_arg: str) -> TargetSpec:
    """Validate repo/target git state and extract the target function's AST span."""
    repo = repo.resolve()
    if not repo.is_dir():
        raise CodeEvolutionError(f"Repository directory does not exist: {repo}")
    head_proc = _run_git(repo, ["rev-parse", "--verify", "HEAD"])
    if head_proc.returncode != 0:
        raise CodeEvolutionError(f"Not a git repository with a valid HEAD: {repo}")
    base_sha = head_proc.stdout.strip()

    rel_path, qualname = parse_target_arg(target_arg)
    if _is_test_file_path(rel_path):
        raise CodeEvolutionError(f"Refusing to evolve a test file target: {rel_path!r}")

    target_file = _assert_no_symlinks(repo, rel_path)
    if not target_file.is_file():
        raise CodeEvolutionError(f"Target is not a regular file: {rel_path!r}")

    head_blob = _run_git(repo, ["show", f"HEAD:{rel_path}"], timeout=30, text=False)
    if head_blob.returncode != 0:
        raise CodeEvolutionError(f"Target file is not tracked at HEAD: {rel_path!r}")

    disk_bytes = target_file.read_bytes()
    if disk_bytes != head_blob.stdout:
        raise CodeEvolutionError(
            f"Target file has uncommitted changes relative to HEAD: {rel_path!r}"
        )

    try:
        source = disk_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodeEvolutionError(f"Target file is not valid UTF-8: {rel_path!r}") from exc

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CodeEvolutionError(f"Target file failed to parse: {exc}") from exc

    node = _find_function_node(tree, qualname)
    if node.end_lineno is None:
        raise CodeEvolutionError(f"Could not determine line span for {qualname!r}")

    lines = _split_ast_lines(source)
    def_line = lines[node.lineno - 1]
    if def_line[: node.col_offset].strip():
        raise CodeEvolutionError("Target function must begin on its own line")
    indent = def_line[: node.col_offset]
    end_line = lines[node.end_lineno - 1]
    if node.end_col_offset is not None and end_line[node.end_col_offset :].strip():
        trailing = end_line[node.end_col_offset :].lstrip()
        if not trailing.startswith("#"):
            raise CodeEvolutionError("Target function must end on its own line")

    decorator_start = min((d.lineno for d in node.decorator_list), default=node.lineno)
    mod_protected = _string_continuation_lines(source)
    dedented_lines: list[str] = []
    for lineno in range(node.lineno, node.end_lineno + 1):
        raw = lines[lineno - 1]
        if indent and lineno not in mod_protected and raw.startswith(indent):
            dedented_lines.append(raw[len(indent) :])
        else:
            dedented_lines.append(raw)
    func_src = "".join(dedented_lines).rstrip("\r\n")

    return TargetSpec(
        repo=repo,
        base_sha=base_sha,
        rel_path=rel_path,
        qualname=qualname,
        baseline_source=source,
        baseline_sha256=_sha256_bytes(disk_bytes),
        function_source=func_src,
        start_lineno=node.lineno,
        decorator_start_lineno=decorator_start,
        end_lineno=node.end_lineno,
        indent=indent,
        is_async=isinstance(node, ast.AsyncFunctionDef),
    )


def validate_and_splice_candidate(
    target: TargetSpec,
    proposed_function: str,
    *,
    max_function_chars: Optional[int] = None,
) -> tuple[Optional[str], list[str]]:
    """Validate a proposed function string and splice it into ``target.baseline_source``.

    Returns ``(new_module_source, [])`` on success or ``(None, problems)`` on failure.
    Candidate code is parsed with ``ast.parse`` only and is never executed.
    """
    problems: list[str] = []
    trimmed = _trim_blank_outer_lines(proposed_function)
    if not trimmed.strip():
        return None, ["proposed function is empty"]

    first_line = _split_ast_lines(trimmed)[0]
    lead_match = re.match(r"^[ \t]*", first_line)
    lead = lead_match.group(0) if lead_match else ""
    cleaned = _dedent_preserving_strings(trimmed, lead).rstrip("\r\n")

    char_limit = (
        max_function_chars
        if max_function_chars is not None
        else max(4000, int(len(target.function_source) * 2.5))
    )
    if len(cleaned) > char_limit:
        return None, [f"proposed function is {len(cleaned)} chars (limit {char_limit})"]

    try:
        cleaned.encode("utf-8")
    except UnicodeEncodeError as exc:
        return None, [f"proposed function is not valid UTF-8: {exc}"]

    try:
        cand_mod = ast.parse(cleaned)
    except SyntaxError as exc:
        return None, [f"proposed function has syntax error: {exc.msg} (line {exc.lineno})"]
    except (ValueError, RecursionError, MemoryError) as exc:
        return None, [f"proposed function could not be parsed: {type(exc).__name__}: {exc}"]

    if len(cand_mod.body) != 1 or not isinstance(
        cand_mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return None, ["proposal must contain exactly one function definition and nothing else"]

    try:
        cand_node = cand_mod.body[0]
        orig_tree = ast.parse(target.baseline_source)
        orig_node = _find_function_node(orig_tree, target.qualname)

        if type(cand_node) is not type(orig_node):
            expected_kind = "async def" if target.is_async else "def"
            problems.append(f"function kind changed (expected {expected_kind})")
        if cand_node.name != orig_node.name:
            problems.append(f"function name changed ({cand_node.name!r} != {orig_node.name!r})")
        if ast.dump(cand_node.args) != ast.dump(orig_node.args):
            problems.append("function signature/arguments changed (signatures are frozen)")
        cand_ret = ast.dump(cand_node.returns) if cand_node.returns is not None else None
        orig_ret = ast.dump(orig_node.returns) if orig_node.returns is not None else None
        if cand_ret != orig_ret:
            problems.append("return type annotation changed (signatures are frozen)")

        splice_from_lineno = target.start_lineno
        if cand_node.decorator_list:
            orig_decs = [ast.dump(d) for d in orig_node.decorator_list]
            cand_decs = [ast.dump(d) for d in cand_node.decorator_list]
            if cand_decs != orig_decs:
                problems.append("decorators changed (decorators are frozen)")
            else:
                splice_from_lineno = target.decorator_start_lineno

        if _function_body_ast_signature(cand_node) == _function_body_ast_signature(orig_node):
            problems.append("proposal makes no executable logic change (docstring/comment/formatting only)")

        if problems:
            return None, problems

        orig_lines = _split_ast_lines(target.baseline_source)
        start_line_raw = orig_lines[target.start_lineno - 1]
        if start_line_raw.endswith("\r\n"):
            eol = "\r\n"
        elif start_line_raw.endswith("\r"):
            eol = "\r"
        else:
            eol = "\n"
        had_trailing_nl = (
            orig_lines[target.end_lineno - 1].endswith(("\n", "\r"))
            if orig_lines
            else True
        )
        protected = _string_continuation_lines(cleaned)
        reindented: list[str] = []
        for idx, raw_line in enumerate(_split_ast_lines(cleaned), start=1):
            body = raw_line.rstrip("\r\n")
            if idx in protected:
                reindented.append(f"{body}{eol}")
            elif body.strip():
                reindented.append(f"{target.indent}{body}{eol}")
            else:
                reindented.append(eol)
        if not had_trailing_nl and reindented:
            reindented[-1] = reindented[-1].rstrip("\r\n")

        new_lines = orig_lines[: splice_from_lineno - 1] + reindented + orig_lines[target.end_lineno :]
        candidate_source = "".join(new_lines)

        candidate_source.encode("utf-8")
        new_tree = ast.parse(candidate_source)
        spliced_node = _find_function_node(new_tree, target.qualname)

        if [ast.dump(d) for d in spliced_node.decorator_list] != [
            ast.dump(d) for d in orig_node.decorator_list
        ]:
            return None, ["decorators diverged after splicing"]

        if ast.dump(ast.Module(body=spliced_node.body, type_ignores=[])) != ast.dump(
            ast.Module(body=cand_node.body, type_ignores=[])
        ):
            return None, ["spliced function body diverged from validated proposal AST"]

        if _module_skeleton_without_target_body(candidate_source, target.qualname) != (
            _module_skeleton_without_target_body(target.baseline_source, target.qualname)
        ):
            return None, ["spliced module modified code outside the target function"]
    except SyntaxError as exc:
        return None, [f"spliced module failed to parse: {exc.msg} (line {exc.lineno})"]
    except CodeEvolutionError as exc:
        return None, [f"spliced module lost target function: {exc}"]
    except (UnicodeEncodeError, ValueError, RecursionError, MemoryError) as exc:
        return None, [f"proposed function failed static validation: {type(exc).__name__}: {exc}"]

    return candidate_source, []


def _normalize_test_spec(repo: Path, spec: str, target_rel_path: str) -> tuple[str, str]:
    """Validate a pytest selector (`path/to/test.py` or `path/to/test.py::node`)."""
    if "::" in spec:
        path_part, node_part = spec.split("::", 1)
        if not node_part.strip():
            raise CodeEvolutionError(f"Empty pytest node id in selector: {spec!r}")
    else:
        path_part, node_part = spec, ""
    rel = _validate_rel_posix_path(path_part.strip())
    if rel == target_rel_path:
        raise CodeEvolutionError(f"Test selector cannot point to target source file: {spec!r}")
    _assert_no_symlinks(repo, rel)
    normalized = f"{rel}::{node_part}" if node_part else rel
    return rel, normalized


def _snapshot_test_files(tree: Path, test_rel_paths: Sequence[str], target_rel_path: str) -> dict[str, str]:
    """Hash target source, selected test files/dirs, and all conftest.py files."""
    watched: set[Path] = {tree / target_rel_path}
    for rel in test_rel_paths:
        p = tree / rel
        if p.is_file():
            watched.add(p)
        elif p.is_dir():
            for py_file in p.rglob("*.py"):
                if ".git" not in py_file.parts:
                    watched.add(py_file)
    for conftest in tree.rglob("conftest.py"):
        if ".git" not in conftest.parts:
            watched.add(conftest)

    digests: dict[str, str] = {}
    for path in sorted(watched):
        if path.is_symlink() or not path.is_file():
            raise CodeEvolutionError(f"Non-regular watched file in disposable checkout: {path}")
        rel_key = path.relative_to(tree).as_posix()
        digests[rel_key] = _sha256_bytes(path.read_bytes())
    return digests


def _verify_snapshot_unchanged(tree: Path, before: dict[str, str]) -> Optional[str]:
    for rel_key, expected_digest in before.items():
        p = tree / rel_key
        if p.is_symlink() or not p.is_file():
            return f"watched file disappeared or became symlink during pytest: {rel_key}"
        if _sha256_bytes(p.read_bytes()) != expected_digest:
            return f"watched file modified during pytest: {rel_key}"
    return None


def _parse_junit_xml(junit_path: Path) -> tuple[int, int, int, int, dict[str, str], str]:
    if not junit_path.is_file():
        return 0, 0, 0, 0, {}, "pytest did not emit JUnit XML"
    # Safe to parse with stdlib ElementTree: the file is locally emitted by our
    # own pytest subprocess, Expat disables external entities by default, and we
    # reject any DTD/entity declarations up front before parsing.
    raw_xml = junit_path.read_text(encoding="utf-8", errors="replace")
    if "<!DOCTYPE" in raw_xml.upper() or "<!ENTITY" in raw_xml.upper():
        return 0, 0, 1, 0, {}, "refused JUnit XML containing DTD/entity declaration"
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        return 0, 0, 1, 0, {}, f"malformed JUnit XML from pytest: {exc}"
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    total = failures = errors = skipped = 0
    outcomes: dict[str, str] = {}
    failure_lines: list[str] = []
    for suite in suites:
        for case in suite.findall("testcase"):
            total += 1
            cls = case.attrib.get("classname", "")
            name = case.attrib.get("name", "")
            key = f"{cls}::{name}" if cls else name
            fail_el = case.find("failure")
            err_el = case.find("error")
            skip_el = case.find("skipped")
            if fail_el is not None:
                failures += 1
                outcomes[key] = "failed"
                msg = (fail_el.attrib.get("message", "") or (fail_el.text or "")).strip()
                failure_lines.append(f"FAIL {key}: {msg[:400]}")
            elif err_el is not None:
                errors += 1
                outcomes[key] = "error"
                msg = (err_el.attrib.get("message", "") or (err_el.text or "")).strip()
                failure_lines.append(f"ERROR {key}: {msg[:400]}")
            elif skip_el is not None:
                skipped += 1
                outcomes[key] = "skipped"
            else:
                outcomes[key] = "passed"
    return total, failures, errors, skipped, outcomes, "\n".join(failure_lines[:12])


def _resolve_python(repo: Path, python_override: Optional[str] = None) -> str:
    if python_override:
        # Anchor relative paths to caller cwd without resolving virtualenv symlinks.
        if os.sep in python_override or (os.altsep and os.altsep in python_override):
            return os.path.abspath(python_override)
        found = shutil.which(python_override)
        return os.path.abspath(found) if found else python_override
    for venv in ("venv", ".venv"):
        candidate = repo / venv / "bin" / "python"
        if candidate.exists():
            return os.path.abspath(str(candidate))
    return sys.executable


def _verify_tests_clean_at_head(repo: Path, test_rel_paths: Sequence[str]) -> None:
    """Require selected test files, relevant/tracked conftest.py, and dedicated pytest configs to match HEAD."""
    head_proc = _run_git(repo, ["ls-tree", "-r", "-z", "--name-only", "HEAD"])
    if head_proc.returncode != 0:
        raise CodeEvolutionError(f"Failed to list tracked files at HEAD: {head_proc.stderr.strip()}")
    head_files = {p for p in head_proc.stdout.split("\x00") if p}

    status_proc = _run_git(repo, ["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    if status_proc.returncode != 0:
        raise CodeEvolutionError(f"Failed to list repository files: {status_proc.stderr.strip()}")
    visible_files = {p for p in status_proc.stdout.split("\x00") if p}
    all_visible = head_files | visible_files

    watched_rel: set[str] = set()
    for rel in test_rel_paths:
        p = _assert_no_symlinks(repo, rel)
        rel_posix = PurePosixPath(rel)
        ancestor_dirs: list[PurePosixPath] = list(rel_posix.parents)
        if p.is_file():
            watched_rel.add(rel)
        elif p.is_dir():
            ancestor_dirs.insert(0, rel_posix)
            prefix = "" if rel == "." else f"{rel}/"
            dir_py = [path for path in all_visible if path.startswith(prefix) and path.endswith(".py")]
            if not dir_py:
                raise CodeEvolutionError(
                    f"Selected test directory contains no tracked/visible Python files: {rel!r}"
                )
            watched_rel.update(dir_py)
        for anc in ancestor_dirs:
            conf_rel = "conftest.py" if str(anc) == "." else f"{anc.as_posix()}/conftest.py"
            if conf_rel in all_visible or (repo / conf_rel).exists() or (repo / conf_rel).is_symlink():
                watched_rel.add(conf_rel)

    for rel_path in head_files:
        if rel_path == "conftest.py" or rel_path.endswith("/conftest.py"):
            watched_rel.add(rel_path)
    for cfg in _DEDICATED_PYTEST_CONFIGS:
        if cfg in all_visible:
            watched_rel.add(cfg)

    for rel_key in sorted(watched_rel):
        head_blob = _run_git(repo, ["show", f"HEAD:{rel_key}"], timeout=30, text=False)
        if head_blob.returncode != 0:
            raise CodeEvolutionError(
                f"Selected test/conftest/config file is not tracked at HEAD: {rel_key!r}"
            )
        try:
            disk_path = _assert_no_symlinks(repo, rel_key)
        except CodeEvolutionError as exc:
            raise CodeEvolutionError(
                f"Tracked test/conftest/config file is missing or invalid in working tree: {rel_key!r} ({exc})"
            ) from exc
        if not disk_path.is_file():
            raise CodeEvolutionError(
                f"Tracked test/conftest/config path is not a regular file in working tree: {rel_key!r}"
            )
        if disk_path.read_bytes() != head_blob.stdout:
            raise CodeEvolutionError(
                f"Selected test/conftest/config file has uncommitted changes relative to HEAD: {rel_key!r}"
            )


def _probe_python_capabilities(
    python_executable: str,
    *,
    env: Optional[dict[str, str]] = None,
) -> tuple[bool, bool]:
    """Return (has_sys_monitoring, has_pytest_xdist) for the target Python interpreter."""
    probe_code = (
        "import importlib.util, json, sys; "
        "print(json.dumps([hasattr(sys, 'monitoring'), importlib.util.find_spec('xdist') is not None]))"
    )
    with tempfile.TemporaryDirectory(prefix="hase-py-probe-") as tmp:
        tmp_path = Path(tmp)
        probe_env = env if env is not None else _sanitized_pytest_env(tmp_path, tmp_path)
        try:
            proc = subprocess.run(
                [python_executable, "-c", probe_code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=probe_env,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise CodeEvolutionError(f"Failed to execute target Python {python_executable!r}: {exc}") from exc
    if proc.returncode != 0:
        raise CodeEvolutionError(
            f"Failed to inspect target Python {python_executable!r} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    try:
        parsed = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        raise CodeEvolutionError(f"Unexpected output probing {python_executable!r}: {proc.stdout.strip()!r}") from exc
    return bool(parsed[0]), bool(parsed[1])


def _sanitized_pytest_env(
    tree: Path,
    tmp_path: Path,
    *,
    extra_pythonpath: Sequence[Path] = (),
    extra_redact_keys: Sequence[str] = (),
) -> dict[str, str]:
    """Build a minimal allowlisted subprocess environment without caller secrets, GIT_*, or real HOME."""
    redact_exact = {k for k in extra_redact_keys if k}
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        if key in _ALLOWED_PYTEST_ENV_KEYS and key not in redact_exact:
            env[key] = val

    fake_home = tmp_path / "home"
    fake_tmp = tmp_path / "tmp"
    fake_home.mkdir(exist_ok=True)
    fake_tmp.mkdir(exist_ok=True)
    env["HOME"] = str(fake_home)
    env["XDG_CONFIG_HOME"] = str(fake_home / ".config")
    env["XDG_CACHE_HOME"] = str(fake_home / ".cache")
    env["XDG_DATA_HOME"] = str(fake_home / ".local" / "share")
    env["XDG_STATE_HOME"] = str(fake_home / ".local" / "state")
    env["HERMES_HOME"] = str(fake_home / ".hermes")
    env["TMPDIR"] = str(fake_tmp)
    env["TEMP"] = str(fake_tmp)
    env["TMP"] = str(fake_tmp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    py_entries: list[str] = [str(tree.resolve())]
    src_dir = tree / "src"
    if src_dir.is_dir():
        py_entries.append(str(src_dir.resolve()))
    for extra in extra_pythonpath:
        py_entries.append(str(extra.resolve()))
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    return env


def _run_subprocess_with_group_timeout(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess in its own process group and kill the whole group on timeout or interrupt."""
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=(os.name != "nt"),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except BaseException:
        if os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        else:
            proc.kill()
        try:
            proc.communicate(timeout=1)
        except BaseException:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            try:
                proc.wait(timeout=1)
            except BaseException:
                pass
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def run_isolated_pytest(
    target: TargetSpec,
    test_selectors: Sequence[str],
    *,
    candidate_source: Optional[str] = None,
    python_executable: Optional[str] = None,
    timeout_seconds: int = 120,
    collect_evidence: bool = False,
    extra_redact_env_keys: Sequence[str] = (),
) -> PytestOutcome:
    """Run pytest in a fresh disposable git clone without touching ``target.repo``."""
    if not test_selectors:
        raise CodeEvolutionError("At least one test selector is required")
    if type(timeout_seconds) is not int or timeout_seconds < 1:
        raise CodeEvolutionError("test_timeout_seconds must be a positive integer")

    normalized_pairs = [_normalize_test_spec(target.repo, s, target.rel_path) for s in test_selectors]
    test_rel_paths = [pair[0] for pair in normalized_pairs]
    selectors = [pair[1] for pair in normalized_pairs]
    python = _resolve_python(target.repo, python_executable)
    has_xdist = False
    if collect_evidence:
        has_monitoring, has_xdist = _probe_python_capabilities(python)
        if not has_monitoring:
            raise CodeEvolutionError("--repair-evidence requires CPython 3.12+ (sys.monitoring) in the target Python")

    with tempfile.TemporaryDirectory(prefix="hase-code-eval-") as tmp:
        tmp_path = Path(tmp)
        tree = tmp_path / "checkout"
        _clone_repo_pinned(target.repo, tree, target.base_sha)

        target_in_tree = _assert_no_symlinks(tree, target.rel_path)
        if _sha256_bytes(target_in_tree.read_bytes()) != target.baseline_sha256:
            raise CodeEvolutionError("Target file in disposable clone did not match baseline SHA")

        if candidate_source is not None:
            target_in_tree.write_bytes(candidate_source.encode("utf-8"))

        before_snapshot = _snapshot_test_files(tree, test_rel_paths, target.rel_path)
        junit_path = tmp_path / "junit.xml"
        evidence_path = tmp_path / "evidence.json"
        # Always place an empty boundary pytest.ini beside the checkout without passing -c:
        # pytest honours any config inside `tree` first (including .pytest.ini / pytest.toml /
        # pyproject.toml with [tool.pytest.*]) and stops parent traversal at `tmp_path/pytest.ini`.
        (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")

        cmd = [
            python,
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'pytest_cache'}",
            "--maxfail=0",
            "--rootdir",
            str(tree),
            "--tb=short",
            f"--junitxml={junit_path}",
        ]

        extra_py: list[Path] = []
        if collect_evidence:
            plugin_dir = tmp_path / "evidence_plugin"
            plugin_dir.mkdir()
            shutil.copy2(_VERIFICATION_DIR / "pytest_evidence.py", plugin_dir / "pytest_evidence.py")
            extra_py.append(plugin_dir)
            if has_xdist:
                cmd.extend(["-n", "0"])
            cmd.extend([
                "-p",
                "pytest_evidence",
                "--evidence-source",
                target.rel_path,
                "--evidence-out",
                str(evidence_path),
            ])
        cmd.extend(selectors)

        env = _sanitized_pytest_env(
            tree,
            tmp_path,
            extra_pythonpath=extra_py,
            extra_redact_keys=extra_redact_env_keys,
        )

        try:
            proc = _run_subprocess_with_group_timeout(
                cmd,
                cwd=tree,
                env=env,
                timeout_seconds=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return PytestOutcome(
                passed=False,
                returncode=124,
                total=0,
                failures=0,
                errors=1,
                skipped=0,
                node_outcomes={},
                failure_summary=f"pytest timed out after {timeout_seconds}s",
            )
        except OSError as exc:
            raise CodeEvolutionError(f"Failed to launch pytest with {python!r}: {exc}") from exc

        tamper = _verify_snapshot_unchanged(tree, before_snapshot)
        diff_proc = _run_git(tree, ["diff", "--name-only", "-z", "HEAD"])
        if tamper is None and diff_proc.returncode != 0:
            tamper = f"git diff integrity check failed: {diff_proc.stderr.strip()}"
        elif tamper is None:
            changed_tracked = [p for p in diff_proc.stdout.split("\x00") if p]
            expected_changed = [target.rel_path] if candidate_source is not None else []
            if changed_tracked != expected_changed:
                tamper = f"unexpected tracked file edits during pytest: {changed_tracked}"

        total, failures, errors, skipped, outcomes, summary = _parse_junit_xml(junit_path)
        junit_missing_or_bad = (
            not junit_path.is_file()
            or summary.startswith(("refused JUnit XML", "malformed JUnit XML"))
        )
        if proc.returncode != 0 and (not summary or junit_missing_or_bad):
            raw_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()[-12:]
            tail_text = "\n".join(raw_tail).strip()
            if tail_text:
                summary = f"{summary}\n{tail_text}" if summary else tail_text

        evidence_data: Optional[dict[str, Any]] = None
        if collect_evidence and evidence_path.is_file():
            try:
                parsed_report = json.loads(evidence_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                parsed_report = None
            if isinstance(parsed_report, dict):
                evidence_data = {
                    "report": parsed_report,
                    "stages": [proc.returncode],
                    "shell_exit": proc.returncode,
                }

        ok = (
            tamper is None
            and proc.returncode == 0
            and total > skipped
            and failures == 0
            and errors == 0
        )
        return PytestOutcome(
            passed=ok,
            returncode=proc.returncode,
            total=total,
            failures=failures,
            errors=errors,
            skipped=skipped,
            node_outcomes=outcomes,
            failure_summary=tamper or summary,
            evidence_report=evidence_data,
            tamper_reason=tamper,
        )


def _parses_as_single_function(snippet: str) -> bool:
    trimmed = _trim_blank_outer_lines(snippet)
    if not trimmed:
        return False
    first_line = _split_ast_lines(trimmed)[0]
    lead_match = re.match(r"^[ \t]*", first_line)
    lead = lead_match.group(0) if lead_match else ""
    cleaned = _dedent_preserving_strings(trimmed, lead).rstrip("\r\n")
    try:
        cleaned.encode("utf-8")
        mod = ast.parse(cleaned)
    except (SyntaxError, UnicodeEncodeError, ValueError, RecursionError, MemoryError):
        return False
    return len(mod.body) == 1 and isinstance(mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))


def _unwrap_outer_fence(snippet: str) -> str:
    m = _OUTER_FENCE_RE.match(snippet)
    return m.group(1) if m else snippet


def _extract_fenced_function(text: str) -> Optional[str]:
    """Return the last markdown-fenced block that parses as a single Python function."""
    lines = _split_ast_lines(text)
    opens: list[tuple[int, str]] = []
    closes: list[tuple[int, str]] = []
    for idx, raw in enumerate(lines):
        stripped = raw.rstrip("\r\n")
        mo = _OPEN_FENCE_LINE_RE.match(stripped)
        if mo:
            opens.append((idx, mo.group(1)))
        mc = _CLOSE_FENCE_LINE_RE.match(stripped)
        if mc:
            closes.append((idx, mc.group(1)))
    if not opens or not closes:
        return None
    opens_tail = opens[-40:]
    closes_tail = closes[-40:]
    for match_indent in (True, False):
        for close_idx, close_indent in reversed(closes_tail):
            for open_idx, open_indent in reversed(opens_tail):
                if open_idx >= close_idx:
                    continue
                if match_indent and open_indent != close_indent:
                    continue
                candidate = "".join(lines[open_idx + 1 : close_idx]).rstrip("\r\n")
                if _parses_as_single_function(candidate):
                    return candidate
    return None


def _extract_last_fence_fallback(text: str) -> Optional[str]:
    lines = _split_ast_lines(text)
    opens = [idx for idx, raw in enumerate(lines) if _OPEN_FENCE_LINE_RE.match(raw.rstrip("\r\n"))]
    closes = [idx for idx, raw in enumerate(lines) if _CLOSE_FENCE_LINE_RE.match(raw.rstrip("\r\n"))]
    for close_idx in reversed(closes):
        for open_idx in reversed(opens):
            if open_idx < close_idx:
                return "".join(lines[open_idx + 1 : close_idx]).rstrip("\r\n")
    return None


def _extract_code_block(text: str) -> str:
    """Extract the last parseable single-function block from tags or markdown fences."""
    tag_opens = [m.end() for m in _CODE_OPEN_RE.finditer(text)][-40:]
    tag_closes = [m.start() for m in _CODE_CLOSE_RE.finditer(text)][-40:]
    for close_pos in reversed(tag_closes):
        for open_pos in reversed(tag_opens):
            if open_pos >= close_pos:
                continue
            tag_body = text[open_pos:close_pos]
            if _parses_as_single_function(tag_body):
                return tag_body
            unwrapped = _unwrap_outer_fence(tag_body)
            if unwrapped != tag_body and _parses_as_single_function(unwrapped):
                return unwrapped
            fenced = _extract_fenced_function(tag_body)
            if fenced is not None:
                return fenced

    if _parses_as_single_function(text):
        return text
    unwrapped_text = _unwrap_outer_fence(text)
    if unwrapped_text != text and _parses_as_single_function(unwrapped_text):
        return unwrapped_text
    fenced_text = _extract_fenced_function(text)
    if fenced_text is not None:
        return fenced_text

    for close_pos in reversed(tag_closes):
        for open_pos in reversed(tag_opens):
            if open_pos < close_pos:
                return _unwrap_outer_fence(text[open_pos:close_pos])
    fallback_fence = _extract_last_fence_fallback(text)
    if fallback_fence is not None:
        return fallback_fence
    return text


LM_CODE_PROMPT = """You are repairing one Python function `{qualname}` in `{rel_path}`.

Baseline function (current HEAD):
```python
{current_function}
```
{last_candidate_section}
Surrounding module context (read-only — do NOT edit anything outside `{qualname}`):
```python
{module_context}
```

Observed pytest failures:
```
{failure_feedback}
```
{rejections_section}
Rules:
1. Return ONLY the complete revised Python definition for `{qualname}` inside <code>...</code> tags.
2. Preserve the exact function name, async/sync kind, signature (parameters, defaults, annotations), and decorators.
3. Fix the real logic defect causing the test failures; do not make docstring-only or formatting-only edits.
4. Do not include extra imports, helper classes, or code outside `{qualname}`.
"""


class LMCodeProposer:
    """Live reflection LM proposer backed by ``evolution.core.models.ModelFactory``."""

    def __init__(self, lm: Any, *, max_tokens: int = _DEFAULT_REFLECTION_MAX_TOKENS):
        if type(max_tokens) is not int or max_tokens < 1:
            raise CodeEvolutionError("max_tokens must be a positive integer")
        self.lm = lm
        self.max_tokens = max_tokens

    def propose(
        self,
        *,
        target: TargetSpec,
        current_function: str,
        module_context: str,
        failure_feedback: str,
        previous_rejections: list[str],
        iteration: int,
        last_candidate: Optional[str] = None,
    ) -> str:
        last_candidate_section = ""
        if last_candidate:
            last_candidate_section = (
                "\nLast attempted candidate (which produced the observed pytest failures below):\n"
                f"```python\n{last_candidate[:8000]}\n```\n"
            )
        rejections_section = ""
        if previous_rejections:
            joined = "\n".join(f"- {r}" for r in previous_rejections[-4:])
            rejections_section = f"\nPrevious proposals were rejected for:\n{joined}\n"
        clipped_context = module_context[:12_000]
        prompt = LM_CODE_PROMPT.format(
            qualname=target.qualname,
            rel_path=target.rel_path,
            current_function=current_function,
            last_candidate_section=last_candidate_section,
            module_context=clipped_context,
            failure_feedback=failure_feedback[:4000],
            rejections_section=rejections_section,
        )
        from dspy.lm15 import Config, Message, Request

        response = self.lm(
            Request(
                model=self.lm.model,
                messages=(Message.user(prompt),),
                config=Config(temperature=1.0, max_tokens=self.max_tokens),
            )
        )
        return _extract_code_block(response.text or "")


def _compare_candidate_against_baseline(
    baseline: PytestOutcome,
    candidate: PytestOutcome,
) -> Optional[str]:
    """Verify candidate passed every non-skipped baseline test with no dropped or newly skipped nodes."""
    if candidate.tamper_reason:
        return candidate.tamper_reason
    if not candidate.passed:
        return f"pytest failed (rc={candidate.returncode}, failures={candidate.failures}, errors={candidate.errors})"
    if set(candidate.node_outcomes.keys()) != set(baseline.node_outcomes.keys()):
        return "executed test set changed between baseline and candidate"
    for node, base_status in sorted(baseline.node_outcomes.items()):
        cand_status = candidate.node_outcomes[node]
        if base_status != "skipped":
            if cand_status == "skipped":
                return f"candidate introduced skipped test: {node}"
            if cand_status != "passed":
                return f"candidate did not pass {node} ({cand_status})"
        elif cand_status not in ("skipped", "passed"):
            return f"previously skipped test failed: {node} ({cand_status})"
    return None


def _validate_new_branch_name(repo: Path, branch_name: str) -> None:
    if not branch_name or branch_name.startswith("-") or branch_name == "HEAD":
        raise CodeEvolutionError(f"Invalid git branch name: {branch_name!r}")
    fmt = _run_git(repo, ["check-ref-format", "--branch", branch_name])
    if fmt.returncode != 0 or fmt.stdout.strip() != branch_name:
        raise CodeEvolutionError(f"Invalid git branch name: {branch_name!r}")
    exists = _run_git(repo, ["show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"])
    if exists.returncode == 0:
        raise CodeEvolutionError(f"Local branch already exists: {branch_name!r}")
    refs_proc = _run_git(repo, ["for-each-ref", "--format=%(refname:lstrip=2)", "refs/heads"])
    if refs_proc.returncode != 0:
        raise CodeEvolutionError(f"Failed to list local branches: {refs_proc.stderr.strip()}")
    for existing in refs_proc.stdout.splitlines():
        existing = existing.strip()
        if not existing:
            continue
        if (
            existing == branch_name
            or branch_name.startswith(f"{existing}/")
            or existing.startswith(f"{branch_name}/")
        ):
            raise CodeEvolutionError(
                f"Local branch name {branch_name!r} conflicts with existing branch {existing!r}"
            )


def _generate_git_diff(target: TargetSpec, candidate_source: str) -> bytes:
    """Generate a git-apply-compatible unified diff preserving exact EOF newlines and line endings."""
    with tempfile.TemporaryDirectory(prefix="hase-code-diff-") as tmp:
        tmp_path = Path(tmp)
        a_file = tmp_path / "a" / target.rel_path
        b_file = tmp_path / "b" / target.rel_path
        a_file.parent.mkdir(parents=True, exist_ok=True)
        b_file.parent.mkdir(parents=True, exist_ok=True)
        a_file.write_bytes(target.baseline_source.encode("utf-8"))
        b_file.write_bytes(candidate_source.encode("utf-8"))
        try:
            proc = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "-c",
                    "diff.external=",
                    "diff",
                    "--no-index",
                    "--no-color",
                    "--no-prefix",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--",
                    f"a/{target.rel_path}",
                    f"b/{target.rel_path}",
                ],
                cwd=str(tmp_path),
                capture_output=True,
                text=False,
                env=_clean_git_env(),
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise CodeEvolutionError(f"git diff failed: {exc}") from exc
        if proc.returncode not in (0, 1):
            stderr_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise CodeEvolutionError(f"git diff failed (rc={proc.returncode}): {stderr_text}")
        if not proc.stdout:
            raise CodeEvolutionError("git diff produced an empty patch")
        try:
            check_proc = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "apply",
                    "--check",
                    "-p1",
                    "-",
                ],
                input=proc.stdout,
                cwd=str(tmp_path / "a"),
                capture_output=True,
                text=False,
                env=_clean_git_env(),
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise CodeEvolutionError(f"git apply --check failed: {exc}") from exc
        if check_proc.returncode != 0:
            stderr_text = (check_proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise CodeEvolutionError(f"Generated patch failed git apply --check: {stderr_text}")
        return proc.stdout


def create_review_branch(
    target: TargetSpec,
    candidate_source: str,
    *,
    branch_name: str,
    commit_message: str,
) -> str:
    """Create a new local git branch in ``target.repo`` without touching its working tree."""
    _validate_new_branch_name(target.repo, branch_name)

    with tempfile.TemporaryDirectory(prefix="hase-code-branch-") as tmp:
        clone = Path(tmp) / "checkout"
        _clone_repo_pinned(target.repo, clone, target.base_sha)

        target_file = _assert_no_symlinks(clone, target.rel_path)
        if _sha256_bytes(target_file.read_bytes()) != target.baseline_sha256:
            raise CodeEvolutionError("Baseline SHA mismatch while creating review branch")
        target_file.write_bytes(candidate_source.encode("utf-8"))

        add = _run_git(clone, ["add", "--", target.rel_path])
        if add.returncode != 0:
            raise CodeEvolutionError(f"git add failed: {add.stderr.strip()}")

        user_name = _run_git(target.repo, ["config", "user.name"]).stdout.strip() or "Hermes Self-Evolution"
        user_email = _run_git(target.repo, ["config", "user.email"]).stdout.strip() or "evolution@local.invalid"
        commit_cmd = [
            "-c", f"user.name={user_name}",
            "-c", f"user.email={user_email}",
            "-c", "commit.gpgsign=false",
            "commit", "--quiet", "--no-verify", "-m", commit_message,
        ]
        commit = _run_git(clone, commit_cmd)
        if commit.returncode != 0:
            raise CodeEvolutionError(f"git commit failed: {commit.stderr.strip()}")

        commit_sha = _run_git(clone, ["rev-parse", "HEAD"]).stdout.strip()
        fetch = _run_git(
            target.repo,
            [
                "fetch", "--quiet", "--no-tags", "--no-write-fetch-head",
                "--no-recurse-submodules", str(clone), f"HEAD:refs/heads/{branch_name}",
            ],
        )
        if fetch.returncode != 0:
            raise CodeEvolutionError(f"Failed to create local branch {branch_name!r}: {fetch.stderr.strip()}")

    # Read-back verification inside target.repo against explicit refs/heads/ ref.
    ref_name = f"refs/heads/{branch_name}"
    ref_sha = _run_git(target.repo, ["rev-parse", "--verify", ref_name])
    if ref_sha.returncode != 0 or ref_sha.stdout.strip() != commit_sha:
        raise CodeEvolutionError("Branch ref SHA verification failed")
    diff_proc = _run_git(target.repo, ["diff", "--name-only", "-z", f"{target.base_sha}..{ref_name}"])
    diff_files = [p for p in diff_proc.stdout.split("\x00") if p]
    if diff_proc.returncode != 0 or diff_files != [target.rel_path]:
        raise CodeEvolutionError(f"Branch diff scope verification failed: {diff_files}")
    blob = _run_git(target.repo, ["show", f"{ref_name}:{target.rel_path}"], timeout=30, text=False)
    if blob.returncode != 0 or blob.stdout != candidate_source.encode("utf-8"):
        raise CodeEvolutionError("Branch blob content verification failed")
    return commit_sha


def _validate_baseline_evidence(target: TargetSpec, outcome: PytestOutcome) -> tuple[list[str], list[str]]:
    """Fail fast before LM spend if baseline pytest_evidence cannot satisfy repair_outcome.compare."""
    if outcome.tamper_reason:
        raise CodeEvolutionError(f"Baseline evidence test integrity failed: {outcome.tamper_reason}")
    if not outcome.evidence_report:
        raise CodeEvolutionError("Failed to collect baseline pytest_evidence report")
    report = outcome.evidence_report.get("report")
    if not isinstance(report, dict):
        raise CodeEvolutionError("Malformed baseline pytest_evidence report")
    if report.get("source_sha256") != target.baseline_sha256 or not report.get("source_unchanged"):
        raise CodeEvolutionError("Baseline pytest_evidence source digest mismatch")
    if any(outcome.evidence_report.get("stages", [])[1:]):
        raise CodeEvolutionError("Baseline pytest_evidence reported failing downstream stage")
    order = report.get("execution_order")
    nodes = report.get("nodes")
    if not isinstance(order, list) or not order or not isinstance(nodes, dict) or set(order) != set(nodes):
        raise CodeEvolutionError("Baseline pytest_evidence has inconsistent test inventory")
    red_targets = list(report.get("failed", []))
    if not red_targets:
        raise CodeEvolutionError("Baseline failing tests did not cover target source file (required by --repair-evidence)")
    non_red = set(order) - set(red_targets)
    bad_non_red = sorted(n for n in non_red if nodes.get(n) != [["call", "passed"]])
    if bad_non_red:
        raise CodeEvolutionError(
            "Baseline --repair-evidence requires all non-target-covering tests to pass cleanly "
            f"(no skips, setup errors, or uncovered failures; see {bad_non_red[:5]})"
        )
    return list(order), red_targets


def _factory_redact_env_keys(factory: Optional[ModelFactory]) -> tuple[str, ...]:
    if factory is None:
        return ()
    keys: set[str] = set()
    if factory.endpoint and factory.endpoint.api_key_env:
        keys.add(factory.endpoint.api_key_env)
    for spec in factory.roles.values():
        if spec.endpoint and spec.endpoint.api_key_env:
            keys.add(spec.endpoint.api_key_env)
    return tuple(sorted(keys))


def evolve_function(
    *,
    repo: Path,
    target_arg: str,
    target_tests: Sequence[str],
    regression_tests: Sequence[str] = (),
    proposer: Optional[CodeProposer] = None,
    iterations: int = 5,
    output_dir: Optional[Path] = None,
    test_timeout_seconds: int = 120,
    python_executable: Optional[str] = None,
    max_function_chars: Optional[int] = None,
    repair_evidence: bool = False,
    create_branch: bool = False,
    branch_name: Optional[str] = None,
    dry_run: bool = False,
    factory: Optional[ModelFactory] = None,
) -> dict[str, Any]:
    """Run the bounded single-function code evolution loop and persist artifacts."""
    if type(iterations) is not int or iterations < 1:
        raise CodeEvolutionError("iterations must be a positive integer")
    if type(test_timeout_seconds) is not int or test_timeout_seconds < 1:
        raise CodeEvolutionError("test_timeout_seconds must be a positive integer")
    if not target_tests:
        raise CodeEvolutionError("Provide at least one --test-path reproducing the target failure")

    target = resolve_target(repo, target_arg)
    # Validate all test selectors and require selected tests + conftest.py to match HEAD.
    all_test_rel_paths = [
        _normalize_test_spec(target.repo, sel, target.rel_path)[0]
        for sel in (*target_tests, *regression_tests)
    ]
    _verify_tests_clean_at_head(target.repo, all_test_rel_paths)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    slug = _slug(f"{Path(target.rel_path).stem}-{target.qualname}")
    chosen_branch = branch_name or f"evolve/code/{slug}-{ts}"
    if create_branch:
        _validate_new_branch_name(target.repo, chosen_branch)

    run_dir = (Path(output_dir) if output_dir else Path("./output")) / "code" / slug / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline.py").write_bytes(target.baseline_source.encode("utf-8"))
    redact_keys = _factory_redact_env_keys(factory)

    def _finish(status: str, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "repo_base_sha": target.base_sha,
            "target": f"{target.rel_path}::{target.qualname}",
            "baseline_sha256": target.baseline_sha256,
            "target_tests": list(target_tests),
            "regression_tests": list(regression_tests),
            "repair_evidence_enabled": repair_evidence,
            "run_dir": str(run_dir),
            **extra,
        }
        if factory is not None:
            payload["models"] = factory.describe()
            payload["lm_budget"] = factory.budget.snapshot()
        (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # 1. Baseline negative control: at least one target test must fail cleanly (rc=1, no collection/setup errors).
    baseline_target = run_isolated_pytest(
        target,
        target_tests,
        candidate_source=None,
        python_executable=python_executable,
        timeout_seconds=test_timeout_seconds,
        collect_evidence=repair_evidence and not regression_tests,
        extra_redact_env_keys=redact_keys,
    )
    if baseline_target.tamper_reason:
        raise CodeEvolutionError(f"Baseline target test integrity failed: {baseline_target.tamper_reason}")
    if baseline_target.passed:
        return _finish(
            "baseline_not_red",
            reason="Baseline already passes all target tests; a failing test is required as a negative control.",
            baseline_target=asdict(baseline_target),
        )
    if baseline_target.returncode != 1 or baseline_target.failures == 0 or baseline_target.errors > 0:
        raise CodeEvolutionError(
            f"Baseline target tests did not produce a clean test failure "
            f"(rc={baseline_target.returncode}, failures={baseline_target.failures}, errors={baseline_target.errors}): "
            f"{baseline_target.failure_summary}"
        )

    baseline_regression: Optional[PytestOutcome] = None
    if regression_tests:
        baseline_regression = run_isolated_pytest(
            target,
            regression_tests,
            candidate_source=None,
            python_executable=python_executable,
            timeout_seconds=test_timeout_seconds,
            collect_evidence=False,
            extra_redact_env_keys=redact_keys,
        )
        if baseline_regression.tamper_reason:
            raise CodeEvolutionError(
                f"Baseline regression test integrity failed: {baseline_regression.tamper_reason}"
            )
        if not baseline_regression.passed:
            return _finish(
                "baseline_regression_failed",
                reason="Baseline failed regression tests before evolution started.",
                baseline_target=asdict(baseline_target),
                baseline_regression=asdict(baseline_regression),
            )
        overlap = sorted(set(baseline_target.node_outcomes) & set(baseline_regression.node_outcomes))
        if overlap:
            raise CodeEvolutionError(
                f"--regression-test must be disjoint from --test-path (overlapping tests: {overlap[:5]})"
            )

    baseline_combined_evidence: Optional[PytestOutcome] = None
    required_evidence_nodes: list[str] = []
    red_evidence_targets: list[str] = []
    if repair_evidence:
        if regression_tests:
            baseline_combined_evidence = run_isolated_pytest(
                target,
                (*target_tests, *regression_tests),
                candidate_source=None,
                python_executable=python_executable,
                timeout_seconds=test_timeout_seconds,
                collect_evidence=True,
                extra_redact_env_keys=redact_keys,
            )
        else:
            baseline_combined_evidence = baseline_target
        required_evidence_nodes, red_evidence_targets = _validate_baseline_evidence(
            target, baseline_combined_evidence
        )

    if dry_run:
        return _finish(
            "dry_run",
            baseline_target_failures=baseline_target.failures,
            baseline_target_total=baseline_target.total,
            baseline_regression_total=baseline_regression.total if baseline_regression else 0,
        )

    active_proposer: CodeProposer
    if proposer is not None:
        active_proposer = proposer
    else:
        if factory is None:
            raise CodeEvolutionError("Either a proposer or a configured ModelFactory is required for live runs")
        active_proposer = LMCodeProposer(factory.lm("reflection"))

    attempts: list[AttemptRecord] = []
    rejections: list[str] = []
    latest_feedback = baseline_target.failure_summary
    last_candidate_fn: Optional[str] = None

    for iteration in range(1, iterations + 1):
        try:
            try:
                proposed_fn = active_proposer.propose(
                    target=target,
                    current_function=target.function_source,
                    module_context=target.baseline_source,
                    failure_feedback=latest_feedback,
                    previous_rejections=rejections,
                    iteration=iteration,
                    last_candidate=last_candidate_fn,
                )
            except BudgetExhausted as exc:
                return _finish(
                    "budget_exhausted",
                    budget_reason=exc.reason,
                    attempts=[asdict(a) for a in attempts],
                )
            except IncompleteGeneration as exc:
                reason = f"incomplete generation: {exc}"
                rejections.append(f"iter {iteration}: {reason}")
                attempts.append(AttemptRecord(iteration=iteration, stage="proposer", accepted=False, reason=reason))
                continue

            candidate_source, problems = validate_and_splice_candidate(
                target,
                proposed_fn,
                max_function_chars=max_function_chars,
            )
            if problems or candidate_source is None:
                reason = "; ".join(problems)
                rejections.append(f"iter {iteration}: {reason}")
                attempts.append(AttemptRecord(iteration=iteration, stage="static_gate", accepted=False, reason=reason))
                continue

            cand_sha = _sha256_text(candidate_source)
            cand_target = run_isolated_pytest(
                target,
                target_tests,
                candidate_source=candidate_source,
                python_executable=python_executable,
                timeout_seconds=test_timeout_seconds,
                collect_evidence=repair_evidence and not regression_tests,
                extra_redact_env_keys=redact_keys,
            )
            target_problem = _compare_candidate_against_baseline(baseline_target, cand_target)
            if target_problem:
                rejections.append(f"iter {iteration}: {target_problem}")
                latest_feedback = cand_target.failure_summary or target_problem
                last_candidate_fn = _trim_blank_outer_lines(proposed_fn)
                attempts.append(
                    AttemptRecord(
                        iteration=iteration,
                        stage="target_tests",
                        accepted=False,
                        reason=target_problem,
                        candidate_sha256=cand_sha,
                        target_tests_passed=False,
                    )
                )
                continue

            if baseline_regression is not None:
                cand_reg = run_isolated_pytest(
                    target,
                    regression_tests,
                    candidate_source=candidate_source,
                    python_executable=python_executable,
                    timeout_seconds=test_timeout_seconds,
                    collect_evidence=False,
                    extra_redact_env_keys=redact_keys,
                )
                reg_problem = _compare_candidate_against_baseline(baseline_regression, cand_reg)
                if reg_problem:
                    rejections.append(f"iter {iteration}: regression: {reg_problem}")
                    latest_feedback = cand_reg.failure_summary or reg_problem
                    last_candidate_fn = _trim_blank_outer_lines(proposed_fn)
                    attempts.append(
                        AttemptRecord(
                            iteration=iteration,
                            stage="regression_tests",
                            accepted=False,
                            reason=f"regression: {reg_problem}",
                            candidate_sha256=cand_sha,
                            target_tests_passed=True,
                            regression_tests_passed=False,
                        )
                    )
                    continue

            repair_outcome_result: Optional[dict[str, Any]] = None
            if repair_evidence:
                from evolution.verification.repair_outcome import compare as compare_repair

                assert baseline_combined_evidence is not None and baseline_combined_evidence.evidence_report is not None
                if regression_tests:
                    cand_combined = run_isolated_pytest(
                        target,
                        (*target_tests, *regression_tests),
                        candidate_source=candidate_source,
                        python_executable=python_executable,
                        timeout_seconds=test_timeout_seconds,
                        collect_evidence=True,
                        extra_redact_env_keys=redact_keys,
                    )
                else:
                    cand_combined = cand_target

                combined_problem = _compare_candidate_against_baseline(baseline_combined_evidence, cand_combined)
                if combined_problem:
                    reason = f"combined evidence run failed: {combined_problem}"
                    rejections.append(f"iter {iteration}: {reason}")
                    attempts.append(
                        AttemptRecord(
                            iteration=iteration,
                            stage="repair_evidence",
                            accepted=False,
                            reason=reason,
                            candidate_sha256=cand_sha,
                            target_tests_passed=True,
                            regression_tests_passed=True if baseline_regression else None,
                        )
                    )
                    continue
                if (
                    not cand_combined.evidence_report
                    or cand_combined.evidence_report.get("report", {}).get("source_sha256") != cand_sha
                ):
                    reason = "candidate pytest_evidence report missing or source digest mismatch"
                    rejections.append(f"iter {iteration}: {reason}")
                    attempts.append(
                        AttemptRecord(
                            iteration=iteration,
                            stage="repair_evidence",
                            accepted=False,
                            reason=reason,
                            candidate_sha256=cand_sha,
                            target_tests_passed=True,
                            regression_tests_passed=True if baseline_regression else None,
                        )
                    )
                    continue
                try:
                    repair_outcome_result = compare_repair(
                        required=required_evidence_nodes,
                        targets=red_evidence_targets,
                        baseline=baseline_combined_evidence.evidence_report,
                        candidate=cand_combined.evidence_report,
                    )
                except ValueError as exc:
                    reason = f"repair_outcome rejected candidate: {exc}"
                    rejections.append(f"iter {iteration}: {reason}")
                    attempts.append(
                        AttemptRecord(
                            iteration=iteration,
                            stage="repair_evidence",
                            accepted=False,
                            reason=reason,
                            candidate_sha256=cand_sha,
                            target_tests_passed=True,
                            regression_tests_passed=True if baseline_regression else None,
                            repair_decision="hold",
                        )
                    )
                    continue
                if repair_outcome_result.get("decision") != "repair_only":
                    reason = f"repair_outcome held candidate: {repair_outcome_result}"
                    rejections.append(f"iter {iteration}: {reason}")
                    attempts.append(
                        AttemptRecord(
                            iteration=iteration,
                            stage="repair_evidence",
                            accepted=False,
                            reason=reason,
                            candidate_sha256=cand_sha,
                            target_tests_passed=True,
                            regression_tests_passed=True if baseline_regression else None,
                            repair_decision=str(repair_outcome_result.get("decision")),
                        )
                    )
                    continue

            # All hard gates passed! Persist winning artifacts before optional branch creation.
            attempts.append(
                AttemptRecord(
                    iteration=iteration,
                    stage="accepted",
                    accepted=True,
                    reason="all gates passed",
                    candidate_sha256=cand_sha,
                    target_tests_passed=True,
                    regression_tests_passed=True if baseline_regression else None,
                    repair_decision=repair_outcome_result.get("decision") if repair_outcome_result else None,
                )
            )
            (run_dir / "candidate.py").write_bytes(candidate_source.encode("utf-8"))
            diff_bytes = _generate_git_diff(target, candidate_source)
            (run_dir / "patch.diff").write_bytes(diff_bytes)
            _finish(
                "improved",
                winning_iteration=iteration,
                candidate_sha256=cand_sha,
                attempts=[asdict(a) for a in attempts],
                repair_outcome=repair_outcome_result,
                branch=None,
                branch_commit=None,
            )

            created_branch: Optional[str] = None
            branch_commit: Optional[str] = None
            if create_branch:
                try:
                    branch_commit = create_review_branch(
                        target,
                        candidate_source,
                        branch_name=chosen_branch,
                        commit_message=f"evolve(code): repair {target.rel_path}::{target.qualname}",
                    )
                    created_branch = chosen_branch
                except Exception as exc:
                    return _finish(
                        "error",
                        error=f"{type(exc).__name__}: {exc}",
                        winning_iteration=iteration,
                        candidate_sha256=cand_sha,
                        attempts=[asdict(a) for a in attempts],
                        repair_outcome=repair_outcome_result,
                        branch=None,
                        branch_commit=None,
                    )

            return _finish(
                "improved",
                winning_iteration=iteration,
                candidate_sha256=cand_sha,
                attempts=[asdict(a) for a in attempts],
                repair_outcome=repair_outcome_result,
                branch=created_branch,
                branch_commit=branch_commit,
            )
        except Exception as exc:
            return _finish(
                "error",
                error=f"{type(exc).__name__}: {exc}",
                attempts=[asdict(a) for a in attempts],
            )

    return _finish("no_solution", attempts=[asdict(a) for a in attempts])


@click.command()
@click.option("--target", required=True, help="Target function as 'path/to/file.py::qualname'")
@click.option("--test-path", "target_tests", multiple=True, required=True,
              help="Pytest file/dir/node selector reproducing the bug (repeatable)")
@click.option("--regression-test", "regression_tests", multiple=True,
              help="Additional pytest selector(s) that must pass on both baseline and candidate (repeatable)")
@click.option("--repo", default=None, help="Target git repository path (default: auto-discover hermes-agent)")
@click.option("--iterations", default=5, show_default=True, type=int, help="Maximum mutation attempts")
@click.option("--optimizer-model", default="", help="Reflection LM model ID for proposing code repairs (required unless --dry-run)")
@click.option("--api-base", default=None, help="OpenAI-compatible endpoint URL")
@click.option("--api-key-env", default=None, help="Env var NAME holding the API key (requires --api-base; never the key itself)")
@click.option("--allow-remote-endpoint", is_flag=True, help="Permit a non-loopback/private https endpoint")
@click.option("--request-timeout", default=DEFAULT_TIMEOUT_SECONDS, show_default=True, type=float)
@click.option("--lm-retries", default=DEFAULT_NUM_RETRIES, show_default=True, type=int)
@click.option("--max-lm-calls", default=None, type=int, help="Hard cap on total LM calls")
@click.option("--max-wall-seconds", default=None, type=float, help="Wall-clock budget in seconds checked before each LM call")
@click.option("--test-timeout", default=120, show_default=True, type=int, help="Per-pytest timeout in seconds")
@click.option("--python", "python_executable", default=None, help="Python interpreter for isolated pytest runs")
@click.option("--output-dir", default=None, help="Directory for run artifacts (default: ./output)")
@click.option("--repair-evidence", is_flag=True, help="Require CPython 3.12+ pytest_evidence + repair_outcome.compare == repair_only")
@click.option("--create-branch", is_flag=True, help="Create a local git review branch on verified success (never pushes)")
@click.option("--branch-name", default=None, help="Explicit local branch name when --create-branch is set")
@click.option("--dry-run", is_flag=True, help="Verify target extraction and baseline red/green controls without calling an LM")
def main(
    target: str,
    target_tests: tuple[str, ...],
    regression_tests: tuple[str, ...],
    repo: Optional[str],
    iterations: int,
    optimizer_model: str,
    api_base: Optional[str],
    api_key_env: Optional[str],
    allow_remote_endpoint: bool,
    request_timeout: float,
    lm_retries: int,
    max_lm_calls: Optional[int],
    max_wall_seconds: Optional[float],
    test_timeout: int,
    python_executable: Optional[str],
    output_dir: Optional[str],
    repair_evidence: bool,
    create_branch: bool,
    branch_name: Optional[str],
    dry_run: bool,
) -> None:
    """Evolve a single Python function behind isolated pytest and AST gates."""
    try:
        if api_key_env and not api_base:
            raise CodeEvolutionError("--api-key-env requires --api-base")
        repo_path = resolve_hermes_agent_path(repo)
        factory: Optional[ModelFactory] = None
        if not dry_run:
            if not optimizer_model.strip():
                raise CodeEvolutionError("--optimizer-model is required for live runs (or pass --dry-run)")
            endpoint = (
                Endpoint(api_base=api_base, api_key_env=api_key_env, allow_remote=allow_remote_endpoint)
                if api_base
                else None
            )
            factory = ModelFactory(
                roles={"reflection": RoleSpec(optimizer_model, temperature=1.0, max_tokens=_DEFAULT_REFLECTION_MAX_TOKENS)},
                endpoint=endpoint,
                timeout=request_timeout,
                num_retries=lm_retries,
                budget=CallBudget(max_calls=max_lm_calls, max_seconds=max_wall_seconds),
            )
            # Resolve keys up front so configuration errors fail before any pytest run.
            factory.kwargs_for("reflection")
        result = evolve_function(
            repo=repo_path,
            target_arg=target,
            target_tests=target_tests,
            regression_tests=regression_tests,
            iterations=iterations,
            output_dir=Path(output_dir) if output_dir else None,
            test_timeout_seconds=test_timeout,
            python_executable=python_executable,
            repair_evidence=repair_evidence,
            create_branch=create_branch,
            branch_name=branch_name,
            dry_run=dry_run,
            factory=factory,
        )
    except (CodeEvolutionError, ModelConfigError, OSError) as exc:
        click.echo(json.dumps({"status": "error", "error": str(exc)}), err=True)
        sys.exit(EXIT_ERROR)
    click.echo(json.dumps(result, indent=2), err=(result.get("status") == "error"))
    sys.exit(STATUS_EXIT_CODES.get(result["status"], EXIT_ERROR))


if __name__ == "__main__":
    main()
