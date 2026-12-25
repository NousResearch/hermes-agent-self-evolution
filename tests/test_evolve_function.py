"""Tests for focused Phase 4 single-function code evolution (`evolution.code.evolve_function`)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import evolution.code.evolve_function as evolve_mod
from evolution.code.evolve_function import (
    EXIT_BUDGET,
    EXIT_ERROR,
    EXIT_NO_SOLUTION,
    EXIT_OK,
    EXIT_SKIPPED,
    CodeEvolutionError,
    LMCodeProposer,
    _extract_code_block,
    _probe_python_capabilities,
    _run_subprocess_with_group_timeout,
    evolve_function,
    main,
    resolve_target,
    validate_and_splice_candidate,
)
from evolution.core.models import BudgetExhausted, IncompleteGeneration


DOMAIN_MODULE = '''"""Pricing helpers for domain-logic evolution tests."""

DEFAULT_FEE = 0.01


def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    """Return expected net profit for a single decimal-odds wager."""
    # Bug: does not reject invalid probabilities/stakes and ignores zero-stake edge case.
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))


class PricingEngine:
    @staticmethod
    def net_edge(win_prob: float, decimal_odds: float) -> float:
        return win_prob * decimal_odds - 1.0
'''

DOMAIN_TESTS = '''import pytest
from pkg.pricing import expected_value


def test_fair_coin_positive_ev():
    assert expected_value(0.5, 2.2, 100.0) == pytest.approx(10.0)


def test_zero_stake_returns_zero():
    assert expected_value(0.6, 2.0, 0.0) == 0.0


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        expected_value(1.5, 2.0, 10.0)
    with pytest.raises(ValueError):
        expected_value(0.5, 0.5, 10.0)
    with pytest.raises(ValueError):
        expected_value(0.5, 2.0, -5.0)
'''

REGRESSION_TESTS = '''import pytest
from pkg.pricing import DEFAULT_FEE, PricingEngine, expected_value


def test_negative_ev_preserved():
    assert expected_value(0.4, 2.0, 50.0) == pytest.approx(-10.0)


def test_engine_net_edge():
    assert PricingEngine.net_edge(0.5, 2.1) == pytest.approx(0.05)
    assert DEFAULT_FEE == 0.01
'''

FIXED_EXPECTED_VALUE = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    """Return expected net profit for a single decimal-odds wager."""
    if not (0.0 <= win_prob <= 1.0):
        raise ValueError("win_prob must be in [0, 1]")
    if decimal_odds <= 1.0:
        raise ValueError("decimal_odds must be > 1.0")
    if stake < 0.0:
        raise ValueError("stake must be non-negative")
    if stake == 0.0:
        return 0.0
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _make_sample_repo(
    tmp_path: Path,
    *,
    module_source: str = DOMAIN_MODULE,
    target_tests: str = DOMAIN_TESTS,
    regression_tests: str = REGRESSION_TESTS,
) -> Path:
    repo = tmp_path / "sample-repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "pricing.py").write_text(module_source, encoding="utf-8")
    (repo / "tests" / "test_pricing.py").write_text(target_tests, encoding="utf-8")
    (repo / "tests" / "test_regression.py").write_text(regression_tests, encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo


class _SequenceProposer:
    def __init__(self, proposals: list[str]):
        self.proposals = list(proposals)
        self.calls = 0
        self.seen_feedback: list[str] = []
        self.seen_rejections: list[list[str]] = []
        self.seen_last_candidates: list[str | None] = []

    def propose(
        self,
        *,
        target,
        current_function,
        module_context,
        failure_feedback,
        previous_rejections,
        iteration,
        last_candidate=None,
    ) -> str:
        self.calls += 1
        self.seen_feedback.append(failure_feedback)
        self.seen_rejections.append(list(previous_rejections))
        self.seen_last_candidates.append(last_candidate)
        return self.proposals[iteration - 1]


class _BudgetProposer:
    def propose(self, **kwargs) -> str:
        raise BudgetExhausted("1 LM calls", "reflection")


def test_validate_and_splice_guardrails(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    target = resolve_target(repo, "pkg/pricing.py::expected_value")

    # Signature change rejected.
    bad_sig = FIXED_EXPECTED_VALUE.replace("stake: float", "amount: float")
    src, probs = validate_and_splice_candidate(target, bad_sig)
    assert src is None and any("signature" in p for p in probs)

    # Return annotation change rejected.
    bad_ret = FIXED_EXPECTED_VALUE.replace("-> float:", "-> int:")
    src, probs = validate_and_splice_candidate(target, bad_ret)
    assert src is None and any("return type" in p for p in probs)

    # Docstring/comment-only edit rejected.
    doc_only = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    """Updated docstring only."""
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    src, probs = validate_and_splice_candidate(target, doc_only)
    assert src is None and any("no executable logic change" in p for p in probs)

    # Extra top-level import/statement rejected.
    multi_stmt = "import os\n" + FIXED_EXPECTED_VALUE
    src, probs = validate_and_splice_candidate(target, multi_stmt)
    assert src is None and any("exactly one function" in p for p in probs)

    # Valid fix splices cleanly and preserves surrounding code verbatim.
    src, probs = validate_and_splice_candidate(target, FIXED_EXPECTED_VALUE)
    assert probs == [] and src is not None
    assert "DEFAULT_FEE = 0.01" in src
    assert "class PricingEngine:" in src


def test_decorated_class_method_preservation(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    target = resolve_target(repo, "pkg/pricing.py::PricingEngine.net_edge")
    assert target.decorator_start_lineno < target.start_lineno

    # Dropping decorator in proposal still preserves the existing @staticmethod.
    revised = '''def net_edge(win_prob: float, decimal_odds: float) -> float:
    if not (0.0 <= win_prob <= 1.0):
        raise ValueError("bad prob")
    return win_prob * decimal_odds - 1.0
'''
    src, probs = validate_and_splice_candidate(target, revised)
    assert probs == [] and src is not None
    assert "    @staticmethod\n    def net_edge" in src

    # Changing decorator is rejected.
    bad_dec = '''@classmethod
def net_edge(win_prob: float, decimal_odds: float) -> float:
    return win_prob * decimal_odds - 1.0
'''
    src, probs = validate_and_splice_candidate(target, bad_dec)
    assert src is None and any("decorators" in p for p in probs)


def test_resolve_target_rejects_dirty_untracked_symlink_and_test_files(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)

    # Test file target refused.
    with pytest.raises(CodeEvolutionError, match="test file"):
        resolve_target(repo, "tests/test_pricing.py::test_fair_coin_positive_ev")

    # Path traversal refused.
    with pytest.raises(CodeEvolutionError):
        resolve_target(repo, "../pricing.py::expected_value")

    # Dirty target file refused.
    (repo / "pkg" / "pricing.py").write_text(DOMAIN_MODULE + "# dirty\n", encoding="utf-8")
    with pytest.raises(CodeEvolutionError, match="uncommitted changes"):
        resolve_target(repo, "pkg/pricing.py::expected_value")
    _git(repo, "checkout", "--", "pkg/pricing.py")

    # Symlink target refused.
    sym = repo / "pkg" / "alias.py"
    sym.symlink_to(repo / "pkg" / "pricing.py")
    with pytest.raises(CodeEvolutionError, match="Symlink"):
        resolve_target(repo, "pkg/alias.py::expected_value")


def test_end_to_end_evolution_gates_and_safe_branch(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    # Leave an unrelated dirty file in the user's working tree to prove it is never disturbed.
    dirty_note = repo / "scratch_note.txt"
    dirty_note.write_text("keep me untouched\n", encoding="utf-8")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # 1: docstring-only (static gate rejects)
    # 2: still fails target test (target gate rejects)
    # 3: passes target test but breaks regression test (regression gate rejects)
    # 4: clean fix (accepted!)
    still_buggy = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    if stake < 0.0:
        raise ValueError("stake")
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    breaks_regression = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    if not (0.0 <= win_prob <= 1.0) or decimal_odds <= 1.0 or stake < 0.0:
        raise ValueError("bad input")
    if stake == 0.0:
        return 0.0
    if win_prob < 0.45:
        return 999.0
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    doc_only = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    """Only changed docs."""
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    proposer = _SequenceProposer([doc_only, still_buggy, breaks_regression, FIXED_EXPECTED_VALUE])

    out_dir = tmp_path / "out"
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        regression_tests=["tests/test_regression.py"],
        proposer=proposer,
        iterations=5,
        output_dir=out_dir,
        python_executable=sys.executable,
        create_branch=True,
        branch_name="evolve/fix-expected-value",
    )

    assert res["status"] == "improved"
    assert res["winning_iteration"] == 4
    assert res["branch"] == "evolve/fix-expected-value"
    assert [a["stage"] for a in res["attempts"]] == [
        "static_gate",
        "target_tests",
        "regression_tests",
        "accepted",
    ]
    # Feedback, rejections, and last failed candidate propagate across iterations.
    assert proposer.seen_last_candidates[0] is None
    assert proposer.seen_last_candidates[1] is None  # static_gate rejection kept baseline feedback
    assert "if stake < 0.0:" in (proposer.seen_last_candidates[2] or "")
    assert "if win_prob < 0.45:" in (proposer.seen_last_candidates[3] or "")
    assert any("test_invalid_inputs_rejected" in fb for fb in proposer.seen_feedback[:2])
    assert any("test_negative_ev_preserved" in proposer.seen_feedback[3] for _ in [0])
    assert len(proposer.seen_rejections[3]) == 3
    run_dir = Path(res["run_dir"])
    assert (run_dir / "baseline.py").is_file()
    assert (run_dir / "candidate.py").is_file()
    assert (run_dir / "patch.diff").is_file()
    assert (run_dir / "metrics.json").is_file()

    # Original working tree & HEAD untouched.
    assert _git(repo, "rev-parse", "HEAD") == base_sha
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert dirty_note.read_text(encoding="utf-8") == "keep me untouched\n"
    assert (repo / "pkg" / "pricing.py").read_text(encoding="utf-8") == DOMAIN_MODULE

    # Local review branch contains ONLY pkg/pricing.py with exact winning bytes.
    diff_files = _git(repo, "diff", "--name-only", f"{base_sha}..evolve/fix-expected-value").splitlines()
    assert diff_files == ["pkg/pricing.py"]
    branch_blob = _git(repo, "show", "evolve/fix-expected-value:pkg/pricing.py")
    assert branch_blob.strip() == (run_dir / "candidate.py").read_text(encoding="utf-8").strip()

    # Refuses to overwrite an existing branch name UP FRONT (before any LM calls).
    second_proposer = _SequenceProposer([FIXED_EXPECTED_VALUE])
    with pytest.raises(CodeEvolutionError, match="already exists"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            proposer=second_proposer,
            iterations=1,
            output_dir=out_dir,
            python_executable=sys.executable,
            create_branch=True,
            branch_name="evolve/fix-expected-value",
        )
    assert second_proposer.calls == 0


def test_candidate_never_imported_in_optimizer_process(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    sentinel_candidate = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    import sys as _sys
    _sys._hase_candidate_ran_in_process = True
    if not (0.0 <= win_prob <= 1.0) or decimal_odds <= 1.0 or stake < 0.0:
        raise ValueError("bad")
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([sentinel_candidate]),
        iterations=1,
        output_dir=tmp_path / "out",
        python_executable=sys.executable,
    )
    assert res["status"] == "improved"
    assert not hasattr(sys, "_hase_candidate_ran_in_process")
    assert "pkg.pricing" not in sys.modules


def test_rejects_skip_cheating_and_test_file_tampering(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)

    skip_cheater = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    import pytest
    if not (0.0 <= win_prob <= 1.0):
        pytest.skip("cheat")
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    tamper_cheater = r'''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    from pathlib import Path
    Path("tests/test_pricing.py").write_text("def test_fake(): assert True\n")
    if not (0.0 <= win_prob <= 1.0) or decimal_odds <= 1.0 or stake < 0.0:
        raise ValueError("bad")
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([skip_cheater, tamper_cheater]),
        iterations=2,
        output_dir=tmp_path / "out",
        python_executable=sys.executable,
    )
    assert res["status"] == "no_solution"
    assert "skipped" in res["attempts"][0]["reason"]
    assert "modified during pytest" in res["attempts"][1]["reason"]


def test_baseline_controls_and_budget_exhaustion(tmp_path: Path) -> None:
    # Baseline already passes -> baseline_not_red (negative control).
    passing_repo = _make_sample_repo(
        tmp_path / "pass",
        module_source=DOMAIN_MODULE.replace(
            DOMAIN_MODULE[DOMAIN_MODULE.index("def expected_value"):DOMAIN_MODULE.index("class PricingEngine")],
            FIXED_EXPECTED_VALUE + "\n\n",
        ),
    )
    res = evolve_function(
        repo=passing_repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([]),
        iterations=1,
        output_dir=tmp_path / "out-pass",
        python_executable=sys.executable,
    )
    assert res["status"] == "baseline_not_red"

    # Budget exhausted -> clean stop with no branch.
    red_repo = _make_sample_repo(tmp_path / "red")
    res_budget = evolve_function(
        repo=red_repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_BudgetProposer(),
        iterations=2,
        output_dir=tmp_path / "out-budget",
        python_executable=sys.executable,
        create_branch=True,
    )
    assert res_budget["status"] == "budget_exhausted"
    assert res_budget["budget_reason"] == "1 LM calls"

    # Overlapping target and regression tests refused.
    with pytest.raises(CodeEvolutionError, match="disjoint"):
        evolve_function(
            repo=red_repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            regression_tests=["tests/test_pricing.py::test_fair_coin_positive_ev"],
            proposer=_SequenceProposer([]),
            iterations=1,
            output_dir=tmp_path / "out-overlap",
            python_executable=sys.executable,
        )


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires CPython 3.12+")
def test_repair_evidence_integrates_with_repair_outcome(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        regression_tests=["tests/test_regression.py"],
        proposer=_SequenceProposer([FIXED_EXPECTED_VALUE]),
        iterations=1,
        output_dir=tmp_path / "out-ev",
        python_executable=sys.executable,
        repair_evidence=True,
    )
    assert res["status"] == "improved"
    assert res["repair_outcome"]["decision"] == "repair_only"
    assert res["repair_outcome"]["unresolved"] == 0
    assert res["repair_outcome"]["regressions"] == 0


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires CPython 3.12+")
def test_repair_evidence_rejects_uncovered_baseline_failure(tmp_path: Path) -> None:
    uncovered_tests = '''def test_never_calls_pricing():
    assert 1 == 2
'''
    repo = _make_sample_repo(tmp_path / "uncovered", target_tests=uncovered_tests)
    proposer = _SequenceProposer([FIXED_EXPECTED_VALUE])
    with pytest.raises(CodeEvolutionError, match="did not cover target source file"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            proposer=proposer,
            iterations=1,
            output_dir=tmp_path / "out-uncovered",
            python_executable=sys.executable,
            repair_evidence=True,
        )
    assert proposer.calls == 0


def test_splice_form_feed_multiline_strings_and_crlf(tmp_path: Path) -> None:
    # Form feed before function + CRLF endings + method with triple-quoted string.
    module = (
        "# header\r\n"
        "BEFORE = 1\f# form feed does not start a new AST line\r\n"
        "\r\n"
        "class Formatter:\r\n"
        "    def render(self, name: str) -> str:\r\n"
        '        return """hello\r\n'
        'world\r\n'
        '"""\r\n'
        "\r\n"
        "AFTER = 2\r\n"
    )
    repo = _make_sample_repo(tmp_path / "ff", module_source=module)
    target = resolve_target(repo, "pkg/pricing.py::Formatter.render")

    revised = (
        "def render(self, name: str) -> str:\n"
        '    header = """line1\n'
        '\n'
        'line3\n'
        '"""\n'
        "    return header + name\n"
    )
    src, probs = validate_and_splice_candidate(target, revised)
    assert probs == [] and src is not None
    assert "BEFORE = 1\f# form feed" in src
    assert "AFTER = 2\r\n" in src
    # Multiline string interior lines were NOT re-indented with class indent.
    ns: dict[str, Any] = {}
    exec(compile(src, "<test>", "exec"), ns)
    rendered = ns["Formatter"].render(None, "!")
    assert rendered == "line1\n\nline3\n!"


def test_baseline_rejects_collection_errors_and_dirty_tests(tmp_path: Path) -> None:
    broken_test = "import nonexistent_module_xyz_123\ndef test_x(): assert True\n"
    repo = _make_sample_repo(tmp_path / "collect", target_tests=broken_test)
    with pytest.raises(CodeEvolutionError, match="clean test failure"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-collect",
            python_executable=sys.executable,
        )

    # Dirty test file rejected before running against stale HEAD tests.
    clean_repo = _make_sample_repo(tmp_path / "dirty-test")
    (clean_repo / "tests" / "test_pricing.py").write_text(DOMAIN_TESTS + "# edited\n", encoding="utf-8")
    with pytest.raises(CodeEvolutionError, match="uncommitted changes"):
        evolve_function(
            repo=clean_repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-dirty-test",
            python_executable=sys.executable,
        )


def test_rejects_skip_swap_cheat_per_node(tmp_path: Path) -> None:
    # Baseline: test_a fails, test_b is skipped (skip count == 1).
    # Candidate swaps them: test_a skipped, test_b passes (skip count STILL == 1!).
    swap_tests = '''import pytest
from pkg.pricing import expected_value

def test_a():
    assert expected_value(0.5, 2.0, 0.0) == 0.0
    with pytest.raises(ValueError):
        expected_value(1.5, 2.0, 10.0)

def test_b():
    if expected_value(0.5, 2.0, 10.0) == 0.0:
        pytest.skip("baseline skip")
    assert True
'''
    repo = _make_sample_repo(tmp_path / "swap", target_tests=swap_tests)
    swap_cheater = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    import pytest
    if win_prob > 1.0:
        pytest.skip("swapped skip")
    return 1.0 if stake > 0 else 0.0
'''
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([swap_cheater]),
        iterations=1,
        output_dir=tmp_path / "out-swap",
        python_executable=sys.executable,
    )
    assert res["status"] == "no_solution"
    assert "skipped test" in res["attempts"][0]["reason"]


def test_git_env_isolation_hooks_disabled_and_secrets_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_sample_repo(tmp_path / "iso")
    base_sha = _git(repo, "rev-parse", "HEAD")
    sentinel_hook_file = tmp_path / "hook_ran.txt"
    hooks_dir = tmp_path / "hooks"
    hooks_dir.mkdir()
    for hook_name in ("post-checkout", "post-commit", "prepare-commit-msg"):
        hook = hooks_dir / hook_name
        hook.write_text(f"#!/bin/sh\necho ran >> {sentinel_hook_file}\n", encoding="utf-8")
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    _git(repo, "config", "core.hooksPath", str(hooks_dir))

    # Poison caller env with GIT_DIR pointing at repo AND a secret API key.
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repo))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-do-not-leak")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nonexistent_filter_that_would_break_tests")

    secret_probe_candidate = '''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    import os
    assert "OPENAI_API_KEY" not in os.environ
    assert "GIT_DIR" not in os.environ
    assert "PYTEST_ADDOPTS" not in os.environ
    if not (0.0 <= win_prob <= 1.0) or decimal_odds <= 1.0 or stake < 0.0:
        raise ValueError("bad")
    if stake == 0.0:
        return 0.0
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([secret_probe_candidate]),
        iterations=1,
        output_dir=tmp_path / "out-iso",
        python_executable=sys.executable,
        create_branch=True,
        branch_name="evolve/isolated",
    )
    assert res["status"] == "improved"
    assert not sentinel_hook_file.exists()
    # Caller repo HEAD and working tree untouched despite GIT_DIR/GIT_WORK_TREE in env.
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    assert _git(repo, "rev-parse", "HEAD") == base_sha
    assert _git(repo, "status", "--short") == ""


def test_incomplete_generation_and_provider_errors_persist_metrics(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path / "errs")

    class _FlakyProposer:
        def propose(self, *, iteration, **kwargs) -> str:
            if iteration == 1:
                raise IncompleteGeneration("hit length limit")
            if iteration == 2:
                raise RuntimeError("upstream 502")
            return FIXED_EXPECTED_VALUE

    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_FlakyProposer(),
        iterations=3,
        output_dir=tmp_path / "out-errs",
        python_executable=sys.executable,
    )
    assert res["status"] == "error"
    assert "RuntimeError: upstream 502" in res["error"]
    assert len(res["attempts"]) == 1
    assert res["attempts"][0]["stage"] == "proposer"
    assert "incomplete generation" in res["attempts"][0]["reason"]
    metrics = json.loads((Path(res["run_dir"]) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "error"


def test_extract_code_block_and_lm_proposer(tmp_path: Path) -> None:
    # Fences inside <code> tags and indented decorated methods preserve leading indent.
    wrapped = "Here you go:\n<code>\n```python\n    @staticmethod\n    def f(x):\n        return x + 1\n```\n</code>"
    extracted = _extract_code_block(wrapped)
    assert extracted.startswith("    @staticmethod\n    def f(x):")

    repo = _make_sample_repo(tmp_path / "lm")
    target = resolve_target(repo, "pkg/pricing.py::expected_value")
    captured: list[Any] = []

    class _FakeLM:
        model = "openai/fake"

        def __call__(self, req):
            captured.append(req)
            return SimpleNamespace(text=f"<code>\n{FIXED_EXPECTED_VALUE}</code>")

    proposer = LMCodeProposer(_FakeLM())
    out = proposer.propose(
        target=target,
        current_function=target.function_source,
        module_context=target.baseline_source,
        failure_feedback="FAIL test_invalid",
        previous_rejections=["iter 1: still buggy"],
        iteration=2,
        last_candidate="def expected_value(...): return 0.0",
    )
    assert "def expected_value" in out
    prompt_text = captured[0].messages[0].text
    assert "Last attempted candidate" in prompt_text
    assert "def expected_value(...): return 0.0" in prompt_text
    assert "iter 1: still buggy" in prompt_text


def test_cli_exit_codes_and_arg_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_sample_repo(tmp_path)
    runner = CliRunner()

    dry = runner.invoke(
        main,
        [
            "--repo", str(repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--regression-test", "tests/test_regression.py",
            "--output-dir", str(tmp_path / "cli-out"),
            "--python", sys.executable,
            "--dry-run",
        ],
    )
    assert dry.exit_code == EXIT_OK, dry.output
    payload = json.loads(dry.output)
    assert payload["status"] == "dry_run"
    assert payload["baseline_target_failures"] == 1
    assert payload["baseline_regression_total"] == 2

    # Missing --optimizer-model -> EXIT_ERROR
    missing_model = runner.invoke(
        main,
        [
            "--repo", str(repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--python", sys.executable,
        ],
    )
    assert missing_model.exit_code == EXIT_ERROR

    # --api-key-env without --api-base -> EXIT_ERROR
    dangling_key = runner.invoke(
        main,
        [
            "--repo", str(repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--optimizer-model", "openai/fake",
            "--api-key-env", "MY_KEY",
            "--python", sys.executable,
        ],
    )
    assert dangling_key.exit_code == EXIT_ERROR

    # Passing baseline -> EXIT_SKIPPED
    passing_repo = _make_sample_repo(
        tmp_path / "cli-pass",
        module_source=DOMAIN_MODULE.replace(
            DOMAIN_MODULE[DOMAIN_MODULE.index("def expected_value"):DOMAIN_MODULE.index("class PricingEngine")],
            FIXED_EXPECTED_VALUE + "\n\n",
        ),
    )
    skipped = runner.invoke(
        main,
        [
            "--repo", str(passing_repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--output-dir", str(tmp_path / "cli-pass-out"),
            "--python", sys.executable,
            "--dry-run",
        ],
    )
    assert skipped.exit_code == EXIT_SKIPPED

    # No solution -> EXIT_NO_SOLUTION, budget exhausted -> EXIT_BUDGET
    monkeypatch.setattr(
        "evolution.code.evolve_function.evolve_function",
        lambda **kw: {"status": "no_solution"},
    )
    no_sol = runner.invoke(
        main,
        [
            "--repo", str(repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--optimizer-model", "openai/fake",
            "--api-base", "http://127.0.0.1:8000/v1",
            "--python", sys.executable,
        ],
    )
    assert no_sol.exit_code == EXIT_NO_SOLUTION

    monkeypatch.setattr(
        "evolution.code.evolve_function.evolve_function",
        lambda **kw: {"status": "budget_exhausted"},
    )
    budget = runner.invoke(
        main,
        [
            "--repo", str(repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--optimizer-model", "openai/fake",
            "--api-base", "http://127.0.0.1:8000/v1",
            "--python", sys.executable,
        ],
    )
    assert budget.exit_code == EXIT_BUDGET


def test_conftest_and_pytest_config_git_aware_checks(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path / "b1")
    (repo / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "add gitignore")

    # Ignored in-tree virtualenv conftest.py AND nested git repo conftest.py must be ignored.
    venv_conf = repo / ".venv" / "lib" / "site-packages" / "numpy" / "conftest.py"
    venv_conf.parent.mkdir(parents=True, exist_ok=True)
    venv_conf.write_text("# venv conftest\n", encoding="utf-8")

    nested = repo / "vendor" / "subrepo"
    (nested / "tests").mkdir(parents=True, exist_ok=True)
    _git(nested, "init", "-b", "main")
    (nested / "tests" / "conftest.py").write_text("# nested repo conftest\n", encoding="utf-8")

    dry = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        dry_run=True,
        output_dir=tmp_path / "out-b1-ok",
        python_executable=sys.executable,
    )
    assert dry["status"] == "dry_run"

    # Untracked ancestor conftest.py must be rejected.
    ancestor_conf = repo / "tests" / "conftest.py"
    ancestor_conf.write_text("# untracked ancestor\n", encoding="utf-8")
    with pytest.raises(CodeEvolutionError, match="not tracked at HEAD"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-b1-untracked",
            python_executable=sys.executable,
        )

    # Commit conftest.py, then delete it from working tree -> must be rejected.
    _git(repo, "add", "tests/conftest.py")
    _git(repo, "commit", "-m", "track conftest")
    ancestor_conf.unlink()
    with pytest.raises(CodeEvolutionError, match="missing or invalid"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-b1-deleted",
            python_executable=sys.executable,
        )
    _git(repo, "checkout", "--", "tests/conftest.py")

    # Dirty dedicated pytest.ini must be rejected.
    (repo / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    _git(repo, "add", "pytest.ini")
    _git(repo, "commit", "-m", "add pytest.ini")
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -k nope\n", encoding="utf-8")
    with pytest.raises(CodeEvolutionError, match="uncommitted changes"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-b1-ini",
            python_executable=sys.executable,
        )


def test_pytest_config_boundary_and_native_config_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Place a hostile pytest.ini in parent TMPDIR; repo has pyproject.toml without [tool.pytest].
    outer_tmp = tmp_path / "outer_tmp"
    outer_tmp.mkdir()
    (outer_tmp / "pytest.ini").write_text("[pytest]\nminversion = 999.0\n", encoding="utf-8")
    monkeypatch.setenv("TMPDIR", str(outer_tmp))

    repo = _make_sample_repo(tmp_path / "no-pytest-section")
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-m", "add pyproject without pytest section")

    dry = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        dry_run=True,
        output_dir=tmp_path / "out-boundary",
        python_executable=sys.executable,
    )
    assert dry["status"] == "dry_run"
    assert dry["baseline_target_failures"] == 1

    # Native .pytest.ini, pytest.toml, and .pytest.toml must all be honoured.
    custom_tests = '''import pytest
from pkg.pricing import expected_value

def check_invalid_prob():
    with pytest.raises(ValueError):
        expected_value(1.5, 2.0, 10.0)
'''
    configs = [
        (".pytest.ini", "[pytest]\npython_functions = check_*\n"),
        ("pytest.toml", '[pytest]\npython_functions = ["check_*"]\n'),
        (".pytest.toml", '[pytest]\npython_functions = ["check_*"]\n'),
    ]
    for idx, (cfg_name, cfg_body) in enumerate(configs):
        cfg_repo = _make_sample_repo(tmp_path / f"cfg-{idx}", target_tests=custom_tests)
        (cfg_repo / cfg_name).write_text(cfg_body, encoding="utf-8")
        _git(cfg_repo, "add", cfg_name)
        _git(cfg_repo, "commit", "-m", f"add {cfg_name}")
        res = evolve_function(
            repo=cfg_repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / f"out-cfg-{idx}",
            python_executable=sys.executable,
        )
        assert res["status"] == "dry_run"
        assert res["baseline_target_total"] == 1
        assert res["baseline_target_failures"] == 1


def test_addopts_maxfail_and_ff_are_handled(tmp_path: Path) -> None:
    # First test fails, second test passes; repo addopts has -x and --ff.
    ordered_tests = '''import pytest
from pkg.pricing import expected_value

def test_first_fails():
    with pytest.raises(ValueError):
        expected_value(1.5, 2.0, 10.0)

def test_second_passes():
    assert expected_value(0.5, 2.2, 100.0) == pytest.approx(10.0)
'''
    repo = _make_sample_repo(tmp_path / "addopts", target_tests=ordered_tests)
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -x --ff\n", encoding="utf-8")
    _git(repo, "add", "pytest.ini")
    _git(repo, "commit", "-m", "add addopts")

    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([FIXED_EXPECTED_VALUE]),
        iterations=1,
        output_dir=tmp_path / "out-addopts",
        python_executable=sys.executable,
    )
    assert res["status"] == "improved"


def test_malformed_model_output_and_loop_exception_persist_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_sample_repo(tmp_path / "malformed")
    lone_surrogate = "def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:\n    return '\ud800'\n"
    deep_nesting = (
        "def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:\n    return "
        + "(" * 2500
        + "0.0"
        + ")" * 2500
        + "\n"
    )
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([lone_surrogate, deep_nesting, FIXED_EXPECTED_VALUE]),
        iterations=3,
        output_dir=tmp_path / "out-malformed",
        python_executable=sys.executable,
    )
    assert res["status"] == "improved"
    assert [a["stage"] for a in res["attempts"]] == ["static_gate", "static_gate", "accepted"]

    # Unexpected exception mid-loop after a proposer call must still write metrics.json.
    orig_run = __import__("evolution.code.evolve_function", fromlist=["run_isolated_pytest"]).run_isolated_pytest
    call_count = {"n": 0}

    def _boom_on_candidate(*args, **kwargs):
        call_count["n"] += 1
        if kwargs.get("candidate_source") is not None:
            raise RuntimeError("simulated clone failure")
        return orig_run(*args, **kwargs)

    monkeypatch.setattr("evolution.code.evolve_function.run_isolated_pytest", _boom_on_candidate)
    res_err = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([FIXED_EXPECTED_VALUE]),
        iterations=2,
        output_dir=tmp_path / "out-mid-err",
        python_executable=sys.executable,
    )
    assert res_err["status"] == "error"
    assert "simulated clone failure" in res_err["error"]
    metrics = json.loads((Path(res_err["run_dir"]) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "error"


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group test")
def test_subprocess_group_timeout_and_interrupt_cleanup(tmp_path: Path) -> None:
    def _wait_pid_gone(pid: int, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.02)
        return False

    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=sys.stdout)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(30)\n"
    )
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        _run_subprocess_with_group_timeout(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_seconds=1,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 6.0
    if pid_file.exists():
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _wait_pid_gone(grandchild_pid)

    # KeyboardInterrupt must also kill the process group.
    child_pid_file = tmp_path / "child_sigint.pid"
    sleep_script = f"import os, time; open({str(child_pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    orig_popen = subprocess.Popen

    class _InterruptPopen(orig_popen):  # type: ignore[misc]
        def communicate(self, input=None, timeout=None):
            if timeout is not None and timeout >= 10:
                # Wait briefly for child to write its pid, then simulate Ctrl-C.
                deadline = time.monotonic() + 2.0
                while not child_pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                raise KeyboardInterrupt("simulated ctrl-c")
            return super().communicate(input=input, timeout=timeout)

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(subprocess, "Popen", _InterruptPopen)
        with pytest.raises(KeyboardInterrupt):
            _run_subprocess_with_group_timeout(
                [sys.executable, "-c", sleep_script],
                cwd=tmp_path,
                env=dict(os.environ),
                timeout_seconds=15,
            )
    finally:
        mp.undo()
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_pid_gone(child_pid)


def test_env_allowlist_redacts_secrets_and_redirects_home_xdg_hermes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_sample_repo(tmp_path / "env-allow")
    leaked_vars = [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "AWS_SHARED_CREDENTIALS_FILE",
        "DB_CREDENTIALS",
        "APP_SECRETS",
        "OPENAI_API_KEYS",
        "OPENAI_APIKEY",
        "GITHUB_PAT",
        "PGPASSWORD",
        "DATABASE_URL",
    ]
    for name in leaked_vars:
        monkeypatch.setenv(name, "secret-value")
    caller_home = str(tmp_path / "real-home")
    monkeypatch.setenv("HOME", caller_home)
    monkeypatch.setenv("HERMES_HOME", caller_home + "/.hermes")
    monkeypatch.setenv("XDG_DATA_HOME", caller_home + "/.local/share")
    monkeypatch.setenv("XDG_CONFIG_HOME", caller_home + "/.config")
    monkeypatch.setenv("XDG_CACHE_HOME", caller_home + "/.cache")
    monkeypatch.setenv("XDG_STATE_HOME", caller_home + "/.local/state")

    probe = f'''def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:
    import os
    for key in {leaked_vars!r}:
        assert key not in os.environ, f"leaked {{key}}"
    for key in ("HOME", "HERMES_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        assert not os.environ[key].startswith({caller_home!r}), f"not isolated: {{key}}={{os.environ[key]}}"
    if not (0.0 <= win_prob <= 1.0) or decimal_odds <= 1.0 or stake < 0.0:
        raise ValueError("bad")
    if stake == 0.0:
        return 0.0
    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))
'''
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([probe]),
        iterations=1,
        output_dir=tmp_path / "out-env-allow",
        python_executable=sys.executable,
    )
    assert res["status"] == "improved"


def test_extract_code_block_handles_docstring_fences_and_prose_tags() -> None:
    # Docstring containing markdown fences must not be extracted instead of the enclosing function.
    with_doc_fence = (
        "Here is the repaired function:\n"
        "```python\n"
        "def calc(x: int) -> int:\n"
        '    """Example:\n'
        "    ```python\n"
        "    def example():\n"
        "        return 0\n"
        "    ```\n"
        '    """\n'
        "    return x + 1\n"
        "```\n"
    )
    extracted = _extract_code_block(with_doc_fence)
    assert extracted.startswith("def calc(x: int) -> int:")
    assert "return x + 1" in extracted

    # Prose mentioning `<code>...</code>` before the real block must not return '...'.
    with_prose_tags = (
        "Return your answer inside `<code>...</code>` tags.\n\n"
        "<code>\n"
        "def calc(x: int) -> int:\n"
        "    return x * 2\n"
        "</code>\n"
    )
    extracted_tags = _extract_code_block(with_prose_tags)
    assert extracted_tags.startswith("def calc(x: int) -> int:")
    assert "return x * 2" in extracted_tags


def test_non_utf8_branch_conflicts_patch_no_eol_and_cli_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # I7: Non-UTF-8 test stdout must not crash with UnicodeDecodeError.
    binary_tests = r'''import sys
from pkg.pricing import expected_value

def test_bad_bytes():
    sys.stdout.buffer.write(b"bad \xff\xfe bytes\n")
    sys.stdout.buffer.flush()
    assert expected_value(1.5, 2.0, 10.0) == 0.0
'''
    repo_bin = _make_sample_repo(tmp_path / "nonutf8", target_tests=binary_tests)
    dry_bin = evolve_function(
        repo=repo_bin,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        dry_run=True,
        output_dir=tmp_path / "out-nonutf8",
        python_executable=sys.executable,
    )
    assert dry_bin["status"] == "dry_run"

    # I8: Existing parent branch name and @{-1} syntax rejected before LM spend.
    repo_br = _make_sample_repo(tmp_path / "branch-conflict")
    _git(repo_br, "branch", "evolve")
    proposer = _SequenceProposer([FIXED_EXPECTED_VALUE])
    with pytest.raises(CodeEvolutionError, match="conflicts with existing branch"):
        evolve_function(
            repo=repo_br,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            proposer=proposer,
            iterations=1,
            output_dir=tmp_path / "out-br1",
            python_executable=sys.executable,
            create_branch=True,
            branch_name="evolve/fix-ev",
        )
    assert proposer.calls == 0
    with pytest.raises(CodeEvolutionError, match="Invalid git branch name"):
        evolve_function(
            repo=repo_br,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            proposer=proposer,
            iterations=1,
            output_dir=tmp_path / "out-br2",
            python_executable=sys.executable,
            create_branch=True,
            branch_name="@{-1}",
        )
    assert proposer.calls == 0

    # Suggestion: patch.diff applies cleanly even when target file ends without trailing newline.
    no_eol_mod = (
        "def expected_value(win_prob: float, decimal_odds: float, stake: float) -> float:\n"
        "    return stake * (win_prob * (decimal_odds - 1.0) - (1.0 - win_prob))"
    )
    repo_no_eol = _make_sample_repo(tmp_path / "no-eol", module_source=no_eol_mod)
    res_no_eol = evolve_function(
        repo=repo_no_eol,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([FIXED_EXPECTED_VALUE]),
        iterations=1,
        output_dir=tmp_path / "out-no-eol",
        python_executable=sys.executable,
    )
    assert res_no_eol["status"] == "improved"
    patch_file = Path(res_no_eol["run_dir"]) / "patch.diff"
    apply_check = subprocess.run(
        ["git", "-C", str(repo_no_eol), "apply", "--check", str(patch_file)],
        capture_output=True,
        text=True,
    )
    assert apply_check.returncode == 0, apply_check.stderr

    # Suggestion: all-skipped regression suite must NOT pass baseline.
    all_skip_reg = "import pytest\ndef test_only_skip():\n    pytest.skip('always skipped')\n"
    repo_skip_reg = _make_sample_repo(tmp_path / "skip-reg", regression_tests=all_skip_reg)
    res_skip_reg = evolve_function(
        repo=repo_skip_reg,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        regression_tests=["tests/test_regression.py"],
        dry_run=True,
        output_dir=tmp_path / "out-skip-reg",
        python_executable=sys.executable,
    )
    assert res_skip_reg["status"] == "baseline_regression_failed"

    # Suggestions: relative --python, --test-timeout 0, and non-executable --python return JSON errors.
    runner = CliRunner()
    rel_py = os.path.relpath(sys.executable, start=os.getcwd())
    dry_rel = runner.invoke(
        main,
        [
            "--repo", str(repo_br),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--output-dir", str(tmp_path / "out-rel-py"),
            "--python", rel_py,
            "--dry-run",
        ],
    )
    assert dry_rel.exit_code == EXIT_OK, dry_rel.output

    bad_timeout = runner.invoke(
        main,
        [
            "--repo", str(repo_br),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--test-timeout", "0",
            "--python", sys.executable,
            "--dry-run",
        ],
    )
    assert bad_timeout.exit_code == EXIT_ERROR
    assert json.loads(bad_timeout.output)["status"] == "error"

    non_exec = tmp_path / "not-exec-python"
    non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
    non_exec.chmod(0o644)
    bad_py = runner.invoke(
        main,
        [
            "--repo", str(repo_br),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--output-dir", str(tmp_path / "out-bad-py"),
            "--python", str(non_exec),
            "--dry-run",
        ],
    )
    assert bad_py.exit_code == EXIT_ERROR
    assert json.loads(bad_py.output)["status"] == "error"


def test_git_diff_ignores_diff_external_and_validates_with_git_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 Important 1: user diff.external must not corrupt patch.diff."""
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir()
    (fake_home / ".gitconfig").write_text("[diff]\n\texternal = /bin/echo EXTDIFF\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))

    repo = _make_sample_repo(tmp_path / "extdiff-repo")
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([FIXED_EXPECTED_VALUE]),
        iterations=1,
        output_dir=tmp_path / "out-extdiff",
        python_executable=sys.executable,
    )
    assert res["status"] == "improved"
    patch_file = Path(res["run_dir"]) / "patch.diff"
    patch_text = patch_file.read_text(encoding="utf-8")
    assert "EXTDIFF" not in patch_text
    assert "--- a/pkg/pricing.py" in patch_text
    assert "+++ b/pkg/pricing.py" in patch_text
    apply_check = subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", str(patch_file)],
        capture_output=True,
        text=True,
    )
    assert apply_check.returncode == 0, apply_check.stderr


def test_pytest_startup_failures_preserve_stderr_diagnostics(tmp_path: Path) -> None:
    """Round 3 Important 2: missing JUnit XML must include pytest stdout/stderr tail."""
    repo_opts = _make_sample_repo(tmp_path / "bad-addopts")
    (repo_opts / "pytest.ini").write_text(
        "[pytest]\naddopts = --totally-unknown-option-xyz\n",
        encoding="utf-8",
    )
    _git(repo_opts, "add", "pytest.ini")
    _git(repo_opts, "commit", "-m", "add broken addopts")
    with pytest.raises(CodeEvolutionError) as exc_opts:
        evolve_function(
            repo=repo_opts,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-opts",
            python_executable=sys.executable,
        )
    msg_opts = str(exc_opts.value)
    assert "pytest did not emit JUnit XML" in msg_opts
    assert "--totally-unknown-option-xyz" in msg_opts

    repo_conf = _make_sample_repo(tmp_path / "bad-conftest")
    (repo_conf / "tests" / "conftest.py").write_text(
        "import nonexistent_pkg_for_startup_diag_test\n",
        encoding="utf-8",
    )
    _git(repo_conf, "add", "tests/conftest.py")
    _git(repo_conf, "commit", "-m", "add broken conftest")
    with pytest.raises(CodeEvolutionError) as exc_conf:
        evolve_function(
            repo=repo_conf,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            dry_run=True,
            output_dir=tmp_path / "out-conf",
            python_executable=sys.executable,
        )
    assert "nonexistent_pkg_for_startup_diag_test" in str(exc_conf.value)


def test_branch_conflict_detected_even_when_matching_tag_exists(tmp_path: Path) -> None:
    """Round 3 Important 3: %(refname:lstrip=2) catches branch conflicts when a same-named tag exists."""
    repo = _make_sample_repo(tmp_path / "tag-conflict")
    _git(repo, "branch", "evo")
    _git(repo, "tag", "evo")
    proposer = _SequenceProposer([FIXED_EXPECTED_VALUE])
    with pytest.raises(CodeEvolutionError, match="conflicts with existing branch"):
        evolve_function(
            repo=repo,
            target_arg="pkg/pricing.py::expected_value",
            target_tests=["tests/test_pricing.py"],
            proposer=proposer,
            iterations=1,
            output_dir=tmp_path / "out-tag-conflict",
            python_executable=sys.executable,
            create_branch=True,
            branch_name="evo/child",
        )
    assert proposer.calls == 0


def test_cli_oserror_branch_failure_preserves_winner_and_sanitized_xdist_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 suggestions: CLI catches OSError, branch failure preserves winner metadata, xdist probe is sanitized."""
    repo = _make_sample_repo(tmp_path / "r3-sugg")

    # 1. CLI catches OSError (e.g. NotADirectoryError) and returns structured JSON error.
    runner = CliRunner()
    bad_out = runner.invoke(
        main,
        [
            "--repo", str(repo),
            "--target", "pkg/pricing.py::expected_value",
            "--test-path", "tests/test_pricing.py",
            "--output-dir", "/dev/null/impossible-dir",
            "--python", sys.executable,
            "--dry-run",
        ],
    )
    assert bad_out.exit_code == EXIT_ERROR
    assert json.loads(bad_out.output)["status"] == "error"

    # 2. Branch creation failure after verified acceptance preserves winning_iteration and candidate_sha256.
    def _boom(*args: Any, **kwargs: Any) -> str:
        raise CodeEvolutionError("simulated branch race")

    monkeypatch.setattr(evolve_mod, "create_review_branch", _boom)
    res = evolve_function(
        repo=repo,
        target_arg="pkg/pricing.py::expected_value",
        target_tests=["tests/test_pricing.py"],
        proposer=_SequenceProposer([FIXED_EXPECTED_VALUE]),
        iterations=1,
        output_dir=tmp_path / "out-branch-fail",
        python_executable=sys.executable,
        create_branch=True,
        branch_name="evolve/race-test",
    )
    assert res["status"] == "error"
    assert "simulated branch race" in res["error"]
    assert res["winning_iteration"] == 1
    assert res["candidate_sha256"]
    metrics = json.loads((Path(res["run_dir"]) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["winning_iteration"] == 1
    assert metrics["candidate_sha256"] == res["candidate_sha256"]

    # 3. _probe_python_capabilities runs with sanitized env so caller PYTHONPATH cannot fake xdist.
    _, baseline_xdist = _probe_python_capabilities(sys.executable)
    fake_site = tmp_path / "fake-xdist"
    fake_site.mkdir()
    (fake_site / "xdist.py").write_text("FAKE = True\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(fake_site))
    _, probed_xdist = _probe_python_capabilities(sys.executable)
    assert probed_xdist == baseline_xdist
