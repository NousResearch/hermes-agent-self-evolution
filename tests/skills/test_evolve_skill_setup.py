"""Tests for the per-request timeout applied to every LLM call.

Without a timeout, any silent upstream drop hangs the optimization loop forever.
It used to be set on the ``litellm`` module, which DSPy 3.5 made an optional
dependency, so importing evolve_skill failed on a clean install.
"""

import subprocess
import sys

import pytest

from evolution.core import dspy_lm


@pytest.fixture
def created(monkeypatch):
    calls = []
    monkeypatch.setattr(dspy_lm.dspy, "LM", lambda model, **kwargs: calls.append(kwargs))
    monkeypatch.delenv("LITELLM_REQUEST_TIMEOUT", raising=False)
    return calls


class TestRequestTimeout:
    def test_default_timeout_is_90s(self, created):
        dspy_lm.make_dspy_lm("openai/gpt-4.1-mini")
        assert created[0]["timeout"] == 90.0

    @pytest.mark.parametrize("value,expected", [("30", 30.0), ("12.5", 12.5)])
    def test_env_var_overrides_default(self, created, monkeypatch, value, expected):
        monkeypatch.setenv("LITELLM_REQUEST_TIMEOUT", value)
        dspy_lm.make_dspy_lm("openai/gpt-4.1-mini")
        assert created[0]["timeout"] == expected

    def test_an_explicit_timeout_wins(self, created):
        dspy_lm.make_dspy_lm("openai/gpt-4.1-mini", timeout=3)
        assert created[0]["timeout"] == 3

    def test_invalid_env_var_raises(self, created, monkeypatch):
        """Bad values fail fast rather than silently disable the timeout."""
        monkeypatch.setenv("LITELLM_REQUEST_TIMEOUT", "not-a-number")
        with pytest.raises(ValueError):
            dspy_lm.make_dspy_lm("openai/gpt-4.1-mini")


def test_evolve_skill_does_not_import_litellm_itself():
    """DSPy may import litellm; this package must not depend on it being there."""
    code = (
        "import sys, dspy\n"
        "sys.modules['litellm'] = None\n"
        "import evolution.skills.evolve_skill\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
