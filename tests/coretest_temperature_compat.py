"""Temperature handling for models that accept only the provider default."""

import dspy
import pytest

from evolution.core.models import (
    BudgetedLM,
    CallBudget,
    ModelFactory,
    RoleSpec,
    effective_temperature,
    fixed_temperature_model,
    lm_kwargs,
)


@pytest.mark.parametrize("model", [
    "openai/gpt-5", "openai/gpt-5.4-mini", "openai/gpt-5.5", "gpt-6-luna",
    "openai/gpt-6.3-astra", "openai/gpt-6.1-sol-healthcare", "openai/gpt-7", "openai/o3",
    "o4-mini", "openai/o1-2024-12-17",
])
def test_fixed_temperature_models(model):
    assert fixed_temperature_model(model)
    assert effective_temperature(model, 0.0) is None
    assert "temperature" not in lm_kwargs(model, temperature=0.0, timeout=60)


@pytest.mark.parametrize("model", [
    "openai/gpt-4.1", "openai/gpt-4o-mini", "openai/gpt-5-chat", "openai/gpt-5.1-chat",
    "xai/grok-4.7", "gemini/gemini-3-pro", "openai/qwen/qwen4-35b-a3b", "ollama/qwen4:35b",
])
def test_sampling_models_keep_temperature(model):
    assert not fixed_temperature_model(model)
    assert lm_kwargs(model, temperature=0.0) == {"temperature": 0.0}


def test_factory_drops_temperature_and_reports_it():
    factory = ModelFactory(roles={
        "judge": RoleSpec("openai/gpt-6-luna", temperature=0.0),
        "task": RoleSpec("openai/gpt-4.1", temperature=0.0),
    })
    assert "temperature" not in factory.kwargs_for("judge")
    assert factory.kwargs_for("task")["temperature"] == 0.0
    roles = factory.describe()["roles"]
    assert roles["judge"]["temperature"] is None
    assert roles["task"]["temperature"] == 0.0


def test_runtime_rejection_drops_temperature_and_retries(monkeypatch):
    seen = []

    def fake_call(self, *args, **kwargs):
        seen.append(self.kwargs.get("temperature"))
        if self.kwargs.get("temperature") is not None:
            raise RuntimeError("Unsupported parameter: 'temperature' is not supported with this model.")
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = CallBudget()
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=budget, temperature=0.0)
    assert lm("hi") == ["ok"]
    assert seen == [0.0, None]
    assert lm.dropped_temperature
    assert budget.snapshot()["failures"] == {}
    assert lm("again") == ["ok"]  # stays dropped; no further rejection
    assert seen == [0.0, None, None]


def test_unrelated_errors_still_raise(monkeypatch):
    def fake_call(self, *args, **kwargs):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = CallBudget()
    lm = BudgetedLM("openai/gpt-4.1", role="judge", budget=budget, temperature=0.0)
    with pytest.raises(RuntimeError, match="rate limited"):
        lm("hi")
    assert budget.snapshot()["failures"] == {"judge": {"RuntimeError": 1}}
    assert lm.kwargs.get("temperature") == 0.0
