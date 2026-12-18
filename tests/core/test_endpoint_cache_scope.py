"""DSPy response-cache scope across endpoints, through DSPy's real disk cache.

DSPy leaves ``api_base``/``base_url`` out of its response-cache key, so two
endpoints serving the same model id could share replies. These tests use two
loopback OpenAI-compatible servers that answer with their own name; a reply
from the wrong server means the cache crossed endpoints. A repeat on the same
endpoint must stay a cache hit (no second request). No network inference.
"""

import asyncio
import uuid

import dspy
import pytest

from evolution.core.models import Endpoint, evolution_factory
from tests.core.openai_fixture import OpenAIFixture, fields_answer

@pytest.fixture
def disk_cache(tmp_path, monkeypatch):
    # A private on-disk cache with no memory layer: every hit is a real persisted entry.
    monkeypatch.setattr(dspy, "cache", dspy.cache)  # restored after the test
    dspy.configure_cache(enable_disk_cache=True, enable_memory_cache=False,
                         disk_cache_dir=str(tmp_path / "dspy-cache"))


def _server(name):
    return OpenAIFixture(responder=lambda body: fields_answer(answer=name))


def _ask(lm):
    with dspy.context(lm=lm):
        return dspy.Predict("question -> answer")(question="same question").answer


def _aask(lm):
    async def run():
        with dspy.context(lm=lm):
            return (await dspy.Predict("question -> answer").acall(question="same question")).answer
    return asyncio.run(run())


def _model():
    return f"openai/cache-scope-{uuid.uuid4().hex[:8]}"


def _custom(model, base_url):
    return evolution_factory(optimizer_model=model, eval_model=model,
                             endpoint=Endpoint(base_url), num_retries=0).lm("judge")


@pytest.mark.parametrize("ask", [_ask, _aask], ids=["sync", "async"])
def test_explicit_endpoints_with_one_model_id_do_not_share_replies(disk_cache, ask):
    model = _model()
    with _server("alpha") as a, _server("beta") as b:
        assert ask(_custom(model, a.base_url)) == "alpha"
        assert ask(_custom(model, a.base_url)) == "alpha"  # same endpoint: cache hit
        assert len(a.requests) == 1

        assert ask(_custom(model, b.base_url)) == "beta"
        assert len(b.requests) == 1


def test_copy_to_another_endpoint_does_not_replay_the_original(disk_cache):
    model = _model()
    with _server("alpha") as a, _server("beta") as b:
        lm = _custom(model, a.base_url)
        assert _ask(lm) == "alpha"
        moved = lm.copy(api_base=b.base_url)
        assert _ask(moved) == "beta"
        assert _ask(moved) == "beta"  # repeat on the new endpoint: cache hit
        assert (len(a.requests), len(b.requests)) == (1, 1)


@pytest.mark.parametrize("variable, override", [("OPENAI_BASE_URL", None), ("OPENAI_API_BASE", "")])
def test_ambient_base_url_switch_does_not_replay_the_previous_server(disk_cache, monkeypatch, variable, override):
    # No explicit endpoint: the client follows OPENAI_BASE_URL (here a loopback server).
    model = _model()
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    def ambient():
        lm = evolution_factory(optimizer_model=model, eval_model=model, num_retries=0).lm("judge")
        return lm if override is None else lm.copy(api_base=override)

    with _server("alpha") as a, _server("beta") as b:
        monkeypatch.setenv(variable, a.base_url)
        assert _ask(ambient()) == "alpha"

        monkeypatch.setenv(variable, b.base_url)
        assert _ask(ambient()) == "beta"
        assert len(b.requests) == 1

        monkeypatch.setenv(variable, a.base_url)
        assert _ask(ambient()) == "alpha"  # back on the first server: cache hit
        assert len(a.requests) == 1


def test_ambient_scope_tracks_only_the_selected_provider(disk_cache, monkeypatch):
    model = f"openrouter/cache-scope-{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("OPENROUTER_API_KEY", "placeholder")
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    with _server("alpha") as a, _server("beta") as b:
        monkeypatch.setenv("OPENROUTER_BASE_URL", a.base_url)
        monkeypatch.setenv("OPENAI_BASE_URL", a.base_url)
        lm = evolution_factory(optimizer_model=model, eval_model=model, num_retries=0).lm("judge")
        assert _ask(lm) == "alpha"
        monkeypatch.setenv("OPENAI_BASE_URL", b.base_url)
        assert _ask(lm) == "alpha"
        assert len(a.requests) == 1
        monkeypatch.setenv("OPENROUTER_BASE_URL", b.base_url)
        assert _ask(lm) == "beta"
        assert len(b.requests) == 1
