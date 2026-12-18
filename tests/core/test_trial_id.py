"""Opt-in trial tag (``--trial-id``): fresh task/judge cache entries per tag, through DSPy's real disk cache.

A loopback server answers with a per-request counter, so a cached reply repeats an old number and a fresh
dispatch returns a new one. No network inference.
"""

import itertools
import uuid

import dspy
import pytest

from evolution.core.models import Endpoint, ModelConfigError, evolution_factory, with_role
from tests.core.openai_fixture import OpenAIFixture, fields_answer


@pytest.fixture
def disk_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(dspy, "cache", dspy.cache)  # restored after the test
    dspy.configure_cache(enable_disk_cache=True, enable_memory_cache=False,
                         disk_cache_dir=str(tmp_path / "dspy-cache"))


@pytest.fixture
def server():
    counter = itertools.count(1)
    with OpenAIFixture(responder=lambda body: fields_answer(answer=str(next(counter)))) as s:
        yield s


def _factory(base_url, model, trial_id=None):
    return evolution_factory(optimizer_model=model, eval_model=model, endpoint=Endpoint(base_url),
                             num_retries=0, trial_id=trial_id)


def _ask(lm, **config):
    with dspy.context(lm=lm):
        return dspy.Predict("question -> answer")(question="same question", config=config).answer


def _model():
    return f"openai/trial-{uuid.uuid4().hex[:8]}"


def test_default_is_untagged_and_replays_the_shared_cache(disk_cache, server):
    model = _model()
    first = _factory(server.base_url, model)
    assert first.trial_id is None and first.lm("task").trial_id is None
    assert first.describe()["trial_id"] is None
    a = _ask(first.lm("task"))
    assert _ask(_factory(server.base_url, model).lm("task")) == a
    assert len(server.requests) == 1


@pytest.mark.parametrize("role", ["task", "judge"])
def test_new_tag_dispatches_fresh_and_reused_tag_replays(disk_cache, server, role):
    model = _model()
    untagged = _ask(_factory(server.base_url, model).lm(role))
    t1 = _ask(_factory(server.base_url, model, "t1").lm(role))
    t2 = _ask(_factory(server.base_url, model, "t2").lm(role))
    assert len({untagged, t1, t2}) == 3 and len(server.requests) == 3
    assert _ask(_factory(server.base_url, model, "t1").lm(role)) == t1
    assert _ask(_factory(server.base_url, model).lm(role)) == untagged
    assert len(server.requests) == 3
    assert not any("rollout" in str(r["body"]) for r in server.requests)  # cache-only, never sent


@pytest.mark.parametrize("role", ["reflection", "dataset", "relevance"])
def test_other_roles_ignore_the_tag(disk_cache, server, role):
    model = _model()
    factory = _factory(server.base_url, model, "t1")
    assert factory.lm(role).trial_id is None
    a = _ask(factory.lm(role))
    assert _ask(_factory(server.base_url, model, "t2").lm(role)) == a
    assert len(server.requests) == 1


def test_caller_rollout_ids_are_composed_not_replaced(disk_cache, server):
    model = _model()
    lm = _factory(server.base_url, model, "t1").lm("task")
    per_call = {_ask(lm, rollout_id=k) for k in (1, 2)}
    copied = _ask(lm.copy(rollout_id=3))
    assert len(per_call | {copied}) == 3 and len(server.requests) == 3
    assert _ask(lm, rollout_id=1) in per_call and _ask(lm.copy(rollout_id=3)) == copied
    assert len(server.requests) == 3
    other = _factory(server.base_url, model, "t2").lm("task")
    assert _ask(other, rollout_id=1) not in per_call  # same caller id, new trial: fresh
    assert len(server.requests) == 4


def test_retagged_factory_does_not_reuse_another_trials_lm(disk_cache, server):
    factory = _factory(server.base_url, _model(), "first")
    first = _ask(factory.lm("task"))
    factory.trial_id = "second"
    assert _ask(factory.lm("task")) != first
    assert factory.lm("task").trial_id == factory.describe()["trial_id"]
    assert len(server.requests) == 2


def test_copy_rejects_invalid_trial(server):
    lm = _factory(server.base_url, _model(), "first").lm("task")
    with pytest.raises(ModelConfigError):
        lm.copy(trial_id=" ")


def test_with_role_keeps_the_tag(disk_cache, server):
    factory = with_role(_factory(server.base_url, _model(), "t1"), "task", temperature=0.5)
    assert factory.trial_id == "t1" and factory.lm("task").trial_id == "t1"


@pytest.mark.parametrize("bad", ["", "  ", " t1", "t1\n", "a\tb", "x" * 129, 7])
def test_invalid_tags_are_refused_before_any_request(server, bad):
    with pytest.raises(ModelConfigError):
        _factory(server.base_url, _model(), bad)
    assert server.requests == []
