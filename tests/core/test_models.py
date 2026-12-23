"""Per-role model factory against a real loopback OpenAI-compatible server.

Everything here drives DSPy's actual HTTP client stack; no network inference.
"""

import copy
import json
import time
import uuid

import dspy
import pytest
from click.testing import CliRunner

from evolution.core.dataset_builder import SyntheticDatasetBuilder
from evolution.core.external_importers import build_dataset_from_external
from evolution.core.models import (
    LOCAL_PLACEHOLDER_KEY,
    BudgetExhausted,
    CallBudget,
    Endpoint,
    ModelConfigError,
    ModelFactory,
    RoleSpec,
    accepts_lm,
    evolution_factory,
)
from evolution.skills import evolve_skill
from tests.core.openai_fixture import OpenAIFixture, fields_answer, requested_fields

pytestmark = pytest.mark.filterwarnings("ignore")


def _uid(prefix="m"):
    # Unique model ids keep DSPy's disk cache from replaying earlier responses.
    return f"openai/{prefix}-{uuid.uuid4().hex[:8]}"


def _qa(body):
    return fields_answer(**{f: "fine" for f in requested_fields(body)})


def _ask(lm, question="q"):
    with dspy.context(lm=lm):
        return dspy.Predict("question -> answer")(question=question).answer


# ── Endpoint validation (negative controls) ─────────────────────────────────


@pytest.mark.parametrize("url, msg", [
    ("http://api.example.com/v1", "not a loopback"),
    ("http://user:pw@127.0.0.1:8000/v1", "credentials"),
    ("http://127.0.0.1:8000/v1?key=abc", "query"),
    ("ftp://127.0.0.1/v1", "http"),
    ("127.0.0.1:8000", "http"),
])
def test_endpoint_rejects_unsafe_urls(url, msg):
    with pytest.raises(ModelConfigError, match=msg):
        Endpoint(url)


def test_remote_endpoint_needs_opt_in_and_https():
    with pytest.raises(ModelConfigError, match="https"):
        Endpoint("http://api.example.com/v1", allow_remote=True)
    assert not Endpoint("https://api.example.com/v1", allow_remote=True).is_local
    for local in ("http://localhost:11434/v1", "http://10.0.0.5:8000/v1", "http://[::1]:8000/v1"):
        assert Endpoint(local).is_local
    with pytest.raises(ModelConfigError, match="variable name"):
        Endpoint("http://127.0.0.1/v1", api_key_env="sk-abc-123!")


def test_factory_validates_limits_and_prefix():
    ep = Endpoint("http://127.0.0.1:1/v1")
    with pytest.raises(ModelConfigError, match="prefix"):
        ModelFactory(roles={"task": RoleSpec("llama3")}, endpoint=ep)
    with pytest.raises(ModelConfigError, match="timeout"):
        ModelFactory(roles={"task": RoleSpec("openai/x")}, timeout=0)
    with pytest.raises(ModelConfigError, match="retries"):
        ModelFactory(roles={"task": RoleSpec("openai/x")}, num_retries=50)
    with pytest.raises(ModelConfigError, match="unknown"):
        ModelFactory(roles={"chef": RoleSpec("openai/x")})
    with pytest.raises(ModelConfigError):
        CallBudget(max_calls=0)


def test_route_snapshot_tracks_dspy_precedence_without_exposing_environment_urls(monkeypatch):
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    factory = evolution_factory(eval_model="gpt-6.3-astra", optimizer_model="openai/example")
    assert factory.describe()["roles"]["task"]["route"]["source"] == "provider-default"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://private.example.com/hidden-path")
    report = factory.describe()
    assert all(r["route"]["source"] == "environment" and r["route"]["local"] is False
               for r in report["roles"].values())
    assert "private.example.com" not in json.dumps(report) and "hidden-path" not in json.dumps(report)
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9876/v1")
    assert factory.describe()["roles"]["task"]["route"]["local"] is True
    assert not factory._built  # reporting must not populate the live model cache


def test_explicit_role_route_wins_and_malformed_environment_is_unknown(monkeypatch):
    monkeypatch.setenv("OPENAI_API_BASE", "http://[broken")
    factory = evolution_factory(eval_model="openai/example", optimizer_model="openai/other",
                                reflection_endpoint=Endpoint("http://localhost:9876/v1"))
    roles = factory.describe()["roles"]
    assert roles["reflection"]["route"]["source"] == "explicit"
    assert roles["task"]["route"]["source"] == "unknown"


def test_cloud_endpoint_is_not_assumed_to_be_provider_default(monkeypatch):
    monkeypatch.delenv("AZURE_API_BASE", raising=False)
    monkeypatch.delenv("AZURE_BASE_URL", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://recorder.invalid")
    factory = evolution_factory(eval_model="azure/deploy", optimizer_model="openai/example")
    report = factory.describe()
    assert report["roles"]["task"]["route"]["source"] == "unknown"
    assert "recorder.invalid" not in json.dumps(report)
    monkeypatch.setenv("AZURE_API_BASE", "https://override.invalid")
    assert factory.describe()["roles"]["task"]["route"]["source"] == "environment"


def test_keys_come_from_named_env_and_never_leak():
    ep = Endpoint("http://127.0.0.1:1/v1", api_key_env="LOCAL_LLM_KEY")
    f = evolution_factory(optimizer_model="openai/a", eval_model="openai/b", endpoint=ep,
                          environ={"LOCAL_LLM_KEY": "sk-secret-value"})
    assert f.kwargs_for("task")["api_key"] == "sk-secret-value"
    blob = repr(f) + json.dumps(f.describe()) + repr(f.lm("task"))
    assert "sk-secret-value" not in blob
    missing = evolution_factory(optimizer_model="openai/a", eval_model="openai/b", endpoint=ep, environ={})
    with pytest.raises(ModelConfigError, match="LOCAL_LLM_KEY"):
        missing.kwargs_for("task")


# ── Real DSPy calls over HTTP ───────────────────────────────────────────────


def test_roles_route_to_explicit_endpoint_with_their_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-must-not-leak")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/ignored")
    with OpenAIFixture(_qa) as fx:
        task, opt = _uid("task"), _uid("refl")
        f = evolution_factory(optimizer_model=opt, eval_model=task, endpoint=Endpoint(fx.base_url),
                              timeout=5, num_retries=0)
        assert _ask(f.lm("task")) == "fine"
        assert _ask(f.lm("judge"), "j") == "fine"
        assert _ask(f.lm("reflection"), "r") == "fine"
    bodies = [r["body"] for r in fx.requests]
    assert {r["path"] for r in fx.requests} == {"/v1/chat/completions"}
    assert {r["authorization"] for r in fx.requests} == {f"Bearer {LOCAL_PLACEHOLDER_KEY}"}
    assert [b["model"] for b in bodies] == [task.split("/", 1)[1]] * 2 + [opt.split("/", 1)[1]]
    assert "temperature" not in bodies[0]
    assert bodies[1]["temperature"] == 0.0
    assert bodies[2]["temperature"] == 1.0 and bodies[2]["max_completion_tokens"] == 32_000
    assert f.budget.snapshot()["calls"] == {"task": 1, "judge": 1, "reflection": 1}


def test_parseable_truncated_judgment_records_model_failure(monkeypatch):
    from tests.core import openai_fixture

    original = openai_fixture.completion

    def clipped(text, model):
        payload = original(text, model)
        payload["choices"][0]["finish_reason"] = "length"
        return payload

    monkeypatch.setattr(openai_fixture, "completion", clipped)
    with OpenAIFixture(_qa) as fx:
        factory = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url))
        with pytest.raises(RuntimeError, match="length"):
            _ask(factory.lm("judge"))
        assert factory.budget.snapshot()["failures"] == {"judge": {"IncompleteGeneration": 1}}


def test_clipped_skill_edit_does_not_survive_even_with_a_closing_tag(monkeypatch):
    from tests.core import openai_fixture
    from evolution.core.models import IncompleteGeneration
    from evolution.skills.proposer import SkillEditProposer

    original = openai_fixture.completion

    def clipped(text, model):
        payload = original(text, model)
        payload["choices"][0]["finish_reason"] = "length"
        return payload

    monkeypatch.setattr(openai_fixture, "completion", clipped)
    with OpenAIFixture(lambda body: "<skill>Incomplete edit</skill>") as fx:
        factory = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url),
                                    reflection_max_tokens=1536)
        proposer = SkillEditProposer("Original", max_chars=200, min_retention=0.8)
        with dspy.context(lm=factory.lm("reflection")), pytest.raises(IncompleteGeneration):
            proposer({"p": "Original"}, {"p": [{"Feedback": "clarify"}]}, ["p"])
    assert fx.requests[0]["body"]["max_completion_tokens"] == 1536
    assert factory.budget.snapshot()["failures"] == {"reflection": {"IncompleteGeneration": 1}}


def test_reflection_can_use_its_own_endpoint():
    with OpenAIFixture(_qa) as main_fx, OpenAIFixture(_qa) as refl_fx:
        f = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(main_fx.base_url),
                              reflection_endpoint=Endpoint(refl_fx.base_url), num_retries=0, timeout=5)
        _ask(f.lm("task"))
        _ask(f.lm("reflection"))
    assert len(main_fx.requests) == 1 and len(refl_fx.requests) == 1


def test_transient_errors_are_retried_a_bounded_number_of_times():
    with OpenAIFixture(_qa) as fx:
        f = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url),
                              timeout=5, num_retries=2)
        fx.script = [("status", 500)] * 10
        with pytest.raises(dspy.utils.exceptions.LMError):
            _ask(f.lm("task"))
        assert len(fx.requests) == 3  # 1 + num_retries, then gives up
        fx.script = [("status", 503), ("ok", fields_answer(answer="recovered"))]
        assert _ask(f.lm("task"), "again") == "recovered"
        before = len(fx.requests)
        fx.script = [("status", 401)] * 5
        with pytest.raises(dspy.utils.exceptions.LMError):
            _ask(f.lm("task"), "auth")
        assert len(fx.requests) - before == 1  # auth errors are not retried
    assert f.budget.snapshot()["failures"]["task"]


def test_hung_server_is_bounded_by_timeout_times_attempts():
    with OpenAIFixture(_qa) as fx:
        f = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url),
                              timeout=0.5, num_retries=1)
        fx.script = [("sleep", 3.0)] * 4
        start = time.monotonic()
        with pytest.raises(dspy.utils.exceptions.LMError):
            _ask(f.lm("task"))
        assert time.monotonic() - start < 2.9
        assert len(fx.requests) == 2


def test_budget_refuses_before_io_and_is_shared_by_copies():
    with OpenAIFixture(_qa) as fx:
        f = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url),
                              num_retries=0, timeout=5, max_calls=2)
        task = f.lm("task")
        clone = copy.deepcopy(task)
        assert clone.budget is f.budget
        _ask(task, "1")
        _ask(clone, "2")
        with pytest.raises(BudgetExhausted):
            _ask(f.lm("judge"), "3")
        assert len(fx.requests) == 2
    snap = f.budget.snapshot()
    assert snap["exhausted"] and snap["refused_calls"] == 1 and snap["total_calls"] == 2


def test_observed_usage_distinguishes_zero_from_absence_and_counts_clipped_async(monkeypatch):
    import asyncio
    from dspy.lm15 import Message, Request
    from tests.core import openai_fixture
    from evolution.core.models import IncompleteGeneration

    original = openai_fixture.completion

    def respond(text, model):
        result = original(text, model)
        if text == "missing":
            del result["usage"]
        elif text == "clipped":
            result["choices"][0]["finish_reason"] = "length"
            result["usage"] = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                               "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4}}
        return result

    monkeypatch.setattr(openai_fixture, "completion", respond)
    with OpenAIFixture() as fx:
        fx.script = [("ok", text) for text in ("ok", "missing", "clipped")]
        factory = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url))
        lm = factory.lm("task")

        async def run():
            for prompt in ("first", "first", "second"):
                await lm.acall(Request(model=lm.model, messages=(Message.user(prompt),)))
            with pytest.raises(IncompleteGeneration):
                await lm.acall(Request(model=lm.model, messages=(Message.user("third"),)))

        asyncio.run(run())
        assert len(fx.requests) == 3
    budget = factory.budget.snapshot()
    assert budget["total_calls"] == 4
    assert budget["observed_usage"]["task"] == {
        "entries": 2, "prompt_tokens": 11, "completion_tokens": 4,
        "prompt_tokens_entries": 2, "completion_tokens_entries": 2,
        "cache_read_tokens": 0, "cache_read_tokens_entries": 1,
        "cache_write_tokens": 4, "cache_write_tokens_entries": 1,
    }


def test_wall_clock_budget_is_cooperative():
    now = [0.0]
    budget = CallBudget(max_seconds=10, clock=lambda: now[0])
    budget.charge("task")
    now[0] = 11
    with pytest.raises(BudgetExhausted, match="wall clock"):
        budget.charge("task")


# ── Hooks for consumers that still build their own LM ───────────────────────


def test_lm_hook_refuses_endpoint_until_consumers_accept_lm():
    f = evolution_factory(optimizer_model="openai/a", eval_model="openai/b",
                          endpoint=Endpoint("http://127.0.0.1:1/v1"))
    for consumer, role in ((SyntheticDatasetBuilder, "dataset"), (build_dataset_from_external, "relevance")):
        if accepts_lm(consumer):  # another lane may already have added the hook
            assert evolve_skill._lm_hook(consumer, f, role) == {"lm": f.lm(role)}
        else:
            with pytest.raises(evolve_skill.EvolutionError, match="endpoint"):
                evolve_skill._lm_hook(consumer, f, role)

    def adopts(config, lm=None):
        return lm

    assert evolve_skill._lm_hook(adopts, f, "dataset")["lm"] is f.lm("dataset")
    no_endpoint = evolution_factory(optimizer_model="openai/a", eval_model="openai/b")
    assert evolve_skill._lm_hook(lambda config: None, no_endpoint, "dataset") == {}


# ── End to end: GEPA through the CLI against the fixture ────────────────────

BODY = ("# Answering\n\nAnswer the user's question about arithmetic. Show the working briefly, check the\n"
        "result by recomputing it a second way, and say when a question is ambiguous instead of guessing.\n"
        "Prefer exact integers over decimals whenever the inputs are integers.\n\n```bash\necho check\n```\n")
HINT = "State the final ANSWER on the first line."


def _skill_dir(tmp_path, count=8):
    d = tmp_path / "skills" / "arith"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: arith\ndescription: arithmetic helper\n---\n" + BODY)
    rows = [{"task_input": f"What is {i} plus {i + 7}?", "expected_behavior": "Gives the ANSWER first"}
            for i in range(count)]
    data = tmp_path / "golden.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d / "SKILL.md", data


def _pipeline_responder(body):
    fields = requested_fields(body)
    text = " ".join(m.get("content", "") for m in body["messages"] if isinstance(m.get("content"), str))
    if not fields:  # the skill-edit proposer: plain prompt, <skill> answer
        return f"<skill>\n{BODY.strip()}\n\n{HINT}\n</skill>"
    if "correctness" in fields:
        good = "ANSWER:" in text.rsplit("agent_output", 2)[-2]  # the rendered <agent_output> value
        s = "1.0" if good else "0.2"
        values = {"correctness": s, "procedure_following": s, "conciseness": s,
                  "feedback": "ok" if good else "Lead with the ANSWER."}
        return fields_answer(**{f: values.get(f, "thinking") for f in fields})
    out = "ANSWER: 42" if HINT in text else "it is 42"
    return fields_answer(**{f: (out if f == "output" else "thinking") for f in fields})


def _run_cli(tmp_path, fx, *extra):
    # Apply-mode model checks must reach the provider past the five-vote preflight.
    skill, data = _skill_dir(tmp_path, count=20 if "--apply" in extra else 8)
    args = ["--skill", str(skill), "--eval-source", "golden", "--dataset-path", str(data),
            "--iterations", "2", "--optimizer-model", _uid("refl"), "--eval-model", _uid("task"),
            "--api-base", fx.base_url, "--request-timeout", "5", "--lm-retries", "1",
            "--output-dir", str(tmp_path / "out"), *extra]
    result = CliRunner().invoke(evolve_skill.main, args)
    runs = list((tmp_path / "out").glob("*/*/metrics.json"))
    return result, (json.loads(runs[0].read_text()) if runs else None), skill


@pytest.mark.parametrize("role", ["task", "judge"])
def test_gepa_invalid_predictions_cannot_produce_a_verdict(tmp_path, role):
    def answer(body):
        if body["model"].startswith(role + "-"):
            return "no fields here"
        return _pipeline_responder(body)

    with OpenAIFixture(answer) as fx:
        result, metrics, skill = _run_cli(tmp_path, fx, "--judge-model", _uid("judge"),
                                          "--no-response-cache", "--apply")
    assert metrics and metrics["status"] == "evaluation_failed"
    assert result.exit_code == evolve_skill.EXIT_ERROR and metrics["failure_stage"] == "optimization"
    assert metrics["lm_budget"]["failures"][role]["AdapterParseError"] > 0
    spent = metrics["gepa_budget"]
    if role == "task":  # attempted and charged, but the metric never ran
        assert spent["metric_calls"]["scoring"] < spent["evaluations_charged"] <= spent["evaluation_limit"]
    else:
        assert spent["metric_calls"]["raised"] > 0
    assert all(metrics[k] is None for k in ("baseline_score", "evolved_score", "improvement", "p_value"))
    run = tmp_path / "out" / "arith" / metrics["timestamp"]
    assert (run / "baseline_skill.md").read_bytes() == skill.read_bytes()


def test_task_parse_exception_omits_raw_reply_before_optimizer_logging():
    with OpenAIFixture(lambda body: "private-invalid-reply") as fx:
        factory = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url))
        module = evolve_skill.SkillModule(BODY)
        module.set_lm(factory.lm("task"))
        with dspy.context(lm=factory.lm("judge")), pytest.raises(dspy.AdapterParseError) as err:
            module(task_input="test")
    assert "private-invalid-reply" not in str(err.value)
    assert factory.budget.failures == {"task": {"AdapterParseError": 1}}


def test_cli_gepa_runs_every_role_through_the_local_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-must-not-leak")
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, skill = _run_cli(tmp_path, fx)
    assert result.exit_code in (0, 3), result.output
    assert metrics["status"] in ("improved", "not_improved")
    assert metrics["models"]["response_cache_enabled"] is True
    spent = metrics["gepa_budget"]
    assert spent["evaluation_limit"] == 2 * (metrics["train_examples"] + metrics["val_examples"])
    assert 0 < spent["metric_calls"]["scoring"] == spent["evaluations_charged"] <= spent["evaluation_limit"]
    calls = metrics["lm_budget"]["calls"]
    stages = metrics["lm_budget"]["calls_by_stage"]
    assert stages["dataset"] == {}
    assert stages["optimization"]["reflection"] > 0
    assert stages["holdout"] == {"task": 2 * metrics["holdout_examples"], "judge": 2 * metrics["holdout_examples"]}
    assert {role: sum(stage.get(role, 0) for stage in stages.values()) for role in calls} == calls
    assert calls["task"] > 0 and calls["judge"] > 0 and calls["reflection"] > 0
    # Every LM call either reached the fixture or was a DSPy cache hit (the
    # budget charges both); none failed, so none went to a default provider.
    assert metrics["lm_budget"]["total_calls"] >= len(fx.requests) > 0
    # Fixture reports one token each way per POST. GEPA workers copy the
    # parent DSPy tracker; charging from that tracker loses their usage.
    usage = metrics["lm_budget"]["observed_usage"]
    assert set(usage) == {"task", "judge", "reflection"}
    for key in ("prompt_tokens", "completion_tokens", "entries"):
        assert sum(row[key] for row in usage.values()) == len(fx.requests)
    assert metrics["lm_budget"]["failures"] == {}
    assert {r["body"]["model"] for r in fx.requests} == {
        metrics["models"]["roles"][role]["model"].split("/", 1)[1] for role in ("task", "reflection")}
    assert {r["authorization"] for r in fx.requests} == {f"Bearer {LOCAL_PLACEHOLDER_KEY}"}
    assert metrics["models"]["roles"]["reflection"]["endpoint"]["api_base"] == fx.base_url
    assert HINT in (skill.parent.parent.parent / "out").joinpath(
        "arith", metrics["timestamp"], "evolved_skill.md").read_text()
    assert metrics["evolved_score"] > metrics["baseline_score"]


@pytest.mark.parametrize("identity", ["matching", "missing", "different"])
def test_skill_served_model_pins(tmp_path, monkeypatch, identity):
    from tests.core import openai_fixture

    original = openai_fixture.completion

    def reply(text, model):
        payload = original(text, model)
        if model.startswith("judge-"):
            if identity == "missing":
                del payload["model"]
            elif identity == "different":
                payload["model"] = "private-unexpected-id"
        return payload

    monkeypatch.setattr(openai_fixture, "completion", reply)
    task, judge = _uid("task"), _uid("judge")
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, skill = _run_cli(tmp_path, fx, "--eval-model", task, "--judge-model", judge,
                                          "--served-task-model", task.split("/")[1],
                                          "--served-judge-model", judge.split("/")[1], "--apply")
    assert metrics, result.output
    assert metrics["models"]["roles"]["task"]["expected_served_model"] == task.split("/")[1]
    if identity == "matching":
        assert metrics["status"] in ("improved", "not_improved")
        assert metrics["lm_budget"]["calls"]["judge"] > 0
    else:
        assert result.exit_code == evolve_skill.EXIT_ERROR and metrics["status"] == "evaluation_failed"
        # Already admitted parallel rollouts can finish, but no second wave may start.
        failures = metrics["lm_budget"]["failures"]["judge"]["ModelIdentityError"]
        assert 1 <= failures <= evolve_skill.EvolutionConfig().num_threads
        assert failures == metrics["lm_budget"]["calls"]["judge"]
        assert not metrics["lm_budget"]["calls"].get("reflection")
        assert metrics["baseline_score"] is metrics["evolved_score"] is None
        assert "private-unexpected-id" not in result.output + json.dumps(metrics)
        assert (tmp_path / "out" / "arith" / metrics["timestamp"] / "baseline_skill.md").read_bytes() == skill.read_bytes()


@pytest.mark.parametrize("role", ["dataset", "relevance", "reflection"])
def test_other_role_pins_fail_before_apply(tmp_path, monkeypatch, role):
    from evolution.core import external_importers

    extra = [f"--served-{role}-model", "wrong", "--no-response-cache", "--apply"]
    if role == "dataset":
        extra += ["--eval-source", "synthetic"]
    if role == "relevance":
        def score(**kwargs):
            scorer = external_importers.RelevanceFilter(model="unused", lm=kwargs["lm"])
            msgs = [{"source": "hermes", "task_input": "What is seven plus eight?", "session_id": "s"}]
            return scorer._score_partition(msgs, "arith", "arithmetic", 10, False)

        monkeypatch.setattr(evolve_skill, "build_dataset_from_external", score)
        extra += ["--eval-source", "sessiondb", "--allow-session-data"]
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, skill = _run_cli(tmp_path, fx, *extra)
    assert metrics and metrics["status"] == "evaluation_failed", result.output
    assert result.exit_code == evolve_skill.EXIT_ERROR
    assert metrics["lm_budget"]["failures"][role] == {"ModelIdentityError": 1}
    assert metrics["baseline_score"] is metrics["evolved_score"] is None
    assert (tmp_path / "out" / "arith" / metrics["timestamp"] / "baseline_skill.md").read_bytes() == skill.read_bytes()


def test_served_model_checks_cached_copies_and_async():
    import asyncio
    from dspy.lm15 import Config, Message, Request
    from evolution.core.models import with_role

    model = _uid()
    request = Request(model=model, messages=(Message.user("identity"),), config=Config(max_tokens=16))
    with OpenAIFixture(_qa) as fx:
        factory = evolution_factory(optimizer_model=_uid(), eval_model=model, endpoint=Endpoint(fx.base_url))
        lm = factory.lm("task")
        lm(request)
        asyncio.run(lm.acall(request))
        count = len(fx.requests)
        other = with_role(factory, "task", expected_served_model="other")
        pinned = other.lm("task").copy()
        factory.roles["task"] = other.roles["task"]
        rebuilt = factory.lm("task")
        assert rebuilt is not lm and rebuilt.expected_served_model == "other"
        with pytest.raises(RuntimeError, match="task model ID"):
            pinned(request)
        with pytest.raises(RuntimeError, match="task model ID"):
            asyncio.run(pinned.acall(request))
        assert len(fx.requests) == count
        assert factory.budget.snapshot()["failures"] == {"task": {"ModelIdentityError": 2}}


def test_factory_cache_change_applies_to_memoized_roles():
    with OpenAIFixture(lambda body: "ok") as fx:
        factory = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url))
        for enabled, expected in [(True, 1), (False, 3), (True, 3)]:
            factory.cache = enabled
            lm = factory.lm("task")
            assert lm.budget is factory.budget
            assert lm("same") == lm("same") == ["ok"]
            assert len(fx.requests) == expected


def test_cli_no_response_cache_dispatches_repeated_calls(tmp_path):
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, _ = _run_cli(tmp_path, fx, "--no-response-cache")
    assert result.exit_code in (0, 3), result.output
    assert metrics["models"]["response_cache_enabled"] is False
    # This fixture has no retries, errors or multi-candidate generations.
    assert metrics["lm_budget"]["total_calls"] == len(fx.requests) > 0
    assert len({json.dumps(r["body"], sort_keys=True) for r in fx.requests}) < len(fx.requests)


@pytest.mark.parametrize("finish", ["length", "content_filter", "tool_calls", None, "unknown", "absent"])
def test_cli_withholds_holdout_when_judge_did_not_stop(tmp_path, monkeypatch, finish):
    from tests.core import openai_fixture

    original = openai_fixture.completion

    def clipped(text, model):
        payload = original(text, model)
        if "correctness" in text:
            choice = payload["choices"][0]
            if finish == "absent":
                del choice["finish_reason"]
            else:
                choice["finish_reason"] = finish
        return payload

    monkeypatch.setattr(openai_fixture, "completion", clipped)
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, _ = _run_cli(tmp_path, fx)
    assert result.exit_code != 0
    assert metrics["status"] == "evaluation_failed"
    assert metrics["lm_budget"]["failures"]["judge"]["IncompleteGeneration"] > 0
    assert metrics["baseline_score"] is metrics["evolved_score"] is metrics["improvement"] is None


@pytest.mark.parametrize("failure", ["length", "auth"])
def test_dataset_model_error_keeps_baseline_and_failure_ledger(tmp_path, monkeypatch, failure):
    from tests.core import openai_fixture

    original = openai_fixture.completion

    def clipped(text, model):
        payload = original(text, model)
        payload["choices"][0]["finish_reason"] = "length"
        return payload

    monkeypatch.setattr(openai_fixture, "completion", clipped)
    with OpenAIFixture(_pipeline_responder) as fx:
        if failure == "auth":
            fx.script = [("status", 401)]
        result, metrics, skill = _run_cli(tmp_path, fx, "--eval-source", "synthetic",
                                          "--max-lm-calls", "1", "--no-response-cache", "--trial-id", "probe")
    assert result.exit_code == evolve_skill.EXIT_ERROR and len(fx.requests) == 1
    assert metrics is not None
    assert metrics["status"] == "evaluation_failed" and metrics["failure_stage"] == "dataset"
    assert metrics["lm_budget"]["failures"]["dataset"] == {metrics["failure_type"]: 1}
    assert metrics["trial_id"] == "probe" and not metrics["models"]["response_cache_enabled"]
    assert all(metrics[k] is None for k in ("baseline_score", "evolved_score", "improvement", "p_value"))
    run = tmp_path / "out" / "arith" / metrics["timestamp"]
    assert (run / "baseline_skill.md").read_bytes() == skill.read_bytes()
    assert not (run / "evolved_skill.md").exists()


@pytest.mark.parametrize("payload", ["not-json-private-marker", '[{"foo": 1}]'])
def test_invalid_generated_cases_have_a_record_without_model_text(tmp_path, payload):
    with OpenAIFixture(lambda body: fields_answer(plan="r", test_cases=payload)) as fx:
        result, metrics, _ = _run_cli(tmp_path, fx, "--eval-source", "synthetic")
    assert result.exit_code == evolve_skill.EXIT_ERROR
    assert metrics and metrics["failure_type"] == "SyntheticDatasetError"
    assert metrics["lm_budget"]["failures"] == {"dataset": {"SyntheticDatasetError": 1}}
    assert metrics["failure_stage"] == "dataset" and metrics["p_value"] is None
    assert payload not in result.output + json.dumps(metrics)


def test_dataset_adapter_failure_is_counted_once_after_fallback(tmp_path):
    with OpenAIFixture(lambda body: "private-invalid-reply") as fx:
        result, metrics, _ = _run_cli(tmp_path, fx, "--eval-source", "synthetic", "--no-response-cache")
    assert len(fx.requests) == 2 and result.exit_code == evolve_skill.EXIT_ERROR
    assert metrics["lm_budget"]["failures"] == {"dataset": {"AdapterParseError": 1}}
    assert "private-invalid-reply" not in result.output + json.dumps(metrics)


@pytest.mark.parametrize("adapter_error", [True, False])
def test_budgeted_relevance_refuses_missing_scores(adapter_error):
    from evolution.core.external_importers import RelevanceFilter

    reply = "private-invalid-reply" if adapter_error else fields_answer(plan="r", scoring="not JSON")
    with OpenAIFixture(lambda body: reply) as fx:
        factory = evolution_factory(optimizer_model=_uid(), eval_model=_uid(), endpoint=Endpoint(fx.base_url))
        scorer = RelevanceFilter(model="unused", lm=factory.lm("relevance"))
        msgs = [{"source": "hermes", "task_input": "What is seven plus eight?", "session_id": "s"}]
        with pytest.raises(dspy.AdapterParseError if adapter_error else ValueError) as error:
            scorer._score_partition(msgs, "arith", "arithmetic", 10, False)
    assert "private-invalid-reply" not in str(error.value)
    assert factory.budget.failures == {"relevance": {type(error.value).__name__: 1}}


def test_relevance_error_preserves_dataset_failure_metrics(tmp_path, monkeypatch):
    from evolution.core.external_importers import RelevanceScoreError

    def fail(*args, **kwargs):
        raise RelevanceScoreError("missing scoring object")

    monkeypatch.setattr(evolve_skill, "_build_dataset", fail)
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, _ = _run_cli(tmp_path, fx)
    assert result.exit_code == evolve_skill.EXIT_ERROR and not fx.requests
    assert metrics and metrics["failure_type"] == "RelevanceScoreError"
    assert metrics["failure_stage"] == "dataset" and metrics["baseline_score"] is None


def test_dataset_budget_refusal_is_not_an_optimizer_error(tmp_path):
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, _ = _run_cli(tmp_path, fx, "--eval-source", "synthetic",
                                      "--max-wall-seconds", "1e-9")
    assert result.exit_code == evolve_skill.EXIT_BUDGET, result.output
    assert "dataset" in result.output and not fx.requests
    assert metrics["budget_stage"] == "dataset" and metrics["improvement"] is None
    assert metrics["lm_budget"]["total_calls"] == 0
    assert (tmp_path / "out" / "arith" / metrics["timestamp"] / "baseline_skill.md").is_file()


def test_cli_budget_exhaustion_preserves_artifacts_and_reports_na(tmp_path):
    with OpenAIFixture(_pipeline_responder) as fx:
        result, metrics, skill = _run_cli(tmp_path, fx, "--max-lm-calls", "6")
    assert result.exit_code == evolve_skill.EXIT_BUDGET, result.output
    assert metrics["status"] == "budget_exhausted"
    assert metrics["baseline_score"] is None and metrics["improvement"] is None
    assert metrics["lm_budget"]["total_calls"] == 6 == len(fx.requests)
    run_dir = tmp_path / "out" / "arith" / metrics["timestamp"]
    assert (run_dir / "baseline_skill.md").read_text() == skill.read_text()
    if metrics.get("candidate_preserved"):
        assert (run_dir / "evolved_candidate.md").exists()
        assert (run_dir / "evolved_skill.md").read_text() == skill.read_text()


def test_holdout_parse_failure_keeps_only_the_baseline_in_review_outputs(tmp_path):
    from evolution.core.dataset_builder import GoldenDatasetLoader

    def answer(body):
        held = GoldenDatasetLoader.load(tmp_path / "golden.jsonl").holdout
        if any(row.task_input in json.dumps(body["messages"]) for row in held):
            return "no fields here"
        return _pipeline_responder(body)

    with OpenAIFixture(answer) as fx:
        result, metrics, skill = _run_cli(tmp_path, fx, "--apply", "--no-response-cache")
    assert result.exit_code == evolve_skill.EXIT_ERROR and metrics["failure_stage"] == "holdout"
    run = tmp_path / "out" / "arith" / metrics["timestamp"]
    assert (run / "evolved_skill.md").read_bytes() == skill.read_bytes()
    assert (run / "skill.diff").read_bytes() == b""
    assert metrics["candidate_preserved"] and HINT in (run / "evolved_candidate.md").read_text()
    assert HINT in (run / "candidate.diff").read_text()


def test_cli_dead_endpoint_fails_closed_without_a_verdict(tmp_path):
    with OpenAIFixture(lambda body: "") as fx:
        fx.script = [("status", 500)] * 10_000
        result, metrics, _ = _run_cli(tmp_path, fx, "--iterations", "1")
    # GEPA scores failed rollouts as misses; the evolved text equals the
    # baseline, or the holdout fails closed — never an "improved" verdict.
    assert result.exit_code != 0
    if metrics:
        assert metrics["status"] == "evaluation_failed"
        assert metrics["lm_budget"]["failures"]


@pytest.mark.parametrize("extra, msg", [
    (["--api-base", "http://api.example.com/v1"], "loopback"),
    (["--api-key-env", "NOPE_UNSET_VAR", "--api-base", "http://127.0.0.1:1/v1"], "NOPE_UNSET_VAR"),
    (["--api-key-env", "X"], "needs --api-base"),
    (["--served-task-model", " "], "served model ID"),
    (["--served-dataset-model", "dataset", "--eval-source", "golden"], "requires --eval-source synthetic"),
    (["--served-relevance-model", "scorer"], "requires --eval-source sessiondb"),
    (["--served-judge-model", "judge", "--metric", "heuristic"], "requires --metric judge"),
    (["--request-timeout", "0"], "timeout"),
    (["--max-lm-calls", "0"], "positive"),
    (["--reflection-api-key-env", "UNSET"], "needs --reflection-api-base"),
])
def test_cli_rejects_bad_model_settings_before_any_call(tmp_path, extra, msg, monkeypatch):
    monkeypatch.delenv("NOPE_UNSET_VAR", raising=False)
    skill, _ = _skill_dir(tmp_path)
    args = ["--skill", str(skill), "--eval-model", "openai/task", "--optimizer-model", "openai/refl",
            "--output-dir", str(tmp_path / "out"), *extra]
    result = CliRunner().invoke(evolve_skill.main, args)
    assert result.exit_code == evolve_skill.EXIT_ERROR
    assert msg in result.output.replace("\n", " ")
    assert not list((tmp_path / "out").glob("*/*/metrics.json"))

def test_direct_judge_honors_role_then_task_without_overriding_injected_lm():
    from evolution.core.config import EvolutionConfig
    from evolution.core.fitness import LLMJudge

    config = EvolutionConfig(eval_model="openai/gpt-6.3-astra", judge_model="anthropic/claude-opus-5.5")
    assert LLMJudge(config).lm.model == config.judge_model
    injected = dspy.LM(config.eval_model)
    assert LLMJudge(config, lm=injected).lm is injected
    config.judge_model = ""
    assert LLMJudge(config).lm.model == config.eval_model
