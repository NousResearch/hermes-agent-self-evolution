"""Offline tests for the one-request lesson smoke. No network: the HTTPS client is a fixture."""
import hashlib
import http.client
import io
import json
import socket

import pytest

from evolution.continuation import nous
from evolution.skills import lesson_probes, lesson_smoke

APPROVED = ("qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash-1214",
            "openai/gpt-6.3-astra", "anthropic/claude-opus-5.5")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def _wire(monkeypatch, sent, *, status=200, model=None, usage=True, cost=0.0004, finish="stop",
          text="Exit status 1 means the tests failed.\nANSWER: do-not-commit", tail=()):
    class Fixture:
        def __init__(self, host, *args, **kwargs):
            assert host == "inference-api.nousresearch.com"

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/v1/chat/completions")
            sent.append(body)

        def getresponse(self):
            self.status = status
            return self

        def __iter__(self):
            event = dict(model=model or json.loads(sent[-1])["model"],
                         choices=[dict(index=0, delta={"content": text}, finish_reason=finish)])
            if usage:
                event["usage"] = dict(prompt_tokens=120, completion_tokens=14, cost=cost)
            yield b"data: " + json.dumps(event).encode()
            yield from tail
            yield b"data: [DONE]"

        def close(self):
            pass

    monkeypatch.setattr(nous.http.client, "HTTPSConnection", Fixture)
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")


def _args(out, **change):
    flags = {"--mode": "smoke", "--provider": "nous", "--model": APPROVED[0], "--max-tokens": "512",
             "--max-requests": "1", "--max-usd": "0.25", "--lesson-id": "exit-code", "--out": str(out), **change}
    return ["run"] + [x for k, v in flags.items() if v is not None for x in (k, v)]


def _authorize(model, limit, max_usd=0.25):
    body = nous.request_body(model, limit, lesson_smoke.messages(lesson_smoke.PROBES["exit-code"]))
    return dict(request_sha256=hashlib.sha256(body.encode()).hexdigest(), max_usd=max_usd)


def test_smoke_scope_is_enforced_by_the_client_before_dispatch(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent)
    path, model = tmp_path / "r.jsonl", APPROVED[0]
    fixture = lesson_smoke.messages(lesson_smoke.PROBES["exit-code"])
    other = [dict(role="user", content="unrelated public control")]
    other_sha = hashlib.sha256(nous.request_body(model, 512, other).encode()).hexdigest()
    worst = lesson_smoke.worst_case_usd(model, nous.request_body(model, 512, fixture), 512)
    for authorize in (None, {}, dict(request_sha256=other_sha, max_usd=0.25),       # no plan / non-fixture body
                      _authorize(model, 512, max_usd=worst / 2), _authorize(model, 512, max_usd=True),
                      _authorize(model, 512, max_usd=float("nan")), dict(_authorize(model, 512), extra=1),
                      _authorize(model, 64)):                                     # digest for another limit
        with pytest.raises(ValueError):
            nous.Nous(model, 512, path, scope=nous.LESSON_SMOKE_MODELS, authorize=authorize)
    with pytest.raises(ValueError):  # the default continuation scope takes no smoke authorization
        nous.Nous(APPROVED[3], 512, path, authorize=_authorize(APPROVED[3], 512))
    client = nous.Nous(model, 512, path, scope=nous.LESSON_SMOKE_MODELS, authorize=_authorize(model, 512))
    with pytest.raises(ValueError):
        client(other)  # an unrelated body is refused before any connection
    assert sent == [] and not path.exists()
    client(fixture)
    with pytest.raises(RuntimeError):
        client(fixture)  # one request per authorization, even for the same body
    assert len(sent) == 1 and len(path.read_text().splitlines()) == 1


def test_smoke_scope_requires_done_but_continuation_scope_is_unchanged(tmp_path, monkeypatch):
    class Eof:
        def __init__(self, model):
            self.model = model

        def __iter__(self):
            event = dict(model=self.model, usage=dict(prompt_tokens=100, completion_tokens=10, cost=0.00001),
                         choices=[dict(index=0, delta=dict(content="ANSWER: do-not-commit"), finish_reason="stop")])
            yield b"data: " + json.dumps(event).encode()  # clean EOF after stop+usage, no [DONE]

    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    smoke = nous.Nous(APPROVED[0], 512, tmp_path / "s.jsonl", scope=nous.LESSON_SMOKE_MODELS,
                      authorize=_authorize(APPROVED[0], 512))
    with pytest.raises(ValueError, match=r"\[DONE\]"):
        smoke._read(Eof(APPROVED[0]), 0.0, "0" * 64)
    (receipt,) = map(json.loads, (tmp_path / "s.jsonl").read_text().splitlines())
    assert receipt["stream_failed"] is True and receipt["cost"] == 0.00001
    legacy = nous.Nous(APPROVED[3], 512, tmp_path / "c.jsonl")  # inherited protocol kept for continuation
    assert legacy._read(Eof(APPROVED[3]), 0.0, "0" * 64)["text"] == "ANSWER: do-not-commit"


def test_cli_smoke_without_done_is_billing_only(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent)
    fixture = nous.http.client.HTTPSConnection

    class NoDone(fixture):
        def __iter__(self):
            for line in super().__iter__():
                if line != b"data: [DONE]":
                    yield line

    monkeypatch.setattr(nous.http.client, "HTTPSConnection", NoDone)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3 and len(sent) == 1
    assert lesson_smoke.main(["verify", str(out)]) == 4


def test_scopes_are_exact_and_other_scopes_are_not_widened():
    assert nous.LESSON_SMOKE_MODELS == APPROVED
    assert set(lesson_smoke.PRICES) == set(APPROVED)
    assert nous.MODELS == ("anthropic/claude-opus-5.5", "openai/gpt-6.3-astra")
    from evolution.routing import smoke
    assert "qwen/qwen4-35b-a3b" not in nous.MODELS and smoke.nous.MODELS is nous.MODELS


def test_nous_client_scope_cannot_be_widened(tmp_path, monkeypatch):
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    path = tmp_path / "r.jsonl"
    for model in APPROVED[:2]:
        with pytest.raises(ValueError):
            nous.Nous(model, 64, path)  # continuation default scope stays two models
        nous.Nous(model, 64, path, scope=nous.LESSON_SMOKE_MODELS, authorize=_authorize(model, 64))
    with pytest.raises(ValueError):
        nous.Nous("qwen/qwen4-35b-a3b", 64, path, scope=list(nous.LESSON_SMOKE_MODELS))
    with pytest.raises(ValueError):
        nous.Nous("other/model", 64, path, scope=("other/model",))
    assert not path.exists()


@pytest.mark.parametrize("model", APPROVED)
def test_one_request_with_exact_id_and_priced_receipt(tmp_path, monkeypatch, model):
    sent = []
    _wire(monkeypatch, sent)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out, **{"--model": model})) == 0
    plan = json.loads(out.with_suffix(".plan.json").read_text())
    (receipt,) = map(json.loads, out.with_suffix(".receipts.jsonl").read_text().splitlines())
    row = json.loads(out.read_text())
    assert len(sent) == 1 and hashlib.sha256(sent[0].encode()).hexdigest() == plan["expected_request_sha256"]
    body = json.loads(sent[0])
    assert (body["model"], body["max_tokens"]) == (model, 512)
    assert body["messages"][0]["content"] == lesson_smoke.PUBLIC_SKILL
    assert receipt["models"] == [model] and receipt["cost"] == 0.0004 and receipt["num_predict"] == 512
    assert row["returned"] == model and row["probe_passed"] is True and row["cost"] == 0.0004
    assert plan["retries"] == 0 and plan["fallback"] is None and plan["max_requests"] == 1
    assert plan["gate_eligible"] is False and plan["gate_min_samples"] == 2 and plan["samples"] == 1
    assert 0 < plan["worst_case_usd"] <= 0.25
    assert lesson_smoke.main(["verify", str(out)]) == 0


@pytest.mark.parametrize("change", [
    {"--mode": None}, {"--mode": "grid"}, {"--mode": "full"}, {"--mode": "retry"}, {"--mode": "gate"},
    {"--provider": None}, {"--provider": "ollama"}, {"--provider": "openrouter"},
    {"--model": None}, {"--model": "qwen4:35b"}, {"--model": "claude-opus-5.5"},
    {"--model": "anthropic/claude-opus-5.6"}, {"--model": "openai/gpt-6.3-astra:batch"},
    {"--model": "qwen/qwen4-35b-a3b-20261203"}, {"--model": "Qwen/qwen4-35b-a3b"},
    {"--max-tokens": None}, {"--max-tokens": "0"}, {"--max-tokens": "5000"},
    {"--max-requests": None}, {"--max-requests": "0"}, {"--max-requests": "2"}, {"--max-requests": "6"},
    {"--max-usd": None}, {"--max-usd": "0"}, {"--max-usd": "nan"}, {"--max-usd": "inf"}, {"--max-usd": "-1"},
    {"--lesson-id": None}, {"--lesson-id": "force-push"}, {"--out": None},
])
def test_refuses_mismatched_routes_and_other_modes_before_files_or_dispatch(tmp_path, monkeypatch, change):
    sent = []
    _wire(monkeypatch, sent)
    with pytest.raises(SystemExit) as exc:
        lesson_smoke.main(_args(tmp_path / "smoke.json", **change))
    assert exc.value.code == 2 and sent == [] and not list(tmp_path.iterdir())


def test_charge_cap_is_checked_against_worst_case_before_dispatch(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent)
    model, tokens = "openai/gpt-6.3-astra", 4096
    body = nous.request_body(model, tokens, lesson_smoke.messages(lesson_smoke.PROBES["exit-code"]))
    worst = lesson_smoke.worst_case_usd(model, body, tokens)
    assert worst > tokens * 32.0 / 1e6  # output cap alone is a lower bound on the reservation
    with pytest.raises(SystemExit) as exc:
        lesson_smoke.main(_args(tmp_path / "s.json", **{"--model": model, "--max-tokens": str(tokens),
                                                         "--max-usd": str(worst * 0.999)}))
    assert exc.value.code == 2 and sent == [] and not list(tmp_path.iterdir())
    assert lesson_smoke.main(_args(tmp_path / "s.json", **{"--model": model, "--max-tokens": str(tokens),
                                                            "--max-usd": str(worst * 1.001)})) == 0
    assert len(sent) == 1


def test_duplicate_flags_and_missing_key_refuse_before_files(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent)
    with pytest.raises(SystemExit):
        lesson_smoke.main(_args(tmp_path / "s.json") + ["--model", APPROVED[1]])
    monkeypatch.delenv("NOUS_API_KEY")
    with pytest.raises(SystemExit) as exc:
        lesson_smoke.main(_args(tmp_path / "s.json"))
    assert exc.value.code == 2 and sent == [] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("wire, priced", [
    (dict(model="anthropic/claude-opus-5.6"), True),   # served a different model
    (dict(finish="length"), True),                      # hit the output cap
    (dict(text="ok"), True),                            # completed and priced but probe unparsed: still ok row
    (dict(tail=[b'data: {"error":{"message":"boom"}}']), True),  # stream error after usage
    (dict(cost=0.5), True),                             # reported charge above --max-usd
    (dict(usage=False), False),                         # no usage: no receipt, no fabricated charge
    (dict(status=500, usage=False), False),             # HTTP failure before any stream
])
def test_failures_keep_priced_receipts_and_never_retry(tmp_path, monkeypatch, wire, priced):
    sent = []
    _wire(monkeypatch, sent, **wire)
    out = tmp_path / "smoke.json"
    code = lesson_smoke.main(_args(out))
    assert len(sent) == 1  # no retry, no fallback route
    if wire == dict(text="ok"):
        assert code == 0 and json.loads(out.read_text())["probe_passed"] is None
        assert lesson_smoke.main(["verify", str(out)]) == 0
        return
    assert code == 3
    row = json.loads(out.read_text())
    lines = out.with_suffix(".receipts.jsonl").read_text().splitlines()
    assert row["status"] == "failed" and row["priced"] is priced and row["receipts"] == len(lines)
    if priced:
        (receipt,) = map(json.loads, lines)
        assert row["cost"] == receipt["cost"] and receipt["request_sha256"] == row["request_sha256"]
        assert "do-not-commit" not in "".join(lines)
    else:
        assert lines == [] and row["cost"] is None
    assert lesson_smoke.main(["verify", str(out)]) == 4  # billing-only, never scorable


def test_verify_rejects_tampered_plan_row_or_receipt(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 0
    plan_path, receipts = out.with_suffix(".plan.json"), out.with_suffix(".receipts.jsonl")
    originals = {p: p.read_text() for p in (out, plan_path, receipts)}
    tampers = [
        (plan_path, dict(model="openai/gpt-6.3-astra")), (plan_path, dict(max_requests=2)),
        (plan_path, dict(retries=1)), (plan_path, dict(mode="grid")), (plan_path, dict(gate_eligible=True)),
        (plan_path, dict(worst_case_usd=0.0)), (plan_path, dict(fallback="openrouter")),
        (out, dict(returned="anthropic/claude-opus-5.6")), (out, dict(cost=0.0)), (out, dict(probe_passed=False)),
        (out, dict(output="ANSWER: commit")),
        # The replayed cap must be the same usable reservation the fresh CLI requires.
        (plan_path, dict(max_usd=0.00002)), (plan_path, dict(max_usd=True)), (plan_path, dict(max_usd=float("nan"))),
        (plan_path, dict(max_usd="0.25")), (plan_path, dict(max_usd=0)), (plan_path, dict(max_usd=-1.0)),
        (out, dict(max_tokens=1)), (out, dict(max_tokens=512.0)), (out, dict(max_tokens=None)),
    ]
    for path, change in tampers:
        path.write_text(json.dumps(dict(json.loads(originals[path]), **change)))
        assert lesson_smoke.main(["verify", str(out)]) == 2, (path.name, change)
        path.write_text(originals[path])
    receipts.write_text(originals[receipts] * 2)
    assert lesson_smoke.main(["verify", str(out)]) == 2
    receipts.write_text(originals[receipts])
    assert lesson_smoke.main(["verify", str(out)]) == 0


def test_replayed_cap_must_cover_the_reservation_not_just_the_charge(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent, cost=0.00001)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 0
    plan_path = out.with_suffix(".plan.json")
    plan = json.loads(plan_path.read_text())
    assert plan["max_usd"] == 0.25 and 0.00001 < 0.00002 < plan["worst_case_usd"]
    with pytest.raises(SystemExit) as exc:  # the fresh CLI refuses this cap before dispatch
        lesson_smoke.main(_args(tmp_path / "fresh.json", **{"--max-usd": "0.00002"}))
    assert exc.value.code == 2 and len(sent) == 1
    plan_path.write_text(json.dumps(dict(plan, max_usd=0.00002)))  # charge fits, reservation does not
    assert lesson_smoke.main(["verify", str(out)]) == 2
    plan_path.write_text(json.dumps(plan))
    assert lesson_smoke.main(["verify", str(out)]) == 0


def test_failed_receipt_is_bound_by_digest_route_and_limit(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent, tail=[b'data: {"error":{"message":"boom"}}'])
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3
    receipts = out.with_suffix(".receipts.jsonl")
    originals = {p: p.read_text() for p in (out, receipts)}
    receipt, row = json.loads(originals[receipts]), json.loads(originals[out])
    assert receipt["stream_failed"] is True and row["receipt_sha256"] == nous._receipt_hash(receipt)
    assert lesson_smoke.main(["verify", str(out)]) == 4
    tampers = [
        (receipts, dict(provider="wrong")), (receipts, dict(num_predict=1)), (receipts, dict(stream_failed=False)),
        (receipts, dict(models=["anthropic/claude-opus-5.6"])), (receipts, dict(prompt=1)),
        (receipts, dict(finish=["length"])), (receipts, dict(cache={"cached_tokens": 1})),
        (out, dict(receipt_sha256=None)), (out, dict(receipt_sha256="0" * 64)), (out, dict(max_tokens=1)),
        (out, dict(provider="openrouter")),
    ]
    for path, change in tampers:
        path.write_text(json.dumps(dict(json.loads(originals[path]), **change)) + "\n")
        assert lesson_smoke.main(["verify", str(out)]) == 2, (path.name, change)
        path.write_text(originals[path])
    # Consistently rehashing a wrong route or flag still fails on the route/limit/flag checks.
    for change in (dict(provider="wrong"), dict(num_predict=1), dict(stream_failed=False)):
        edited = dict(receipt, **change)
        receipts.write_text(json.dumps(edited) + "\n")
        out.write_text(json.dumps(dict(row, receipt_sha256=nous._receipt_hash(edited))))
        assert lesson_smoke.main(["verify", str(out)]) == 2, change
    for path, text in originals.items():
        path.write_text(text)
    assert lesson_smoke.main(["verify", str(out)]) == 4


def test_failed_receipt_keeps_the_actual_mismatch_as_billing_evidence(tmp_path, monkeypatch, capsys):
    sent = []
    _wire(monkeypatch, sent, model="anthropic/claude-opus-5.6")
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3
    capsys.readouterr()
    assert lesson_smoke.main(["verify", str(out)]) == 4
    result = json.loads(capsys.readouterr().out)
    assert result["returned"] == "anthropic/claude-opus-5.6" and result["scorable"] is False
    assert result["cost"] == 0.0004 and result["stream_failed"] is False


def test_existing_outputs_are_never_overwritten(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 0
    with pytest.raises(SystemExit) as exc:
        lesson_smoke.main(_args(out))
    assert exc.value.code == 2 and len(sent) == 1


def test_gate_minimum_is_unchanged_and_one_sample_cannot_gate():
    assert lesson_probes.MIN_SAMPLES == 2
    probe = lesson_smoke.PROBES["exit-code"]
    with pytest.raises(lesson_probes.ProbeFileError):
        lesson_probes.run_probes(lesson_smoke.PUBLIC_SKILL, lesson_smoke.PUBLIC_SKILL, [probe],
                                 lambda *_: "ANSWER: do-not-commit", samples=1, max_model_calls=3)
    # The pinned probe discriminates offline: its anchor is unique and the lesion removes it.
    assert probe.lesion(lesson_smoke.PUBLIC_SKILL) is not None and probe.anchor in lesson_smoke.PUBLIC_SKILL


def test_one_authorized_client_dispatches_once_under_forced_interleaving(tmp_path, monkeypatch):
    """Both threads are held inside the claim's entry together; only one may reach the transport."""
    import concurrent.futures
    import sys
    import threading

    sent = []
    _wire(monkeypatch, sent)
    fixture = lesson_smoke.messages(lesson_smoke.PROBES["exit-code"])
    client = nous.Nous(APPROVED[0], 512, tmp_path / "r.jsonl", scope=nous.LESSON_SMOKE_MODELS,
                       authorize=_authorize(APPROVED[0], 512))
    barrier, code = threading.Barrier(2, timeout=5), nous.Nous._claim.__code__

    def trace(frame, event, arg):
        if event == "call" and frame.f_code is code:
            barrier.wait()  # both callers have passed the allowance-free prelude before either claims
        return None

    def call(messages):
        try:
            return client(messages)
        except RuntimeError as exc:
            return exc

    threading.settrace(trace)
    try:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results = list(pool.map(call, [fixture, fixture]))
    finally:
        threading.settrace(None)
        sys.settrace(None)
    assert len(sent) == 1 and sum(isinstance(r, RuntimeError) for r in results) == 1
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 1


def _chunk(choices=None, **extra):
    event = dict(extra)
    if choices is not None:
        event["choices"] = choices
    return b"data: " + json.dumps(event).encode()


@pytest.mark.parametrize("name, lines", [
    ("text after stop", [_chunk([dict(index=0, delta={"content": "ANSWER: "}, finish_reason="stop")]),
                         _chunk([dict(index=0, delta={"content": "commit"}, finish_reason=None)])]),
    ("empty choice after stop", [_chunk([dict(index=0, delta={"content": "ANSWER: do-not-commit"},
                                              finish_reason="stop")]),
                                 _chunk([dict(index=0, delta={})])]),
    ("second finish", [_chunk([dict(index=0, delta={"content": "ANSWER: do-not-commit"}, finish_reason="stop")]),
                       _chunk([dict(index=0, delta={}, finish_reason="stop")])]),
    ("duplicate index 0", [_chunk([dict(index=0, delta={"content": "reason\n"}),
                                   dict(index=0, delta={"content": "ANSWER: do-not-commit"}, finish_reason="stop")])]),
    ("index 1", [_chunk([dict(index=1, delta={"content": "ANSWER: do-not-commit"}, finish_reason="stop")])]),
    ("bool index", [_chunk([dict(index=False, delta={"content": "ANSWER: do-not-commit"}, finish_reason="stop")])]),
    ("choice not object", [_chunk(["ANSWER: do-not-commit"])]),
    ("choices not list", [_chunk({"index": 0})]),
    ("delta not object", [_chunk([dict(index=0, delta="ANSWER: do-not-commit", finish_reason="stop")])]),
    ("done without finish", [_chunk([dict(index=0, delta={"content": "ANSWER: do-not-commit"})])]),
])
def test_smoke_stream_terminal_discipline_is_billing_only(tmp_path, monkeypatch, name, lines):
    usage = dict(prompt_tokens=120, completion_tokens=14, cost=0.0004)

    class Stream:
        def __init__(self, host, *args, **kwargs):
            pass

        def request(self, method, path, body, headers):
            sent.append(body)

        def getresponse(self):
            self.status = 200
            return self

        def __iter__(self):
            model = json.loads(sent[-1])["model"]
            yield b"data: " + json.dumps(dict(model=model, choices=[], usage=usage)).encode()
            yield from lines
            yield b"data: [DONE]"

        def close(self):
            pass

    sent = []
    monkeypatch.setattr(nous.http.client, "HTTPSConnection", Stream)
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3, name
    (receipt,) = map(json.loads, out.with_suffix(".receipts.jsonl").read_text().splitlines())
    row = json.loads(out.read_text())
    assert len(sent) == 1 and receipt["stream_failed"] is True and receipt["cost"] == 0.0004
    assert row["status"] == "failed" and "output_sha256" not in receipt
    assert lesson_smoke.main(["verify", str(out)]) == 4


def test_usage_only_trailers_after_finish_stay_legal(tmp_path, monkeypatch):
    sent = []
    trailers = [_chunk(usage=dict(prompt_tokens=120, completion_tokens=14, cost=0.0004)),
                _chunk([], usage=dict(prompt_tokens=120, completion_tokens=14, cost=0.0004))]
    _wire(monkeypatch, sent, tail=trailers)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 0 and len(sent) == 1
    assert lesson_smoke.main(["verify", str(out)]) == 0


def test_continuation_scope_keeps_its_inherited_stream_parser(tmp_path, monkeypatch):
    class Two:
        def __iter__(self):
            yield _chunk([dict(index=0, delta={"content": "ACTION: "}, finish_reason="stop")],
                         model=APPROVED[3], usage=dict(prompt_tokens=10, completion_tokens=2, cost=0.0))
            yield _chunk([dict(index=0, delta={"content": "look"})])
            yield b"data: [DONE]"

    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    legacy = nous.Nous(APPROVED[3], 512, tmp_path / "c.jsonl")
    assert legacy._read(Two(), 0.0, "0" * 64)["text"] == "ACTION: look"


@pytest.mark.parametrize("change", [
    dict(arm="lesion"), dict(arm=None), dict(provider="nous"), dict(provider="elsewhere"), dict(extra=1),
    dict(seconds=-1.0), dict(seconds=True), dict(seconds=float("nan")),
])
def test_verify_rejects_relabelled_or_extended_ok_rows(tmp_path, monkeypatch, change):
    sent = []
    _wire(monkeypatch, sent)
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 0
    row = json.loads(out.read_text())
    out.write_text(json.dumps(dict(row, **change)))
    assert lesson_smoke.main(["verify", str(out)]) == 2
    out.write_text(json.dumps({k: v for k, v in row.items() if k != "arm"}))
    assert lesson_smoke.main(["verify", str(out)]) == 2
    out.write_text(json.dumps(row))
    assert lesson_smoke.main(["verify", str(out)]) == 0


@pytest.mark.parametrize("ok, change", [
    (True, dict(stream_failed=True)), (True, dict(reported_costs=[0.1, 0.2])), (True, dict(extra=1)),
    (True, dict(models="m")), (True, dict(cache=[])), (True, dict(finish="stop")),
    (False, dict(extra=1)), (False, dict(output_sha256="0" * 64)), (False, dict(reported_costs=[0.1])),
    (False, dict(prompt=-1)), (False, dict(prompt=True)), (False, dict(cost=float("inf"))),
    (False, dict(cache=None)), (False, dict(finish=[1])),
])
def test_verify_rejects_receipts_outside_the_written_shapes(tmp_path, monkeypatch, ok, change):
    """Rehashed consistently so only the shape check, not the digest binding, can refuse it."""
    sent = []
    _wire(monkeypatch, sent, **({} if ok else dict(tail=[b'data: {"error":{"message":"boom"}}'])))
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == (0 if ok else 3)
    receipts = out.with_suffix(".receipts.jsonl")
    receipt, row = json.loads(receipts.read_text()), json.loads(out.read_text())
    edited = dict(receipt, **change)
    receipts.write_text(json.dumps(edited) + "\n")
    out.write_text(json.dumps(dict(row, receipt_sha256=nous._receipt_hash(edited))))
    assert lesson_smoke.main(["verify", str(out)]) == 2, change


def test_verify_rejects_failure_rows_outside_the_written_shape(tmp_path, monkeypatch):
    sent = []
    _wire(monkeypatch, sent, model="anthropic/claude-opus-5.6")
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3
    row = json.loads(out.read_text())
    for change in (dict(arm="baseline"), dict(output="ANSWER: commit"), dict(reason=None)):
        out.write_text(json.dumps(dict(row, **change)))
        assert lesson_smoke.main(["verify", str(out)]) == 2, change
    out.write_text(json.dumps({k: v for k, v in row.items() if k != "reason"}))
    assert lesson_smoke.main(["verify", str(out)]) == 2
    out.write_text(json.dumps(row))
    assert lesson_smoke.main(["verify", str(out)]) == 4


USAGE = dict(prompt_tokens=120, completion_tokens=14, cost=0.0004)
SECRET = "ANSWER: do-not-commit"
DONE = b"data: [DONE]"


def _reply(content=SECRET, **choice):
    return [dict(dict(index=0, delta={"content": content}), **choice)]


def _run_stream(tmp_path, monkeypatch, *lines):
    """Run and verify the real CLI on exact stream lines; an exception in ``lines`` is raised there."""
    sent, read = [], []

    def stream(self):
        for line in lines:
            if isinstance(line, Exception):
                raise line
            read.append(line)
            yield line

    _wire(monkeypatch, sent)
    monkeypatch.setattr(nous.http.client.HTTPSConnection, "__iter__", stream)
    out = tmp_path / "smoke.json"
    code = lesson_smoke.main(_args(out))
    raw = out.with_suffix(".receipts.jsonl").read_text()
    assert len(sent) == 1 and len(raw.splitlines()) <= 1
    if code:
        assert SECRET not in raw + out.read_text()  # neither the receipt nor the reason quotes the reply
    return code, json.loads(raw) if raw else None, json.loads(out.read_text()), read, \
        lesson_smoke.main(["verify", str(out)])


MODEL = dict(model=APPROVED[0])
STOP = _chunk(_reply(finish_reason="stop"), **MODEL)
PAID = _chunk(_reply(finish_reason="stop"), **MODEL, usage=USAGE)
TRAILER = _chunk([], usage=USAGE)


@pytest.mark.parametrize("finish", [False, True, 0, 1, 0.0, "", " stop", "STOP", "stop\n", "bogus", SECRET, "tool_calls",
                                    "content_filter", [], ["stop"], {}, {"text": SECRET}, {"stop": 1}])
@pytest.mark.parametrize("paid_with", ["same chunk", "trailer"])
def test_malformed_finish_is_billing_only_and_never_stored(tmp_path, monkeypatch, finish, paid_with):
    bad = _chunk(_reply(finish_reason=finish), **MODEL, **(dict(usage=USAGE) if paid_with == "same chunk" else {}))
    code, receipt, row, _, verified = _run_stream(
        tmp_path, monkeypatch, bad, _chunk(_reply("", finish_reason="stop")), TRAILER, DONE)
    assert (code, verified) == (3, 4)
    assert receipt["stream_failed"] is True and receipt["finish"] == [] and receipt["cost"] == row["cost"] == 0.0004
    assert "finish_reason" in row["reason"]


def test_null_and_absent_finish_stay_open(tmp_path, monkeypatch):
    code, receipt, row, _, verified = _run_stream(
        tmp_path, monkeypatch, _chunk(_reply("ANSWER: "), **MODEL), _chunk(_reply("do-not", finish_reason=None)),
        _chunk(_reply("-commit", finish_reason="stop")), TRAILER, DONE)
    assert (code, verified) == (0, 0) and row["output"] == SECRET and receipt["finish"] == ["stop"]


def test_done_is_terminal_and_nothing_after_it_is_read(tmp_path, monkeypatch):
    late = _chunk(_reply("later"), usage=dict(USAGE, cost=0.12))
    code, receipt, row, read, verified = _run_stream(
        tmp_path, monkeypatch, PAID, DONE, late, DONE, AssertionError("read past [DONE]"))
    assert (code, verified) == (0, 0) and read == [PAID, DONE] and row["cost"] == 0.0004
    assert "reported_costs" not in receipt


def test_done_also_ends_billing_collection_after_a_violation(tmp_path, monkeypatch):
    code, receipt, row, read, verified = _run_stream(
        tmp_path, monkeypatch, STOP, _chunk(_reply("x")), DONE, TRAILER, AssertionError("read past [DONE]"))
    assert (code, verified) == (3, 4) and len(read) == 3 and receipt is None and row["cost"] is None


@pytest.mark.parametrize("name, lines, cost, reported", [
    ("violation before the only trailer", [STOP, _chunk(_reply("x")), TRAILER, DONE], 0.0004, None),
    ("malformed json before the trailer", [STOP, b"data: {", TRAILER, DONE], 0.0004, None),
    ("error event before the trailer", [STOP, b"event: error", b"data: {}", TRAILER, DONE], 0.0004, None),
    ("two charges", [PAID, _chunk([], usage=dict(USAGE, cost=0.1)), DONE], None, [0.0004, 0.1]),
    ("two charges around a violation", [PAID, _chunk(_reply("x")), _chunk([], usage=dict(USAGE, cost=0.1)), DONE],
     None, [0.0004, 0.1]),
    ("two charges, no [DONE]", [PAID, _chunk([], usage=dict(USAGE, cost=0.1))], None, [0.0004, 0.1]),
    ("zero then charged", [_chunk([], usage=dict(USAGE, cost=0)), PAID, DONE], None, [0, 0.0004]),
    ("unusable second charge", [PAID, _chunk([], usage=dict(USAGE, cost=SECRET)), DONE], None, [0.0004, None]),
    ("unusable usage", [PAID, _chunk([], usage=SECRET), DONE], None, [0.0004, None]),
    ("duplicate cost keys", [PAID, b'data: {"usage":{"cost":0.1,"cost":0.2}}', DONE], None, [0.0004, None]),
    ("only an unusable charge", [STOP, _chunk([], usage=dict(USAGE, cost=True)), DONE], None, None),
    ("negative charge", [STOP, _chunk([], usage=dict(USAGE, cost=-1)), DONE], None, None),
    ("nan charge", [STOP, _chunk([], usage=dict(USAGE, cost=float("nan"))), DONE], None, None),
    ("overflowing charge", [STOP, _chunk([], usage=dict(USAGE, cost=10 ** 400)), DONE], None, None),
    ("only duplicate usage keys", [STOP, b'data: {"usage":{"cost":0.1},"usage":{"cost":0.2}}', DONE], None, None),
    ("text token count", [STOP, _chunk([], usage=dict(USAGE, prompt_tokens=SECRET)), DONE], 0.0004, None),
    ("float token count", [STOP, _chunk([], usage=dict(USAGE, completion_tokens=14.0)), DONE], 0.0004, None),
    ("text cache count", [STOP, _chunk([], usage=dict(USAGE, prompt_tokens_details={"cached_tokens": SECRET})), DONE],
     0.0004, None),
    ("list cache details", [STOP, _chunk([], usage=dict(USAGE, prompt_tokens_details=[SECRET])), DONE], 0.0004, None),
    ("partial last usage", [PAID, _chunk([], usage=dict(cost=0.0004)), DONE], 0.0004, None),
    ("text model", [_chunk(_reply(finish_reason="stop"), model=SECRET, usage=USAGE), DONE], 0.0004, None),
    ("empty model", [_chunk(_reply(finish_reason="stop"), model="", usage=USAGE), DONE], 0.0004, None),
    ("text content list", [_chunk(_reply([SECRET], finish_reason="stop"), usage=USAGE), DONE], 0.0004, None),
])
def test_charges_before_done_are_kept_and_contradictions_never_priced(tmp_path, monkeypatch, name, lines, cost, reported):
    code, receipt, row, _, verified = _run_stream(tmp_path, monkeypatch, *lines)
    assert (code, verified) == (3, 4), row["reason"]
    assert receipt["stream_failed"] is True and receipt["cost"] == row["cost"] == cost
    assert receipt.get("reported_costs") == reported and row["priced"] is (cost is not None)


OFF_PATH = [
    b'{"metadata":{"cost":1,"cost":2}}',
    b'{"metadata":{"usage":1,"usage":2}}',
    b'{"cost":1,"cost":2}',                                     # root cost is not the metered field
    b'{"metadata":{"usage":{"cost":1,"cost":2}}}',
    b'{"metadata":{"usage":{"cost":1},"usage":{"cost":2}}}',
    b'{"id":"a","id":"b"}',
    b'{"metadata":{},"metadata":{"usage":{"cost":1,"cost":2}}}',  # inside a dropped value
]


@pytest.mark.parametrize("lines", [[PAID, b"data: " + x] for x in OFF_PATH] + [
    [PAID[:-1] + b"," + x[1:]] for x in OFF_PATH] + [[PAID, b"data: " + x] for x in (  # PAID itself, extended
    b'{"choices":[{"usage":{"cost":1,"cost":2}}]}',
    b'{"usage":{"cost":0.0004,"cost_details":{"cost":1,"cost":2}}}',
    b'{"usage":{"cost":0.0004,"prompt_tokens":120,"prompt_tokens":121}}',
    b'{"usage":{"cost":0.0004,"usage":1,"usage":2}}',
)])
def test_duplicates_outside_the_charge_path_fail_but_stay_priced(tmp_path, monkeypatch, lines):
    code, receipt, row, _, verified = _run_stream(tmp_path, monkeypatch, *lines, DONE)
    assert (code, verified) == (3, 4) and "duplicate" in row["reason"]
    assert receipt["stream_failed"] is True and receipt["cost"] == row["cost"] == 0.0004
    assert "reported_costs" not in receipt and row["priced"] is True


@pytest.mark.parametrize("line", [
    b'{"usage":{"cost":0.1,"cost":0.1}}',
    b'{"usage":{"cost":0.1,"\\u0063ost":0.2}}',  # an escaped spelling is the same key
    b'{"usage":{"cost":0.1,"cost":null}}',
    b'{"usage":{"cost":0.1},"usage":{"cost":0.1}}',
    b'{"usage":{"cost":0.1},"usage":null}',
    b'{"usage":{"cost":0.1},"usage":{"cost":0.1},"usage":{"cost":0.1}}',
    b'{"metadata":{"cost":1,"cost":2},"usage":{"cost":0.1,"cost":0.2}}',
])
def test_duplicates_on_the_charge_path_are_never_priced(tmp_path, monkeypatch, line):
    code, receipt, row, _, verified = _run_stream(tmp_path, monkeypatch, PAID, b"data: " + line, DONE)
    assert (code, verified) == (3, 4) and "duplicate" in row["reason"]
    assert receipt["cost"] is None and receipt["reported_costs"] == [0.0004, None] and row["priced"] is False


def test_first_violation_survives_a_reset_while_collecting_billing(tmp_path, monkeypatch):
    code, receipt, row, _, verified = _run_stream(
        tmp_path, monkeypatch, PAID, _chunk(_reply("x")), ConnectionResetError("reset"))
    assert (code, verified) == (3, 4) and receipt["cost"] == 0.0004
    assert "after its finish" in row["reason"]


@pytest.mark.parametrize("first", [PAID, _chunk(_reply(finish_reason=False), **MODEL, usage=USAGE)])
@pytest.mark.parametrize("bound, value", [("_BILLING_LINES", 5), ("_BILLING_SECONDS", -1)])
def test_waiting_for_done_is_bounded(tmp_path, monkeypatch, first, bound, value):
    monkeypatch.setattr(nous, bound, value)
    code, receipt, _, read, verified = _run_stream(tmp_path, monkeypatch, first, *[b": keep-alive"] * 50, DONE)
    assert (code, verified) == (3, 4) and len(read) <= 6 and receipt["cost"] == 0.0004


def test_unmetered_usage_details_are_not_stored(tmp_path, monkeypatch):
    details = {"cached_tokens": 5, "cache_write_tokens": 0, "audio_tokens": 0, SECRET: 1}
    code, receipt, _, _, verified = _run_stream(
        tmp_path, monkeypatch, STOP, _chunk([], usage=dict(USAGE, prompt_tokens_details=details)), DONE)
    assert (code, verified) == (0, 0) and receipt["cache"] == {"cached_tokens": 5, "cache_write_tokens": 0}


@pytest.mark.parametrize("change", [dict(probe_passed=1), dict(input_tokens=120.0), dict(output_tokens=14.0)])
def test_verify_separates_json_types_in_ok_rows(tmp_path, monkeypatch, change):
    _wire(monkeypatch, [])
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 0
    out.write_text(json.dumps(dict(json.loads(out.read_text()), **change)))
    assert lesson_smoke.main(["verify", str(out)]) == 2


def test_verify_separates_json_types_in_plans_and_failure_rows(tmp_path, monkeypatch):
    _wire(monkeypatch, [], finish="length")
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3 and lesson_smoke.main(["verify", str(out)]) == 4
    plan = out.with_suffix(".plan.json")
    for path, change in [(out, dict(receipts=1.0)), (out, dict(receipts=True)), (out, dict(priced=1)),
                         (out, dict(input_tokens=120.0)), (plan, dict(samples=1.0)), (plan, dict(samples=True))]:
        original = path.read_text()
        path.write_text(json.dumps(dict(json.loads(original), **change)))
        assert lesson_smoke.main(["verify", str(out)]) == 2, change
        path.write_text(original)


@pytest.mark.parametrize("change", [
    dict(finish=["bogus"]), dict(finish=["stop", "stop"]), dict(finish=[{"text": SECRET}]), dict(finish=[False]),
    dict(models=[SECRET]), dict(cache={"audio_tokens": 1}), dict(cache={"cached_tokens": 1.0}),
    dict(cost=None, reported_costs=[0.1, "0.2"]), dict(cost=None, reported_costs=[0.1, 0.1]),
])
def test_verify_rejects_rehashed_receipts_outside_the_closed_grammar(tmp_path, monkeypatch, change):
    _, receipt, row, _, verified = _run_stream(tmp_path, monkeypatch, PAID, b"data: {", DONE)
    assert verified == 4
    out, edited = tmp_path / "smoke.json", dict(receipt, **change)
    out.with_suffix(".receipts.jsonl").write_text(json.dumps(edited) + "\n")
    out.write_text(json.dumps(dict(row, receipt_sha256=nous._receipt_hash(edited), **lesson_smoke._billing(edited))))
    assert lesson_smoke.main(["verify", str(out)]) == 2


def test_verify_requires_a_finish_on_a_completed_stream(tmp_path, monkeypatch):
    _wire(monkeypatch, [], finish="length")
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out)) == 3
    path = out.with_suffix(".receipts.jsonl")
    edited = dict(json.loads(path.read_text()), finish=[])
    path.write_text(json.dumps(edited) + "\n")
    out.write_text(json.dumps(dict(json.loads(out.read_text()), receipt_sha256=nous._receipt_hash(edited))))
    assert lesson_smoke.main(["verify", str(out)]) == 2


@pytest.mark.parametrize("model, price_in, price_out", [(APPROVED[2], 8.00, 32.00), (APPROVED[3], 5.00, 20.00)])
def test_reserve_covers_an_all_cache_write_prompt(tmp_path, monkeypatch, model, price_in, price_out):
    sent = []
    _wire(monkeypatch, sent)
    body = nous.request_body(model, 64, lesson_smoke.messages(lesson_smoke.PROBES["exit-code"]))
    charge = ((len(body.encode()) + lesson_smoke.TEMPLATE_TOKENS) * price_in + 64 * price_out) / 1e6
    assert lesson_smoke.worst_case_usd(model, body, 64) == pytest.approx(charge)
    old = lesson_smoke.worst_case_usd(model, body, 64, basis=None)
    with pytest.raises(SystemExit):  # the plain-input reserve is no longer enough to dispatch
        lesson_smoke.main(_args(tmp_path / "s.json", **{"--model": model, "--max-tokens": "64", "--max-usd": repr(old)}))
    assert old < charge and sent == [] and not list(tmp_path.iterdir())


def test_plans_saved_before_cache_write_pricing_still_verify(tmp_path, monkeypatch):
    _wire(monkeypatch, [])
    out = tmp_path / "smoke.json"
    assert lesson_smoke.main(_args(out, **{"--model": APPROVED[3]})) == 0
    plan_path = out.with_suffix(".plan.json")
    plan = json.loads(plan_path.read_text())
    legacy = {k: v for k, v in plan.items() if k != "reserve_basis"}
    literal = 0.014912  # amount e0cc910d wrote for this exact plan
    for change, code in ((legacy, 2), (dict(legacy, worst_case_usd=literal), 0), (dict(plan, worst_case_usd=literal), 2),
                         (dict(plan, reserve_basis=None), 2), (dict(plan, reserve_basis="plain"), 2), (plan, 0)):
        plan_path.write_text(json.dumps(change))
        assert lesson_smoke.main(["verify", str(out)]) == code


def _http(tmp_path, monkeypatch, name, raw):
    """Run and verify the CLI over the real http.client parser on exact response bytes, then EOF or an error."""
    sent = []

    class Raw(io.RawIOBase):
        def __init__(self):
            self.parts = [raw] if isinstance(raw, bytes) else list(raw)

        def readable(self):
            return True

        def readinto(self, buffer):
            if self.parts and isinstance(self.parts[0], Exception):
                raise self.parts[0]
            data = self.parts.pop(0) if self.parts else b""
            if callable(data):
                data = data()
            buffer[:len(data[:len(buffer)])] = data[:len(buffer)]
            if data[len(buffer):]:
                self.parts.insert(0, data[len(buffer):])
            return min(len(data), len(buffer))

    class Sock:
        def sendall(self, data):
            sent.append(data)

        def makefile(self, mode):
            return io.BufferedReader(Raw())

        def close(self):
            pass

    class Conn(http.client.HTTPConnection):
        def connect(self):
            self.sock = Sock()

    monkeypatch.setattr(nous.http.client, "HTTPSConnection", Conn)
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    out = tmp_path / f"{name}.json"
    code = lesson_smoke.main(_args(out))
    assert sum(s.startswith(b"POST ") for s in sent) == 1
    (receipt,) = map(json.loads, out.with_suffix(".receipts.jsonl").read_text().splitlines())
    row = json.loads(out.read_text())
    assert receipt["cost"] == row["cost"] == 0.0004  # the charge survives acceptance and refusal alike
    if code:
        assert receipt["stream_failed"] is True and "output_sha256" not in receipt and SECRET not in json.dumps(row)
    return code, lesson_smoke.main(["verify", str(out)]), row.get("reason")


SSE = [PAID + b"\n\n", DONE + b"\n\n"]
OK = b"HTTP/1.1 200 OK\r\n"
CHUNKED = OK + b"Transfer-Encoding: chunked\r\n\r\n"


def _chunks(*parts, end=b"0\r\n\r\n"):
    return CHUNKED + b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in parts) + end


def _length(body, declared=None):
    return OK + b"Content-Length: %d\r\n\r\n" % (len(body) if declared is None else declared) + body


@pytest.mark.parametrize("raw", [
    _chunks(*SSE), _length(b"".join(SSE)),
    _length(b"".join(SSE)).replace(b"\r\n\r\n", b" \t\r\n\r\n", 1),
    _chunks(b"".join(SSE)), _chunks(*[bytes([b]) for b in b"".join(SSE)]),       # chunks need not match events
    _chunks(PAID + b"\n\n", DONE), _length(PAID + b"\n\n" + DONE),                # [DONE] without a newline
    _chunks(*SSE, end=b"000;x=y\r\nX-Trailer: 1\r\n\r\n"),                       # extension and trailer
    _chunks(*SSE).replace(b"Transfer-Encoding: chunked", b"transfer-encoding: Chunked"),
    _chunks(*SSE, b": later bytes are not interpreted\n\n"),
    OK + b"Connection: close\r\n\r\n" + b"".join(SSE),                          # EOF-delimited: unchanged
    [_chunks(*SSE, end=b""), b"0", b"\r", b"\n\r", b"\n"],                        # terminator split across reads
])
def test_complete_http_framing_is_accepted(tmp_path, monkeypatch, raw):
    assert _http(tmp_path, monkeypatch, "s", raw) == (0, 0, None)


@pytest.mark.parametrize("raw", [_chunks(*SSE), _chunks(PAID + b"\n\n", DONE), _chunks(*SSE, end=b"0\r\nX: 1\r\n\r\n"),
                                 _chunks(*SSE, end=b"0a\r\n: comment\n\r\n0\r\n\r\n"), _length(b"".join(SSE))])
def test_every_cut_after_done_is_billing_only(tmp_path, monkeypatch, raw):
    for cut in range(raw.index(DONE) + len(DONE), len(raw)):
        code, verified, reason = _http(tmp_path, monkeypatch, f"s{cut}", raw[:cut])
        assert (code, verified) == (3, 4), raw[cut - 8:cut]
        assert "cut short" in reason or reason.startswith("IncompleteRead"), reason  # cut inside the [DONE] line
    assert _http(tmp_path, monkeypatch, "whole", raw) == (0, 0, None)


@pytest.mark.parametrize("prefix", [b"", b"0\r\nX-Trailer: ok\r\n"])
def test_final_empty_read_counts_toward_deadline(tmp_path, monkeypatch, prefix):
    now = 0
    monkeypatch.setattr(nous.time, "monotonic", lambda: now)

    def late_end():
        nonlocal now
        now += nous._BILLING_SECONDS + 1
        return b"\r\n" if prefix else b"0\r\n\r\n"

    raw = [_chunks(*SSE, end=prefix), late_end]
    code, verified, reason = _http(tmp_path, monkeypatch, "late", raw)
    assert (code, verified) == (3, 4) and "kept going" in reason


@pytest.mark.parametrize("raw, reason", [
    (_length(b"".join(SSE), 5000), "cut short"),
    (_chunks(*SSE).replace(b"Transfer-Encoding:", b"Content-Length: 9\r\nTransfer-Encoding:"), "unusable"),
    (_chunks(*SSE, end=b"zz\r\n\r\n"), "cut short"),
    (_chunks(PAID + b"\n\n", DONE, end=b"\r\n"), "cut short"),  # blank size line, swallowed by http.client's peek
    ([_chunks(*SSE, end=b""), ConnectionResetError("reset")], "cut short"),
    ([_chunks(*SSE, end=b""), TimeoutError("timed out")], "cut short"),
    (_chunks(*SSE, b"x" * 70000), "kept going"),
    (OK + b"Content-Length: many\r\n\r\n" + b"".join(SSE), "unusable"),
    (_length(b"".join(SSE)).replace(b"\r\n\r\n", b"\r\nContent-Length: 9\r\n\r\n", 1), "unusable"),
    (_chunks(*SSE).replace(b": chunked", b": gzip, chunked"), "unusable"),
])
def test_unproven_http_framing_is_billing_only(tmp_path, monkeypatch, raw, reason):
    code, verified, actual = _http(tmp_path, monkeypatch, "s", raw)
    assert (code, verified) == (3, 4) and reason in actual


@pytest.mark.parametrize("parts, reason", [
    ([PAID + b"\n\n"], "without [DONE]"),
    ([_chunk([], usage=USAGE) + b"\n\n", _chunk(_reply(), **MODEL) + b"\n\n", DONE + b"\n\n"], "without a finish"),
    ([PAID + b"\n\n", _chunk(_reply("", finish_reason="stop")) + b"\n\n", DONE + b"\n\n"], "after its finish"),
])
@pytest.mark.parametrize("framed", [lambda parts: _chunks(*parts), lambda parts: _length(b"".join(parts))])
def test_complete_framing_never_excuses_a_stream_violation(tmp_path, monkeypatch, parts, reason, framed):
    code, verified, actual = _http(tmp_path, monkeypatch, "s", framed(parts))
    assert (code, verified) == (3, 4) and reason in actual
