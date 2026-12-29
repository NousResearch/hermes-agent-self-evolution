from evolution.continuation.__main__ import main


def test_run_requires_consistent_explicit_route_before_budget_or_files(tmp_path, capsys):
    import pytest

    # Deliberately underfunded: even a regression cannot reach either service.
    for route, model in [([], "qwen4:35b"), ([], "openai/gpt-6.3-astra"),
                         (["--provider", "nous"], "qwen4:35b"),
                         (["--provider", "ollama"], "openai/gpt-6.3-astra")]:
        with pytest.raises(SystemExit) as exc:
            main(["run", *route, "--model", model, "--max-calls", "1",
                  "--out", str(tmp_path / "runs" / "a.jsonl")])
        assert exc.value.code == 2 and "--provider" in capsys.readouterr().err
        assert not list(tmp_path.iterdir())


def test_remote_grid_checks_budget_and_key_before_writing(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("NOUS_API_KEY", raising=False)
    args = ["run", "--provider", "nous", "--model", "openai/gpt-6.3-astra",
            "--family", "vault", "--policies", "full", "--out", str(tmp_path / "a.jsonl")]
    assert main(args + ["--max-calls", "1"]) == 5
    assert main(args + ["--max-calls", "4"]) == 2
    assert "NOUS_API_KEY" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_stream_failure_keeps_observed_usage_but_cannot_be_scored(tmp_path, monkeypatch):
    import json
    import time
    import pytest
    from evolution.continuation import nous

    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    path = tmp_path / "attempts.jsonl"
    model = nous.MODELS[1]
    client = nous.Nous(model, 1536, path)

    details = dict(cached_tokens=4, cache_write_tokens=2)
    usage = dict(prompt_tokens=50, completion_tokens=8, cost=0.01, prompt_tokens_details=details)

    def interrupted(tail):
        yield b"data: " + json.dumps(dict(model=model, usage=usage,
                                         choices=[dict(index=0, delta={"content": "private"}, finish_reason="stop")])).encode()
        yield from tail

    partial = dict(usage, prompt_tokens_details=dict(cached_tokens=4))
    conflict = [b"data: " + json.dumps(dict(usage=dict(usage, cost=0.001))).encode()]
    for tail, error in [
        ([b"data: " + json.dumps(dict(usage=partial)).encode()], ValueError),
        ([b'data: {"usage":{}}'], ValueError),
        (conflict, ValueError),
        ([b'data: {"usage":{"cost":0.001,"cost":0.01,"completion_tokens":8,"prompt_tokens":50,"prompt_tokens_details":{"cached_tokens":4,"cache_write_tokens":2}}}'], ValueError),
        ([b'data: {"usage":{"prompt_tokens":50}}'], ConnectionResetError),
        ([b'data: {"error":{"message":"failed"}}'], ValueError),
        ([b'event: error', b'data: {"message":"failed"}'], ValueError),
        ([b'data: {"choices":[{"index":0,"delta":{"content":42}}]}'], TypeError),
        ([b'data: {"usage":{"prompt_tokens":51}}', b'data: [DONE]'], ValueError),
    ]:
        def stream():
            yield from interrupted(tail)
            if error is ConnectionResetError:
                raise ConnectionResetError("interrupted")

        with pytest.raises(error):
            client._read(stream(), time.monotonic(), "a" * 64)
        receipt = json.loads(path.read_text())
        if tail == conflict:
            assert receipt["reported_costs"] == [0.01, 0.001] and receipt["cost"] is None
        else:
            assert receipt["cost"] == 0.01
        assert receipt["request_sha256"] == "a" * 64
        assert receipt["cache"] == details
        assert receipt["stream_failed"] and "private" not in path.read_text()
        with pytest.raises(ValueError, match="failed stream"):
            nous.verify_meter([{"calls": 1}], path)
        path.unlink()

    # Duplicate fields invalidate the event, not its independently readable fields.
    for payload, cost in [
        (b'{"usage":{"cost":0.01,"prompt_tokens":50},"choices":[{"index":0,"index":0}]}', 0.01),
        (b'{"usage":{"cost":0.01,"cost":0.02,"cost":0.03,"prompt_tokens":50}}', None),
    ]:
        with pytest.raises(ValueError, match="duplicate"):
            client._read([b"data: " + payload], time.monotonic(), "a" * 64)
        record = json.loads(path.read_text())
        assert record["stream_failed"] and record["prompt"] == 50 and record["cost"] == cost
        path.unlink()

    # Clean EOF after stop and usage was already supported without a DONE sentinel.
    assert client._read(interrupted([]), time.monotonic(), "a" * 64)["text"] == "private"


def test_stream_never_joins_distinct_choices_into_one_action(tmp_path, monkeypatch):
    import json
    import time
    import pytest
    from evolution.continuation import nous

    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    model = nous.MODELS[0]
    path = tmp_path / "attempts.jsonl"
    client = nous.Nous(model, 1536, path)
    client.action_position = 0

    def chunk(*choices):
        return b"data: " + json.dumps(dict(model=model, choices=choices)).encode()

    first = dict(index=0, delta={"content": "ACTION: "})
    last = dict(index=0, delta={"content": "inspect"}, finish_reason="stop")
    trailer = b'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":3,"cost":0.01}}'
    for bad in [chunk(first, last), chunk(dict(last, index=False)), chunk(dict(last, index=0.0))]:
        with pytest.raises(ValueError, match="choice"):
            client._read([bad, trailer], time.monotonic(), "a" * 64)
        receipt = json.loads(path.read_text())
        assert receipt["stream_failed"] and receipt["cost"] == 0.01
        assert "action_link" not in receipt and client.action_position == 0
        path.unlink()

    result = client._read([chunk(first), chunk(last), trailer], time.monotonic(), "a" * 64)
    assert result["text"] == "ACTION: inspect" and client.action_position == 1


def test_nous_replay_reconciles_receipts_with_each_episode(tmp_path):
    import json
    import pytest
    from evolution.continuation import nous

    path = tmp_path / "run.receipts.jsonl"
    model = nous.MODELS[0]
    receipt = dict(provider="nous", models=[model], prompt=50, output=9, finish=["stop"],
                   cost=0.001, cache={"cached_tokens": 20, "cache_write_tokens": 10}, num_predict=1536)
    row = dict(model=model, calls=1, actions=["inspect"], prompt_tokens=50, output_tokens=9,
               prompt_tokens_reported_calls=1, num_predict=1536)
    path.write_text(json.dumps(receipt))
    assert nous.verify_meter([row], path)["cost"] == 0.001
    for change in [dict(prompt=51), dict(output=8), dict(finish=["length"]), dict(num_predict=32),
                   dict(num_predict=1536.0),
                   dict(provider="local"), dict(models=["other"]), dict(cache={"cache_write_tokens": 51})]:
        path.write_text(json.dumps(dict(receipt, **change)))
        with pytest.raises(ValueError):
            nous.verify_meter([row], path)
    path.write_text('{"provider":"other",' + json.dumps(receipt)[1:])
    with pytest.raises(ValueError, match="duplicate"):
        nous.verify_meter([row], path)

def test_bound_receipts_reject_reordering_even_with_identical_totals(tmp_path):
    import hashlib
    import json
    import pytest
    from evolution.continuation import nous

    model = nous.MODELS[0]
    path = tmp_path / "run.receipts.jsonl"
    receipts = [dict(provider="nous", models=[model], prompt=10, output=1, cost=0.01,
                     cache={}, finish=["stop"], num_predict=1536, request_sha256=c * 64)
                for c in "ab"]
    digests = [hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() for r in receipts]
    row = dict(model=model, calls=2, actions=["inspect", "inspect"], prompt_tokens=20,
               output_tokens=2, prompt_tokens_reported_calls=2, num_predict=1536, receipt_sha256=digests)

    def check(items):
        path.write_text("\n".join(map(json.dumps, items)))
        return nous.verify_meter([row], path)

    with pytest.raises(ValueError):
        check(receipts[::-1])
    assert check(receipts)["bound"] is True
    with pytest.raises(ValueError):
        check([dict(receipts[0], cost=0), receipts[1]])
    del row["receipt_sha256"]
    with pytest.raises(ValueError):
        check(receipts)

def test_remote_cli_binds_wire_body_and_refuses_stripped_evidence(tmp_path, monkeypatch, capsys):
    import hashlib
    import json
    from evolution.continuation import nous

    sent = []
    model = nous.MODELS[1]

    class Fixture:
        status = 200

        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, body, headers):
            sent.append(hashlib.sha256(body.encode()).hexdigest())

        def getresponse(self):
            return self

        def __iter__(self):
            event = dict(model=model, choices=[dict(index=0, delta={"content": "ACTION: inspect"},
                                                   finish_reason="stop")],
                         usage=dict(prompt_tokens=50, completion_tokens=1, cost=0.01))
            yield b"data: " + json.dumps(event).encode()
            yield b"data: [DONE]"

        def close(self):
            pass

    monkeypatch.setattr(nous.http.client, "HTTPSConnection", Fixture)
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    out = tmp_path / "trial.jsonl"
    assert main(["run", "--provider", "nous", "--model", model, "--family", "vault",
                 "--policies", "full", "--max-calls", "4", "--out", str(out)]) == 0
    path = out.with_suffix(".receipts.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["request_sha256"] for r in records] == sent and len(set(sent)) == 4
    assert main(["report", str(out)]) == 0
    row = json.loads(out.read_text())
    altered = {**row, "actions": ["audit", *row["actions"][1:]]}
    out.write_text(json.dumps(altered))
    assert main(["report", str(out)]) == 2
    assert "action witness mismatch" in capsys.readouterr().err
    assert all(r["strict_action"] for r in records)
    del row["receipt_sha256"]
    out.write_text(json.dumps(row))
    for r in records:
        del r["request_sha256"]
    path.write_text("\n".join(map(json.dumps, records)))
    assert main(["report", str(out)]) == 2
    plan = out.with_suffix(".plan.json")
    data = json.loads(plan.read_text())
    del data["receipt_binding"]
    plan.write_text(json.dumps(data))
    assert main(["report", str(out)]) == 2  # partial downgrade is not a legacy run
    del data["action_protocol"]
    for r in records:
        del r["strict_action"], r["action_link"], r["output_sha256"]
    path.write_text("\n".join(map(json.dumps, records)))
    plan.write_text(json.dumps(data))
    assert main(["report", str(out)]) == 0
    output = capsys.readouterr()
    assert "unbound" in output.err and "Strict ACTION calls: unknown" in output.out
