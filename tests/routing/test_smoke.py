import hashlib
import json

import pytest

from evolution.continuation import nous
from evolution.routing import RoutingDataset, SkillCatalog, smoke
from evolution.routing.cli import DEFAULT_DATASET

MODEL = nous.MODELS[0]
REQUEST = "pos-apple-notes-test"


def _skills(tmp_path, monkeypatch):
    root = tmp_path / "skills"
    for name in ("apple-notes", "maps"):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name} things\n---\nbody\n")
    test = RoutingDataset.load(DEFAULT_DATASET).split("test").digest()
    monkeypatch.setattr(smoke, "PINS", (SkillCatalog.from_skills_dir(root).digest(), test))
    return root


def _wire(monkeypatch, sent, *, status=200, model=MODEL, usage=True, finish="stop", text="apple-notes"):
    class Fixture:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, body, headers):
            sent.append(body)

        def getresponse(self):
            self.status = status
            return self

        def __iter__(self):
            event = dict(model=model, choices=[dict(index=0, delta={"content": text}, finish_reason=finish)])
            if usage:
                event["usage"] = dict(prompt_tokens=300, completion_tokens=3, cost=0.002)
            yield b"data: " + json.dumps(event).encode()
            yield b"data: [DONE]"

        def close(self):
            pass

    monkeypatch.setattr(nous.http.client, "HTTPSConnection", Fixture)
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")


def _args(skills, out, **change):
    flags = {"--role": "selector", "--provider": "nous", "--model": MODEL, "--max-tokens": "64",
             "--max-requests": "1", "--request-id": REQUEST, "--out": str(out), **change}
    return ["run", str(skills)] + [x for k, v in flags.items() if v is not None for x in (k, v)]


def test_smoke_sends_one_planned_request_and_binds_its_receipt(tmp_path, monkeypatch):
    skills, sent = _skills(tmp_path, monkeypatch), []
    _wire(monkeypatch, sent)
    out = tmp_path / "smoke.json"
    assert smoke.main(_args(skills, out)) == 0
    plan = json.loads(out.with_suffix(".plan.json").read_text())
    (receipt,) = map(json.loads, out.with_suffix(".receipts.jsonl").read_text().splitlines())
    row = json.loads(out.read_text())
    assert len(sent) == 1 and hashlib.sha256(sent[0].encode()).hexdigest() == plan["expected_request_sha256"]
    assert receipt["request_sha256"] == row["request_sha256"] == plan["expected_request_sha256"]
    body = json.loads(sent[0])
    assert (body["model"], body["max_tokens"]) == (MODEL, 64) and body["messages"][0]["content"].endswith("Skill:")
    assert row["decision"] == "apple-notes" and smoke.main(["verify", str(skills), str(out)]) == 0


@pytest.mark.parametrize("change", [
    {"--role": None}, {"--role": "judge"}, {"--provider": None}, {"--provider": "ollama"},
    {"--model": None}, {"--model": "qwen4:35b"}, {"--max-tokens": None}, {"--max-tokens": "0"},
    {"--max-tokens": "5000"}, {"--max-requests": None}, {"--max-requests": "2"}, {"--max-requests": "120"},
    {"--request-id": None}, {"--request-id": "pos-apple-notes-dev"}, {"--out": None},
])
def test_smoke_refuses_incomplete_or_unsupported_routes_before_files(tmp_path, monkeypatch, change):
    skills, sent = _skills(tmp_path, monkeypatch), []
    _wire(monkeypatch, sent)
    with pytest.raises(SystemExit) as exc:
        smoke.main(_args(skills, tmp_path / "out" / "s.json", **change))
    assert exc.value.code == 2 and sent == [] and not (tmp_path / "out").exists()


def test_smoke_refuses_missing_key_unpinned_catalog_and_reused_output(tmp_path, monkeypatch):
    skills, sent = _skills(tmp_path, monkeypatch), []
    _wire(monkeypatch, sent)
    out = tmp_path / "s.json"
    with pytest.raises(SystemExit) as exc:
        smoke.main(_args(skills, tmp_path / "missing" / "out.json"))
    assert exc.value.code == 2 and not sent
    monkeypatch.delenv("NOUS_API_KEY")
    with pytest.raises(SystemExit):
        smoke.main(_args(skills, out))
    monkeypatch.setenv("NOUS_API_KEY", "offline-fixture")
    monkeypatch.setattr(smoke, "PINS", ("0" * 16, smoke.PINS[1]))
    with pytest.raises(SystemExit):
        smoke.main(_args(skills, out))
    assert sent == [] and not list(tmp_path.glob("s.*"))


@pytest.mark.parametrize("wire,receipt", [
    (dict(status=503), False), (dict(status=401), False), (dict(model="other/model"), True),
    (dict(text=chr(0xD800)), True), (dict(usage=False), False), (dict(finish="length"), True), (dict(text=""), True),
])
def test_smoke_fails_closed_without_retry(tmp_path, monkeypatch, wire, receipt):
    skills, sent = _skills(tmp_path, monkeypatch), []
    _wire(monkeypatch, sent, **wire)
    out = tmp_path / "s.json"
    assert smoke.main(_args(skills, out)) == 3
    assert len(sent) == 1 and not out.exists()
    saved = out.with_suffix(".receipts.jsonl").read_text()
    assert bool(saved) is receipt
    if wire.get("text") == chr(0xD800):
        record = json.loads(saved)
        assert record["stream_failed"] and record["cost"] == 0.002 and "output_sha256" not in record


def test_verify_rejects_tampered_or_unbound_evidence(tmp_path, monkeypatch):
    skills, sent = _skills(tmp_path, monkeypatch), []
    _wire(monkeypatch, sent)
    out = tmp_path / "s.json"
    assert smoke.main(_args(skills, out)) == 0
    paths = {"row": out, "plan": out.with_suffix(".plan.json"), "receipt": out.with_suffix(".receipts.jsonl")}
    saved = {k: p.read_text() for k, p in paths.items()}
    def change(key, value):
        return lambda text: json.dumps({**json.loads(text), key: value})

    edits = [("row", change("seconds", -1)), ("row", change("output_tokens", 3.0)),
             ("row", lambda t: json.dumps({**json.loads(t), "output": "NONE", "decision": "NONE"})),
             ("plan", lambda t: '{"provider":"other",' + t[1:]),
             ("plan", change("catalog", "unrelated")), ("plan", change("dataset", "unrelated")),
             ("plan", change("max_requests", True)), ("row", change("finish", "length")),
             ("row", change("decision", "unrelated")), ("row", change("output", "")),
             ("receipt", lambda t: t.replace('"cost": 0.002', '"cost": 0.001')),
             ("receipt", lambda t: t.replace(MODEL, "other/model")),
             ("receipt", lambda t: t.replace(json.loads(t)["request_sha256"], "a" * 64)),
             ("receipt", lambda t: ""), ("receipt", lambda t: t + "\n" + t),
             ("row", lambda t: t.replace(REQUEST, "pos-maps-test")),
             ("row", lambda t: t.replace(json.loads(t)["prompt_sha256"], "b" * 64)),
             ("plan", lambda t: t.replace('"max_tokens": 64', '"max_tokens": 65'))]
    for name, edit in edits:
        paths[name].write_text(edit(saved[name]))
        assert smoke.main(["verify", str(skills), str(out)]) == 2, name
        paths[name].write_text(saved[name])
    assert smoke.main(["verify", str(skills), str(out)]) == 0
