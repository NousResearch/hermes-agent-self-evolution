"""Model selection is explicit even for local diagnostic scripts."""
import pytest


def test_no_implicit_or_retired_probe_model(monkeypatch, tmp_path):
    from evolution.continuation.runner import OllamaLocal
    from evolution.continuation.__main__ import main
    with pytest.raises(ValueError, match="allowlist"):
        OllamaLocal("qwen2.5:3b-instruct")
    with pytest.raises(SystemExit) as exc:
        main(["run", "--max-calls", "1", "--out", str(tmp_path / "trace")])
    assert exc.value.code == 2
    from evolution.core.local_probe import local_probe_model
    for bad in ["", "qwen2.5:3b-instruct", "unknown", "qwen4:35b-cloud"]:
        monkeypatch.setenv("EVOLUTION_LOCAL_MODEL", bad)
        with pytest.raises(ValueError, match="EVOLUTION_LOCAL_MODEL"):
            local_probe_model()
    monkeypatch.setenv("EVOLUTION_LOCAL_MODEL", "qwen4:35b")
    assert local_probe_model() == "qwen4:35b"


def test_diagnostics_refuse_unverified_or_partial_decisions(monkeypatch):
    import http.client
    import json
    from unittest.mock import Mock

    from evolution.routing.shortlist import _complete
    from tests.skills import calibrate_choices, check_file_contract, check_proxy

    model = "qwen4:35b"
    monkeypatch.setenv("EVOLUTION_LOCAL_MODEL", model)
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *a, **kw: conn)
    response = conn.getresponse.return_value
    response.status = 200
    good = dict(model=model, done=True, done_reason="stop", message={"content": "42"},
                eval_count=2, prompt_eval_count=10, prompt_eval_duration=20)
    for ask in (lambda: _complete("task", {}),
                lambda: calibrate_choices.ask("rule", "task", 0),
                lambda: check_file_contract.ask("rule", "task", False)[0],
                lambda: check_proxy.ask("rule", "task")):
        response.read.return_value = json.dumps(good).encode()
        assert ask() == "42"
        for bad in (dict(model="other"), dict(done=1), dict(done_reason="length"),
                    dict(message={"content": " "}), dict(message={"content": 42})):
            response.read.return_value = json.dumps({**good, **bad}).encode()
            with pytest.raises(ValueError):
                ask()
        response.status = 307
        with pytest.raises(RuntimeError, match="307"):
            ask()
        response.status = 200
        assert conn.close.call_count == conn.request.call_count
