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
