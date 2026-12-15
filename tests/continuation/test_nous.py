from evolution.continuation.__main__ import main


def test_remote_grid_checks_budget_and_key_before_writing(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("NOUS_API_KEY", raising=False)
    args = ["run", "--provider", "nous", "--model", "openai/gpt-6.3-astra",
            "--family", "vault", "--policies", "full", "--out", str(tmp_path / "a.jsonl")]
    assert main(args + ["--max-calls", "1"]) == 5
    assert main(args + ["--max-calls", "4"]) == 2
    assert "NOUS_API_KEY" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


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
                   dict(provider="local"), dict(models=["other"]), dict(cache={"cache_write_tokens": 51})]:
        path.write_text(json.dumps(dict(receipt, **change)))
        with pytest.raises(ValueError):
            nous.verify_meter([row], path)
