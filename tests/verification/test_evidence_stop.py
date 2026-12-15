import json

from evolution.verification.cli import main


def turn(key, kind, evidence=False, calls=0):
    return dict(id=key, models=["m"], provider="p", prompt=50, output=10, cost=0.01,
                cache=dict(cached_tokens=15, cache_write_tokens=20),
                kind=kind, evidence=evidence, calls=calls)


def test_stopping_counts_only_subsequent_batches_and_keeps_failures(tmp_path, capsys):
    path = tmp_path / "runs.json"
    runs = {"a": [turn("1", "batch", True, 3), turn("2", "batch", False, 2), turn("3", "verified")],
            "b": [turn("4", "batch", True, 1), turn("5", "empty")],
            "c": [turn("6", "pending")]}
    path.write_text(json.dumps(dict(model="m", provider="p", attempts=runs)))
    assert main(["evidence-stop", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] == 1 and result["cost_per_verified"] == 0.06
    assert result["with_evidence"] == 2 and result["post_evidence_calls"] == 2
    assert result["calls"] == 6 and result["post_evidence_batches"] == 1
    assert result["terminal"] == {"verified": 1, "empty": 1, "pending": 1}
    assert result["cache_writes"] == 120 and result["cached"] == 90


def test_invalid_timelines_do_not_earn_credit(tmp_path):
    path = tmp_path / "runs.json"
    batch = turn("1", "batch", True, 1)
    done = turn("2", "verified")
    for rows in ([done], [batch], [batch, batch, done], [batch, dict(done, calls=1)],
                 [batch, dict(done, evidence=True)], [batch, dict(done, provider="other")],
                 [batch, dict(done, prompt=30)], [dict(batch, evidence=1), done],
                 [batch, dict(done, models=["other"])], []):
        path.write_text(json.dumps(dict(model="m", provider="p", attempts={"a": rows})))
        assert main(["evidence-stop", str(path)]) == 2
