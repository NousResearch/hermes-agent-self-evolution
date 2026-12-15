import json

from evolution.verification.cli import main


def arm(key, spend, ok=True):
    return {"verified": ok, "receipts": [dict(id=key, provider="nous", models=["m"],
                                            prompt=20, output=1, cost=spend)]}


def test_still_recoverable_is_not_a_pass(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel: dict = {
        "model": "m", "provider": "nous", "min_saving_pct": 20,
        "control": {"a": arm("1", 0.1), "b": arm("2", 0.1)},
        "candidate": {"b": arm("3", 0.16)},
    }

    def check(code, decision):
        path.write_text(json.dumps(panel))
        assert main(["futility", str(path)]) == code
        assert json.loads(capsys.readouterr().out)["decision"] == decision

    check(0, "continue")  # a free last success still meets the boundary
    panel["candidate"]["a"] = arm("4", 0)
    check(0, "met")
    del panel["candidate"]["a"]
    panel["candidate"]["b"]["receipts"] += arm("5", 0.000001)["receipts"]
    check(1, "stop_cost")
    panel["candidate"]["b"] = arm("6", 0, False)
    check(1, "stop_regression")


def test_integrity_before_stop(tmp_path):
    path = tmp_path / "panel.json"
    row = arm("2", 1, False)
    panel = dict(model="m", provider="nous", min_saving_pct=20,
                 control={"a": arm("1", 1)}, candidate={"a": row})
    for change in [dict(id="1"), dict(provider="other"), dict(models=["other"]),
                   dict(cost=-1), dict(cost=True), dict(cache={"cached_tokens": 20, "cache_write_tokens": 1})]:
        row["receipts"][0] = dict(arm("2", 1)["receipts"][0], **change)
        path.write_text(json.dumps(panel))
        assert main(["futility", str(path)]) == 2
