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

    panel["control"] = {"a": arm("1", "base")}
    panel["candidate"] = {"a": arm("2", "trial")}
    for trial, code in [("8e308", 0), ("8.00000000000000000000000000001e308", 1)]:
        path.write_text(json.dumps(panel).replace('"base"', '1e309').replace('"trial"', trial))
        assert main(["futility", str(path)]) == code
        assert json.loads(capsys.readouterr().out)["decision"] == ("met" if code == 0 else "stop_cost")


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

    for change in [dict(prompt="bad"), dict(cache={"cached_tokens": "bad"})]:
        row["receipts"][0] = dict(arm("2", 1)["receipts"][0], **change)
        path.write_text(json.dumps(panel).replace('"bad"', '1e1000000'))
        assert main(["futility", str(path)]) == 2


def test_all_routes_require_every_pass_and_validate_even_after_stop(tmp_path, capsys):
    a, b = tmp_path / "plan", tmp_path / "observed"
    import hashlib
    a.write_text(json.dumps(dict(models=["m", "n"], provider="nous", tasks=["x", "y"], min_saving_pct=20)))
    pin = hashlib.sha256(a.read_bytes()).hexdigest()
    left = dict(control={"x": arm("1", 10)}, candidate={"x": arm("2", 8, False)})
    right = dict(control={}, candidate={})
    data = dict(m=left, n=right)

    def run():
        b.write_text(json.dumps(dict(commitment=pin, observed=data)))
        return main(["all-routes", str(a), str(b), "--sha256", pin])

    assert run() == 1
    assert json.loads(capsys.readouterr().out)["routes"] == {"m": "stop_regression", "n": "unrun"}
    left["candidate"]["x"]["verified"] = True
    assert run() == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "continue"
    left["control"]["y"] = arm("3", 10)
    left["candidate"]["y"] = arm("4", 9)
    assert run() == 1
    assert json.loads(capsys.readouterr().out)["routes"]["m"] == "stop_cost"
    right["control"]["x"] = arm("5", 1)
    assert run() == 2  # wrong model, even after a decisive stop
    for key, group in left.items():
        for task, row in group.items():
            receipt = row["receipts"][0]
            right[key][task] = dict(verified=True, receipts=[dict(receipt, models=["n"])])
    assert run() == 2  # cross-model receipt reuse
    for group in right.values():
        for row in group.values():
            row["receipts"][0]["id"] += "n"
    for route in data.values():
        route["candidate"]["y"]["receipts"][0]["cost"] = 8
    assert run() == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "met"
    del data["n"]
    assert run() == 2
    a.write_text("{}")
    assert run() == 2
