import json

from evolution.verification.cli import main


def test_cannot_combine_two_different_hindsight_winners(tmp_path, capsys):
    def arm(key, cost, ns, verified=True):
        return dict(verified=verified, elapsed_ns=ns, receipts=[dict(
            id=key, provider="nous", models=["m"], prompt=40, output=7, cost=cost)])

    pairs = [dict(id="a", control=arm("1", 10, 10), variant=arm("2", 4, 13)),
             dict(id="b", control=arm("3", 10, 10), variant=arm("4", 13, 4))]
    panel = dict(provider="nous", model="m", min_saving_pct=20, pairs=pairs)
    path = tmp_path / "test.json"

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["selector-ceiling", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)

    result = run(1)
    assert result["cost_possible"] and result["time_possible"]
    assert result["decision"] == "impossible"
    pairs[1]["variant"] = arm("4", 12, 3)
    assert run(0)["decision"] == "possible"
    pairs[1]["variant"]["verified"] = False
    assert run(1)["decision"] == "impossible"
    pairs[1]["variant"]["receipts"][0]["id"] = "1"
    run(2)


    pairs[1]["variant"] = arm("4", 10, 10)
    pairs[1]["control"]["verified"] = False
    pairs[0]["variant"] = arm("2", 100, 100)
    assert run(0)["decision"] == "possible"  # unchanged spend, twice as many successes


def test_overflow_abstains(monkeypatch):
    from evolution.verification import selector_ceiling as gate

    assert gate._classify([[(0, 0), (-1, 4)], [(-1, -1), (2, -3)]]) == "possible"
    monkeypatch.setattr(gate, "_LIMIT", 1)
    assert gate._classify([[(0, 0), (-1, 4)], [(-1, -1), (2, -3)]]) == "unresolved"


def test_one_choice_per_visible_state_and_pay_on_fallback(tmp_path, capsys):
    def arm(key, price, ok=True):
        return dict(verified=ok, elapsed_ns=price, receipts=[dict(
            id=key, provider="nous", models=["m"], prompt=40, output=7, cost=price)])

    panel: dict = dict(provider="nous", model="m", min_saving_pct=20, pairs=[
        dict(id="a", control=arm("a", 10), variant=arm("b", 4)),
        dict(id="b", control=arm("c", 10), variant=arm("d", 1, False))])
    path = tmp_path / "panel.json"

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["selector-ceiling", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)

    assert run(0)["decision"] == "possible"
    panel["observations"] = {"a": "a" * 64, "b": "a" * 64}
    assert run(1)["decision"] == "impossible"
    panel["observations"]["b"] = "b" * 64
    panel["selector_cost"] = 1
    assert run(0)["observations"] == 2
    panel["selector_cost"] = 1.0001
    assert run(1)["decision"] == "impossible"
    panel["selector_cost"] = True
    run(2)
    del panel["selector_cost"], panel["observations"]["a"]
    run(2)
    panel["observations"] = None
    run(2)
