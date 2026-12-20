import json

from evolution.verification.cli import main


def test_workload_mix_does_not_report_a_nonzero_saving_as_zero(tmp_path, capsys):
    def arm(key, cost):
        return dict(verified=True, receipts=[dict(id=key, provider="p", models=["m"],
                                                  prompt=10, output=2, cost=cost)])

    rows = [dict(id=k, family=k, stratum="all", control=arm("c" + k, "price"),
                 variant=arm(k, 1)) for k in ("a", "b")]
    path = tmp_path / "panel.json"
    panel = json.dumps(dict(model="m", provider="p", weights={"all": 1}, pairs=rows))
    for price, expected in [("1.00000000000000001", 0), ("1." + "0" * 399 + "1", 2)]:
        path.write_text(panel.replace('"price"', price))
        status = main(["workload-mix", str(path)])
        report = capsys.readouterr()
        if expected == 0:
            assert status == 0 and json.loads(report.out)["weighted_saving"] == 1e-17
        else:
            assert status == 2 and not report.out and "underflow" in report.err


def test_mix_and_family_reversal(tmp_path, capsys):
    import itertools
    ids = itertools.count()

    def arm(cost):
        return dict(verified=True, receipts=[dict(id=str(next(ids)), models=["m"], provider="p", cost=cost, prompt=9, output=4)])

    rows = [dict(id=str(i), family=str(i), stratum="seen" if i < 2 else "hidden",
                 control=arm(10), variant=arm(cost)) for i, cost in enumerate([2, 9, 12, 12])]
    panel = dict(model="m", provider="p", pairs=rows, weights={"seen": 1, "hidden": 9})
    path = tmp_path / "panel.json"

    def run(status):
        path.write_text(json.dumps(panel))
        assert main(["workload-mix", str(path)]) == status
        result = capsys.readouterr()
        return json.loads(result.out) if status != 2 else result.err

    result = run(1)
    assert result["observed_saving"] == 1.25 and result["weighted_saving"] == -1.35
    panel["weights"]["seen"] = 9
    assert run(1)["unstable_families"] == ["0"]
    rows[1]["variant"] = arm(2)
    assert run(0)["hold"] is False
    rows[1]["family"] = "0"
    assert run(1)["unsupported_families"] == ["0"]
    rows[1]["family"] = "1"
    rows[2]["variant"]["verified"] = False
    assert run(1)["lost"] == ["2"]
    rows[0]["control"]["receipts"][0]["provider"] = "other"
    assert "provider" in run(2)
    rows[0]["control"] = rows[1]["control"]
    assert "receipt" in run(2)

def test_effect_floor_survives_each_family_removal(tmp_path, capsys):
    def arm(key, amount):
        return dict(verified=True, receipts=[dict(id=key, provider="p", models=["m"],
                                                  prompt=10, output=2, cost=amount)])

    pairs = [dict(id=k, family=k, stratum="all", control=arm("c"+k, 10), variant=arm(k, amount))
             for k, amount in [("a", 1), ("b", 9), ("c", 9)]]
    panel = dict(model="m", provider="p", weights={"all": 1}, pairs=pairs)
    path = tmp_path / "panel.json"

    def run(code):
        path.write_text(json.dumps(panel).replace('"over"', '8.000000000000000000001'))
        assert main(["workload-mix", str(path)]) == code
        result = capsys.readouterr()
        return json.loads(result.out) if code != 2 else None

    assert not run(0)["hold"]
    panel["min_saving_pct"] = 20
    assert run(1)["unstable_families"] == ["a"]
    for pair in pairs:
        pair["variant"] = arm(pair["id"], 8)
    assert not run(0)["hold"]
    pairs[0]["variant"] = arm("a", "over")
    assert run(1)["unstable_families"] == ["b", "c"]
    for bad in (True, -1, 101, 2.5):
        panel["min_saving_pct"] = bad
        run(2)


def test_requested_matched_decisions_hold_drift_without_dropping_pairs(tmp_path, capsys):
    def arm(key, cost):
        return dict(verified=True, receipts=[dict(id=key, models=["m"], provider="p", cost=cost,
                                                prompt=9, output=4, exposed=1, decision_sha256="a" * 64)])

    pairs: list[dict] = [dict(id=str(i), family=str(i), stratum="all", control=arm(f"c{i}", 5),
                  variant=arm(f"v{i}", 2)) for i in range(2)]
    panel = dict(model="m", provider="p", weights={"all": 1}, pairs=pairs, require_matched_decisions=True)
    path = tmp_path / "panel.json"

    def run(code):
        path.write_text(json.dumps(panel), encoding="utf-8")
        assert main(["workload-mix", str(path)]) == code
        return capsys.readouterr().out

    assert not json.loads(run(0))["decision_drift"]
    receipt = pairs[0]["variant"]["receipts"][0]
    receipt["decision_sha256"] = "b" * 64
    result = json.loads(run(1))
    assert result["decision_drift"] == ["0"] and result["post_exposure"]["observed_saving"] == 3
    receipt["decision_sha256"] = "invalid"
    run(2)
    del receipt["decision_sha256"]
    run(2)
    receipt["decision_sha256"] = "a" * 64
    receipt["exposed"] = 0
    assert json.loads(run(1))["unmatched_exposure"] == ["0"]
    del receipt["exposed"]
    run(2)


def test_cache_balance_at_first_exposure(tmp_path, capsys):
    def arm(key, cost):
        row = dict(models=["m"], provider="p", prompt=100, output=2)
        return dict(verified=True, receipts=[
            dict(row, id=key + "pre", cost=1, exposed=0),
            dict(row, id=key, cost=cost, exposed=1, decision_sha256="a" * 64,
                 cache=dict(cached_tokens=70, cache_write_tokens=20)),
            dict(row, id=key + "retry", cost=1, exposed=0),
        ])

    pairs: list[dict] = [dict(id=str(i), family=str(i), stratum="all", control=arm(f"c{i}", 5),
                  variant=arm(f"v{i}", 2)) for i in range(2)]
    panel = dict(model="m", provider="p", pairs=pairs, weights={"all": 1},
                 require_matched_decisions=True, max_cache_delta_tokens=2)
    path = tmp_path / "panel.json"

    def run(status):
        path.write_text(json.dumps(panel), encoding="utf-8")
        assert main(["workload-mix", str(path)]) == status
        result = capsys.readouterr()
        return json.loads(result.out) if status != 2 else result.err

    cache = pairs[0]["variant"]["receipts"][1]["cache"]
    cache.update(cached_tokens=72, cache_write_tokens=18)
    assert run(0)["cache_drift"] == []
    cache["cached_tokens"] = 73
    result = run(1)
    assert result["cache_drift"] == ["0"] and result["post_exposure"]["observed_saving"] == 3
    cache.update(cached_tokens=70, cache_write_tokens=17)
    assert run(1)["cache_drift"] == ["0"]
    del cache["cache_write_tokens"]
    assert "cache_write_tokens" in run(2)
    panel["max_cache_delta_tokens"] = False
    assert "max_cache_delta_tokens" in run(2)
    del panel["max_cache_delta_tokens"]
    assert "cache_drift" not in run(0)


def test_savings_before_exposure_do_not_rescue_a_regression():
    import itertools
    import pytest
    from evolution.verification.workload_mix import screen

    ids = itertools.count()

    def arm(*costs):
        return dict(verified=True, receipts=[
            dict(id=str(next(ids)), models=["m"], provider="p", cost=cost,
                 prompt=9, output=4, exposed=int(i == 1)) for i, cost in enumerate(costs)])

    rows = [dict(id=str(i), family=str(i), stratum="all",
                 control=arm(10, 5), variant=arm(1, 3, 3)) for i in range(2)]

    def run():
        return screen(model="m", provider="p", pairs=rows, weights={"all": 1})

    result = run()
    assert result["observed_saving"] == 8 and result["hold"]
    assert result["post_exposure"]["weighted_saving"] == -1
    rows[0]["variant"] = arm(1, 2)
    assert run()["post_exposure"]["unstable_families"] == ["0"] and run()["hold"]
    rows[1]["variant"] = arm(1, 2)
    assert not run()["hold"]
    result = screen(model="m", provider="p", pairs=rows, weights={"all": 1}, min_saving_pct=70)
    assert result["weighted_saving"] == 12 and result["post_exposure"]["hold"] and result["hold"]
    receipt = rows[1]["variant"]["receipts"][1]
    receipt["exposed"] = 0
    assert run()["unmatched_exposure"] == ["1"] and run()["hold"]
    for invalid in (-1, "1", True, None):
        receipt["exposed"] = invalid
        with pytest.raises(ValueError, match="exposed"):
            run()
    del receipt["exposed"]
    with pytest.raises(ValueError, match="exposed"):
        run()
