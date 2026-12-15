import json

from evolution.verification.cli import main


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
