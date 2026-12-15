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
