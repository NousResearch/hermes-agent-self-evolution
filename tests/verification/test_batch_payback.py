import json

from evolution.verification.cli import main


def panel():
    rows = {str(i) * 64: dict(ns=100, verdict="a" * 64) for i in range(3)}
    return dict(control=rows, variant={k: dict(v, ns=70) for k, v in rows.items()},
                setup_ns=39, calibration_ns=0, audit_ns=0, target_bps=1000)


def test_charge_setup_and_remove_most_favorable_pair(tmp_path, capsys):
    path = tmp_path / "panel.json"
    data = panel()
    for cost, code in [(39, 0), (40, 1), (90, 1)]:
        data["setup_ns"] = cost
        path.write_text(json.dumps(data))
        assert main(["batch-payback", str(path)]) == code
        result = json.loads(capsys.readouterr().out)
        assert result["net_ns"] == 90 - cost
        assert result["target_uses"] == 1 + cost // 20
        assert result["hold"] is bool(code)


def test_mismatch_and_invalid_timings_are_not_savings(tmp_path, capsys):
    path = tmp_path / "panel.json"
    for change in [dict(ns=True), dict(ns=0), dict(ns=1.5), dict(verdict="b" * 64),
                   dict(verdict=""), dict(unexpected=True)]:
        data = panel()
        data["variant"]["0" * 64].update(change)
        path.write_text(json.dumps(data))
        assert main(["batch-payback", str(path)]) == 2
        assert not capsys.readouterr().out

def test_charge_fixed_cost_but_never_credit_ineligible_measurements(tmp_path, capsys):
    path = tmp_path / "panel.json"
    data = panel()
    data["eligible"] = list(data["control"])[:2]
    path.write_text(json.dumps(data))
    assert main(["batch-payback", str(path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["pairs"] == 2 and report["excluded"] == 1
    assert report["net_ns"] == 21 and report["meets_target"]
    for roster in [[], ["0" * 64] * 2, ["f" * 64], None]:
        data["eligible"] = roster
        path.write_text(json.dumps(data))
        assert main(["batch-payback", str(path)]) == 2
