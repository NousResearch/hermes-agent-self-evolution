import json

from evolution.verification.cli import main
from evolution.verification.evidence_stop import probe_receipt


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


def test_budget_cut_charges_pending_request_but_not_its_results(tmp_path, capsys):
    path = tmp_path / "panel.json"
    attempts = {"a": [turn("1", "batch", True, 3), turn("2", "verified")],
                "b": [turn("3", "batch", False, 1), turn("4", "batch", True, 2), turn("5", "verified")],
                "c": [turn("6", "pending")]}
    path.write_text(json.dumps(dict(model="m", provider="p", attempts=attempts, request_cap=2)))
    assert main(["evidence-stop", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    cut = result["at_cap"]
    assert result["verified"] == 2 and result["calls"] == 6
    for bad in (True, 0, -1, 1.5, "2"):
        path.write_text(json.dumps(dict(model="m", provider="p", attempts=attempts, request_cap=bad)))
        assert main(["evidence-stop", str(path)]) == 2
    assert cut["verified"] == cut["with_evidence"] == 1 and cut["calls"] == 4
    assert cut["requests"] == 5 and cut["cost"] == 0.05 and cut["cache_writes"] == 100
    assert cut["terminal"] == {"pending": 2, "verified": 1}
    assert result["beyond_cap"] == {"continued": 1, "verified": 1, "unobserved": 1,
                                    "requests": 1, "cost": 0.01}


def test_frontier_compares_uniform_caps_without_trading_away_cases(tmp_path, capsys):
    path = tmp_path / "paired.json"
    def run(prefix, price):
        return [turn(prefix + "1", "batch", True, 1), dict(turn(prefix + "2", "verified"), cost=price)]

    left = {"a": run("a", 0.01), "b": [turn("b", "pending")]}
    right = {"a": [turn("c", "pending")], "b": run("d", 0.01)}
    panel = dict(model="m", provider="p", control=left, candidate=right)
    path.write_text(json.dumps(panel))
    assert main(["budget-frontier", str(path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["points"][-1] == dict(control_cap=2, candidate_cap=2, control_cost=0.03,
                                       candidate_cost=0.03, control_verified=1, candidate_verified=1,
                                       gained=1, lost=1)
    right["a"] = run("c", 0.01)
    path.write_text(json.dumps(panel))
    assert main(["budget-frontier", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["points"][-1]["candidate_cap"] == 1


def test_frontier_shared_opening_and_decimal_boundary(tmp_path, capsys):
    path = tmp_path / "runs.json"
    start = dict(turn("s", "batch", True, 1), cost=0.1)
    control = {"a": [start, dict(turn("x", "verified"), cost=0.2)]}
    candidate = {"a": [start, dict(turn("y", "batch", False, 1), cost=0.1),
                       dict(turn("z", "verified"), cost=0.1)]}
    panel = dict(model="m", provider="p", control=control, candidate=candidate)
    path.write_text(json.dumps(panel))
    assert main(["budget-frontier", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["points"][-1]["candidate_cap"] == 3
    candidate["a"][0] = dict(start, cost=0.2)
    path.write_text(json.dumps(panel))
    assert main(["budget-frontier", str(path)]) == 2


def test_invalid_timelines_do_not_earn_credit(tmp_path):
    path = tmp_path / "runs.json"
    batch = turn("1", "batch", True, 1)
    done = turn("2", "verified")
    for rows in ([done], [batch], [batch, batch, done], [batch, dict(done, calls=1)],
                 [batch, dict(done, evidence=True)], [batch, dict(done, provider="other")],
                 [batch, dict(done, prompt=30)], [dict(batch, evidence=1), done],
                 [batch, dict(done, cache={"cached_tokens": 0})],
                 [batch, dict(done, cache={"cache_write_tokens": 0})],
                 [batch, dict(done, models=["other"])], []):
        path.write_text(json.dumps(dict(model="m", provider="p", attempts={"a": rows})))
        assert main(["evidence-stop", str(path)]) == 2

def test_frontier_preserves_final_checks_per_case_not_call_counts(tmp_path, capsys):
    path = tmp_path / "checks.json"

    def run(prefix, checks, calls):
        return [dict(turn(prefix + "1", "batch", True, calls), checks=checks, state="a" * 64),
                dict(turn(prefix + "2", "verified"), state="a" * 64)]

    def compare():
        path.write_text(json.dumps(panel))
        return main(["budget-frontier", str(path)])

    left = {"x": run("a", ["normalize", "banner"], 2), "y": run("b", [], 1)}
    right = {"x": run("c", ["banner", "normalize"], 1), "y": run("d", [], 1)}
    panel = dict(model="m", provider="p", control=left, candidate=right)
    assert compare() == 0
    capsys.readouterr()
    right["x"][0].update(checks=["normalize"], cost=0.001)
    right["y"][0]["checks"] = ["banner"]
    assert compare() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["points"][-1]["lost"] == 0
    assert result["points"][-1]["lost_checks"] == 1
    assert result["points"][0]["lost_checks"] == 0
    right["x"][-1]["state"] = "b" * 64
    assert compare() == 1
    assert json.loads(capsys.readouterr().out)["points"][-1]["lost_checks"] == 2


def test_frontier_rejects_partial_or_ambiguous_check_records(tmp_path):
    path = tmp_path / "bad.json"
    rows = [dict(turn("a", "batch", True, 1), state="a" * 64, checks=["run"]),
            dict(turn("b", "verified"), state="a" * 64)]
    for change in ({"checks": None}, {"checks": "run"}, {"checks": ["run", "run"]},
                   {"checks": [" "]}, {"state": ""}, {"state": True}):
        other = [dict(rows[0], id="c", **change), dict(rows[1], id="d")]
        path.write_text(json.dumps(dict(model="m", provider="p", control={"x": rows}, candidate={"x": other})))
        assert main(["budget-frontier", str(path)]) == 2


def test_frontier_matches_bound_probes_not_labels(tmp_path, capsys):
    path = tmp_path / "panel.json"

    def run(prefix, state):
        batch = dict(turn(prefix, "batch", True, 1), state=state, probes=[])
        for fixture in ("a", "b"):
            batch["probes"].append(probe_receipt(request=prefix, state=state, check="replay",
                                                 contract=b"order", fixture=fixture.encode(), passed=True))
        return [batch, dict(turn(prefix + "2", "verified"), state=state)]

    left, right = run("l", "d" * 64), run("r", "e" * 64)

    def compare():
        path.write_text(json.dumps(dict(model="m", provider="p", control={"x": left}, candidate={"x": right})))
        code = main(["budget-frontier", str(path)])
        return code, capsys.readouterr().out

    assert compare()[0] == 0
    probe = right[0]["probes"][1]
    for change in ({"fixture": "f" * 64}, {"contract": "f" * 64}, {"passed": False}):
        right[0]["probes"][1] = dict(probe, **change)
        code, out = compare()
        assert code == 1
        assert json.loads(out)["points"][-1]["lost_checks"] == 1
    right[0]["probes"][1] = dict(probe, passed=False)
    right[0]["probes"].append(probe)
    assert compare()[0] == 1
    right[0]["probes"] = [probe, probe]
    assert compare()[0] == 1
    for change in ({"request": "l"}, {"state": "d" * 64}, {"passed": 1}, {"contract": ""}, {"fixture": None}):
        right[0]["probes"] = [dict(probe, **change)]
        assert compare()[0] == 2
    right[0].pop("probes")
    right[0]["checks"] = []
    assert compare()[0] == 2
