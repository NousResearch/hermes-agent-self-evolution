import json

from evolution.verification.cli import main


def test_choice_support_is_control_only_and_all_attempts_still_count(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = {"routes": [["provider", "model"]], "min_families": 2,
             "cases": [["a", "x", "forced"], ["b", "y", "choice"],
                       ["c", "y", "choice"], ["d", "z", "choice"]], "pairs": []}
    yes = [True, True, True, True, 10]
    bypass = [True, False, True, True, 4]
    rows = [[key, "provider", "model", yes, bypass] for key in "abcd"]
    panel["pairs"] = rows

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["choice-transfer", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)["routes"][0]

    assert run(0)["control_families"] == 2
    rows[-1][3:] = [bypass, yes]
    result = run(1)
    assert result["control_families"] == 1 and result["candidate_only"] == 1
    assert result["choice_cost_nusd"] == [24, 18]
    assert result["forced_cost_nusd"] == [10, 4]
    rows[-1][3:] = [yes, [True, True, False, True, 6]]
    assert run(1)["lost"] == 1
    rows[-1][4] = [True, False, True, True, False]
    run(2)
    rows.pop()
    run(2)
    rows.append(rows[0])
    run(2)

def test_routes_cannot_borrow_support_or_offset_lost_bypasses(tmp_path, capsys):
    path = tmp_path / "roster.json"
    yes = [True, True, True, True, 5]
    bypass = [True, False, True, True, 3]
    failed = [True, False, True, False, 2]
    panel = dict(routes=[["a", "m"], ["b", "m"]], min_families=1,
                 cases=[[key, key, "choice"] for key in "xyz"], pairs=[
                     ["x", "a", "m", yes, yes], ["y", "a", "m", bypass, failed],
                     ["z", "a", "m", failed, yes],
                     *[[key, "b", "m", bypass, yes] for key in "xyz"],
                 ])
    path.write_text(json.dumps(panel))
    assert main(["choice-transfer", str(path)]) == 1
    a, b = json.loads(capsys.readouterr().out)["routes"]
    assert a["hold"] and a["lost"] == a["gained"] == 1
    assert b["hold"] and b["candidate_only"] == 3 and b["control_families"] == 0
