import json

import pytest

from evolution.verification.cli import main


def case(i, choices, obs="a"):
    return dict(id=str(i), observation=obs * 64, accepts=choices)


def test_pairwise_overlap_is_not_joint_answerability(tmp_path, capsys):
    path = tmp_path / "panel.json"
    rows = [case(1, ["private", "b"]), case(2, ["b", "c"]), case(3, ["private", "c"]),
            case(4, ["d"], "b")]
    path.write_text(json.dumps(dict(cases=rows)))
    assert main(["decision-ceiling", str(path)]) == 1
    output = capsys.readouterr().out
    assert "private" not in output
    assert json.loads(output) == dict(decision="hold", cases=4, observations=2,
                                     conflict_groups=1, affected_cases=3, max_correct=3, min_errors=1)
    rows[1]["accepts"].append("private")
    path.write_text(json.dumps(dict(cases=rows)))
    assert main(["decision-ceiling", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["max_correct"] == 4


@pytest.mark.parametrize("rows", [[], [case(1, [])], [case(1, "ab")], [case(1, ["x", "x"])],
                                  [case(1, [" "])], [case(1, [True])], [case(1, ["x"], "z")],
                                  [case(1, ["a"]), case(1, ["b"])]])
def test_invalid_panel(tmp_path, rows):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(dict(cases=rows)))
    assert main(["decision-ceiling", str(path)]) == 2

def test_minimum_context_ties_and_residual_conflict(tmp_path, capsys):
    path = tmp_path / "panel.json"
    rows = [case(i, [str(i % 2)]) for i in range(4)]
    ctx = {str(i): dict(width=str(i % 2), alias=str(1 - i % 2), noise=str(i // 2))
           for i in range(4)}
    for residual in (0, 1):
        path.write_text(json.dumps(dict(cases=rows, context=ctx)))
        assert main(["decision-ceiling", str(path)]) == residual
        report = json.loads(capsys.readouterr().out)
        assert report["min_errors"] == residual
        assert report["base_min_errors"] == 2
        assert report["minimum_sets"] == [["alias"], ["width"]]
        rows.append(case(4, ["1"]))
        ctx["4"] = ctx["0"]


def test_joint_context_and_missing_evidence():
    from evolution.verification.decision_ceiling import screen

    rows = [case(i, [str(a ^ b)]) for i, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)])]
    ctx = {str(i): dict(a=str(i // 2), b=str(i % 2)) for i in range(4)}
    assert screen(cases=rows, context=ctx)["minimum_sets"] == [["a", "b"]]
    del ctx["1"]["b"]
    with pytest.raises(ValueError):
        screen(cases=rows, context=ctx)

def test_discover_shape_without_values_or_field_allowlist(tmp_path, capsys):
    path = tmp_path / "discover.json"
    cases = [case(0, ["retry"]), case(1, ["done"]), case(2, ["done"])]
    records = {"0": {"error": "private", "count": 0},
               "1": {"count": 0, "results": []},
               "2": {"count": 0, "results": ["private"]}}
    path.write_text(json.dumps(dict(cases=cases, records=records)))
    assert main(["decision-ceiling", str(path)]) == 0
    text = capsys.readouterr().out
    assert "private" not in text
    assert json.loads(text)["minimum_sets"] == [["error"], ["results"]]
    records["0"] = {"count": False, "results": []}
    from evolution.verification.decision_ceiling import screen
    assert screen(cases=cases, records=records)["minimum_sets"] == [["count"]]
    records["0"]["count"] = 0
    assert screen(cases=cases, records=records)["min_errors"] == 1
    with pytest.raises(ValueError):
        screen(cases=cases, records=records, context={})

def test_recheck_budget_charges_entire_conflict_group(tmp_path, capsys):
    path = tmp_path / "panel.json"
    cases = [case(0, ["retry", "probe"]), case(1, ["skip", "probe"]), case(2, ["skip", "probe"], "b")]
    panel = dict(cases=cases, recheck="probe")
    for budget, status in [(1, 1), (2, 0), (True, 2), (-1, 2), (1.5, 2)]:
        path.write_text(json.dumps(dict(panel, max_rechecks=budget)))
        assert main(["decision-ceiling", str(path)]) == status
        out = capsys.readouterr().out
        if status != 2:
            report = json.loads(out)
            assert report["min_errors"] == 0 and report["min_rechecks"] == 2
            assert (report["decision"] == "hold") == bool(status)
    path.write_text(json.dumps(dict(cases=cases, max_rechecks=0)))
    assert main(["decision-ceiling", str(path)]) == 2


def test_recheck_is_not_a_free_direct_decision(tmp_path, capsys):
    cases = [case(0, ["edit", "read"]), case(1, ["leave", "read"]), case(2, ["edit", "read"])]
    context = {str(i): {"changed": str(i > 0), "setting": str(i == 1)} for i in range(3)}
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(dict(cases=cases, context=context, recheck="read")))
    assert main(["decision-ceiling", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["minimum_sets"] == [["setting"]]
    assert report["base_min_rechecks"] == 3 and report["min_rechecks"] == 0
    assert report["min_errors"] == 0
    from evolution.verification.decision_ceiling import screen
    changed = {k: {"changed": v["changed"]} for k, v in context.items()}
    assert screen(cases=cases, context=changed, recheck="read")["min_rechecks"] == 2
    cases[0]["accepts"].remove("read")
    with pytest.raises(ValueError, match="recheck"):
        screen(cases=cases, recheck="read")
