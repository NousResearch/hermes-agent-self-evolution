import itertools
import json

from evolution.verification.cli import main


def test_shared_build_can_win_and_lose_and_missing_is_unknown(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    grades = tmp_path / "grades.json"
    plan.write_text(json.dumps({"wins": ["a", "b", "c", "d"], "ties": ["b", "c", "d", "d"],
                                "pending": ["a", "b", "c", "e"]}))
    grades.write_text(json.dumps({k: {"test": k == "d"} for k in "abcd"}))
    assert main(["union-grades", str(plan), str(grades)]) == 0
    assert json.loads(capsys.readouterr().out) == {"wins": True, "ties": False}


def test_union_grades_rejects_incomparable_evidence(tmp_path):
    plan = tmp_path / "plan.json"
    grades = tmp_path / "grades.json"
    plan.write_text('{"p":["a","b","c","d"]}')
    for extra in ['"a":{"x":false}', '"b":{"x":1}', '"b":{"y":false}', '"e":{"x":true}']:
        grades.write_text('{"a":{"x":true},' + extra + '}')
        assert main(["union-grades", str(plan), str(grades)]) == 2


def test_union_requires_every_previous_pass_and_beats_each_arm(tmp_path, capsys):
    path = tmp_path / "panel.json"
    arms = ("base", "left", "right", "joint")
    for bits in itertools.product((False, True), repeat=4):
        # Complementary repairs alone suffice, even without a joint-only gain.
        rows = [(False, True, False, True), (False, False, True, True), bits]
        panel = {k: {str(i): row[j] for i, row in enumerate(rows)} for j, k in enumerate(arms)}
        path.write_text(json.dumps(panel))
        lost = any(bits[:3]) and not bits[3]
        assert main(["patch-union", str(path)]) == int(lost)
        report = json.loads(capsys.readouterr().out)
        assert report["lost"] == (["2"] if lost else [])
        assert report["joint_only"] == (["2"] if bits == (False, False, False, True) else [])


def test_dominated_or_incomplete_union(tmp_path):
    path = tmp_path / "panel.json"
    panel = dict(base={"a": False}, left={"a": True}, right={"a": False}, joint={"a": True})
    path.write_text(json.dumps(panel))
    assert main(["patch-union", str(path)]) == 1
    for bad in ({"b": True}, {"a": 1}, {}, None):
        path.write_text(json.dumps(dict(panel, joint=bad)))
        assert main(["patch-union", str(path)]) == 2


def test_lost_property_in_a_still_failing_case(tmp_path, capsys):
    panel = tmp_path / "panel.json"
    plan = tmp_path / "plan.json"
    plan.write_text('{"p":["base","left","right","joint"]}')
    builds = {arm: {"a/b": {"cap": arm != "joint", "marker": arm == "joint"},
                    "a": {"b/cap": arm in ("left", "joint"), "rows": arm in ("right", "joint")}}
              for arm in ("base", "left", "right", "joint")}
    for safe in (False, True):
        builds["joint"]["a/b"]["cap"] = safe
        panel.write_text(json.dumps(builds))
        assert main(["patch-union", str(panel)]) == int(not safe)
        report = json.loads(capsys.readouterr().out)
        assert report["lost"] == ([] if safe else [["a/b", "cap"]])
        assert main(["union-grades", str(plan), str(panel)]) == 0
        assert json.loads(capsys.readouterr().out) == {"p": safe}


def test_property_panels_reject_missing_mixed_and_invalid_checks(tmp_path):
    path = tmp_path / "panel.json"
    builds = dict.fromkeys(("base", "left", "right"), {"x": {"cap": True}, "y": {"rows": False}})
    for bad in ({}, True, {"different": True}, {"cap": 1}, {"cap": True, "extra": False}, {" ": True}):
        path.write_text(json.dumps(dict(builds, joint={"x": bad, "y": {"rows": True}})))
        assert main(["patch-union", str(path)]) == 2
