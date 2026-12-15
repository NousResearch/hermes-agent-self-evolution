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
