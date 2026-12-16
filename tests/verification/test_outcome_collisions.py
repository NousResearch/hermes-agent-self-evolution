import json

import pytest

from evolution.verification.cli import main


def panel():
    # Both versions have one conflict. They disagree about which failure is lost.
    return {"cases": [dict(id=str(i), outcome=label, control=a * 64, candidate=b * 64)
                      for i, (label, a, b) in enumerate([
                          ("private", "a", "a"), ("ok", "a", "b"), ("ok", "b", "a")])]}


def test_equal_totals_can_hide_a_new_collision(tmp_path, capsys):
    data = panel()
    path = tmp_path / "panel.json"
    for fixed in [False, True]:
        if fixed:
            data["cases"][0]["candidate"] = "c" * 64
        path.write_text(json.dumps(data))
        assert main(["outcome-collisions", str(path)]) == int(not fixed)
        text = capsys.readouterr().out
        assert "private" not in text
        result = json.loads(text)
        assert result["resolved"] == 1 and result["introduced"] == int(not fixed)
        assert result["remaining"] == 0 and result["different_outcomes"] == 2


@pytest.mark.parametrize("field,value", [("id", "0"), ("candidate", "bad"), ("outcome", " ")])
def test_requires_a_paired_panel(tmp_path, field, value):
    data = panel()
    data["cases"][1][field] = value
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(data))
    assert main(["outcome-collisions", str(path)]) == 2
