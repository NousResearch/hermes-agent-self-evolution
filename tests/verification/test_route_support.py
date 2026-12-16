import json

from evolution.verification.cli import main


def test_count_uncertainty_and_family_cannot_promote_exact(tmp_path, capsys):
    panel: dict = dict(min_coverage_pct=80, routes=[
        ["a", "v1", "family", 80, 100, 4], ["b", "v1", "family", 10, 21, 0],
        ["a", "v2", "other", 0, 0, 6]])
    path = tmp_path / "input.json"

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["route-support", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)

    result = run(1)
    assert result["exact"]["decision"] == "uncertain"
    assert result["family"]["decision"] == "covered"
    assert result["panel_calls_without_target_support"] == 6
    panel["routes"][1][4] = 20
    assert run(0)["exact"]["lower"] == [4, 5]
    panel["routes"][1][3:5] = [26, 30]
    assert run(1)["exact"]["decision"] == "shortfall"
    panel["routes"].append(["a", "v1", "other", 0, 0, 1])
    run(2)


def test_zero_lower_total_and_invalid_counts():
    import pytest
    from evolution.verification.route_support import screen

    def check(n):
        return screen(min_coverage_pct=95, routes=[["a", "m", "f", 0, n, 1]])

    result = check(9)
    assert result["hold"] and result["exact"]["decision"] == "uncertain"
    for value in (True, 1.5, -1, 0):
        with pytest.raises(ValueError):
            check(value)
