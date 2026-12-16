import json

from evolution.verification.cli import main


def test_rebalance_or_report_impossible(tmp_path, capsys):
    path = tmp_path / "panel.json"

    def check(target, planned, tolerance, code):
        path.write_text(json.dumps(dict(target=target, planned=planned, max_distance_pct=tolerance)))
        assert main(["workload-preflight", str(path)]) == code
        return json.loads(capsys.readouterr().out)

    target = {"single": 1, "multi": 99}
    result = check(target, {"single": 10}, 9, 1)
    assert result["missing"] == ["multi"]
    assert result["replacements"] == 9
    assert check(target, result["proposal"], 9, 0)["replacements"] == 0
    assert check(target, {"single": 10}, 8, 1)["proposal"] is None
    assert check(target, {"multi": 10}, 100, 1)["replacements"] == 1
    assert check(target, {"single": 1}, 100, 1)["replacements"] is None


def test_unobserved_shapes_and_large_counts(tmp_path, capsys):
    path = tmp_path / "panel.json"
    data = dict(target={"multi": 12}, planned={"single": 10**12}, max_distance_pct=10)
    path.write_text(json.dumps(data))
    assert main(["workload-preflight", str(path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["unobserved"] == ["single"]
    assert result["proposal"] == {"multi": 10**12}
    assert result["replacements"] == 10**12
    path.write_text("[" * 100000 + "]" * 100000)
    assert main(["workload-preflight", str(path)]) == 2
    for bad in [True, 0, -1, 1.2]:
        path.write_text(json.dumps(dict(data, target={"multi": bad})))
        assert main(["workload-preflight", str(path)]) == 2
