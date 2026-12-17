import json

from evolution.verification.cli import main


def test_full_union_can_hide_failures_even_with_every_profile(tmp_path, capsys):
    path = tmp_path / "trace.json"
    panel = dict(profiles=[["a"], ["b"], ["a", "b"]], events=[0, 0, 1, 1, 2],
                 failed=[1, 3], selected=[4])

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["trace-audit", str(path)]) == code
        captured = capsys.readouterr()
        if code != 2:
            return json.loads(captured.out)

    result = run(1)
    assert result["full_union"] and result["missing_profiles"] == 2
    assert result["missed_failures"] == 2 and result["profile_error_floor"] == 2
    assert result["random_miss"] == [1, 4]
    panel["selected"] = [0, 2, 4]
    assert run(1)["missing_profiles"] == 0
    panel["failed"] = []
    assert run(0)["random_miss"] is None
    panel["selected"] = [0]
    assert not run(1)["full_union"]
    panel["selected"] = [True]
    run(2)
    panel["selected"] = [0, 0]
    run(2)
    panel["profiles"].append(["b", "a"])
    panel["selected"] = [4]
    run(2)
