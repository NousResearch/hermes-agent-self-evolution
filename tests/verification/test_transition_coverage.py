import json

from evolution.verification.cli import main


def test_many_fixes_cannot_offset_one_missed_regression(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = dict(revisions=["a", "b", "c"], reference={"x": "FPP", "y": "PFF"},
                 candidate={str(i): "FPP" for i in range(30)})

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["transition-coverage", str(path)]) == code
        return json.loads(capsys.readouterr().out)

    result = run(1)
    assert result["fixes"]["candidate_flips"] == 30
    assert result["fixes"]["shared"] == [["a", "b"]]
    assert result["regressions"]["missed"] == [["a", "b"]]
    panel["candidate"]["y"] = "PFF"
    assert run(1)["no_observed_loss"]
    panel["candidate"]["extra"] = "PPF"
    assert run(0)["regressions"]["added"] == [["b", "c"]]
    panel["reference"] = {"stable": "PPP"}
    assert run(1)["hold"]  # no reference signal to calibrate on


def test_incomplete_or_ambiguous_panel_is_invalid(tmp_path):
    path = tmp_path / "panel.json"
    panel = dict(revisions=["a", "b"], reference={"x": "FP"}, candidate={"y": "PF"})
    for change in [dict(revisions=["a", "a"]), dict(revisions=["a"]), dict(reference={}),
                   dict(candidate={"y": "P"}), dict(candidate={"y": "PS"}),
                   dict(candidate={"y": ["P", "F"]}), dict(reference={" ": "PF"})]:
        path.write_text(json.dumps({**panel, **change}))
        assert main(["transition-coverage", str(path)]) == 2
    path.write_text(json.dumps(panel).replace('"y": "PF"', '"y": "FP", "y": "PF"'))
    assert main(["transition-coverage", str(path)]) == 2


def test_mechanism_coverage_requires_the_same_response_to_each_removal(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = dict(components=["splice", "guard"], reference={"a": "FFPFPP", "b": "FFFPPP"},
                 candidate={"one": "FFPFPP", "two": "FFPFPP", "joint": "FFPPPP"})

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["mechanism-coverage", str(path)]) == code
        return json.loads(capsys.readouterr().out)

    assert run(1)["missed"] == ["FFPP"]
    panel["candidate"]["guard"] = "FFFPPP"
    assert run(0)["added"] == ["FPPP"]
    # Matching endpoints alone miss a transient failure with just A enabled.
    panel["reference"]["interaction"] = "PPFPPP"
    assert run(1)["missed"] == ["PFPP"]
    for bad in ["PFPFPP", "FFPFPF", "FP", "FF?FPP"]:
        panel["candidate"]["broken"] = bad
        path.write_text(json.dumps(panel))
        assert main(["mechanism-coverage", str(path)]) == 2
