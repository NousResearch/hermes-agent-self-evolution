import json

from evolution.verification.cli import main


def test_retry_feedback_is_invariant_to_hidden_outcomes():
    from evolution.verification.scope_evidence import retry_feedback

    def render(run):
        return retry_feedback(source_sha256="a" * 64, run=run, visible={"focused": "routing"})

    assert render(receipt(True, True)) == render(receipt()) == []
    run = receipt(True, True)
    run["report"]["nodes"]["focused"] = [["call", "failed"]]
    run["report"]["failed"] = ["focused"]
    run["report"]["traceback"] = "FAILED related[private-value]"
    assert render(run) == ["routing"]


def test_retry_feedback_rejects_invalid_policy_and_stale_evidence():
    import pytest
    from evolution.verification.scope_evidence import retry_feedback

    run = receipt(True, True)
    for policy in ({"focused": "raw\ntext"}, {"absent": "routing"}, {"focused": "x" * 65}):
        with pytest.raises(ValueError):
            retry_feedback(source_sha256="a" * 64, run=run, visible=policy)
    with pytest.raises(ValueError):
        retry_feedback(source_sha256="b" * 64, run=run, visible={"focused": "routing"})


def test_only_calibrated_public_failure_sites_get_behavioral_labels():
    import pytest
    from evolution.verification.scope_evidence import retry_feedback

    run = receipt(True, True)
    kwargs = dict(source_sha256="a" * 64, run=run, visible={"related": "rows"},
                  expected_sites={"related": "b" * 64})
    with pytest.raises(ValueError):
        retry_feedback(**kwargs)
    run["report"]["failure_sites"] = {"related": "c" * 64}
    assert retry_feedback(**kwargs) == []
    run["report"]["failure_sites"]["related"] = "b" * 64
    assert retry_feedback(**kwargs) == ["rows"]
    for invalid in ({}, {"related": ""}, {"related": "b" * 64, "hidden": "c" * 64}):
        with pytest.raises(ValueError):
            retry_feedback(**{**kwargs, "expected_sites": invalid})


def receipt(failed=False, broad=False):
    nodes = {"focused": [["call", "passed"]]}
    if broad:
        nodes["related"] = [["call", "failed" if failed else "passed"]]
    # A failure outside the instrumented source is absent from report.failed.
    report = dict(nodes=nodes, failed=[], covered=["focused"], exit=int(failed),
                  source_unchanged=True, source_sha256="a" * 64)
    return dict(report=report, stages=[int(failed), 0], shell_exit=0)


def test_focused_pass_and_masked_failure_never_certify_scope(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = dict(source_sha256="a" * 64, required=["focused", "related"], runs=[receipt()])

    def check(code):
        path.write_text(json.dumps(panel))
        assert main(["scope-evidence", str(path)]) == code
        return json.loads(capsys.readouterr().out)

    assert check(1)["missing"] == 1
    panel["runs"].append(receipt(True, True))
    result = check(1)
    assert result["masked"] == 1 and result["failed_nodes"] == 1
    panel["runs"].append(receipt(broad=True))
    assert check(1)["conflicting_nodes"] == 1
    panel["runs"] = [receipt(), receipt(broad=True)]
    assert check(0)["decision"] == "scope_only"

def test_reject_mismatched_or_incomplete_evidence(tmp_path):
    path = tmp_path / "panel.json"
    for change in [dict(stages=[]), dict(stages=[True]), dict(stages=[1, 0]),
                   dict(shell_exit=0.0), dict(shell_exit=2), dict(stages=[0, 2, 0], shell_exit=1),
                   dict(report={**receipt()["report"], "source_sha256": "b" * 64})]:
        run = {**receipt(), **change}
        path.write_text(json.dumps(dict(source_sha256="a" * 64, required=["focused"], runs=[run])))
        assert main(["scope-evidence", str(path)]) == 2
