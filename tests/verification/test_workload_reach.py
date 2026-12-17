import json

from evolution.verification.cli import main


def test_reach_distinguishes_missing_evidence_from_low_reach(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = dict(unit="search", total=1000, eligible=20, matched=4, families=3,
                 unknown=1, min_bps=50, min_families=3)

    def run(code, **changes):
        path.write_text(json.dumps({**panel, **changes}))
        assert main(["workload-reach", str(path)]) == code
        out = capsys.readouterr().out
        return json.loads(out)["decision"] if out else None

    assert run(1) == "insufficient_evidence"
    assert run(1, unknown=0) == "below_floor"
    assert run(0, matched=5) == "trial_candidate"
    assert run(1, matched=5, families=1) == "below_floor"
    for invalid in (dict(families=5), dict(unknown=981), dict(matched=True),
                    dict(matched=21), dict(families=0), dict(min_bps=0)):
        run(2, **invalid)
