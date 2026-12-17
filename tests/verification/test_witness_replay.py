import json

from evolution.verification.cli import main
from evolution.verification.evidence_stop import probe_receipt


def batch(name, verdicts, prefix=""):
    state = name * 64
    probes = [probe_receipt(request=prefix + name, state=state, check="rule", contract=b"v1",
                            fixture=bytes([i]), passed=v) for i, v in enumerate(verdicts)]
    return dict(id=prefix + name, state=state, probes=probes)


def panel():
    return dict(clean=batch("a", [True, True]),
                origins=[batch("b", [False, True]), batch("c", [False, False])],
                replay=[batch("b", [False, True], "r"), batch("c", [False, False], "r")],
                challenges=[batch("d", [True, False])])


def test_replay_separates_origin_hits_from_transfer(tmp_path, capsys):
    path = tmp_path / "input.json"
    data = panel()

    def check(status):
        path.write_text(json.dumps(data))
        assert main(["witness-replay", str(path)]) == status
        return json.loads(capsys.readouterr().out)

    data["replay"].reverse()
    data["replay"][0]["probes"].reverse()
    assert check(0)["witnesses"] == 2
    data["challenges"] = [batch("d", [True, True])]
    assert check(1)["missed"] == ["d" * 64]
    data["challenges"] = [batch("d", [False, True])]
    data["replay"] = [batch("b", [True, False], "r"), batch("c", [False, False], "r")]
    assert check(1)["unreproduced"] == ["b" * 64]
    data["clean"] = batch("a", [True, False])
    assert not check(1)["clean_passed"]


def test_unbound_or_leaking_panels_are_invalid(tmp_path):
    path = tmp_path / "input.json"
    for field, rows in [("replay", panel()["origins"]), ("challenges", []), ("challenges", [batch("b", [False, True])]),
                        ("challenges", [batch("d", [False])]), ("replay", [batch("b", [False, True])]),
                        ("origins", [batch("b", [True, True]), batch("c", [False, False])])]:
        path.write_text(json.dumps(dict(panel(), **{field: rows})))
        assert main(["witness-replay", str(path)]) == 2
