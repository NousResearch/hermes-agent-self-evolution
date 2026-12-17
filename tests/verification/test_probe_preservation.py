import json

from evolution.verification.cli import main
from evolution.verification.evidence_stop import probe_receipt


def panel():
    def case(state, ref, trial):
        def probes(check, passed):
            return [probe_receipt(request="run", state=state * 64, check=check,
                                  contract=b"assertion", fixture=b"example", passed=passed)]
        return dict(id="run", state=state * 64, reference=probes("old", ref), candidate=probes("new", trial))

    return dict(clean=case("a", True, True), faults={"order": case("b", False, True),
                                                   "name": case("c", True, False)})


def test_new_detections_do_not_buy_back_old_ones(tmp_path, capsys):
    data = panel()
    path = tmp_path / "panel.json"

    def run(code):
        path.write_text(json.dumps(data))
        assert main(["probe-preservation", str(path)]) == code
        return json.loads(capsys.readouterr().out)

    result = run(1)
    assert result["lost"] == ["order"] and result["added"] == ["name"]
    data["faults"]["order"]["candidate"][0]["passed"] = False
    assert run(0)["retained"] == ["order"]
    data["faults"]["name"]["candidate"][0]["passed"] = True
    assert run(1)["blind"] == ["name"]


def test_inconsistent_or_unbound_receipts_are_not_evidence(tmp_path, capsys):
    path = tmp_path / "panel.json"
    for defect in ("conflict", "stale", "duplicate", "drift", "missing", "same_state"):
        data = panel()
        row = data["faults"]["order"]
        probes = row["candidate"]
        if defect == "conflict":
            for case in [data["clean"], *data["faults"].values()]:
                case["candidate"][0]["check"] = "old"
        elif defect == "stale":
            probes[0]["state"] = "f" * 64
        elif defect == "duplicate":
            probes.append(probes[0])
        elif defect == "drift":
            probes[0]["fixture"] = "f" * 64
        elif defect == "missing":
            probes.clear()
        else:
            data["faults"]["order"] = data["clean"]
        path.write_text(json.dumps(data))
        assert main(["probe-preservation", str(path)]) == 2, defect
        capsys.readouterr()
