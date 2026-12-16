import json
from hashlib import sha256

from evolution.verification.cli import main


def test_page_identity_survives_reorder_duplicates_and_failed_reads(tmp_path, capsys):
    path = tmp_path / "panel.json"
    digest = sha256(b"same text").hexdigest()
    a, b, c = [[name, start, digest] for name, start in [("a", 1), ("a", 3), ("b", 1)]]
    panel: dict = dict(snapshot="1" * 64, required=[a, b, c], cells=[])

    def run(code):
        path.write_text(json.dumps(panel))
        assert main(["page-coverage", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)

    def cell(*reads):
        return dict(snapshot=panel["snapshot"], dispatched=len(reads), reads=reads)

    panel["cells"] = [cell(c, c, a), cell(["a", 3, None])]
    result = run(1)
    assert result["missing"] == [["a", 3]]
    assert result["duplicates"] == result["failed"] == 1
    panel["cells"].append(cell(b))
    assert run(0)["decision"] == "coverage_only"
    panel["cells"].append(cell(["a", 1, "0" * 64]))
    assert run(1)["conflicts"] == [["a", 1]]
    panel["cells"][-1]["snapshot"] = "2" * 64
    run(2)
    panel["cells"] = [cell(a)]
    panel["cells"][0]["dispatched"] = True
    run(2)
    panel["cells"] = [cell(a, b, c)]
    panel["required"].append(a)
    run(2)
