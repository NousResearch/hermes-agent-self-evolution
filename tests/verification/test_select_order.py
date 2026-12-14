import json

from evolution.verification.cli import main


def pair(order, site="c"):
    def report(red):
        return dict(source_sha256=("a" if red else "b") * 64, source_unchanged=True,
                    exit=int(red), execution_order=list(order), covered=list("abc"),
                    failed=["c"] if red else [], failure_sites={"c": site * 64} if red else {},
                    nodes={n: [["call", "failed" if red and n == "c" else "passed"]] for n in "abc"})
    return [report(True), report(False)]


def test_cli_excludes_faster_false_reproduction_before_ranking(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = dict(control={"one": pair("abc"), "two": pair("abc")}, candidates={
        "unsafe": {"one": pair("cab"), "two": pair("cab", "d")},
        "safe": {"one": pair("acb"), "two": pair("abc")}})
    path.write_text(json.dumps(panel, sort_keys=True))
    assert main(["select-order", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected"] == "safe" and result["prefix_nodes"] == 5
    assert result["rejected"] == {"unsafe": ["two"]}

def test_no_gain_or_incomplete_evidence_cannot_win(tmp_path):
    path = tmp_path / "panel.json"

    def check(candidate):
        path.write_text(json.dumps(dict(control={"one": pair("abc")}, candidates={"try": candidate})))
        return main(["select-order", str(path)])

    assert check({"one": pair("abc")}) == 1
    assert check({"one": pair("cab", "d")}) == 1
    assert check({"one": pair("cab"), "extra": pair("cab")}) == 2
    assert check({}) == 2
    invalid = pair("cab")
    invalid[0]["execution_order"] = list("cca")
    assert check({"one": invalid}) == 2
    path.write_text('{"control":{},"control":{},"candidates":{}}')
    assert main(["select-order", str(path)]) == 2
