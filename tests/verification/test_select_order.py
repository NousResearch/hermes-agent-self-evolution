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

def test_mismatched_controls_and_timed_metadata_are_not_evidence(tmp_path):
    path = tmp_path / "panel.json"
    panel = timed_panel()
    red, green = panel["control"]["one"]
    candidate = panel["candidates"]["early"]["one"]
    runs = panel["timings"]["one"]
    for row in [red, green, *candidate, *runs]:
        row.update(test_files=dict.fromkeys("abc", "d" * 64),
                   runtime=dict(implementation="cpython", python="3.14", platform="linux",
                                machine="arm64", pytest="9"))

    def check():
        path.write_text(json.dumps(panel))
        return main(["order-payback", str(path), "--sweeps", "100"])

    assert check() == 0
    for row, key, value in [(green, "execution_order", list("cab")),
                            (candidate[0], "test_files", dict.fromkeys("abc", "e" * 64)),
                            (red, "test_files", dict.fromkeys("abcd", "d" * 64)),
                            (runs[1], "runtime", dict(red["runtime"], python="3.13")),
                            (runs[1], "test_files", {"c": "d" * 64}),
                            (green, "runtime", None)]:
        original = row[key]
        row[key] = value
        assert check() == 2
        row[key] = original


def test_declared_inputs_must_match_across_full_and_timed_runs(tmp_path):
    panel = timed_panel()
    path = tmp_path / "panel.json"
    rows = panel["control"]["one"] + panel["candidates"]["early"]["one"] + panel["timings"]["one"]

    def check():
        path.write_text(json.dumps(panel))
        return main(["order-payback", str(path), "--sweeps", "100"])

    for row in rows:
        row["inputs_sha256"] = "a" * 64
    assert check() == 0
    for row in rows:
        row["inputs_sha256"] = "b" * 64
        assert check() == 2
        del row["inputs_sha256"]
        assert check() == 2
        row["inputs_sha256"] = "a" * 64
    for row in rows:
        row["inputs_sha256"] = "not a digest"
    assert check() == 2


def test_fixture_bindings_match_across_shortlist_and_timed_prefixes(tmp_path):
    panel = timed_panel()
    rows = panel["control"]["one"] + panel["candidates"]["early"]["one"] + panel["timings"]["one"]
    path = tmp_path / "panel.json"

    def check():
        path.write_text(json.dumps(panel))
        return main(["order-payback", str(path), "--sweeps", "100"])

    for row in rows:
        row.update(conftest_sha256="a" * 64, imports_sha256="b" * 64, unbound_runtime_imports=0)
    assert check() == 0
    for row in rows:
        for key, value in (("conftest_sha256", "c" * 64), ("imports_sha256", "d" * 64),
                           ("unbound_runtime_imports", 1)):
            original, row[key] = row[key], value
            assert check() == 2
            row[key] = original


def timed_panel():
    a, b = pair("abc"), pair("cab")
    for row in a + b:
        row["seconds"] = 1
    baseline = dict(a[0], arm="A", seconds=3)
    trial = dict(b[0], arm="B", seconds=1, nodes={"c": b[0]["nodes"]["c"]},
                 execution_order=["c"], covered=["c"])
    return dict(timed_candidate="early", control={"one": a}, candidates={"early": {"one": b}}, extra_seconds=2,
                timings={"one": [baseline, trial, trial, baseline]})


def test_recovery_requires_strict_gain_in_both_positions(tmp_path, capsys):
    path = tmp_path / "panel.json"
    panel = timed_panel()
    path.write_text(json.dumps(panel))
    for n, rc in [(7, 1), (8, 0)]:
        assert main(["order-payback", str(path), "--sweeps", str(n)]) == rc
        result = json.loads(capsys.readouterr().out)
        assert result["break_even"] == 8 and result["investment_seconds"] == 14
        assert result["selected"] == ("early" if rc == 0 else None)
    panel["timings"]["one"][1]["seconds"] = 3
    path.write_text(json.dumps(panel))
    assert main(["order-payback", str(path), "--sweeps", "100"]) == 1

def test_bad_payback_receipts_are_not_savings(tmp_path):
    path = tmp_path / "panel.json"

    def check(panel):
        path.write_text(json.dumps(panel))
        return main(["order-payback", str(path), "--sweeps", "100"])

    for change in [dict(timings={}), dict(timed_candidate="other"), dict(extra_seconds=-1)]:
        assert check(dict(timed_panel(), **change)) == 2
    for change in [dict(seconds=True), dict(seconds=0), dict(seconds=float("inf")),
                   dict(arm="A"), dict(covered=[]), dict(execution_order=["a"]),
                   dict(source_sha256="f" * 64), dict(failure_sites={"c": "f" * 64})]:
        panel = timed_panel()
        panel["timings"]["one"][1].update(change)
        assert check(panel) == 2
    panel = timed_panel()
    runs = panel["timings"]["one"]
    panel["timings"]["one"] = [runs[i] for i in (1, 0, 3, 2)]
    assert check(panel) == 0
