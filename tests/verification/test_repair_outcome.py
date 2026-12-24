import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evolution.verification.cli import main


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires CPython 3.12+")
def test_real_repair_panel(tmp_path, capsys):
    plugin = Path(__file__).resolve().parents[2] / "evolution/verification"
    (tmp_path / "test_subject.py").write_text("""import subject

def test_negative():
    from pathlib import Path
    assert subject.clamp(-2) == (0 if Path('policy.txt').read_text() == 'strict' else -2)
def test_zero(): assert subject.clamp(0) == 0
def test_positive(): assert subject.clamp(3) == 3
""")
    ids = ["test_subject.py::test_" + name for name in ("negative", "zero", "positive")]

    policy = tmp_path / "policy.txt"
    policy.write_text("strict")

    def run(name, expr, *nodes):
        src = tmp_path / "subject.py"
        src.write_text(f"def clamp(x): return {expr}\n")
        out = tmp_path / (name + ".json")
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-p", "pytest_evidence", "-q",
             "--evidence-input", "policy.txt", "--evidence-source", str(src), "--evidence-out", str(out), *nodes],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(plugin), str(Path(pytest.__file__).resolve().parents[1])]), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                     PYTEST_ADDOPTS=""), cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert proc.returncode in (0, 1), proc.stderr
        return dict(report=json.loads(out.read_text()), stages=[proc.returncode], shell_exit=proc.returncode)

    broken = run("broken", "x")
    fixed = run("fixed", "max(x, 0)")
    assert broken["shell_exit"] == 1 and fixed["shell_exit"] == 0

    def grade(candidate, code=1):
        path = tmp_path / "panel.json"
        panel = dict(required=ids, targets=ids[:1], baseline=broken, candidate=candidate)
        path.write_text(json.dumps(panel))
        assert main(["repair-outcome", str(path)]) == code
        captured = capsys.readouterr()
        if code == 2:
            return captured.err
        return json.loads(captured.out)

    credited = grade(fixed, 0)
    assert credited["decision"] == "repair_only" and credited["skipped"] == 0
    # A required test that skips on both sides stays creditable, but never silently.
    unrun = [dict(row, report=dict(row["report"], nodes=dict(row["report"]["nodes"], **{ids[2]: [["setup", "skipped"]]}),
                                   covered=[n for n in row["report"]["covered"] if n != ids[2]]))
             for row in (broken, fixed)]
    path = tmp_path / "skipped.json"
    path.write_text(json.dumps(dict(required=ids, targets=ids[:1], baseline=unrun[0], candidate=unrun[1])))
    assert main(["repair-outcome", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "repair_only" and result["missing"] == 0 and result["skipped"] == 1
    # Only the tests a caller names in advance turn that skip into a hold.
    for critical, code, unobserved in ((ids[:2], 0, 0), (ids[1:], 1, 1), ([], 2, 0), (None, 2, 0), (ids[2], 2, 0),
                                       ([ids[2]] * 2, 2, 0), ([ids[2], "test_subject.py::test_typo"], 2, 0)):
        path.write_text(json.dumps(dict(required=ids, targets=ids[:1], baseline=unrun[0], candidate=unrun[1],
                                        require_observed=critical)))
        assert main(["repair-outcome", str(path)]) == code
        captured = capsys.readouterr()
        if code == 2:
            assert "require_observed" in captured.err and not captured.out
        else:
            assert json.loads(captured.out) == dict(result, unobserved=unobserved,
                                                    decision="hold" if code else "repair_only")
    contract = tmp_path / "limits.json"
    contract.write_text(json.dumps(dict(cases=["a" * 64, "b" * 64], cpu_percent=150, rss_percent=200)))
    panel = tmp_path / "panel.json"
    args = ["repair-outcome", str(panel), "--resource-contract", str(contract)]
    for path in ("", str(contract)):  # explicit opt-in must not accept a legacy panel
        assert main([*args[:3], path]) == 2
        assert not capsys.readouterr().out
    base = json.loads(panel.read_text())
    for key in ("baseline", "candidate"):
        report = base[key]["report"]
        base[key]["resources"] = dict(source_sha256=report["source_sha256"], runtime=report["runtime"],
                                      peak_rss_bytes=200, samples=[[c * 64, True, 100] for c in "ab"])
    control = base["baseline"]["resources"]
    evidence = base["candidate"]["resources"]
    for invalid in (dict(control, samples=[["a" * 64, False, 100], control["samples"][1]]), evidence):
        panel.write_text(json.dumps(dict(base, baseline=dict(base["baseline"], resources=invalid))))
        assert main(args) == 2
        assert not capsys.readouterr().out
    panel.write_text(json.dumps(dict(base, candidate=dict(base["candidate"], stages=[0, 1, 0]))))
    assert main(args) == 1
    held = json.loads(capsys.readouterr().out)
    assert held["decision"] == "hold" and held["resources"]["correct"]
    for cost, peak, code in [(200, 400, 0), (201, 400, 1), (200, 401, 1), (True, 200, 2)]:
        evidence["samples"][1][2] = cost
        evidence["peak_rss_bytes"] = peak
        panel.write_text(json.dumps(base))
        assert main(args) == code
        captured = capsys.readouterr()
        if code != 2:
            assert json.loads(captured.out)["decision"] == ("hold" if code else "repair_only")
    evidence["samples"][1][2] = 100
    evidence["samples"][0][1] = False
    panel.write_text(json.dumps(base))
    assert main(args) == 1
    assert not json.loads(capsys.readouterr().out)["resources"]["correct"]
    evidence["samples"][0][1] = True
    assert main(args[:2]) == 2
    capsys.readouterr()
    evidence["samples"].reverse()
    panel.write_text(json.dumps(base))
    assert main(args) == 2
    capsys.readouterr()

    foreign = dict(fixed, report=dict(fixed["report"], runtime={
        "implementation": "cpython", "python": "3.11.9", "platform": sys.platform,
        "machine": "other", "pytest": pytest.__version__,
    }))
    assert "runtime" in grade(foreign, 2)
    assert fixed["report"]["runtime"]["python"] == sys.version.split()[0]
    assert fixed["report"]["runtime"]["pytest"] == pytest.__version__
    legacy = dict(fixed, report={k: v for k, v in fixed["report"].items() if k != "runtime"})
    assert "runtime" in grade(legacy, 2)
    reordered = run("reordered", "max(x, 0)", *reversed(ids))
    assert grade(reordered)["order_changed"]
    partial = run("partial", "0", ids[0])
    assert grade(partial)["missing"] == 2
    regression = run("regression", "0")
    masked = dict(regression, stages=[1, 0], shell_exit=0)
    result = grade(masked)
    assert result["regressions"] == result["masked"] == 1
    assert grade(broken)["unresolved"] == 1
    untouched = dict(fixed, report=dict(fixed["report"], covered=ids[1:]))
    assert grade(untouched)["lost_coverage"] == 1
    same = dict(fixed, report=dict(fixed["report"], source_sha256=broken["report"]["source_sha256"]))
    assert grade(same)["same_source"]
    assert grade(dict(fixed, stages=[0, 1, 0]))["pipeline_failures"] == 1
    missing = dict(fixed, report={k: v for k, v in fixed["report"].items() if k != "test_files"})
    assert "test file" in grade(missing, 2)
    manifest = tmp_path / "manifest.json"
    evidence = tmp_path / "evidence.json"
    digest = broken["report"]["source_sha256"]
    contract = dict(required=ids, runtime=fixed["report"]["runtime"], reference_sha256=fixed["report"]["source_sha256"],
                    faults={digest: ids[:1]})
    manifest.write_text(json.dumps(contract))

    def screen(fault, code):
        evidence.write_text(json.dumps(dict(reference=fixed, runs=[fault])))
        assert main(["fault-panel", str(manifest), str(evidence)]) == code
        return capsys.readouterr().out

    assert json.loads(screen(broken, 0))["detected"] == 1
    assert json.loads(screen(dict(fixed, report=dict(fixed["report"], source_sha256=digest)), 1))["missed"] == 1
    for key in ("imports_sha256", "conftest_sha256"):
        for value in (None, "0" * 64):
            changed = dict(fixed, report=dict(fixed["report"], **{key: value}))
            assert "fixture" in grade(changed, 2)
        changed = dict(broken, report={k: v for k, v in broken["report"].items() if k != key})
        screen(changed, 2)
    late = dict(fixed, report=dict(fixed["report"], unbound_runtime_imports=1))
    assert "runtime import" in grade(late, 2)
    screen(dict(broken, report=dict(broken["report"], unbound_runtime_imports=True)), 2)
    screen(fixed, 2)  # substituted source
    policy.write_text("relaxed")
    drift = run("drift", "x  # behavior unchanged")
    assert drift["shell_exit"] == 0
    assert "input" in grade(drift, 2)
    assert "input" in grade(dict(fixed, report={k: v for k, v in fixed["report"].items()
                                               if k != "inputs_sha256"}), 2)
    screen(dict(broken, report=dict(broken["report"], inputs_sha256=drift["report"]["inputs_sha256"])), 2)
    policy.write_text("strict")
    manifest.write_text(json.dumps(dict(contract, faults={digest: ids[1:2]})))
    assert json.loads(screen(broken, 1))["off_target"] == 1
    tests = tmp_path / "test_subject.py"
    tests.write_text(tests.read_text().replace("clamp(-2) ==", "clamp(-2) <="))
    placebo = run("placebo", "x  # unchanged behavior")
    assert placebo["shell_exit"] == 0
    assert "test file" in grade(placebo, 2)
    broken = regression  # Wrong failure: passing the target was never a repair.
    assert "baseline must reproduce" in grade(fixed, 2)
