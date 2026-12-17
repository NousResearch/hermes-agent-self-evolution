import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires CPython 3.12+")
def test_same_node_different_assertion_across_workspaces(tmp_path):
    from evolution.verification.order_equivalence import compare

    plugin = Path(__file__).resolve().parents[2] / "evolution/verification"

    def run(name, value, branch):
        work = tmp_path / name
        work.mkdir()
        (work / "subject.py").write_text(f"def value(): return {value}\n")
        (work / "test_site.py").write_text("""import os, subject
def test_value():
    x = subject.value()
    if os.environ['BRANCH'] == 'other':
        assert x == 2, 'private sentinel'
    assert x == 2, 'private sentinel'
""")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "pytest_evidence",
                               "--evidence-source", "subject.py", "--evidence-out", "report.json"],
                              cwd=work, capture_output=True, env=dict(os.environ, BRANCH=branch,
                              PYTHONPATH=str(plugin), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"))
        assert proc.returncode == int(value != 2), proc.stderr
        raw = (work / "report.json").read_text()
        assert "private sentinel" not in raw and str(tmp_path) not in raw
        return json.loads(raw)

    red = run("before", 1, "normal")
    fixed = run("after", 2, "normal")
    same = run("repeat", 1, "normal")
    other = run("different", 1, "other")
    assert red["nodes"] == other["nodes"] and red["covered"] == other["covered"]
    assert compare(red, fixed, same, fixed)["equivalent"]
    # The branch is an environment variable both runs read, so it is refused outright.
    with pytest.raises(ValueError, match="environment variables read by both runs differ"):
        compare(red, fixed, other, fixed)
    # Without that binding, the differing assertion site still breaks equivalence.
    unbound = [{k: v for k, v in r.items() if k != "environment_reads"} for r in (red, fixed, other)]
    assert not compare(unbound[0], unbound[1], unbound[2], unbound[1])["equivalent"]

def test_no_silent_downgrade_to_outcomes_only():
    from evolution.verification.order_equivalence import compare

    old = dict(exit=1, source_sha256="a" * 64, source_unchanged=True,
               nodes={"n": [["call", "failed"]]}, failed=["n"], covered=["n"])
    green = dict(old, exit=0, source_sha256="b" * 64, nodes={"n": [["call", "passed"]]}, failed=[])
    assert compare(old, green, old, green)["equivalent"]
    with pytest.raises(ValueError, match="missing failure sites"):
        compare(old, green, old, green, require_sites=True)
    red = dict(old, failure_sites={"n": "c" * 64})
    fixed = dict(green, failure_sites={})
    with pytest.raises(ValueError, match="mixed"):
        compare(red, fixed, old, fixed)
    for bad in ({}, {"n": None}, {"n": ""}, {"m": "c" * 64}):
        with pytest.raises(ValueError, match="invalid failure sites"):
            compare(red, fixed, dict(red, failure_sites=bad), fixed)
