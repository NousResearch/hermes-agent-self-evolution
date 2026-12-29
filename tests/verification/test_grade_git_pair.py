import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/grade_git_pair.py"
spec = importlib.util.spec_from_file_location("grade_git_pair", SCRIPT)
assert spec and spec.loader
grade_git_pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grade_git_pair)

pytestmark = pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires CPython 3.12+")


def _repo(tmp_path, fixed):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "subject.py").write_text("def clamp(x):\n    return x\n")
    (tmp_path / "test_subject.py").write_text(
        "import subject\ndef test_neg(): assert subject.clamp(-2) == 0\ndef test_pos(): assert subject.clamp(3) == 3\n")
    git("add", ".")
    git("commit", "-qm", "broken")
    (tmp_path / "subject.py").write_text(fixed)
    return tmp_path


@pytest.mark.parametrize("fixed, credited", [("def clamp(x):\n    return max(x, 0)\n", True),
                                             ("def clamp(x):\n    return x  # still broken\n", False)])
def test_grades_a_one_file_fix_and_restores_the_checkout(tmp_path, fixed, credited):
    (tmp_path / "wt").mkdir()
    checkout = _repo(tmp_path / "wt", fixed)
    result = grade_git_pair.grade(checkout, "subject.py", ["test_subject.py"], "HEAD", sys.executable,
                                  out=tmp_path / "out")
    assert result["failing_before"] == ["test_subject.py::test_neg"]
    assert result["control"]["decision"] != "repair_only"
    assert result["credited"] is credited
    assert (checkout / "subject.py").read_text() == fixed
    assert not (checkout / ".evidence-plugin").exists()
    assert subprocess.run(["git", "status", "--porcelain"], cwd=checkout, capture_output=True,
                          text=True).stdout.strip() == "M subject.py"


def test_checkout_evidence_files_are_not_the_graders_to_remove(tmp_path):
    checkout = tmp_path / "wt"
    checkout.mkdir()
    _repo(checkout, "def clamp(x):\n    return max(x, 0)\n")
    saved = {checkout / f".evidence-{tag}.json": tag.encode() for tag in ("broken", "fixed", "control")}
    for path, contents in saved.items():
        path.write_bytes(contents)
    result = grade_git_pair.grade(checkout, "subject.py", ["test_subject.py"], "HEAD", sys.executable,
                                  out=tmp_path / "out")
    assert result["credited"]
    assert {path: path.read_bytes() for path in saved} == saved
    assert not (checkout / ".evidence-plugin").exists()


def test_multi_file_fix_needs_every_changed_file_declared(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "floor.py").write_text("FLOOR = -10\n")
    (tmp_path / "subject.py").write_text("import floor\ndef clamp(x):\n    return max(x, floor.FLOOR)\n")
    (tmp_path / "test_subject.py").write_text("import subject\ndef test_neg(): assert subject.clamp(-2) == 0\n")
    git("add", ".")
    git("commit", "-qm", "broken")
    (tmp_path / "floor.py").write_text("FLOOR = 0\n")
    (tmp_path / "subject.py").write_text("import floor\ndef clamp(x):\n    return max(x, floor.FLOOR)  # fixed\n")
    # Undeclared, the helper keeps its fixed bytes in every run: the baseline is not broken.
    alone = grade_git_pair.grade(tmp_path, "subject.py", ["test_subject.py"], "HEAD", sys.executable, out=tmp_path / "o1")
    assert not alone["credited"] and alone["failing_before"] == []
    both = grade_git_pair.grade(tmp_path, "subject.py", ["test_subject.py"], "HEAD", sys.executable,
                                out=tmp_path / "o2", also=["floor.py"])
    assert both["credited"] and both["control"]["decision"] != "repair_only"
    assert (tmp_path / "floor.py").read_text() == "FLOOR = 0\n"


def test_children_get_run_tests_determinism_not_the_callers_zone(tmp_path, monkeypatch):
    # Real Hermes fix 89b05abd06 rendered a local date: it only passes under TZ=UTC.
    monkeypatch.setenv("TZ", "Pacific/Auckland")
    monkeypatch.setenv("PYTHONHASHSEED", "random")

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "subject.py").write_text("import time\ndef zone():\n    return time.strftime('%Z', time.localtime(0))\n")
    (tmp_path / "test_subject.py").write_text("import subject\ndef test_zone(): assert subject.zone() == 'UTC'\n")
    git("add", ".")
    git("commit", "-qm", "base")
    (tmp_path / "subject.py").write_text("import time\ndef zone():\n    return time.strftime('%Z', time.localtime(0))  # x\n")
    result = grade_git_pair.grade(tmp_path, "subject.py", ["test_subject.py"], "HEAD", sys.executable, out=tmp_path / "o")
    assert result["exits"]["fixed"] == 0
    tz = grade_git_pair.grade(tmp_path, "subject.py", ["test_subject.py"], "HEAD", sys.executable,
                              out=tmp_path / "o2", extra_env={"TZ": "Pacific/Auckland"})
    assert tz["exits"]["fixed"] == 1


def test_failures_reached_only_through_a_co_source_are_covered(tmp_path):
    # Found on Hermes history (47050306902e): the failing test called the second changed file.
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "adapter.py").write_text("def name():\n    return 'a'\n")
    (tmp_path / "intake.py").write_text("def clamp(x):\n    return x\n")
    (tmp_path / "test_both.py").write_text(
        "import adapter, intake\ndef test_name(): assert adapter.name() == 'b'\n"
        "def test_clamp(): assert intake.clamp(-1) == 0\n")
    git("add", ".")
    git("commit", "-qm", "broken")
    (tmp_path / "adapter.py").write_text("def name():\n    return 'b'\n")
    (tmp_path / "intake.py").write_text("def clamp(x):\n    return max(x, 0)\n")
    result = grade_git_pair.grade(tmp_path, "adapter.py", ["test_both.py"], "HEAD", sys.executable,
                                  out=tmp_path / "o", also=["intake.py"])
    assert sorted(result["failing_before"]) == ["test_both.py::test_clamp", "test_both.py::test_name"]
    assert result["credited"] and result["control"]["decision"] != "repair_only"


@pytest.mark.parametrize("fixed_skip, credited", [("False", True), ("subject.LIMIT == 0", False)])
def test_setup_skips_must_be_identical_on_both_sides(tmp_path, fixed_skip, credited):
    # Found on Hermes history (b1393b0983b8): eight Windows-only tests skip in setup on Linux.
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "subject.py").write_text("LIMIT = 1\ndef clamp(x):\n    return x\n")
    (tmp_path / "test_subject.py").write_text(
        "import sys, pytest, subject\n"
        "@pytest.mark.skipif(sys.platform != 'nope', reason='other platform')\n"
        "def test_platform(): pass\n"
        "def test_neg(): assert subject.clamp(-1) == 0\n"
        "@pytest.fixture\n"
        "def limit():\n"
        "    if " + fixed_skip.replace("subject.LIMIT", "subject.LIMIT") + ":\n"
        "        pytest.skip('source asked to skip')\n"
        "def test_limit(limit): assert subject.LIMIT >= 0\n")
    git("add", ".")
    git("commit", "-qm", "broken")
    limit = "0" if fixed_skip != "False" else "1"
    (tmp_path / "subject.py").write_text(f"LIMIT = {limit}\ndef clamp(x):\n    return max(x, 0)\n")
    result = grade_git_pair.grade(tmp_path, "subject.py", ["test_subject.py"], "HEAD", sys.executable, out=tmp_path / "o")
    assert result["failing_before"] == ["test_subject.py::test_neg"]
    assert result["credited"] is credited
    # `nodes` counts tests that never ran; the report must say how many, for each run.
    assert result["nodes"] == 3
    assert result["skipped"] == dict(broken=1, fixed=1 if credited else 2, control=1)
    if not credited:  # the fix also made a passing test skip itself: never hidden
        assert "skipped nodes differ" in result["fix"]["decision"]


@pytest.mark.skipif(os.name == "nt", reason="uses a /bin/sh shim as the interpreter, which Windows cannot exec")
def test_named_critical_tests_must_run_for_credit(tmp_path, capsys):
    checkout = tmp_path / "wt"
    checkout.mkdir()
    _repo(checkout, "def clamp(x):\n    return max(x, 0)\n")
    (checkout / "test_guarded.py").write_text(
        "import pytest\n"
        "@pytest.mark.skipif(True, reason='missing service')\ndef test_critical(): pass\n"
        "@pytest.mark.skipif(True, reason='other platform')\ndef test_platform(): pass\n")
    (checkout / "test_module.py").write_text(
        "import pytest\npytest.skip('missing service', allow_module_level=True)\ndef test_gone(): pass\n")

    def grade(*critical):
        args = ["--checkout", str(checkout), "--source", "subject.py", "--base", "HEAD", "--python", sys.executable,
                "--out", str(tmp_path / "out"), *(f"--require-observed={node}" for node in critical),
                "test_subject.py", "test_guarded.py", "test_module.py"]
        code = grade_git_pair.main(args)
        captured = capsys.readouterr()
        return code, json.loads(captured.out) if captured.out else captured.err

    code, default = grade()
    assert code == 0 and default["skipped"]["fixed"] == 2 and "unobserved" not in default
    assert grade("test_subject.py::test_pos") == (0, dict(default, unobserved=[]))
    code, held = grade("test_subject.py::test_pos", "test_guarded.py::test_critical")
    assert code == 1 and held["unobserved"] == ["test_guarded.py::test_critical"]
    assert held["fix"] == dict(exit=1, decision="hold") and held["control_reproduced"] and not held["credited"]
    # A module-level skip collects nothing, so `skipped` cannot show it.
    for node in ("test_module.py::test_gone", "test_subject.py::test_typo", ""):
        code, error = grade(node)
        assert code == 2 and "not collected" in error and repr(node) in error
    assert (checkout / "subject.py").read_text() == "def clamp(x):\n    return max(x, 0)\n"
    assert not (checkout / ".evidence-plugin").exists()

def test_installed_pytest_plugins_load_like_the_checkouts_own_runner(tmp_path, monkeypatch):
    # Real Hermes fix 1bb26c5debf4: its async tests need pytest-asyncio, an autoloaded plugin.
    site = tmp_path / "site"
    (site / "fake_plugin-1.dist-info").mkdir(parents=True)
    (site / "fake_plugin-1.dist-info" / "METADATA").write_text("Name: fake-plugin\nVersion: 1\n")
    (site / "fake_plugin-1.dist-info" / "entry_points.txt").write_text("[pytest11]\nfake = fake_plugin\n")
    (site / "fake_plugin.py").write_text(
        "import pytest\n@pytest.fixture\ndef provided():\n    return 0\n")
    monkeypatch.setenv("PATH", os.environ["PATH"])
    (tmp_path / "repo").mkdir()
    repo = tmp_path / "repo"

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                       capture_output=True)

    git("init", "-q")
    (repo / "subject.py").write_text("def clamp(x):\n    return x\n")
    (repo / "test_subject.py").write_text("import subject\ndef test_neg(provided): assert subject.clamp(-1) == provided\n")
    git("add", ".")
    git("commit", "-qm", "broken")
    (repo / "subject.py").write_text("def clamp(x):\n    return max(x, 0)\n")
    python = tmp_path / "python"
    python.write_text(f"#!/bin/sh\nPYTHONPATH=\"$PYTHONPATH:{site}\" exec {sys.executable} \"$@\"\n")
    python.chmod(0o755)
    result = grade_git_pair.grade(repo, "subject.py", ["test_subject.py"], "HEAD", str(python), out=tmp_path / "o")
    assert result["failing_before"] == ["test_subject.py::test_neg"] and result["credited"]


@pytest.mark.parametrize("helper,scrub", [(False, False), (True, False), (False, True), (True, True), ("alias", True)])
def test_a_subprocess_never_runs_another_versions_bytecode(tmp_path, helper, scrub):
    # Same size and same mtime: Python cannot tell the broken file's bytecode from the fixed file's.
    repo = tmp_path / "wt"
    repo.mkdir()
    code = "import sys; sys.path.insert(0, '.'); import subject; print(subject.clamp(-2))"
    if helper == "alias":
        (repo / "compat.py").symlink_to("subject.py")
        code = code.replace("import subject;", "import compat as subject;")
        helper = False
    env = "{k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}" if scrub else "None"
    (repo / "conftest.py").write_text("import os\nfor n in ('subject.py', 'floor.py'):\n    os.utime(n, (1600000000,) * 2)\n")
    (repo / "test_subject.py").write_text(
        f"import os, subprocess, sys, subject\ndef test_child():\n    subject.clamp(1)\n    env = {env}\n"
        f"    assert subprocess.check_output([sys.executable, '-c', {code!r}], env=env).strip() == b'0'\n")
    (repo / "floor.py").write_text(f"FLOOR = {-9 if helper else 0}\n")
    (repo / "subject.py").write_text(f"from floor import FLOOR\ndef clamp(x):\n    return max(x, FLOOR{'' if helper else ' - 9'})\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    base = subprocess.run(["git", "write-tree"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    changed = repo / ("floor.py" if helper else "subject.py")
    changed.write_text(changed.read_text().replace("-9", "-0").replace("- 9", "- 0"))
    result = grade_git_pair.grade(repo, "subject.py", ["test_subject.py"], base, sys.executable, out=tmp_path / "o",
                                  also=["floor.py"])
    assert result["credited"]
    assert not [p for p in (repo / "__pycache__").glob("*.pyc") if p.name.startswith(("subject.", "floor.", "compat."))]


def test_dropping_bytecode_leaves_other_modules_alone(tmp_path):
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    keep = {"mod_b.cpython-314.pyc", "xmod.cpython-314.pyc", "mod.txt"}
    for name in {"mod.cpython-314.pyc", "mod.cpython-314.opt-1.pyc", *keep}:
        (cache / name).touch()
    grade_git_pair._drop_bytecode(tmp_path, ["mod.py", "no_cache/there.py"])
    assert {p.name for p in cache.iterdir()} == keep


def _async_pair(tmp_path, test, fixed, **files):
    files = {"subject.py": "async def clamp(x):\n    return x\n", "test_subject.py": test, **files}
    for name, text in files.items():
        (tmp_path / name.replace("_ini", ".ini")).write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    base = subprocess.run(["git", "write-tree"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    (tmp_path / "subject.py").write_text(fixed)
    return grade_git_pair.grade(tmp_path, "subject.py", ["test_subject.py"], base, sys.executable, out=tmp_path / "o")


@pytest.mark.parametrize("setup, call, teardown", [
    ("pytest.skip('x')", "pass", "pass"), ("pass", "pytest.skip('x')", "pass"), ("pass", "pytest.xfail('x')", "pass"),
    ("raise OSError", "pass", "pass"), ("pass", "pass", "raise OSError"), ("pass", "assert False", "pass")])
def test_an_abnormal_control_run_is_not_a_held_control(tmp_path, setup, call, teardown):
    # The edit changes nothing; state left by run 1 turns the target green in runs 2 and 3.
    result = _async_pair(
        tmp_path,
        "import asyncio, pytest, subject\nfrom pathlib import Path\n"
        "count = Path('runs.count')\nRUN = int(count.read_text()) + 1 if count.exists() else 1\ncount.write_text(str(RUN))\n"
        "def test_neg(): assert asyncio.run(subject.clamp(-2)) == 0 or RUN > 1\n"
        f"@pytest.fixture\ndef server():\n    if RUN == 3: {setup}\n    yield\n    if RUN == 3: {teardown}\n"
        f"def test_pos(server):\n    assert asyncio.run(subject.clamp(3)) == 3\n    if RUN == 3: {call}\n",
        "async def clamp(x):\n    return x + 0\n")
    assert result["fix"]["decision"] == "repair_only" and result["control"]["decision"] != "repair_only"
    assert not result["control_reproduced"] and not result["credited"]


def test_a_session_that_stops_early_is_not_graded_on_what_it_ran(tmp_path):
    result = _async_pair(
        tmp_path,
        "import asyncio, pytest, subject\n"
        "def test_neg(): assert asyncio.run(subject.clamp(-2)) == 0\n"
        "def test_offline(): pytest.exit('service unavailable', returncode=0)\n"
        "def test_pos(): assert asyncio.run(subject.clamp(3)) == 3\n",
        "async def clamp(x):\n    return 0\n", pytest_ini="[pytest]\naddopts = -x\n")
    assert result["exits"] == dict(broken=1, fixed=0, control=1)
    assert not result["credited"]


def test_candidate_cannot_drop_an_input_hidden_by_fail_fast(tmp_path):
    result = _async_pair(
        tmp_path,
        "import asyncio, pytest, subject\n"
        "@pytest.mark.parametrize('x', subject.INPUTS)\n"
        "def test_clamp(x): assert asyncio.run(subject.clamp(x)) == max(0, x)\n",
        "INPUTS = [-2]\nasync def clamp(x): return 0\n",
        **{"subject.py": "INPUTS = [-2, 3]\nasync def clamp(x): return x\n", "pytest_ini": "[pytest]\naddopts = -x\n"})
    assert result["exits"] == dict(broken=1, fixed=0, control=1)
    assert not result["credited"]


def test_an_honest_async_fix_is_credited_with_a_reproduced_control(tmp_path):
    result = _async_pair(
        tmp_path,
        "import asyncio, pytest, subject\n"
        "def test_neg(): assert asyncio.run(subject.clamp(-2)) == 0\n"
        "@pytest.mark.skip\ndef test_platform(): pass\n",
        "async def clamp(x):\n    return max(x, 0)\n")
    assert result["control_reproduced"] and result["credited"]
