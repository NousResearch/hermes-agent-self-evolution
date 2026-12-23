import shutil
import sys

import pytest

from evolution.verification import repair_edits


def test_explicit_compile_cache_is_distinguished_but_still_refused(tmp_path):
    import os
    import subprocess
    import sys

    base, work = tmp_path / "base", tmp_path / "work"
    (base / "agent").mkdir(parents=True)
    (base / "agent/a.py").write_text("old = True")
    shutil.copytree(base, work)
    (work / "agent/a.py").write_text("new = True")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPYCACHEPREFIX", None)
    cmd = [sys.executable, "-m", "py_compile", "agent/a.py"]
    subprocess.run(cmd, env=env, cwd=work, check=True)
    (work / "note.pyc").touch()
    assert repair_edits.collect(work, base) == {
        "eligible": False, "count": 3, "rejected": {"cache_path": 1, "outside": 1},
    }
    shutil.rmtree(work / "agent/__pycache__")
    (work / "note.pyc").unlink()
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "cache")
    subprocess.run(cmd, env=env, cwd=work, check=True)
    assert repair_edits.collect(work, base)["eligible"]


def test_partial_repair_never_leaves_a_refused_workspace(tmp_path):
    base = tmp_path / "base"
    work = tmp_path / "work"
    (base / "agent").mkdir(parents=True)
    for name in ("a.py", "b.py", "c.py"):
        (base / "agent" / name).write_bytes(b"old")
    shutil.copytree(base, work)
    (work / "agent/a.py").write_bytes(b"new\r\n")
    assert repair_edits.collect(work, base) == {
        "eligible": True, "count": 1, "patches": {"agent/a.py": "new\r\n"},
    }
    (work / "agent/b.py").unlink()
    (work / "agent/c.py").unlink()
    (work / "agent/c.py").symlink_to(base / "agent/c.py")
    (work / "agent/new.py").touch()
    (work / "private note").write_text("never export")
    assert repair_edits.collect(work, base) == {
        "eligible": False, "count": 5,
        "rejected": {"deleted": 1, "new": 1, "link": 1, "outside": 1},
    }

@pytest.mark.skipif(sys.platform == "win32", reason="asserts POSIX mode bits; Windows files are 0o666 regardless")
def test_final_tree_not_git_state_and_invalid_content_is_counted(tmp_path, monkeypatch):
    base = tmp_path / "base"
    work = tmp_path / "work"
    (base / "agent").mkdir(parents=True)
    for name in ("a.py", "b.py", "c.py"):
        (base / "agent" / name).write_bytes(b"old")
    shutil.copytree(base, work)
    (work / ".git").mkdir()
    (work / ".git/HEAD").write_text("not a baseline")
    assert repair_edits.collect(work, base) == {
        "eligible": False, "count": 0, "rejected": {"unchanged": 1},
    }
    (work / "agent/a.py").write_bytes(b"\xff")
    (work / "agent/b.py").chmod(0o755)
    (work / "agent/c.py").write_bytes(b"x" * 1_000_001)
    assert repair_edits.collect(work, base) == {
        "eligible": False, "count": 3,
        "rejected": {"encoding": 1, "mode": 1, "oversize": 1},
    }
