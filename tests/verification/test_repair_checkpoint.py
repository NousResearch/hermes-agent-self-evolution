import json
import shutil

import pytest

from evolution.verification.repair_checkpoint import capture, recover


def test_recover_whole_edit_after_worker_exit(tmp_path):
    base, work, store = (tmp_path / p for p in ("base", "work", "private"))
    (base / "agent").mkdir(parents=True)
    for name in ("a.py", "b.py", "other.py"):
        (base / "agent" / name).write_text("pass")
    shutil.copytree(base, work)
    edits = {"agent/a.py": "flag = True\r\n", "agent/b.py": "import flag"}
    for name, text in edits.items():
        (work / name).write_bytes(text.encode())
    first = capture(work, base, store, step=7)
    again = capture(work, base, store, step=9)
    assert first["sha256"] == again["sha256"] and again["step"] == 9
    assert len(list(store.iterdir())) == 1 and "flag" not in json.dumps(first)
    blob = next(store.iterdir())
    assert not blob.stat().st_mode & 0o077
    (work / "agent/a.py").write_text("changed")
    second = capture(work, base, store, step=10)
    assert second["sha256"] != first["sha256"]
    (work / "stray").write_text("private")
    denied = capture(work, base, store, step=11)
    assert denied["rejected"] == {"outside": 1} and "sha256" not in denied
    assert len(list(store.iterdir())) == 2
    shutil.rmtree(work)
    assert recover(base, store, first["sha256"]) == edits
    blob.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        recover(base, store, first["sha256"])
    (base / "agent/other.py").write_text("drift")
    with pytest.raises(ValueError):
        recover(base, store, second["sha256"])


def test_no_candidate_on_unchanged_or_overlapping_paths(tmp_path):
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    (base / "a").write_text("a")
    shutil.copytree(base, work)
    assert capture(work, base, tmp_path / "store", step=1)["rejected"] == {"unchanged": 1}
    with pytest.raises(ValueError):
        capture(work, base, work / "store", step=1)
    with pytest.raises(ValueError):
        recover(base, tmp_path, "../a")
