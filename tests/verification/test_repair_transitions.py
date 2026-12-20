import json
import shutil

import pytest

from evolution.verification.repair_checkpoint import capture


def test_content_transitions_and_partial_visibility(tmp_path):
    from evolution.verification.repair_transitions import transitions

    base, work, store = (tmp_path / p for p in ("base", "work", "private"))
    (base / "agent").mkdir(parents=True)
    for name in ("a.py", "b.py"):
        (base / "agent" / name).write_bytes(b"original")
    shutil.copytree(base, work)
    rows = []
    a, b = work / "agent/a.py", work / "agent/b.py"
    for step, value in enumerate(("original", "secret", "secret", "other", "secret", "original")):
        a.write_bytes(value.encode())
        rows.append(capture(work, base, store, step=step))
    a.write_bytes(b"secret")
    b.write_bytes(b"changed")
    rows.append(capture(work, base, store, step=6))
    b.unlink()
    rows.append(capture(work, base, store, step=7))
    b.write_bytes(b"changed")
    for step in (8, 10, 11):
        rows.append(capture(work, base, store, step=step))
    result = transitions(base, store, rows)
    assert [r["event"] for r in result] == [
        "initial", "new", "repeat", "new", "return", "restore", "new",
        "unobserved", "unknown", "unknown", "repeat",
    ]
    assert [r["changed_files"] for r in result] == [None, 1, 0, 1, 1, 1, 2, None, None, None, 0]
    assert not any(s in json.dumps(result) for s in ("secret", "a.py", rows[1]["sha256"]))


def test_rejects_reordered_forged_and_corrupt_receipts(tmp_path):
    from evolution.verification.repair_transitions import transitions

    base, work, store = (tmp_path / p for p in ("base", "work", "private"))
    (base / "agent").mkdir(parents=True)
    (base / "agent/a.py").write_bytes(b"original")
    shutil.copytree(base, work)
    (work / "agent/a.py").write_bytes(b"changed")
    r = capture(work, base, store, step=1)
    for rows in ([r, r], [dict(r, step=True)], [dict(r, count=2)],
                 [dict(r, eligible=False)], [dict(r, rejected={"unchanged": 1})], []):
        with pytest.raises(ValueError):
            transitions(base, store, rows)
    (store / r["sha256"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="content changed"):
        transitions(base, store, [r])
