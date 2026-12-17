import json
import shutil

import pytest

from evolution.verification.repair_checkpoint import capture, recover, speculative_grade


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


@pytest.mark.parametrize("change", ["none", "patch", "contract", "refused", "corrupt"])
def test_only_matching_final_checkpoint_can_reuse_grade(tmp_path, change):
    from threading import Event

    base, work, store = (tmp_path / p for p in ("base", "work", "private"))
    (base / "agent").mkdir(parents=True)
    path = "agent/answer.py"
    (base / path).write_text("before")
    shutil.copytree(base, work)
    (work / path).write_text("first")
    first = capture(work, base, store, step=1)
    started, release = Event(), Event()
    calls = []

    def grade(edits, contract):
        calls.append((edits[path], contract))
        started.set()
        assert release.wait(5)
        return calls[-1]

    contract = "a" * 64
    with speculative_grade(base, store, first, contract, grade) as finish:
        try:
            assert started.wait(5)
            if change == "patch":
                (work / path).write_text("second")
            if change == "refused":
                (work / "stray").touch()
            final = capture(work, base, store, step=2)
            if change == "contract":
                contract = "b" * 64
            if change == "corrupt":
                (store / first["sha256"]).write_bytes(b"changed")
        finally:
            release.set()
        if change in ("corrupt", "refused"):
            with pytest.raises(ValueError):
                finish(final, contract)
        else:
            result = finish(final, contract)
            assert result == ((work / path).read_text(), contract)
            assert len(calls) == (1 if change == "none" else 2)


def test_stale_grader_failure_is_not_the_final_outcome(tmp_path):
    base, work, store = (tmp_path / p for p in ("base", "work", "private"))
    (base / "agent").mkdir(parents=True)
    (base / "agent/a.py").write_text("before")
    shutil.copytree(base, work)
    (work / "agent/a.py").write_text("after")
    row = capture(work, base, store, step=1)

    def grade(edits, contract):
        if contract == "a" * 64:
            raise RuntimeError("grader failed")
        return edits

    with speculative_grade(base, store, row, "a" * 64, grade) as finish:
        assert finish(row, "b" * 64) == {"agent/a.py": "after"}
    with speculative_grade(base, store, row, "a" * 64, grade) as finish:
        with pytest.raises(RuntimeError, match="grader failed"):
            finish(row, "a" * 64)


def test_challenge_keeps_final_unless_an_earlier_primary_pass_strictly_improves(tmp_path):
    from evolution.verification import repair_checkpoint as cp

    base, work, store = (tmp_path / p for p in ("base", "work", "store"))
    (base / "agent").mkdir(parents=True)
    (base / "agent/a.py").write_text("base")
    shutil.copytree(base, work)
    history = []
    for step, value in enumerate(["broken", "better", "better", "mixed", "final"]):
        (work / "agent/a.py").write_text(value)
        history.append(capture(work, base, store, step=step))
    shutil.rmtree(work)
    seen = []

    def grade(edits, contract):
        assert contract == "a" * 64
        name = edits["agent/a.py"]
        seen.append(name)
        return {"required": name != "broken", "x": name != "final",
                "y": name not in ("better", "final"), "z": name != "mixed"}

    def select(rows):
        return cp.challenge_submission(base, store, rows[:-1], rows[-1], submitted=True,
                                       contract="a" * 64, required=["required"],
                                       probes=["x", "y", "z"], grade=grade)

    pick = select(history)
    assert pick == {"decision": "candidate_only", "step": 2, "sha256": history[2]["sha256"],
                    "contract": "a" * 64, "fixed": 1, "remaining": 1}
    assert seen == ["final", "mixed", "better", "broken"]
    assert select(history[3:])["step"] == 4  # fewer failures, but loses z
    assert select(history[1:3])["step"] == 2  # tied


def test_challenge_refuses_unauthorized_or_incomplete_comparisons(tmp_path):
    from evolution.verification.repair_checkpoint import challenge_submission

    base, work, store = (tmp_path / p for p in ("base", "work", "store"))
    (base / "agent").mkdir(parents=True)
    (base / "agent/a.py").write_text("base")
    shutil.copytree(base, work)
    (work / "agent/a.py").write_text("submitted")
    final = capture(work, base, store, step=3)
    opts = dict(submitted=True, contract="a" * 64, required=["required"], probes=["probe"])
    for change in ({"submitted": False}, {"probes": ["required"]}, {"contract": ""}):
        with pytest.raises(ValueError):
            challenge_submission(base, store, [], final, grade=pytest.fail, **(opts | change))
    for prior in ([final], [{"eligible": False}]):
        with pytest.raises(ValueError):
            challenge_submission(base, store, prior, final, grade=pytest.fail, **opts)
    for row in ({"required": True}, {"required": True, "probe": 1},
                {"required": False, "probe": True}):
        with pytest.raises(ValueError):
            challenge_submission(base, store, [], final, grade=lambda *_: row, **opts)
