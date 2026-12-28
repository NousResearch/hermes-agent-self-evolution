import json
import select
import subprocess
import sys
from hashlib import sha256

import pytest

from evolution.verification.attempt_ledger import main as ledger_main
from evolution.verification.cli import main
from tests.verification.test_content_placebo import ARMS, GOOD, IDS, bundle, run  # noqa: F401

CHILD = ("import json,sys; m,a,p=sys.argv[1:]; m=='crash' and sys.exit(1); print('oops' if m=='junk' else json.dumps("
         "dict(loaded=[a] if a else [],base_sha256='e'*64,settings_sha256='c'*64,requests=5,passed=None if m=='null' else p=='1')))")


@pytest.fixture
def panel(tmp_path, capsys):
    b = bundle(GOOD, repeats=1)
    for family in b["plan"]["families"].values():
        for task in family:
            family[task] = ["new"]
    paths = {k: tmp_path / f"{k}.json" for k in ("gate", "matched_plan", "matched_results", "matched", "texts", "plan", "results")}

    def pin(name):
        return sha256(paths[name].read_bytes()).hexdigest()

    paths["gate"].write_text(json.dumps(b["gate"]))
    b["matched_plan"]["gate_sha256"] = pin("gate")
    for name in ("matched_plan", "matched_results", "texts"):
        paths[name].write_text(json.dumps(b[name]))
    assert main(["matched-baselines", str(paths["matched_results"]), "--plan", str(paths["matched_plan"]),
                 "--plan-sha256", pin("matched_plan"), "--gate", str(paths["gate"])]) == 0
    paths["matched"].write_text(capsys.readouterr().out)
    b["plan"].update(matched_sha256=pin("matched"), attempt_ledger=True)
    paths["plan"].write_text(json.dumps(b["plan"]))

    class Panel:
        ledger, plan = tmp_path / "attempts.jsonl", paths["plan"]

        def do(self, cmd, *rest):
            return ledger_main([cmd, str(self.ledger), "--plan", str(self.plan), *rest])

        def launch(self, arm, i, mode="ok", passed=None, task=None):
            won = i < GOOD[arm] if passed is None else passed
            return self.do("run", "--arm", arm, "--task", task or f"t{i}", "--variant", "new", "--repeat", "0", "--",
                           sys.executable, "-Ic", CHILD, mode, IDS[arm] or "", str(int(won)))

        def finish(self, skip=()):
            for arm in ARMS:
                for i in range(6):
                    if (arm, i) not in skip:
                        assert self.launch(arm, i) == 0

        def results(self):
            capsys.readouterr()
            assert self.do("results") == 0
            return json.loads(capsys.readouterr().out)

        def score(self, results, attempts=True):
            paths["results"].write_text(json.dumps(results))
            capsys.readouterr()
            code = main(["content-placebo", str(paths["results"]), "--plan", str(self.plan), "--plan-sha256", pin("plan"),
                         "--texts", str(paths["texts"]), "--matched-plan", str(paths["matched_plan"]), "--matched",
                         str(paths["matched"]), *(["--attempts", str(self.ledger)] if attempts else [])])
            out, err = capsys.readouterr()
            return code, json.loads(out) if code < 2 else err

    p = Panel()
    assert p.do("new") == 0
    return p


def test_retry_waits_for_command_after_recorder_exit(panel):
    child = "import sys; print('ready', file=sys.stderr, flush=True); sys.stdin.read(1)"
    cmd = [sys.executable, "-m", "evolution.verification.attempt_ledger", "run", str(panel.ledger),
           "--plan", str(panel.plan), "--arm", "absent", "--task", "t0", "--variant", "new", "--repeat", "0",
           "--", sys.executable, "-Ic", child]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as recorder:
        try:
            assert select.select([recorder.stderr], [], [], 10)[0]
            assert recorder.stderr.readline().strip() == b"ready"
            recorder.terminate()
            recorder.wait(timeout=10)
            assert panel.launch("absent", 0) == 2
        finally:
            recorder.stdin.close()
        assert select.select([recorder.stderr], [], [], 10)[0]
        assert recorder.stderr.read() == b""
    assert panel.launch("absent", 0, passed=True) == 0
    attempts = panel.results()["rows"][0]["attempts"]
    assert [a["passed"] for a in attempts] == [None, True]


def test_overlapping_retry_cannot_displace_a_live_attempt(panel, monkeypatch):
    from evolution.verification import attempt_ledger
    append = attempt_ledger._append
    overlapping = []

    def paused(path, plan, digest, line, *args):
        if "end" in line:
            monkeypatch.setattr(attempt_ledger, "_append", append)
            overlapping.append(panel.launch("learned", 0))
        return append(path, plan, digest, line, *args)

    monkeypatch.setattr(attempt_ledger, "_append", paused)
    assert panel.launch("learned", 0, passed=False) == 0
    assert overlapping == [2]
    assert len(panel.results()["rows"][0]["attempts"]) == 1


def test_nonzero_failure_keeps_score_and_requests(panel):
    payload = dict(loaded=[], base_sha256="e" * 64, settings_sha256="c" * 64, requests=21, passed=False)
    assert panel.do("run", "--arm", "absent", "--task", "t0", "--variant", "new", "--repeat", "0", "--",
                    sys.executable, "-Ic", "import sys; print(sys.argv[1]); sys.exit(1)", json.dumps(payload)) == 0
    attempt = panel.results()["rows"][0]["attempts"][0]
    assert attempt["passed"] is False and attempt["requests"] == 21
    assert panel.launch("absent", 0) == 2


def test_complete_panel_is_supported_and_needs_its_ledger(panel):
    panel.finish()
    code, got = panel.score(panel.results())
    assert (code, got["decision"], got["unfinished_attempts"]) == (0, "content_supported", dict.fromkeys(ARMS, 0))
    assert "disagree about an attempt ledger" in panel.score(panel.results(), attempts=False)[1]


@pytest.mark.parametrize("mode, code", [("crash", 1), ("junk", 1), ("null", 0)])
def test_lost_runs_stay_on_record(panel, mode, code):
    assert [panel.launch("learned", i, mode) for i in range(2)] == [code] * 2
    panel.finish()
    full = panel.results()
    exit_code, got = panel.score(full)
    assert (exit_code, got["decision"], got["retried_rows"]["learned"]) == (1, "unknown", 2)
    assert got["unfinished_attempts"]["learned"] == 2 * code
    for row in full["rows"]:
        row["attempts"] = row["attempts"][-1:]
    assert "results omit recorded runs: 2" in panel.score(full)[1]


def test_start_is_saved_before_launch(panel):
    code = "import sys; sys.exit(b'start' not in open(sys.argv[1],'rb').read())"
    panel.do("run", "--arm", "absent", "--task", "t0", "--variant", "new", "--repeat", "0", "--", sys.executable, "-Ic",
             code + " or print('{}')", str(panel.ledger))
    lines = panel.ledger.read_text().splitlines()
    assert len(lines) == 2 and "start" in json.loads(lines[1])


def test_never_retried_loss_is_unknown(panel):
    panel.launch("absent", 0, "crash")
    panel.finish(skip=[("absent", 0)])
    assert panel.score(panel.results())[1]["reasons"] == ["unscored rows"]


def test_refused_launches_leave_no_line(panel, capsys):
    assert panel.launch("learned", 0, passed=False) == 0
    assert panel.launch("learned", 1, "crash") == panel.launch("learned", 1, "crash") == 1
    before = panel.ledger.read_bytes()
    capsys.readouterr()
    for i, task, why in ((0, None, "already has a score"), (1, None, "attempt limit"), (2, "other", "not in the plan")):
        assert panel.launch("learned", i, task=task) == 2
        assert why in capsys.readouterr().err
    assert panel.do("new") == 2
    panel.plan.write_text(panel.plan.read_text() + " ")
    assert panel.launch("learned", 2) == 2
    assert panel.ledger.read_bytes() == before


def test_half_written_line_is_dropped_on_continue(panel):
    panel.launch("absent", 0, "crash")
    with open(panel.ledger, "ab") as fh:
        fh.write(b'{"end": "ha')
    panel.finish()
    code, got = panel.score(panel.results())
    assert (code, got["unfinished_attempts"]["absent"]) == (0, 1)


@pytest.mark.parametrize("fault, why", [("score", "change recorded runs"), ("extra", "add unrecorded runs"),
                                       ("order", "change recorded runs"), ("line", "missing or moved")])
def test_results_must_match_the_ledger(panel, fault, why):
    panel.launch("absent", 0, "null")
    panel.launch("absent", 0, "null", task="t1")
    panel.finish()
    full = panel.results()
    attempts = next(r for r in full["rows"] if r["arm"] == "absent" and r["task"] == "t0")["attempts"]
    if fault == "score":
        attempts[-1]["passed"] = True
    elif fault == "extra":
        next(r for r in full["rows"] if r["arm"] == "learned")["attempts"].insert(0, {"run": "made-up", "passed": None})
    elif fault == "order":
        other = next(r for r in full["rows"] if r["arm"] == "absent" and r["task"] == "t1")["attempts"]
        attempts[0], other[0] = other[0], attempts[0]
    else:
        lines = panel.ledger.read_bytes().splitlines(True)
        panel.ledger.write_bytes(b"".join(lines[:1] + lines[2:]))
    code, err = panel.score(full)
    assert code == 2 and why in err


def test_plans_without_the_key_are_unchanged(run):  # noqa: F811
    b = bundle(GOOD)
    assert run(b)[0] == 0
    b["results"]["rows"][0]["attempts"].insert(0, {"run": "lost", "passed": None})
    assert "missing or extra fields" in run(b)[1]
    b["plan"]["attempt_ledger"] = False
    assert "must be true or left out" in run(b)[1]
