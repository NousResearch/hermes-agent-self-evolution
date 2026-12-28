"""Record every run of a content-placebo panel when it starts, not when it succeeds.

  python -m evolution.verification.attempt_ledger new LEDGER --plan plan.json
  python -m evolution.verification.attempt_ledger run LEDGER --plan plan.json --arm A --task T --variant V --repeat N -- CMD...
  python -m evolution.verification.attempt_ledger results LEDGER --plan plan.json

`run` saves a start line, launches CMD once and saves the outcome CMD prints. Exit codes: 0 done,
1 the run left no usable outcome, 2 refused before launch or a broken ledger.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .content_placebo import ATTEMPT, check_placebo_plan
from .matched_baselines import _digest, _name, need

CELL = ("arm", "task", "variant", "repeat")
OUTCOME = ATTEMPT - {"run"}


def _unique(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def _outcome(x):
    need(isinstance(x, dict) and set(x) == OUTCOME, "outcome has missing or extra fields")
    need(isinstance(x["loaded"], list) and all(map(_digest, x["loaded"]))
         and _digest(x["base_sha256"]) and _digest(x["settings_sha256"]), "outcome needs its digests")
    need(type(x["requests"]) is int and x["requests"] >= 0, "requests must be a count")
    need(x["passed"] is None or type(x["passed"]) is bool, "passed must be true, false or null")
    return x


def read(raw, plan, plan_sha256):
    """Return {cell: [attempt, ...]} in start order. A start without an outcome stays unfinished."""
    tasks = check_placebo_plan(plan)
    need(plan.get("attempt_ledger") is True, "plan does not ask for an attempt ledger")
    # A line without its newline was never acknowledged: its run was not launched, or stays unfinished.
    lines = [json.loads(x, object_pairs_hook=_unique) for x in raw.split(b"\n")[:-1]]
    need(lines and lines[0] == {"n": 0, "plan_sha256": plan_sha256}, "ledger belongs to another plan")
    cells, runs, ended = {}, {}, set()
    for n, line in enumerate(lines[1:], 1):
        need(isinstance(line, dict) and type(line.get("n")) is int and line["n"] == n, "ledger line is missing or moved")
        if set(line) == {"n", "start", *CELL}:
            run, cell = line["start"], tuple(line[k] for k in CELL)
            need(_name(run) and run not in runs, "run is unnamed or reused")
            need(all(map(_name, cell[:3])) and cell[0] in plan["arms"] and cell[2] in tasks.get(cell[1], ())
                 and type(cell[3]) is int and 0 <= cell[3] < plan["repeats"], "run is not in the plan")
            runs[run] = {"run": run, "passed": None}
            cells.setdefault(cell, []).append(runs[run])
        else:
            run = line.pop("end", None)
            need(_name(run) and run in runs and run not in ended, "outcome without one open start")
            ended.add(run)
            runs[run].update(_outcome({k: v for k, v in line.items() if k != "n"}))
    return cells


def rows(cells):
    return [{**dict(zip(CELL, cell)), "attempts": attempts} for cell, attempts in cells.items()]


def check_complete(cells, results):
    """Refuse results that leave out, add, move or change any recorded run."""
    given = {}
    for row in results["rows"]:
        for i, one in enumerate(row["attempts"]):
            need(one["run"] not in given, "run is unnamed or reused")
            given[one["run"]] = tuple(row[k] for k in CELL), i, one
    known = {one["run"]: (cell, i, one) for cell, group in cells.items() for i, one in enumerate(group)}
    for what, runs in (("omit recorded runs", known.keys() - given), ("add unrecorded runs", given.keys() - known),
                       ("change recorded runs", {r for r in known.keys() & given if known[r] != given[r]})):
        need(not runs, f"results {what}: {len(runs)}, e.g. {min(runs, default=None)}")


def _append(path, plan, plan_sha256, line, admit=lambda cells: None):
    """Add one line under a lock and return only once it is on disk."""
    with open(path, "r+b") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        raw = fh.read()
        admit(read(raw, plan, plan_sha256))
        fh.seek(raw.rfind(b"\n") + 1)
        fh.truncate()  # drop a line cut short by a crash
        fh.write(json.dumps({"n": raw.count(b"\n"), **line}, sort_keys=True).encode() + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


def create(path, plan, plan_sha256):
    check_placebo_plan(plan)
    need(plan.get("attempt_ledger") is True, "plan does not ask for an attempt ledger")
    with open(path, "xb") as fh:  # never restart an existing record
        fh.write(json.dumps({"n": 0, "plan_sha256": plan_sha256}).encode() + b"\n")
        fh.flush()
        os.fsync(fh.fileno())
    folder = os.open(Path(path).absolute().parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def run(path, plan, plan_sha256, cell, command):
    """Launch once. Return the run ID and whether an outcome was saved."""
    def admit(cells):
        past = cells.get(tuple(cell[k] for k in CELL), [])
        need(all(one["passed"] is None for one in past), "this run already has a score; a scored run is final")
        need(len(past) < plan["max_attempts"], "attempt limit reached")

    name = uuid4().hex
    start = {"start": name, **cell}
    # Check the new start as a reader would before it is written.
    header = json.dumps({"n": 0, "plan_sha256": plan_sha256}) + "\n" + json.dumps({"n": 1, **start}) + "\n"
    read(header.encode(), plan, plan_sha256)
    # Share the lock with the command so losing the recorder alone cannot release it.
    # Keep lock files: unlinking one could split contenders across two inodes.
    key = json.dumps([cell[k] for k in CELL]).encode()
    folder = Path(str(Path(path).resolve()) + ".locks")
    folder.mkdir(exist_ok=True)
    with (folder / sha256(key).hexdigest()).open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("this cell is already running") from exc
        return _record(path, plan, plan_sha256, start, admit, command, lock.fileno())


def _record(path, plan, plan_sha256, start, admit, command, lock_fd):
    name = start["start"]
    _append(path, plan, plan_sha256, start, admit)
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, pass_fds=(lock_fd,),
                              env={**os.environ, "ATTEMPT_RUN": name})
        outcome = _outcome(json.loads(done.stdout, object_pairs_hook=_unique))
        if done.returncode and outcome["passed"] is True:
            # Preserve usage but do not credit a pass contradicted by the exit status.
            outcome["passed"] = None
    except (OSError, ValueError, RecursionError) as exc:
        print(f"unfinished run {name}: {exc}", file=sys.stderr)
        return name, False
    _append(path, plan, plan_sha256, {"end": name, **outcome})
    return name, True


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.attempt_ledger", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("new", "run", "results"):
        s = sub.add_parser(name)
        s.add_argument("ledger")
        s.add_argument("--plan", required=True)
    s = sub.choices["run"]
    for key in CELL:
        s.add_argument(f"--{key}", required=True, type=int if key == "repeat" else str)
    s.add_argument("command", nargs="+", help="after --; prints one JSON outcome")
    a = p.parse_args(argv)
    try:
        raw = Path(a.plan).read_bytes()
        plan, digest = json.loads(raw, object_pairs_hook=_unique), sha256(raw).hexdigest()
        if a.cmd == "new":
            create(a.ledger, plan, digest)
        elif a.cmd == "run":
            name, saved = run(a.ledger, plan, digest, {k: getattr(a, k) for k in CELL}, a.command)
            print(json.dumps({"run": name, "saved": saved}))
            return int(not saved)
        else:
            cells = read(Path(a.ledger).read_bytes(), plan, digest)
            print(json.dumps({**{k: plan[k] for k in ("tasks_sha256", "grader_sha256")}, "rows": rows(cells)}))
        return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
