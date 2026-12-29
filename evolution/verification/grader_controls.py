"""Opt-in, before any paid run: can this grader fail an answer with a missing row or two rows swapped?

  python -m evolution.verification.grader_controls controls.json --plan plan.json --grader FILE -- CMD...

CMD must run FILE, the grader whose digest the plan pins. It is called once per answer as `CMD... TASK VARIANT`
with the answer on standard input, and prints true or false. Name every other file the verdict depends on with
--helper FILE (repeatable) to have later campaign commands refuse if one changed. Runs no model. Exit codes: 0 every bad answer failed
and every good one passed; 1 hold; 2 refused.
"""
import argparse
import json
import re
from decimal import Decimal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from .attempt_ledger import _unique
from .content_placebo import _names, check_placebo_plan
from .matched_baselines import need

SCOPE = "listed answers and single-row edits only; not proof that the grader is right"
CELL = {"good", "header", "notice", "bad"}
FIELD_SCOPE = "listed answers and selected row or field edits only; not proof that the grader is right"
EDITS = ("rows", "order", "fields")


def _invalid_number(_):
    raise ValueError("expected standard JSON numbers")


def _equal_json(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal_json(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal_json(x, y) for x, y in zip(a, b))
    return a == b


def _field_edits(good):
    decoder = json.JSONDecoder(object_pairs_hook=_unique, parse_float=Decimal, parse_constant=_invalid_number)
    accepted = [decoder.decode(answer) for answer in good]
    need(all(isinstance(obj, dict) for obj in accepted), "fields requires JSON objects")
    source = good[0]
    # Decode the full object first. At this point the delimiters are known to be
    # valid; scan only to preserve literal values, escapes and numeric precision.
    start = source.index("{") + 1
    spans = []
    space = re.compile(r"\s*")
    for i in range(len(accepted[0])):
        if i:
            start = source.index(",", spans[-1][1]) + 1
        _, colon = decoder.raw_decode(source, space.match(source, start).end())
        value = source.index(":", colon) + 1
        _, end = decoder.raw_decode(source, space.match(source, value).end())
        spans.append((start, end))
    for i, (start, end) in enumerate(spans):
        if i:
            start = spans[i - 1][1]
        elif len(spans) > 1:
            end = spans[1][0]
        changed = source[:start] + source[end:]
        parsed = decoder.decode(changed)
        if not any(_equal_json(parsed, obj) for obj in accepted):
            yield f"field {i + 1} missing", changed


def edits(answer, header, notice):
    """Drop each row once and swap each pair of neighbouring rows once. Blank and header lines stay."""
    lines = answer.split("\n")
    at = [i for i, line in enumerate(lines) if i >= header and line.strip()]
    if "rows" in notice:
        for n, i in enumerate(at, 1):
            yield f"row {n} missing", "\n".join(lines[:i] + lines[i + 1:])
    if "order" in notice:
        for n, (i, j) in enumerate(zip(at, at[1:]), 1):
            new = list(lines)
            new[i], new[j] = new[j], new[i]
            yield f"rows {n} and {n + 1} swapped", "\n".join(new)


def bad_answers(cell):
    """{label: answer} for one task variant. An edit that is itself a listed good answer is no fault."""
    need(isinstance(cell, dict) and set(cell) == CELL, "control has missing or extra fields")
    good = cell["good"]
    need(isinstance(good, list) and good and all(isinstance(x, str) for x in good) and len(set(good)) == len(good),
         "good must list distinct accepted answers")
    need(type(cell["header"]) is int and cell["header"] >= 0, "header must be a line count")
    need(_names(cell["notice"]) and set(cell["notice"]) <= set(EDITS), f"notice may only name {EDITS}")
    need(isinstance(cell["bad"], dict) and all(isinstance(x, str) for x in cell["bad"].values()),
         "bad must map labels to answers")
    need(not set(cell["bad"].values()) & set(cell["good"]), "one answer is listed as both good and bad")
    found = {f"listed: {k}": v for k, v in cell["bad"].items()}
    for kind in cell["notice"]:
        if kind == "fields":
            need(cell["header"] == 0, "fields requires header 0")
            new = dict(_field_edits(good))
        else:
            new = {k: v for k, v in edits(good[0], cell["header"], [kind]) if v not in good}
        need(new, f"no {kind} edit can be made from the first good answer")
        found.update(new)
    need(found, "a control needs at least one bad answer")
    return found


def grade(command, task, variant, answer, timeout):
    done = subprocess.run([*command, task, variant], input=answer.encode(), stdout=subprocess.PIPE, timeout=timeout)
    verdict = done.stdout.strip()
    # A crash is not a failed answer: it would make a broken grader look watchful.
    need(done.returncode == 0 and verdict in (b"true", b"false"), f"{task}/{variant}: grader gave no true or false")
    return verdict == b"true"


def run(plan, controls, command, timeout=60):
    tasks = check_placebo_plan(plan)
    need(isinstance(controls, dict) and controls.keys() == tasks.keys()
         and all(isinstance(controls[t], dict) and controls[t].keys() == set(vs) for t, vs in tasks.items()),
         "controls must cover exactly the planned tasks and variants")
    cells = [(t, v, controls[t][v], bad_answers(controls[t][v])) for t, vs in tasks.items() for v in vs]
    missed, rejected, runs = [], [], 0
    for task, variant, cell, bad in cells:
        for n, answer in enumerate(cell["good"], 1):
            if not grade(command, task, variant, answer, timeout):
                rejected.append([task, variant, f"good {n}"])
        missed += [[task, variant, label] for label, answer in bad.items() if grade(command, task, variant, answer, timeout)]
        runs += len(cell["good"]) + len(bad)
    scope = FIELD_SCOPE if any("fields" in c["notice"] for _, _, c, _ in cells) else SCOPE
    return {"scope": scope, "decision": "hold" if missed or rejected else "sees_listed_faults", "grader_runs": runs,
            "missed": missed, "rejected": rejected, "covered": {t: sorted(vs) for t, vs in tasks.items()},
            **{k: plan[k] for k in ("tasks_sha256", "grader_sha256")}}


def file_digests(paths):
    return {str(Path(p).absolute()): sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def check_report(report, plan):
    """Refuse a stage whose grader was not shown to work on every planned task and variant."""
    need(isinstance(report, dict) and report.get("scope") in (SCOPE, FIELD_SCOPE), "not a grader control report")
    need(all(report.get(k) == plan[k] for k in ("tasks_sha256", "grader_sha256")),
         "grader controls used another task set or grader")
    need(report.get("covered") == {t: sorted(vs) for t, vs in check_placebo_plan(plan).items()},
         "grader controls do not cover the planned tasks and variants")
    need(report.get("decision") == "sees_listed_faults",
         f"grader controls hold: {[*(report.get('missed') or []), *(report.get('rejected') or [])][:3]}")
    if "files" in report:  # recorded only with --helper
        now = file_digests(report["files"])
        changed = [path for path, digest in report["files"].items() if now[path] != digest]
        need(not changed, f"changed since the grader controls ran: {changed}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.grader_controls", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("controls", type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--grader", required=True, help="the grader file, as written in CMD")
    p.add_argument("--helper", action="append", default=[], help="another file the grader's verdict depends on")
    p.add_argument("command", nargs="+", help="after --; prints true or false")
    a = p.parse_args(argv)
    try:
        plan, raw = json.loads(a.plan.read_bytes(), object_pairs_hook=_unique), a.controls.read_bytes()
        controls = json.loads(raw, object_pairs_hook=_unique)
        check_placebo_plan(plan)
        need(a.grader in a.command, "the command does not run the grader file")
        need(sha256(Path(a.grader).read_bytes()).hexdigest() == plan["grader_sha256"], "grader is not the planned one")
        files = file_digests([a.grader, *a.helper]) if a.helper else {}
        report = {**run(plan, controls, a.command), "controls_sha256": sha256(raw).hexdigest()}
        if files:
            need(file_digests(files) == files, "a grader file changed while the controls ran")
            report["files"] = files
        print(json.dumps(report, sort_keys=True))
        return int(report["decision"] == "hold")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, subprocess.TimeoutExpired) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
