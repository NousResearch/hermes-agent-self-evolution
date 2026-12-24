"""An extra run of the old skill separates recoveries and regressions from luck, without touching the verdict."""
import json
from copy import deepcopy
from hashlib import sha256
from itertools import product

import pytest

from evolution.verification.cli import main
from evolution.verification.matched_baselines import _beyond_noise
from tests.verification.test_matched_baselines import SKILLS, WIN, panel
from tests.verification.test_matched_costs import bill, costed

NEW = {"old_repeat", "repeat_sha256"}


def paint(rows, arm, passed):
    for row in rows:
        if row["arm"] == arm:
            row["passed"] = row["variant"] == "old" or row["task"] in passed


def again(results, passed, cost=2):
    """A second run of the current skill, with its own receipts when the panel is costed."""
    rows = [deepcopy(r) for r in results["rows"] if r["arm"] == "current"]
    ids = iter(range(10**7, 10**8))
    for row in rows:
        if "receipts" in row:
            row["receipts"] = [bill(ids, cost)]
    paint(rows, "current", passed)
    return dict(tasks_sha256=results["tasks_sha256"], grader_sha256=results["grader_sha256"], rows=rows)


def names(*numbers):
    return {f"t{i}" for i in numbers}


@pytest.fixture(params=["legacy", "costed"])
def made(request):
    return deepcopy(panel(WIN)) if request.param == "legacy" else costed(teach=0)


@pytest.fixture
def call(tmp_path, capsys):
    def go(plan, results, gate, repeat=None):
        files = {k: tmp_path / f"{k}.json" for k in ("gate", "plan", "results", "repeat")}
        files["gate"].write_text(json.dumps(gate))
        plan = {**plan, "gate_sha256": sha256(files["gate"].read_bytes()).hexdigest()}
        for key, value in (("plan", plan), ("results", results), ("repeat", repeat)):
            files[key].write_text(json.dumps(value))
        code = main(["matched-baselines", str(files["results"]), "--plan", str(files["plan"]), "--plan-sha256",
                     sha256(files["plan"].read_bytes()).hexdigest(), "--gate", str(files["gate"]),
                     *([] if repeat is None else ["--old-repeat", str(files["repeat"])])])
        out = capsys.readouterr().out
        return code, json.loads(out) if code < 2 else None
    return go


def test_equal_net_score_hides_a_trade(call, made):
    """Three fixed and three broken: the totals tie, and both changes exceed what the old skill does by itself."""
    plan, results, gate = made
    paint(results["rows"], "current", names(0, 1, 2))
    paint(results["rows"], "candidate", names(3, 4, 5))
    code, got = call(plan, results, gate, again(results, names(0, 1, 2)))
    part = got["old_repeat"]
    assert (code, got["decision"], got["complete"]["candidate"], got["complete"]["current"]) == (1, "hold", 3, 3)
    assert part["recovered"] == dict(scenarios=["t3", "t4", "t5"], noise=0, excess=3, p_value=1 / 27, beyond_noise=True)
    assert part["regressed"] == dict(scenarios=["t0", "t1", "t2"], noise=0, excess=3, p_value=1 / 27, beyond_noise=True)
    assert part["old_runs_differ"] == []


def test_changes_the_old_skill_makes_by_itself_are_noise(call, made):
    plan, results, gate = made
    paint(results["rows"], "current", names(0, 1, 2))
    paint(results["rows"], "candidate", names(3, 4, 5))
    part = call(plan, results, gate, again(results, names(3, 4, 5)))[1]["old_repeat"]
    for side in ("recovered", "regressed"):
        assert part[side] == dict(scenarios=[], noise=3, excess=-1.5, p_value=1, beyond_noise=False)
    assert part["old_runs_differ"] == [f"t{i}" for i in range(6)]


def test_exact_tail_and_which_run_is_odd():
    # recovered: a, b, c new only; d repeat only. P(X >= 3 of 4 at 1/3) = 9/81. regressed: x; y failed once before.
    got = _beyond_noise({"x", "y"}, {"d", "x"}, {"a", "b", "c", "y"})
    assert got["recovered"] == dict(scenarios=["a", "b", "c"], noise=1, excess=2.5, p_value=9 / 81, beyond_noise=False)
    assert got["regressed"] == dict(scenarios=["x"], noise=1, excess=0.5, p_value=5 / 9, beyond_noise=False)


def test_old_runs_are_interchangeable_and_excess_adds_up():
    cells = list(product((0, 1), repeat=3))
    for triple in product(cells, repeat=3):
        old, rep, new = ({i for i, c in enumerate(triple) if c[j]} for j in range(3))
        got = _beyond_noise(old, rep, new)
        assert got == _beyond_noise(rep, old, new)
        assert got["recovered"]["excess"] - got["regressed"]["excess"] == len(new) - (len(old) + len(rep)) / 2


@pytest.mark.parametrize("status", ["improved", "protected_veto"])
@pytest.mark.parametrize("done", [WIN, {**WIN, "absent": 6}])
@pytest.mark.parametrize("passed", [names(), names(0), names(0, 1, 2, 3, 4, 5)])
def test_verdict_and_every_other_field_are_unchanged(call, made, status, done, passed):
    plan, results, gate = made
    gate["status"] = status
    for arm in SKILLS:
        paint(results["rows"], arm, names(*range(done[arm])))
    code, plain = call(plan, results, gate)
    assert not NEW & set(plain)
    more, got = call(plan, results, gate, again(results, passed))
    assert (more, {k: v for k, v in got.items() if k not in NEW}) == (code, plain)
    assert NEW <= set(got)


def test_a_shown_regression_still_leaves_the_verdict_alone(call, made):
    """The candidate clears on count while breaking three scenarios the old skill passed twice."""
    plan, results, gate = made
    plan["scenarios"] = {f"t{i}": ["old"] for i in range(12)}
    first = {r["arm"]: r for r in results["rows"]}
    done = dict(candidate=names(*range(3, 12)), current=names(0, 1, 2), absent=names(0), handwritten=names(0))
    ids = iter(range(10**6, 10**7))
    results["rows"] = [{**deepcopy(first[a]), "task": t, "variant": "old", "passed": t in done[a],
                        **({"receipts": [bill(ids, 1)]} if "costs" in plan else {})} for a in SKILLS for t in plan["scenarios"]]
    repeat = again(results, set())
    for row in repeat["rows"]:
        row["passed"] = row["task"] in done["current"]
    code, got = call(plan, results, gate, repeat)
    assert got["old_repeat"]["regressed"]["beyond_noise"] and got["old_repeat"]["regressed"]["scenarios"] == ["t0", "t1", "t2"]
    assert (code, got["decision"], got["reasons"]) == (0, "clears", [])


def test_missing_scores_are_not_read_as_failures(call, made):
    plan, results, gate = made
    repeat = again(results, names(0))
    repeat["rows"][0]["passed"] = None
    code, got = call(plan, results, gate, repeat)
    assert (code, got["decision"]) == (0, "clears")
    assert (got["old_repeat"]["unscored_rows"], got["old_repeat"]["recovered"], got["old_repeat"]["regressed"]) == (1, None, None)
    # An unscored rival leaves the comparison of old and new intact.
    next(r for r in results["rows"] if r["arm"] == "absent")["passed"] = None
    code, got = call(plan, results, gate, again(results, names(0)))
    assert (code, got["decision"]) == (1, "unknown") and len(got["old_repeat"]["recovered"]["scenarios"]) == 4
    next(r for r in results["rows"] if r["arm"] == "candidate")["passed"] = None
    assert call(plan, results, gate, again(results, names(0)))[1]["old_repeat"]["recovered"] is None


@pytest.mark.parametrize("edit", [
    lambda r: r["rows"].pop(), lambda r: r["rows"].append(deepcopy(r["rows"][0])), lambda r: r["rows"].clear(),
    lambda r: r["rows"][0].update(arm="candidate", artifact_sha256=SKILLS["candidate"]),
    lambda r: r["rows"][0].update(artifact_sha256=SKILLS["candidate"]),
    lambda r: r["rows"][0].update(settings_sha256="4" * 64), lambda r: r["rows"][0].update(task="t9"),
    lambda r: r["rows"][0].update(passed=1), lambda r: r["rows"][0].update(note="x"),
    lambda r: r.update(tasks_sha256="4" * 64), lambda r: r.update(grader_sha256="4" * 64),
    lambda r: r.update(teaching={}), lambda r: r.pop("rows"), lambda r: r.update(rows=None),
])
def test_a_repeat_from_another_panel_is_refused(call, made, edit):
    plan, results, gate = made
    repeat = again(results, names(0))
    assert call(plan, results, gate, repeat)[0] == 0
    edit(repeat)
    assert call(plan, results, gate, repeat)[0] == 2


def test_repeat_is_billed_apart_and_cannot_be_a_copy(call):
    plan, results, gate = costed(teach=0)
    plain = call(plan, results, gate)[1]
    repeat = again(results, names(0))
    got = call(plan, results, gate, repeat)[1]
    assert got["old_repeat"]["cost"] == 24 and got["costs"] == plain["costs"]
    copy = {**repeat, "rows": [r for r in results["rows"] if r["arm"] == "current"]}
    assert call(plan, results, gate, copy)[0] == 2
    repeat["rows"][0]["receipts"] = []
    assert call(plan, results, gate, repeat)[0] == 2
