import json
from copy import deepcopy
from hashlib import sha256
from itertools import product

import pytest

from evolution.verification.cli import main
from tests.verification.test_matched_baselines import WIN, panel as matched_panel

TEXTS = dict(
    learned=("Read CONTRIBUTING.md before any commit. Give the commit subject a type and a scope, keep it under "
             "seventy characters, and add one changelog line under Unreleased for every change a user can see."),
    unrelated=("Water the ferns on Monday and Friday mornings. Turn each clay container a quarter turn, keep the soil "
               "damp without soaking anything, and wipe dust from the broad leaves using soft cloth monthly."),
    reminder="Read CONTRIBUTING.md before you commit.")
ARMS = (*TEXTS, "absent")


def digest(text):
    return sha256(text.encode()).hexdigest()


IDS = {**{a: digest(t) for a, t in TEXTS.items()}, "absent": None}


def bundle(done, families=6, repeats=2):
    """done: families each arm completes. Unfinished tasks still pass their first variant."""
    plan = dict(tasks_sha256="a" * 64, grader_sha256="b" * 64, settings_sha256="c" * 64, base_sha256="e" * 64,
                arms=dict(IDS), terms=["CONTRIBUTING.md", "changelog"], learned_from=["seen"],
                families={f"f{i}": {f"t{i}": ["old", "new"]} for i in range(families)},
                repeats=repeats, max_requests=20, max_attempts=2, min_gain_points=10)
    rows = [dict(arm=a, task=f"t{i}", variant=v, repeat=r, attempts=[dict(
        run=f"{a}-{i}-{v}-{r}", loaded=[IDS[a]] if IDS[a] else [], base_sha256="e" * 64, settings_sha256="c" * 64,
        requests=5, passed=i < done[a] or v == "old")])
        for a, i, v, r in product(ARMS, range(families), ("old", "new"), range(repeats))]
    matched_plan, matched_results, gate = matched_panel(WIN)
    matched_plan["arms"]["candidate"] = gate["evolved_sha256"] = IDS["learned"]
    matched_plan["tasks_sha256"] = matched_results["tasks_sha256"] = "8" * 64
    matched_plan["scenarios"] = {"prior-" + k: v for k, v in matched_plan["scenarios"].items()}
    for row in matched_results["rows"]:
        row["task"] = "prior-" + row["task"]
        if row["arm"] == "candidate":
            row["artifact_sha256"] = IDS["learned"]
    return dict(plan=plan, texts=dict(TEXTS), matched_plan=matched_plan, matched_results=matched_results, gate=gate,
                results=dict(tasks_sha256="a" * 64, grader_sha256="b" * 64, rows=rows))


GOOD = dict(learned=6, unrelated=0, reminder=1, absent=0)


@pytest.fixture
def run(tmp_path, capsys):
    def write(name, value):
        path = tmp_path / f"{name}.json"
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return path

    def go(b, pin=None, report=None):
        gate = write("gate", b["gate"])
        matched_plan = write("matched_plan", {"gate_sha256": sha256(gate.read_bytes()).hexdigest(), **b["matched_plan"]})
        code = main(["matched-baselines", str(write("matched_results", b["matched_results"])), "--plan",
                     str(matched_plan), "--plan-sha256", sha256(matched_plan.read_bytes()).hexdigest(),
                     "--gate", str(gate)])
        assert code < 2
        matched = write("matched", {**json.loads(capsys.readouterr().out), **(report or {})})
        plan = write("plan", {"matched_sha256": sha256(matched.read_bytes()).hexdigest(), **b["plan"]})
        code = main(["content-placebo", str(write("results", b["results"])), "--plan", str(plan), "--plan-sha256",
                     pin or sha256(plan.read_bytes()).hexdigest(), "--texts", str(write("texts", b["texts"])),
                     "--matched-plan", str(matched_plan), "--matched", str(matched)])
        out, err = capsys.readouterr()
        return code, json.loads(out) if code < 2 else err
    return go


def test_content_beats_all_three_controls(run):
    code, got = run(bundle(GOOD))
    assert (code, got["decision"], got["reasons"]) == (0, "content_supported", [])
    assert got["against"]["unrelated"] == {"gain_points": 100.0, "p_value": 1 / 64, "shown": True}
    assert got["requests"] == dict.fromkeys(ARMS, 120)


@pytest.mark.parametrize("arm", ["unrelated", "reminder", "absent"])
@pytest.mark.parametrize("done", [2, 6])
def test_a_control_that_explains_the_gain_holds(run, arm, done):
    code, got = run(bundle({**GOOD, arm: done}))
    assert (code, got["decision"], got["reasons"]) == (1, "hold", [f"gain over {arm} not shown"])


def test_significant_but_small_gain_holds(run):
    b = bundle(dict(learned=6, unrelated=0, reminder=0, absent=0), families=60)
    assert run(b)[1]["against"]["absent"]["gain_points"] == 10.0
    assert run(b)[0] == 0
    b["plan"]["min_gain_points"] = 11
    assert run(b)[1]["reasons"] == [f"gain over {a} not shown" for a in ARMS[1:]]


def test_more_tasks_in_one_family_are_not_more_evidence(run):
    b = bundle(GOOD)
    b["plan"]["families"]["f0"]["t5"] = b["plan"]["families"].pop("f5")["t5"]
    code, got = run(b)
    assert (code, got["families"], got["against"]["absent"]["p_value"]) == (0, 5, 1 / 32)


def test_a_repeat_counts_only_when_all_variants_pass(run):
    b = bundle(GOOD)
    for row in b["results"]["rows"]:
        if row["arm"] == "learned" and row["variant"] == "new" and row["repeat"] == 0:
            row["attempts"][0]["passed"] = False
    assert run(b)[1]["against"]["absent"]["gain_points"] == 50.0


def test_matched_hold_still_stands(run):
    b = bundle(GOOD)
    b["gate"]["status"] = "not_improved"
    assert run(b)[1]["reasons"] == ["matched baselines: hold"]
    b["results"]["rows"][0]["attempts"][0]["passed"] = None
    assert run(b)[1]["decision"] == "hold"


def retry(b, arm, count, passed=None):
    """Put an unscored attempt before the recorded one."""
    rows = [r for r in b["results"]["rows"] if r["arm"] == arm and r["variant"] == "new" and r["repeat"] == 0]
    for row in rows[:count]:
        first = row["attempts"][0]
        row["attempts"].insert(0, {**first, "run": first["run"] + "-lost", "passed": passed})
    return b


def test_retries_are_counted_against_the_learned_text(run):
    code, got = run(retry(bundle(GOOD, repeats=4), "learned", 1))
    assert (code, got["retried_rows"]["learned"], got["requests"]["learned"]) == (0, 1, 245)
    b = bundle(GOOD, repeats=1)
    code, got = run(retry(b, "learned", 6))
    assert (code, got["decision"]) == (1, "unknown")
    assert got["reasons"] == [f"gain over {a} depends on retried rows" for a in ARMS[1:]]
    code, got = run(retry(bundle(GOOD, repeats=1), "unrelated", 6))
    assert (code, got["reasons"]) == (1, ["gain over unrelated depends on retried rows"])


@pytest.mark.parametrize("arm", ARMS)
def test_unscored_row_is_unknown(run, arm):
    b = bundle(GOOD)
    next(r for r in b["results"]["rows"] if r["arm"] == arm)["attempts"][0]["passed"] = None
    code, got = run(b)
    assert (code, got["decision"], got["unscored_rows"][arm]) == (1, "unknown", 1)


def text(arm, value):
    def edit(b):
        b["texts"][arm], new = value, digest(value)
        b["plan"]["arms"][arm] = new
        for row in b["results"]["rows"]:
            if row["arm"] == arm:
                row["attempts"][0]["loaded"] = [new]
    return edit


def attempt(arm="absent", **change):
    def edit(b):
        next(r for r in b["results"]["rows"] if r["arm"] == arm)["attempts"][0].update(change)
    return edit


def planned(**change):
    return lambda b: b["plan"].update(change)


U, L = TEXTS["unrelated"], TEXTS["learned"]
COPIED = " ".join(L.split()[6:16])  # ten words of the lesson without a key term
def reuse_one_task(b):
    members = b["plan"]["families"]["f0"]
    members["prior-t0"] = members.pop("t0")
    for row in b["results"]["rows"]:
        if row["task"] == "t0":
            row["task"] = "prior-t0"


FAULTS = {
    "matched task replayed": (reuse_one_task, "fresh tasks"),
    "matched panel renamed": (lambda b: [b[k].update(tasks_sha256="8" * 64) for k in ("plan", "results")], "fresh tasks"),
    "learned skill left in the no-skill home": (attempt(loaded=[IDS["learned"]]), "loaded other skills"),
    "learned skill beside the unrelated one": (attempt("unrelated", loaded=[IDS["unrelated"], IDS["learned"]]), "loaded other skills"),
    "learned skill never loaded": (attempt("learned", loaded=[]), "loaded other skills"),
    "arm started from another home": (attempt(base_sha256="4" * 64), "another state"),
    "key term in unrelated text": (text("unrelated", U.replace("container", "changelog")), "contains a key term"),
    "unrelated text copies the lesson": (text("unrelated", COPIED + " " + " ".join(U.split()[10:]).replace("monthly", "every-fortnight")), "copies the learned"),
    "unrelated text too short": (text("unrelated", U.replace("container", "pot")), "within 2%"),
    "unrelated text padded with spaces": (text("unrelated", " ".join(U.split()[:20]).ljust(187) + "leaves."), "within 2%"),
    "reminder over a quarter of the lesson": (text("reminder", TEXTS["reminder"] + " It has the rules."), "one line"),
    "reminder on two lines": (text("reminder", "Read CONTRIBUTING.md\nfirst."), "one line"),
    "reminder over 30 words": (lambda b: [text(a, " ".join([b["texts"][a]] * 4))(b) for a in ("learned", "unrelated")]
                               + [text("reminder", TEXTS["reminder"] + " now" * 26)(b)], "one line"),
    "reminder names no key term": (text("reminder", "Follow the project rules."), "must name a key term"),
    "key term absent from the lesson": (planned(terms=["CONTRIBUTING.md", "pytest"]), "must occur"),
    "no key terms": (planned(terms=[]), "key terms"),
    "scored family used for learning": (planned(learned_from=["seen", "f2"]), "used for learning"),
    "text changed after planning": (lambda b: b["texts"].update(unrelated=U + "."), "not the planned one"),
    "two arms share a text": (lambda b: b["plan"]["arms"].update(unrelated=IDS["learned"]), "texts must differ"),
    "one run scored twice": (attempt(run="learned-0-old-0"), "reused"),
    "other settings": (attempt(settings_sha256="4" * 64), "other model settings"),
    "over the request budget": (attempt("learned", requests=21), "request budget"),
    "scored without a request": (attempt("learned", requests=0), "request budget"),
    "boolean request count": (attempt("learned", requests=True), "request budget"),
    "failure retried until it passed": (lambda b: retry(b, "learned", 1, False), "scored attempt was retried"),
    "extra attempt for one arm": (lambda b: retry(retry(b, "learned", 1), "learned", 1), "attempt limit"),
    "no attempt": (lambda b: b["results"]["rows"][0].update(attempts=[]), "attempt limit"),
    "dropped row": (lambda b: b["results"]["rows"].pop(), "exactly the planned runs"),
    "extra repeat for one arm": (lambda b: b["results"]["rows"][0].update(repeat=2), "exactly the planned runs"),
    "score as a number": (attempt(passed=1), "true, false or null"),
    "four families": (lambda b: [b["plan"]["families"].pop(k) for k in ("f0", "f1")], "fewer than five"),
    "task in two families": (lambda b: b["plan"]["families"]["f0"].update(t1=["old", "new"]), "distinct"),
    "other task set": (lambda b: b["results"].update(tasks_sha256="4" * 64), "another task set"),
    "matched report on another grader": (planned(grader_sha256="4" * 64), "another grader"),
    "fourth text": (lambda b: b["texts"].update(extra="x"), "exactly the three skills"),
    "text not stripped": (text("unrelated", U + " "), "stripped body"),
    "extra plan field": (planned(note="x"), "plan has missing"),
    "malformed digest": (planned(base_sha256="E" * 64), "needs its digests"),
    "absent arm names a skill": (lambda b: b["plan"]["arms"].update(absent="4" * 64), "no skill for absent"),
    "unnamed family": (lambda b: b["plan"]["families"].update({" ": {"t9": ["old"]}}), "named task families"),
    "empty family": (lambda b: b["plan"]["families"].update(f9={}), "needs named tasks"),
    "learning families not stated": (planned(learned_from=[]), "families learned from"),
    "zero minimum gain": (planned(min_gain_points=0), "out of range"),
    "extra result field": (lambda b: b["results"].update(note="x"), "results have missing"),
    "extra row field": (lambda b: b["results"]["rows"][0].update(note="x"), "row has missing"),
    "extra attempt field": (attempt(note="x"), "attempt has missing"),
    "repeat as true": (lambda b: next(r for r in b["results"]["rows"] if r["repeat"] == 1).update(repeat=True), "unnamed"),
    "row counted twice": (lambda b: b["results"]["rows"].append({**b["results"]["rows"][0], "attempts": [
        {**b["results"]["rows"][0]["attempts"][0], "run": "second"}]}), "row is repeated"),
    "matched report pinned to another file": (planned(matched_sha256="4" * 64), "matched report digest"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_faulty_evidence_is_refused(run, name):
    b = deepcopy(bundle(GOOD))
    edit, why = FAULTS[name]
    edit(b)
    code, err = run(b)
    assert code == 2 and why in err


def test_matched_report_must_be_about_this_skill_and_plan(run):
    b = bundle(GOOD)
    text("learned", L.replace("seventy", "eighty"))(b)
    code, err = run(b)
    assert code == 2 and "another skill" in err
    code, err = run(bundle(GOOD), report=dict(plan_sha256="4" * 64))
    assert code == 2 and "another plan" in err
    code, err = run(bundle(GOOD), report=dict(decision="maybe"))
    assert code == 2 and "no decision" in err


def test_plan_is_pinned(run):
    code, err = run(bundle(GOOD), pin="0" * 64)
    assert code == 2 and "plan digest" in err
