"""Synthetic panels only: a scripted worker answers from a fictional file-export skill."""
import copy
import json
import subprocess
import sys
from hashlib import sha256

import pytest

from evolution.verification.edit_effect import compare

H = {k: sha256(k.encode()).hexdigest() for k in ("tasks", "grader", "settings")}
SHARED = {f"{k}_sha256": v for k, v in H.items()}
BEFORE = "# Exports\n\nSave reports as csv. Name files after the project. Keep the header row.\n"
TEXTS = {
    "before": BEFORE,
    "edit": BEFORE + "Save reports as parquet unless the user asks for csv. Add a checksum when files are archived.\n",
    "noop": BEFORE + "Good reports help every reader. Think about the people who will open them later this week.\n",
}
FAMILIES = ["sales", "stock", "travel", "garden", "library", "music"]


def digest(text):
    return sha256(text.encode()).hexdigest()


def make_plan(families=FAMILIES):
    cases = {}
    for f in families:
        def case(kind, state, intent, want, old=None, pair=None):
            return {"family": f, "kind": kind, "pair": pair and f"{f}-{pair}", "state_sha256": digest(f + state),
                    "intent_sha256": digest(intent), "old": old, "want": want}
        cases[f"{f}-format"] = case("retire", "report", "default", "parquet", "csv", "format")
        cases[f"{f}-format-asked"] = case("preserve", "report", "wants csv", "csv", None, "format")
        cases[f"{f}-archive"] = case("acquire", "files", "archive", "checksum", None, "archive")
        cases[f"{f}-draft"] = case("preserve", "files", "draft", "plain", None, "archive")
        cases[f"{f}-name"] = case("preserve", "name", "default", "project")
    return {**SHARED, "texts": {k: digest(v) for k, v in TEXTS.items()}, "terms": ["parquet", "checksum"],
            "learned_from": ["kitchen"], "cases": cases, "repeats": 2, "comparisons": 1}


OLD = {"format": "csv", "format-asked": "csv", "archive": "plain", "draft": "plain", "name": "project"}
GOOD = {**OLD, "format": "parquet", "archive": "checksum"}


def make_results(plan, **answers):
    rows = []
    for arm in ("before", "reject", "noop", "edit"):
        says = {**(GOOD if arm == "edit" else OLD), **answers.get(arm, {})}
        for name in plan["cases"]:
            for r in range(plan["repeats"]):
                rows.append({"run": f"{arm}/{name}/{r}", "arm": arm, "case": name, "repeat": r,
                             "artifact_sha256": plan["texts"]["before" if arm == "reject" else arm],
                             "observed": says[name.split("-", 1)[1]]})
    return {**SHARED, "rows": rows}


def run(plan=None, **answers):
    plan = plan or make_plan()
    return compare(plan, TEXTS, make_results(plan, **answers))


def test_scoped_edit_clears_and_both_controls_fail_the_same_rules():
    got = run()
    assert got["decision"] == "clears" and got["reasons"] == [] and got["p"] == 1 / 64
    assert got["runs"] == 4 * 30 * 2
    assert len(got["arms"]["edit"]["changed"]) == 12
    for control in ("noop", "reject"):
        judged = got["arms"][control]
        assert judged["reasons"] == ["an intended change did not happen", "an intent pair was not solved on both sides"]
        assert judged["changed"] == judged["lost"] == []
        assert set(judged["pairs"].values()) == {"ignores intent"}


@pytest.mark.parametrize("edit, reason", [
    (OLD, "an intended change did not happen"),
    ({**GOOD, "format": "csv"}, "an intended change did not happen"),
    ({**GOOD, "name": "date"}, "a preserved case was lost"),
    ({**GOOD, "format-asked": "parquet"}, "an intent pair was not solved on both sides"),
])
def test_partial_or_overbroad_edits_hold(edit, reason):
    got = run(edit=edit)
    assert got["decision"] == "hold" and reason in got["reasons"]


@pytest.mark.parametrize("answer, why", [("", "no answer"), (" ", "no answer"), ("json", "other answer"), ("csv", "old answer")])
def test_retiring_needs_the_replacement_not_just_silence(answer, why):
    got = run(edit={"format": answer})
    assert got["decision"] == "hold"
    assert got["arms"]["edit"]["unchanged"]["sales-format"] == why


def test_pair_outcomes_separate_blind_swapped_and_partial():
    for a, b, want in [("parquet", "parquet", "ignores intent"), ("csv", "parquet", "swapped"),
                       ("parquet", "", "partial"), ("", "", "partial")]:
        pairs = run(edit={"format": a, "format-asked": b})["arms"]["edit"]["pairs"]
        assert pairs["sales-format"] == want and pairs["sales-archive"] == "both"


@pytest.mark.parametrize("control", ["noop", "reject"])
def test_change_shared_by_a_control_is_not_credited(control):
    got = run(**{control: {"archive": "checksum"}})
    assert got["decision"] == "hold"
    assert got["reasons"][0] == "a control made the same change"
    assert "sales-archive" in got["arms"]["edit"]["unattributed"]


@pytest.mark.parametrize("arm, says", [("before", {"archive": "checksum"}), ("before", {"format": "json"}),
                                      ("before", {"name": "date"}), ("reject", {"name": "date"})])
def test_starting_text_must_fit_the_plan(arm, says):
    got = run(**{arm: says})
    assert got["decision"] == "hold" and "the starting text does not fit the plan" in got["reasons"]
    assert len(got["unfit_cases"]) == 6


def test_one_bad_repeat_counts():
    plan, results = make_plan(), None
    results = make_results(plan)
    next(r for r in results["rows"] if r["run"] == "edit/sales-name/1")["observed"] = "date"
    assert compare(plan, TEXTS, results)["arms"]["edit"]["lost"] == ["sales-name"]


def test_families_not_cases_decide_whether_there_is_enough_evidence():
    got = run(make_plan(FAMILIES[:4]))
    assert got["decision"] == "hold" and got["reasons"] == ["too few families changed"] and got["p"] == 1 / 16
    assert run(make_plan(FAMILIES[:5]))["decision"] == "clears"


def test_unscored_run_is_unknown_and_shows_no_figures():
    plan = make_plan()
    results = make_results(plan)
    results["rows"][0]["observed"] = None
    got = compare(plan, TEXTS, results)
    assert got["decision"] == "unknown" and got["unscored_runs"] == 1
    assert not {"arms", "p", "unfit_cases"} & set(got)


def change(plan, case, **fields):
    plan["cases"][case].update(fields)


@pytest.mark.parametrize("spoil, why", [
    (lambda p: change(p, "sales-format-asked", want="parquet"), "different answers"),
    (lambda p: change(p, "sales-format-asked", want="json"), "retire twin"),
    (lambda p: change(p, "sales-format-asked", state_sha256=digest("x")), "starting state"),
    (lambda p: change(p, "sales-format-asked", intent_sha256=digest("default")), "same thing"),
    (lambda p: change(p, "sales-format-asked", pair=None), "one change and one preserved"),
    (lambda p: change(p, "sales-format", pair=None), "needs a twin"),
    (lambda p: change(p, "sales-format", old="parquet"), "must differ"),
    (lambda p: change(p, "sales-name", old="date"), "only a retire"),
    (lambda p: p["learned_from"].append("sales"), "used for learning"),
    (lambda p: p.update(extra=1), "extra fields"),
    (lambda p: p.update(repeats=True), "out of range"),
])
def test_bad_plans_are_refused(spoil, why):
    plan = make_plan()
    results = make_results(plan)
    spoil(plan)
    with pytest.raises(ValueError, match=why):
        compare(plan, TEXTS, results)


@pytest.mark.parametrize("noop, why", [
    (BEFORE + "Good reports help.\n", "as many words"),
    (BEFORE + "Good reports help every reader. Think about checksum and people who will open them later this week.\n", "term"),
    (BEFORE + "Good reports help every person here. Think unless the user asks for csv. Add a very small note.\n", "copies"),
])
def test_noop_must_match_the_edit_without_teaching_it(noop, why):
    plan, texts = make_plan(), {**TEXTS, "noop": noop}
    plan["texts"]["noop"] = digest(noop)
    with pytest.raises(ValueError, match=why):
        compare(plan, texts, make_results(plan))


@pytest.mark.parametrize("spoil, why", [
    (lambda rows: rows.pop(), "exactly the planned"),
    (lambda rows: rows.append(dict(rows[0], run="again")), "repeated"),
    (lambda rows: rows[1].update(run=rows[0]["run"]), "own run ID"),
    (lambda rows: rows[-1].update(artifact_sha256=digest(BEFORE)), "another text"),
    (lambda rows: rows[0].update(observed=True), "text or null"),
])
def test_bad_rows_are_refused(spoil, why):
    plan = make_plan()
    results = make_results(plan)
    spoil(results["rows"])
    with pytest.raises(ValueError, match=why):
        compare(plan, TEXTS, results)


def test_row_order_and_inputs_do_not_matter():
    plan = make_plan()
    results = make_results(plan)
    first = compare(plan, TEXTS, results)
    saved = copy.deepcopy((plan, results))
    results["rows"].reverse()
    assert compare(plan, TEXTS, results) == first
    results["rows"].reverse()
    assert (plan, results) == saved


def test_cli_replay_and_exit_codes(tmp_path):
    plan = make_plan()

    def cli(results, *extra, pin=None):
        for name, value in (("plan", plan), ("texts", TEXTS), ("results", results)):
            (tmp_path / f"{name}.json").write_text(json.dumps(value))
        pin = pin or sha256((tmp_path / "plan.json").read_bytes()).hexdigest()
        return subprocess.run([sys.executable, "-B", "-m", "evolution.verification.edit_effect", str(tmp_path / "results.json"),
                               "--plan", str(tmp_path / "plan.json"), "--texts", str(tmp_path / "texts.json"),
                               "--plan-sha256", pin, *extra], capture_output=True, text=True)

    good = make_results(plan)
    done = cli(good)
    assert done.returncode == 0, done.stderr
    saved = tmp_path / "report.json"
    saved.write_text(done.stdout)
    assert cli(good, "--replay", str(saved)).stdout == done.stdout
    held = cli(make_results(plan, edit=OLD))
    assert held.returncode == 1 and json.loads(held.stdout)["decision"] == "hold"
    assert cli(make_results(plan, edit=OLD), "--replay", str(saved)).returncode == 2
    assert cli(good, pin="0" * 64).returncode == 2
    (tmp_path / "report.json").write_text(done.stdout.replace("clears", "hold"))
    refused = cli(good, "--replay", str(saved))
    assert refused.returncode == 2 and "saved report" in refused.stderr and not refused.stdout
