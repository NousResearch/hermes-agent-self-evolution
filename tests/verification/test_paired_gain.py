import json
from copy import deepcopy
from hashlib import sha256
from itertools import product

import pytest

from evolution.verification.cli import main
from evolution.verification.paired_gain import bound


def episode(i, case, model, arm, passed):
    row = dict(id=f"e{i:02}", case=case, model=model, arm=arm, ended="transport" if passed is None else "done",
               refusal=None, exposure={"level": "absent" if arm == "pointer" else "na"}, passed=passed)
    if passed is not None:
        row.update(answer_correct=passed, collateral=False, needless_edit=False, grader_pass=passed, layout_kept=True)
    return row


def panel(outcomes, models=("m",)):
    """outcomes: (treatment, control) per case x model."""
    cases = [f"c{i}" for i in range(len(outcomes) // len(models))]
    rows = [[c, m, a] for c in cases for m in models for a in ("pointer", "none")]
    plan = dict(freeze_sha256="a" * 64, grader_sha256="b" * 64, cases=cases, models=list(models),
                arms=["none", "pointer"], treatment="pointer", control="none", rows=rows)
    flat = [x for pair in outcomes for x in pair]
    verdict = dict(kind="dev-pilot", freeze_sha256="a" * 64, grader_sha256="b" * 64, seal="c" * 64, cached={},
                   episodes=[episode(i, *r, y) for i, (r, y) in enumerate(zip(rows, flat))])
    return plan, verdict


def test_bounds_are_exactly_the_possible_totals():
    cells = list(product((True, False, None), repeat=2))
    for n in (1, 2, 3):
        for shown in product(cells, repeat=n):
            truths = product(*[(x,) if x is not None else (True, False) for pair in shown for x in pair])
            totals = {sum(t[::2]) - sum(t[1::2]) for t in truths}
            got = bound(*panel(shown))
            assert got["pairs"] == n and set(range(got["gain_total"][0], got["gain_total"][1] + 1)) == totals


def test_models_keep_their_pairs_and_labels_do_not_matter():
    plan, verdict = panel([(True, False), (None, None), (True, False), (None, True)], models=("x", "y"))
    got = bound(plan, verdict)
    assert (got["pairs"], got["gain_total"], got["unscored"]) == (4, [0, 3], {"treatment": 2, "control": 1})
    assert got["by_model"]["x"]["gain_total"] == [2, 2]
    assert got["by_model"]["y"] == {"pairs": 2, "gain_total": [-2, 1], "unscored": {"treatment": 2, "control": 1}}
    for level in ("absent", "partial", "full", "unknown"):
        for row in verdict["episodes"][::2]:
            row["exposure"]["level"] = level
        assert bound(plan, verdict) == got


def test_limits_and_refused_edits_are_failures():
    plan, verdict = panel([(True, False)])
    row = verdict["episodes"][0]
    row.update(ended="request-cap", passed=False)
    assert bound(plan, verdict)["gain_total"] == [0, 0]
    verdict["episodes"][0] = dict(episode(0, "c0", "m", "pointer", None), ended="done", refusal="symlink", passed=False)
    assert bound(plan, verdict)["gain_total"] == [0, 0]


BAD = {
    "missing episode": lambda p, v: v["episodes"].pop(),
    "extra episode": lambda p, v: v["episodes"].append(deepcopy(v["episodes"][0])),
    "duplicate cell": lambda p, v: v["episodes"].__setitem__(1, dict(v["episodes"][0], id="e01")),
    "reordered": lambda p, v: v["episodes"].reverse(),
    "relabelled model": lambda p, v: v["episodes"][0].update(model="other"),
    "swapped arms": lambda p, v: [v["episodes"][i].update(arm=a) for i, a in enumerate(("none", "pointer"))],
    "scored transport": lambda p, v: v["episodes"][0].update(ended="transport"),
    "scored wrong route": lambda p, v: v["episodes"].__setitem__(0, dict(episode(0, "c0", "m", "pointer", None), passed=True)),
    "missing called failure": lambda p, v: v["episodes"].__setitem__(0, dict(episode(0, "c0", "m", "pointer", None), passed=False)),
    "failure called missing": lambda p, v: v["episodes"][1].update(passed=None),
    "integer pass": lambda p, v: v["episodes"][0].update(passed=1),
    "contradictory pass": lambda p, v: v["episodes"][0].update(answer_correct=False),
    "unknown exposure": lambda p, v: v["episodes"][0].update(exposure={"level": "read"}),
    "holdout kind": lambda p, v: v.update(kind="holdout"),
    "other freeze": lambda p, v: v.update(freeze_sha256="d" * 64),
    "other grader": lambda p, v: v.update(grader_sha256="d" * 64),
    "case never run": lambda p, v: (p["rows"].__delitem__(slice(2, 4)), v["episodes"].__delitem__(slice(2, 4))),
    "arm never run": lambda p, v: p["arms"].append("skill"),
    "repeated plan row": lambda p, v: p["rows"].__setitem__(1, p["rows"][0]),
    "repeated case": lambda p, v: p["cases"].append("c0"),
    "same arm twice": lambda p, v: p.update(control="pointer"),
}


@pytest.mark.parametrize("name", BAD)
def test_refusals(name):
    plan, verdict = panel([(True, False), (False, True)])
    bound(plan, verdict)
    BAD[name](plan, verdict)
    with pytest.raises(ValueError):
        bound(plan, verdict)


def test_cli_needs_the_recorded_plan(tmp_path, capsys):
    plan, verdict = panel([(None, False), (True, False)])
    files = [tmp_path / "plan.json", tmp_path / "verdict.json"]

    def run(digest=None):
        return main(["paired-gain", str(files[1]), "--plan", str(files[0]), "--plan-sha256", digest or pinned])

    files[0].write_text(json.dumps(plan)); files[1].write_text(json.dumps(verdict))
    pinned = sha256(files[0].read_bytes()).hexdigest()
    assert run() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["gain_total"] == [1, 2] and report["plan_sha256"] == pinned and "not a causal" in report["scope"]
    # Dropping the unscored case from both files is consistent, but it is not the recorded plan.
    small, scored = panel([(True, False)])
    files[0].write_text(json.dumps(small)); files[1].write_text(json.dumps(scored))
    assert run(sha256(files[0].read_bytes()).hexdigest()) == 0
    capsys.readouterr()
    assert run() == 2
    files[0].write_text(json.dumps(plan))
    for text in ('{"kind": "dev-pilot", ' + json.dumps(verdict)[1:], "[" * 100000, "[]"):
        files[1].write_text(text)
        assert run() == 2
    assert capsys.readouterr().out == ""
