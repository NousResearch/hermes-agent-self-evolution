"""A cheaper edit must stay cheaper and as good on every model, from complete evidence."""
import json
from hashlib import sha256

import pytest

from evolution.verification.budget_quality import _at_most, _loss_bound, main

SHARED = dict(tasks_sha256="a" * 64, grader_sha256="b" * 64, settings_sha256="c" * 64)


def panel(n=12, saving=lambda m, f: 0.4, lost=(), setup=0.01, **limits):
    """Two tasks per family and two requests per run. Control spends 0.1 a run."""
    families = {f"f{i}": [f"f{i}-a", f"f{i}-b"] for i in range(n)}
    plan = dict(SHARED, arms=dict(control=None, candidate="d" * 64), models=dict(m1="p", m2="p"), families=families,
                learned_from=["old"], repeats=1, uses=100, min_saving_pct=10, max_loss_points=25, comparisons=1)
    plan.update(limits)
    rows, receipts = [], []
    for model in plan["models"]:
        for family, task, arm in ((f, t, a) for f, ts in families.items() for t in ts for a in plan["arms"]):
            cell = dict(model=model, arm=arm, task=task, repeat=0)
            ids = [f"{model}-{arm}-{task}-{i}" for i in range(2)]
            cost = round(0.05 * (1 - (arm == "candidate") * saving(model, family)), 6)
            receipts += [dict(cell, id=i, provider="p", settled=True, prompt=100, output=5, cost=cost) for i in ids]
            rows.append(dict(cell, artifact_sha256=plan["arms"][arm], requests=ids,
                             passed=not (arm == "candidate" and task in lost)))
    teach = dict(id="teach", model="teacher", provider="q", settled=True, prompt=1, output=1, cost=setup)
    return plan, dict(SHARED, rows=rows, receipts=receipts, setup=[teach])


@pytest.fixture
def run(tmp_path, capsys):
    def call(plan, results, *extra, pin=None):
        paths = [tmp_path / "plan.json", tmp_path / "results.json"]
        for path, value in zip(paths, (plan, results)):
            path.write_text(json.dumps(value))
        code = main([str(paths[1]), "--plan", str(paths[0]), "--plan-sha256",
                     pin or sha256(paths[0].read_bytes()).hexdigest(), *extra])
        got = capsys.readouterr()
        return code, json.loads(got.out) if got.out else got.err
    return call


def test_clears_with_real_denominators(run):
    code, got = run(*panel())
    one = got["models"]["m1"]
    assert (code, got["decision"], got["families"], got["tasks"], one["runs"]) == (0, "clears", 12, 24, 24)
    assert one["passed"] == dict(control=24, candidate=24)
    assert one["cost"] == dict(control=pytest.approx(2.4), candidate=pytest.approx(1.44))
    assert one["saving_pct_per_solved"] == 40 and len(one["saving_pct_without_family"]) == 12


@pytest.mark.parametrize("why, change", [
    ("exactly the planned", lambda p, r: (r["rows"].pop(), r["receipts"].__delitem__(slice(-2, None)))),
    ("unplanned or repeated", lambda p, r: r["rows"].append(r["rows"][0])),
    ("no receipt", lambda p, r: r["receipts"].pop()),
    ("belongs to no run", lambda p, r: r["receipts"].append(dict(r["receipts"][0], id="x"))),
    ("another run", lambda p, r: r["receipts"][0].update(arm="candidate")),
    ("repeat", lambda p, r: r["receipts"][0].update(repeat=False)),
    ("repeat", lambda p, r: r["receipts"][0].update(repeat=0.0)),
    ("charged twice", lambda p, r: r["setup"][0].update(id=r["receipts"][0]["id"])),
    ("charged twice", lambda p, r: (r["rows"][0].update(passed=None), r["setup"].append(r["setup"][0]))),
    ("charged twice", lambda p, r: r["setup"].append(dict(r["setup"][0], settled=False, cost=None))),
    ("provider", lambda p, r: r["receipts"][0].update(provider="z")),
    ("no cost", lambda p, r: next(x for x in r["receipts"] if x["arm"] == "candidate").update(cost=0)),
    ("provider", lambda p, r: (r["rows"][0].update(passed=None), r["receipts"][0].update(provider="z"))),
    ("another artifact", lambda p, r: r["rows"][0].update(artifact_sha256="e" * 64)),
    ("no cost", lambda p, r: [one.update(cost=0) for one in r["receipts"]]),
    ("another grader", lambda p, r: r.update(grader_sha256="e" * 64)),
    ("used for learning", lambda p, r: p.update(learned_from=["f0"])),
    ("setup must", lambda p, r: r.update(setup=[])),
])
def test_bad_evidence_is_refused(run, why, change):
    data = panel()
    change(*data)
    code, err = run(*data)
    assert code == 2 and why in err


@pytest.mark.parametrize("change", [
    lambda r: r["rows"][0].update(passed=None),
    lambda r: r["receipts"][0].update(settled=False, cost=None),
    lambda r: r["setup"][0].update(settled=False, cost=None),
])
def test_incomplete_evidence_shows_no_figures(run, change):
    plan, results = panel()
    change(results)
    code, got = run(plan, results)
    assert (code, got["decision"], got["models"]) == (1, "unknown", None)


@pytest.mark.parametrize("why, shape", [
    ("saving depends on one family", dict(saving=lambda m, f: 0.99 if f == "f0" else 0.02, min_saving_pct=5)),
    ("saving per solved run misses the target", dict(setup=500)),
    ("too few families to bound the saving", dict(n=4)),
    ("too many families may do worse", dict(n=10)),
    ("typical family saving may miss the target", dict(n=20, saving=lambda m, f: 0.8 * (int(f[1:]) < 8))),
    ("solves fewer runs", dict(n=40, lost=["f0-a"])),
    ("too many families may do worse", dict(comparisons=2)),
])
def test_each_limit_holds(run, why, shape):
    code, got = run(*panel(**shape))
    assert code == 1 and all(why in one["reasons"] for one in got["models"].values())


def test_one_good_model_cannot_carry_another(run):
    code, got = run(*panel(saving=lambda m, f: 0.9 if m == "m1" else -0.1))
    assert code == 1 and not got["models"]["m1"]["reasons"] and got["models"]["m2"]["reasons"]


def test_loss_bound_is_exact():
    assert _loss_bound(0, 11, 0.05) == 23.9  # 1 - 0.05 ** (1 / 11) = 0.2384
    assert _at_most(1, 2, 0.5) == 0.75


def test_replay_and_pin(run, tmp_path):
    plan, results = panel()
    _, got = run(plan, results)
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(got, sort_keys=True) + "\n")
    assert run(plan, results, "--replay", str(saved)) == (0, got)
    results["receipts"][0]["cost"] = 0.051
    assert run(plan, results, "--replay", str(saved))[0] == 2
    assert run(plan, results, pin="0" * 64)[0] == 2
