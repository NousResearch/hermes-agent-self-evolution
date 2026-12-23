import json
from copy import deepcopy
from hashlib import sha256
from itertools import product

import pytest

from evolution.core.config import EvolutionConfig
from evolution.skills import evolve_skill
from evolution.verification.cli import main
from evolution.verification.skill_gate_report import ALPHA, CONSTRAINTS, REFUSED
from tests.skills import test_protected_holdout as fx

SKILLS = dict(candidate="1" * 64, current="2" * 64, absent=None, handwritten="3" * 64)


def report():
    """The fields evolve_skill writes for a protected win: 5 of 5 changed rows improve, p = 1/32."""
    before, after = [1.0] * 5 + [0.0] * 5, [1.0] * 10
    ref = "sha256:" + "d" * 64
    return dict(
        status="improved", fitness="judge", seed=0, holdout_examples=10, holdout_units=10,
        baseline_sha256=SKILLS["current"], evolved_sha256=SKILLS["candidate"], constraints_passed=True,
        constraints=[dict(name=n, passed=True, message="ok") for n in sorted(CONSTRAINTS)],
        baseline_scores=before, evolved_scores=after, baseline_unit_scores=list(before),
        evolved_unit_scores=list(after),
        judge_unit_ratios=dict(baseline=["1"] * 5 + ["0"] * 5, evolved=["1"] * 10),
        baseline_score=0.5, evolved_score=1.0, improvement=0.5, p_value=1 / 32,
        protected_holdout=dict(
            verdict="passed", pass_threshold=0.7, min_units=2, dataset_digest=ref,
            categories=dict(safety=dict(rows=3, units=3, baseline_passing_rows=2, baseline_passing_units=2,
                                        regressed_rows=0, covered=True)),
            rows=[dict(ref=ref, case=c, category="safety", baseline_passed=c < 6, evolved_passed=True) for c in (1, 2, 6)]))


def panel(done, n=6):
    """done: whole scenarios completed per arm. Unfinished ones still pass their first variant."""
    plan = dict(tasks_sha256="a" * 64, grader_sha256="b" * 64, settings_sha256="c" * 64, arms=dict(SKILLS),
                scenarios={f"t{i}": ["old", "new"] for i in range(n)})
    rows = [dict(task=f"t{i}", variant=v, arm=a, artifact_sha256=SKILLS[a], settings_sha256="c" * 64,
                 passed=i < done[a] or v == "old") for a, i, v in product(SKILLS, range(n), ("old", "new"))]
    return plan, dict(tasks_sha256="a" * 64, grader_sha256="b" * 64, rows=rows), report()


WIN = dict(candidate=5, current=1, absent=4, handwritten=4)


@pytest.fixture
def run(tmp_path, capsys):
    def go(plan, results, gate, pin=None, number=None):
        files = {k: tmp_path / f"{k}.json" for k in ("plan", "results", "gate")}
        def dump(value):
            return json.dumps(value).replace('"NUMBER"', number or "null")

        files["gate"].write_text(dump(gate))
        if isinstance(plan, dict):
            plan = {"gate_sha256": sha256(files["gate"].read_bytes()).hexdigest(), **plan}
        files["plan"].write_text(dump(plan))
        files["results"].write_text(results if isinstance(results, str) else dump(results))
        pin = pin or sha256(files["plan"].read_bytes()).hexdigest()
        code = main(["matched-baselines", str(files["results"]), "--plan", str(files["plan"]),
                     "--plan-sha256", pin, "--gate", str(files["gate"])])
        out = capsys.readouterr().out
        return code, json.loads(out) if code < 2 else None
    return go


def test_clears_only_above_every_arm(run):
    code, got = run(*panel(WIN))
    assert (code, got["decision"], got["complete"], got["reasons"]) == (0, "clears", WIN, [])
    assert got["against"]["absent"] == {"gained": ["t4"], "lost": []}


@pytest.mark.parametrize("arm", ["current", "absent", "handwritten"])
@pytest.mark.parametrize("score", [5, 6])
def test_tie_or_loss_to_any_arm_holds(run, arm, score):
    code, got = run(*panel({**WIN, arm: score}))
    assert (code, got["decision"]) == (1, "hold")
    assert got["reasons"] == [f"does not complete more scenarios than {arm}"]


def test_more_rows_cannot_replace_whole_scenarios(run):
    plan, results, gate = panel(dict(candidate=2, current=2, absent=0, handwritten=0))
    for row in results["rows"]:  # current: 2 whole scenarios and nothing else
        if row["arm"] == "current" and row["task"] not in ("t0", "t1"):
            row["passed"] = False
    code, got = run(plan, results, gate)
    assert code == 1 and got["reasons"] == ["does not complete more scenarios than current"]


@pytest.mark.parametrize("status", sorted(REFUSED))
def test_recorded_refusals_survive_a_clean_win(run, status):
    plan, results, gate = panel(WIN)
    code, got = run(plan, results, {**gate, "status": status})
    assert (code, got["decision"], got["reasons"]) == (1, "hold", [f"existing gate: {status}"])
    results["rows"][0]["passed"] = None
    assert run(plan, results, {**gate, "status": status})[1]["decision"] == "hold"


def test_run_stopped_before_a_candidate_is_still_a_refusal(run):
    plan, results, gate = panel(WIN)
    for key in ("baseline_sha256", "evolved_sha256"):
        del gate[key]
    assert run(plan, results, {**gate, "status": "budget_exhausted"})[1]["reasons"] == ["existing gate: budget_exhausted"]
    assert run(plan, results, {**gate, "status": "not_improved"})[0] == 2
    assert run(plan, results, {**gate, "status": "budget_exhausted", "evolved_sha256": "4" * 64})[0] == 2


@pytest.mark.parametrize("arm", SKILLS)
def test_unscored_row_is_unknown_not_a_failure(run, arm):
    plan, results, gate = panel(WIN)
    next(r for r in results["rows"] if r["arm"] == arm)["passed"] = None
    code, got = run(plan, results, gate)
    assert (code, got["decision"], got["complete"], got["unscored_rows"][arm]) == (1, "unknown", None, 1)


def test_uneven_variants_and_any_row_order(run):
    plan, results, gate = panel(WIN)
    plan["scenarios"]["t0"] = ["old"]
    results["rows"] = [r for r in results["rows"] if (r["task"], r["variant"]) != ("t0", "new")][::-1]
    assert run(plan, results, gate)[0] == 0


def _row(**change):
    return lambda p, r, g: r["rows"][-1].update(change)


@pytest.mark.parametrize("edit", [
    lambda p, r, g: r["rows"].pop(),
    lambda p, r, g: r.update(rows=[x for x in r["rows"] if x["arm"] != "absent"]),
    lambda p, r, g: r.update(rows=[x for x in r["rows"] if x["task"] != "t5"]),
    lambda p, r, g: r["rows"].append(dict(r["rows"][-1])),
    lambda p, r, g: r["rows"].append({**r["rows"][-1], "passed": True}),
    lambda p, r, g: r["rows"].append({**r["rows"][-1], "task": "t9"}),
    lambda p, r, g: p["scenarios"]["t5"].append("third"),
    _row(variant="other"), _row(arm="neutral"), _row(arm=["absent"]), _row(passed=1), _row(passed="true"),
    _row(artifact_sha256="4" * 64), _row(settings_sha256="4" * 64), _row(note="x"),
    lambda p, r, g: next(x for x in r["rows"] if x["arm"] == "absent").update(artifact_sha256=sha256(b"").hexdigest()),
    lambda p, r, g: r.update(tasks_sha256="4" * 64), lambda p, r, g: r.update(grader_sha256="4" * 64),
    lambda p, r, g: r.update(rows={}), lambda p, r, g: r.pop("rows"),
    lambda p, r, g: p["arms"].pop("handwritten"), lambda p, r, g: p["arms"].update(absent="4" * 64),
    lambda p, r, g: p.update(scenarios={}), lambda p, r, g: p["scenarios"].update(t5=[]),
    lambda p, r, g: p["scenarios"].update(t5=["old", "new", "new"]), lambda p, r, g: p.update(settings_sha256=None),
    lambda p, r, g: p.update(gate_sha256="4" * 64), lambda p, r, g: p.update(extra=1),
    lambda p, r, g: g.update(evolved_sha256="4" * 64), lambda p, r, g: g.update(baseline_sha256="4" * 64),
    lambda p, r, g: g.pop("status"),
])
def test_mismatched_evidence_is_refused(run, edit):
    data = deepcopy(panel(WIN))
    edit(*data)
    assert run(*data)[0] == 2


@pytest.mark.parametrize("text", [SKILLS["current"], sha256(b"").hexdigest()])
def test_handwritten_arm_cannot_be_a_copy_or_empty(run, text):
    plan, results, gate = panel(WIN)
    plan["arms"]["handwritten"] = text
    for row in results["rows"]:
        if row["arm"] == "handwritten":
            row["artifact_sha256"] = text
    assert run(plan, results, gate)[0] == 2


def test_absent_arm_cannot_name_a_skill(run):
    plan, results, gate = panel(WIN)
    plan["arms"]["absent"] = "4" * 64
    for row in results["rows"]:
        if row["arm"] == "absent":
            row["artifact_sha256"] = "4" * 64
    assert run(plan, results, gate)[0] == 2


def test_pinned_plan_and_plain_json(run):
    plan, results, gate = panel(WIN)
    assert run(plan, results, gate, pin="0" * 64)[0] == 2
    assert run([], results, gate)[0] == 2
    assert run(plan, results, [])[0] == 2
    assert run(plan, json.dumps(results)[:-1] + ', "rows": []}', gate)[0] == 2
    assert run(plan, "[" * 200_000, gate)[0] == 2


def _put(path, value):
    def edit(gate):
        *parents, key = path
        for part in parents:
            gate = gate[part]
        gate[key] = value
    return edit


def _drop(*path):
    def edit(gate):
        *parents, key = path
        for part in parents:
            gate = gate[part]
        del gate[key]
    return edit


def _swap(gate):
    """One loss and four wins: scores agree with each other but p is no longer 1/32."""
    for key in ("evolved_scores", "evolved_unit_scores"):
        gate[key] = [1.0] * 4 + [0.0] + [1.0] * 5
    gate["judge_unit_ratios"]["evolved"][4] = "0"
    gate.update(evolved_score=0.9, improvement=0.4)


def _weak(gate):
    """A consistent gain on four rows only: p = 1/16."""
    _swap(gate)
    for key in ("baseline_scores", "baseline_unit_scores"):
        gate[key] = [1.0] * 4 + [0.0] * 6
    gate["judge_unit_ratios"]["baseline"][4] = "0"
    for key in ("evolved_scores", "evolved_unit_scores"):
        gate[key] = [1.0] * 4 + [0.0] * 2 + [1.0] * 4
    gate["judge_unit_ratios"]["evolved"][5] = "0"
    gate.update(baseline_score=0.4, evolved_score=0.8, improvement=0.4, p_value=1 / 16)
    gate["protected_holdout"]["rows"][2]["evolved_passed"] = False


def _hidden_failure(gate):
    """A row that passed before the edit is recorded, with matching counts, as a failure."""
    audit = gate["protected_holdout"]
    audit["rows"][0]["baseline_passed"] = False
    audit["categories"]["safety"].update(baseline_passing_rows=1, baseline_passing_units=1)
    audit["min_units"] = 1


def _ratio_only(gate):
    """Row and unit scores lose a pass that the exact ratios still claim."""
    for key in ("evolved_scores", "evolved_unit_scores"):
        gate[key] = [1.0] * 2 + [0.0] + [1.0] * 7


P, R0 = "protected_holdout", ("protected_holdout", "rows", 0)
SAFE = (P, "categories", "safety")


@pytest.mark.parametrize("edit", [
    _put(["status"], "invented"), _put(["status"], None), _put(["status"], "dry_run"),
    _put(["fitness"], "heuristic"), _drop("fitness"), _put(["failure_stage"], "holdout"), _put(["budget_stage"], "holdout"),
    _put(["constraints_passed"], False), _put(["constraints_passed"], 1), _drop("constraints_passed"),
    _drop("constraints"), _put(["constraints"], []), _drop("constraints", 0), _put(["constraints", 0, "passed"], False),
    _put(["constraints", 0, "passed"], 1), _put(["constraints", 0, "name"], "size_limit"),
    lambda g: g["constraints"].append(dict(name="test_suite", passed=False, message="1 failed")),
    lambda g: g["constraints"].append(dict(g["constraints"][0])),
    _drop("improvement"), _put(["improvement"], 0), _put(["improvement"], 0.4), _put(["improvement"], True),
    _put(["improvement"], 10**400), _put(["baseline_score"], 0.4), _put(["evolved_score"], None),
    _drop("p_value"), _put(["p_value"], 1), _put(["p_value"], 0.01), _put(["p_value"], None),
    _put(["seed"], None), _put(["holdout_units"], 9), _put(["holdout_examples"], 11), _put(["holdout_units"], True),
    _put(["baseline_scores", 0], 0.0), _put(["evolved_unit_scores", 0], 0.5), _put(["evolved_scores", 0], 2),
    _drop("judge_unit_ratios"), _put(["judge_unit_ratios", "evolved", 0], "1/2"),
    _put(["judge_unit_ratios", "evolved", 0], "1/0"), _put(["judge_unit_ratios", "evolved", 0], 1),
    _put(["fitness"], "exact"), _swap, _weak, _hidden_failure, _ratio_only,
    _put(["baseline_scores", 2], 0.0),
    _put([P], None), _put([P], {"verdict": "passed"}), _put([P, "verdict"], "regression"),
    _put([P, "verdict"], "not_evaluated"), _put([P, "pass_threshold"], 0), _put([P, "min_units"], 0),
    _put([P, "min_units"], 3), _put([P, "dataset_digest"], "x"), _put([P, "categories"], {}), _put([P, "rows"], []),
    _drop(*R0), _drop(*R0, "ref"), _put([*R0, "evolved_passed"], False), _put([*R0, "baseline_passed"], False),
    _put([*R0, "evolved_passed"], 1), _put([*R0, "case"], 2), _put([*R0, "case"], 11), _put([*R0, "category"], "other"),
    _put([P, "rows", 2, "case"], 1), _put([*SAFE, "rows"], 4), _put([*SAFE, "regressed_rows"], 1),
    _put([*SAFE, "covered"], False), _put([*SAFE, "units"], 2), _put([*SAFE, "baseline_passing_units"], 3),
    _put([P, "categories", "billing"], dict(rows=0, units=0, baseline_passing_rows=0, baseline_passing_units=0,
                                            regressed_rows=0, covered=True)),
])
def test_unsupported_improvement_is_refused(run, edit):
    plan, results, gate = deepcopy(panel(WIN))
    edit(gate)
    assert run(plan, results, gate)[0] == 2


def test_lost_row_needs_its_own_check(run):
    """Every summary agrees with the scores. Only the row pair shows the loss."""
    plan, results, gate = deepcopy(panel(WIN))
    before, after = [1.0] * 5 + [0.0] * 9, [0.0] + [1.0] * 13
    gate.update(holdout_examples=14, holdout_units=14, baseline_scores=before, baseline_unit_scores=before,
                evolved_scores=after, evolved_unit_scores=after, baseline_score=5 / 14, evolved_score=13 / 14,
                improvement=8 / 14, p_value=11 / 1024,
                judge_unit_ratios=dict(baseline=["1"] * 5 + ["0"] * 9, evolved=["0"] + ["1"] * 13))
    unprotected = {k: v for k, v in gate.items() if k != P}
    assert run(plan, results, unprotected)[0] == 0
    gate[P]["rows"][0]["evolved_passed"] = False
    assert run(plan, results, gate)[0] == 2


def test_rounding_at_the_protected_bar_is_not_a_contradiction(run):
    plan, results, gate = panel(WIN)
    gate[P]["pass_threshold"] = 1.0
    gate[P]["rows"][0]["baseline_passed"] = False  # exact score just below 1, saved as 1.0
    gate[P]["categories"]["safety"].update(baseline_passing_rows=1, baseline_passing_units=1)
    gate[P]["min_units"] = 1
    assert run(plan, results, gate)[0] == 0


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_numbers_are_refused_even_in_unused_fields(run, number):
    plan, results, gate = panel(WIN)
    gate["elapsed_seconds"] = "NUMBER"
    assert run(plan, results, gate, number="1.5")[0] == 0
    assert run(plan, results, gate, number=number)[0] == 2


def test_constants_match_the_producer():
    assert ALPHA == EvolutionConfig().significance_alpha
    skill = "---\nname: x\ndescription: y\n---\n\nbody\n"
    made = evolve_skill.ConstraintValidator(EvolutionConfig()).validate_all(skill, "skill", baseline_text=skill)
    assert {c.constraint_name for c in made} == CONSTRAINTS
    codes = set(evolve_skill.STATUS_EXIT_CODES) - {"improved", "dry_run", "too_few_examples"}
    assert codes | {"evaluation_failed", "source_changed"} == REFUSED


B = fx.BEFORE
GROUPS = [f"g{i // 3}" for i in range(20)]


@pytest.mark.parametrize("after, flags, groups, status", [
    (B | set(range(7, 12)), fx.RULE, None, "improved"),
    ((B - {5}) | set(range(7, 14)), fx.RULE, None, "improved"),
    (B | set(range(7, 12)), (), None, "improved"),
    (set(range(20)), (), GROUPS, "improved"),
    ((B - {0}) | set(range(7, 14)), fx.RULE, None, "protected_veto"),
    (B | {7}, fx.RULE, None, "not_improved"),
    (B, (), None, "no_change"),
    (set(range(20)), (*fx.RULE, "--max-lm-calls", "7"), None, "budget_exhausted"),
    (B | set(range(7, 12)), ("--metric", "heuristic"), None, "not_improved"),
    (B | set(range(7, 12)), ("--metric", "exact", *fx.RULE), None, "improved"),
    (set(range(20)) - {1}, ("--metric", "exact"), GROUPS, "improved"),
])
def test_real_producer_reports(run, tmp_path, monkeypatch, after, flags, groups, status):
    made = fx._run(tmp_path / "run", monkeypatch, fx._values(B), fx._values(after), fx.FAMILIES, *flags,
                   groups=groups, apply=False,
                   rubric="exact:value 1 end" if "exact" in flags else "Return the value.").metrics
    assert made["status"] == status
    plan, results, _ = panel(WIN)
    for arm, key in (("candidate", "evolved_sha256"), ("current", "baseline_sha256")):
        plan["arms"][arm] = made[key]
        for row in results["rows"]:
            if row["arm"] == arm:
                row["artifact_sha256"] = made[key]
    code, got = run(plan, results, made)
    if status == "no_change":  # no edit exists, so the plan has no distinct candidate
        assert code == 2
    else:
        assert (code, got["decision"]) == ((0, "clears") if status == "improved" else (1, "hold"))
