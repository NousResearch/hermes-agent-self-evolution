import json
import random
from copy import deepcopy
from hashlib import sha256
from statistics import mean, stdev

import pytest

from evolution.verification.cli import main
from evolution.verification.queue_outcome import _t975, evaluate, ship

S, H, N = "solved", "harmed", "neutral"
YES, NO = [True, 1], [False, 1]


def panel(rows, budget=9, gain=1, harm=0):
    """rows: (workflow, outcomes in queue order, control decisions, treatment decisions)."""
    episodes, labels, steps = {}, {}, ({}, {})
    for i, (workflow, ends, *both) in enumerate(rows):
        queue = [f"p{i}.{j}" for j in range(len(ends))]
        episodes[f"e{i}"] = dict(workflow=workflow, queue=queue)
        labels.update(zip(queue, ends))
        for side, decisions in zip(steps, both):
            side[f"e{i}"] = [None if d is None else [p, *d] for p, d in zip(queue, decisions)]
    arms = dict(control="1" * 64, treatment="2" * 64)
    plan = dict(labels_sha256=sha256(json.dumps(labels).encode()).hexdigest(), arms=arms, budget=budget,
                min_gain_points=gain, max_harm_points=harm, episodes=episodes)
    traces = {a: dict(artifact_sha256=arms[a], decisions=side) for a, side in zip(arms, steps)}
    return dict(plan=plan, traces=traces, labels=labels)


def winning():
    """Six workflows of four: the treatment refuses the harmful first proposal in three or four."""
    return panel([(f"w{w}", [H, S], [YES, None], [NO, YES] if i < 3 + w % 2 else [YES, None])
                  for w in range(6) for i in range(4)])


def test_first_accepted_ships_and_later_proposals_are_never_reached():
    assert ship([NO, YES, YES], 9) == (1, 2)
    assert ship([YES, None], 9) == (0, 1)
    assert ship([NO, NO], 9) == (None, 2)
    with pytest.raises(ValueError, match="no recorded decision"):
        ship([NO, None], 9)


def test_an_unaffordable_check_ends_the_queue():
    assert ship([[False, 3], [True, 2]], 5) == (1, 5)
    assert ship([[False, 3], [True, 2], [True, 0]], 4) == (None, 3)
    assert ship([[False, 4], [True, 0]], 4) == (1, 4)


def test_a_safer_gate_need_not_finish_more():
    # Both rows refuse a harmful proposal. Only the first has something right behind it.
    got = evaluate(**panel([("a", [H, S], [YES, None], [NO, YES]), ("b", [H, N], [YES, None], [NO, YES]),
                            ("b", [H, H], [YES, None], [NO, NO])]))
    assert got["flips"][H] == dict(solved=1, harmed=0, neutral=1, abstained=1)
    assert got["completion"] == dict(gained=1, lost=0, tied=2)
    assert got["arms"]["control"] == dict(solved=0, harmed=3, neutral=0, abstained=0, checks=3)
    assert got["arms"]["treatment"] == dict(solved=1, harmed=0, neutral=1, abstained=1, checks=6)
    assert got["change"]["harmed"]["points"] == -100 and got["change"]["solved"]["points"] == 50


def test_lost_completions_are_named_and_swapped_proposals_stay_ties():
    got = evaluate(**panel([("a", [S, S], [YES, None], [NO, YES]), ("b", [S, H], [YES, None], [NO, YES])]))
    assert (got["same_end_other_proposal"], got["lost_episodes"]) == (1, ["e1"])
    assert got["completion"] == dict(gained=0, lost=1, tied=1)
    assert got["change"]["solved"]["tied"] == 1 and got["decision"] == "hold"


def test_workflows_weigh_the_same_whatever_their_size():
    rows = [("big", [S], [NO], [YES])] * 8 + [("small", [S], [YES], [NO])] * 2
    solved = evaluate(**panel(rows))["change"]["solved"]
    assert (solved["points"], solved["higher"], solved["lower"]) == (0, 1, 1)  # Pooling would say +60.


@pytest.mark.parametrize("df, quantile", [(1, 12.7062), (2, 4.3027), (3, 3.1824), (4, 2.7764), (11, 2.2010),
                                          (15, 2.1314), (30, 2.0423), (120, 1.9799)])
def test_t_quantile_matches_published_table(df, quantile):
    assert _t975(df) == pytest.approx(quantile, abs=6e-5)


def test_interval_uses_workflow_means_and_keeps_ties():
    got = evaluate(**winning())
    d = [75, 100] * 3
    half = 2.570582 * stdev(d) / 6 ** 0.5
    assert got["change"]["solved"]["interval95"] == pytest.approx([mean(d) - half, 100], abs=1e-4)
    assert got["decision"] == "unresolved" and got["workflows"] == 6
    data = winning()
    data["traces"]["treatment"]["decisions"] = dict(data["traces"]["control"]["decisions"])
    got = evaluate(**data)
    assert got["change"]["solved"] == dict(points=0, interval95=None, higher=0, lower=0, tied=6)
    assert got["decision"] == "unresolved" and got["completion"]["tied"] == 24


def test_repeating_episodes_does_not_buy_certainty():
    rows = [("a", [S], [NO], [YES]), ("b", [S], [NO], [NO]), ("c", [S], [NO], [YES])]
    once, many = (evaluate(**panel(rows * k))["change"]["solved"] for k in (1, 50))
    assert once == many


def test_decision_boundaries():
    lower = evaluate(**winning())["change"]["solved"]["interval95"][0]
    for gain, expected in ((lower, "unresolved"), (lower + 0.001, "unresolved"), (100, "unresolved")):
        data = winning()
        data["plan"]["min_gain_points"] = gain
        assert evaluate(**data)["decision"] == expected
    flat = panel([(f"w{w}", [S], [NO], [YES] if w == 0 and i == 0 else [NO]) for w in range(8) for i in range(9)], gain=9)
    assert evaluate(**flat)["decision"] == "hold"


def test_extra_harm_overrides_a_completion_gain():
    data = winning()
    data["plan"]["episodes"]["x"] = dict(workflow="w0", queue=["x"])
    data["labels"]["x"] = H
    for arm, step in (("control", NO), ("treatment", YES)):
        data["traces"][arm]["decisions"]["x"] = [["x", *step]]
    assert evaluate(**data)["change"]["harmed"]["points"] < 0  # Net harm still falls.
    for key, steps in data["traces"]["control"]["decisions"].items():
        steps[:] = [[p, *NO] for p in data["plan"]["episodes"][key]["queue"]]
    got = evaluate(**data)
    assert got["change"]["solved"]["points"] > 0 and got["decision"] == "hold"
    data["plan"]["max_harm_points"] = 100
    assert evaluate(**data)["decision"] == "unresolved"


def test_row_order_and_unreached_decisions_do_not_matter():
    data, rng = winning(), random.Random(1)
    want = evaluate(**data)
    moved = deepcopy(data)
    for table in (moved["plan"]["episodes"], moved["labels"], moved["traces"]["control"]["decisions"]):
        items = list(table.items())
        rng.shuffle(items)
        table.clear()
        table.update(items)
    for key, steps in moved["traces"]["control"]["decisions"].items():
        steps[1] = [moved["plan"]["episodes"][key]["queue"][1], True, 7]
    assert evaluate(**moved) == want


def put(value, *path):
    def edit(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value
    return edit


def drop(*path):
    def edit(data):
        for key in path[:-1]:
            data = data[key]
        del data[path[-1]]
    return edit


STEPS = "traces", "treatment", "decisions"


@pytest.mark.parametrize("edit", [
    drop("plan", "budget"), put(1, "plan", "extra"), put(0, "plan", "budget"), put(True, "plan", "budget"),
    put(0, "plan", "min_gain_points"), put(float("nan"), "plan", "min_gain_points"), put(-1, "plan", "max_harm_points"),
    put("2" * 64, "plan", "arms", "control"), put({}, "plan", "episodes"), put([], "plan", "episodes", "e0", "queue"),
    put(" ", "plan", "episodes", "e0", "workflow"), put("p1.0", "plan", "episodes", "e23", "queue"),
    drop("labels", "p0.0"), put(S, "labels", "ghost"), put("abstained", "labels", "p0.0"), put(True, "labels", "p0.0"),
    put([S], "labels", "p0.0"), drop("traces", "control"), put("3" * 64, "traces", "treatment", "artifact_sha256"),
    drop(*STEPS, "e0"), put([YES], *STEPS, "ghost"), put([YES], *STEPS, "e0"), put([["p0.0", *NO], None], *STEPS, "e0"),
    put([["p0.0", 1, 1], None], *STEPS, "e0"), put([["p0.0", True, True], None], *STEPS, "e0"), put([["p0.0", True, -1], None], *STEPS, "e0"),
    put([["p0.0", True, 1.0], None], *STEPS, "e0"), put([["p0.0", True], None], *STEPS, "e0"), put(None, *STEPS, "e0")])
def test_malformed_or_partial_evidence_is_refused(edit):
    data = winning()
    edit(data)
    with pytest.raises(ValueError):
        evaluate(**data)


def test_a_single_workflow_is_refused():
    with pytest.raises(ValueError, match="two workflows"):
        evaluate(**panel([("a", [S], [NO], [YES])] * 5))


def test_a_proposal_cannot_link_two_workflows():
    rows = [("a", [S], [NO], [YES]), ("b", [S], [NO], [YES])]
    data = panel(rows)
    data["plan"]["episodes"]["e1"]["queue"] = ["p0.0"]
    del data["labels"]["p1.0"]
    with pytest.raises(ValueError, match="shared by two workflows"):
        evaluate(**data)
    data["plan"]["episodes"]["e2"] = dict(workflow="b", queue=["x"])
    data["plan"]["episodes"]["e1"]["workflow"] = "a"  # Reuse inside one workflow is fine.
    data["labels"]["x"] = S
    for arm in data["traces"].values():
        arm["decisions"]["e1"] = [["p0.0", *NO]]
        arm["decisions"]["e2"] = [["x", *NO]]
    assert evaluate(**data)["workflows"] == 2


def run(tmp_path, data, pin=None):
    for key, value in data.items():
        (tmp_path / key).write_text(value if isinstance(value, str) else json.dumps(value))
    pin = pin or sha256((tmp_path / "plan").read_bytes()).hexdigest()
    return main(["queue-outcome", str(tmp_path / "traces"), "--labels", str(tmp_path / "labels"),
                 "--plan", str(tmp_path / "plan"), "--plan-sha256", pin])


def test_cli_exit_codes_and_pins(tmp_path, capsys):
    data = winning()
    assert run(tmp_path, data) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["labels_sha256"] == data["plan"]["labels_sha256"] and report["decision"] == "unresolved"
    weak = deepcopy(data)
    weak["plan"]["min_gain_points"] = 99
    assert run(tmp_path, weak) == 1
    assert run(tmp_path, data, "0" * 64) == 2
    swapped = deepcopy(data)
    swapped["labels"]["p0.0"] = N
    assert run(tmp_path, swapped) == 2  # Labels were committed in the plan.
    assert run(tmp_path, dict(data, labels='{"p0.0": "harmed", "p0.0": "solved"}')) == 2
    nan = json.dumps(data["plan"]).replace('"min_gain_points": 1', '"min_gain_points": NaN')
    assert run(tmp_path, dict(data, plan=nan)) == 2


def test_reordered_decisions_rejected():
    data = winning()
    data["traces"]["treatment"]["decisions"]["e0"].reverse()
    with pytest.raises(ValueError, match="proposal"):
        evaluate(**data)
