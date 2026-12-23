import json
import random
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations

import pytest

from evolution.verification import queue_order
from evolution.verification.cli import main
from evolution.verification.queue_order import order_sensitivity, walk
from evolution.verification.queue_outcome import ship

S, H, N = "solved", "harmed", "neutral"


def enumerate_orders(items, budget):
    """Every order, each replayed by the merged recorded-queue rule."""
    joint, checks = defaultdict(F), [F(0), F(0)]
    for order in permutations(items):
        p, left = F(1), sum(x[0] for x in items)
        for x in order:
            p, left = p * F(x[0], left), left - x[0]
        ends = []
        for arm in (0, 1):
            at, spent = ship([x[2 + arm] for x in order], budget)
            ends.append("abstained" if at is None else order[at][1])
            checks[arm] += p * spent
        joint[tuple(ends)] += p
    return dict(joint), checks


def draw(rng, n, weights):
    return [(rng.choice(weights), rng.choice((S, H, N)), *((rng.random() < .4, rng.randrange(4)) for _ in "ct"))
            for _ in range(n)]


@pytest.mark.parametrize("weights", [(1,), (7,), (1, 2, 5), (1, 10 ** 30)])
def test_matches_every_order_exactly(weights):
    rng = random.Random(140)
    for _ in range(150):
        items, budget = draw(rng, rng.randint(1, 5), weights), rng.randint(1, 6)
        assert walk(items, budget) == enumerate_orders(items, budget)


def test_equal_weights_give_each_order_the_same_vote():
    rng = random.Random(7)
    items = draw(rng, 5, (1,))
    votes = defaultdict(int)
    for order in permutations(items):
        votes[tuple("abstained" if at is None else order[at][1]
                    for at, _ in (ship([x[2 + arm] for x in order], 4) for arm in (0, 1)))] += 1
    assert walk(items, 4)[0] == {ends: F(n, 120) for ends, n in votes.items()}


def test_two_proposals_by_hand():
    # Control ships whichever comes first. Treatment refuses the harmful one for 2 checks, then needs 1 more.
    items = [(3, H, (True, 1), (False, 2)), (1, S, (True, 1), (True, 1))]
    assert walk(items, 3) == ({(H, S): F(3, 4), (S, S): F(1, 4)}, [1, F(5, 2)])
    assert walk(items, 2) == ({(H, "abstained"): F(3, 4), (S, S): F(1, 4)}, [1, F(7, 4)])


def test_an_unaffordable_check_ends_the_queue_even_with_a_free_proposal_left():
    items = [(1, N, (False, 5), (False, 5)), (1, S, (True, 0), (True, 0))]
    assert walk(items, 4) == ({("abstained",) * 2: F(1, 2), (S, S): F(1, 2)}, [0, 0])


def test_long_queues_of_few_kinds_stay_cheap():
    got, _ = walk([(1, H, (True, 1), (False, 1))] * 30 + [(1, S, (True, 1), (True, 1))] * 30, 60)
    assert got == {(H, S): F(1, 2), (S, S): F(1, 2)}


def test_too_many_states_are_refused(monkeypatch):
    monkeypatch.setattr(queue_order, "MAX_STATES", 100)
    with pytest.raises(ValueError, match="too many distinct"):
        walk([(i + 1, N, (False, 0), (False, 0)) for i in range(12)], 1)


def panel(queues, budget):
    """queues: (workflow, items without weights)."""
    episodes, labels, steps = {}, {}, ({}, {})
    for i, (workflow, items) in enumerate(queues):
        queue = [f"p{i}.{j}" for j in range(len(items))]
        episodes[f"e{i}"] = dict(workflow=workflow, queue=queue)
        labels.update((p, x[0]) for p, x in zip(queue, items))
        for arm in (0, 1):
            steps[arm][f"e{i}"] = [[p, *x[1 + arm]] for p, x in zip(queue, items)]
    arms = dict(control="1" * 64, treatment="2" * 64)
    plan = dict(labels_sha256=sha256(json.dumps(labels).encode()).hexdigest(), arms=arms, budget=budget,
                min_gain_points=1, max_harm_points=100, episodes=episodes)
    return dict(plan=plan, labels=labels, traces={a: dict(artifact_sha256=arms[a], decisions=d) for a, d in zip(arms, steps)})


# The treatment refuses the harmful proposal cheaply but spends the whole budget on the neutral one.
FLIP = [(H, (True, 1), (False, 1)), (S, (True, 1), (True, 1)), (N, (False, 1), (False, 3))]


def test_arrival_order_can_reverse_the_comparison():
    data = panel([("a", FLIP), ("b", FLIP)], 3)
    got = order_sensitivity(**data, weights={name: {p: 8 if p.endswith(tail) else 1 for p in data["labels"]}
                                             for name, tail in (("harmful", ".0"), ("neutral", ".2"))})
    change = {k: v["change"][S] for k, v in got["scenarios"].items()}
    assert change["equal"] == 0 and change["harmful"] == pytest.approx(100 * (.4 - 1 / 90)) and change["neutral"] == -change["harmful"]
    equal = got["scenarios"]["equal"]
    assert equal["solved_gained"] == equal["solved_lost"] == pytest.approx(100 / 6)  # Zero net change still loses work.
    assert got["any_order"][S] == dict(lowest=-100, highest=100)


def test_extreme_weights_do_not_bound_the_loss():
    # The control finishes only when a, x, b arrive in exactly that order and the treatment does not.
    items = lambda x: [(9, N, (False, 1), (True, 1)), (x, S, (True, 1), (True, 1)), (1, H, (True, 1), (True, 1))]
    loss = {x: walk(items(x), 9)[0][S, N] for x in (1, 3, 9)}
    assert loss[3] == F(27, 52) > max(loss[1], loss[9])


def test_workflows_weigh_the_same_whatever_their_size():
    win, lose = [(S, (False, 1), (True, 1))], [(S, (True, 1), (False, 1))]
    data = panel([("big", win)] * 8 + [("small", lose)] * 2, 3)
    got = order_sensitivity(**data, weights={"w": dict.fromkeys(data["labels"], 3)})
    assert got["scenarios"]["w"] == got["scenarios"]["equal"]
    assert got["scenarios"]["w"]["change"] == dict(solved=0, harmed=0, abstained=0)
    assert got["scenarios"]["w"]["expected_checks"] == dict(control=10, treatment=10)
    assert got["any_order"][S] == dict(lowest=0, highest=0)


@pytest.mark.parametrize("edit", [
    lambda w: w.clear(), lambda w: w.update(equal=w["x"]), lambda w: w.update({" ": w["x"]}), lambda w: w.update(x=[]),
    lambda w: w["x"].popitem(), lambda w: w["x"].update(ghost=1), lambda w: w["x"].update({"p0.0": 0}),
    lambda w: w["x"].update({"p0.0": -1}), lambda w: w["x"].update({"p0.0": 1.5}), lambda w: w["x"].update({"p0.0": True})])
def test_bad_weights_are_refused(edit):
    data = panel([("a", FLIP), ("b", FLIP)], 3)
    weights = {"x": dict.fromkeys(data["labels"], 1)}
    order_sensitivity(**data, weights=weights)
    edit(weights)
    with pytest.raises(ValueError):
        order_sensitivity(**data, weights=weights)


def test_an_unrecorded_decision_is_refused():
    data = panel([("a", FLIP), ("b", FLIP)], 3)
    data["traces"]["control"]["decisions"]["e0"][1] = None  # Fine for the recorded order: the first proposal shipped.
    with pytest.raises(ValueError, match="every decision must be recorded"):
        order_sensitivity(**data, weights={"x": dict.fromkeys(data["labels"], 1)})


def test_cli_adds_a_section_and_never_grants_promotion(tmp_path, capsys):
    data = panel([("a", FLIP), ("b", FLIP)], 3)
    data["weights"] = {"x": dict.fromkeys(data["labels"], 2)}
    for key, value in data.items():
        (tmp_path / key).write_text(json.dumps(value))
    pin = sha256((tmp_path / "plan").read_bytes()).hexdigest()
    args = ["queue-outcome", *(str(tmp_path / "traces"), "--labels", str(tmp_path / "labels")),
            "--plan", str(tmp_path / "plan"), "--plan-sha256", pin]
    more = [*args, "--order-weights", str(tmp_path / "weights")]
    assert main(args) == 1
    plain = json.loads(capsys.readouterr().out)
    assert main(more) == 1
    full = json.loads(capsys.readouterr().out)
    assert full.pop("order")["scenarios"]["x"]["change"][S] == 0
    assert full.pop("order_weights_sha256") == sha256((tmp_path / "weights").read_bytes()).hexdigest()
    assert full == plain
    (tmp_path / "weights").write_text('{"x": {}, "x": {}}')
    assert main(more) == 2
    (tmp_path / "weights").write_text("null")
    assert main(more) == 2


def test_wide_state_is_refused_before_the_layer_is_built(monkeypatch):
    monkeypatch.setattr(queue_order, "MAX_STATE_SLOTS", 20)
    with pytest.raises(ValueError, match="too many distinct"):
        walk([(i + 1, N, (False, 1), (False, 1)) for i in range(5)], 4)


def test_fraction_growth_is_refused(monkeypatch):
    monkeypatch.setattr(queue_order, "MAX_BITS", 4)
    with pytest.raises(ValueError, match="fraction"):
        walk([(w, N, (False, 1), (False, 1)) for w in (7, 9)], 1)
