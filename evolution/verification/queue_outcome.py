"""Does a better gate finish more work once proposals arrive in a queue?

Each episode is an ordered queue of repair proposals. A gate checks them in turn, the first
one it accepts ships and the rest are never seen. Refusing a harmful proposal only helps if
a later one is right, so per-proposal accuracy cannot stand in for completion. This replays
two recorded gates over the same queues under one check budget and compares what shipped.
The workflow is the unit: episodes of one workflow are averaged, never counted as votes.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import math
import re

SCOPE = "recorded queues only; not permission to apply"
ARMS = ("control", "treatment")
SHIPPED = ("solved", "harmed", "neutral")
ENDS = (*SHIPPED, "abstained")
PLAN = {"labels_sha256", "arms", "budget", "min_gain_points", "max_harm_points", "episodes"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _name(x):
    return type(x) is str and bool(x.strip())


def _digest(x):
    return type(x) is str and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def _points(x):
    return type(x) in (int, float) and 0 <= x <= 100


def check_plan(plan):
    """Return the workflow that owns each proposal."""
    need(type(plan) is dict and plan.keys() == PLAN, "plan has missing or extra fields")
    arms, episodes = plan["arms"], plan["episodes"]
    need(type(arms) is dict and arms.keys() == set(ARMS) and all(map(_digest, arms.values()))
         and arms["control"] != arms["treatment"], "plan needs two different arm digests")
    need(_digest(plan["labels_sha256"]), "plan needs a digest of the outcome labels")
    need(type(plan["budget"]) is int and plan["budget"] > 0, "budget must be a positive number of checks")
    need(_points(plan["min_gain_points"]) and plan["min_gain_points"] > 0 and _points(plan["max_harm_points"]),
         "expected a positive minimum gain and a nonnegative harm limit, in points up to 100")
    need(type(episodes) is dict and episodes and all(map(_name, episodes)), "plan needs named episodes")
    owner = {}
    for row in episodes.values():
        need(type(row) is dict and row.keys() == {"workflow", "queue"} and _name(row["workflow"]),
             "each episode needs a workflow and a queue")
        need(type(row["queue"]) is list and row["queue"] and all(map(_name, row["queue"])),
             "each queue needs named proposals")
        for proposal in row["queue"]:
            need(owner.setdefault(proposal, row["workflow"]) == row["workflow"],
                 "a proposal shared by two workflows makes them dependent")
    need(len(set(owner.values())) > 1, "an interval needs at least two workflows")
    return owner


def ship(decisions, budget):
    """First accepted position (or None) and checks spent. An unaffordable check ends the queue."""
    spent = 0
    for i, step in enumerate(decisions):
        need(step is not None, "the queue reached a proposal with no recorded decision")
        accepted, checks = step
        if spent + checks > budget:
            break
        spent += checks
        if accepted:
            return i, spent
    return None, spent


def _decisions(arm, digest, episodes):
    need(type(arm) is dict and arm.keys() == {"artifact_sha256", "decisions"}
         and arm["artifact_sha256"] == digest, "trace used another artifact or has other fields")
    rows = arm["decisions"]
    need(type(rows) is dict and rows.keys() == episodes.keys(), "each arm must cover exactly the planned episodes")
    for key, steps in rows.items():
        need(type(steps) is list and len(steps) == len(episodes[key]["queue"]), "expected one entry per queue position")
        for proposal, step in zip(episodes[key]["queue"], steps):
            need(step is None or type(step) is list and len(step) == 3 and step[0] == proposal
                 and type(step[1]) is bool and type(step[2]) is int and step[2] >= 0,
                 "expected matching [proposal, accepted, checks] or null")
    return {k: [None if s is None else s[1:] for s in steps] for k, steps in rows.items()}


def _t975(df):
    """Two-sided 95% Student t quantile, from the finite series for whole degrees of freedom."""
    def inside(t):
        angle = math.atan(t / math.sqrt(df))
        cos2 = math.cos(angle) ** 2
        term = math.cos(angle) if df % 2 else 1.0
        total = 0.0
        for k in range(3 if df % 2 else 2, df + 1, 2):
            total += term
            term *= cos2 * (k - 1) / k
        total *= math.sin(angle)
        return (angle + total) * 2 / math.pi if df % 2 else total
    low, high = 1.0, 13.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if inside(mid) < 0.95 else (low, mid)
    return high


def _paired(diffs):
    """Mean paired change in points. Tied workflows stay in n; no spread means no interval."""
    n, mean = len(diffs), sum(diffs) / len(diffs)
    interval = None
    if any(d != diffs[0] for d in diffs):
        half = _t975(n - 1) * math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n * (n - 1)))
        interval = [max(-100.0, 100 * (float(mean) - half)), min(100.0, 100 * (float(mean) + half))]
    return dict(points=float(100 * mean), interval95=interval, higher=sum(d > 0 for d in diffs),
                lower=sum(d < 0 for d in diffs), tied=sum(d == 0 for d in diffs))


def evaluate(plan, traces, labels):
    """``labels`` maps each planned proposal to solved, harmed or neutral, once for both arms."""
    owner = check_plan(plan)
    need(type(labels) is dict and labels.keys() == owner.keys(), "labels must cover exactly the planned proposals")
    need(all(type(x) is str and x in SHIPPED for x in labels.values()), "labels must be solved, harmed or neutral")
    need(type(traces) is dict and traces.keys() == set(ARMS), "expected control and treatment traces")
    episodes = plan["episodes"]
    rows = {a: _decisions(traces[a], plan["arms"][a], episodes) for a in ARMS}

    flips, checks = Counter(), Counter()
    ends = {a: defaultdict(Counter) for a in ARMS}
    lost, other = [], 0
    for key, episode in episodes.items():
        queue, pair, shipped = episode["queue"], [], []
        for arm in ARMS:
            at, spent = ship(rows[arm][key], plan["budget"])
            shipped.append(None if at is None else queue[at])
            pair.append("abstained" if at is None else labels[queue[at]])
            ends[arm][episode["workflow"]][pair[-1]] += 1
            checks[arm] += spent
        flips[tuple(pair)] += 1
        other += pair[0] == pair[1] and shipped[0] != shipped[1]
        if pair[0] == "solved" != pair[1]:
            lost.append(key)

    names = sorted(ends["control"])
    size = {w: sum(ends["control"][w].values()) for w in names}

    def change(end):
        return _paired([Fraction(ends["treatment"][w][end] - ends["control"][w][end], size[w]) for w in names])

    solved, harmed = change("solved"), change("harmed")
    reasons, decision = [], "unresolved"
    interval, floor = solved["interval95"], plan["min_gain_points"]
    if interval is None:
        reasons.append("every workflow changed equally, so there is no interval")
    elif interval[1] < floor:
        decision = "hold"
        reasons.append("the interval rules out the minimum gain")
    elif interval[0] < floor:
        reasons.append("the interval includes gains below the minimum")
    else:
        reasons.append("descriptive only: the interval cannot establish a population gain or exclude rare harm")
    if harmed["points"] > plan["max_harm_points"]:
        decision = "hold"
        reasons.append("harmful shipments rose past the limit")
    total = len(episodes)
    return dict(
        scope=SCOPE, decision=decision, reasons=reasons, workflows=len(names), episodes=total, budget=plan["budget"],
        arms={a: dict({e: sum(ends[a][w][e] for w in names) for e in ENDS}, checks=checks[a]) for a in ARMS},
        change={"solved": solved, "harmed": harmed, "abstained": change("abstained")},
        flips={a: {b: flips[a, b] for b in ENDS} for a in ENDS},  # control end -> treatment end
        completion=dict(gained=sum(flips[a, "solved"] for a in ENDS[1:]), lost=len(lost),
                        tied=total - sum(flips[p] for p in flips if "solved" in p and p[0] != p[1])),
        same_end_other_proposal=other, lost_episodes=sorted(lost),
        by_workflow={w: dict(episodes=size[w], **{a: {e: ends[a][w][e] for e in ENDS} for a in ARMS}) for w in names})
