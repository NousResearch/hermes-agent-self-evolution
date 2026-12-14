"""Describe one pair of completed runs without exposing action labels."""
from collections import Counter
import re


METERS = ("prompt", "output", "cache_read", "cache_write", "cost_nusd")


def _summarize(run):
    batches = []
    totals = Counter()
    turns = run["turns"]
    if not isinstance(turns, list) or not turns or type(run["success"]) is not bool:
        raise ValueError("need a completed run and boolean outcome")
    for i, turn in enumerate(turns):
        actions = turn["actions"]
        if not isinstance(actions, list) or any(not isinstance(x, str) or not x.strip() for x in actions):
            raise ValueError("expected action labels")
        if bool(actions) != (i < len(turns) - 1):
            raise ValueError("only the final request must have no actions")
        batches.append(Counter(actions))
        for key in METERS:
            if type(turn[key]) is not int or turn[key] < 0:
                raise ValueError("invalid request meter")
            totals[key] += turn[key]
        if not turn["prompt"] or turn["cache_read"] + turn["cache_write"] > turn["prompt"]:
            raise ValueError("invalid inclusive prompt count")
    totals["requests"] = len(batches)
    totals["calls"] = sum(b.total() for b in batches)
    return batches, totals


def _calls(batches):
    return Counter(action for batch in batches for action in batch.elements())


def compare(*, control, candidate):
    for key in ("model", "provider", "initial"):
        if not isinstance(control[key], str) or not control[key].strip() or control[key] != candidate[key]:
            raise ValueError("unmatched pair")
    if not re.fullmatch("[0-9a-f]{64}", control["initial"]):
        raise ValueError("expected initial request SHA-256")
    left, baseline = _summarize(control)
    right, variant = _summarize(candidate)
    first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
    later = 0
    if first is not None:
        missing = left[first] - right[first]
        later = (missing & _calls(right[first + 1:])).total()
    a, b = _calls(left), _calls(right)
    delta = {k: variant[k] - v for k, v in baseline.items()}
    hold = not (control["success"] and candidate["success"]) or delta["cost_nusd"] > 0
    return dict(decision="hold" if hold else "diagnostic_only",
                first_batch=None if first is None else first + 1, later_matched=later,
                added=(b - a).total(), omitted=(a - b).total(), delta=delta,
                control=dict(baseline, success=control["success"]),
                candidate=dict(variant, success=candidate["success"]))