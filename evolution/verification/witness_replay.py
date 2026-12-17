"""Audit a frozen regression corpus against its origins and disjoint challenges."""
import re

from .evidence_stop import _bound_probes


def _index(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected nonempty probe batches")
    by_state = {}
    for row in rows:
        state = row["state"]
        if not isinstance(state, str) or not re.fullmatch("[0-9a-f]{64}", state) or state in by_state:
            raise ValueError("expected distinct source hashes within a partition")
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise ValueError("expected a request identifier")
        results = dict(_bound_probes(row))
        if not results or len(results) != len(row["probes"]):
            raise ValueError("missing or duplicate probe")
        by_state[state] = results
    return by_state


def screen(*, clean, origins, replay, challenges):
    baseline = _index([clean])
    discovered = _index(origins)
    reruns = _index(replay)
    unseen = _index(challenges)
    if discovered.keys() != reruns.keys():
        raise ValueError("replay must cover exactly the discovery states")
    if baseline.keys() & discovered.keys() or unseen.keys() & (baseline.keys() | discovered.keys()):
        raise ValueError("clean, discovery and challenge sources must be disjoint")

    discovery_ids = {(row["state"], row["id"]) for row in origins}
    if any((row["state"], row["id"]) in discovery_ids for row in replay):
        raise ValueError("replay needs a fresh request for each origin")

    witnesses = set()
    unreproduced = []
    for state, outcomes in discovered.items():
        failures = {key for key, passed in outcomes.items() if not passed}
        if not failures:
            raise ValueError("each origin needs a failing witness")
        witnesses.update(failures)
        if any(reruns[state].get(key) != passed for key, passed in outcomes.items() if key in reruns[state]):
            unreproduced.append(state)
    for partition in (baseline, reruns, unseen):
        if any(row.keys() != witnesses for row in partition.values()):
            raise ValueError("replay requires the exact union of failing probes")
    clean_passed = all(baseline[clean["state"]].values())
    missed = sorted(state for state, row in unseen.items() if all(row.values()))
    return dict(witnesses=len(witnesses), clean_passed=clean_passed,
                unreproduced=sorted(unreproduced), missed=missed,
                hold=not clean_passed or bool(unreproduced or missed))
