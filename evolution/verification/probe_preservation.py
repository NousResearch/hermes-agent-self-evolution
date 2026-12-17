"""Compare test suites on the same frozen source and one-fault variants."""
import re

from .evidence_stop import _bound_probes


def screen(*, clean, faults):
    if not isinstance(faults, dict) or not faults:
        raise ValueError("expected at least one fault")
    states = set()

    def results(row):
        state = row["state"]
        if not isinstance(state, str) or not re.fullmatch("[0-9a-f]{64}", state) or state in states:
            raise ValueError("each source must have a distinct SHA-256")
        states.add(state)
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise ValueError("missing request ID")
        suites = {}
        for arm in ("reference", "candidate"):
            batch = dict(id=row["id"], state=state, probes=row[arm])
            outcomes = dict(_bound_probes(batch))
            if not outcomes or len(outcomes) != len(row[arm]):
                raise ValueError("expected nonempty suites without duplicate probes")
            suites[arm] = outcomes
        ref, trial = suites["reference"], suites["candidate"]
        if any(ref[key] != trial[key] for key in ref.keys() & trial.keys()):
            raise ValueError("conflicting verdicts for the same probe and source")
        return suites

    baseline = results(clean)
    detected = {arm: set() for arm in baseline}
    for name, row in faults.items():
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("expected a fault identifier")
        for arm, outcomes in results(row).items():
            if outcomes.keys() != baseline[arm].keys():
                raise ValueError("probe inventory changed between clean and fault")
            if any(baseline[arm][key] and not passed for key, passed in outcomes.items()):
                detected[arm].add(name)

    ref, trial = detected["reference"], detected["candidate"]
    clean_passed = all(all(outcomes.values()) for outcomes in baseline.values())
    return dict(clean_passed=clean_passed, retained=sorted(ref & trial), lost=sorted(ref - trial),
                added=sorted(trial - ref), blind=sorted(faults.keys() - ref - trial),
                hold=not (clean_passed and ref and trial == faults.keys()))
