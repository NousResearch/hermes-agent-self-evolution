"""Compare directed witnesses on one ordered history, not counts of test variants."""


def _changes(suite, direction):
    hits = set()
    flips = 0
    for outcomes in suite.values():
        for i, pair in enumerate(zip(outcomes, outcomes[1:])):
            if pair == direction:
                hits.add(i)
                flips += 1
    return hits, flips


def screen(*, revisions, reference, candidate):
    def named(key):
        return isinstance(key, str) and bool(key) and key == key.strip()

    if (not isinstance(revisions, list) or len(revisions) < 2 or not all(map(named, revisions))
            or len(set(revisions)) != len(revisions)):
        raise ValueError("expected at least two distinct revision identifiers in chronological order")
    for suite in (reference, candidate):
        if not isinstance(suite, dict) or not suite or not all(map(named, suite)):
            raise ValueError("expected a nonempty mapping of test identifiers to outcomes")
        for row in suite.values():
            if not isinstance(row, str) or len(row) != len(revisions) or set(row) - {"P", "F"}:
                raise ValueError("expected one P or F per revision for every test")

    def edges(indices):
        return [[revisions[i], revisions[i + 1]] for i in sorted(indices)]

    report = {}
    for label, direction in (("fixes", ("F", "P")), ("regressions", ("P", "F"))):
        base, base_count = _changes(reference, direction)
        trial, trial_count = _changes(candidate, direction)
        report[label] = dict(reference_flips=base_count, candidate_flips=trial_count,
                             shared=edges(base & trial), missed=edges(base - trial),
                             added=edges(trial - base))
    preserved = not any(row["missed"] for row in report.values())
    adds = any(row["added"] for row in report.values())
    calibrated = any(row["reference_flips"] for row in report.values())
    return dict(**report, no_observed_loss=preserved, reference_signal=calibrated,
                hold=not (calibrated and preserved and adds))
