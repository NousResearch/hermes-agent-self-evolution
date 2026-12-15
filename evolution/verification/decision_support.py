"""Check training support for a positive-outcome estimator, without target labels."""
from collections import Counter, defaultdict
import re


def screen(*, training, target, min_families):
    if type(min_families) is not int or min_families < 1:
        raise ValueError("expected a positive family threshold")
    seen = set()
    families = defaultdict(set)
    positives = set()
    train_ids = set()
    affected = set()
    targets = set()
    observations = set()
    counts = Counter(unseen=0, sparse=0, no_positive=0, supported=0)
    for rows, labeled in ((training, True), (target, False)):
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected nonempty decision lists")
        fields = {"id", "family", "observation"}
        if labeled:
            fields.add("verified")
        for row in rows:
            if not isinstance(row, dict) or row.keys() != fields:
                raise ValueError("only training observations may have labels")
            key, family, state = row["id"], row["family"], row["observation"]
            if any(not isinstance(x, str) or not x or x != x.strip() for x in (key, family)) or key in seen:
                raise ValueError("expected distinct decision IDs and nonempty family IDs")
            seen.add(key)
            if not re.fullmatch("[0-9a-f]{64}", state):
                raise ValueError("expected lowercase observation SHA-256")
            if labeled:
                if type(row["verified"]) is not bool:
                    raise ValueError("expected boolean outcome")
                train_ids.add(family)
                families[state].add(family)
                if row["verified"]:
                    positives.add(state)
                continue
            if family in train_ids:
                raise ValueError("training and target families overlap")
            targets.add(family)
            observations.add(state)
            if state not in families:
                reason = "unseen"
            elif len(families[state]) < min_families:
                reason = "sparse"
            elif state not in positives:
                reason = "no_positive"
            else:
                reason = "supported"
            counts[reason] += 1
            if reason != "supported":
                affected.add(family)
    return dict(hold=bool(affected), observations=len(observations), target_rows=len(target),
                target_families=len(targets), affected_families=len(affected), **counts)
