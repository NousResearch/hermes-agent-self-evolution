"""Content transitions from one trusted host capture stream; no worker or grader calls."""

from .repair_checkpoint import recover


def _state(snapshot, store, row):
    count = row.get("count")
    if row.get("eligible") is True:
        address = row.get("sha256")
        if not isinstance(address, str) or "rejected" in row or type(count) is not int:
            raise ValueError("invalid eligible receipt")
        edits = recover(snapshot, store, address)
        if not edits or len(edits) != count:
            raise ValueError("checkpoint size mismatch")
        return address, edits
    rejected = row.get("rejected")
    if row.get("eligible") is not False or "sha256" in row or not isinstance(rejected, dict) or not rejected:
        raise ValueError("invalid rejection receipt")
    if "unchanged" in rejected:
        if (type(count) is not int or count != 0 or type(rejected["unchanged"]) is not int
                or rejected != {"unchanged": 1}):
            raise ValueError("invalid baseline receipt")
        return None, {}
    return None, None


def transitions(snapshot, store, receipts):
    """Compare adjacent captures from a single immutable base and fixed edit scope.

    'new' and 'return' refer to observed candidate identities, not fitness.
    A missing step or rejected workspace prevents comparison across that gap.
    """
    seen = set()
    result = []
    last = previous = None
    for row in receipts:
        step = row.get("step") if isinstance(row, dict) else None
        if type(step) is not int or step < 0 or (last is not None and step <= last):
            raise ValueError("expected ordered capture receipts")
        address, current = _state(snapshot, store, row)
        changed = None
        if current is None:
            event = "unobserved"
        elif last is None:
            event = "initial"
        elif previous is None or step != last + 1:
            event = "unknown"
        else:
            changed = sum(previous.get(k) != current.get(k) for k in previous.keys() | current.keys())
            if not changed:
                event = "repeat"
            elif not current:
                event = "restore"
            else:
                event = "return" if address in seen else "new"
        if address is not None:
            seen.add(address)
        result.append(dict(step=step, event=event, changed_files=changed))
        last, previous = step, current
    if not result:
        raise ValueError("expected at least one capture")
    return result
