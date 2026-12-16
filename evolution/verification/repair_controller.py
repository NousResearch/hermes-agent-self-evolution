"""Host-side retry policy. Only trusted adapters handle model I/O and isolated workers."""


def _failures(source, cases, grade):
    if not isinstance(grade, tuple) or len(grade) != 2:
        return None
    tested, results = grade
    if (tested != source or not isinstance(results, dict) or results.keys() != cases
            or any(type(value) is not bool for value in results.values())):
        return None
    return {key for key, passed in results.items() if not passed}


def run(source, cases, verify, evidence, propose, *, budget, reserve, attempts):
    """Advance only on a strict subset of remaining failures, never on counts alone.

    Use immutable source IDs, a frozen test contract and integer billing units.
    verify(id) returns (tested_id, {case: passed}); evidence(id) returns a
    confirmed public example or None. propose(id, example) returns (new_id
    or None, billed). Adapters must persist receipts before returning and
    enforce the per-request reserve. Exceptions abort, never retry blindly.
    """
    if not all(type(n) is int and n > 0 for n in (budget, reserve, attempts)):
        raise ValueError("expected positive integer limits")
    cases = frozenset(cases)
    if not cases or not isinstance(source, str) or not source:
        raise ValueError("missing contract or checkpoint")
    failed = _failures(source, cases, verify(source))
    ledger = []
    spent = 0

    def finish(reason):
        return dict(source=source, spent=spent, ledger=ledger, stop=reason)

    if failed is None:
        return finish("unverified")
    while failed:
        if len(ledger) >= attempts:
            return finish("attempts")
        if spent + reserve > budget:
            return finish("budget")
        example = evidence(source)
        if example is None:
            return finish("no_evidence")
        candidate, cost = propose(source, example)
        if type(cost) is not int or cost < 0:
            raise ValueError("missing or invalid charge; reconcile before resuming")
        spent += cost
        row = dict(parent=source, candidate=candidate, cost=cost, decision="invalid")
        ledger.append(row)
        if cost > reserve:
            row["decision"] = "overrun"
            return finish("overrun")
        if not isinstance(candidate, str) or not candidate:
            continue
        remaining = _failures(candidate, cases, verify(candidate))
        if remaining is None:
            row["decision"] = "unverified"
            return finish("unverified")
        row.update(fixed=len(failed - remaining), lost=len(remaining - failed))
        if remaining < failed:
            row["decision"] = "advance"
            source, failed = candidate, remaining
        elif remaining == failed:
            row["decision"] = "unchanged"
        else:
            row["decision"] = "regression"
    return finish("passed")
