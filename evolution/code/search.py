"""Finite counterexample-guided synthesis over trusted, in-process functions.

Only immutable integer vectors cross the search boundary. This is a replay
contract, not a sandbox for running untrusted code. No model or keys required.
"""

from hashlib import sha256
import json


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def synthesize(candidates, cases, check, *, contract, expected, budget):
    """Check in increasing cost order. Return the first survivor and a failure DAG.

    check(program, case) returns None or a named failed obligation. Never
    convert an exception or budget exhaustion into a successful verdict.
    The search never receives held-out samples. IDs refer to public fixtures.
    """
    candidates, cases = tuple(candidates), tuple(cases)
    if not cases or not candidates or budget < 1:
        raise ValueError("empty search")
    if digest([contract, candidates, cases]) != expected:
        raise ValueError("challenge changed")
    failures, witnesses = [], {}
    calls = 0
    for program in candidates:
        # Replay hard cases first; record which failure discovered each lemma.
        order = [*witnesses, *(i for i in range(len(cases)) if i not in witnesses)]
        for i in order:
            if calls >= budget:
                return dict(status="exhausted", calls=calls, failures=failures)
            calls += 1
            reason = check(program, cases[i])
            if reason is not None:
                failures.append(dict(program=program, reason=reason, case=i,
                                     witness_from=witnesses.get(i)))
                witnesses.setdefault(i, len(failures) - 1)
                break
        else:
            return dict(status="candidate", program=program, calls=calls, failures=failures,
                        witnesses=list(witnesses), challenge=expected)
    return dict(status="no_solution", calls=calls, failures=failures)
