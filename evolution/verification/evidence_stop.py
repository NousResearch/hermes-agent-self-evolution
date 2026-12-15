"""Report externally graded evidence timing without retaining tool or answer text."""
from collections import Counter
from math import fsum

from .economics import summarize


def report(*, model, provider, attempts, request_cap=None):
    full = _summarize(model, provider, attempts)
    if request_cap is None:
        return full
    if type(request_cap) is not int or request_cap < 1:
        raise ValueError("expected a positive integer request cap")

    prefixes = {}
    suffix_costs = []
    continued = 0
    for key, rows in attempts.items():
        prefix = rows[:request_cap]
        if len(rows) > request_cap:
            # The last request was charged, but its proposed actions would not run.
            prefix[-1] = dict(prefix[-1], kind="pending", calls=0, evidence=False)
            continued += 1
            suffix_costs.extend(row["cost"] for row in rows[request_cap:])
        prefixes[key] = prefix
    cut = _summarize(model, provider, prefixes)
    beyond = dict(continued=continued, verified=full["verified"] - cut["verified"],
                  unobserved=cut["terminal"].get("pending", 0) - continued,
                  requests=len(suffix_costs), cost=fsum(suffix_costs))
    return dict(**full, request_cap=request_cap, at_cap=cut, beyond_cap=beyond)


def _summarize(model, provider, attempts):
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if not isinstance(attempts, dict) or not attempts:
        raise ValueError("expected attempts")
    terminal = Counter()
    seen = set()
    verified = set()
    calls = batches_after = calls_after = with_evidence = writes = 0
    for key, rows in attempts.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected metered requests")
        available = False
        for i, row in enumerate(rows):
            rid = row["id"]
            if not isinstance(rid, str) or not rid.strip() or rid in seen or row["provider"] != provider:
                raise ValueError("missing, duplicate or mismatched request")
            seen.add(rid)
            cache = row["cache"]
            write = cache["cache_write_tokens"]
            if type(write) is not int or write < 0 or write + cache["cached_tokens"] > row["prompt"]:
                raise ValueError("invalid cache accounting")
            writes += write
            count, evidence, kind = row["calls"], row["evidence"], row["kind"]
            if type(evidence) is not bool or type(count) is not int or count < 0:
                raise ValueError("invalid batch fields")
            if i < len(rows) - 1:
                if kind != "batch" or not count:
                    raise ValueError("expected an executed batch")
                calls += count
                if available:
                    batches_after += 1
                    calls_after += count
                available |= evidence
            elif count or evidence or kind not in ("verified", "other", "empty", "pending", "length"):
                raise ValueError("expected a terminal request without executed actions")
        terminal[kind] += 1
        with_evidence += available
        if kind == "verified":
            if not available:
                raise ValueError("verified answer without prior evidence")
            verified.add(key)
    totals = summarize(model, attempts, verified)
    return dict(**totals, provider=provider, terminal=dict(terminal), cache_writes=writes,
                calls=calls, with_evidence=with_evidence, post_evidence_batches=batches_after,
                post_evidence_calls=calls_after)
