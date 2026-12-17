"""Report externally graded evidence timing without retaining tool or answer text."""
from collections import Counter
from fractions import Fraction
from math import fsum
import re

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


def _steps(attempts):
    # A single cap applies to all attempts. Never pick cutoffs by case outcome.
    costs = Counter()
    wins = {}
    for key, rows in attempts.items():
        for depth, row in enumerate(rows, 1):
            costs[depth] += Fraction(str(row["cost"]))
            if row["kind"] == "verified":
                wins.setdefault(depth, set()).add(key)
    for depth in range(1, len(costs) + 1):
        yield depth, costs[depth], wins.get(depth, set())


def probe_receipt(*, request, state, check, contract, fixture, passed):
    """Encode a trusted verdict without saving the probe, input or output."""
    from hashlib import sha256

    return dict(request=request, state=state, check=check, passed=passed,
                contract=sha256(contract).hexdigest(), fixture=sha256(fixture).hexdigest())


def pytest_probes(report, *, request, state):
    """Project a complete trusted single-source pytest run into batch receipts."""
    import json

    from .order_equivalence import _check_fixtures, _check_inventory, _validate

    failed = _validate(report)
    _check_inventory(report)
    if not all(report.get(k) for k in ("inputs_sha256", "runtime", "test_files")):
        raise ValueError("pytest probes require frozen inputs, runtime and test inventory")
    if state != report["source_sha256"] or not isinstance(request, str) or not request.strip():
        raise ValueError("expected request and matching source snapshot")
    _check_fixtures(report, report)
    if report.get("unbound_runtime_imports"):  # receipts outlive this run; never bind late imports here
        raise ValueError("unbound runtime imports; declare helpers via --evidence-input")
    bindings = {k: report[k] for k in ("conftest_sha256", "imports_sha256") if k in report}
    check = "pytest-call-v3" if bindings else "pytest-call-v1"
    if bindings:
        # Collected test modules can supply fixtures or constants to each other.
        # Hash the inventory once, not once per covered node.
        from hashlib import sha256
        inventory = json.dumps(report["test_files"], sort_keys=True, separators=(",", ":"))
        bindings["inventory_sha256"] = sha256(inventory.encode()).hexdigest()
    probes = []
    for node in report["covered"]:
        parts = [report["runtime"], report["inputs_sha256"], report["test_files"][node]]
        if bindings:
            parts.append(bindings)
        contract = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
        probes.append(probe_receipt(request=request, state=state, check=check,
                                    contract=contract, fixture=node.encode(), passed=node not in failed))
    return probes


def _bound_probes(row):
    probes = row.get("probes")
    if not isinstance(probes, list) or "checks" in row:
        raise ValueError("expected probe receipts instead of check labels on every batch")
    for probe in probes:
        if probe["request"] != row["id"] or probe["state"] != row["state"]:
            raise ValueError("probe belongs to another request or snapshot")
        check = probe["check"]
        if not isinstance(check, str) or not check or check != check.strip() or type(probe["passed"]) is not bool:
            raise ValueError("invalid probe ID or verdict")
        for field in ("contract", "fixture"):
            if not isinstance(probe[field], str) or not re.fullmatch(r"[0-9a-f]{64}", probe[field]):
                raise ValueError("expected contract and fixture SHA-256")
        yield (check, probe["contract"], probe["fixture"]), probe["passed"]


def _final_checks(attempts, bound):
    """Trusted successful probes on each arm's own final snapshot, not tool counts."""
    result = {}
    for key, rows in attempts.items():
        final = rows[-1].get("state")
        passed, failed = set(), set()
        for row in rows:
            state = row.get("state")
            if not isinstance(state, str) or not re.fullmatch(r"[0-9a-f]{64}", state):
                raise ValueError("expected a snapshot SHA-256 on every request")
            if row["kind"] != "batch":
                if "checks" in row or "probes" in row:
                    raise ValueError("only executed batches can supply checks")
                continue
            if bound:
                for identity, ok in _bound_probes(row):
                    if state == final:
                        (passed if ok else failed).add(identity)
                continue
            checks = row.get("checks")
            if (not isinstance(checks, list)
                    or not all(isinstance(c, str) and c and c == c.strip() for c in checks)
                    or len(set(checks)) != len(checks)):
                raise ValueError("expected distinct passed check IDs for every batch")
            if state == final:
                passed.update(checks)
        result[key] = passed - failed
    return result


def frontier(*, model, provider, control, candidate):
    """Compare recorded prefixes under each control spend ceiling."""
    for attempts in (control, candidate):
        _summarize(model, provider, attempts)
    if control.keys() != candidate.keys():
        raise ValueError("expected the same cases in both arms")
    receipts = {row["id"] for rows in control.values() for row in rows}
    for key, rows in candidate.items():
        for i, row in enumerate(rows):
            if row["id"] in receipts and (i or row != control[key][0]):
                raise ValueError("only identical first receipts may be shared within a pair")
    track = any("checks" in row or "state" in row for arm in (control, candidate)
                for rows in arm.values() for row in rows)
    bound = any("probes" in row for arm in (control, candidate)
                for rows in arm.values() for row in rows)
    if track or bound:
        baseline = _final_checks(control, bound)
        proposed = _final_checks(candidate, bound)
    steps = iter(_steps(candidate))
    step = next(steps)
    cap = 0
    left_cost = right_cost = Fraction(0)
    left, right = set(), set()
    points = []
    for depth, cost, wins in _steps(control):
        left_cost += cost
        left.update(wins)
        while step and right_cost + step[1] <= left_cost:
            cap, extra, added = step
            right_cost += extra
            right.update(added)
            step = next(steps, None)
        points.append(dict(control_cap=depth, candidate_cap=cap, control_cost=float(left_cost),
                           candidate_cost=float(right_cost), control_verified=len(left),
                           candidate_verified=len(right), gained=len(right - left), lost=len(left - right)))
        if track or bound:
            points[-1]["lost_checks"] = sum(len(baseline[k] - proposed[k]) for k in left & right)
    return dict(points=points, hold=any(p["lost"] or p.get("lost_checks") for p in points))


def _summarize(model, provider, attempts):
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if not isinstance(attempts, dict) or not attempts:
        raise ValueError("expected attempts")
    terminal = Counter()
    seen = set()
    verified = set()
    calls = batches_after = calls_after = with_evidence = 0
    for key, rows in attempts.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected metered requests")
        available = False
        for i, row in enumerate(rows):
            rid = row["id"]
            if not isinstance(rid, str) or not rid.strip() or rid in seen or row["provider"] != provider:
                raise ValueError("missing, duplicate or mismatched request")
            seen.add(rid)
            cache = row.get("cache")
            if (not isinstance(cache, dict)
                    or not {"cached_tokens", "cache_write_tokens"} <= cache.keys()):
                raise ValueError("missing cache accounting")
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
    return dict(**totals, provider=provider, terminal=dict(terminal),
                calls=calls, with_evidence=with_evidence, post_evidence_batches=batches_after,
                post_evidence_calls=calls_after)