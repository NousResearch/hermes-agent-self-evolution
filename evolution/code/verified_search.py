"""Two-stage sealed code-repair verifier (issue #118, verifier layer only).

Stage one searches scripted patch candidates against public visible checks
and a sealed *selection* set. Stage two scores the frozen winner and the
frozen baseline exactly once on a disjoint sealed *confirmation* set, after
the search is frozen. This closes the #128 review gap where both arms were
scored on the same checks that selected the winner, so the reported gain
could never be negative.

Flow:

1. ``seal`` partitions a public case grid into visible, selection and
   confirmation sets. The manifest carries the visible checks and salted
   SHA-256 commitments (plus counts) for the two sealed sets. The sealed file
   holds the sealed cases, their expected outputs and the salt, and must live
   outside the candidate workspace.
2. ``search`` applies each candidate to a fixture workspace, runs visible
   then selection checks through a trusted oracle, records a hash-chained
   patch/revert trace, caches rejections, and reverts after every attempt.
3. ``freeze`` binds the winner, trace head, cache digest and contract after
   scanning every pre-freeze artifact for confirmation-set leakage.
4. ``confirm`` replays the trace and cache, re-runs the full visible suite on
   the winner, then scores both arms on the confirmation set once. A receipt
   makes the scoring one-shot per freeze. Acceptance requires a confirmed
   improvement, zero regressions and a clean full suite; anything else is
   rejected, never accepted by default.
5. ``replay`` recomputes the verdict from raw inputs and requires
   byte-identical output.

The mutation loop itself stays out of scope (issue #116). Candidates here are
trusted, scripted patches; this is a replay contract, not a sandbox for
hostile code. No model, keys, network or GPU are used.
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import tempfile
from pathlib import Path

from evolution.code import repair_fixture as fixture
from evolution.code.repair_trace import (
    TOOL_FILE, append, apply, cache_digest, cache_key, canonical, head,
    read_source, replay_cache, replay_patches, revert, sha256, verify,
)

SCHEMA = "hermes.code.verified_search/1"
_SOURCES = ("verified_search.py", "repair_trace.py", "repair_fixture.py")


def grader_digest():
    """Digest of the grading sources; a changed grader invalidates old seals."""
    here = Path(__file__).parent
    return sha256(b"".join(sha256((here / name).read_bytes()).encode() for name in _SOURCES))


def _contract(manifest):
    return sha256(canonical([sha256(canonical(manifest)), manifest["grader_sha256"],
                             manifest["fixture_sha256"]]))


def _inputs(case):
    return [case["total"], case["width"], case["start"]]


def _with_expected(case):
    return dict(case, expected=list(fixture.reference(case)))


def commitment(salt, tag, cases):
    return sha256(bytes.fromhex(salt) + tag.encode() + canonical(cases))


def _validate_cases(cases):
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("expected a nonempty case list")
    ids = []
    for case in cases:
        if (not isinstance(case, dict)
                or any(type(case.get(k)) is not int for k in ("total", "width", "start"))
                or not 0 < case["width"] <= case["total"] or case["start"] < 0
                or case.get("id") != fixture.case_id(case)):
            raise ValueError("malformed case")
        ids.append(case["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ids")


def _assert_disjoint(*groups):
    for i, left in enumerate(groups):
        for right in groups[i + 1:]:
            lids = {c["id"] for c in left}
            rids = {c["id"] for c in right}
            if lids & rids:
                raise ValueError(f"sealed sets overlap on case id {sorted(lids & rids)[0]}")
            lcontent = {canonical(_inputs(c)) for c in left}
            rcontent = {canonical(_inputs(c)) for c in right}
            if lcontent & rcontent:
                raise ValueError("sealed sets overlap on case content")


def _scan_leaks(text, cases, where):
    for case in cases:
        if (case["id"] in text or canonical(_inputs(case)).decode() in text
                or canonical(case).decode() in text):
            raise ValueError(f"sealed case {case['id']} leaked into {where}")


def seal(*, seed, salt=None, universe=None, visible=None):
    """Partition the grid; commit to both sealed sets without revealing them."""
    if type(seed) is not int:
        raise ValueError("seed must be an int fixed before looking at candidates")
    universe = tuple(universe if universe is not None else fixture.cases())
    visible = tuple(visible if visible is not None else fixture.VISIBLE)
    _validate_cases(universe)
    _validate_cases(visible)
    vids = {c["id"] for c in visible}
    if not vids <= {c["id"] for c in universe}:
        raise ValueError("visible checks must come from the universe")
    reasons = [fixture.check(fixture.BUGGY_SOURCE, c) for c in visible]
    if not any(r is not None for r in reasons) or not any(r is None for r in reasons):
        raise ValueError("visible set needs a reproduced failure and a preserved pass")
    rest = [c for c in universe if c["id"] not in vids]
    random.Random(seed).shuffle(rest)
    cut = max(1, len(rest) * 2 // 3)
    selection, confirmation = rest[:cut], rest[cut:]
    if not selection or not confirmation:
        raise ValueError("universe too small to split")
    salt = salt or secrets.token_hex(32)
    if not isinstance(salt, str) or len(salt) != 64:
        raise ValueError("salt must be 32 random bytes in hex")
    sel = [_with_expected(c) for c in selection]
    con = [_with_expected(c) for c in confirmation]
    vis = [_with_expected(c) for c in visible]
    manifest = {
        "schema": SCHEMA, "seed": seed,
        "grader_sha256": grader_digest(),
        "fixture_sha256": sha256(fixture.BUGGY_SOURCE.encode()),
        "universe_sha256": sha256(canonical([_inputs(c) for c in universe])),
        "universe_count": len(universe),
        "visible": vis,
        "selection": {"count": len(sel), "commitment": commitment(salt, "selection", sel)},
        "confirmation": {"count": len(con), "commitment": commitment(salt, "confirmation", con)},
    }
    _assert_disjoint(vis, sel, con)
    _scan_leaks(canonical(manifest).decode(), [*sel, *con], "manifest")
    sealed = {
        "schema": SCHEMA, "salt": salt, "selection": sel, "confirmation": con,
        "universe": [_inputs(c) for c in universe],
        "manifest_sha256": sha256(canonical(manifest)),
    }
    return manifest, sealed


def _open(manifest, sealed):
    if manifest.get("schema") != SCHEMA or sealed.get("schema") != SCHEMA:
        raise ValueError("unknown schema")
    if sealed.get("manifest_sha256") != sha256(canonical(manifest)):
        raise ValueError("sealed file belongs to a different manifest")
    if manifest.get("grader_sha256") != grader_digest():
        raise ValueError("grader changed since the sets were sealed")
    if manifest.get("fixture_sha256") != sha256(fixture.BUGGY_SOURCE.encode()):
        raise ValueError("fixture target changed since the sets were sealed")
    salt = sealed.get("salt")
    sel, con = sealed.get("selection"), sealed.get("confirmation")
    if not isinstance(salt, str) or len(salt) != 64 or not isinstance(sel, list) or not isinstance(con, list):
        raise ValueError("malformed sealed file")
    for name, cases in (("selection", sel), ("confirmation", con)):
        if (len(cases) != manifest[name]["count"]
                or commitment(salt, name, cases) != manifest[name]["commitment"]):
            raise ValueError(f"{name} set does not match its commitment")
    vis = manifest.get("visible")
    _validate_cases(vis)
    _validate_cases(sel)
    _validate_cases(con)
    universe = sealed.get("universe")
    if (not isinstance(universe, list) or len(universe) != manifest.get("universe_count")
            or sha256(canonical(universe)) != manifest.get("universe_sha256")):
        raise ValueError("universe does not match its commitment")
    _assert_disjoint(vis, sel, con)
    covered = sorted(canonical(_inputs(c)) for group in (vis, sel, con) for c in group)
    if covered != sorted(canonical(i) for i in universe):
        raise ValueError("splits do not partition the universe")
    _scan_leaks(canonical(manifest).decode(), [*sel, *con], "manifest")
    return sel, con


def _roster(candidates, confirmation):
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("expected a nonempty candidate roster")
    ids = []
    for cand in candidates:
        if (not isinstance(cand, dict) or not isinstance(cand.get("id"), str) or not cand["id"]
                or not isinstance(cand.get("source"), str) or not cand["source"].strip()):
            raise ValueError("malformed candidate")
        _scan_leaks(cand["source"], confirmation, f"candidate {cand['id']}")
        ids.append(cand["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate candidate ids")
    return tuple(candidates)


def _report(status, winner, calls, events, cache, rejections, contract, manifest):
    return {
        "schema": SCHEMA, "status": status, "winner": winner, "calls": calls,
        "events": events, "trace_sha256": head(events),
        "cache": cache, "cache_sha256": cache_digest(cache),
        "rejections": rejections, "contract": contract,
        "manifest_sha256": sha256(canonical(manifest)),
    }


def search(manifest, sealed, workspace, candidates, *, budget):
    """Stage one: visible checks then sealed selection checks, first survivor wins.

    The workspace must start at the fixture bug and is reverted after every
    attempt, including budget exhaustion. The oracle never returns sealed
    expected outputs to the workspace; trace events name case ids only.
    """
    sel, con = _open(manifest, sealed)
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive int")
    original = read_source(workspace)
    _scan_leaks(original, con, "workspace")
    if original != fixture.BUGGY_SOURCE:
        raise ValueError("workspace must start at the fixture bug")
    roster = _roster(candidates, con)
    contract = _contract(manifest)
    events, cache, rejections = [], {}, []
    calls = 0

    def restore():
        nonlocal events
        before = sha256(read_source(workspace).encode())
        revert(workspace, original)
        events = append(events, "revert", before_sha256=before,
                        after_sha256=sha256(original.encode()))

    for cand in roster:
        patch_sha = sha256(cand["source"].encode())
        key = cache_key(patch_sha, contract)
        if key in cache:
            events = append(events, "cache_hit", candidate=cand["id"], key=key)
            continue
        before = apply(workspace, cand["source"])
        events = append(events, "apply", candidate=cand["id"], patch_sha256=patch_sha,
                        before_sha256=before, after_sha256=patch_sha, source=cand["source"])
        failure = None
        for stage, cases in (("visible", manifest["visible"]), ("selection", sel)):
            for case in cases:
                if calls >= budget:
                    restore()
                    return _report("exhausted", None, calls, events, cache, rejections,
                                   contract, manifest)
                calls += 1
                reason = fixture.check(cand["source"], case)
                events = append(events, stage, candidate=cand["id"], case=case["id"],
                                ok=reason is None, reason=reason)
                if reason is not None:
                    failure = (stage, case, reason)
                    break
            if failure:
                break
        if failure:
            stage, case, reason = failure
            cache[key] = {"stage": stage, "case": case, "reason": reason, "source": cand["source"]}
            rejections.append({"candidate": cand["id"], "stage": stage,
                               "case": case["id"], "reason": reason})
            events = append(events, "reject", candidate=cand["id"], stage=stage,
                            case=case["id"], reason=reason)
        else:
            restore()
            winner = {"id": cand["id"], "sha256": patch_sha, "source": cand["source"]}
            return _report("candidate", winner, calls, events, cache, rejections,
                           contract, manifest)
        restore()
    return _report("no_solution", None, calls, events, cache, rejections, contract, manifest)


def freeze(manifest, sealed, report, workspace):
    """Bind the search result; refuse any confirmation leakage before freeze."""
    _, con = _open(manifest, sealed)
    if read_source(workspace) != fixture.BUGGY_SOURCE:
        raise ValueError("workspace was not reverted to the baseline")
    if not isinstance(report, dict) or report.get("status") != "candidate":
        raise ValueError("only a successful search can be frozen")
    if report.get("manifest_sha256") != sha256(canonical(manifest)):
        raise ValueError("report belongs to a different manifest")
    if report.get("contract") != _contract(manifest):
        raise ValueError("report contract mismatch")
    verify(report["events"], report["trace_sha256"])
    if report.get("cache_sha256") != cache_digest(report["cache"]):
        raise ValueError("cache does not match its digest")
    winner = report["winner"]
    if sha256(winner["source"].encode()) != winner["sha256"]:
        raise ValueError("winner source does not match its hash")
    _scan_leaks(canonical([report["events"], report["cache"], winner["source"],
                           read_source(workspace)]).decode(), con, "frozen search artifacts")
    return {
        "schema": SCHEMA,
        "manifest_sha256": sha256(canonical(manifest)),
        "grader_sha256": manifest["grader_sha256"],
        "fixture_sha256": manifest["fixture_sha256"],
        "contract": report["contract"],
        "winner_id": winner["id"], "winner_sha256": winner["sha256"],
        "trace_sha256": report["trace_sha256"], "cache_sha256": report["cache_sha256"],
        "calls": report["calls"],
    }


def _receipt_path(store, frozen):
    return Path(store) / (sha256(canonical(frozen)) + ".json")


def _check_frozen(manifest, frozen, report, workspace, roster):
    if frozen.get("schema") != SCHEMA:
        raise ValueError("unknown freeze schema")
    expected = {
        "manifest_sha256": sha256(canonical(manifest)),
        "grader_sha256": manifest["grader_sha256"],
        "fixture_sha256": manifest["fixture_sha256"],
        "contract": _contract(manifest),
    }
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(f"freeze record mismatch: {key}")
    if read_source(workspace) != fixture.BUGGY_SOURCE:
        raise ValueError("workspace was not reverted to the baseline")
    winner = next((c for c in roster if sha256(c["source"].encode()) == frozen.get("winner_sha256")), None)
    if winner is None or winner["id"] != frozen.get("winner_id"):
        raise ValueError("frozen winner is not in the roster")
    if report.get("manifest_sha256") != expected["manifest_sha256"] or report.get("contract") != expected["contract"]:
        raise ValueError("report does not match the freeze record")
    verify(report["events"], frozen["trace_sha256"])
    if report.get("cache_sha256") != frozen["cache_sha256"] or report["cache_sha256"] != cache_digest(report["cache"]):
        raise ValueError("cache does not match the freeze record")
    if report["winner"]["sha256"] != frozen["winner_sha256"]:
        raise ValueError("report winner does not match the freeze record")
    # Search selects the first survivor. Replaying just the winner misses a
    # different earlier candidate (including a cached rejection).
    attempts = [e for e in report["events"] if e["kind"] in ("apply", "cache_hit")]
    if (not attempts or len(attempts) > len(roster)
            or attempts[-1]["candidate"] != winner["id"]
            or attempts[-1]["kind"] != "apply"):
        raise ValueError("search prefix does not match the roster")
    for index, (event, candidate) in enumerate(zip(attempts, roster)):
        digest = sha256(candidate["source"].encode())
        key = cache_key(digest, frozen["contract"])
        if event["kind"] == "apply":
            matches = event["patch_sha256"] == digest
        else:
            matches = event["key"] == key
        if event["candidate"] != candidate["id"] or not matches:
            raise ValueError("search prefix does not match the roster")
        if index < len(attempts) - 1 and key not in report["cache"]:
            raise ValueError("earlier candidate lacks a cached rejection")
    return winner


def _confirm(manifest, sealed, frozen, report, workspace, candidates, *, store, consume):
    sel, con = _open(manifest, sealed)
    roster = _roster(candidates, con)
    winner = _check_frozen(manifest, frozen, report, workspace, roster)
    replay_cache(report["cache"], frozen["contract"], fixture.check,
                 stages={"visible": manifest["visible"], "selection": sel})
    with tempfile.TemporaryDirectory() as directory:
        replay_ws = Path(directory)
        (replay_ws / TOOL_FILE).write_bytes(fixture.BUGGY_SOURCE.encode())
        replay_patches(replay_ws, report["events"], fixture.BUGGY_SOURCE)
    if any(fixture.check(winner["source"], c) is not None for c in sel):
        raise ValueError("frozen winner fails the sealed selection set")
    visible_failures = [c["id"] for c in manifest["visible"]
                        if fixture.check(winner["source"], c) is not None]
    reasons = []
    if visible_failures:
        reasons.append(f"full-suite gate: {len(visible_failures)} visible checks fail on the winner")
    trace = sha256(canonical(frozen))
    if consume:
        # Fail closed after interruption: a partial grade still used the holdout.
        receipt = _receipt_path(store, frozen)
        receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            receipt.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            raise ValueError("confirmation already consumed for this freeze") from None
    adaptive = frozen_arm = None
    if not visible_failures:
        adaptive, frozen_arm = [], []
        for case in sorted(con, key=lambda c: c["id"]):
            a = fixture.check(winner["source"], case) is None
            f = fixture.check(fixture.BUGGY_SOURCE, case) is None
            adaptive.append(a)
            frozen_arm.append(f)
            trace = sha256(f"{trace}:{case['id']}:adaptive:{a}:frozen:{f}".encode())
        regressions = sum(f and not a for a, f in zip(adaptive, frozen_arm))
        improvements = sum(a and not f for a, f in zip(adaptive, frozen_arm))
        delta = (sum(adaptive) - sum(frozen_arm)) / len(con)
        if sum(adaptive) != len(con):
            reasons.append(f"{len(con) - sum(adaptive)} confirmation cases fail on the winner")
        if regressions:
            reasons.append(f"{regressions} confirmation regressions (limit 0)")
        if sum(frozen_arm) == len(con):
            reasons.append("confirmation set does not distinguish the arms")
        if delta <= 0:
            reasons.append("no confirmed improvement over the frozen baseline")
    body = {
        "schema": SCHEMA,
        "decision": "reject" if reasons else "accept",
        "reasons": reasons,
        "confirmation_cases": len(con),
        "adaptive_pass": None if adaptive is None else sum(adaptive),
        "frozen_pass": None if frozen_arm is None else sum(frozen_arm),
        "delta": None if adaptive is None else round((sum(adaptive) - sum(frozen_arm)) / len(con), 6),
        "regressions": None if adaptive is None else sum(f and not a for a, f in zip(adaptive, frozen_arm)),
        "improvements": None if adaptive is None else sum(a and not f for a, f in zip(adaptive, frozen_arm)),
        "visible_failures": visible_failures,
        "inputs": {
            "manifest_sha256": sha256(canonical(manifest)),
            "frozen_sha256": sha256(canonical(frozen)),
            "grader_sha256": manifest["grader_sha256"],
            "fixture_sha256": manifest["fixture_sha256"],
            "winner_sha256": frozen["winner_sha256"],
            "trace_sha256": frozen["trace_sha256"],
            "cache_sha256": frozen["cache_sha256"],
            "selection_commitment": manifest["selection"]["commitment"],
            "confirmation_commitment": manifest["confirmation"]["commitment"],
        },
        "grade_trace_sha256": trace,
    }
    verdict = dict(body, verdict_sha256=sha256(canonical(body)))
    if consume:
        receipt.write_bytes(canonical({"frozen_sha256": sha256(canonical(frozen)),
                                       "verdict_sha256": verdict["verdict_sha256"]}))
    return verdict


def confirm(manifest, sealed, frozen, report, workspace, candidates, *, store):
    """Stage two: score the disjoint confirmation set once, after freeze."""
    return _confirm(manifest, sealed, frozen, report, workspace, candidates,
                    store=store, consume=True)


def replay(verdict, manifest, sealed, frozen, report, workspace, candidates, *, store):
    """Independently recompute a verdict; raise unless it matches exactly."""
    body = {k: v for k, v in verdict.items() if k != "verdict_sha256"}
    if verdict.get("verdict_sha256") != sha256(canonical(body)):
        raise ValueError("verdict file was edited after it was written")
    receipt = _receipt_path(store, frozen)
    if not receipt.is_file():
        raise ValueError("missing confirmation receipt")
    recorded = json.loads(receipt.read_text(encoding="utf-8"))
    if (recorded.get("frozen_sha256") != sha256(canonical(frozen))
            or recorded.get("verdict_sha256") != verdict["verdict_sha256"]):
        raise ValueError("receipt does not match this verdict")
    again = _confirm(manifest, sealed, frozen, report, workspace, candidates,
                     store=store, consume=False)
    if canonical(again) != canonical(verdict):
        raise ValueError("replay disagrees with the recorded verdict")
    return again


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--budget", type=int, default=20000)
    parser.add_argument("--salt", help="optional 64-hex salt for a reproducible demo seal")
    parser.add_argument("--roster", choices=("general", "overfit"), default="general",
                        help="overfit inserts a selection-memorizing patch before the general repair")
    args = parser.parse_args()
    manifest, sealed = seal(seed=args.seed, salt=args.salt)
    roster = list(fixture.roster())
    if args.roster == "overfit":
        sel, _ = _open(manifest, sealed)
        memorizer = {"id": "memorizer",
                     "source": fixture.overfit_source([*manifest["visible"], *sel])}
        roster.insert(-1, memorizer)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        workspace, store = root / "workspace", root / "receipts"
        workspace.mkdir()
        (workspace / TOOL_FILE).write_bytes(fixture.BUGGY_SOURCE.encode())
        report = search(manifest, sealed, workspace, roster, budget=args.budget)
        if report["status"] != "candidate":
            print(json.dumps({"status": report["status"], "calls": report["calls"]}))
            raise SystemExit(3)
        frozen = freeze(manifest, sealed, report, workspace)
        verdict = confirm(manifest, sealed, frozen, report, workspace, roster, store=store)
        replay(verdict, manifest, sealed, frozen, report, workspace, roster, store=store)
    print(json.dumps({
        "search": {"status": report["status"], "winner": report["winner"]["id"],
                   "calls": report["calls"], "rejections": report["rejections"],
                   "cache_hits": sum(e["kind"] == "cache_hit" for e in report["events"])},
        "verdict": verdict,
    }, indent=2))
    raise SystemExit(0 if verdict["decision"] == "accept" else 1)


if __name__ == "__main__":
    main()