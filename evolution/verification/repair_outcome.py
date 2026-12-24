"""Compare trusted, isolated pytest runs against a predeclared repair contract."""
import re

from .order_equivalence import _check_fixtures, _skipped
from .scope_evidence import check

_UNSET = object()  # an explicit null must not read as "no policy"


def _pair(required, baseline, candidate):
    before, after = baseline["report"], candidate["report"]
    runtime = before.get("runtime")
    fields = {"implementation", "python", "platform", "machine", "pytest"}
    if (not isinstance(runtime, dict) or runtime.keys() != fields
            or not all(isinstance(v, str) and v.strip() for v in runtime.values())
            or runtime != after.get("runtime")):
        raise ValueError("missing or mismatched runtime; recollect both reports on the same runner")
    if "inputs_sha256" in before or "inputs_sha256" in after:
        digest = before.get("inputs_sha256")
        if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or digest != after.get("inputs_sha256")):
            raise ValueError("missing, invalid or mismatched evidence inputs; freeze the same files on both sides")
    _check_fixtures(before, after)
    # A test skipped in setup on both sides (a platform guard) runs nothing either way. A skip
    # set that moves could hide a target or a regression, so it must not move at all.
    skipped = _skipped(before) if isinstance(before.get("nodes"), dict) else set()
    if isinstance(after.get("nodes"), dict) and _skipped(after) != skipped:
        raise ValueError("skipped nodes differ between runs")
    scopes = []
    for run in (baseline, candidate):
        report = run["report"]
        scopes.append(check(source_sha256=report["source_sha256"], required=[n for n in required if n not in skipped],
                            runs=[run], skips=True))
        order = report["execution_order"]
        if not isinstance(order, list) or sorted(order) != sorted(report["nodes"]):
            raise ValueError("inconsistent execution order")
        files = report.get("test_files")
        if not isinstance(files, dict) or any(
            not isinstance(files.get(node), str) or not re.fullmatch(r"[0-9a-f]{64}", files[node])
            for node in order
        ):
            raise ValueError("missing or invalid test file digests; recollect both reports")
    if any(before["test_files"][node] != after["test_files"][node]
           for node in before["nodes"].keys() & after["nodes"].keys()):
        raise ValueError("test file changed; compare both sources against the same frozen tests")
    return scopes[1]


def _targets(targets, inventory, kind="target"):
    if (not isinstance(targets, list) or not targets
            or not all(isinstance(n, str) and n in inventory for n in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError(f"expected distinct {kind} IDs from required inventory")
    return set(targets)


def compare(*, required, targets, baseline, candidate, require_observed=_UNSET):
    """A red control is necessary; a passing subset cannot establish a repair.

    `require_observed` names required tests that may not be skipped, even on both sides.
    """
    scope = _pair(required, baseline, candidate)
    before, after = baseline["report"], candidate["report"]
    inventory = set(required) - _skipped(before)
    red = _targets(targets, inventory)
    if (before["nodes"].keys() != set(required) or set(before["failed"]) != red
            or any(before["nodes"][n] != [["call", "passed"]] for n in inventory - red)
            or any(baseline["stages"][1:])):
        raise ValueError("baseline must reproduce only the covered targets with clean downstream stages")

    failed = {n for n, events in after["nodes"].items() if events == [["call", "failed"]]}
    result = dict(scope, order_changed=before["execution_order"] != after["execution_order"],
                  unresolved=len(red & failed), regressions=len((inventory - red) & failed),
                  extra=len(after["nodes"].keys() - set(required)),
                  skipped=len(_skipped(before)),  # required, but ran on neither side
                  lost_coverage=len(set(before["covered"]) - set(after["covered"])),
                  same_source=before["source_sha256"] == after["source_sha256"])
    if require_observed is not _UNSET:
        critical = _targets(require_observed, set(required), "require_observed")
        result["unobserved"] = len(critical - (after["nodes"].keys() - _skipped(after)))
    if (scope["decision"] == "scope_only" and not result["order_changed"] and not result.get("unobserved")
            and not result["lost_coverage"] and not result["same_source"]):
        result["decision"] = "repair_only"
    else:
        result["decision"] = "hold"
    return result


def fault_panel(*, required, reference_sha256, runtime, faults, reference, runs):
    """Screen a proposed suite, not a proposed repair, against frozen faults."""
    clean = check(source_sha256=reference_sha256, required=required, runs=[reference])
    gold = reference["report"]
    if gold["runtime"] != runtime:
        raise ValueError("runtime differs from calibrated fault panel")
    if clean["decision"] != "scope_only" or gold["execution_order"] != required:
        raise ValueError("reference must pass the complete ordered suite")
    if (not isinstance(faults, dict) or not faults or reference_sha256 in faults
            or not isinstance(runs, list) or len(runs) != len(faults)):
        raise ValueError("expected one run per distinct frozen fault")
    seen = set()
    missed = off_target = 0
    for run in runs:
        _pair(required, run, reference)
        report = run["report"]
        digest = report["source_sha256"]
        if digest not in faults or digest in seen or report["execution_order"] != required or any(run["stages"][1:]):
            raise ValueError("unexpected fault, duplicate, order change or pipeline failure")
        seen.add(digest)
        expected = _targets(faults[digest], set(required))
        failed = {n for n, events in report["nodes"].items() if events == [["call", "failed"]]}
        if not failed:
            missed += 1
        elif failed != expected or set(report["failed"]) != expected or not expected.issubset(gold["covered"]):
            off_target += 1
    return dict(decision="hold" if missed or off_target else "panel_only",
                detected=len(runs) - missed - off_target, missed=missed, off_target=off_target)
