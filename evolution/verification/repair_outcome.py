"""Compare trusted, isolated pytest runs against a predeclared repair contract."""
from .scope_evidence import check


def compare(*, required, targets, baseline, candidate):
    """A red control is necessary; a passing subset cannot establish a repair."""
    before, after = baseline["report"], candidate["report"]
    scopes = []
    for run in (baseline, candidate):
        report = run["report"]
        scopes.append(check(source_sha256=report["source_sha256"], required=required, runs=[run]))
        order = report["execution_order"]
        if not isinstance(order, list) or sorted(order) != sorted(report["nodes"]):
            raise ValueError("inconsistent execution order")
    inventory = set(required)
    if (not isinstance(targets, list) or not targets
            or not all(isinstance(n, str) and n in inventory for n in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("expected distinct target IDs from required inventory")
    red = set(targets)
    if (before["nodes"].keys() != inventory or set(before["failed"]) != red
            or any(before["nodes"][n] != [["call", "passed"]] for n in inventory - red)
            or any(baseline["stages"][1:])):
        raise ValueError("baseline must reproduce only the covered targets with clean downstream stages")

    failed = {n for n, events in after["nodes"].items() if events == [["call", "failed"]]}
    scope = scopes[1]
    result = dict(scope, order_changed=before["execution_order"] != after["execution_order"],
                  unresolved=len(red & failed), regressions=len((inventory - red) & failed),
                  extra=len(after["nodes"].keys() - inventory),
                  lost_coverage=len(set(before["covered"]) - set(after["covered"])),
                  same_source=before["source_sha256"] == after["source_sha256"])
    if (scope["decision"] == "scope_only" and not result["order_changed"]
            and not result["lost_coverage"] and not result["same_source"]):
        result["decision"] = "repair_only"
    else:
        result["decision"] = "hold"
    return result
