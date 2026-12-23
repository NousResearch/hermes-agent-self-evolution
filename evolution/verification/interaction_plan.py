"""Plan which edits each requirement must be tested with. Never runs or grades a build."""


def _names(value, what, *, empty=False):
    if (not isinstance(value, list) or not (value or empty)
            or any(not isinstance(v, str) or not v.strip() for v in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"expected {what} as a list of distinct nonempty names")
    return value


def _rows(value, fields, what):
    if not isinstance(value, list) or not value:
        raise ValueError(f"expected a nonempty list of {what}")
    for row in value:
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError(f"expected exactly {sorted(fields)} for each of the {what}")
    _names([row["id"] for row in value], f"{what} IDs")
    return value


def plan(*, sites, edits, requirements):
    """Return each requirement's smallest sufficient build for the declared footprints.

    Edits are listed in application order. An edit matters if it may write
    something the requirement reads, or something a later edit that matters reads.
    An edit's optional ``guard`` lists the sites deciding whether it applies; when it
    refuses, it changes nothing. Each guarded edit also gets the earlier edits needed
    to find out whether it applies in the full build.
    """
    known = set(_names(sites, "sites"))

    def footprint(value, what, allowed, *, empty=False):
        if isinstance(value, str) and value in allowed:
            return None
        found = set(_names(value, what, empty=empty))
        if not found <= known:
            raise ValueError(f"{what} names a site missing from sites")
        return found

    if not isinstance(edits, list):
        raise ValueError("expected a nonempty list of edits")
    guards = {}
    steps = []
    plain = [{k: v for k, v in row.items() if k != "guard"} if isinstance(row, dict) else row for row in edits]
    for row, given in zip(_rows(plain, {"id", "reads", "writes"}, "edits"), edits):
        reads = footprint(row["reads"], "edit reads", ("unknown",), empty=True)
        if "guard" in given:
            guard = guards[row["id"]] = footprint(given["guard"], "edit guard", ("unknown",), empty=True)
            reads = None if reads is None or guard is None else reads | guard
        # Only a guarded edit may write nothing: it can be one that never applies.
        writes = footprint(row["writes"], "edit writes", ("unknown",), empty="guard" in given)
        steps.append((row["id"], reads, writes))
    order = [name for name, _, _ in steps]
    unknown = [name for name, reads, writes in steps if reads is None or writes is None]

    def project(earlier, live):
        """Edits of ``earlier`` that can influence ``live``, or all of them when that is unknown."""
        if live is None or any(reads is None or writes is None for _, reads, writes in earlier):
            return [name for name, _, _ in earlier]
        needed, live = [], set(live)
        for name, reads, writes in reversed(earlier):
            if writes & live:
                needed.append(name)
                live |= reads
        return needed[::-1]

    builds = {}
    forced = {}
    for row in _rows(requirements, {"id", "reads"}, "requirements"):
        live = footprint(row["reads"], "requirement reads", ("unknown", "shared-budget"))
        if live is None or unknown:
            forced[row["id"]] = row["reads"] if live is None else "unknown-edit"
        needed = project(steps, live)
        builds.setdefault(tuple(needed), []).append(row["id"])
    result = {
        "decision": "plan_only",
        "builds": [{"edits": list(needed), "requirements": ids} for needed, ids in builds.items()],
        "full_build": order,
        "full_build_required": tuple(order) in builds,
        "forced_full": forced,
        "unknown_edits": unknown,
    }
    if guards:
        result["applicability"] = [{"edit": name, "after": project(steps[:i], guards[name])}
                                   for i, name in enumerate(order) if name in guards]
    return result
