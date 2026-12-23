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
    """
    known = set(_names(sites, "sites"))

    def footprint(value, what, allowed, *, empty=False):
        if isinstance(value, str) and value in allowed:
            return None
        found = set(_names(value, what, empty=empty))
        if not found <= known:
            raise ValueError(f"{what} names a site missing from sites")
        return found

    steps = [(row["id"], footprint(row["reads"], "edit reads", ("unknown",), empty=True),
              footprint(row["writes"], "edit writes", ("unknown",)))
             for row in _rows(edits, {"id", "reads", "writes"}, "edits")]
    order = [name for name, _, _ in steps]
    unknown = [name for name, reads, writes in steps if reads is None or writes is None]

    builds = {}
    forced = {}
    for row in _rows(requirements, {"id", "reads"}, "requirements"):
        live = footprint(row["reads"], "requirement reads", ("unknown", "shared-budget"))
        if live is None or unknown:
            forced[row["id"]] = row["reads"] if live is None else "unknown-edit"
            needed = order
        else:
            needed = []
            for name, reads, writes in reversed(steps):
                if writes & live:
                    needed.append(name)
                    live |= reads
            needed.reverse()
        builds.setdefault(tuple(needed), []).append(row["id"])
    return {
        "decision": "plan_only",
        "builds": [{"edits": list(needed), "requirements": ids} for needed, ids in builds.items()],
        "full_build": order,
        "full_build_required": tuple(order) in builds,
        "forced_full": forced,
        "unknown_edits": unknown,
    }
