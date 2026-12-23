"""One fixture tool bug for the two-stage sealed repair verifier (issue #118).

``window`` stands in for a Hermes tool that computes the visible slice of a
list. The shipped source has a right-edge off-by-one: it clamps the upper
bound to ``total - 1`` instead of ``total``. The trusted reference below
defines correct behavior. Cases are public integer inputs; expected outputs
are computed by the reference, never by a candidate.

The fixture is a protocol choice, not a claim about a real Hermes tool bug.
See docs/verified-repair.md for why this target was chosen and what maintainer
buy-in would be needed before pointing the verifier at ``tools/*.py``.
"""

from evolution.code.repair_trace import canonical, sha256

BUGGY_SOURCE = '''\
def window(total: int, width: int, start: int) -> tuple:
    """Visible [lo, hi) window of `total` items, width `width`, at `start`."""
    lo = max(0, min(start, total - width))
    hi = min(total - 1, lo + width)
    return (lo, hi)
'''

GENERAL_SOURCE = '''\
def window(total: int, width: int, start: int) -> tuple:
    """Visible [lo, hi) window of `total` items, width `width`, at `start`."""
    lo = max(0, min(start, total - width))
    hi = min(total, lo + width)
    return (lo, hi)
'''

# Fixes the right edge only when start lands exactly on it; still wrong when
# start overshoots. Passes the public reproduction checks, fails deeper cases.
EDGE_ONLY_SOURCE = '''\
def window(total: int, width: int, start: int) -> tuple:
    """Visible [lo, hi) window of `total` items, width `width`, at `start`."""
    lo = max(0, min(start, total - width))
    hi = total if start == total - width else min(total - 1, lo + width)
    return (lo, hi)
'''

# Plausible but wrong: always extends to the end, ignoring the window width.
ALWAYS_END_SOURCE = '''\
def window(total: int, width: int, start: int) -> tuple:
    """Visible [lo, hi) window of `total` items, width `width`, at `start`."""
    lo = max(0, min(start, total - width))
    return (lo, total)
'''


def reference(case):
    total, width, start = case["total"], case["width"], case["start"]
    lo = max(0, min(start, total - width))
    return (lo, lo + width)


def case_id(case):
    return sha256(canonical([case["total"], case["width"], case["start"]]))[:16]


def make_case(total, width, start):
    case = {"total": total, "width": width, "start": start}
    return dict(case, id=case_id(case))


def cases():
    """Deterministic public grid. Width < total so preserved cases exist."""
    return tuple(make_case(t, w, s)
                 for t in range(5, 11) for w in range(1, t) for s in range(t + 1))


# Public reproduction checks (buggy fails) plus preservation checks (buggy
# passes). A repair must fix the former without breaking the latter.
VISIBLE = (make_case(8, 3, 5), make_case(6, 2, 4), make_case(8, 3, 1), make_case(9, 4, 0))


def load(source):
    """Execute a trusted, scripted candidate. This is not a hostile-code sandbox."""
    namespace = {"__builtins__": {"min": min, "max": max, "abs": abs, "int": int, "tuple": tuple}}
    exec(compile(source, "<candidate>", "exec"), namespace)
    fn = namespace.get("window")
    if not callable(fn):
        raise ValueError("candidate must define window")
    return fn


def check(source, case):
    """Return None or a named failed obligation. Never raise for a bad patch."""
    try:
        out = load(source)(case["total"], case["width"], case["start"])
    except Exception:
        return "crash"
    if not isinstance(out, tuple) or len(out) != 2 or any(type(v) is not int for v in out):
        return "shape"
    lo, hi = reference(case)
    if out[0] != lo:
        return "wrong_lo"
    if out[1] != hi:
        return "wrong_hi"
    return None


def overfit_source(cases):
    """Scripted memorizer: hardcodes the given cases, falls back to the bug.

    Built from visible + selection answers only. It passes stage one by
    construction and must fail the disjoint confirmation set. This is the
    failure mode a single sealed set cannot catch (#128 review gap).
    """
    table = {(c["total"], c["width"], c["start"]): reference(c) for c in cases}
    lines = ["def window(total: int, width: int, start: int) -> tuple:", "    table = {"]
    lines += [f"        {key!r}: {value!r}," for key, value in sorted(table.items())]
    lines += ["    }", "    hit = table.get((total, width, start))", "    if hit is not None:",
              "        return hit", "    lo = max(0, min(start, total - width))",
              "    return (lo, min(total - 1, lo + width))"]
    return "\n".join(lines) + "\n"


def roster():
    """Scripted patch candidates in increasing cost order. No model is used."""
    return (
        {"id": "noop", "source": BUGGY_SOURCE},
        {"id": "always_end", "source": ALWAYS_END_SOURCE},
        {"id": "edge_only", "source": EDGE_ONLY_SOURCE},
        {"id": "edge_only_again", "source": EDGE_ONLY_SOURCE},
        {"id": "general", "source": GENERAL_SOURCE},
    )