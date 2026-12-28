"""Can a benchmark be solved by replaying positions from one labeled example?

Run python scripts/selection_order.py panel.json with a JSON object like:
{"examples":[{"family":"pick", "items":["a","b"], "selected":["a"]}],
 "evaluations":[{"family":"pick", "items":["c","d"], "selected":["c"]}]}

Use one preselected example per family, not a best fit on evaluation data.
Items are unique opaque IDs in the order visible to the agent. Missing positions
in shorter lists are skipped. Selection order does not matter. Only aggregate
counts are emitted. The expected number of hits under a uniform random reorder
is not a significance test. A shortcut is not proof that an agent used it.
"""
import argparse
import json
import math
from pathlib import Path


def _ids(values):
    if not isinstance(values, list) or not all(isinstance(x, str) and x for x in values):
        raise ValueError("IDs must be a list of nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("IDs must be unique within each list")
    return values


def _rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of cases")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"family", "items", "selected"}:
            raise ValueError("Each case needs family, items and selected")
        family = row["family"]
        items = _ids(row["items"])
        selected = set(_ids(row["selected"]))
        if not isinstance(family, str) or not family or not items or not selected.issubset(items):
            raise ValueError("Check the family, item list and selection membership")
        yield family, items, selected


def audit(examples, evaluations):
    positions = {}
    for family, items, selected in _rows(examples):
        if family in positions:
            raise ValueError("Use exactly one example per family")
        positions[family] = {i for i, x in enumerate(items) if x in selected}

    hits = reverse = trivial = nontrivial_hits = 0
    chances = []
    for family, items, selected in _rows(evaluations):
        if family not in positions:
            raise ValueError("Missing example for an evaluation family")
        indices = [i for i in positions[family] if i < len(items)]
        hit = {items[i] for i in indices} == selected
        hits += hit
        reverse += {items[-1-i] for i in indices} == selected
        if len(selected) in (0, len(items)):
            trivial += 1
        else:
            nontrivial_hits += hit
        # With k guesses, each k-subset is equally likely after shuffling.
        n, k = len(items), len(selected)
        chances.append(1 / math.comb(n, k) if len(indices) == k else 0)
    return {"cases": len(chances), "hits": hits, "reversed_hits": reverse,
            "trivial_targets": trivial, "nontrivial_hits": nontrivial_hits,
            "expected_shuffled_hits": math.fsum(chances)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.panel.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {"examples", "evaluations"}:
            raise ValueError("Expected examples and evaluations")
        print(json.dumps(audit(data["examples"], data["evaluations"])))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
