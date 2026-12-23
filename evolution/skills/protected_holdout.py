"""Opt-in veto on promoting an edit that breaks protected holdout rows.

Reads the scores the holdout already produced. It never requests a model call,
redraws a score or changes the significance test; it can only refuse a promotion.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional

PASSED = "passed"
REGRESSION = "regression"
INSUFFICIENT = "insufficient_coverage"
NOT_EVALUATED = "not_evaluated"


def _digest(value) -> str:
    text = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def row_ref(example) -> str:
    """Group labels may encode row positions; bind them only in the dataset digest."""
    return _digest({k: v for k, v in example.to_dict().items() if k != "group"})


def dataset_digest(dataset) -> str:
    """Digest of every row in split order, as loaded."""
    return _digest({split: [row.to_dict() for row in getattr(dataset, split)] for split in ("train", "val", "holdout")})


@dataclass(frozen=True)
class ProtectedRule:
    categories: tuple[str, ...]
    pass_threshold: float
    min_units: int

    @classmethod
    def build(cls, categories: Optional[Iterable[str]], pass_threshold: Optional[float],
              min_units: Optional[int]) -> Optional["ProtectedRule"]:
        """None when nothing was requested; ValueError on a partial or invalid rule."""
        if isinstance(categories, str):
            raise ValueError("Protected categories must be a list of names, not one string")
        names = tuple(categories or ())
        if not names and pass_threshold is None and min_units is None:
            return None
        if not names or pass_threshold is None or min_units is None:
            raise ValueError("Protected rows need --protect-category, --protect-pass-threshold and "
                             "--protect-min-units together")
        if not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError("--protect-category must be a nonblank name")
        names = tuple(n.strip() for n in names)
        if len(set(names)) != len(names):
            raise ValueError("--protect-category names must be unique")
        if (isinstance(pass_threshold, bool) or not isinstance(pass_threshold, (int, float))
                or not math.isfinite(pass_threshold) or not 0 < pass_threshold <= 1):
            raise ValueError("--protect-pass-threshold must be above 0 and at most 1")
        if isinstance(min_units, bool) or not isinstance(min_units, int) or min_units < 1:
            raise ValueError("--protect-min-units must be a positive integer")
        return cls(names, float(pass_threshold), min_units)

    def _base(self, dataset, verdict: str) -> dict:
        return {
            "verdict": verdict,
            "pass_threshold": self.pass_threshold,
            "min_units": self.min_units,
            "dataset_digest": dataset_digest(dataset),
        }

    def plan(self, dataset, units) -> dict:
        """Audit record before scoring. Insufficient when no scores could meet the minimum."""
        found = {name: set() for name in self.categories}
        rows = dict.fromkeys(self.categories, 0)
        for row, unit in zip(dataset.holdout, units, strict=True):
            if row.category in found:
                found[row.category].add(unit)
                rows[row.category] += 1
        short = any(len(u) < self.min_units for u in found.values())
        return {
            **self._base(dataset, INSUFFICIENT if short else NOT_EVALUATED),
            "categories": {name: {"rows": rows[name], "units": len(found[name])} for name in self.categories},
        }

    def evaluate(self, dataset, units, baseline_scores, evolved_scores) -> dict:
        """Compare rows, never unit means, so gains in a group cannot hide a broken row.

        Pass the exact scores used by the paired test, before any float rounding.
        """
        # str() reads 0.7 as seven tenths, matching how judge scores are parsed.
        bar = Fraction(str(self.pass_threshold))
        totals = {name: {"rows": 0, "units": set(), "passing_units": set(), "passing_rows": 0, "regressed_rows": 0}
                  for name in self.categories}
        rows = []
        for case, (row, unit, before, after) in enumerate(
                zip(dataset.holdout, units, baseline_scores, evolved_scores, strict=True), 1):
            if row.category not in totals:
                continue
            total = totals[row.category]
            before, after = before >= bar, after >= bar
            total["rows"] += 1
            total["units"].add(unit)
            if before:
                total["passing_units"].add(unit)
                total["passing_rows"] += 1
                total["regressed_rows"] += not after
            rows.append({"ref": row_ref(row), "case": case, "category": row.category,
                         "baseline_passed": before, "evolved_passed": after})
        categories = {
            name: {"rows": t["rows"], "units": len(t["units"]),
                   "baseline_passing_rows": t["passing_rows"],
                   "baseline_passing_units": len(t["passing_units"]),
                   "regressed_rows": t["regressed_rows"],
                   "covered": len(t["passing_units"]) >= self.min_units}
            for name, t in totals.items()
        }
        if any(c["regressed_rows"] for c in categories.values()):
            verdict = REGRESSION
        elif not all(c["covered"] for c in categories.values()):
            verdict = INSUFFICIENT
        else:
            verdict = PASSED
        return {**self._base(dataset, verdict), "categories": categories, "rows": rows}
