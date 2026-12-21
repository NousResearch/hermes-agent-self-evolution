"""Paired, per-family statistics (stdlib only).

Success is compared against the reference arm (``full``) on identical
instances: exact two-sided McNemar on discordant pairs, plus Wilson 95%
intervals for each arm's rate and the mean paired difference in turns on
instances both arms finished. No pooling across families is used for tests;
pooled numbers are descriptive only.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p (binomial on b+c discordant pairs, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_report(episodes: Iterable[dict[str, Any]], reference: str = "full") -> dict[str, Any]:
    eps = [e for e in episodes if e.get("status", "ran") == "ran"]
    from .runner import validate_num_predict
    limit = eps[0].get("num_predict") if eps else None
    for ep in eps:
        if ep.get("num_predict") is not None:
            validate_num_predict(ep["num_predict"])
        if ep.get("num_predict") != limit:
            raise ValueError("mixed num_predict limits")
    by = defaultdict(dict)  # (family, policy) -> {instance: ep}
    if len({e.get("model") for e in eps}) > 1:
        raise ValueError("mixed model results")
    for e in eps:
        arm = by[(e["family"], e["policy"])]
        if e["instance"] in arm:
            raise ValueError("duplicate instance within policy")
        arm[e["instance"]] = e
    families = sorted({f for f, _ in by})
    policies = sorted({p for _, p in by}, key=lambda p: (p != reference, p))
    out: dict[str, Any] = {"reference": reference, "families": {}}
    if limit is not None:
        out["num_predict"] = limit
    for fam in families:
        ref = by.get((fam, reference), {})
        fam_out = {}
        for pol in policies:
            arm = by.get((fam, pol), {})
            ids = sorted(set(arm) & set(ref))  # complete pairs only
            k = sum(arm[i]["success"] for i in ids)
            row = {
                "n": len(ids), "success": k, "rate": round(k / len(ids), 3) if ids else None,
                "wilson95": [round(x, 3) for x in wilson(k, len(ids))],
                "violations": sum(arm[i]["violation"] for i in ids),
                "parse_errors": sum(arm[i]["parse_errors"] for i in ids),
                "length_stops": sum(arm[i].get("actions", []).count("<incomplete:length>") for i in ids),
                "empty_stops": sum(arm[i].get("actions", []).count("<incomplete:empty>") for i in ids),
                "calls": sum(arm[i]["calls"] for i in ids),
                "turns": sum(arm[i]["turns"] for i in ids),
                "checkpoint_chars_mean": round(sum(arm[i]["checkpoint_chars"] for i in ids) / len(ids), 1) if ids else None,
                "prompt_tokens": sum(arm[i]["prompt_tokens"] for i in ids),
                "output_tokens": sum(arm[i]["output_tokens"] for i in ids),
            }
            # Legacy summaries without replay cannot establish a clean trajectory.
            if all("rejected_actions" in arm[i] for i in ids):
                rejected = sum(arm[i]["rejected_actions"] for i in ids)
                clean = sum(arm[i]["success"] and not arm[i]["violation"]
                            and not arm[i]["parse_errors"] and not arm[i]["rejected_actions"] for i in ids)
                row.update(rejected_actions=rejected,
                           invalid_actions=row["parse_errors"] + rejected + row["violations"],
                           clean_success=clean, clean_rate=round(clean / len(ids), 3) if ids else None)
            else:
                row.update(rejected_actions=None, invalid_actions=None, clean_success=None, clean_rate=None)
            if pol != reference:
                b = sum(ref[i]["success"] and not arm[i]["success"] for i in ids)
                c = sum(arm[i]["success"] and not ref[i]["success"] for i in ids)
                both = [i for i in ids if ref[i]["success"] and arm[i]["success"]]
                row.update({
                    "breaks_vs_ref": b, "fixes_vs_ref": c, "mcnemar_p": mcnemar_exact(b, c),
                    "delta_rate": round((c - b) / len(ids), 3) if ids else None,
                    "mean_turn_delta_both_success": round(
                        sum(arm[i]["turns"] - ref[i]["turns"] for i in both) / len(both), 3) if both else None,
                })
            fam_out[pol] = row
        hist = fam_out.get("head_only", {})
        fam_out["_validity"] = {
            "history_needed": hist["breaks_vs_ref"] > hist["fixes_vs_ref"]
            if hist.get("n") and reference == "full" else None,
        }
        out["families"][fam] = fam_out
    return out


def markdown(report: dict[str, Any]) -> str:
    lines = [f"Requested num_predict: {report['num_predict']}"] if "num_predict" in report else []
    for fam, rows in report["families"].items():
        lines.append(f"### {fam}")
        lines.append(f"| policy | n | success | rate [Wilson95] | breaks/fixes vs {report['reference']} | McNemar p | Δturns (both ok) | "
                     "violations | parse err | length | empty | calls | ckpt chars | rejected | invalid | clean/n |")
        lines.append("|" + "---|" * 16)
        for pol, r in rows.items():
            if pol.startswith("_"):
                continue
            lo, hi = r["wilson95"]
            bf = f"{r['breaks_vs_ref']}/{r['fixes_vs_ref']}" if "breaks_vs_ref" in r else "ref"
            p = r.get("mcnemar_p", "")
            if isinstance(p, float) and 0 < p < 0.0001:
                p = f"{p:.4g}"
            dt = r.get("mean_turn_delta_both_success", "")
            extra = (f"{r['rejected_actions']} | {r['invalid_actions']} | {r['clean_success']}/{r['n']}"
                     if r.get("clean_success") is not None and r["n"] else "— | — | —")
            lines.append(f"| {pol} | {r['n']} | {r['success']} | {r['rate']} [{lo}, {hi}] | {bf} | {p} | {dt} | "
                         f"{r['violations']} | {r['parse_errors']} | {r.get('length_stops', '—')} | "
                         f"{r.get('empty_stops', '—')} | {r['calls']} | {r['checkpoint_chars_mean']} | {extra} |")
        if report["reference"] == "full":
            lines.append(f"history needed (head_only < full): {rows['_validity']['history_needed']}\n")
    if report["families"]:
        lines.append("Invalid actions = parse errors + parsed rejections + violations. Clean wins have none.")
        lines.append("Length and empty stops are included in parse errors; older traces may lack these markers.")
    return "\n".join(lines)
