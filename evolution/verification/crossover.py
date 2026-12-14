"""Conservative follow-up screen for one task in two reversed-order pairs."""

from fractions import Fraction

from evolution.verification.economics import summarize


def screen(model: str, runs: list[dict], *, minimum: float) -> dict:
    """A is control and B is candidate. Input order is actual execution order."""
    if type(minimum) not in (float, int) or not 0 <= minimum <= 1:
        raise ValueError("minimum must be a fraction in [0, 1]")
    if not isinstance(runs, list) or len(runs) != 4 or not all(
        isinstance(r, dict) and isinstance(r.get("id"), str) and r["id"].strip()
        and type(r.get("verified")) is bool and "receipts" in r for r in runs
    ):
        raise ValueError("expected four identified, graded runs with receipts")
    order = [r.get("arm") for r in runs]
    if order not in (list("ABBA"), list("BAAB")) or len({r["id"] for r in runs}) != 4:
        raise ValueError("expected distinct runs in ABBA or BAAB order")
    arms = {}
    for arm in "AB":
        group = [run for run in runs if run["arm"] == arm]
        attempts = {r["id"]: r["receipts"] for r in group}
        passed = {r["id"] for r in group if r["verified"]}
        arms[arm] = summarize(model, attempts, passed)
    result = dict(arms=arms, relative_saving=None, paired_wins=None,
                  position_wins=None, advance=False)
    if not all(r["verified"] for r in runs):
        return result

    # Compare decimal receipts exactly, including at the minimum boundary.
    costs = [sum(Fraction(str(row["cost"])) for row in r["receipts"]) for r in runs]
    if order[0] == "B":
        costs = costs[2:] + costs[:2]  # swap whole blocks, not first/second slots
    a1, b2, b1, a2 = costs
    if not a1 + a2:
        return result
    paired = int(b2 < a1) + int(b1 < a2)
    position = int(b1 < a1) + int(b2 < a2)
    saving = 1 - (b1 + b2) / (a1 + a2)
    result.update(relative_saving=float(saving), paired_wins=paired, position_wins=position,
                  advance=paired == position == 2 and saving >= Fraction(str(minimum)))
    return result
