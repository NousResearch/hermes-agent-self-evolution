"""Offline repeat audit for one matched judge comparison, not a promotion gate."""

import re
from fractions import Fraction

from .economics import summarize


def _winner(margin):
    return "left" if margin > 0 else "right" if margin < 0 else None


def compare(*, model, provider, wires, rounds, threshold, pairs):
    """Replay stopping once the absolute cumulative mean reaches threshold."""
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected provider")
    if (not isinstance(wires, list) or len(wires) != 2 or wires[0] == wires[1]
            or not all(isinstance(w, str) and re.fullmatch(r"[0-9a-f]{64}", w) for w in wires)):
        raise ValueError("expected two distinct frozen request hashes")
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("expected a positive margin threshold up to one")
    if type(rounds) is not int or rounds < 2 or not isinstance(pairs, list) or len(pairs) != rounds:
        raise ValueError("incomplete repeat panel")
    billed = summarize(model, {str(i): pair for i, pair in enumerate(pairs)}, set())
    seen = set()
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("expected one left/right pair per round")
        for row, wire in zip(pair, wires):
            if (row.get("provider") != provider or row.get("wire") != wire
                    or row.get("finish") != ["stop"]):
                raise ValueError("mismatched or incomplete judge request")
            key = row.get("request_id")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("missing or duplicate request ID")
            seen.add(key)
            if type(row.get("score")) not in (int, float) or not 0 <= row["score"] <= 1:
                raise ValueError("invalid score")
    margins = [Fraction(str(a["score"])) - Fraction(str(b["score"])) for a, b in pairs]
    total = cost = Fraction(0)
    for used, (margin, pair) in enumerate(zip(margins, pairs), 1):
        total += margin
        cost += sum(Fraction(str(row["cost"])) for row in pair)
        if abs(total) >= used * Fraction(str(threshold)):
            break
    decisions = {_winner(m) for m in margins}
    return dict(first=_winner(margins[0]), all=_winner(sum(margins)),
                unanimous=decisions.pop() if len(decisions) == 1 else None,
                adaptive=_winner(total), used=used, replay_cost=float(cost),
                margins=list(map(float, margins)), billed=billed)
