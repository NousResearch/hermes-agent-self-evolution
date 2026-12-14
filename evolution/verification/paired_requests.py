"""Compare matched single responses, not autonomous trajectories."""

import re
from fractions import Fraction

from .economics import summarize


def compare(*, model, provider, pairs):
    if not isinstance(provider, str) or not provider.strip() or not isinstance(pairs, list) or not pairs:
        raise ValueError("expected one provider and nonempty pairs")
    seen = set()
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != {"control", "variant"}:
            raise ValueError("expected control and variant")
        for row in pair.values():
            if row["provider"] != provider:
                raise ValueError("mismatched provider")
            for key in ("wire", "masked", "body", "gold_hash", "answer_hash"):
                if not re.fullmatch(r"[0-9a-f]{64}", row[key]):
                    raise ValueError("invalid SHA-256 commitment")
            if row["wire"] in seen:
                raise ValueError("duplicate request; analyze repeats separately")
            seen.add(row["wire"])
            if (row["indices"] != [0] or type(row["indices"][0]) is not int
                    or type(row["tools_requested"]) is not bool
                    or not isinstance(row["finish"], list) or not row["finish"]):
                raise ValueError("expected one recorded choice")
            cache = row["cache"]
            writes = cache["cache_write_tokens"]
            if type(writes) is not int or writes < 0 or not 0 < row["prompt"] or (
                writes + cache["cached_tokens"] > row["prompt"]
            ):
                raise ValueError("invalid cache accounting")
        for key in ("masked", "body", "gold_hash"):
            if pair["control"][key] != pair["variant"][key]:
                raise ValueError("unmatched request, source result or grading target")

    arms = {}
    for arm in ("control", "variant"):
        rows = {str(i): [pair[arm]] for i, pair in enumerate(pairs)}
        verified = {key for key, (row,) in rows.items()
                    if row["answer_hash"] == row["gold_hash"]
                    and set(row["finish"]) == {"stop"} and not row["tools_requested"]}
        arms[arm] = summarize(model, rows, verified)
        arms[arm]["cache_writes"] = sum(row["cache"]["cache_write_tokens"] for row, in rows.values())
    saved = [p["control"]["prompt"] - p["variant"]["prompt"] for p in pairs]
    delta = sum(Fraction(str(p["variant"]["cost"])) - Fraction(str(p["control"]["cost"]))
                for p in pairs)
    passed = min(saved) > 0 and all(a["verified"] == len(pairs) for a in arms.values())
    return dict(**arms, prompt_saved=sum(saved), observed_cost_delta=float(delta),
                decision="prompt_only" if passed else "hold")