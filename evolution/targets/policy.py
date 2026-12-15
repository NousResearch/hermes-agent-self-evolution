"""Decision policies: map (cards, request) -> one label.

``LexicalPolicy`` is a deterministic, offline stand-in for the agent's choice:
an IDF-weighted overlap between the request and each label's card, normalized
by card length so padding a description with keywords is penalized. It makes
the target text *causally* matter offline: a description that names the
right concepts wins more requests, a bloated one loses weight. It is a proxy,
not evidence about a real model; use ``DSPyPolicy`` (live) for that.

Policies raise ``PolicyError`` when they cannot produce an answer (transport
failure, timeout). Callers treat that as missing evidence, never as a zero.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

NO_DECISION = "__none__"

_STOP = frozenset(
    "the a an and or of to in on for with is are be it this that from by as at use used "
    "when you your can will not into via any all its their they them than then also only "
    "file files".split()
)


class PolicyError(RuntimeError):
    """The policy failed to answer; the evaluation is incomplete."""


class Policy(Protocol):
    name: str

    def decide(self, cards: dict[str, str], request: str) -> str: ...


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z][a-z0-9_]+", text.lower()):
        if len(w) < 3 or w in _STOP:
            continue
        out.append(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


class LexicalPolicy:
    name = "lexical"

    def decide(self, cards: dict[str, str], request: str) -> str:
        card_toks = {label: Counter(tokens(text)) for label, text in cards.items()}
        df = Counter(t for c in card_toks.values() for t in c)
        n = len(cards)
        req = set(tokens(request))
        scores = {}
        for label, ct in card_toks.items():
            hit = sum(math.log(1 + n / df[t]) for t in req if t in ct)
            scores[label] = hit / math.sqrt(1 + sum(ct.values()))
        best = max(scores.values())
        winners = [lbl for lbl, s in scores.items() if s == best]
        if best <= 0 or len(winners) != 1:
            return NO_DECISION  # abstain; scored as wrong, never as a guess
        return winners[0]


def verify_model(response, expected: str, role: str) -> None:
    # DSPy may fill response.model from the request when the server omits it.
    raw = getattr(response, "provider_data", None)
    if not expected.strip() or not isinstance(raw, dict) or raw.get("model") != expected:
        raise PolicyError(f"missing or unexpected {role} model ID; check --served-{role}-model")


class DirectPolicy:
    """One LM invocation per decision, without adapter formatting or fallback."""

    name = "direct"

    def __init__(self, lm, *, max_tokens: int = 24, served_model: str | None = None):
        self.served_model = served_model if served_model is not None else lm.model.split("/", 1)[-1]
        self.lm = lm
        self.max_tokens = max_tokens

    def decide(self, cards: dict[str, str], request: str) -> str:
        options = "\n".join(f"- {k}: {v}" for k, v in sorted(cards.items()))
        instruction = "Pick the single option that best handles the request. Answer with the option name only."
        from dspy.lm15 import Config, Message, Request

        from evolution.core.models import effective_temperature
        query = Request(model=self.lm.model, system=instruction + "\n" + options,
                        messages=(Message.user(request),),
                        config=Config(temperature=effective_temperature(self.lm.model, 0.0), max_tokens=self.max_tokens))
        try:
            response = self.lm(query)
            result = response.text
        except Exception as exc:
            raise PolicyError(type(exc).__name__) from exc
        verify_model(response, self.served_model, "task")
        if response.finish_reason != "stop":
            raise PolicyError("incomplete direct decision; check the generation budget")
        if not isinstance(result, str) or not result.strip():
            raise PolicyError("missing or malformed decision")
        choice = result.strip()
        return choice if choice in cards else NO_DECISION


class DSPyPolicy:
    """Live policy: a DSPy predictor picks a label from the rendered cards."""

    name = "dspy"

    def __init__(self, lm, instructions: str | None = None):
        import dspy

        self._dspy = dspy
        self.lm = lm
        sig = dspy.Signature(
            "options, request -> choice",
            instructions
            or "Pick the single option that best handles the request. Answer with the option name only.",
        )
        self.predict = dspy.Predict(sig)

    def decide(self, cards: dict[str, str], request: str) -> str:
        options = "\n".join(f"- {k}: {v}" for k, v in sorted(cards.items()))
        try:
            with self._dspy.context(lm=self.lm):
                out = self.predict(options=options, request=request)
        except PolicyError:
            raise
        except Exception as exc:  # transport/parse failures are missing evidence
            raise PolicyError(f"{type(exc).__name__}: {exc}") from exc
        choice = str(getattr(out, "choice", "") or "").strip().strip("`'\"")
        if not choice:
            raise PolicyError("empty model choice")
        label = choice.rstrip(".,:")
        return label if label in cards else NO_DECISION
