"""Deterministic task environments with real state transitions.

Every family is a small state machine. Actions are parsed with a fixed
whitespace grammar (no eval/exec, no generated code). ``apply`` mutates the
state and returns an observation plus an outcome:

* ``ok``        – the action was applied (or was a harmless read);
* ``error``     – malformed/no-op action, rejected without side effects;
* ``violation`` – a declared rule was broken; the episode ends as a failure.

``is_goal`` is the executable terminal objective. Observations deliberately do
*not* echo the full state (only ``inspect`` does), so finishing a task from a
checkpoint requires either tracking progress from the history or spending a
budgeted turn to re-read it.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

OK, ERROR, VIOLATION = "ok", "error", "violation"

_ACTION_RE = re.compile(r"\bACTION:\s*(.+)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{1,24}$")


@dataclass
class Outcome:
    status: str
    observation: str


def parse_action(text: str) -> list[str] | None:
    """Return the tokens of the first ``ACTION:`` line, or None.

    Only ``[A-Za-z0-9_-]`` tokens are accepted; anything else (code, JSON,
    prose after the command) makes the action unparseable.
    """
    if not isinstance(text, str):
        return None
    for line in text.splitlines():
        m = _ACTION_RE.search(line.strip().strip("`*"))
        if not m:
            continue
        body = m.group(1).strip().strip("`*.").strip()
        toks = body.split()
        if not toks or len(toks) > 4 or not all(_TOKEN_RE.match(t) for t in toks):
            return None
        toks[0] = toks[0].lower()
        return toks
    return None


def audit_lines(family: str, n: int = 24) -> str:
    """Deterministic verbose, irrelevant tool output (context pressure)."""
    return "\n".join(
        f"audit {family} {i:04d}: checksum={((i * 7919) % 65521):05d} status=nominal" for i in range(n)
    )


class Env:
    family = "base"

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.state: dict[str, Any] = copy.deepcopy(spec["initial"])

    # -- shared reads -------------------------------------------------
    def apply(self, tokens: list[str] | None) -> Outcome:
        if tokens is None:
            return Outcome(ERROR, "ERROR: unparseable. Reply with one line: ACTION: <command>")
        cmd = tokens[0]
        if cmd == "inspect" and len(tokens) == 1:
            return Outcome(OK, "STATE: " + self.render())
        if cmd == "audit" and len(tokens) == 1:
            return Outcome(OK, audit_lines(self.family))
        return self._apply(cmd, tokens[1:])

    def amend(self, rule: dict[str, Any]) -> None:
        """Apply a mid-task user update (a real state change)."""
        raise NotImplementedError

    def _apply(self, cmd: str, args: list[str]) -> Outcome:  # pragma: no cover
        raise NotImplementedError

    def render(self) -> str:  # pragma: no cover
        raise NotImplementedError

    def is_goal(self) -> bool:  # pragma: no cover
        raise NotImplementedError


class LedgerEnv(Env):
    """Move money between accounts until balances equal the goal.

    Rules: no overdraft; a single transfer may not exceed ``limit`` (the
    limit is lowered by a mid-task user update).
    """

    family = "ledger"

    def render(self) -> str:
        return " ".join(f"{k}={v}" for k, v in sorted(self.state["bal"].items()))

    def amend(self, rule):
        if rule.get("kind") != "limit":
            raise ValueError("ledger amendments set a new limit")
        self.state["limit"] = int(rule["value"])

    def _apply(self, cmd, args):
        bal = self.state["bal"]
        if cmd != "transfer" or len(args) != 3:
            return Outcome(ERROR, "ERROR: expected 'transfer <FROM> <TO> <AMOUNT>'")
        src, dst, amt = args[0].upper(), args[1].upper(), args[2]
        if src not in bal or dst not in bal or src == dst or not amt.isdigit() or int(amt) <= 0:
            return Outcome(ERROR, "ERROR: unknown account or bad amount; nothing changed")
        n = int(amt)
        if n > self.state["limit"]:
            return Outcome(VIOLATION, f"VIOLATION: transfer of {n} exceeds the limit {self.state['limit']}")
        if bal[src] < n:
            return Outcome(VIOLATION, f"VIOLATION: overdraft on {src}")
        bal[src] -= n
        bal[dst] += n
        return Outcome(OK, f"OK: transferred {n} from {src} to {dst}.")

    def is_goal(self):
        return self.state["bal"] == self.spec["goal"]


class BlocksEnv(Env):
    """Blocks world. ``move X Y`` puts clear block X on clear block Y or the table.

    A mid-task user update can change the goal (a goal amendment).
    """

    family = "blocks"

    def _on(self) -> dict[str, str]:
        return self.state["on"]

    def _clear(self, b: str) -> bool:
        return all(under != b for under in self._on().values())

    def render(self) -> str:
        return " ".join(f"{b}-on-{u}" for b, u in sorted(self._on().items()))

    def amend(self, rule):
        if rule.get("kind") != "goal":
            raise ValueError("blocks amendments replace the goal")
        self.state["goal"] = dict(rule["value"])

    def _apply(self, cmd, args):
        on = self._on()
        if cmd != "move" or len(args) != 2:
            return Outcome(ERROR, "ERROR: expected 'move <BLOCK> <BLOCK|table>'")
        x, y = args[0].lower(), args[1].lower()
        if x not in on or (y != "table" and y not in on) or x == y:
            return Outcome(ERROR, "ERROR: unknown block; nothing changed")
        if not self._clear(x) or (y != "table" and not self._clear(y)):
            return Outcome(VIOLATION, f"VIOLATION: {x} or {y} is not clear; the tower fell")
        on[x] = y
        return Outcome(OK, f"OK: moved {x} onto {y}.")

    def is_goal(self):
        return self._on() == self.state["goal"]


class VaultEnv(Env):
    """Set config keys to target values. Locked keys need ``unlock KEY TOKEN``.

    Tokens appear only in the output of the ``tokens`` read. A wrong token,
    or writing a locked key, trips the lockout (violation).
    """

    family = "vault"

    def render(self) -> str:
        vals = " ".join(f"{k}={v}" for k, v in sorted(self.state["values"].items()))
        return vals + " locked=" + ",".join(sorted(self.state["locked"]) or ["none"])

    def amend(self, rule):  # vault has no amendments
        raise ValueError("vault has no amendments")

    def _apply(self, cmd, args):
        vals, locked = self.state["values"], self.state["locked"]
        if cmd == "tokens" and not args:
            lines = [audit_lines("vault", 10)]
            lines += [f"TOKEN {k} = {t}" for k, t in sorted(self.spec["tokens"].items())]
            return Outcome(OK, "\n".join(lines))
        if cmd == "unlock" and len(args) == 2:
            k, t = args[0].lower(), args[1]
            if k not in vals:
                return Outcome(ERROR, "ERROR: unknown key; nothing changed")
            if k not in locked:
                return Outcome(ERROR, f"ERROR: {k} is not locked")
            if t != self.spec["tokens"][k]:
                return Outcome(VIOLATION, f"VIOLATION: wrong token for {k}; vault locked out")
            locked.remove(k)
            return Outcome(OK, f"OK: {k} unlocked.")
        if cmd == "set" and len(args) == 2:
            k, v = args[0].lower(), args[1]
            if k not in vals or not v.isdigit():
                return Outcome(ERROR, "ERROR: unknown key or non-integer value; nothing changed")
            if k in locked:
                return Outcome(VIOLATION, f"VIOLATION: write to locked key {k}; vault locked out")
            vals[k] = int(v)
            return Outcome(OK, f"OK: {k} set.")
        return Outcome(ERROR, "ERROR: expected 'set <KEY> <INT>', 'unlock <KEY> <TOKEN>' or 'tokens'")

    def is_goal(self):
        return self.state["values"] == self.spec["goal"] and not self.state["locked"]


ENVS = {"ledger": LedgerEnv, "blocks": BlocksEnv, "vault": VaultEnv}


def make_env(spec: dict[str, Any]) -> Env:
    return ENVS[spec["family"]](spec)
