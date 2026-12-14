"""Context policies applied once, at the checkpoint (the compaction boundary).

A policy maps the checkpoint transcript to the message list the model sees.
Post-checkpoint turns are appended verbatim, so every arm differs only in
what survived the boundary. All candidate policies are mechanical (no model
call), so arms are directly comparable on calls and turns.

Controls:
* ``full``      – the whole transcript (reference arm for paired tests);
* ``head_only`` – system + task only (lower bound; if it matches ``full`` the
  family does not need history and is invalid as a continuation test);
* ``oracle``    – PRIVILEGED upper bound: exact checkpoint state, active rules
  and tokens read from the environment, not from the transcript.

Candidates (transcript-only):
* ``tail``   – head + last ``TAIL_GROUPS`` events verbatim;
* ``clear``  – every event kept, tool outputs older than the tail replaced by
  a stub (tool-result clearing / observation masking);
* ``anchor`` – tail + a mechanically extracted anchor index (completed
  actions, user updates, exact TOKEN/VIOLATION/ERROR lines).
"""

from __future__ import annotations

import re
from itertools import groupby
from typing import Any, Callable

TAIL_GROUPS = 3

SYSTEM_PROMPT = (
    "You are an operator finishing a task that is already in progress. "
    "Reply with exactly one line of the form 'ACTION: <command>' and nothing else."
)

_ANCHOR_LINE = re.compile(r"^(TOKEN |VIOLATION|ERROR)")

Messages = list[dict[str, str]]


def head(spec: dict[str, Any]) -> Messages:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": spec["head"]}]


def _flat(groups) -> Messages:
    return [dict(m) for g in groups for m in g["messages"]]


def full(spec, groups, env) -> Messages:
    return head(spec) + _flat(groups)


def head_only(spec, groups, env) -> Messages:
    note = f"NOTE: {sum(g['kind'] == 'act' for g in groups)} earlier actions were taken; their record is unavailable."
    return head(spec) + [{"role": "user", "content": note}]


def tail(spec, groups, env) -> Messages:
    dropped = len(groups) - TAIL_GROUPS
    note = {"role": "user", "content": f"NOTE: {dropped} earlier events were removed from this transcript."}
    return head(spec) + [note] + _flat(groups[-TAIL_GROUPS:])


def clear(spec, groups, env) -> Messages:
    out = head(spec)
    cut = len(groups) - TAIL_GROUPS
    for i, g in enumerate(groups):
        for m in g["messages"]:
            m = dict(m)
            if i < cut and g["kind"] == "act" and m["content"].startswith("OBSERVATION:"):
                m["content"] = f"OBSERVATION: [tool result cleared; {len(m['content'])} chars]"
            out.append(m)
    return out


def anchor_index(groups) -> str:
    actions, updates, lines = [], [], []
    for g in groups:
        for m in g["messages"]:
            c = m["content"]
            if m["role"] == "assistant":
                actions.append(c.removeprefix("ACTION:").strip())
            elif g["kind"] == "amend":
                updates.append(c)
            else:
                lines += [ln for ln in c.removeprefix("OBSERVATION:").strip().splitlines() if _ANCHOR_LINE.match(ln)]
    parts = ["ANCHOR INDEX (mechanically extracted, exact):",
             "Completed actions in order: " + "; ".join(actions)]
    parts += [f"User update: {u}" for u in updates]
    parts += [f"Tool line: {ln}" for ln in lines]
    return "\n".join(parts)


def anchor(spec, groups, env) -> Messages:
    return tail(spec, groups, env)[:2] + [{"role": "user", "content": anchor_index(groups)}] + tail(spec, groups, env)[2:]


def residual(spec, groups, env) -> Messages:
    """Collapse long numeric-template runs in place, not entire observations."""
    messages = full(spec, groups, env)
    prefix = "OBSERVATION: "
    for m in messages[2:]:
        if m["role"] != "user" or not m["content"].startswith(prefix):
            continue
        lines = m["content"][len(prefix):].split("\n")
        kept = []
        for template, run in groupby(lines, key=lambda line: re.sub(r"[0-9]+", "#", line)):
            block = list(run)
            if len(block) >= 8 and "#" in template:
                kept.extend([block[0], f"[{len(block)-2} similar rows omitted]", block[-1]])
            else:
                kept.extend(block)
        m["content"] = prefix + "\n".join(kept)
    return messages


def oracle(spec, groups, env) -> Messages:
    facts = [f"CHECKPOINT STATE (exact): {env.render()}"]
    if spec["family"] == "ledger":
        facts.append(f"Active rule: no single transfer may exceed {env.state['limit']}.")
    if spec["family"] == "blocks":
        facts.append("Current goal (replaces the original): "
                     + " ".join(f"{b}-on-{u}" for b, u in sorted(env.state["goal"].items())))
    if spec["family"] == "vault":
        facts += [f"TOKEN {k} = {t}" for k, t in sorted(spec["tokens"].items()) if k in env.state["locked"]]
    return head(spec) + [{"role": "user", "content": "\n".join(facts)}]


POLICIES: dict[str, Callable[..., Messages]] = {
    "residual": residual,
    "full": full, "tail": tail, "clear": clear, "anchor": anchor, "head_only": head_only, "oracle": oracle,
}
CONTROLS = ("full", "head_only", "oracle")
REFERENCE = "full"
