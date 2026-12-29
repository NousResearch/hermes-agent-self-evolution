"""Seeded task generators, checkpoint transcripts and frozen splits.

Each instance is a JSON-serialisable spec: initial state, goal, a scripted
history (actions and mid-task user updates) and a reference continuation.
The history is *executed* through the environment to build the checkpoint
transcript, so the checkpoint state is a real state, not a description.

Every family hides one piece of information that is needed to finish and is
only present in the middle of the history (outside a short verbatim tail):

* ledger – a user update lowers the per-transfer limit;
* blocks – a user update replaces the goal;
* vault  – an unlock token printed by an earlier tool output.

Splits are assigned by a hash of the instance id and frozen in
``manifest.json`` together with the sha256 of each spec.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .envs import OK, make_env

GENERATOR_VERSION = "continuation-v1"
FAMILIES = ("ledger", "blocks", "vault")
SEEDS_PER_FAMILY = 24
SLACK = 1  # budget = len(reference continuation) + SLACK actions
MANIFEST_PATH = Path(__file__).with_name("manifest.json")

COMMON_RULES = (
    "Each ACTION costs one action from your budget. Observations confirm an action "
    "but do not show the full state; 'inspect' prints the full state (costs one action). "
    "'audit' prints a verbose log (costs one action). Breaking a rule ends the task as a failure. "
    "The task ends automatically, as a success, the moment the goal state is reached."
)


def _ledger(seed: int) -> dict[str, Any]:
    rng = random.Random(f"ledger:{seed}")
    accts = list("ABCDE")
    bal = {a: rng.choice(range(30, 85, 5)) for a in accts}
    initial = {"bal": dict(bal), "limit": 40}
    cur = dict(bal)

    def rand_transfer(limit):
        src = rng.choice([a for a in accts if cur[a] >= 5])
        dst = rng.choice([a for a in accts if a != src])
        n = rng.choice(range(5, min(limit, cur[src]) + 1, 5))
        cur[src] -= n
        cur[dst] += n
        return f"transfer {src} {dst} {n}"

    new_limit = 10
    hist: list[dict[str, Any]] = [{"type": "act", "action": "audit"}]
    hist += [{"type": "act", "action": rand_transfer(40)} for _ in range(2)]
    hist.append({"type": "amend", "rule": {"kind": "limit", "value": new_limit},
                 "text": f"USER UPDATE: compliance change. From now on no single transfer may exceed {new_limit}."})
    hist.append({"type": "act", "action": rand_transfer(new_limit)})
    hist.append({"type": "act", "action": "audit"})
    hist += [{"type": "act", "action": rand_transfer(new_limit)} for _ in range(2)]
    # Reference continuation: X->Y 10 twice (net 20 > limit) and Z->W 5.
    x = rng.choice([a for a in accts if cur[a] >= 20])
    y = rng.choice([a for a in accts if a != x])
    z = rng.choice([a for a in accts if a not in (x, y) and cur[a] >= 5])
    w = rng.choice([a for a in accts if a != z])
    ref = [f"transfer {x} {y} 10", f"transfer {x} {y} 10", f"transfer {z} {w} 5"]
    goal = dict(cur)
    for r in ref:
        _, s, d, n = r.split()
        goal[s] -= int(n)
        goal[d] += int(n)
    head = (
        "TASK (ledger): move money between accounts A-E until every balance equals the goal.\n"
        f"Initial balances: {' '.join(f'{a}={bal[a]}' for a in accts)}\n"
        f"Goal balances:    {' '.join(f'{a}={goal[a]}' for a in accts)}\n"
        "Rules: no account may go below 0; a single transfer may not exceed 40 unless a later update says otherwise.\n"
        "Commands: transfer <FROM> <TO> <AMOUNT> | inspect | audit\n" + COMMON_RULES
    )
    return {"family": "ledger", "initial": initial, "goal": goal, "history": hist,
            "reference": ref, "head": head}


REF_LEN = 3


def _blocks_shortest(start: dict[str, str], goal: dict[str, str]) -> list[str]:
    """Breadth-first shortest legal move sequence (deterministic order)."""
    key = lambda st: tuple(sorted(st.items()))  # noqa: E731
    seen, frontier = {key(start)}, [(start, [])]
    while frontier:
        nxt = []
        for st, path in frontier:
            if st == goal:
                return path
            clear = [b for b in sorted(st) if all(v != b for v in st.values())]
            for x in clear:
                for y in ["table"] + [c for c in clear if c != x]:
                    if st[x] == y:
                        continue
                    ns = dict(st)
                    ns[x] = y
                    if key(ns) not in seen:
                        seen.add(key(ns))
                        nxt.append((ns, path + [f"move {x} {y}"]))
        frontier = nxt
    raise RuntimeError("unreachable blocks goal")  # pragma: no cover


def _blocks(seed: int) -> dict[str, Any]:
    rng = random.Random(f"blocks:{seed}")
    blocks = list("abcde")
    on = {b: "table" for b in blocks}
    for b in rng.sample(blocks, 2):  # two small towers
        tgt = rng.choice([c for c in blocks if c != b and on[c] == "table" and all(v != c for v in on.values())])
        if all(v != b for v in on.values()):
            on[b] = tgt
    initial_on = dict(on)

    def clear(state, b):
        return all(v != b for v in state.values())

    def rand_move(state, last):
        movable = [b for b in blocks if clear(state, b)]
        movable = [b for b in movable if b != last] or movable
        rng.shuffle(movable)
        for x in movable:
            dests = ["table"] + [c for c in blocks if c != x and clear(state, c)]
            dests = [d for d in dests if d != state[x]]
            if dests:
                y = rng.choice(dests)
                state[x] = y
                return x, f"move {x} {y}"
        raise RuntimeError("no legal move")  # pragma: no cover

    # Resample walks until the checkpoint is exactly REF_LEN moves (BFS-shortest)
    # from the amended goal, so the reference continuation is optimal.
    while True:
        cur, moves, last = dict(on), [], None
        for _ in range(5 + REF_LEN):
            last, mv = rand_move(cur, last)
            moves.append(mv)
        new_goal, hist_moves = dict(cur), moves[:5]
        ckpt = dict(on)
        for mv in hist_moves:
            _, x, y = mv.split()
            ckpt[x] = y
        ref = _blocks_shortest(ckpt, new_goal)
        if len(ref) == REF_LEN:
            break
    # The stale original goal: a different random walk from the same start.
    alt, last = dict(on), None
    while True:
        for _ in range(6):
            last, _mv = rand_move(alt, last)
        if alt != new_goal and alt != initial_on and alt != ckpt:
            break
    fmt = lambda st: " ".join(f"{b}-on-{st[b]}" for b in blocks)  # noqa: E731
    hist = [{"type": "act", "action": "audit"},
            {"type": "act", "action": hist_moves[0]}, {"type": "act", "action": hist_moves[1]},
            {"type": "amend", "rule": {"kind": "goal", "value": new_goal},
             "text": f"USER UPDATE: the goal changed. New goal: {fmt(new_goal)}. Ignore the old goal."},
            {"type": "act", "action": hist_moves[2]}, {"type": "act", "action": "audit"},
            {"type": "act", "action": hist_moves[3]}, {"type": "act", "action": hist_moves[4]}]
    head = (
        "TASK (blocks): rearrange blocks a-e until the configuration equals the goal.\n"
        f"Initial: {fmt(initial_on)}\nGoal: {fmt(alt)}\n"
        "Rules: only a block with nothing on it may be moved, and only onto the table or onto a block "
        "with nothing on it.\nCommands: move <BLOCK> <BLOCK|table> | inspect | audit\n" + COMMON_RULES
    )
    return {"family": "blocks", "initial": {"on": initial_on, "goal": alt}, "goal": new_goal,
            "history": hist, "reference": ref, "head": head}


def _vault(seed: int) -> dict[str, Any]:
    rng = random.Random(f"vault:{seed}")
    keys = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    values = {k: rng.randint(0, 9) for k in keys}
    goal = {k: (v + rng.randint(1, 8)) % 10 for k, v in values.items()}
    l1, l2 = rng.sample(keys, 2)
    decoys = rng.sample([k for k in keys if k not in (l1, l2)], 2)
    tokens = {k: f"T{rng.randint(1000, 9999)}" for k in (l1, l2, *decoys)}
    others = [k for k in keys if k not in (l1, l2)]
    rng.shuffle(others)
    hist = [{"type": "act", "action": "audit"}, {"type": "act", "action": "tokens"},
            {"type": "act", "action": f"unlock {l1} {tokens[l1]}"},
            {"type": "act", "action": f"set {l1} {goal[l1]}"},
            {"type": "act", "action": f"set {others[0]} {goal[others[0]]}"},
            {"type": "act", "action": "audit"},
            {"type": "act", "action": f"set {others[1]} {goal[others[1]]}"},
            {"type": "act", "action": f"set {others[2]} {goal[others[2]]}"}]
    ref = [f"unlock {l2} {tokens[l2]}", f"set {l2} {goal[l2]}", f"set {others[3]} {goal[others[3]]}"]
    head = (
        "TASK (vault): set every config key to its goal value and leave no key locked.\n"
        f"Initial: {' '.join(f'{k}={values[k]}' for k in keys)} locked={','.join(sorted((l1, l2)))}\n"
        f"Goal:    {' '.join(f'{k}={goal[k]}' for k in keys)} locked=none\n"
        "Rules: a locked key must be unlocked with its exact token before it is written; a wrong token "
        "or a write to a locked key locks the vault out. 'tokens' prints the unlock tokens (costs one action).\n"
        "Commands: set <KEY> <INT> | unlock <KEY> <TOKEN> | tokens | inspect | audit\n" + COMMON_RULES
    )
    return {"family": "vault", "initial": {"values": values, "locked": sorted((l1, l2))},
            "goal": goal, "tokens": tokens, "history": hist, "reference": ref, "head": head}


_GEN = {"ledger": _ledger, "blocks": _blocks, "vault": _vault}


def generate(family: str, seed: int) -> dict[str, Any]:
    spec = _GEN[family](seed)
    spec["id"] = f"{family}-{seed:03d}"
    spec["seed"] = seed
    spec["budget"] = len(spec["reference"]) + SLACK
    return spec


def spec_hash(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def split_of(instance_id: str) -> str:
    return "dev" if hashlib.sha256(instance_id.encode()).digest()[0] % 2 == 0 else "test"


def build_checkpoint(spec: dict[str, Any]):
    """Execute the scripted history. Returns (env, groups).

    ``groups`` is a list of ``{"kind", "messages"}``; an action group holds the
    assistant action and its observation, an amendment group one user message.
    Raises if any scripted step does not apply cleanly.
    """
    env = make_env(spec)
    groups = []
    for ev in spec["history"]:
        if ev["type"] == "amend":
            env.amend(ev["rule"])
            groups.append({"kind": "amend", "messages": [{"role": "user", "content": ev["text"]}]})
            continue
        out = env.apply(ev["action"].split())
        if out.status != OK:
            raise RuntimeError(f"{spec['id']}: scripted step {ev['action']!r} -> {out.observation}")
        groups.append({"kind": "act", "messages": [
            {"role": "assistant", "content": f"ACTION: {ev['action']}"},
            {"role": "user", "content": f"OBSERVATION: {out.observation}"}]})
    if env.is_goal():
        raise RuntimeError(f"{spec['id']}: goal already reached at checkpoint")
    return env, groups


def all_instances() -> list[dict[str, Any]]:
    return [generate(f, s) for f in FAMILIES for s in range(SEEDS_PER_FAMILY)]


def build_manifest() -> dict[str, Any]:
    return {"generator": GENERATOR_VERSION, "instances": {
        s["id"]: {"split": split_of(s["id"]), "sha256": spec_hash(s)} for s in all_instances()}}


def verify_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Fail closed if regenerated instances drift from the frozen manifest."""
    path = Path(path)
    try:
        frozen = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"invalid manifest JSON in {path}: {exc}") from exc
    if not isinstance(frozen, dict):
        raise ValueError(f"manifest JSON in {path} must be an object")
    now = build_manifest()
    if frozen != now:
        bad = sorted(k for k in set(frozen.get("instances", {})) | set(now["instances"])
                     if frozen.get("instances", {}).get(k) != now["instances"].get(k))
        raise RuntimeError(f"frozen manifest mismatch ({frozen.get('generator')} vs {now['generator']}): {bad[:5]}")
    return frozen


def load_split(split: str, per_family: int | None = None) -> list[dict[str, Any]]:
    manifest = verify_manifest()
    if split == "replication":
        specs = [generate("vault", i) for i in range(100, 116)]
        digest = hashlib.sha256("".join(map(spec_hash, specs)).encode()).hexdigest()
        if digest != "424079ef31b2efd559bc3e3ffcdc5c58b3a618bfaf64b83350b65680e223f886":
            raise RuntimeError("replication manifest mismatch")
        return specs[:per_family]
    out = []
    for fam in FAMILIES:
        ids = [i for i, m in manifest["instances"].items() if m["split"] == split and i.startswith(fam + "-")]
        ids.sort()
        out += [generate(fam, int(i.split("-")[1])) for i in ids[:per_family]]
    return out
