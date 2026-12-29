"""Hash-chained patch/revert traces and a replayable rejection cache (#118).

Events are plain dicts. ``head`` chains SHA-256 over canonical events, so any
edit to a recorded attempt breaks replay. The cache remembers the first
failing obligation of a rejected patch under a frozen contract; ``replay_cache``
re-runs every cached rejection and refuses a mismatch. Pure stdlib, no model
calls, no network. This module never decides acceptance; it only records and
reproduces evidence.
"""

from hashlib import sha256 as _sha256
import json
from pathlib import Path

TOOL_FILE = "tool.py"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def sha256(data):
    return _sha256(data).hexdigest()


def head(events):
    """Hash-chain head over the recorded events, in order."""
    chain = "0" * 64
    for event in events:
        chain = sha256((chain + canonical(event).decode()).encode())
    return chain


def append(events, kind, **fields):
    """Return a new event list with one appended event. Never mutates input."""
    return [*events, {"seq": len(events), "kind": kind, **fields}]


def verify(events, expected_head):
    if not isinstance(events, list) or any(
            not isinstance(e, dict) or e.get("seq") != i for i, e in enumerate(events)):
        raise ValueError("trace events are missing or out of order")
    if head(events) != expected_head:
        raise ValueError("trace does not match its recorded head")
    return head(events)


def read_source(workspace):
    root = Path(workspace)
    path = root / TOOL_FILE
    if list(root.iterdir()) != [path] or path.is_symlink() or not path.is_file():
        raise ValueError("workspace must contain only the fixture tool.py")
    return path.read_bytes().decode("utf-8")


def apply(workspace, source):
    """Write a candidate over the tool file; return the prior content hash."""
    path = Path(workspace) / TOOL_FILE
    before = sha256(path.read_bytes())
    path.write_bytes(source.encode())
    return before


def revert(workspace, original):
    """Restore the trusted baseline; return the restored content hash."""
    path = Path(workspace) / TOOL_FILE
    path.write_bytes(original.encode())
    return sha256(path.read_bytes())


def replay_patches(workspace, events, original):
    """Re-apply and revert every recorded patch on a fresh workspace.

    The workspace must start at ``original``. Each apply/revert must reproduce
    the exact content hashes recorded at search time; the final state must be
    the baseline. Raises on any drift instead of silently continuing.
    """
    workspace = Path(workspace)
    if read_source(workspace) != original:
        raise ValueError("replay workspace must start at the baseline")
    for event in events:
        kind = event.get("kind")
        if kind == "apply":
            if sha256((workspace / TOOL_FILE).read_bytes()) != event["before_sha256"]:
                raise ValueError("apply precondition drifted")
            if sha256(event["source"].encode()) != event["patch_sha256"]:
                raise ValueError("recorded patch source does not match its hash")
            (workspace / TOOL_FILE).write_bytes(event["source"].encode())
            if sha256((workspace / TOOL_FILE).read_bytes()) != event["after_sha256"]:
                raise ValueError("apply result drifted")
        elif kind == "revert":
            if sha256((workspace / TOOL_FILE).read_bytes()) != event["before_sha256"]:
                raise ValueError("revert precondition drifted")
            (workspace / TOOL_FILE).write_bytes(original.encode())
            if sha256((workspace / TOOL_FILE).read_bytes()) != event["after_sha256"]:
                raise ValueError("revert result drifted")
    if read_source(workspace) != original:
        raise ValueError("trace did not end at the baseline")
    return sha256(read_source(workspace).encode())


def cache_key(patch_sha256, contract):
    return f"{patch_sha256}:{contract}"


def cache_digest(cache):
    return sha256(canonical(cache))


def replay_cache(cache, contract, oracle, *, stages=None):
    """Re-run each cached rejection and require the identical obligation.

    ``oracle(source, case)`` returns None or a named reason. A cached entry
    must still fail, with the same reason, under the same contract. When
    ``stages`` is given, each entry's case must belong to that stage. Returns
    the number of reproduced rejections; raises on any mismatch.
    """
    if not isinstance(cache, dict):
        raise ValueError("cache must be a mapping")
    allowed = (
        {name: {canonical(c) for c in cases} for name, cases in stages.items()}
        if stages is not None else None
    )
    for key, entry in cache.items():
        patch, _, bound = key.partition(":")
        if bound != contract:
            raise ValueError("cache entry belongs to a different contract")
        if not isinstance(entry, dict) or sha256(entry["source"].encode()) != patch:
            raise ValueError("cache entry source does not match its key")
        stage = entry.get("stage")
        if stage not in ("visible", "selection"):
            raise ValueError("cache entry has an unknown stage")
        if allowed is not None and canonical(entry["case"]) not in allowed.get(stage, ()):
            raise ValueError("cache entry case does not belong to its stage")
        reason = oracle(entry["source"], entry["case"])
        if reason is None or reason != entry.get("reason"):
            raise ValueError("cached rejection does not reproduce")
    return len(cache)