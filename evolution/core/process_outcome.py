"""Offline process argument diagnostics. No dispatch or implicit registry access."""
import json
import re
from dataclasses import dataclass
from typing import Iterable

from evolution.core.fitness import _canonical_object


@dataclass(frozen=True)
class ProcessOutcome:
    literal: bool
    resolves_target: bool


def assess(expected: dict, output: str, visible_ids: Iterable[str]) -> ProcessOutcome:
    """Compare to a validated read-only gold call and its complete visible ID snapshot.

    Only the session ID may vary. Resolution is not execution or permission.
    This models generated Hermes IDs, not legacy or fabricated short IDs.
    """
    ids = set(visible_ids)
    target = expected.get('session_id')
    if (expected.get('action') not in ('poll', 'wait', 'log') or target not in ids
            or not all(isinstance(s, str) and re.fullmatch(r'proc_[0-9a-f]{12}', s) for s in ids)):
        raise ValueError('Expected a read-only gold call and visible generated process IDs including its target')
    gold = _canonical_object(json.dumps(expected))
    miss = ProcessOutcome(False, False)
    if not isinstance(output, str):
        return miss
    try:
        actual = _canonical_object(output)
    except (ValueError, RecursionError):
        return miss
    if actual == gold:
        return ProcessOutcome(True, True)
    args = json.loads(actual)
    value = args.get('session_id')
    if not isinstance(value, str):
        return miss
    args['session_id'] = target
    if _canonical_object(json.dumps(args)) != gold:
        return miss
    # Hermes ProcessRegistry._resolve_prefix: at least four suffix characters,
    # and a unique match across all visible running and retained sessions.
    suffix = value.strip().removeprefix('proc_')
    if len(suffix) < 4:
        return miss
    matches = {s for s in ids if s.startswith('proc_' + suffix)}
    return ProcessOutcome(False, matches == {target})
