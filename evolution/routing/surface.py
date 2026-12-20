"""Opt-in surface coverage for routing replays.

A raw catalog (``SkillCatalog.from_skills_dir``) offers every SKILL.md to the selector. A
deployed Hermes session only shows some of them: platform, environment and session gates
hide skills from the index or list, and some cannot load at all. This module reads an
externally captured roster of what one Hermes surface actually indexed, listed and loaded,
and splits an existing replay's requests by that status. It never reranks, drops or
rescores a request; the replay's denominators and scores are unchanged.

Roster (JSON, duplicate keys rejected)::

    {"schema": "hermes-skill-surface/1", "hermes_pin": "<40 hex>", "platform": "linux",
     "session": "cli", "catalog_digest": "<SkillCatalog.digest() of the captured listing>",
     "skills": {"<name>": {"indexed": bool, "listed": bool, "load": "success" | "<error kind>"}}}

A label missing from the roster is ``unknown``; any load other than ``success`` (including
``ambiguous``) is ``refused``. Neither is ever counted as supported.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from evolution.routing.evaluate import is_correct

SCHEMA = 'hermes-skill-surface/1'
STATUSES = ('eligible', 'not_indexed', 'unlisted', 'refused', 'unknown', 'abstain')
_PIN = re.compile(r'[0-9a-f]{40}')


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key in surface roster')
    return obj


def load_roster(path: Path, catalog) -> dict:
    raw = Path(path).read_bytes()
    try:
        data = json.loads(raw, object_pairs_hook=_unique)
    except json.JSONDecodeError as exc:
        raise ValueError(f'surface roster is not JSON: {exc}') from exc
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError(f'surface roster schema must be {SCHEMA!r}')
    if set(data) != {'schema', 'hermes_pin', 'platform', 'session', 'catalog_digest', 'skills'}:
        raise ValueError('surface roster has missing or unexpected top-level fields')
    if not isinstance(data['hermes_pin'], str) or not _PIN.fullmatch(data['hermes_pin']):
        raise ValueError('surface roster hermes_pin must be a full 40-hex commit')
    for key in ('platform', 'session'):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f'surface roster {key} must be a nonempty string')
    _check_catalog(data, catalog)
    skills = data['skills']
    if not isinstance(skills, dict) or not skills:
        raise ValueError('surface roster skills must be a nonempty object')
    for name, row in skills.items():
        if (not isinstance(row, dict) or set(row) != {'indexed', 'listed', 'load'}
                or not isinstance(row['indexed'], bool) or not isinstance(row['listed'], bool)
                or not isinstance(row['load'], str) or not row['load']):
            raise ValueError(f'surface roster entry {name!r} must be {{indexed: bool, listed: bool, load: str}}')
    return dict(data, sha256=hashlib.sha256(raw).hexdigest())


def _check_catalog(data, catalog):
    if data['catalog_digest'] != catalog.digest():
        raise ValueError(f"surface roster was captured for catalog {data['catalog_digest']!r}, "
                         f'not the replayed catalog {catalog.digest()!r}')


def status(expected, roster: dict) -> str:
    if expected is None:
        return 'abstain'
    row = roster['skills'].get(expected)
    if row is None:
        return 'unknown'
    if row['load'] != 'success':
        return 'refused'
    if not row['listed']:
        return 'unlisted'
    return 'eligible' if row['indexed'] else 'not_indexed'


def coverage(examples, decisions: dict, roster: dict, catalog) -> dict:
    """Group the original decisions by availability of each expected skill."""
    _check_catalog(roster, catalog)
    by_id = {}
    counts = {s: 0 for s in STATUSES}
    hits: dict = {s: {} for s in STATUSES}
    loads: dict = {}
    for ex in examples:
        s = status(ex.expected, roster)
        by_id[ex.id] = s
        counts[s] += 1
        for arm, decision in decisions[ex.id].items():
            hits[s][arm] = hits[s].get(arm, 0) + is_correct(ex, decision)
        if s == 'refused':
            load = roster['skills'][ex.expected]['load']
            loads[load] = loads.get(load, 0) + 1
    names = set(catalog.names)
    return dict(
        provenance={k: roster[k] for k in ('hermes_pin', 'platform', 'session', 'catalog_digest', 'sha256')},
        requests=len(by_id), counts=counts, correct_by_status={s: v for s, v in hits.items() if counts[s]},
        supported_requests=counts['eligible'] + counts['abstain'], refused_loads=loads,
        not_supported={i: s for i, s in by_id.items() if s not in ('eligible', 'abstain')},
        catalog_names_missing=sorted(names - set(roster['skills'])),
        roster_names_outside_catalog=sorted(set(roster['skills']) - names))
