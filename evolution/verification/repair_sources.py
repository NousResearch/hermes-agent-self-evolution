"""Check visible Python source copies before a historical self-repair trial.

Standalone stdlib script: run with python -I -S in a disposable image, before
starting an agent. Read a trusted JSON array of path/parent/fix hashes on stdin.
This is a source check, not proof of isolation. See docs/gates.md.
"""
import hashlib
from importlib.util import cache_from_source
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys


def _raise(error):
    raise error


def _cached_source(filename):
    # Strip the interpreter tag and optional optimization, not dots in the stem.
    stem = re.sub(r'\.[^.]+(?:\.opt-[a-zA-Z0-9]+)?\.pyc$', '', filename)
    return stem + '.py' if stem != filename else None


def _redirected(root, name):
    # Use the worker's absolute layout, including the interpreter's drive handling.
    source = (root / name).absolute()
    directory = Path(cache_from_source(str(source))).parent
    try:
        entries = os.listdir(directory)
    except FileNotFoundError:
        return []
    return ['prefix:' + (Path(name).parent / f).as_posix() for f in entries
            if _cached_source(f) == source.name]


def audit(root, targets):
    if not isinstance(targets, list) or not targets:
        raise ValueError('expected a nonempty target list')
    paths = set()
    for item in targets:
        if not isinstance(item, dict) or set(item) != {'path', 'parent', 'fix'}:
            raise ValueError('expected path, parent and fix')
        name = item['path']
        if not isinstance(name, str) or not name.endswith('.py') or '\\' in name:
            raise ValueError('expected a Python source path')
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or str(path) != name or name in paths:
            raise ValueError('expected unique relative paths')
        paths.add(name)
        for key in ('parent', 'fix'):
            if not isinstance(item[key], str) or not re.fullmatch('[a-f0-9]{64}', item[key]):
                raise ValueError('expected lowercase SHA-256')
        if item['parent'] == item['fix']:
            raise ValueError('indistinguishable revisions')

    if sys.pycache_prefix is not None and not Path(sys.pycache_prefix).is_dir():
        raise ValueError('redirected bytecode cache root is not a directory')
    cached = {name: [] for name in paths}
    sources = {}
    copies = {item['fix']: [] for item in targets}
    for directory, _, files in os.walk(root, onerror=_raise):
        for filename in files:
            if filename.endswith('.pyc'):
                rel = (Path(directory) / filename).relative_to(root)
                source = rel.with_suffix('.py')
                if rel.parent.name == '__pycache__':
                    original = _cached_source(filename)
                    if original:
                        source = rel.parent.parent / original
                if source.as_posix() in paths:
                    cached[source.as_posix()].append(rel.as_posix())
            if not filename.endswith('.py'):
                continue
            file = Path(directory) / filename
            if file.is_symlink() or not file.is_file():
                raise ValueError('nonregular Python source')
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            relative = file.relative_to(root).as_posix()
            if relative in paths:
                sources[relative] = digest
            if digest in copies:
                copies[digest].append(relative)

    rows = []
    for item in targets:
        name = item['path']
        if sys.pycache_prefix is not None:
            cached[name].extend(_redirected(root, name))
        states = {item['parent']: 'parent', item['fix']: 'fix', None: 'missing'}
        state = states.get(sources.get(name), 'other')
        rows.append(dict(path=name, state=state, bytecode=sorted(cached[name]), copies=sorted(copies[item['fix']])))
    return dict(ok=all(r['state'] == 'parent' and not r['copies'] and not r['bytecode'] for r in rows), rows=rows)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: repair_sources.py ROOT < targets.json')
    try:
        report = audit(Path(sys.argv[1]), json.load(sys.stdin))
    except (OSError, ValueError) as exc:
        report = dict(ok=False, error=str(exc))
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(0 if report['ok'] else 2)
