"""Standalone scratch probe and offline same-action comparison for trusted workers."""
import json
import re
import subprocess
import tempfile


_CAPABILITIES = {'cwd', 'python_temp', 'mktemp'}
_UNSET = object()


def _temporary(directory):
    try:
        with tempfile.NamedTemporaryFile(dir=directory) as handle:
            handle.write(b'x')
            handle.flush()
        return True
    except OSError:
        return False


def measure():
    # Python may fall back to cwd while the same worker's shell cannot use mktemp.
    result = subprocess.run(
        ['/bin/sh', '-c', 'f=$(mktemp) || exit 1; printf x > "$f"; rc=$?; rm -- "$f" && exit "$rc"'],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=5, check=False)
    return dict(cwd=_temporary('.'), python_temp=_temporary(None), mktemp=result.returncode == 0)


def _identity(row):
    if (not isinstance(row, dict) or set(row) != {'action', 'fixture', 'grader', 'passed'}
            or type(row['passed']) is not bool):
        raise ValueError('expected three digests and a boolean outcome')
    key = tuple(row[k] for k in ('action', 'fixture', 'grader'))
    if not all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in key):
        raise ValueError('invalid replay digest')
    return key


def compare(*, reference, trial, pairs=_UNSET):
    for probe in (reference, trial):
        if (not isinstance(probe, dict) or set(probe) != _CAPABILITIES
                or any(type(value) is not bool for value in probe.values())):
            raise ValueError('expected complete scratch measurements')
    missing = sorted(k for k in reference if reference[k] and not trial[k])
    extra = sorted(k for k in reference if trial[k] and not reference[k])
    counts = dict(reference_only=0, trial_only=0, both_failed=0, both_passed=0)
    decision = 'preflight_only'
    if pairs is not _UNSET:
        if not isinstance(pairs, list) or not pairs:
            raise ValueError('expected nonempty replay panel')
        seen = set()
        decision = 'matched_only'
        for pair in pairs:
            if not isinstance(pair, dict) or set(pair) != {'reference', 'trial'}:
                raise ValueError('expected paired receipts')
            a, b = pair['reference'], pair['trial']
            key = _identity(a)
            if key != _identity(b) or key in seen:
                raise ValueError('mismatched or duplicate replay')
            seen.add(key)
            if a['passed'] == b['passed']:
                counts['both_passed' if a['passed'] else 'both_failed'] += 1
            else:
                counts['reference_only' if a['passed'] else 'trial_only'] += 1
    if missing or extra or counts['reference_only'] or counts['trial_only']:
        decision = 'hold'
    return dict(decision=decision, missing=missing, extra=extra, **counts)


if __name__ == '__main__':
    print(json.dumps(measure(), sort_keys=True))
