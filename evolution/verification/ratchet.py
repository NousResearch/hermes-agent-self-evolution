"""Compare trusted, per-case behavior checks against an independently pinned baseline."""
import argparse
import hashlib
import json
from pathlib import Path

from evolution.core.pair_gate import _unique_object


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _checks(row, fields):
    if not isinstance(row, dict) or row.keys() != fields:
        raise ValueError('unexpected fields')
    checks = row['checks']
    if not isinstance(checks, dict) or not checks or not all(
        _name(k) and type(v) is bool for k, v in checks.items()
    ):
        raise ValueError('expected named boolean checks')
    return checks


def compare(plan_bytes: bytes, evidence_bytes: bytes, commitment: str) -> dict:
    if hashlib.sha256(plan_bytes).hexdigest() != commitment:
        raise ValueError('baseline commitment mismatch')
    plan = json.loads(plan_bytes, object_pairs_hook=_unique_object)
    row = json.loads(evidence_bytes, object_pairs_hook=_unique_object)
    before = _checks(plan, {'suite', 'baseline', 'required', 'checks'})
    after = _checks(row, {'candidate', 'commitment', 'checks'})
    if row['commitment'] != commitment or before.keys() != after.keys():
        raise ValueError('evidence does not match plan')
    if not all(map(_name, [plan['suite'], plan['baseline'], row['candidate']])):
        raise ValueError('missing identity')
    required = plan['required']
    if (not isinstance(required, list) or not all(map(_name, required))
            or len(set(required)) != len(required) or not set(required) <= before.keys()):
        raise ValueError('invalid required checks')
    gained = sorted(k for k in before if not before[k] and after[k])
    lost = sorted(k for k in before if before[k] and not after[k])
    missing = sorted(k for k in required if not after[k])
    return dict(commitment=commitment, suite=plan['suite'], baseline=plan['baseline'],
                candidate=row['candidate'], gained=gained, lost=lost, unmet=missing,
                improved=bool(gained) and not lost and not missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--commitment', required=True)
    args = parser.parse_args()
    try:
        result = compare(args.plan.read_bytes(), args.evidence.read_bytes(), args.commitment)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))
    return 0 if result['improved'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
