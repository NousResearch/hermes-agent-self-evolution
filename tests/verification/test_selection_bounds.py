import hashlib
import itertools
import json
from fractions import Fraction

from evolution.verification.cli import main


def test_bounds_match_every_completion(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    results = tmp_path / "observed.json"
    plan.write_text(json.dumps({"one": {"a": True, "b": True, "c": False}, "two": {"d": True}}))
    args = ["selection-bounds", str(plan), str(results), "--sha256", hashlib.sha256(plan.read_bytes()).hexdigest()]
    for values in itertools.product((True, False, None), repeat=3):
        results.write_text(json.dumps({k: v for k, v in zip("abc", values) if v is not None}))
        gains = [(Fraction(a + b, 2) - Fraction(a + b + c, 3)) / 2
                 for a, b, c in itertools.product((0, 1), repeat=3)
                 if all(x is None or x == y for x, y in zip(values, (a, b, c)))]
        assert main(args) == int(min(gains) <= 0)
        report = json.loads(capsys.readouterr().out)
        assert [Fraction(report[k]) for k in ("lower", "upper")] == [min(gains), max(gains)]
        assert report["unknown"] == 1 + values.count(None)


def test_next_reports_largest_certain_width_drop_and_stops(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    observed = tmp_path / "grades.json"
    plan.write_text('{"A":{"a":true,"b":true,"c":true,"z":false}}')
    args = ["selection-bounds", str(plan), str(observed), "--sha256", hashlib.sha256(plan.read_bytes()).hexdigest()]
    observed.write_text('{}')
    assert main(args) == 1
    assert "next" not in json.loads(capsys.readouterr().out)
    for known, expected, rc in [({}, "z", 1), ({"z": True}, None, 1),
                                ({"z": False}, "a", 1), ({"z": False, "a": True}, None, 0)]:
        observed.write_text(json.dumps(known))
        assert main(args + ["--next"]) == rc
        result = json.loads(capsys.readouterr().out)
        assert result["next"] == expected
        if expected:
            width = Fraction(result["upper"]) - Fraction(result["lower"])
            for grade in (True, False):
                observed.write_text(json.dumps({**known, expected: grade}))
                main(args)
                after = json.loads(capsys.readouterr().out)
                assert width - (Fraction(after["upper"]) - Fraction(after["lower"])) == Fraction(result["width_drop"])


def test_refuse_changed_roster_or_bad_receipts(tmp_path):
    plan = tmp_path / "plan.json"
    results = tmp_path / "observed.json"
    for raw, evidence in [('{}', '{}'), ('{"g":{"a":false}}', '{}'), ('{"g":{"a":1}}', '{}'),
                          ('{"g":{"a":true},"h":{"a":true}}', '{}'),
                          ('{"g":{"a":true}}', '{"b":true}'), ('{"g":{"a":true}}', '{"a":1}'),
                          ('{"g":{"a":true}}', '{"a":true,"a":false}')]:
        plan.write_text(raw)
        results.write_text(evidence)
        args = ["selection-bounds", str(plan), str(results), "--sha256", hashlib.sha256(plan.read_bytes()).hexdigest()]
        assert main(args) == 2
    results.write_text('{}')
    plan.write_text('{"g":{"a":true,"b":false}}')
    assert main(args) == 2
