import pytest

from evolution.verification.text_roundtrip import history_support


def test_different_modules_can_have_identical_entry_points_and_outcomes():
    base = "def format_reference_value(x): return x\ndef parse_context_references(x): return x\n"
    changed = base.replace("(x): return x", "(x): return str(x)")
    rows = [(base, [1]), (base + "A = 2", [1]), (changed, [1]), (base, [1])]
    assert history_support("file", rows) == {"modules": 3, "entry_points": 2, "behaviors": 1}
    with pytest.raises(ValueError):
        history_support("file", rows + [(base, [True])])
    with pytest.raises(ValueError):
        history_support("file", [(base, [1]), (changed, [1, 2])])
