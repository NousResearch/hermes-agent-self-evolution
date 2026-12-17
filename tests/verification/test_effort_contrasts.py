import pytest

from evolution.verification.effort_contrasts import cases, grade


def test_hold_level_names_fixed_while_changing_the_meaning_of_the_list():
    panel = cases()
    assert len(set(panel.values())) == len(panel) == 125
    outputs = {key: (list(key[1]) if key[0] in ("prose", "structured") else [],
                     "high" if key[0] in ("prose", "structured") else "max")
               for key in panel}
    key = ("structured", ("high", "low"))
    assert grade(outputs)[key]
    outputs[key] = (["low", "high"], "high")
    assert not grade(outputs)[key]
    negative = ("refused", key[1])
    outputs[negative] = ([], "low")
    assert not grade(outputs)[negative]


def test_require_every_control_and_valid_worker_shape():
    with pytest.raises(ValueError):
        grade({})
    results = dict.fromkeys(cases(), ([], "max"))
    results[next(iter(results))] = None
    with pytest.raises(ValueError):
        grade(results)
