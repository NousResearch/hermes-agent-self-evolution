from scripts.argument_probes import candidates, select


def test_changed_functions_and_unlabeled_outliers():
    base = "def keep(d): return d['unchanged']\n"
    new = base + "def route(d): return d.get('region') == 'north' or d.pop('key') or d['extra']\n"
    assert candidates(base, new) == {"region", "north", "key", "extra"}
    assert not candidates(new, new)
    assert select([[1, 2, 2], [4, 3, 3]]) == 0
    assert select([[1, 2, 2], [3, 4, 3]]) is None
    assert select([[1, 2], [3, 3]]) is None
