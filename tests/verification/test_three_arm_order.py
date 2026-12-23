import json
from itertools import permutations, product

import pytest

from evolution.verification.cli import main
from evolution.verification.three_arm_order import audit


def panel(*orders):
    return {"rows": [[str(i), "route", arm] for i, order in enumerate(orders) for arm in order], "losses": 1}


def test_order_cli(tmp_path, capsys):
    src = tmp_path / "plan.json"
    for orders, status, distance in [(["ABC", "BCA", "CAB"] * 2, 0, 2),
                                     (["ABC", "BCA", "CAB", "ACB"], 1, 1),
                                     (["ABC", "ACB", "BAC", "BCA"], 1, 0)]:
        src.write_text(json.dumps(panel(*orders)))
        assert main(["three-arm-order", str(src)]) == status
        assert json.loads(capsys.readouterr().out)["routes"]["route"]["distance"] == distance
    src.write_text(json.dumps(panel("AAB")))
    assert main(["three-arm-order", str(src)]) == 2


def test_census_and_scope():
    orders = list(permutations("ABC"))
    assert sum(audit(panel(*p))["identified"] for p in product(orders, repeat=4)) == 216
    assert audit(panel(*orders))["robust"]
    positive = panel(*orders)
    positive["rows"] += [[i, "other", a] for i, _, a in panel(*(["ABC"] * 6))["rows"]]
    assert not audit(positive)["identified"]
    for bad in [panel(), panel("ABC", "AB"), panel("ABC", "BCD"), dict(panel("ABC"), losses=True),
                dict(panel("ABC"), rows=panel("ABC")["rows"] * 2), dict(positive, rows=positive["rows"][:-3])]:
        with pytest.raises(ValueError):
            audit(bad)
