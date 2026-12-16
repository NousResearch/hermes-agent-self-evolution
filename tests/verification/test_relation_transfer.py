import pytest

from evolution.verification.observed_relations import transfer


def test_intersect_partitions_without_consulting_the_target():
    wire = {i: dict(base=str(i), alias=str(i), extra=str(i), constant="x") for i in range(4)}
    effort: dict[int, dict[str, str | None]] = {i: dict(row, extra="other") for i, row in wire.items()}
    target = {i: dict(row, alias="different") for i, row in wire.items()}
    panels = {"wire": wire, "effort": effort, "policy": target}
    assert transfer(panels, target="policy") == (("alias", "base"),)
    panels["policy"] = {}
    assert transfer(panels, target="policy") == (("alias", "base"),)
    effort[1]["alias"] = None
    assert transfer(panels, target="policy") == ()


def test_require_two_aligned_controls_and_target_key():
    rows = {i: dict(a=str(i), b=str(i)) for i in range(4)}
    panels = {"one": rows, "target": {}}
    with pytest.raises(ValueError):
        transfer(panels, target="target")
    panels["two"] = {k + 1: v for k, v in rows.items()}
    with pytest.raises(ValueError):
        transfer(panels, target="target")
    with pytest.raises(ValueError):
        transfer(panels, target="typo")
