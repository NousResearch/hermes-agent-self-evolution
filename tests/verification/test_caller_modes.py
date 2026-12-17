import json
import sys

import pytest

from evolution.verification.caller_modes import observe, panel
from evolution.verification.trace_audit import audit


def test_bound_shapes_without_values_including_missing_calls():
    def edit(value, *, mode=False):
        return value

    def caller(rows):
        return edit("private text", mode=rows)

    cases = []
    for args in ([], [0], [], False, None):
        with observe(edit) as seen:
            if args is not None:
                assert caller(args) == "private text"
        cases.append(seen)
    shapes = panel(cases)
    assert shapes["events"] == [0, 1, 0, 2, 3]
    assert "private" not in json.dumps(shapes)
    assert audit(**shapes, failed=[2], selected=[0, 1, 3, 4])["profile_error_floor"] == 1


def test_observation_restores_profiler_and_avoids_user_hooks():
    class Trap(list):
        def __len__(self):
            raise AssertionError

    def target(x, /, *extra, flag=True, **kwargs):
        raise RuntimeError

    prior = sys.getprofile()
    with pytest.raises(RuntimeError), observe(target) as seen:
        target(Trap(), 1, token="not stored")
    assert sys.getprofile() is prior
    assert len(seen) == 1 and "not stored" not in str(seen)
    with observe(target):
        with pytest.raises(RuntimeError), observe(target):
            pass
