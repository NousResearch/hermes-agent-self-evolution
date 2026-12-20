import json

import pytest

from evolution.verification.answer import grade_record, grade_tokens


@pytest.mark.parametrize("output, reason", [
    (" RED 1\n", "exact"), (None, "missing"), ("  ", "missing"),
    ("red  1", "format_only"), ("RED\n1", "format_only"),
    ("RED 2", "wrong_value"), ("GREEN 1", "wrong_value"),
    ("RED 1 because private", "wrong_count"), ("`RED 1`", "wrong_value"),
])
def test_strict_tokens(output, reason):
    assert grade_tokens(output, "RED 1") == reason


def test_token_gold_is_canonical():
    for gold in (None, "", " RED", "RED  1", "RED\t1"):
        with pytest.raises(ValueError):
            grade_tokens("private", gold)


@pytest.mark.parametrize("output, reason", [
    (' {"name":"A", "count":1} ', 'exact'),
    ('```json\n{"count":1,"name":"A"}\n```', 'wrapped_correct'),
    ('```\n{"count":2,"name":"A"}\n```', 'wrapped_wrong'),
    ('{"count":2,"name":"A"}', 'wrong_value'),
    ('{"count":true,"name":"A"}', 'wrong_type'),
    ('{"count":1.0,"name":"A"}', 'wrong_type'),
    ('{"count":1}', 'wrong_fields'),
    ('{"name":"A","count":2,"count":1}', 'invalid'),
    ('{"name":"A","count":NaN}', 'invalid'),
    ('[]', 'not_object'),
    ('', 'missing'),
    ('The answer is {"count":1,"name":"A"}', 'invalid'),
    ('[' * 5000, 'invalid'),
])
def test_delivery(output, reason):
    assert grade_record(output, {"count": 1, "name": "A"}) == reason


def test_grade_does_not_export_content_or_accept_bad_gold():
    assert 'private' not in json.dumps(grade_record('{"private":2}', {"n": 0}))
    with pytest.raises(ValueError):
        grade_record('null', {})
