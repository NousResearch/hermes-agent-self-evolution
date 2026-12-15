import json

import pytest

from evolution.verification.answer import grade_record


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
