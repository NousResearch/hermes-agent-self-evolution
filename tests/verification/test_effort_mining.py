from evolution.verification.effort_contrasts import grade_panel, mine


def test_fixture_delta_is_data_not_executable_code():
    old = 'OLD = \'{"supported": ["max"]}\'\n'
    added = old + "raise RuntimeError()\nBODY = (\"400: {'supported': \"\n        \"['LOW', 'high']}\")\n"
    panel = mine(old, added)
    assert panel["400: {'supported': ['LOW', 'high']}"] == ("low", "high")
    assert panel['{"supported": ["LOW"]}'] == ("low",)
    assert panel["values not supported: ['low']"] == ()
    assert panel['{"supported": ["high-variant"]}'] == ()
    assert not any("max" in msg for msg in panel)
    assert grade_panel({"a": ("none",), "b": ()},
                       {"a": (["none"], "max"), "b": (["none"], "max")}) == {"a": True, "b": False}


def test_abstain_on_ambiguous_or_unrecognized_lists():
    for text in ['{"supported": ["low", "other"]}', '{"unsupported": ["low"]}',
                 '{"supported": ["low"], "supported": ["high"]}',
                 'supported levels: high; {"supported": ["low"]}']:
        assert mine("", "BODY = " + repr(text)) == {}
