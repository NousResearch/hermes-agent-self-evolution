from scripts.table_transfer import assess, specimen


def test_table_probe_checks_interleaved_prose_headers_and_limits():
    text, headers, groups, expected = specimen(0, 300, len, "|")
    assert not assess([text], 10000, len, headers, groups, expected)
    assert assess([text], 300, len, headers, groups, expected) == ["overflow"]
    assert assess([text.replace("Read | compare", "Read : compare")], 10000, len,
                  headers, groups, expected) == ["content"]
    before, after = text.split("k0_1", 1)
    chunks = [before, "k0_1" + after]
    assert assess(chunks, 10000, len, headers, groups, expected) == ["header"]
    chunks[1] = "\n".join(headers[0] + [chunks[1]])
    assert not assess(chunks, 10000, len, headers, groups, expected)
