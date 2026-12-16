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


def test_wrap_only_at_real_message_boundary_and_never_inside_a_row():
    text, *oracle = specimen(1200, 300, len, "[")
    left, right = text.split("Read [", 1)
    chunks = [left + "Read (1/2)", "[" + right + " (2/2)"]
    assert not assess(chunks, 10000, len, *oracle)
    for bad in ([text.replace("Read [", "Read\n[")],
                [text.replace("Read [", "Read  [")],
                [chunks[0], chunks[1].replace("[ compare", "compare")],
                text.split(" | ", 1)):
        assert "content" in assess(bad, 10000, len, *oracle)
    row = next(iter(oracle[1]))
    before, after = text.split(row, 1)
    a, b = row.split(" ", 1)
    assert "content" in assess([before + a, b + after], 10000, len, *oracle)


def test_fail_fast_cannot_shortcut_a_pass_or_hide_a_first_failure():
    from scripts.table_transfer import run

    calls = []

    def split(text, limit, len_fn):
        calls.append(limit)
        return [text]

    full = run(split)
    assert full["count"] == len(calls) == 2304
    calls.clear()
    early = run(split, fail_fast=True)
    assert early["count"] == len(calls) == 1
    assert early["failures"] == dict(list(full["failures"].items())[:1])
    assert early["incomplete"] is True
    assert "incomplete" not in full
