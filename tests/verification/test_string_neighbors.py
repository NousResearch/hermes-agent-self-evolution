from evolution.verification.string_neighbors import neighbors


def test_new_whitespace_predicate_targets_gaps_and_preserves_seed():
    old = "def f(s): return s"
    new = "def f(s): return s.rstrip(' ')"
    seed = "first\nsecond"
    rows = list(neighbors(old, new, seed, limit=100))
    assert "first \nsecond" in rows and "first\r\nsecond" in rows
    assert seed not in rows and len(set(rows)) == len(rows)
    assert list(neighbors(old, new, seed, limit=3)) == rows[:3]
    assert not list(neighbors(new, new + "\n# whitespace", seed, limit=10))


def test_changed_regex_generates_uniform_and_single_run_variants():
    rows = list(neighbors("", r"rx = re.compile(r'\s+')", "a | b", limit=100))
    assert "a\t|\tb" in rows and "a\t| b" in rows
    assert not list(neighbors("", "x = 1", "a | b", limit=10))
    for change in (r"x == '\n'", r"s.startswith('\r\n')"):
        assert list(neighbors("", change, "a | b", limit=1)) == rows[:1]
