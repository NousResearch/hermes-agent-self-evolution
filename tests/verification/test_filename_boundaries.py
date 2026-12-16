from evolution.verification.text_roundtrip import filename_boundaries


def test_filename_endings_are_distinct_from_interior_punctuation():
    names = filename_boundaries()
    assert len(set(names)) == len(names) == 68
    assert all(name.count("/") == 2 for name in names)
    assert {"/board/notes?", "/board/é notes?", "/board/é (` notes ').txt"} <= set(names)
