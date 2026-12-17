"""Independent expectations for the isolated nested dispatcher probe."""
_EXPECTED = [
    ("seed", "success", False, ["read_file"]),
    ("define", "success", True, []),
    ("invoke", "success", True, ["read_file", "read_file"]),
    ("shadow", "success", True, ["search_files"]),
    ("late_error", "error", True, ["read_file"]),
    ("reset", "success", False, []),
]


def check(panel):
    if not isinstance(panel, list) or len(panel) != len(_EXPECTED):
        raise ValueError("expected complete ordered probe")
    failed = []
    for row, (label, status, reused, names) in zip(panel, _EXPECTED):
        if not isinstance(row, list) or len(row) != 5 or row[0] != label:
            raise ValueError("unexpected probe step")
        _, state, warm, count, tools = row
        if (not isinstance(state, str) or type(warm) is not bool or type(count) is not int or count < 0
                or not isinstance(tools, list) or not all(isinstance(t, str) and t for t in tools)):
            raise ValueError("invalid dispatch observation")
        if (state, warm, count, tools) != (status, reused, len(names), names):
            failed.append(label)
    return dict(decision="hold" if failed else "probe_only", failed=failed)
