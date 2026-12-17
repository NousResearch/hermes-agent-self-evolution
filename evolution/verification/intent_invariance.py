"""Check paired runtime-insertion and human-authored intent controls."""


def check(panel):
    if not isinstance(panel, dict) or panel.keys() != {"kanban", "todo"}:
        raise ValueError("expected kanban and todo producers")
    failed = []
    for source, cases in panel.items():
        expected = {"runtime", "quoted", "newer"}
        if source == "todo":
            expected.add("bare")
        if not isinstance(cases, dict) or cases.keys() != expected:
            raise ValueError("incomplete intent controls")
        for name, pair in cases.items():
            if not isinstance(pair, list) or len(pair) != 2 or not all(type(x) is bool for x in pair):
                raise ValueError("expected [exact anchor, exact memory input]")
            for surface, ok in zip(("anchor", "memory"), pair):
                if not ok and name != "bare":
                    failed.append(f"{source}/{name}/{surface}")
    return {"failed": sorted(failed), "bare_todo_retained": panel["todo"]["bare"]}
