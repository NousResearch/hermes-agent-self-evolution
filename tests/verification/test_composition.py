import json


def turn(*names):
    return {"role": "assistant", "tool_calls": [
        {"id": str(i), "function": {"name": name}} for i, name in enumerate(names)
    ]}


def result(i, count, status="success"):
    return {"role": "tool", "tool_call_id": str(i), "content": json.dumps({
        "status": status, "tool_calls_made": count, "output": "private",
    })}


def test_parallel_and_nested_work_are_not_model_rounds():
    from evolution.verification.composition import summarize

    rows = [turn("execute_code", "terminal", "execute_code"),
            result(2, 3, "error"), result(1, 99), result(0, 0),
            {"role": "assistant", "content": "private"}]
    assert summarize(rows) == {
        "tool_turns": 1, "outer_calls": 3, "code_calls": 2, "unknown": 0,
        "reported_dispatches": 3, "multi_dispatch_cells": 1,
        "non_success_cells": 1, "non_success_dispatches": 3,
    }

def test_missing_ambiguous_or_invalid_receipts_are_not_zeros():
    from evolution.verification.composition import summarize

    interrupted = summarize([turn("execute_code"), result(0, 2, "interrupted")])
    assert interrupted["non_success_dispatches"] == 2
    for bad in [[], [result(0, True)], [result(0, -1)], [result(0, 2)] * 2,
                [dict(result(0, 3), tool_name="terminal")],
                [dict(result(0, 3), content='{"status":"success","tool_calls_made":2,"tool_calls_made":3}')],
                [dict(result(0, 3), content="truncated")], [result(0, 2, None)]]:
        stats = summarize([turn("execute_code"), *bad])
        assert stats["unknown"] == 1 and stats["reported_dispatches"] == 0
    assert summarize([turn("execute_code"), turn("execute_code"), result(0, 1)])["unknown"] == 2
