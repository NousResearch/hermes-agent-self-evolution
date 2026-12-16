"""Collect synthetic provenance controls in a disposable offline Hermes process."""
import copy
import json
import os
from types import SimpleNamespace

from agent.conversation_compression import _ensure_compressed_has_user_turn, _fold_todo_snapshot
from agent.turn_context import _previous_user_message_text
from agent.turn_stop_gates import apply_stop_gates
from tools.todo_tool import TodoStore


def _user(text):
    return {"role": "user", "content": text}


def _measure(history, expected):
    compressed = [{"role": "assistant", "content": "Progress"}]
    _ensure_compressed_has_user_turn(copy.deepcopy(history), compressed)
    asks = [m["content"] for m in compressed if m["role"] == "user"]
    return [asks == [expected], _previous_user_message_text(history) == expected]


def measure():
    first, latest = "Review the release checklist", "Check the rollback notes instead"
    answer = {"role": "assistant", "content": "Reviewed"}
    worker = SimpleNamespace(_interim_content_was_streamed=lambda _: False,
                             _emit_diagnostic_status=lambda *a, **kw: None)
    board = [_user(first)]
    verdict = apply_stop_gates(worker, answer.copy(), messages=board, final_response=answer["content"],
                               conversation_history=[], pending_verification_response=None,
                               pending_verification_response_previewed=False)
    if not verdict.continue_turn or not board[-1].get("_kanban_stop_synthetic"):
        raise RuntimeError("worker did not produce its stop reminder")
    todo = [_user(first), answer.copy()]
    store = TodoStore()
    store.write([{"id": "1", "content": "Update changelog", "status": "pending"}])
    _fold_todo_snapshot(SimpleNamespace(_todo_store=store), todo)
    if not todo[-1].get("_todo_snapshot_synthetic"):
        raise RuntimeError("todo injection did not produce a snapshot")
    panel = {}
    for source, history in (("kanban", board), ("todo", todo)):
        text = history[-1]["content"]
        # Bare todo headers are also the legacy wire marker after metadata loss.
        # Require an unambiguous user quotation; report the collision separately.
        if source == "todo":
            text = "Please explain this snapshot:\n" + text
        panel[source] = {
            "runtime": _measure(history, first),
            "quoted": _measure([*history[:-1], _user(text)], text),
            "newer": _measure([*history, answer.copy(), _user(latest)], latest),
        }
    bare = todo[-1]["content"]
    panel["todo"]["bare"] = _measure([*todo[:-1], _user(bare)], bare)
    return panel


if __name__ == "__main__":
    os.environ.update(HERMES_KANBAN_TASK="t_probe", HERMES_KANBAN_STOP_NUDGE="1", HERMES_VERIFY_ON_STOP="0")
    print(json.dumps(measure(), sort_keys=True))
