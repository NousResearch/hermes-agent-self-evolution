"""Run in a fresh, isolated interpreter with the trusted target Hermes importable."""
import json
import os
import sys
from types import SimpleNamespace

from agent.conversation_compression import _rebind_session_context
from agent.delegation_context import delegated_child_context
from agent.subagents import child_run
from approval.context import set_current_session_key
from gateway.session_context import set_current_session_id
from tools import code_kernel as kernel


def _scope(child):
    # Use the revision's owner resolver, including the original batch-scoped implementation.
    owner = getattr(child_run, "_kernel_owner_session_id", getattr(child_run, "_delegation_id", None))
    kwargs = {"delegation_id": owner(child)} if owner else {}
    return delegated_child_context(child.session_id, **kwargs)


def measure():
    if kernel._KERNELS:
        raise RuntimeError("requires an empty kernel registry")
    set_current_session_key("probe")
    set_current_session_id("parent")
    observed: dict[str, int | str] = {}
    children = set()

    def cell(key, code, *, reset=False):
        raw = kernel.execute_in_session_kernel(
            code, task_id="probe", mode="local", child_python=sys.executable,
            child_cwd=os.getcwd(), sandbox_tools=frozenset(), timeout=10,
            max_tool_calls=1, reset=reset, is_interrupted=lambda: False,
        )
        try:
            result = json.loads(raw)
        except (TypeError, ValueError):
            result = {}
        if not isinstance(result, dict):
            result = {}
        observed[key] = str(result.get("output", "")).strip() if result.get("status") == "success" else "error"
        if key not in ("parent_before", "parent_after"):
            children.update(k.proc for k in kernel._KERNELS.values() if k.proc is not parent)

    a, b = (SimpleNamespace(session_id=name, _delegation_id="batch", close=lambda: None)
            for name in ("left", "right"))
    try:
        cell("parent_before", "x = 11; print(x)")
        parent, = (k.proc for k in kernel._KERNELS.values())
        with _scope(a):
            cell("first_read", "print(globals().get('x', 'absent')); x = 41")
            a.session_id = "left-rotated"
            _rebind_session_context(a.session_id)
            cell("rotated", "print(x + 1)")
        with _scope(b):
            cell("sibling_read", "print(globals().get('x', 'absent')); x = 17")
        with _scope(a):
            cell("child_retry", "print(x)")
        child_run._ChildRun.close_resources(SimpleNamespace(child=a))
        # A late global cleanup must not conceal an already abandoned child.
        after_first = sum(p.poll() is None for p in children)
        with _scope(b):
            cell("sibling_after", "print(x)")
            cell("reset", "print(globals().get('x', 'absent'))", reset=True)
        child_run._ChildRun.close_resources(SimpleNamespace(child=b))
        observed["tracked_children"] = sum(k.proc is not parent for k in kernel._KERNELS.values())
        observed["live_children"] = max(after_first - 1, sum(p.poll() is None for p in children))
        cell("parent_after", "print(x)")
        return observed
    finally:
        kernel.shutdown_all_kernels()


if __name__ == "__main__":
    print(json.dumps(measure(), sort_keys=True))
