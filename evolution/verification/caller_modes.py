"""Observe bound argument modes of one synchronous Python target per panel."""
import inspect
import sys
from contextlib import contextmanager


def _shape(value):
    if value is None:
        return "none"
    if type(value) is bool:
        return "true" if value else "false"
    for cls in (list, tuple, dict, set, frozenset, str, bytes):
        if type(value) is cls:
            return cls.__name__ + (":present" if value else ":empty")
    return "other"


@contextmanager
def observe(target):
    """Yield a set of argument shapes. Observe this thread by code identity."""
    if sys.getprofile() is not None:
        raise RuntimeError("cannot replace an active profiler")
    code = target.__code__
    if code.co_flags & (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR):
        raise ValueError("expected a synchronous non-generator function")
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & inspect.CO_VARARGS) + bool(code.co_flags & inspect.CO_VARKEYWORDS)
    names = code.co_varnames[:count]
    seen = set()

    def record(frame, event, arg):
        if event == "call" and frame.f_code is code:
            bound = frame.f_locals
            signature = ",".join(_shape(bound[name]) for name in names)
            seen.add("call:" + signature)

    sys.setprofile(record)
    try:
        yield seen
    finally:
        sys.setprofile(None)


def panel(cases):
    """Produce the profile and event columns for trace-audit, including misses."""
    profiles = {}
    events = []
    for seen in cases:
        key = tuple(sorted(seen)) or ("not-called",)
        events.append(profiles.setdefault(key, len(profiles)))
    return {"profiles": [list(p) for p in profiles], "events": events}
