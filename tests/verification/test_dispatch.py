import json

import pytest

from evolution.verification import dispatch


def test_dispatch_requires_the_new_read_result():
    def exchange(path, content, respond):
        first = {"model": "example", "stream": True, "messages": [{"role": "user", "content": "probe"}],
                 "tools": [{"type": "function", "function": {"name": "read_file"}}]}
        stream = respond(first)
        call = json.loads(stream.splitlines()[0][6:])["choices"][0]["delta"]["tool_calls"][0]
        assert json.loads(call["function"]["arguments"])["path"] == path
        assert content.encode() not in stream and stream.endswith(b"data: [DONE]\n\n")
        return {**first, "messages": [*first["messages"], {"role": "assistant", "tool_calls": [call]},
                                      {"role": "tool", "tool_call_id": call["id"], "content": content}]}

    assert dispatch.preflight("example", exchange) is None
    with pytest.raises(ValueError):
        dispatch.preflight("example", lambda *_: {"model": "example"})

    def retry(*args):
        packet = exchange(*args)
        packet["messages"].pop()
        return packet

    with pytest.raises(ValueError):
        dispatch.preflight("example", retry)
    for field, value in [("content", "read failed"), ("tool_call_id", "stale"), ("role", "user")]:
        def broken(*args):
            packet = exchange(*args)
            packet["messages"][-1][field] = value
            return packet

        with pytest.raises(ValueError):
            dispatch.preflight("example", broken)
