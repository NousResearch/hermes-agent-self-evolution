"""Offline Chat Completions canary for a disposable Hermes repair worker."""

import json
import secrets
from collections.abc import Callable

Exchange = Callable[[str, str, Callable[[dict], bytes]], dict]


def preflight(model: str, exchange: Exchange) -> None:
    """Require one real read_file round trip before starting a separate paid run.

    exchange(path, marker, respond) stages the file, passes the first request
    to respond, serves its SSE bytes and returns the next outbound request.
    It owns isolation, the deadline and worker cleanup. Never forward either
    request to a provider. This checks dispatch, not the worker's integrity.
    """
    path = f"probe_{secrets.token_hex(8)}.txt"
    marker = secrets.token_hex(24)
    call_id = "call_" + secrets.token_hex(12)
    arguments = {"path": path, "limit": 1}
    sent = False

    def respond(first: dict) -> bytes:
        nonlocal sent
        if sent or first.get("model") != model or first.get("stream") is not True:
            raise ValueError("expected one streaming request for the selected model")
        if not any(t.get("function", {}).get("name") == "read_file" for t in first.get("tools", [])):
            raise ValueError("read_file not offered")
        if marker in json.dumps(first):
            raise ValueError("marker visible before dispatch")
        call = {"index": 0, "id": call_id, "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps(arguments)}}
        delta = {"role": "assistant", "content": None, "tool_calls": [call]}
        frames = []
        for payload, finish in [(delta, None), ({}, "tool_calls")]:
            chunk = {"id": "chatcmpl-probe", "object": "chat.completion.chunk", "created": 1,
                     "model": model, "choices": [{"index": 0, "delta": payload, "finish_reason": finish}]}
            frames.append("data: " + json.dumps(chunk))
        sent = True
        return ("\n\n".join([*frames, "data: [DONE]", ""])).encode()

    second = exchange(path, marker, respond)
    if not sent or not isinstance(second, dict) or second.get("model") != model:
        raise ValueError("missing follow-up request for the selected model")
    try:
        assistant, result = second["messages"][-2:]
        call, = assistant["tool_calls"]
        function = call["function"]
        valid = (assistant["role"] == "assistant" and call["id"] == call_id
                 and function["name"] == "read_file" and json.loads(function["arguments"]) == arguments
                 and result["role"] == "tool" and result["tool_call_id"] == call_id
                 and isinstance(result["content"], str) and marker in result["content"])
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("read_file did not return the workspace marker to the agent")
