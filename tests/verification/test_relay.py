from copy import deepcopy

import pytest

from evolution.verification.relay import prepare


ROUTE = dict(provider="nous", base_url="https://inference-api.nousresearch.com/v1",
             model="anthropic/claude-opus-5.5")


def test_relay_plans_for_upstream_and_checks_the_final_packet():
    original = {"model": ROUTE["model"], "messages": [{"role": "user", "content": "hello"}],
                "tools": [], "stream": True, "reasoning_effort": "medium"}
    before = deepcopy(original)

    def plan(messages, tools, **route):
        assert route == dict(ROUTE, cache_disabled=False, api_mode="chat_completions", cache_ttl="5m")
        messages[0]["content"] = [{"type": "text", "text": messages[0]["content"],
                                   "cache_control": {"type": "ephemeral"}}]
        return messages, tools

    packet = prepare(original, planner=plan, cache_disabled=False, **ROUTE)
    assert original == before
    with pytest.raises(ValueError):
        prepare(original, planner=plan, cache_disabled=False, **dict(ROUTE, base_url="https://127.0.0.1:8080/v1"))

    def verify(body):
        packet.verify(body, provider=ROUTE["provider"], base_url=ROUTE["base_url"])

    assert verify(packet.body()) is None
    with pytest.raises(ValueError):
        packet.verify(packet.body(), provider="custom", base_url="http://localhost:1234/v1")
    with pytest.raises(ValueError):
        verify(original)
    with pytest.raises(ValueError):
        verify(dict(packet.body(), stream=1))
    moved = packet.body()
    moved["messages"][0]["cache_control"] = moved["messages"][0]["content"][0].pop("cache_control")
    with pytest.raises(ValueError):
        verify(moved)

def test_only_declared_user_split_is_accepted():
    body = {"model": ROUTE["model"], "messages": [{"role": "user", "content": "α\nreview"}]}

    def split(messages, tools, **route):
        messages[0]["content"] = [{"type": "text", "text": "α\n", "cache_control": {"type": "ephemeral"}},
                                  {"type": "text", "text": "review"}]
        return messages, tools

    packet = prepare(body, planner=split, cache_disabled=False, user_prefixes={0: "α\n"}, **ROUTE)
    assert packet.body()["messages"][0]["content"][1]["text"] == "review"
    for prefixes in ({}, {0: "α"}, {1: "α\n"}):
        with pytest.raises(ValueError):
            prepare(body, planner=split, cache_disabled=False, user_prefixes=prefixes, **ROUTE)
    with pytest.raises(ValueError):
        prepare(body, planner=split, cache_disabled=True, user_prefixes={0: "α\n"}, **ROUTE)


def test_preparation_rejects_drift_without_requiring_cache_support():
    body = {"model": ROUTE["model"], "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}]}

    def identity(messages, tools, **route):
        return messages, tools

    assert prepare(body, planner=identity, cache_disabled=False, **ROUTE).body() == body
    for route in [dict(ROUTE, model="other"), dict(ROUTE, base_url="http://localhost:9999/v1"),
                  dict(ROUTE, provider="")]:
        with pytest.raises(ValueError):
            prepare(body, planner=identity, cache_disabled=False, **route)

    def change(messages, tools, **route):
        messages[0]["content"] = "replacement"
        return messages, tools

    with pytest.raises(ValueError):
        prepare(body, planner=change, cache_disabled=False, **ROUTE)