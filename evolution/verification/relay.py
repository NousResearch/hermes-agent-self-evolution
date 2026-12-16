"""Check the last JSON boundary of a text-only Chat Completions relay."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from ipaddress import ip_address
from urllib.parse import urlsplit


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class Packet:
    _provider: str
    _base_url: str = field(repr=False)
    _expected: str = field(repr=False)

    def body(self) -> dict:
        return json.loads(self._expected)

    def verify(self, body: dict, *, provider: str, base_url: str) -> None:
        if (provider, base_url) != (self._provider, self._base_url):
            raise ValueError("outbound destination changed")
        if _json(body) != self._expected:
            raise ValueError("outbound request differs from the destination plan")


def _plain(messages, disabled):
    # Ignore only envelope text-block decoration, never keys in tool arguments.
    plain = deepcopy(messages)
    for message in plain:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") != "text" or not isinstance(part.get("text"), str):
                    raise ValueError("expected text blocks")
                if not disabled:
                    part.pop("cache_control", None)
            if len(content) == 1 and set(content[0]) == {"type", "text"}:
                message["content"] = content[0]["text"]
    return _json(plain)


def prepare(request: dict, *, planner, provider: str, base_url: str, model: str,
            cache_disabled: bool, cache_ttl: str = "5m", user_prefixes: dict[int, str] | None = None) -> Packet:
    """Plan on a copy with Hermes' plan_cache_sections_for_destination."""
    url = urlsplit(base_url)
    host = (url.hostname or "").rstrip(".")
    try:
        local = ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost" or host.endswith(".localhost")
    if (local or url.scheme != "https" or not url.hostname or url.username is not None
            or url.query or url.fragment or not provider.strip() or not model.strip()
            or request.get("model") != model or type(cache_disabled) is not bool):
        raise ValueError("expected a pinned HTTPS destination and matching model")
    body = deepcopy(request)
    messages, tools = planner(body["messages"], body.get("tools"), provider=provider,
                              base_url=base_url, model=model, api_mode="chat_completions",
                              cache_disabled=cache_disabled, cache_ttl=cache_ttl)
    expected = deepcopy(request["messages"])
    for index, prefix in (user_prefixes or {}).items():
        if cache_disabled or type(index) is not int or not 0 <= index < len(expected):
            raise ValueError("expected an enabled user scaffold at a valid message index")
        message = expected[index]
        text = message.get("content")
        if (message.get("role") != "user" or not isinstance(text, str) or not isinstance(prefix, str)
                or not prefix or not text.startswith(prefix) or not text[len(prefix):].strip()):
            raise ValueError("expected a declared proper prefix of a user string")
        message["content"] = [{"type": "text", "text": prefix}, {"type": "text", "text": text[len(prefix):]}]
    if _plain(messages, cache_disabled) != _plain(expected, False):
        raise ValueError("cache planning changed message content or left disabled markers")
    if _json(tools) != _json(request.get("tools", [])) and not ("tools" not in request and tools is None):
        raise ValueError("cache planning changed tool definitions")
    body["messages"] = messages
    if "tools" in body:
        body["tools"] = tools
    return Packet(provider, base_url, _json(body))