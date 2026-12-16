"""DSPy language-model factory with Hermes OpenAI-Codex OAuth support."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import dspy

from evolution.core.hermes_codex import (
    build_codex_auxiliary_client,
    codex_model_id,
    is_openai_codex_model,
)


# DSPy 3.5 removed ``forward()``-based LMs in favour of engine objects that take
# an ``lm15.Request``. Earlier versions have no engines, so both are supported.
_DSPY_HAS_ENGINES = hasattr(dspy, "lm15")

DEFAULT_REQUEST_TIMEOUT_S = 90.0


def request_timeout() -> float:
    """Per-request timeout in seconds, overridable with LITELLM_REQUEST_TIMEOUT.

    Without one, a provider or gateway that silently drops the connection hangs
    the whole optimization loop. A malformed value raises rather than quietly
    disabling the timeout.
    """
    return float(os.environ.get("LITELLM_REQUEST_TIMEOUT", DEFAULT_REQUEST_TIMEOUT_S))


class _CodexTransport:
    """Sends chat-completions-shaped requests through Hermes' Codex OAuth client."""

    def __init__(self, num_retries: int, refresh_if_expiring: bool):
        self.num_retries = num_retries
        self.refresh_if_expiring = refresh_if_expiring

    def send(self, request: dict[str, Any]) -> Any:
        for attempt in range(self.num_retries):
            client = None
            try:
                client = build_codex_auxiliary_client(
                    request["model"], refresh_if_expiring=self.refresh_if_expiring
                )
                response = client.chat.completions.create(**request)
                if not getattr(response, "model", None):
                    response.model = request["model"]
                return response
            except Exception:
                if attempt >= self.num_retries - 1:
                    raise
                time.sleep(min(2**attempt, 8))
            finally:
                close = getattr(client, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
        raise RuntimeError("CodexOAuthLM failed without returning a response")


class _CodexEngine:
    """DSPy >= 3.5 engine over the Codex transport.

    Hermes' adapter raises its own SDK errors, which DSPy does not recognise as
    retryable, so the transport keeps its retry loop here.
    """

    def __init__(self, transport: _CodexTransport, timeout: float | None):
        self.transport = transport
        self.timeout = timeout

    def complete(self, request: Any) -> Any:
        from dspy.clients.lm15_boundary import request_kwargs

        payload = request_kwargs(request, "chat")
        payload["model"] = codex_model_id(request.model)
        if self.timeout is not None:
            payload["timeout"] = self.timeout
        response = self.transport.send(payload)
        choice = response.choices[0]
        body = {
            "model": response.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": choice.message.content or ""},
                    "finish_reason": getattr(choice, "finish_reason", None) or "stop",
                }
            ],
        }
        usage = _usage_mapping(getattr(response, "usage", None))
        if usage:
            body["usage"] = usage
        return dspy.lm15.response_from_openai_chat(body, model=request.model)


class _AsyncCodexEngine:
    def __init__(self, engine: _CodexEngine):
        self.engine = engine

    async def complete(self, request: Any) -> Any:
        return await asyncio.to_thread(self.engine.complete, request)


def _usage_mapping(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {k: v for k in keys if (v := getattr(usage, k, None)) is not None}


class CodexOAuthLM(dspy.BaseLM):
    """DSPy LM backed by Hermes' OpenAI-Codex OAuth transport.

    Model strings use the self-evolution prefix ``openai-codex/<model-id>``.
    Calls are routed through Hermes' ``CodexAuxiliaryClient`` so DSPy can keep
    using a chat-completions-shaped client while Hermes handles OAuth and the
    Codex Responses API adapter.
    """

    def __init__(
        self,
        model: str,
        model_type: str = "chat",
        temperature: float | None = None,
        max_tokens: int | None = None,
        cache: bool = True,
        callbacks: list[Any] | None = None,
        num_retries: int = 3,
        **kwargs: Any,
    ):
        if model_type != "chat":
            raise ValueError("CodexOAuthLM only supports chat-style DSPy calls")
        self._codex_model = codex_model_id(model)
        self.callbacks = callbacks or []
        self.num_retries = max(1, int(num_retries or 1))
        self._refresh_if_expiring = bool(kwargs.pop("refresh_if_expiring", True))
        # Match useful attributes dspy.LM exposes and some optimizers inspect.
        self.provider = None
        self.finetuning_model = None
        self.launch_kwargs: dict[str, Any] = {}
        self.train_kwargs: dict[str, Any] = {}
        if _DSPY_HAS_ENGINES:
            # Engines own their connection settings; DSPy refuses them on the LM.
            engine = _CodexEngine(self._transport(), kwargs.pop("timeout", None))
            kwargs.update(
                engine=engine,
                async_engine=_AsyncCodexEngine(engine),
                callbacks=self.callbacks,
                num_retries=self.num_retries,
            )
        super().__init__(
            model=model,
            model_type="chat",
            temperature=0.0 if temperature is None else temperature,
            max_tokens=1000 if max_tokens is None else max_tokens,
            cache=cache,
            **kwargs,
        )

    def _transport(self) -> _CodexTransport:
        return _CodexTransport(self.num_retries, self._refresh_if_expiring)

    def copy(self, **kwargs: Any):
        new_instance = super().copy(**kwargs)
        new_instance._codex_model = codex_model_id(new_instance.model)
        new_instance.callbacks = list(getattr(self, "callbacks", []))
        new_instance.num_retries = max(1, int(getattr(new_instance, "num_retries", self.num_retries) or 1))
        if _DSPY_HAS_ENGINES and "num_retries" in kwargs:
            engine = _CodexEngine(new_instance._transport(), self.engine.timeout)
            new_instance._engine_spec = engine
            new_instance._async_engine_spec = _AsyncCodexEngine(engine)
        return new_instance

    def _request_kwargs(self, prompt: str | None, messages: list[dict[str, Any]] | None, **kwargs: Any) -> dict[str, Any]:
        request_messages = messages or [{"role": "user", "content": prompt or ""}]
        merged = {**self.kwargs, **kwargs}
        merged.pop("cache", None)
        # DSPy uses rollout_id only for LiteLLM cache behavior; the Codex
        # adapter does not accept or need it.
        if merged.get("rollout_id") is None:
            merged.pop("rollout_id", None)
        merged = {key: value for key, value in merged.items() if value is not None}
        merged.update({"model": self._codex_model, "messages": request_messages})
        return merged

    @staticmethod
    def _ensure_usage_mapping(response: Any) -> Any:
        """DSPy history code calls ``dict(response.usage)``; make that safe."""
        usage = getattr(response, "usage", None)
        try:
            dict(usage)
        except Exception:
            response.usage = _usage_mapping(usage)
        return response

    def forward(self, prompt: str | None = None, messages: list[dict[str, Any]] | None = None, **kwargs: Any):
        request = self._request_kwargs(prompt, messages, **kwargs)
        return self._ensure_usage_mapping(self._transport().send(request))

    async def aforward(self, prompt: str | None = None, messages: list[dict[str, Any]] | None = None, **kwargs: Any):
        return await asyncio.to_thread(self.forward, prompt=prompt, messages=messages, **kwargs)


def make_dspy_lm(model: str, **kwargs: Any):
    """Return a DSPy LM, routing ``openai-codex/*`` via Hermes Codex OAuth."""
    if is_openai_codex_model(model):
        # Codex credentials come from Hermes' OAuth store, so an OpenAI-style
        # api_base/api_key pair is meaningless here. Drop them instead of
        # forwarding them into the Codex request payload.
        kwargs.pop("api_base", None)
        kwargs.pop("api_key", None)
        return CodexOAuthLM(model, **kwargs)
    kwargs.setdefault("timeout", request_timeout())
    return dspy.LM(model, **kwargs)
