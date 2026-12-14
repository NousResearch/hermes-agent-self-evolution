"""Per-role DSPy model construction with explicit endpoints and bounded budgets.

Every LM the evolution pipeline uses is built here, by role:

    task        runs the skill (the program being optimized)
    judge       LLM-as-judge fitness (temperature 0, cache-stable)
    reflection  GEPA reflection / MIPROv2 proposals (temperature 1, large output)
    dataset     synthetic eval-set generation
    relevance   session-history relevance scoring

Design rules (salvaged from #15/#19/#41/#163/#165/#167/#197, see docs/models.md):

* Endpoints are explicit. Nothing reads ``OPENAI_BASE_URL`` or sets a LiteLLM
  global; a custom ``api_base`` is passed to each LM it applies to. Plain HTTP
  is only accepted for loopback/private hosts; a public host needs HTTPS *and*
  an explicit ``allow_remote`` opt-in. URLs carrying credentials, queries or
  fragments are refused.
* Keys never appear in argv or reprs. The caller names an environment
  variable (``api_key_env``); its value is read at construction time. When a
  custom endpoint has no key variable, a fixed placeholder is sent so an
  ambient provider key (e.g. ``OPENAI_API_KEY``) is never leaked to it.
* Every request has a finite timeout and a bounded number of retries (DSPy's
  own retry loop, which does not retry auth/permission errors).
* A shared :class:`CallBudget` caps total LM calls and wall-clock time across
  all roles. It is cooperative: once exhausted, every further call raises
  :class:`BudgetExhausted` before any I/O, so callers can stop, save their
  artifacts and report — no watchdog thread, no ``os._exit``.
* No OAuth/token copying and no subscription proxies: only OpenAI-compatible
  HTTP endpoints with an API key (or none) are supported.
"""

from __future__ import annotations

import inspect
import ipaddress
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import dspy

ROLES = ("task", "judge", "reflection", "dataset", "relevance")

# Sent to custom endpoints that need no key, so DSPy/lm15 never falls back to
# an ambient provider key for a host the user did not intend to authenticate to.
LOCAL_PLACEHOLDER_KEY = "sk-local-no-key"

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_NUM_RETRIES = 2
MAX_NUM_RETRIES = 8
MAX_TIMEOUT_SECONDS = 1800.0


class ModelConfigError(ValueError):
    """Invalid model/endpoint/budget configuration (user-facing)."""


class BudgetExhausted(RuntimeError):
    """The run's LM call or wall-clock budget is spent; no request was sent."""

    def __init__(self, reason: str, role: str):
        super().__init__(f"LM budget exhausted ({reason}) before a {role} call")
        self.reason = reason
        self.role = role


# ── Endpoint ────────────────────────────────────────────────────────────────


def _is_local_host(host: str) -> bool:
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


@dataclass(frozen=True)
class Endpoint:
    """An OpenAI-compatible chat-completions endpoint.

    ``api_key_env`` is the *name* of an environment variable, never the key.
    """

    api_base: str
    api_key_env: Optional[str] = None
    allow_remote: bool = False

    def __post_init__(self):
        parts = urlsplit(self.api_base)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ModelConfigError(f"api_base must be an http(s) URL, got {self.api_base!r}")
        if parts.username or parts.password:
            raise ModelConfigError("api_base must not embed credentials; use --api-key-env")
        if parts.query or parts.fragment:
            raise ModelConfigError("api_base must not carry a query string or fragment")
        local = _is_local_host(parts.hostname)
        if not local:
            if not self.allow_remote:
                raise ModelConfigError(
                    f"{parts.hostname} is not a loopback/private host; pass --allow-remote-endpoint to use it"
                )
            if parts.scheme != "https":
                raise ModelConfigError("remote endpoints must use https")
        if self.api_key_env is not None and not self.api_key_env.replace("_", "").isalnum():
            raise ModelConfigError("api_key_env must be an environment variable name")

    @property
    def is_local(self) -> bool:
        return _is_local_host(urlsplit(self.api_base).hostname or "")

    def resolve_key(self, environ=None) -> str:
        environ = os.environ if environ is None else environ
        if not self.api_key_env:
            return LOCAL_PLACEHOLDER_KEY
        value = environ.get(self.api_key_env)
        if not value:
            raise ModelConfigError(f"environment variable {self.api_key_env} is unset or empty")
        return value

    def describe(self) -> dict:
        """Metrics-safe description (no key material)."""
        return {"api_base": self.api_base, "api_key_env": self.api_key_env, "local": self.is_local}


# ── Budget ──────────────────────────────────────────────────────────────────


class CallBudget:
    """Shared, thread-safe cap on LM calls and wall-clock time.

    ``max_calls``/``max_seconds`` of ``None`` mean unbounded on that axis.
    Copies of an LM (DSPy deep-copies LMs and programs) share one budget.
    """

    def __init__(self, max_calls: Optional[int] = None, max_seconds: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic):
        if max_calls is not None and (isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1):
            raise ModelConfigError("max LM calls must be a positive integer")
        if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
            raise ModelConfigError("max wall seconds must be a positive finite number")
        self.max_calls = max_calls
        self.max_seconds = max_seconds
        self._clock = clock
        self._start = clock()
        self._lock = threading.Lock()
        self.calls: dict[str, int] = {}
        self.failures: dict[str, dict[str, int]] = {}
        self.exhausted_reason: Optional[str] = None
        self.refused = 0

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __reduce__(self):  # refuse silent duplication through pickling
        raise TypeError("CallBudget is process-local and cannot be pickled")

    @property
    def elapsed(self) -> float:
        return self._clock() - self._start

    @property
    def exhausted(self) -> bool:
        return self.exhausted_reason is not None

    def charge(self, role: str) -> None:
        with self._lock:
            if self.exhausted_reason is None:
                if self.max_seconds is not None and self.elapsed >= self.max_seconds:
                    self.exhausted_reason = f"wall clock {self.max_seconds:g}s"
                elif self.max_calls is not None and sum(self.calls.values()) >= self.max_calls:
                    self.exhausted_reason = f"{self.max_calls} LM calls"
            if self.exhausted_reason is not None:
                self.refused += 1
                raise BudgetExhausted(self.exhausted_reason, role)
            self.calls[role] = self.calls.get(role, 0) + 1

    def record_failure(self, role: str, exc: BaseException) -> None:
        with self._lock:
            per_role = self.failures.setdefault(role, {})
            name = type(exc).__name__
            per_role[name] = per_role.get(name, 0) + 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "max_seconds": self.max_seconds,
                "calls": dict(self.calls),
                "total_calls": sum(self.calls.values()),
                "failures": {k: dict(v) for k, v in self.failures.items()},
                "refused_calls": self.refused,
                "elapsed_seconds": round(self.elapsed, 3),
                "exhausted": self.exhausted_reason is not None,
                "exhausted_reason": self.exhausted_reason,
            }


# ── Sampling-parameter compatibility ───────────────────────────────────────

# OpenAI reasoning families (o-series and every gpt-N with N >= 5, dotted or
# suffixed: gpt-5.4-mini, gpt-6.3-astra, gpt-7...) accept only the default
# temperature. DSPy's own check covers only gpt-5 and lets temperature=0 through,
# so the provider rejects every call. "-chat" variants keep sampling controls.
_FIXED_TEMPERATURE_RE = re.compile(r"^(?:o\d+(?:-[a-z0-9.-]+)?|gpt-(?:[5-9]|\d{2,})(?:\.\d+)*(?:-(?!chat\b)[a-z0-9.-]+)?)$")


def fixed_temperature_model(model: str) -> bool:
    """True when ``model`` rejects any temperature other than the provider default."""
    family = model.rsplit("/", 1)[-1].lower()
    return _FIXED_TEMPERATURE_RE.match(family) is not None


def effective_temperature(model: str, temperature: Optional[float]) -> Optional[float]:
    """The temperature to actually send: ``None`` (provider default) for fixed-temperature models."""
    return None if temperature is None or fixed_temperature_model(model) else temperature


def lm_kwargs(model: str, temperature: Optional[float] = None, **kwargs) -> dict[str, Any]:
    """``dspy.LM`` kwargs with ``temperature`` dropped where the model would reject it."""
    temperature = effective_temperature(model, temperature)
    if temperature is not None:
        kwargs["temperature"] = temperature
    return kwargs


def _rejects_temperature(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "temperature" in text and ("unsupported" in text or "not supported" in text
                                      or "only the default" in text)


class BudgetedLM(dspy.LM):
    """A ``dspy.LM`` that charges a shared :class:`CallBudget` per call.

    If a provider rejects the temperature setting (a model the static check does
    not know yet), the setting is dropped for this LM and the call retried once.
    """

    def __init__(self, model: str, *, role: str, budget: CallBudget, **kwargs):
        super().__init__(model, **kwargs)
        self.role = role
        self.budget = budget
        self.dropped_temperature = False

    def _drop_temperature(self, exc: BaseException) -> bool:
        if self.dropped_temperature or self.kwargs.get("temperature") is None or not _rejects_temperature(exc):
            return False
        self.kwargs.pop("temperature", None)
        self.dropped_temperature = True
        return True

    def __call__(self, *args, **kwargs):
        self.budget.charge(self.role)
        try:
            return super().__call__(*args, **kwargs)
        except BaseException as exc:
            if not self._drop_temperature(exc):
                self.budget.record_failure(self.role, exc)
                raise
        return self.__call__(*args, **kwargs)

    async def acall(self, *args, **kwargs):
        self.budget.charge(self.role)
        try:
            return await super().acall(*args, **kwargs)
        except BaseException as exc:
            if not self._drop_temperature(exc):
                self.budget.record_failure(self.role, exc)
                raise
        return await self.acall(*args, **kwargs)

    def __repr__(self) -> str:
        return f"BudgetedLM(role={self.role!r}, model={self.model!r})"


# ── Roles and factory ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class RoleSpec:
    model: str
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    endpoint: Optional[Endpoint] = None  # overrides the factory default


@dataclass
class ModelFactory:
    """Builds (and memoizes) one LM per role from explicit settings."""

    roles: dict[str, RoleSpec]
    endpoint: Optional[Endpoint] = None
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    num_retries: int = DEFAULT_NUM_RETRIES
    budget: CallBudget = field(default_factory=CallBudget)
    cache: bool = True
    environ: Optional[dict] = field(default=None, repr=False)
    _built: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        unknown = set(self.roles) - set(ROLES)
        if unknown:
            raise ModelConfigError(f"unknown model role(s): {', '.join(sorted(unknown))}")
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) \
                or not math.isfinite(self.timeout) or not 0 < self.timeout <= MAX_TIMEOUT_SECONDS:
            raise ModelConfigError(f"request timeout must be in (0, {MAX_TIMEOUT_SECONDS:g}] seconds")
        if isinstance(self.num_retries, bool) or not isinstance(self.num_retries, int) \
                or not 0 <= self.num_retries <= MAX_NUM_RETRIES:
            raise ModelConfigError(f"retries must be an integer in [0, {MAX_NUM_RETRIES}]")
        for role, spec in self.roles.items():
            if not spec.model or not isinstance(spec.model, str):
                raise ModelConfigError(f"{role} model must be a non-empty string")
            if spec.max_tokens is not None and spec.max_tokens < 1:
                raise ModelConfigError(f"{role} max_tokens must be positive")
            if self._endpoint_for(spec) is not None and "/" not in spec.model:
                # lm15 routes by provider prefix; a bare id would pick a hosted default.
                raise ModelConfigError(
                    f"{role} model {spec.model!r} needs a provider prefix with a custom endpoint, e.g. openai/{spec.model}"
                )

    def _endpoint_for(self, spec: RoleSpec) -> Optional[Endpoint]:
        return spec.endpoint or self.endpoint

    def kwargs_for(self, role: str) -> dict[str, Any]:
        """Constructor kwargs for ``role`` (contains the resolved key: do not log)."""
        if role not in self.roles:
            raise ModelConfigError(f"no model configured for role {role!r}")
        spec = self.roles[role]
        kwargs: dict[str, Any] = {
            "timeout": float(self.timeout),
            "num_retries": self.num_retries,
            "cache": self.cache,
        }
        temperature = effective_temperature(spec.model, spec.temperature)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if spec.max_tokens is not None:
            kwargs["max_tokens"] = spec.max_tokens
        endpoint = self._endpoint_for(spec)
        if endpoint is not None:
            kwargs["api_base"] = endpoint.api_base
            kwargs["api_key"] = endpoint.resolve_key(self.environ)
            # OpenAI-compatible servers (vLLM, Ollama, llama.cpp, LM Studio)
            # speak chat completions; DSPy's "auto" would pick /responses.
            kwargs["model_type"] = "chat"
        return kwargs

    def lm(self, role: str) -> BudgetedLM:
        if role not in self._built:
            kwargs = self.kwargs_for(role)  # validates the role first
            self._built[role] = BudgetedLM(self.roles[role].model, role=role, budget=self.budget, **kwargs)
        return self._built[role]

    def describe(self) -> dict:
        """Metrics-safe settings: models, endpoints and limits, never keys."""
        out = {}
        for role, spec in self.roles.items():
            endpoint = self._endpoint_for(spec)
            out[role] = {
                "model": spec.model,
                "temperature": effective_temperature(spec.model, spec.temperature),
                "max_tokens": spec.max_tokens,
                "endpoint": endpoint.describe() if endpoint else None,
            }
        return {"roles": out, "timeout_seconds": self.timeout, "num_retries": self.num_retries}


def evolution_factory(
    *,
    optimizer_model: str,
    eval_model: str,
    judge_model: Optional[str] = None,
    dataset_model: Optional[str] = None,
    endpoint: Optional[Endpoint] = None,
    reflection_endpoint: Optional[Endpoint] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    num_retries: int = DEFAULT_NUM_RETRIES,
    max_calls: Optional[int] = None,
    max_seconds: Optional[float] = None,
    reflection_max_tokens: int = 32_000,
    environ: Optional[dict] = None,
) -> ModelFactory:
    """The standard role layout used by ``evolve_skill``.

    The judge defaults to the eval model at temperature 0 and the reflection
    model keeps a large output budget (reasoning models otherwise return empty
    proposals). ``reflection_endpoint`` lets reflection use a different server.
    """
    judge = judge_model or eval_model
    roles = {
        "task": RoleSpec(eval_model),
        "judge": RoleSpec(judge, temperature=0.0),
        "reflection": RoleSpec(optimizer_model, temperature=1.0, max_tokens=reflection_max_tokens,
                               endpoint=reflection_endpoint),
        "dataset": RoleSpec(dataset_model or judge),
        "relevance": RoleSpec(eval_model, temperature=0.0),
    }
    return ModelFactory(roles=roles, endpoint=endpoint, timeout=timeout, num_retries=num_retries,
                        budget=CallBudget(max_calls=max_calls, max_seconds=max_seconds), environ=environ)


def accepts_lm(target: Callable, name: str = "lm") -> bool:
    """Hook probe: does ``target`` (a class or callable) take an ``lm`` keyword?

    Consumers that build their own LM internally (the synthetic dataset builder
    and the session relevance filter today) can adopt the factory by accepting
    ``lm=`` — callers use this to pass ``factory.lm(role)`` only when supported.
    """
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def with_role(factory: ModelFactory, role: str, **overrides) -> ModelFactory:
    """A copy of ``factory`` with one role's spec changed (shares the budget)."""
    roles = dict(factory.roles)
    roles[role] = replace(roles[role], **overrides)
    return ModelFactory(roles=roles, endpoint=factory.endpoint, timeout=factory.timeout,
                        num_retries=factory.num_retries, budget=factory.budget, cache=factory.cache,
                        environ=factory.environ)
