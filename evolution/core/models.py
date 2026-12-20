"""Per-role DSPy model construction with explicit endpoints and bounded budgets.

Every LM the evolution pipeline uses is built here, by role:

    task        runs the skill (the program being optimized)
    judge       LLM-as-judge fitness (temperature 0, cache-stable)
    reflection  GEPA reflection / MIPROv2 proposals (temperature 1, large output)
    dataset     synthetic eval-set generation
    relevance   session-history relevance scoring

Design rules (salvaged from #15/#19/#41/#163/#165/#167/#197, see docs/models.md):

* Explicit endpoints override SDK environment defaults. No LiteLLM global
  is set; a custom ``api_base`` is passed to each LM it applies to. Plain HTTP
  is only accepted for loopback/private hosts; a public host needs HTTPS *and*
  an explicit ``allow_remote`` opt-in. URLs carrying credentials, queries or
  fragments are refused.
* Keys never appear in argv or reprs. The caller names an environment
  variable (``api_key_env``); its value is read at construction time. When a
  custom endpoint has no key variable, a fixed placeholder is sent so an
  ambient provider key (e.g. ``OPENAI_API_KEY``) is never leaked to it.
* Every request has a finite timeout and a bounded number of retries (DSPy's
  own retry loop, which does not retry auth/permission errors).
* A shared :class:`CallBudget` checks call count and elapsed time before each LM call across
  all roles. It is cooperative: once exhausted, every further call raises
  :class:`BudgetExhausted` before any I/O, so callers can stop, save their
  artifacts and report — no watchdog thread, no ``os._exit``.
* No OAuth/token copying and no subscription proxies: only OpenAI-compatible
  HTTP endpoints with an API key (or none) are supported.
"""

from __future__ import annotations

import hashlib
import inspect
import ipaddress
import math
import os
import threading
import time
from contextlib import contextmanager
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
    """Shared, thread-safe admission limits for logical LM calls.

    A cache hit counts once. Retries within a call do not consume extra
    units and are not interrupted when the wall-clock limit passes.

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
        self._usage: dict[str, dict[str, int]] = {}
        self.failures: dict[str, dict[str, int]] = {}
        self.exhausted_reason: Optional[str] = None
        self.refused = 0
        self.stop_on_identity_error = False
        self._identity_failed = False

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
            # Optimizers may catch an identity error and continue the same invalid run.
            if self._identity_failed:
                raise ModelIdentityError("Model identity check already failed for this run")
            if self.exhausted_reason is None:
                if self.max_seconds is not None and self.elapsed >= self.max_seconds:
                    self.exhausted_reason = f"wall clock {self.max_seconds:g}s"
                elif self.max_calls is not None and sum(self.calls.values()) >= self.max_calls:
                    self.exhausted_reason = f"{self.max_calls} LM calls"
            if self.exhausted_reason is not None:
                self.refused += 1
                raise BudgetExhausted(self.exhausted_reason, role)
            self.calls[role] = self.calls.get(role, 0) + 1

    def record_usage(self, role: str, entry: dict) -> None:
        # DSPy includes cache tokens in prompt_tokens. Preserve field coverage:
        # an omitted counter isn't a reported zero, even on the same endpoint.
        details = entry.get("prompt_tokens_details")
        if not isinstance(details, dict):
            details = {}
        counters = {
            "prompt_tokens": entry.get("prompt_tokens"),
            "completion_tokens": entry.get("completion_tokens"),
            "cache_read_tokens": details.get("cached_tokens"),
            "cache_write_tokens": details.get("cache_creation_tokens"),
        }
        with self._lock:
            totals = self._usage.setdefault(role, {})
            totals["entries"] = totals.get("entries", 0) + 1
            for field, value in counters.items():
                if type(value) is int and value >= 0:
                    totals[field] = totals.get(field, 0) + value
                    key = field + "_entries"
                    totals[key] = totals.get(key, 0) + 1

    def record_failure(self, role: str, exc: BaseException) -> None:
        with self._lock:
            if self.stop_on_identity_error and isinstance(exc, ModelIdentityError):
                self._identity_failed = True
            per_role = self.failures.setdefault(role, {})
            name = type(exc).__name__
            per_role[name] = per_role.get(name, 0) + 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "max_seconds": self.max_seconds,
                "calls": dict(self.calls),
                "observed_usage": {role: dict(v) for role, v in self._usage.items()},
                "total_calls": sum(self.calls.values()),
                "failures": {k: dict(v) for k, v in self.failures.items()},
                "refused_calls": self.refused,
                "elapsed_seconds": round(self.elapsed, 3),
                "exhausted": self.exhausted_reason is not None,
                "exhausted_reason": self.exhausted_reason,
            }


class ModelIdentityError(RuntimeError):
    """A pinned role did not return the required provider model ID."""


class IncompleteGeneration(RuntimeError):
    """The provider did not finish a text answer, even if its partial text parses."""


def _check_generation(result):
    # DSPy predictors return a normalized response; legacy string calls return lists.
    if isinstance(result, list):
        return result
    reason = getattr(result, "finish_reason", None)
    if reason == "length":
        raise IncompleteGeneration("Model response stopped at the length limit")
    if reason != "stop":
        raise IncompleteGeneration("Expected a completed text response")
    # DSPy can normalize absent or unknown Chat Completions reasons to stop.
    # Stream usage chunks and other provider formats need not carry a message.
    raw = getattr(result, "provider_data", None)
    choices = raw.get("choices") if isinstance(raw, dict) else None
    choice = choices[0] if isinstance(choices, (list, tuple)) and choices else None
    if isinstance(choice, dict) and "message" in choice and choice.get("finish_reason") != "stop":
        raise IncompleteGeneration("Chat completion did not report a normal stop")
    return result


_TRIAL_SCOPE = "evolution.trial"
# Only the roles whose outputs are re-sampled per trial; reflection, dataset and
# relevance stay shared so a new trial does not regenerate the eval set or proposals.
TRIAL_ROLES = ("task", "judge")
MAX_TRIAL_ID_LENGTH = 128


def validate_trial_id(trial_id: Optional[str]) -> Optional[str]:
    """``None`` (the default) or a short printable tag; refused before any I/O."""
    if trial_id is None:
        return None
    if not isinstance(trial_id, str) or not trial_id.strip() or trial_id != trial_id.strip() \
            or len(trial_id) > MAX_TRIAL_ID_LENGTH or not trial_id.isprintable():
        raise ModelConfigError(
            f"trial id must be 1-{MAX_TRIAL_ID_LENGTH} printable characters without surrounding whitespace")
    return trial_id


def _caller_rollout(rollout_id):
    """The caller's own rollout ID inside a key this module composed (for DSPy's warning)."""
    if isinstance(rollout_id, tuple) and len(rollout_id) == 3 and rollout_id[0] == _TRIAL_SCOPE:
        return rollout_id[2]
    return rollout_id


_ENDPOINT_SCOPE = "evolution.endpoint"


class TrackedChainOfThought(dspy.ChainOfThought):
    """Track final prediction errors against the same LM that DSPy dispatches."""

    def forward(self, **kwargs):
        lm = kwargs.get("lm", self.predict.lm) or dspy.settings.lm
        try:
            return super().forward(**kwargs)
        except dspy.AdapterParseError as exc:
            if not isinstance(lm, BudgetedLM):
                raise
            lm.budget.record_failure(lm.role, exc)
            # Optimizers log caught exceptions, including the raw model response.
            raise dspy.AdapterParseError(exc.adapter_name, exc.signature, "[omitted]") from None


class BudgetedLM(dspy.LM):
    """A ``dspy.LM`` that charges a shared :class:`CallBudget` per call."""

    def __init__(self, model: str, *, role: str, budget: CallBudget, trial_id: Optional[str] = None,
                 expected_served_model: Optional[str] = None, **kwargs):
        super().__init__(model, **kwargs)
        self.role = role
        self.expected_served_model = expected_served_model
        self.budget = budget
        # Cache-key-only trial tag (never sent). Kept off ``self.kwargs`` so a caller's
        # per-call or ``copy(rollout_id=...)`` ID is composed with it, not replaced by it.
        self.trial_id = validate_trial_id(trial_id)

    def copy(self, **kwargs):
        if "trial_id" in kwargs:
            validate_trial_id(kwargs["trial_id"])
        return super().copy(**kwargs)

    def _trial_rollout(self, rollout_id):
        if self.trial_id is None:
            return rollout_id
        if rollout_id is None:
            rollout_id = self.kwargs.get("rollout_id")
        return (_TRIAL_SCOPE, self.trial_id, rollout_id)

    def _scoped(self, rollout_id, options):
        # DSPy drops api_base/base_url from response-cache keys, so two endpoints serving
        # the same model id share replies. rollout_id is cache-key-only (never sent): scope
        # it by a digest of the endpoint this call will use (constructor, copy() or per call).
        rollout_id = self._trial_rollout(rollout_id)
        merged = {**self.kwargs, **options}
        endpoint = (merged.get("api_base") or None, merged.get("base_url") or None)
        if endpoint == (None, None):
            if not isinstance(self.engine, str):
                return rollout_id
            # Use DSPy's offline resolver for the actual provider, including bare
            # model names. An unrelated provider's environment must not affect hits.
            from dspy.clients.backend_selection import select_backend

            clients = select_backend(self, options).clients
            ambient = clients.get("api_base") or clients.get("base_url")
            if not ambient:
                return rollout_id
            endpoint = ("ambient", ambient)
        if rollout_id is None:
            rollout_id = self.kwargs.get("rollout_id")
        digest = hashlib.sha256(repr(endpoint).encode()).hexdigest()
        return (_ENDPOINT_SCOPE, digest, rollout_id)

    def _warn_zero_temp_rollout(self, temperature, rollout_id):
        # Warn only when the caller's own rollout_id would make DSPy warn.
        if isinstance(rollout_id, tuple) and len(rollout_id) == 3 and rollout_id[0] == _ENDPOINT_SCOPE:
            rollout_id = rollout_id[2]
        super()._warn_zero_temp_rollout(temperature, _caller_rollout(rollout_id))

    def _checked(self, result):
        _check_generation(result)
        if self.expected_served_model is not None:
            # DSPy may fill result.model from the request when the server omits it.
            raw = getattr(result, "provider_data", None)
            if not isinstance(raw, dict) or raw.get("model") != self.expected_served_model:
                raise ModelIdentityError(f"Missing or unexpected {self.role} model ID")
        return result

    @contextmanager
    def _meter(self):
        # Start inside each worker: DSPy copies outer usage trackers. A nested
        # tracker still rolls its entries into the caller's tracker on exit.
        self.budget.charge(self.role)
        with dspy.track_usage() as tracker:
            try:
                yield
            except BaseException as exc:
                self.budget.record_failure(self.role, exc)
                raise
            finally:
                for entries in tracker.usage_data.values():
                    for entry in entries:
                        self.budget.record_usage(self.role, entry)

    def __call__(self, *args, rollout_id=None, **kwargs):
        with self._meter():
            return self._checked(super().__call__(*args, rollout_id=self._scoped(rollout_id, kwargs), **kwargs))

    async def acall(self, *args, rollout_id=None, **kwargs):
        with self._meter():
            return self._checked(await super().acall(*args, rollout_id=self._scoped(rollout_id, kwargs), **kwargs))

    def __repr__(self) -> str:
        return f"BudgetedLM(role={self.role!r}, model={self.model!r})"


# ── Roles and factory ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class RoleSpec:
    model: str
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    endpoint: Optional[Endpoint] = None  # overrides the factory default
    expected_served_model: Optional[str] = None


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
    trial_id: Optional[str] = None  # opt-in cache-key tag for TRIAL_ROLES
    _built: dict[str, BudgetedLM] = field(default_factory=dict, init=False, repr=False)
    _built_config: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.trial_id = validate_trial_id(self.trial_id)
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
            pin = spec.expected_served_model
            if pin is not None and (not isinstance(pin, str) or not pin.strip() or pin != pin.strip()):
                raise ModelConfigError(f"{role} served model ID must be nonempty without surrounding whitespace")
            if spec.max_tokens is not None and spec.max_tokens < 1:
                raise ModelConfigError(f"{role} max_tokens must be positive")
            if self._endpoint_for(spec) is not None and "/" not in spec.model:
                # lm15 routes by provider prefix; a bare id would pick a hosted default.
                raise ModelConfigError(
                    f"{role} model {spec.model!r} needs a provider prefix with a custom endpoint, e.g. openai/{spec.model}"
                )

    def _endpoint_for(self, spec: RoleSpec) -> Optional[Endpoint]:
        return spec.endpoint or self.endpoint

    def _checked_role(self, role: str) -> RoleSpec:
        if role not in self.roles:
            raise ModelConfigError(f"no model configured for role {role!r}")
        spec = self.roles[role]
        cached = self._built.get(role)
        if cached is not None and (
            cached.model != spec.model or self._built_config.get(role) != (
                replace(spec, expected_served_model=cached.expected_served_model), self._endpoint_for(spec)
            )
        ):
            raise ModelConfigError(f"{role} configuration changed after construction; use with_role or a new factory")
        return spec

    def kwargs_for(self, role: str) -> dict[str, Any]:
        """Constructor kwargs for ``role`` (contains the resolved key: do not log)."""
        spec = self._checked_role(role)
        kwargs: dict[str, Any] = {
            "timeout": float(self.timeout),
            "num_retries": self.num_retries,
            "cache": self.cache,
        }
        if spec.temperature is not None:
            kwargs["temperature"] = spec.temperature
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
        spec = self._checked_role(role)
        trial_id = self.trial_id if role in TRIAL_ROLES else None
        # Keep the shared budget, but do not reuse an LM with stale cache settings.
        current = self._built.get(role)
        if current is not None and current.expected_served_model != spec.expected_served_model:
            self.__post_init__()  # Revalidate the changed pin before rebuilding the role.
        if (current is None or current.trial_id != trial_id or current.cache != self.cache
                or current.expected_served_model != self.roles[role].expected_served_model):
            kwargs = self.kwargs_for(role)  # validates the role first
            self._built[role] = BudgetedLM(self.roles[role].model, role=role, budget=self.budget,
                                           expected_served_model=self.roles[role].expected_served_model,
                                           trial_id=trial_id, **kwargs)
            self._built_config[role] = (spec, self._endpoint_for(spec))
        return self._built[role]

    def _route(self, role: str) -> dict:
        """Configuration at report time, not a receipt for a dispatched request."""
        spec = self.roles[role]
        endpoint = self._endpoint_for(spec)
        if endpoint is not None:
            return {"source": "explicit", "local": endpoint.is_local}
        # DSPy resolves bare names as well as provider-qualified ones. Do not
        # duplicate its prefix rules or store the ambient URL in the metrics.
        unknown = {"source": "unknown"}
        try:
            from dspy.clients.backend_selection import select_backend

            lm = self._built.get(role)
            if lm is None:
                lm = dspy.LM(spec.model, **self.kwargs_for(role))
            selected = select_backend(lm)
            if not selected.native or selected.resolution is None or selected.resolution.declared:
                return unknown
            provider = selected.resolution.provider
            base = selected.clients.get("base_url")
            if not base:
                # Cloud adapters can resolve a host later (e.g. AZURE_OPENAI_ENDPOINT).
                # Only infer a default for the verified native OpenAI path.
                if provider not in ("openai", "openai-chat"):
                    return unknown
                return {"source": "provider-default", "provider": provider}
            url = urlsplit(base)
            if url.scheme not in ("http", "https") or not url.hostname:
                return unknown
            return {"source": "environment", "provider": provider, "local": _is_local_host(url.hostname)}
        except Exception:
            # This optional DSPy internal can change. Never fail run reporting
            # or copy an exception containing endpoint details into the record.
            return unknown

    def describe(self) -> dict:
        """Metrics-safe settings: models, endpoints and limits, never keys."""
        out = {}
        for role, spec in self.roles.items():
            endpoint = self._endpoint_for(spec)
            out[role] = {
                "model": spec.model,
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
                "endpoint": endpoint.describe() if endpoint else None,
                "route": self._route(role),
            }
            if spec.expected_served_model is not None:
                out[role]["expected_served_model"] = spec.expected_served_model
        return {"roles": out, "timeout_seconds": self.timeout, "num_retries": self.num_retries,
                "response_cache_enabled": self.cache,
                "trial_id": self.trial_id, "trial_roles": list(TRIAL_ROLES) if self.trial_id is not None else []}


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
    cache: bool = True,
    max_calls: Optional[int] = None,
    max_seconds: Optional[float] = None,
    reflection_max_tokens: int = 32_000,
    environ: Optional[dict] = None,
    trial_id: Optional[str] = None,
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
    return ModelFactory(roles=roles, endpoint=endpoint, timeout=timeout, num_retries=num_retries, cache=cache,
                        budget=CallBudget(max_calls=max_calls, max_seconds=max_seconds), environ=environ,
                        trial_id=trial_id)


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
                        environ=factory.environ, trial_id=factory.trial_id)
