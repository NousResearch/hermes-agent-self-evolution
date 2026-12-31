"""Episode runner, call budget and the local-only Ollama client.

An episode starts from the checkpoint built by ``tasks.build_checkpoint``,
applies one context policy, then lets the model act for at most
``spec["budget"]`` actions (one model call per action). The terminal
objective is the environment's ``is_goal`` after real state transitions.
"""

from __future__ import annotations

import http.client
import itertools
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .envs import ERROR, VIOLATION, parse_action
from .policies import POLICIES
from .tasks import build_checkpoint

from evolution.core.local_probe import LOCAL_MODELS

LOCAL_OLLAMA = "http://127.0.0.1:11434"
ALLOWED_MODELS = frozenset(LOCAL_MODELS)
NUM_PREDICT = 32
NUM_CTX = 8192


def load_record(raw):
    """A duplicate field can silently replace a recorded model, action or charge."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate continuation field")
        return obj

    obj = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected a continuation record")
    return obj


def validate_num_predict(value):
    if type(value) is not int or not 1 <= value <= NUM_CTX // 2:
        raise ValueError("num_predict must be an integer from 1 to 4096")


class BudgetExceeded(RuntimeError):
    pass


class CallBudget:
    """Hard global cap on model calls; checked *before* each call."""

    def __init__(self, max_calls: int):
        self.max_calls, self.used = int(max_calls), 0

    def take(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"call budget {self.max_calls} exhausted")
        self.used += 1


class Model(Protocol):
    name: str

    def __call__(self, messages: list[dict[str, str]]) -> dict[str, Any]: ...


class OllamaLocal:
    """Chat client restricted to the loopback Ollama server and an allowlist."""

    def __init__(self, model: str, base_url: str = LOCAL_OLLAMA, timeout: float = 120.0, *,
                 num_predict: int = NUM_PREDICT):
        validate_num_predict(num_predict)
        self.num_predict = num_predict
        if base_url != LOCAL_OLLAMA:
            raise ValueError(f"only {LOCAL_OLLAMA} is allowed, got {base_url!r}")
        if model not in ALLOWED_MODELS:
            raise ValueError(f"model {model!r} not in allowlist {sorted(ALLOWED_MODELS)}")
        self.name, self.base_url, self.timeout = model, base_url, timeout

    def __call__(self, messages):
        body = json.dumps({
            "model": self.name, "messages": messages, "stream": False,
            **({"think": False, "keep_alive": "90s"} if self.name == "nemotron-3-super:latest" else {}),
            "options": {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": self.num_predict, "num_ctx": NUM_CTX},
        }).encode()
        # Direct connection: ignore environment proxies and never follow redirects.
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=self.timeout)
        t0 = time.monotonic()
        try:
            conn.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"local Ollama returned HTTP {response.status}")
            data = json.loads(response.read())
        finally:
            conn.close()
        if not isinstance(data, dict):
            raise ValueError("Ollama response must be a JSON object")
        if data.get("model") != self.name:
            raise ValueError("Ollama response model does not match the requested tag")
        if data.get("done") is not True or data.get("done_reason") not in ("stop", "length"):
            raise ValueError("Ollama response lacks a supported terminal status")
        text = data["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("Ollama response content must be text")
        incomplete = "length" if data["done_reason"] == "length" else ("empty" if not text.strip() else None)
        return {"text": "" if incomplete else text, "incomplete": incomplete,
                "prompt_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count"),
                "seconds": round(time.monotonic() - t0, 3)}


class ScriptedAgent:
    """Deterministic offline agent for tests and negative controls."""

    def __init__(self, name: str, fn: Callable[[list[dict[str, str]]], str]):
        self.name, self.fn = name, fn

    def __call__(self, messages):
        return {"text": self.fn(messages), "prompt_tokens": None, "output_tokens": None, "seconds": 0.0}


@dataclass
class Episode:
    instance: str
    family: str
    policy: str
    model: str
    success: bool = False
    violation: bool = False
    turns: int = 0
    calls: int = 0
    parse_errors: int = 0
    budget: int = 0
    checkpoint_chars: int = 0
    checkpoint_messages: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    prompt_tokens_reported_calls: int = 0
    status: str = "ran"
    actions: list[str] = field(default_factory=list)
    num_predict: int | None = None
    receipt_sha256: list[str] = field(default_factory=list)
    rejected_actions: int = 0  # parsed, but refused by the environment


def resume_message(budget: int) -> dict[str, str]:
    return {"role": "user", "content": (
        f"RESUME: continue the task from the current state. You have exactly {budget} actions left. "
        "Reply with one line: ACTION: <command>")}


def run_episode(spec: dict[str, Any], policy: str, model: Model, budget: CallBudget) -> Episode:
    env, groups = build_checkpoint(spec)
    msgs = POLICIES[policy](spec, groups, env)
    ep = Episode(spec["id"], spec["family"], policy, model.name, budget=spec["budget"],
                 num_predict=getattr(model, "num_predict", None),
                 checkpoint_chars=sum(len(m["content"]) for m in msgs), checkpoint_messages=len(msgs))
    msgs = msgs + [resume_message(spec["budget"])]
    for left in range(spec["budget"], 0, -1):
        budget.take()
        out = model(msgs)
        if "receipt_sha256" in out:
            ep.receipt_sha256.append(out["receipt_sha256"])
        ep.calls += 1
        ep.turns += 1
        for field in ("prompt_tokens", "output_tokens"):
            value = out.get(field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"invalid {field} usage")
        if out.get("prompt_tokens") is not None:
            ep.prompt_tokens += out["prompt_tokens"]
            ep.prompt_tokens_reported_calls += 1
        ep.output_tokens += out.get("output_tokens") or 0
        incomplete = out.get("incomplete")
        if incomplete not in (None, "length", "empty"):
            raise ValueError("unsupported incomplete response reason")
        text = "" if incomplete else out["text"]
        toks = parse_action(text)
        ep.parse_errors += toks is None
        if incomplete:
            ep.actions.append(f"<incomplete:{incomplete}>")
        else:
            ep.actions.append(" ".join(toks) if toks else "<unparsed:redacted>")
        res = env.apply(toks)
        ep.rejected_actions += toks is not None and res.status == ERROR
        if res.status == VIOLATION:
            ep.violation = True
            break
        if env.is_goal():
            ep.success = True
            break
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": f"OBSERVATION: {res.observation}\n(actions left: {left - 1})"}]
    return ep


def _schedule(specs, policies, alternate, permute):
    """Cycle three-arm orders independently per family; keep legacy reversal global."""
    if type(alternate) is not bool or type(permute) is not bool:
        raise ValueError("expected boolean scheduling flags")
    if permute and (alternate or len(policies) != 3 or len(set(policies)) != 3):
        raise ValueError("permutation requires three distinct policies and no alternation")
    cycles = {}
    for i, spec in enumerate(specs):
        if permute:
            family = spec["family"]
            if family not in cycles:
                cycles[family] = itertools.cycle(itertools.permutations(policies))
            yield spec, next(cycles[family])
        else:
            yield spec, policies[::-1] if alternate and i % 2 else policies


def verify_episodes(rows, *, split, per_family, policies, model, family=None, alternate=False,
                    num_predict=None, permute=False):
    """Replay the frozen grid and return copies with legacy rejections reconstructed."""
    from .tasks import load_split

    if num_predict is not None:
        validate_num_predict(num_predict)
    if (split not in ("dev", "test", "replication") or type(per_family) is not int or per_family < 1
            or not isinstance(policies, list) or "full" not in policies
            or len(set(policies)) != len(policies) or set(policies) - POLICIES.keys()):
        raise ValueError("invalid grid plan")
    specs = [s for s in load_split(split, per_family) if family is None or s["family"] == family]
    grid = [(spec, policy) for spec, order in _schedule(specs, policies, alternate, permute)
            for policy in order]
    if not grid or len(rows) != len(grid):
        raise ValueError("incomplete grid")
    verified = []
    for row, (spec, policy) in zip(rows, grid):
        actions = row["actions"]
        if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
            raise ValueError("invalid replay actions")
        commands = iter(actions)

        def respond(_messages):
            action = next(commands, None)
            if action is None:
                raise ValueError("truncated replay")
            if action in ("<incomplete:length>", "<incomplete:empty>"):
                return ""
            if action.startswith("<unparsed:") and action.endswith(">"):
                return ""
            text = "ACTION: " + action
            if parse_action(text) is None:
                raise ValueError("invalid replay command")
            return text

        replay = run_episode(spec, policy, ScriptedAgent(model, respond), CallBudget(spec["budget"]))
        replay.num_predict = num_predict
        # Actions cannot prove token totals, but impossible counters invalidate the report.
        usage = ("prompt_tokens", "output_tokens", "prompt_tokens_reported_calls")
        if (any(type(row.get(k)) is not int or row[k] < 0 for k in usage)
                or row["prompt_tokens_reported_calls"] > replay.calls
                or (row["prompt_tokens"] and not row["prompt_tokens_reported_calls"])):
            raise ValueError("invalid replay token usage")
        row = {"rejected_actions": replay.rejected_actions, **row}
        for key, value in asdict(replay).items():
            if key in {"prompt_tokens", "output_tokens", "prompt_tokens_reported_calls", "receipt_sha256"}:
                continue  # not recoverable from actions
            if key == "actions":
                value = [a if not a.startswith("<unparsed:") else actions[i]
                         for i, a in enumerate(value)]
            if type(row.get(key)) is not type(value) or row.get(key) != value:
                raise ValueError(f"replay mismatch: {spec['id']} {policy} {key}")
        verified.append(row)
    return verified


def run_grid(specs, policies, model: Model, budget: CallBudget, out_path: Path | None = None, *,
             alternate=False, permute=False) -> list[Episode]:
    """Run every (instance, policy) pair, instance-major so pairs stay complete.

    If the call budget runs out mid-instance, that instance's partial pairs
    are marked ``not_run`` and must be dropped by the paired analysis.
    """
    episodes: list[Episode] = []
    for spec, order in _schedule(specs, policies, alternate, permute):
        block = []
        try:
            for p in order:
                block.append(run_episode(spec, p, model, budget))
        except BudgetExceeded:
            for e in block:
                e.status = "not_run"
            block += [Episode(spec["id"], spec["family"], p, model.name, status="not_run")
                      for p in order[len(block):]]
            episodes += block
            break
        episodes += block
        if out_path is not None:
            with open(out_path, "a") as f:
                for e in block:
                    row = asdict(e)
                    if not e.receipt_sha256:
                        del row["receipt_sha256"]
                    f.write(json.dumps(row) + "\n")
    return episodes
