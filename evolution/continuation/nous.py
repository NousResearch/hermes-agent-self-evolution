"""Explicit, metered Nous route for the public continuation fixtures."""
import hashlib
import http.client
import re
import json
import math
import os
import threading
import time

from evolution.verification.economics import summarize
from .envs import parse_action
from .runner import load_record, validate_num_predict

PROTOCOL = "action-v1"


def _link(receipt, position, action):
    return _receipt_hash([
        PROTOCOL, position, receipt["request_sha256"], receipt["output_sha256"],
        receipt["finish"], action, receipt["strict_action"],
    ])


def _capture(answer, finish, request_hash, position):
    tokens = parse_action(answer) if finish == ["stop"] else None
    if finish == ["length"] or not answer.strip():
        action = "<incomplete:length>" if finish == ["length"] else "<incomplete:empty>"
    else:
        action = " ".join(tokens) if tokens else "<unparsed:redacted>"
    strict = finish == ["stop"] and bool(re.fullmatch(
        r"ACTION: [A-Za-z0-9_-]{1,24}(?: [A-Za-z0-9_-]{1,24}){0,3}", answer))
    fields = dict(output_sha256=hashlib.sha256(answer.encode()).hexdigest(), strict_action=strict)
    fields["action_link"] = _link(dict(fields, request_sha256=request_hash, finish=finish), position, action)
    return fields


MODELS = ("anthropic/claude-opus-5.5", "openai/gpt-6.3-astra")
# Exact Portal IDs approved for the one-request lesson smoke only
# (evolution.skills.lesson_smoke). Continuation and routing keep MODELS.
LESSON_SMOKE_MODELS = ("qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash-1214",
                       "openai/gpt-6.3-astra", "anthropic/claude-opus-5.5")
_SCOPES = (MODELS, LESSON_SMOKE_MODELS)


def _receipt_hash(receipt):
    return hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()


def request_body(model, limit, messages):
    """Exact serialized request; callers may digest it before dispatch."""
    return json.dumps(dict(model=model, messages=messages, max_tokens=limit,
                           reasoning_effort="medium", stream=True, stream_options={"include_usage": True}))


def _stream_event(data):
    """Discard ambiguous keys but let the caller persist independent usage before failing."""
    duplicate = False

    def unique_fields(pairs):
        nonlocal duplicate
        fields, seen = {}, set()
        for key, value in pairs:
            if key in seen:
                duplicate = True
                fields.pop(key, None)
            else:
                seen.add(key)
                fields[key] = value
        return fields

    event = json.loads(data, object_pairs_hook=unique_fields)
    if not isinstance(event, dict):
        raise ValueError("expected a Nous stream object")
    return event, duplicate


def _smoke_authorization(model, limit, authorize):
    """The smoke scope dispatches only one pinned public fixture body whose worst case fits the cap."""
    from evolution.skills import lesson_smoke  # lazy: lesson_smoke imports this module

    if not isinstance(authorize, dict) or set(authorize) != {"request_sha256", "max_usd"}:
        raise ValueError("the lesson smoke scope needs authorize=dict(request_sha256=..., max_usd=...)")
    for probe in lesson_smoke.PROBES.values():
        body = request_body(model, limit, lesson_smoke.messages(probe))
        if hashlib.sha256(body.encode()).hexdigest() == authorize["request_sha256"]:
            error = lesson_smoke.cap_error(authorize["max_usd"], lesson_smoke.worst_case_usd(model, body, limit))
            if error:
                raise ValueError("lesson smoke scope: " + error)
            return authorize["request_sha256"]
    raise ValueError("the lesson smoke scope only sends a pinned public lesson probe")


class _SmokeStream:
    """Terminal discipline for the lesson smoke scope only; the continuation parser is unchanged.

    States: ``open`` -> ``finished`` (exactly one choice carried a finish_reason) -> ``done`` ([DONE]).
    Every chunk with a nonempty ``choices`` list must hold exactly one index-0 choice object, and no
    choice may follow the finish; usage-only trailers (no or empty ``choices``) stay legal after it.
    Any violation raises, so the receipt is flushed billing-only (``stream_failed``).
    """

    def __init__(self):
        self.state = "open"

    def choices(self, event):
        if self.state == "done":
            raise ValueError("Nous stream continued after [DONE]; check billing before retrying")
        choices = event.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError("invalid Nous choices")
        if not choices:
            return []  # usage-only (or empty) chunk: legal before and after the finish
        if self.state == "finished":
            raise ValueError("Nous stream sent a choice after its finish; check billing before retrying")
        if len(choices) != 1:
            raise ValueError("expected exactly one choice per Nous smoke chunk")
        (choice,) = choices
        if (not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0
                or not isinstance(choice.get("delta", {}), dict)):
            raise ValueError("expected one index-0 Nous choice")
        if choice.get("finish_reason"):
            self.state = "finished"
        return choices

    def done(self):
        if self.state != "finished":
            raise ValueError("Nous stream reached [DONE] without a finish; check billing before retrying")
        self.state = "done"

    def end(self):
        if self.state != "done":
            raise ValueError("Nous stream ended without [DONE]; check billing before retrying")


class Nous:
    def __init__(self, model, limit, receipts, scope=MODELS, authorize=None):
        validate_num_predict(limit)
        # Only the two named scopes exist; a caller cannot pass its own list.
        if not any(scope is s for s in _SCOPES) or model not in scope:
            raise ValueError("choose a supported Nous model")
        # The continuation scope is unchanged. The smoke scope is enforced here, not only at its CLI:
        # one request, for the authorized public fixture body, under a cap covering its worst case,
        # and a reply must end with [DONE].
        if scope is LESSON_SMOKE_MODELS:
            self._authorized, self._remaining = _smoke_authorization(model, limit, authorize), 1
        elif authorize is not None:
            raise ValueError("authorize applies only to the lesson smoke scope")
        else:
            self._authorized = self._remaining = None
        self.require_done = scope is LESSON_SMOKE_MODELS
        self._claim_lock = threading.Lock()
        self.key = os.environ.get("NOUS_API_KEY", "").strip()
        if not self.key:
            raise ValueError("set NOUS_API_KEY for --provider nous")
        self.name, self.num_predict, self.receipts = model, limit, receipts

    def body(self, messages):
        return request_body(self.name, self.num_predict, messages)

    def _claim(self, request_hash):
        """Atomically spend the smoke scope's single allowance before any transport exists.

        The digest check and the spend happen under one lock, so concurrent calls on one authorized
        client cannot both pass; an unrelated body is refused without consuming the allowance.
        """
        with self._claim_lock:
            if request_hash != self._authorized:
                raise ValueError("request body differs from the authorized lesson smoke; nothing sent")
            if self._remaining != 1:
                raise RuntimeError("the lesson smoke scope authorizes exactly one request")
            self._remaining = 0  # spent before dispatch, so a failed attempt cannot be retried

    def __call__(self, messages):
        body = self.body(messages)
        if self._remaining is not None:
            self._claim(hashlib.sha256(body.encode()).hexdigest())
        start = time.monotonic()
        conn = http.client.HTTPSConnection("inference-api.nousresearch.com", timeout=140)
        try:
            conn.request("POST", "/v1/chat/completions", body, {
                "Content-Type": "application/json", "User-Agent": "hermes-agent-self-evolution/continuation",
                "Authorization": "Bearer " + self.key})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Nous returned HTTP {response.status}")
            return self._read(response, start, hashlib.sha256(body.encode()).hexdigest())
        finally:
            conn.close()

    def _read(self, response, start, request_hash):
        models, text, finishes = set(), [], []
        usage = {}
        costs = []
        partial = event_error = done = False
        complete = False
        stream = _SmokeStream() if getattr(self, "require_done", False) else None
        try:
            for line in response:
                if line.startswith(b"event:") and line[6:].strip() == b"error":
                    event_error = True
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if stream is not None:
                        stream.done()
                    done = True
                    break
                event, duplicate = _stream_event(data)
                if event.get("usage") is not None:
                    if not isinstance(event["usage"], dict):
                        raise ValueError("invalid Nous usage")
                    # Only a single snapshot can authorize scoring. Keep the last
                    # reported billing fields even if a later update omits them.
                    fields = ("prompt_tokens", "completion_tokens", "cost", "prompt_tokens_details")
                    snapshot = {k: event["usage"][k] for k in fields if event["usage"].get(k) is not None}
                    if "cost" in snapshot and snapshot["cost"] not in costs:
                        costs.append(snapshot["cost"])
                    partial = not usage.keys() <= snapshot.keys()
                    previous = usage.get("prompt_tokens_details", {})
                    details = snapshot.pop("prompt_tokens_details", {})
                    usage.update(snapshot)
                    if not isinstance(details, dict):
                        raise ValueError("invalid Nous cache details")
                    reported = {k: v for k, v in details.items() if v is not None}
                    if previous or reported:
                        partial |= not previous.keys() <= reported.keys()
                        usage["prompt_tokens_details"] = previous | reported
                if duplicate:
                    raise ValueError("duplicate Nous stream field; check billing before retrying")
                if event_error or event.get("error") is not None:
                    raise ValueError("Nous stream reported an error")
                if event.get("model"):
                    if not isinstance(event["model"], str):
                        raise ValueError("invalid Nous model")
                    models.add(event["model"])
                for choice in (event.get("choices", []) if stream is None else stream.choices(event)):
                    if choice.get("index") != 0:
                        raise ValueError("expected one completion")
                    content = choice.get("delta", {}).get("content")
                    if content is not None:
                        if not isinstance(content, str):
                            raise TypeError("invalid Nous content")
                        text.append(content)
                    if choice.get("finish_reason"):
                        finishes.append(choice["finish_reason"])
            if event_error:
                raise ValueError("Nous stream reported an error")
            if stream is not None:
                stream.end()
            if len(costs) > 1:
                raise ValueError("conflicting Nous charges; reconcile billing before retrying")
            if partial:
                raise ValueError("partial Nous usage update; check billing before retrying")
            answer = "".join(text)
            output_digest = None
            evidence = None
            if hasattr(self, "action_position") and finishes in (["stop"], ["length"]):
                evidence = _capture(answer, finishes, request_hash, self.action_position)
                self.action_position += 1
            elif finishes == ["stop"] and getattr(self, "bind_output", False):
                output_digest = hashlib.sha256(answer.encode()).hexdigest()
            complete = True
        finally:
            # A later parse or transport failure must not erase already reported spend.
            if usage:
                receipt = dict(provider="nous", models=sorted(models), prompt=usage.get("prompt_tokens"),
                               output=usage.get("completion_tokens"), cost=usage.get("cost"),
                               cache=usage.get("prompt_tokens_details") or {}, finish=finishes,
                               num_predict=self.num_predict, request_sha256=request_hash)
                if len(costs) > 1:
                    receipt.update(cost=None, reported_costs=costs)
                if not complete:
                    receipt["stream_failed"] = True
                elif evidence is not None:
                    receipt.update(evidence)
                elif output_digest is not None:
                    receipt["output_sha256"] = output_digest
                with self.receipts.open("a") as f:
                    print(json.dumps(receipt), file=f)
        if not usage:
            raise ValueError("missing Nous usage; check billing before retrying")
        summarize(self.name, {"action": [receipt]}, set())
        if finishes not in (["stop"], ["length"]):
            raise ValueError("unsupported Nous finish status")
        incomplete = "length" if finishes == ["length"] else (None if answer.strip() else "empty")
        return dict(text="" if incomplete else answer, incomplete=incomplete, receipt_sha256=_receipt_hash(receipt),
                    prompt_tokens=receipt["prompt"], output_tokens=receipt["output"],
                    seconds=round(time.monotonic() - start, 3))


def verify_meter(rows, path):
    receipts = [load_record(line) for line in path.read_text().splitlines()]
    if any(r.get("stream_failed") for r in receipts):
        raise ValueError("failed stream: retain usage for billing, not episode scoring")
    if len(receipts) != sum(row["calls"] for row in rows):
        raise ValueError("incomplete or extra Nous receipts")
    bound = any("request_sha256" in r for r in receipts) or any("receipt_sha256" in row for row in rows)
    witnessed = any("action_link" in r or "strict_action" in r for r in receipts)
    if witnessed and not bound:
        raise ValueError("action protocol disagrees with receipts")
    offset = 0
    for row in rows:
        group = receipts[offset:offset + row["calls"]]
        offset += row["calls"]
        if bound:
            if any(not isinstance(r.get("request_sha256"), str) or not re.fullmatch("[0-9a-f]{64}", r["request_sha256"])
                   for r in group):
                raise ValueError("missing or malformed continuation request hash")
            if row.get("receipt_sha256") != [_receipt_hash(r) for r in group]:
                raise ValueError("ordered receipts differ from episode")
        totals = summarize(row["model"], {"episode": group}, set())
        if (totals["prompt"] != row["prompt_tokens"] or totals["output"] != row["output_tokens"]
                or row["prompt_tokens_reported_calls"] != row["calls"]):
            raise ValueError("episode usage differs from receipts")
        if len(group) != len(row["actions"]):
            raise ValueError("action count differs from receipts")
        for i, (receipt, action) in enumerate(zip(group, row["actions"]), offset - len(group)):
            if witnessed:
                if (type(receipt.get("strict_action")) is not bool
                        or not isinstance(receipt.get("output_sha256"), str)
                        or not re.fullmatch("[0-9a-f]{64}", receipt["output_sha256"])
                        or receipt.get("action_link") != _link(receipt, i, action)):
                    raise ValueError("action witness mismatch")
            validate_num_predict(receipt["num_predict"])
            expected = "length" if action == "<incomplete:length>" else "stop"
            if (receipt["provider"] != "nous" or receipt["num_predict"] != row["num_predict"]
                    or receipt["finish"] != [expected]):
                raise ValueError("receipt route, limit or finish differs from episode")
            cache = receipt["cache"]
            writes = cache.get("cache_write_tokens", 0)
            if type(writes) is not int or writes < 0 or writes + cache.get("cached_tokens", 0) > receipt["prompt"]:
                raise ValueError("invalid cache writes")
    return {"format_pass_calls": sum(r["strict_action"] for r in receipts) if witnessed else None,
            "cost": math.fsum(r["cost"] for r in receipts), "requests": len(receipts), "bound": bound}
