"""Explicit, metered Nous route for the public continuation fixtures."""
import hashlib
import http.client
import re
import json
import math
import os
import sys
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


class _Fields(dict):
    """One JSON object without its repeated keys, which are named in ``duplicate``."""
    duplicate = frozenset()


def _stream_event(data):
    """Discard ambiguous keys but let the caller persist independent usage before failing.

    Returns the event and whether any object in it, at any depth, repeated a key. Each object also
    names its own repeated keys, so a caller can tell ``usage.cost`` from an unrelated ``cost``.
    """
    duplicate = False

    def unique_fields(pairs):
        nonlocal duplicate
        fields, seen = _Fields(), set()
        for key, value in pairs:
            if key in seen:
                duplicate = True
                fields.duplicate |= {key}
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


# Closed grammars for the lesson smoke. Anything else in these fields is refused without being
# stored or quoted, because a malformed field can carry reply text into the receipt.
SMOKE_FINISHES = ("stop", "length")
SMOKE_CACHE_KEYS = ("cached_tokens", "cache_write_tokens")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}")
# Once the reply is over (a finish or a violation) only billing can still arrive. These bound the
# wait for [DONE]; a 4096-token reply needs about 8k lines.
_BILLING_LINES, _BILLING_SECONDS = 16384, 60
# Only a blank line and the end of the HTTP body should follow [DONE].
_TAIL_BYTES = 65536


def is_model_id(value):
    return isinstance(value, str) and _MODEL_ID.fullmatch(value) is not None


def is_count(value):
    return type(value) is int and value >= 0


def is_charge(value):
    # Bounded by the largest float so a huge JSON integer cannot overflow later cost arithmetic.
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


class _FramingLines:
    """A chunked body's file that remembers the last size or trailer line ``http.client`` read.

    ``http.client`` accepts EOF in place of the blank line that ends a chunked body, and a size line
    cut to "0", so its own end-of-body state cannot prove the body arrived whole.
    """

    def __init__(self, fp):
        self._fp, self.last = fp, None

    def readline(self, *args):
        self.last = self._fp.readline(*args)
        return self.last

    def __getattr__(self, name):
        return getattr(self._fp, name)


def _framing_error(response, framing):
    """Read a declared-length or chunked body to its end; None if it arrived whole.

    The bytes are discarded uninterpreted. A body with neither header ends at EOF, so a cut there
    is undetectable; it is left unread and still relies on [DONE] alone.
    """
    encodings = response.headers.get_all("Transfer-Encoding", [])
    lengths = [value.strip(" \t") for value in response.headers.get_all("Content-Length", [])]
    if not encodings and not lengths:
        return None
    if encodings:
        if lengths or len(encodings) != 1 or not response.chunked:
            return "Nous response has unusable body framing"
    elif len(set(lengths)) != 1 or not re.fullmatch("[0-9]+", lengths[0]):
        return "Nous response has unusable body framing"
    size, deadline = 0, time.monotonic() + _BILLING_SECONDS
    try:
        while True:
            # The final read may block on the zero chunk or trailers and return no data.
            data = response.read1(_TAIL_BYTES)
            size += len(data)
            if size > _TAIL_BYTES or time.monotonic() > deadline:
                return "Nous response kept going after [DONE]"
            if not data:
                break
    except (OSError, http.client.HTTPException):
        return "Nous response body was cut short"
    whole = (response.chunk_left is None and framing.last in (b"\r\n", b"\n")) if encodings else response.length == 0
    return None if whole else "Nous response body was cut short"


class _SmokeStream:
    """Strict reader for the lesson smoke scope only; the continuation parser is unchanged.

    ``data: [DONE]`` is the terminal sentinel of the OpenAI-style SSE stream (SSE itself has none).
    It ends the reply: nothing after it is interpreted, so no later event is accepted, refused or
    billed here. A server that sends a charge after [DONE] can only be reconciled at the Portal.
    The rest of the HTTP body is only read to prove that its declared framing arrived whole.

    Before [DONE], every nonempty ``choices`` list holds exactly one index-0 choice, whose
    ``finish_reason`` is absent, null, "stop" or "length"; no choice may follow the finish, while
    usage-only trailers may. The first violation is kept and raised by ``read``, but usage is still
    collected up to [DONE], EOF or the billing bounds, so a trailing or contradictory charge is
    recorded. ``None`` in ``costs`` means a charge was reported in an unusable form. A key repeated
    anywhere in an event is a violation, but it makes the charge unusable only when it is the root
    ``usage`` or ``usage.cost`` itself; a repeated ``metadata.cost`` says nothing about the charge.
    """

    def __init__(self, models, text, finishes, usage, costs):
        self.models, self.text, self.finishes, self.usage, self.costs = models, text, finishes, usage, costs
        self.violation = None
        self.partial = False

    def _refuse(self, message):
        if self.violation is None:
            self.violation = ValueError(message + "; check billing before retrying")

    def read(self, response):
        """Fill the shared evidence; return whether the last usage update was partial, or raise."""
        lines, deadline, done = 0, None, False
        framed = isinstance(response, http.client.HTTPResponse)  # line fixtures have no HTTP framing
        if framed and response.chunked:
            response.fp = _FramingLines(response.fp)
        framing = response.fp if framed else None  # http.client drops its own reference at the end
        try:
            for line in response:
                if line.startswith(b"event:") and line[6:].strip() == b"error":
                    self._refuse("Nous stream reported an error")
                elif line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    self._event(data)
                if self.finishes or self.violation is not None:
                    lines += 1
                    deadline = deadline or time.monotonic() + _BILLING_SECONDS
                    if lines > _BILLING_LINES or time.monotonic() > deadline:
                        self._refuse("Nous stream kept going without [DONE]")
                        break
        except Exception as exc:
            if self.violation is None:
                raise
            raise self.violation from exc  # the transport also failed while collecting billing
        if done and not self.finishes:
            self._refuse("Nous stream reached [DONE] without a finish")
        elif not done:
            self._refuse("Nous stream ended without [DONE]")
        if framed and self.violation is None and (error := _framing_error(response, framing)):
            self._refuse(error)
        if self.violation is not None:
            raise self.violation
        return self.partial

    def _event(self, data):
        try:
            event, duplicate = _stream_event(data)
        except (ValueError, RecursionError):
            return self._refuse("malformed Nous stream event")
        reported = event.get("usage")
        if "usage" in event.duplicate or (isinstance(reported, _Fields) and "cost" in reported.duplicate):
            self._charge(None)  # contradictory within one event: never pick one
        self._usage(reported)
        if duplicate:
            self._refuse("duplicate Nous stream field")
        if event.get("error") is not None:
            self._refuse("Nous stream reported an error")
        if self.violation is None:
            self._reply(event)

    def _charge(self, cost):
        if cost not in self.costs:
            self.costs.append(cost)

    def _usage(self, reported):
        if reported is None:
            return
        if not isinstance(reported, dict):
            self._charge(None)
            return self._refuse("invalid Nous usage")
        seen = set()
        for key in ("prompt_tokens", "completion_tokens", "cost"):
            value = reported.get(key)
            if value is None:
                continue
            seen.add(key)
            if not (is_charge if key == "cost" else is_count)(value):
                self._refuse("invalid Nous " + key)
                if key == "cost":
                    self._charge(None)
                continue
            self.usage[key] = value
            if key == "cost":
                self._charge(value)
        details = reported.get("prompt_tokens_details")
        if details is not None and not isinstance(details, dict):
            self._refuse("invalid Nous cache details")
            details = None
        # Other detail keys (audio and so on) are not metered here and are not stored.
        cache = {k: details[k] for k in SMOKE_CACHE_KEYS if details and details.get(k) is not None}
        previous = self.usage.get("prompt_tokens_details", {})
        self.partial = (not self.usage.keys() - {"prompt_tokens_details"} <= seen
                        or not previous.keys() <= cache.keys())
        if not all(map(is_count, cache.values())):
            self._refuse("invalid Nous cache details")
        valid = {k: v for k, v in cache.items() if is_count(v)}
        if previous or valid:
            self.usage["prompt_tokens_details"] = previous | valid

    def _reply(self, event):
        model = event.get("model")
        if model is not None:
            if not is_model_id(model):
                return self._refuse("invalid Nous model")
            self.models.add(model)
        choices = event.get("choices", [])
        if not isinstance(choices, list):
            return self._refuse("invalid Nous choices")
        if not choices:
            return  # usage-only (or empty) chunk: legal before and after the finish
        if self.finishes:
            return self._refuse("Nous stream sent a choice after its finish")
        if len(choices) != 1 or not isinstance(choices[0], dict):
            return self._refuse("expected exactly one choice per Nous smoke chunk")
        choice = choices[0]
        delta, finish = choice.get("delta", {}), choice.get("finish_reason")
        if type(choice.get("index")) is not int or choice["index"] != 0 or not isinstance(delta, dict):
            return self._refuse("expected one index-0 Nous choice")
        # Checked before the text is kept: false, "", 0, objects and unknown strings are not "open".
        if finish is not None and not (isinstance(finish, str) and finish in SMOKE_FINISHES):
            return self._refuse("unsupported Nous finish_reason")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            return self._refuse("invalid Nous content")
        if content is not None:
            self.text.append(content)
        if finish is not None:
            self.finishes.append(finish)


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
        partial = event_error = choice_error = False
        complete = False
        try:
            if getattr(self, "require_done", False):
                partial = _SmokeStream(models, text, finishes, usage, costs).read(response)
                response = ()  # fully read; the inherited parser below is for the other scopes
            for line in response:
                if line.startswith(b"event:") and line[6:].strip() == b"error":
                    event_error = True
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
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
                choices = event.get("choices", [])
                if choice_error or choices == []:
                    continue
                if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
                        or type(choices[0].get("index")) is not int or choices[0]["index"] != 0):
                    # Keep reading usage trailers, but never combine distinct choices into an action.
                    choice_error = True
                    continue
                choice = choices[0]
                content = choice.get("delta", {}).get("content")
                if content is not None:
                    if not isinstance(content, str):
                        raise TypeError("invalid Nous content")
                    text.append(content)
                if choice.get("finish_reason"):
                    finishes.append(choice["finish_reason"])
            if event_error:
                raise ValueError("Nous stream reported an error")
            if choice_error:
                raise ValueError("expected a single index-0 choice per Nous chunk")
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
            if usage or costs:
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
