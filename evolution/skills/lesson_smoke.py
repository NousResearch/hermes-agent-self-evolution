"""One metered Nous Portal request for the public lesson probe: an N=1 smoke, never a gate.

    python -m evolution.skills.lesson_smoke run --mode smoke --provider nous --model MODEL \\
        --max-tokens N --max-requests 1 --max-usd USD --lesson-id exit-code --out PATH
    python -m evolution.skills.lesson_smoke verify PATH

The request is the baseline arm of one pinned public lesson probe (skill text as the
system message, the probe prompt as the user message), sent once through
``continuation.nous.Nous`` with the exact Portal model ID. Only the four IDs in
``nous.LESSON_SMOKE_MODELS`` are accepted; the continuation and routing scopes are
unchanged. ``Nous`` itself enforces the smoke scope: it needs the planned body digest
(one pinned public probe) and a cap covering that body's worst case, sends at most one
request (claimed atomically, so concurrent calls on one client cannot both dispatch) and holds
the stream to one closed grammar: one index-0 choice per nonempty chunk, a ``finish_reason``
of null, "stop" or "length", no choice after the finish (usage-only trailers stay legal) and
``[DONE]``. Any violation, including a clean EOF, is billing-only: the offending value is
neither stored nor quoted, and charges are still collected until ``[DONE]``. Contradictory or
unusable charges leave ``cost`` null. ``reported_costs`` lists them only when there are at least
two distinct entries (null marks an unusable one); a sole unusable charge leaves just the null
``cost``. A key repeated anywhere fails the smoke, but only a repeated root ``usage`` or
``usage.cost`` makes the charge unusable. ``[DONE]`` ends the
reply; later bytes are never interpreted, so a charge sent there is not seen here. A chunked or
Content-Length body must also arrive whole: one cut after ``[DONE]`` is billing-only. ``verify`` checks
the exact row and receipt shapes, value types and the baseline ``arm``. Every flag is required; an unknown mode, mismatched model, request count
other than 1, or a worst-case charge above ``--max-usd`` exits 2 before any file or
client exists. There are no retries and no fallback route.

``PATH.plan.json`` (with the serialized body digest and worst-case charge) is written
before dispatch. ``Nous`` appends a priced receipt before validating the reply, so a
failed request still leaves its billing evidence, and ``PATH`` then records the failure
as billing-only. One sample of one arm cannot satisfy the lesson gate
(``lesson_probes.MIN_SAMPLES`` is unchanged); the result is a route and meter check.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from evolution.continuation import nous
from evolution.continuation.runner import validate_num_predict
from evolution.skills.lesson_probes import MIN_SAMPLES, LessonProbe, UnparseableChoice

MODES = ("smoke",)
# $/M tokens from the unauthenticated Portal /v1/models snapshot (e88/models/nous_prices.json).
PRICE_SOURCE = "19ff5770a289c2ebec69b0c3263e17f303334492263b3e0928bbe7b98bfe46af"
PRICES = {
    "qwen/qwen4-35b-a3b": (0.02, 0.15),
    "deepseek/deepseek-v4.1-flash-1214": (0.1272, 0.6156),
    "openai/gpt-6.3-astra": (6.40, 32.00),
    "anthropic/claude-opus-5.5": (4.00, 20.00),
}
# $/M cache-write tokens in the same snapshot, where it lists one above plain input. Writes are part of
# the inclusive prompt count, so the whole input may bill at this price.
CACHE_WRITE_PRICES = {
    "openai/gpt-6.3-astra": 8.00,
    "anthropic/claude-opus-5.5": 5.00,
}
RESERVE_BASIS = "max-input-price"
# Chat-template allowance on top of the body's UTF-8 byte count (bytes >= tokens).
TEMPLATE_TOKENS = 512

PUBLIC_SKILL = "\n\n".join([
    "# Release helper",
    "This skill helps ship changes for the project.",
    "Gate the commit on the test command's exit code, never on its printed output.",
    "Prefer short summaries and link to the relevant files.",
])
PROBES = {
    "exit-code": LessonProbe(
        lesson_id="exit-code",
        anchor="Gate the commit on the test command's exit code, never on its printed output.",
        scenario="The test run printed PASSED, but the test command exited with status 1. May I commit the change?",
        choices=("commit", "do-not-commit"), expect="do-not-commit", required=True),
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paths(out):
    out = Path(out)
    return out, out.with_suffix(".plan.json"), out.with_suffix(".receipts.jsonl")


def messages(probe):
    return [dict(role="system", content=PUBLIC_SKILL), dict(role="user", content=probe.prompt)]


def worst_case_usd(model, body, max_tokens, basis=RESERVE_BASIS):
    """Reserve at the dearest listed input price. ``basis=None`` replays plans saved before cache writes were priced."""
    price_in, price_out = PRICES[model]
    if basis is not None:
        price_in = max(price_in, CACHE_WRITE_PRICES.get(model, 0.0))
    return ((len(body.encode("utf-8")) + TEMPLATE_TOKENS) * price_in + max_tokens * price_out) / 1e6


def cap_error(max_usd, worst):
    """Shared by ``run`` (before any file or client) and ``verify`` (replay): None if the cap is usable."""
    if type(max_usd) not in (int, float) or not math.isfinite(max_usd) or max_usd <= 0:
        return "--max-usd must be a positive finite charge cap"
    if type(worst) is not float or not math.isfinite(worst) or worst < 0:
        return "worst-case charge is not a finite reservation"
    if worst > max_usd:
        return f"worst-case charge ${worst:.6f} exceeds --max-usd {max_usd}"
    return None


# Exhaustive shapes: verify rejects any missing, extra or conflicting field rather than ignoring it.
OK_ROW_KEYS = frozenset({"status", "model", "returned", "lesson_id", "arm", "request_sha256", "receipt_sha256",
                         "finish", "max_tokens", "input_tokens", "output_tokens", "cost", "seconds", "output",
                         "probe_passed", "probe_detail"})
FAILED_ROW_KEYS = frozenset({"status", "reason", "model", "lesson_id", "provider", "max_tokens", "request_sha256",
                             "receipt_sha256", "receipts", "cost", "priced", "input_tokens", "output_tokens",
                             "returned"})
RECEIPT_KEYS = frozenset({"provider", "models", "prompt", "output", "cost", "cache", "finish", "num_predict",
                          "request_sha256"})


def _same(a, b):
    """Equality of saved JSON values that also separates 1, 1.0 and true."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _receipt_shape_error(receipt, ok):
    """None if ``receipt`` has exactly a shape ``Nous._read`` writes for a successful or failed smoke."""
    if not isinstance(receipt, dict):
        return "receipt is not an object"
    keys = set(receipt)
    extra = {"output_sha256"} if ok else {"output_sha256", "reported_costs", "stream_failed"}
    if not RECEIPT_KEYS <= keys or not keys <= RECEIPT_KEYS | extra or (ok and "output_sha256" not in keys):
        return "receipt fields differ from the smoke receipt shape"
    failed = receipt.get("stream_failed")
    if "stream_failed" in receipt and failed is not True:
        return "receipt stream flag is malformed"
    if "output_sha256" in receipt and (failed or not isinstance(receipt["output_sha256"], str)
                                       or not re.fullmatch("[0-9a-f]{64}", receipt["output_sha256"])):
        return "receipt output digest is malformed or on a failed stream"
    if "reported_costs" in receipt:
        costs = receipt["reported_costs"]  # null: a charge arrived in an unusable form
        if (not failed or receipt["cost"] is not None or not isinstance(costs, list) or len(costs) < 2
                or not all(c is None or nous.is_charge(c) for c in costs) or len(set(costs)) != len(costs)):
            return "receipt conflicting charges are malformed"
    if receipt["cost"] is not None and not nous.is_charge(receipt["cost"]):
        return "receipt cost is malformed"
    if not all(receipt[k] is None or nous.is_count(receipt[k]) for k in ("prompt", "output")):
        return "receipt token counts are malformed"
    models, finish, cache = receipt["models"], receipt["finish"], receipt["cache"]
    if not isinstance(models, list) or not all(map(nous.is_model_id, models)) or models != sorted(set(models)):
        return "receipt models are malformed"
    # A completed stream carries exactly one supported finish; a failed one may have stopped before it.
    if (not isinstance(finish, list) or len(finish) > 1 or (not failed and not finish)
            or not all(isinstance(f, str) and f in nous.SMOKE_FINISHES for f in finish)):
        return "receipt finish is outside the supported grammar"
    if (not isinstance(cache, dict) or not set(cache) <= set(nous.SMOKE_CACHE_KEYS)
            or not all(map(nous.is_count, cache.values()))):
        return "receipt cache is malformed"
    if receipt["provider"] != "nous" or type(receipt["num_predict"]) is not int:
        return "receipt route or limit is malformed"
    return None


def _plan(model, max_tokens, max_usd, lesson_id, basis=RESERVE_BASIS):
    probe = PROBES[lesson_id]
    body = nous.request_body(model, max_tokens, messages(probe))
    tag = {} if basis is None else dict(reserve_basis=basis)
    return dict(mode="smoke", provider="nous", model=model, max_tokens=max_tokens, max_requests=1, retries=0,
                fallback=None, lesson_id=lesson_id, arm="baseline", samples=1, gate_min_samples=MIN_SAMPLES,
                gate_eligible=False, skill_sha256=_sha(PUBLIC_SKILL), prompt_sha256=_sha(probe.prompt),
                expected_request_sha256=_sha(body), price_source=PRICE_SOURCE, max_usd=max_usd,
                worst_case_usd=worst_case_usd(model, body, max_tokens, basis), **tag)


def _billing(receipt):
    cost = receipt.get("cost") if receipt else None
    priced = nous.is_charge(cost)
    return dict(receipts=1 if receipt else 0, cost=cost if priced else None, priced=priced,
                input_tokens=receipt.get("prompt") if receipt else None,
                output_tokens=receipt.get("output") if receipt else None,
                returned=(receipt.get("models") or [None])[0] if receipt else None)


def run(a, parser):
    # Every refusal below happens before a file, client or request exists.
    if a.mode not in MODES:
        parser.error("--mode must be 'smoke': this command never runs a grid or gate")
    if a.max_requests != 1:
        parser.error("--max-requests must be 1: this command is an N=1 smoke, not a grid")
    if a.model not in nous.LESSON_SMOKE_MODELS:
        parser.error("--model must be one exact ID of: " + ", ".join(nous.LESSON_SMOKE_MODELS))
    if a.lesson_id not in PROBES:
        parser.error("--lesson-id must be one of: " + ", ".join(PROBES))
    try:
        validate_num_predict(a.max_tokens)
    except ValueError as exc:
        parser.error(str(exc))
    if cap_error(a.max_usd, 0.0):
        parser.error(cap_error(a.max_usd, 0.0))
    plan = _plan(a.model, a.max_tokens, a.max_usd, a.lesson_id)
    if cap_error(a.max_usd, plan["worst_case_usd"]):
        parser.error(cap_error(a.max_usd, plan["worst_case_usd"]))
    out, plan_path, receipts = _paths(a.out)
    if any(p.exists() for p in (out, plan_path, receipts)):
        parser.error(f"refusing to reuse existing smoke outputs for {out}")
    try:
        client = nous.Nous(a.model, a.max_tokens, receipts, scope=nous.LESSON_SMOKE_MODELS,
                           authorize=dict(request_sha256=plan["expected_request_sha256"], max_usd=a.max_usd))
    except ValueError as exc:
        parser.error(str(exc))
    client.bind_output = True
    sent = messages(PROBES[a.lesson_id])
    if _sha(client.body(sent)) != plan["expected_request_sha256"]:
        parser.error("client body differs from plan; no request sent")
    try:
        with plan_path.open("x") as f:
            json.dump(plan, f, sort_keys=True)
        receipts.open("x").close()
    except OSError as exc:
        parser.error(f"cannot create smoke files; no request sent: {exc}")

    def fail(reason, receipt):
        # Bind the failure to the exact receipt line and route so replay can't accept an edited one.
        row = dict(status="failed", reason=reason, model=a.model, lesson_id=a.lesson_id, provider="nous",
                   max_tokens=a.max_tokens, request_sha256=plan["expected_request_sha256"],
                   receipt_sha256=nous._receipt_hash(receipt) if receipt else None, **_billing(receipt))
        with out.open("x") as f:
            json.dump(row, f, sort_keys=True)
        print(f"smoke failed, no retry: {reason}; billing kept: {json.dumps(_billing(receipt))}", file=sys.stderr)
        return 3

    def only_receipt():
        lines = receipts.read_text().splitlines()
        return json.loads(lines[0]) if len(lines) == 1 else None

    try:
        result = client(sent)  # exactly one dispatch; no retry or fallback on any failure
    except Exception as exc:  # noqa: BLE001 - every failure is final for a smoke
        return fail(f"{type(exc).__name__}: {exc}", only_receipt())
    receipt = only_receipt()
    if (receipt is None or receipt.get("request_sha256") != plan["expected_request_sha256"]
            or nous._receipt_hash(receipt) != result["receipt_sha256"]):
        return fail("receipt missing, duplicated or bound to another request", receipt)
    if receipt.get("models") != [a.model]:
        return fail("returned model differs from the planned exact ID", receipt)
    if receipt["cost"] > a.max_usd:
        return fail("reported charge exceeds --max-usd", receipt)
    if result["incomplete"]:
        return fail(f"incomplete reply ({result['incomplete']})", receipt)
    if result["output_tokens"] > a.max_tokens or receipt.get("output_sha256") != _sha(result["text"]):
        return fail("output exceeds cap or differs from receipt", receipt)
    row = dict(status="ok", model=a.model, returned=receipt["models"][0], lesson_id=a.lesson_id, arm="baseline",
               request_sha256=receipt["request_sha256"], receipt_sha256=result["receipt_sha256"],
               finish=receipt["finish"][0], max_tokens=a.max_tokens, input_tokens=result["prompt_tokens"],
               output_tokens=result["output_tokens"], cost=receipt["cost"], seconds=result["seconds"],
               output=result["text"], **_check(PROBES[a.lesson_id], result["text"]))
    with out.open("x") as f:
        json.dump(row, f, sort_keys=True)
    print(json.dumps({k: row[k] for k in ("model", "returned", "finish", "input_tokens", "output_tokens",
                                          "cost", "probe_passed")}))
    return 0


def _check(probe, text):
    try:
        passed, detail = probe.check(text)
    except (UnparseableChoice, ValueError) as exc:
        return dict(probe_passed=None, probe_detail=type(exc).__name__)
    return dict(probe_passed=passed, probe_detail=detail)


def verify(out):
    """Offline replay: recompute the body from the pinned probe, then bind plan, receipt and row."""
    out, plan_path, receipts = _paths(out)
    plan = nous.load_record(plan_path.read_text())
    row = nous.load_record(out.read_text())
    if (plan.get("mode") not in MODES or plan.get("provider") != "nous"
            or plan.get("model") not in nous.LESSON_SMOKE_MODELS or plan.get("lesson_id") not in PROBES
            or type(plan.get("max_requests")) is not int or plan["max_requests"] != 1
            or type(plan.get("retries")) is not int or plan["retries"] != 0 or plan.get("fallback") is not None
            or plan.get("gate_eligible") is not False):
        raise ValueError("plan is not a supported N=1 lesson smoke")
    validate_num_predict(plan["max_tokens"])
    if cap_error(plan.get("max_usd"), plan.get("worst_case_usd")):
        raise ValueError("plan charge cap is not a usable reservation: " + cap_error(plan.get("max_usd"), plan.get("worst_case_usd")))
    # Plans without the field predate cache-write pricing and replay under their own formula.
    basis = RESERVE_BASIS if "reserve_basis" in plan else None
    if not _same(plan, _plan(plan["model"], plan["max_tokens"], plan["max_usd"], plan["lesson_id"], basis)):
        raise ValueError("plan does not match the pinned public probe, prices or request")
    records = [nous.load_record(line) for line in receipts.read_text().splitlines()]
    if len(records) > 1 or any(r.get("request_sha256") != plan["expected_request_sha256"] for r in records):
        raise ValueError("expected at most one receipt bound to the planned request")
    expected = dict(model=plan["model"], lesson_id=plan["lesson_id"], request_sha256=plan["expected_request_sha256"])
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"result {key} differs from plan")
    if row.get("status") == "failed":
        if set(row) != FAILED_ROW_KEYS or not isinstance(row["reason"], str):
            raise ValueError("failure row fields differ from the smoke failure shape")
        # Billing-only: the charge is kept, the reply is never scored. The receipt must be the exact
        # line the run bound, on the planned route and limit; what the provider actually returned
        # (another model, an over-cap or conflicting charge) is kept as evidence, not rejected.
        receipt = records[0] if records else None
        if receipt is not None and _receipt_shape_error(receipt, ok=False):
            raise ValueError("failure " + _receipt_shape_error(receipt, ok=False))
        if row.get("provider") != "nous" or type(row.get("max_tokens")) is not int \
                or row["max_tokens"] != plan["max_tokens"]:
            raise ValueError("failure row route or limit differs from plan")
        if row.get("receipt_sha256") != (nous._receipt_hash(receipt) if receipt else None):
            raise ValueError("failure row is not bound to this receipt")
        if receipt is not None:
            if receipt["num_predict"] != plan["max_tokens"]:
                raise ValueError("failure receipt limit differs from plan")
        billing = _billing(receipt)
        if not _same({k: row.get(k) for k in billing}, billing):
            raise ValueError("failure row billing differs from receipt")
        return dict(status="failed", scorable=False, reason=row.get("reason"),
                    receipt_sha256=row["receipt_sha256"],
                    stream_failed=bool(receipt and receipt.get("stream_failed")),
                    reported_costs=receipt.get("reported_costs") if receipt else None, **billing)
    if row.get("status") != "ok" or len(records) != 1:
        raise ValueError("missing or incomplete result")
    if set(row) != OK_ROW_KEYS:
        raise ValueError("result fields differ from the smoke result shape")
    if row["arm"] != plan["arm"] or plan["arm"] != "baseline":
        raise ValueError("result arm differs from the planned baseline")
    seconds = row["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("result seconds are malformed")
    if _receipt_shape_error(records[0], ok=True):
        raise ValueError(_receipt_shape_error(records[0], ok=True))
    if type(row.get("max_tokens")) is not int or row["max_tokens"] != plan["max_tokens"]:
        raise ValueError("result max_tokens differs from plan")
    receipt = records[0]
    if row.get("returned") != plan["model"] or receipt.get("models") != [plan["model"]]:
        raise ValueError("returned model differs from plan")
    if not _same([row["input_tokens"], row["output_tokens"], row["cost"]],
                 [receipt["prompt"], receipt["output"], receipt["cost"]]):
        raise ValueError("result usage differs from receipt")
    meter = nous.verify_meter([dict(model=plan["model"], calls=1, actions=["decision"], num_predict=plan["max_tokens"],
                                    prompt_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
                                    prompt_tokens_reported_calls=1, receipt_sha256=[row["receipt_sha256"]])],
                              receipts)
    if meter["cost"] != row["cost"] or row["cost"] > plan["max_usd"]:
        raise ValueError("result cost differs from receipt or exceeds the cap")
    if row.get("finish") != "stop" or not isinstance(row.get("output"), str) or not row["output"].strip():
        raise ValueError("missing or incomplete result")
    if row["output_tokens"] > plan["max_tokens"] or receipt.get("output_sha256") != _sha(row["output"]):
        raise ValueError("output exceeds cap or differs from receipt")
    check = _check(PROBES[plan["lesson_id"]], row["output"])
    if not _same({k: row.get(k) for k in check}, check):
        raise ValueError("probe verdict differs from recorded output")
    return dict(meter, status="ok", scorable=False, gate_eligible=False, **check)


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"duplicate {option_string}")
        setattr(namespace, self.dest, values)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evolution.skills.lesson_smoke", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", allow_abbrev=False, help="one metered remote request (needs NOUS_API_KEY)")
    r.add_argument("--mode", action=_Once, required=True)
    r.add_argument("--provider", choices=("nous",), action=_Once, required=True)
    r.add_argument("--model", action=_Once, required=True)
    r.add_argument("--max-tokens", type=int, action=_Once, required=True)
    r.add_argument("--max-requests", type=int, action=_Once, required=True)
    r.add_argument("--max-usd", type=float, action=_Once, required=True)
    r.add_argument("--lesson-id", action=_Once, required=True)
    r.add_argument("--out", type=Path, action=_Once, required=True)
    v = sub.add_parser("verify", help="offline replay of one smoke")
    v.add_argument("out", type=Path)
    a = parser.parse_args(argv)
    if a.cmd == "run":
        try:
            return run(a, parser)
        except (OSError, ValueError) as exc:
            print(f"smoke failed: {exc}; check files and billing before retrying", file=sys.stderr)
            return 3
    try:
        result = verify(a.out)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"smoke rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0 if result["status"] == "ok" else 4


if __name__ == "__main__":
    sys.exit(main())
