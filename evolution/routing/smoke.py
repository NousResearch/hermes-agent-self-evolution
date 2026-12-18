"""One metered remote routing request: an N=1 smoke, never a collection grid.

    python -m evolution.routing.smoke run SKILLS_DIR --role selector --provider nous \\
        --model MODEL --max-tokens N --max-requests 1 --request-id ID --out PATH
    python -m evolution.routing.smoke verify SKILLS_DIR PATH

The prompt is the exact ``selection_prompt`` for one pinned public test request, the
same bytes the order study's ``original`` arm sends. Every route field is required;
anything missing or unsupported exits 2 before a file or client exists. There are no
retries. The serialized body digest is written to ``PATH.plan.json`` before dispatch,
``continuation.nous.Nous`` appends the receipt before validating the reply, and a
result row is written only when exactly one receipt binds to the planned request.
"""
import argparse
import hashlib
import math
import json
import sys
from pathlib import Path

from evolution.continuation import nous
from evolution.continuation.runner import validate_num_predict
from evolution.routing.catalog import SkillCatalog
from evolution.routing.cli import DEFAULT_DATASET
from evolution.routing.dataset import RoutingDataset
from evolution.routing.selectors import parse_selection, selection_prompt

ROLES = ("selector",)
PINS = ("96adc9a5f48fd92d", "cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paths(out):
    out = Path(out)
    return out, out.with_suffix(".plan.json"), out.with_suffix(".receipts.jsonl")


def _request(skills, request_id):
    catalog = SkillCatalog.from_skills_dir(skills)
    data = RoutingDataset.load(DEFAULT_DATASET).split("test")
    if (catalog.digest(), data.digest()) != PINS:
        raise ValueError("requires the pinned public skill listing and test split")
    match = [e for e in data.examples if e.id == request_id]
    if len(match) != 1:
        raise ValueError(f"unknown pinned test request {request_id!r}")
    return catalog, data, selection_prompt(match[0].query, catalog)


def run(a, parser):
    if a.max_requests != 1:
        parser.error("--max-requests must be 1: this command is an N=1 smoke, not a grid")
    if a.model not in nous.MODELS:
        parser.error("--model must be one of: " + ", ".join(nous.MODELS))
    try:
        validate_num_predict(a.max_tokens)
        catalog, data, prompt = _request(a.skills, a.request_id)
    except ValueError as exc:
        parser.error(str(exc))
    out, plan_path, receipts = _paths(a.out)
    if any(p.exists() for p in (out, plan_path, receipts)):
        parser.error(f"refusing to reuse existing smoke outputs for {out}")
    try:
        client = nous.Nous(a.model, a.max_tokens, receipts)  # key check; no file, no request
    except ValueError as exc:
        parser.error(str(exc))
    client.bind_output = True
    messages = [dict(role="user", content=prompt)]
    plan = dict(role=a.role, provider=a.provider, model=a.model, max_tokens=a.max_tokens, max_requests=1,
                retries=0, request_id=a.request_id, catalog=catalog.digest(), dataset=data.digest(),
                prompt_sha256=_sha(prompt), expected_request_sha256=_sha(client.body(messages)))
    try:
        with plan_path.open("x") as f:
            json.dump(plan, f, sort_keys=True)
        receipts.open("x").close()
    except OSError as exc:
        parser.error(f"cannot create smoke files; no request sent: {exc}")
    try:
        result = client(messages)  # exactly one dispatch; no retry on any failure
    except Exception as exc:  # noqa: BLE001 - every failure is final for a smoke
        print(f"smoke failed, no retry: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    lines = receipts.read_text().splitlines()
    receipt = json.loads(lines[0]) if len(lines) == 1 else None
    if (receipt is None or receipt.get("request_sha256") != plan["expected_request_sha256"]
            or nous._receipt_hash(receipt) != result["receipt_sha256"]):
        print("smoke failed: receipt missing, duplicated or bound to another request", file=sys.stderr)
        return 3
    if result["incomplete"]:
        print(f"smoke failed: incomplete reply ({result['incomplete']}); receipt kept", file=sys.stderr)
        return 3
    if result["output_tokens"] > a.max_tokens or receipt.get("output_sha256") != _sha(result["text"]):
        print("smoke failed: output exceeds cap or differs from receipt", file=sys.stderr)
        return 3
    row = dict(role=a.role, provider=a.provider, model=a.model, returned=receipt["models"][0],
               request_id=a.request_id, prompt_sha256=plan["prompt_sha256"],
               request_sha256=receipt["request_sha256"], receipt_sha256=result["receipt_sha256"],
               finish=receipt["finish"][0], max_tokens=a.max_tokens, input_tokens=result["prompt_tokens"],
               output_tokens=result["output_tokens"], cost=receipt["cost"], seconds=result["seconds"],
               output=result["text"], decision=parse_selection(result["text"], catalog).outcome_label)
    with out.open("x") as f:
        json.dump(row, f, sort_keys=True)
    print(json.dumps({k: row[k] for k in ("model", "returned", "finish", "input_tokens", "output_tokens",
                                          "cost", "decision")}))
    return 0


def verify(skills, out):
    """Offline replay: recompute the prompt and body, then bind plan, receipt and row."""
    out, plan_path, receipts = _paths(out)
    plan = nous.load_record(plan_path.read_text())
    row = nous.load_record(out.read_text())
    validate_num_predict(plan["max_tokens"])
    if any(type(row[k]) is not int for k in ("max_tokens", "input_tokens", "output_tokens")):
        raise ValueError("expected integer token counts and limit")
    for key in ("cost", "seconds"):
        if type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"invalid {key}")
    if (plan.get("role") not in ROLES or plan.get("provider") != "nous" or plan.get("model") not in nous.MODELS
            or type(plan.get("max_requests")) is not int or plan["max_requests"] != 1
            or type(plan.get("retries")) is not int or plan["retries"] != 0
            or (plan.get("catalog"), plan.get("dataset")) != PINS):
        raise ValueError("plan route is not a supported N=1 smoke")
    catalog, data, prompt = _request(skills, plan["request_id"])
    body = nous.request_body(plan["model"], plan["max_tokens"], [dict(role="user", content=prompt)])
    if (plan["prompt_sha256"], plan["expected_request_sha256"]) != (_sha(prompt), _sha(body)):
        raise ValueError("plan does not match the pinned request")
    for key in ("role", "provider", "model", "request_id", "prompt_sha256", "max_tokens"):
        if row.get(key) != plan[key]:
            raise ValueError(f"result {key} differs from plan")
    records = [nous.load_record(line) for line in receipts.read_text().splitlines()]
    if len(records) != 1 or records[0].get("request_sha256") != plan["expected_request_sha256"]:
        raise ValueError("expected exactly one receipt bound to the planned request")
    if row.get("request_sha256") != plan["expected_request_sha256"] or row.get("returned") != plan["model"]:
        raise ValueError("result is not bound to the planned request and model")
    meter = nous.verify_meter([dict(model=plan["model"], calls=1, actions=["decision"], num_predict=plan["max_tokens"],
                                    prompt_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
                                    prompt_tokens_reported_calls=1, receipt_sha256=[row["receipt_sha256"]])],
                              receipts)
    if meter["cost"] != row["cost"]:
        raise ValueError("result cost differs from receipt")
    if row.get("finish") != "stop" or not isinstance(row.get("output"), str) or not row["output"].strip():
        raise ValueError("missing or incomplete result")
    if row["output_tokens"] > plan["max_tokens"] or records[0].get("output_sha256") != _sha(row["output"]):
        raise ValueError("output exceeds cap or differs from receipt")
    decision = parse_selection(row["output"], catalog).outcome_label
    if row.get("decision") != decision:
        raise ValueError("decision differs from recorded output")
    return dict(meter, decision=decision)


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"duplicate {option_string}")
        setattr(namespace, self.dest, values)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evolution.routing.smoke", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", allow_abbrev=False, help="one metered remote request (needs NOUS_API_KEY)")
    r.add_argument("skills", type=Path)
    r.add_argument("--role", choices=ROLES, action=_Once, required=True)
    r.add_argument("--provider", choices=("nous",), action=_Once, required=True)
    r.add_argument("--model", action=_Once, required=True)
    r.add_argument("--max-tokens", type=int, action=_Once, required=True)
    r.add_argument("--max-requests", type=int, action=_Once, required=True)
    r.add_argument("--request-id", action=_Once, required=True)
    r.add_argument("--out", type=Path, action=_Once, required=True)
    v = sub.add_parser("verify", help="offline replay of one smoke")
    v.add_argument("skills", type=Path)
    v.add_argument("out", type=Path)
    a = parser.parse_args(argv)
    if a.cmd == "run":
        try:
            return run(a, parser)
        except (OSError, ValueError) as exc:
            print(f"smoke failed: {exc}; check files and billing before retrying", file=sys.stderr)
            return 3
    try:
        print(json.dumps(verify(a.skills, a.out)))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"smoke rejected: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
