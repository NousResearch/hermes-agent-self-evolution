"""CLI: ``python -m evolution.continuation {freeze,verify,run,report}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import tasks, nous
from .policies import POLICIES
from .visibility import verify_vault_controls
from evolution.core.local_probe import LOCAL_MODELS
from .runner import NUM_PREDICT, CallBudget, OllamaLocal, load_record, run_grid, verify_episodes
from .stats import markdown, paired_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evolution.continuation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="write manifest.json (refuses to overwrite a different one)")
    sub.add_parser("verify", help="check regenerated instances match the frozen manifest")
    r = sub.add_parser("run", help="run the paired grid with an explicit model")
    r.add_argument("--provider", choices=("nous", "ollama"), required=True,
                   help="nous: paid remote API (NOUS_API_KEY); ollama: local inference")
    r.add_argument("--model", required=True, choices=(*LOCAL_MODELS, *nous.MODELS))
    r.add_argument("--split", choices=("dev", "test", "replication"), default="dev")
    r.add_argument("--family", choices=tasks.FAMILIES)
    order = r.add_mutually_exclusive_group()
    order.add_argument("--alternate", action="store_true", help="reverse arm order on odd-indexed instances")
    order.add_argument("--permute", action="store_true", help="cycle all six three-arm orders per family")
    r.add_argument("--per-family", type=int, default=1)
    r.add_argument("--policies", default=",".join(p for p in POLICIES if p != "residual"))
    r.add_argument("--max-calls", type=int, required=True)
    r.add_argument("--num-predict", type=int,
                   help="requested generation limit per action (1–4096; default 32 local, 1536 Nous)")
    r.add_argument("--out", type=Path, required=True)
    rep = sub.add_parser("report")
    rep.add_argument("results", type=Path)
    rep.add_argument("--reference", choices=tuple(POLICIES), default="full")
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        new = tasks.build_manifest()
        if tasks.MANIFEST_PATH.exists():
            try:
                existing = json.loads(tasks.MANIFEST_PATH.read_text(encoding="utf-8"))
            except ValueError as exc:
                print(f"refusing: existing manifest {tasks.MANIFEST_PATH} is invalid JSON ({exc})", file=sys.stderr)
                return 2
            if existing != new:
                print("refusing: manifest exists and differs; bump GENERATOR_VERSION and review", file=sys.stderr)
                return 2
        tasks.MANIFEST_PATH.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"frozen {len(new['instances'])} instances")
        return 0
    if a.cmd == "verify":
        m = tasks.verify_manifest()
        try:
            verify_vault_controls(POLICIES)
        except ValueError as exc:
            print(f"visibility check failed: {exc}", file=sys.stderr)
            return 2
        print(f"ok: {len(m['instances'])} instances match {m['generator']}")
        return 0
    if a.cmd == "run":
        allowed = nous.MODELS if a.provider == "nous" else LOCAL_MODELS
        if a.model not in allowed:
            r.error(f"--provider {a.provider} requires --model from: {', '.join(allowed)}")
        pols = [p for p in a.policies.split(",") if p]
        if a.permute and len(pols) != 3:
            r.error("--permute requires exactly three policies")
        unknown = set(pols) - set(POLICIES)
        if a.max_calls <= 0 or a.per_family <= 0 or len(pols) != len(set(pols)):
            print("use positive counts and unique policies", file=sys.stderr)
            return 2
        if unknown or "full" not in pols:
            print(f"policies must include 'full' and be known: {sorted(unknown)}", file=sys.stderr)
            return 2
        specs = [s for s in tasks.load_split(a.split, a.per_family) if not a.family or s["family"] == a.family]
        if not specs:
            print("no instances for this family and split", file=sys.stderr)
            return 2
        budget = CallBudget(a.max_calls)
        worst = sum(s["budget"] for s in specs) * len(pols)
        print(f"{len(specs)} instances x {len(pols)} policies; worst-case calls {worst}; cap {a.max_calls}")
        if a.max_calls < worst:
            print("reduce --per-family or fund the entire grid", file=sys.stderr)
            return 5
        try:
            # A single seed may happen to use equal-width names in every variant.
            if any(s["family"] == "vault" for s in specs):
                verify_vault_controls(pols)
        except ValueError as exc:
            print(f"visibility check failed: {exc}", file=sys.stderr)
            return 2
        a.out.parent.mkdir(parents=True, exist_ok=True)
        report_path = a.out.with_suffix(".report.json")
        plan_path = a.out.with_suffix(".plan.json")
        if a.out in (report_path, plan_path) or report_path.exists() or a.out.exists() or plan_path.exists():
            print("choose a fresh output path", file=sys.stderr)
            return 2
        remote = a.provider == "nous"
        limit = a.num_predict if a.num_predict is not None else (1536 if remote else NUM_PREDICT)
        receipts = a.out.with_suffix(".receipts.jsonl")
        try:
            if receipts == a.out or receipts.exists():
                raise ValueError("choose a fresh receipt path")
            if remote:
                model = nous.Nous(a.model, limit, receipts)
                model.action_position = 0
                receipts.touch(exist_ok=False)
            else:
                model = OllamaLocal(a.model, num_predict=limit)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        plan = dict(split=a.split, per_family=a.per_family, policies=pols, model=model.name,
                    family=a.family, alternate=a.alternate, num_predict=model.num_predict)
        if a.permute:
            plan["permute"] = True
        with plan_path.open("x") as f:
            saved = dict(plan, provider=a.provider)
            if remote:
                saved["action_protocol"] = nous.PROTOCOL
                saved["receipt_binding"] = "sha256-v1"
            json.dump(saved, f)
        a.out.touch(exist_ok=False)
        run_grid(specs, pols, model, budget, a.out, alternate=a.alternate, permute=a.permute)
        rows = [load_record(line) for line in a.out.read_text().splitlines()]
        rows = verify_episodes(rows, **plan)
        report = paired_report(rows)
        if remote:
            report["nous"] = nous.verify_meter(rows, receipts)
            if report["nous"]["format_pass_calls"] is None:
                raise ValueError("missing action evidence")
            if not report["nous"]["bound"]:
                raise ValueError("missing ordered receipt binding")
            print("Strict ACTION calls:", report["nous"]["format_pass_calls"], "/", report["nous"]["requests"])
            print("Nous reported cost:", report["nous"]["cost"])
        report.update({"model": a.model, "split": a.split, "calls_used": budget.used, "call_cap": a.max_calls,
                       "instances": len(specs), "policies": pols})
        with report_path.open("x") as f:
            json.dump(report, f, indent=1)
        print(markdown(report))
        print(f"calls used: {budget.used}/{a.max_calls}")
        return 0
    if a.cmd == "report":
        try:
            plan = load_record(a.results.with_suffix(".plan.json").read_text())
            receipts = a.results.with_suffix(".receipts.jsonl")
            remote = plan["model"] in nous.MODELS
            expected = "nous" if remote else "ollama" if plan["model"] in LOCAL_MODELS else "reference"
            if expected == "reference" and plan["model"] != "reference":
                raise ValueError("unrecognized continuation model")
            if plan.pop("provider", expected) != expected:
                raise ValueError("plan provider and model disagree")
            if not remote and receipts.exists():
                raise ValueError("unexpected Nous receipts for non-Nous replay")
            if "action_protocol" in plan and (not remote or plan["action_protocol"] != nous.PROTOCOL):
                raise ValueError("unknown action protocol")
            protocol = plan.pop("action_protocol", None)
            tagged = "receipt_binding" in plan
            if tagged and (not remote or plan.pop("receipt_binding") != "sha256-v1"):
                raise ValueError("unknown continuation receipt binding")
            eps = [load_record(ln) for ln in a.results.read_text().splitlines() if ln.strip()]
            eps = verify_episodes(eps, **plan)
            if remote:
                meter = nous.verify_meter(eps, receipts)
                if (protocol is None) != (meter["format_pass_calls"] is None):
                    raise ValueError("action protocol disagrees with receipts")
                if tagged != meter["bound"]:
                    raise ValueError("receipt binding differs from plan")
                if not tagged:
                    print("legacy unbound receipts: request order not verified", file=sys.stderr)
                print("Strict ACTION calls:", "unknown" if protocol is None else
                      f"{meter['format_pass_calls']} / {meter['requests']}")
                print("Nous reported cost:", meter["cost"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"cannot verify results: {exc}", file=sys.stderr)
            return 2
        if a.reference not in plan["policies"]:
            print("reference was not run", file=sys.stderr)
            return 2
        print(markdown(paired_report(eps, reference=a.reference)))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())