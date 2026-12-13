"""CLI: ``python -m evolution.continuation {freeze,verify,run,report}``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import tasks
from .policies import POLICIES
from .runner import CallBudget, OllamaLocal, run_grid
from .stats import markdown, paired_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evolution.continuation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="write manifest.json (refuses to overwrite a different one)")
    sub.add_parser("verify", help="check regenerated instances match the frozen manifest")
    r = sub.add_parser("run", help="run the paired grid against local Ollama")
    r.add_argument("--model", default="qwen2.5:3b-instruct")
    r.add_argument("--split", choices=("dev", "test"), default="dev")
    r.add_argument("--per-family", type=int, default=1)
    r.add_argument("--policies", default=",".join(POLICIES))
    r.add_argument("--max-calls", type=int, required=True)
    r.add_argument("--out", type=Path, required=True)
    rep = sub.add_parser("report")
    rep.add_argument("results", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        new = tasks.build_manifest()
        if tasks.MANIFEST_PATH.exists() and json.loads(tasks.MANIFEST_PATH.read_text()) != new:
            print("refusing: manifest exists and differs; bump GENERATOR_VERSION and review", file=sys.stderr)
            return 2
        tasks.MANIFEST_PATH.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
        print(f"frozen {len(new['instances'])} instances")
        return 0
    if a.cmd == "verify":
        m = tasks.verify_manifest()
        print(f"ok: {len(m['instances'])} instances match {m['generator']}")
        return 0
    if a.cmd == "run":
        pols = [p for p in a.policies.split(",") if p]
        unknown = set(pols) - set(POLICIES)
        if a.max_calls <= 0 or a.per_family <= 0 or len(pols) != len(set(pols)):
            print("use positive counts and unique policies", file=sys.stderr)
            return 2
        if unknown or "full" not in pols:
            print(f"policies must include 'full' and be known: {sorted(unknown)}", file=sys.stderr)
            return 2
        specs = tasks.load_split(a.split, a.per_family)
        model = OllamaLocal(a.model)
        budget = CallBudget(a.max_calls)
        worst = sum(s["budget"] for s in specs) * len(pols)
        print(f"{len(specs)} instances x {len(pols)} policies; worst-case calls {worst}; cap {a.max_calls}")
        if a.max_calls < worst:
            print("reduce --per-family or fund the entire grid", file=sys.stderr)
            return 5
        a.out.parent.mkdir(parents=True, exist_ok=True)
        report_path = a.out.with_suffix(".report.json")
        if report_path.exists() or a.out.exists():
            print("choose a fresh output path", file=sys.stderr)
            return 2
        a.out.touch(exist_ok=False)
        eps = run_grid(specs, pols, model, budget, a.out)
        report = paired_report(asdict(e) for e in eps)
        report.update({"model": a.model, "split": a.split, "calls_used": budget.used, "call_cap": a.max_calls,
                       "instances": len(specs), "policies": pols})
        with report_path.open("x") as f:
            json.dump(report, f, indent=1)
        print(markdown(report))
        print(f"calls used: {budget.used}/{a.max_calls}")
        return 0
    if a.cmd == "report":
        eps = [json.loads(ln) for ln in a.results.read_text().splitlines() if ln.strip()]
        print(markdown(paired_report(eps)))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
