"""python -m evolution.routing {catalog,check,eval,compare,benchmark,mine-sessiondb}

Exit codes: 0 ok/accepted, 1 gate rejected, 2 integrity or usage error.
Fully offline: the lexical router runs locally; external model outputs are
scored via --predictions (JSONL of {"query"|"id", "output"}).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evolution.routing.benchmark import run_benchmark
from evolution.routing.catalog import SkillCatalog
from evolution.routing.dataset import RoutingDataset, check_integrity
from evolution.routing.evaluate import GatePolicy, calibrate_lexical, evaluate, regression_gate
from evolution.routing.selectors import LexicalSelector, PredictionsSelector
from evolution.routing.sessiondb import check_training_leakage, extract_sessiondb

DEFAULT_DATASET = Path(__file__).with_name("data") / "hermes_public_v1.jsonl"


def _emit(obj, out: Path | None) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(text)


def _selector(args, catalog, dataset):
    if getattr(args, "predictions", None):
        return PredictionsSelector.load(args.predictions, dataset.examples)
    fields = tuple(args.fields.split(","))
    if args.threshold is not None:
        return LexicalSelector(fields, threshold=args.threshold, margin=args.margin)
    return calibrate_lexical(dataset.split("dev"), catalog, fields)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evolution.routing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, dataset=True):
        p.add_argument("--skills-dir", type=Path, required=True)
        if dataset:
            p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
        p.add_argument("--output", type=Path)

    def sel(p):
        p.add_argument("--split", default="test")
        p.add_argument("--fields", default="name,description")
        p.add_argument("--threshold", type=float, help="fix abstention threshold instead of dev calibration")
        p.add_argument("--margin", type=float, default=0.0)
        p.add_argument("--predictions", type=Path, help="score recorded external selector outputs")

    common(sub.add_parser("catalog", help="print the catalog snapshot"), dataset=False)
    p = sub.add_parser("check", help="split integrity, label validity, blinding")
    common(p)
    p.add_argument("--no-blind", action="store_true", help="downgrade blinding failures to warnings")
    p = sub.add_parser("eval", help="metrics for one catalog")
    common(p)
    sel(p)
    p = sub.add_parser("compare", help="paired baseline-vs-candidate routing + regression gate")
    common(p)
    sel(p)
    p.add_argument("--candidate", type=Path, required=True, help="JSON {skill: new description}")
    p.add_argument("--pin", help="required held-out digest")
    p.add_argument("--check-reverse", action="store_true",
                   help="require a second pass with both listings reversed (twice the selections)")
    p.add_argument("--max-token-increase", type=int, default=0)
    p.add_argument("--baseline-execution", type=float, default=1.0)
    p.add_argument("--candidate-execution", type=float, default=1.0)
    p = sub.add_parser("benchmark", help="ablations + negative controls on the test split")
    common(p)
    p.add_argument("--broaden-skill", default="github")
    p = sub.add_parser("mine-sessiondb", help="extract reviewable routing corrections from a Hermes state.db")
    p.add_argument("--db", type=Path, required=True, help="Hermes state.db (opened read-only)")
    p.add_argument("--skills-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True, help="held-out routing dataset used for leakage checks")
    p.add_argument("--output", type=Path, required=True, help="new JSONL path for train-only review candidates")
    args = ap.parse_args(argv)

    try:
        catalog = SkillCatalog.from_skills_dir(args.skills_dir)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not catalog.entries:
        print(f"error: no SKILL.md with a name under {args.skills_dir}", file=sys.stderr)
        return 2
    if args.cmd == "catalog":
        _emit({"skills": len(catalog.entries), "tokens": catalog.token_cost, "digest": catalog.digest(),
               "families": catalog.families()}, args.output)
        return 0
    try:
        dataset = RoutingDataset.load(args.dataset)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "mine-sessiondb":
        if args.output.exists():
            print("error: output destination already exists", file=sys.stderr)
            return 2
        try:
            result = extract_sessiondb(args.db, catalog)
            integrity = check_training_leakage(result.examples, dataset, catalog)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not integrity.ok:
            print(json.dumps({
                "error": "held-out leakage check failed; no output written",
                "sessions_scanned": result.sessions_scanned,
                "messages_scanned": result.messages_scanned,
                "corrections_seen": result.corrections_seen,
                "accepted": 0,
                "rejected": sum(result.rejected.values()) + len(result.examples),
                "leakage_errors": len(integrity.errors),
            }), file=sys.stderr)
            return 2
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write("".join(
                    json.dumps(example.to_dict(), ensure_ascii=False) + "\n"
                    for example in result.examples
                ))
        except FileExistsError:
            print("error: output destination already exists", file=sys.stderr)
            return 2
        except OSError as exc:
            print(f"error: unable to write output destination: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({
            "sessions_scanned": result.sessions_scanned,
            "messages_scanned": result.messages_scanned,
            "corrections_seen": result.corrections_seen,
            "accepted": len(result.examples),
            "rejected": sum(result.rejected.values()),
            "rejected_by_reason": result.rejected,
            "output": str(args.output),
        }))
        return 0

    if args.cmd == "check":
        rep = check_integrity(dataset, catalog, blind=not args.no_blind)
        _emit({**rep.as_dict(), "test_digest": dataset.split("test").digest()}, args.output)
        return 0 if rep.ok else 2
    rep = check_integrity(dataset, catalog)
    if not rep.ok:
        _emit({"error": "dataset integrity failed", **rep.as_dict()}, args.output)
        return 2
    if args.cmd == "benchmark":
        _emit(run_benchmark(catalog, dataset, args.broaden_skill), args.output)
        return 0

    if args.cmd == 'compare' and (args.predictions or args.split != 'test' or not args.pin):
        print('compare requires --pin and test; a single prediction file cannot represent both arms', file=sys.stderr)
        return 2
    try:
        selector = _selector(args, catalog, dataset)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    split = dataset.split(args.split)
    if not split.examples:
        print(f"error: split {args.split!r} is empty", file=sys.stderr)
        return 2
    if args.cmd == "eval":
        replay = {}
        try:
            if args.predictions:
                replay["replay"] = selector.provenance(split.examples, catalog)
            m = evaluate(split, catalog, selector)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        _emit({"split": args.split, "split_digest": split.digest(),
               "selector": {"threshold": getattr(selector, "threshold", None), "margin": getattr(selector, "margin", None)},
               **replay, **m.as_dict()}, args.output)
        return 0
    # compare
    try:
        descs = json.loads(args.candidate.read_text())
        if not isinstance(descs, dict) or not all(isinstance(v, str) for v in descs.values()):
            raise ValueError("candidate must be a JSON object of {skill: description}")
        candidate = catalog.with_descriptions(descs)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    policy = GatePolicy(require_split=args.split, max_token_increase=args.max_token_increase)
    res = regression_gate(dataset, catalog, candidate, selector, policy, pinned_digest=args.pin,
                          baseline_execution=args.baseline_execution,
                          candidate_execution=args.candidate_execution, check_reverse=args.check_reverse)
    _emit(res.as_dict(), args.output)
    return 0 if res.accepted else 1


if __name__ == "__main__":
    sys.exit(main())