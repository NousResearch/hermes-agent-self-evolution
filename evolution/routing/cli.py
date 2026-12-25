"""python -m evolution.routing {catalog,check,eval,compare,transfer,benchmark}

Exit codes: 0 ok/accepted, 1 gate rejected (compare) or confirmation refused
(transfer), 2 integrity or usage error.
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
from evolution.routing.evaluate import GatePolicy, _UnboundReplay, calibrate_lexical, evaluate, regression_gate
from evolution.routing.selectors import LexicalSelector, PredictionsSelector
from evolution.routing.transfer import TraceBindingError, TransferError, audit_transfer, read_rows

DEFAULT_DATASET = Path(__file__).with_name("data") / "hermes_public_v1.jsonl"


def _emit(obj, out: Path | None) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(text)


def _input_error(summary: bool, category: str, exc: Exception) -> int:
    """Report an input-stage failure (exit 2).

    In transfer summary mode emit a fixed, explainable category only — never the
    raw exception text, which can echo untrusted IDs, queries or skill names from
    catalog/dataset/candidate/selector loading. Normal mode (and every other
    command) keeps the full diagnostic detail.
    """
    print(f"error: {category if summary else exc}", file=sys.stderr)
    return 2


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
    p = sub.add_parser("transfer", help="four-cell lexical+model audit over two catalog-bound traces")
    common(p)
    sel(p)
    p.add_argument("--candidate", type=Path, required=True, help="JSON {skill: new description}")
    p.add_argument("--pin", help="required held-out digest")
    p.add_argument("--model-original", type=Path, required=True, help="trace bound to the original catalog")
    p.add_argument("--model-candidate", type=Path, required=True, help="trace bound to the edited catalog")
    p.add_argument("--summary-only", action="store_true", help="counts only; omit query IDs and row tables")
    p = sub.add_parser("benchmark", help="ablations + negative controls on the test split")
    common(p)
    p.add_argument("--broaden-skill", default="github")
    args = ap.parse_args(argv)
    # Redact every transfer input-stage failure in summary mode, from the first
    # user-input read (catalog) onward; other commands always keep full detail.
    summary = args.cmd == "transfer" and getattr(args, "summary_only", False)

    try:
        catalog = SkillCatalog.from_skills_dir(args.skills_dir)
    except (OSError, ValueError) as exc:
        return _input_error(summary, "catalog_load_error", exc)
    if not catalog.entries:
        msg = "catalog_empty" if summary else f"no SKILL.md with a name under {args.skills_dir}"
        print(f"error: {msg}", file=sys.stderr)
        return 2
    if args.cmd == "catalog":
        _emit({"skills": len(catalog.entries), "tokens": catalog.token_cost, "digest": catalog.digest(),
               "families": catalog.families()}, args.output)
        return 0
    try:
        dataset = RoutingDataset.load(args.dataset)
    except (OSError, ValueError) as exc:
        return _input_error(summary, "dataset_load_error", exc)

    if args.cmd == "check":
        rep = check_integrity(dataset, catalog, blind=not args.no_blind)
        _emit({**rep.as_dict(), "test_digest": dataset.split("test").digest()}, args.output)
        return 0 if rep.ok else 2
    rep = check_integrity(dataset, catalog)
    if not rep.ok:
        if summary:
            # Summary mode: category and counts only, never raw error strings (IDs).
            _emit({"error": "dataset integrity failed", "ok": False,
                   "error_count": len(rep.errors), "warning_count": len(rep.warnings)}, args.output)
        else:
            _emit({"error": "dataset integrity failed", **rep.as_dict()}, args.output)
        return 2
    if args.cmd == "benchmark":
        _emit(run_benchmark(catalog, dataset, args.broaden_skill), args.output)
        return 0

    if args.cmd in ('compare', 'transfer') and (args.predictions or args.split != 'test' or not args.pin):
        print(f'{args.cmd} requires --pin and test; a single prediction file cannot represent both arms', file=sys.stderr)
        return 2
    try:
        selector = _selector(args, catalog, dataset)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return _input_error(summary, "selector_error", exc)
    split = dataset.split(args.split)
    if not split.examples:
        msg = "empty_split" if summary else f"split {args.split!r} is empty"
        print(f"error: {msg}", file=sys.stderr)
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
    # compare / transfer
    try:
        descs = json.loads(args.candidate.read_text())
        if not isinstance(descs, dict) or not all(isinstance(v, str) for v in descs.values()):
            raise ValueError("candidate must be a JSON object of {skill: description}")
        candidate = catalog.with_descriptions(descs)
    except (OSError, ValueError) as exc:
        return _input_error(summary, "candidate_error", exc)
    if args.cmd == 'transfer':
        try:
            with args.model_original.open(encoding='utf-8') as fh:
                original_rows = list(read_rows(fh))
            with args.model_candidate.open(encoding='utf-8') as fh:
                candidate_rows = list(read_rows(fh))
            report = audit_transfer(split, catalog, candidate, selector, original_rows, candidate_rows,
                                    pinned_digest=args.pin, summary_only=summary)
        except TraceBindingError as exc:
            located = f"{exc.arm} row {exc.index}: {exc.code}" if exc.index else f"{exc.arm}: {exc.code}"
            print(f"error: {located if summary else exc.detail}", file=sys.stderr)
            return 2
        except _UnboundReplay as exc:
            print(f"error: {'single replay rejected for the lexical arm' if summary else exc}", file=sys.stderr)
            return 2
        except TransferError as exc:
            print(f"error: {exc.code if summary else exc.detail}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as exc:
            print(f"error: {'transfer input error' if summary else exc}", file=sys.stderr)
            return 2
        _emit(report.as_dict(), args.output)
        return 0 if report.confirmatory else 1
    policy = GatePolicy(require_split=args.split, max_token_increase=args.max_token_increase)
    res = regression_gate(dataset, catalog, candidate, selector, policy, pinned_digest=args.pin,
                          baseline_execution=args.baseline_execution,
                          candidate_execution=args.candidate_execution, check_reverse=args.check_reverse)
    _emit(res.as_dict(), args.output)
    return 0 if res.accepted else 1


if __name__ == "__main__":
    sys.exit(main())