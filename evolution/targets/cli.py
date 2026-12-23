"""CLI: evolve one tool description or prompt section against a frozen suite.

    python -m evolution.targets.cli SUITE.json [--mode offline|live] [--out DIR]

Offline (default) uses the deterministic lexical policy and term proposer: no
network, reproducible. Live mode requires ``--task-model`` and
``--reflection-model`` (LiteLLM model strings) and makes real LM calls.

Exit codes: 0 improved, 1 no deployable improvement, 2 invalid suite /
incomplete evaluation. Output: ``report.json`` (+ ``candidate.txt`` only when
improved) in ``--out``. Nothing is written into hermes-agent.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from evolution.targets.contract import ContractError, load_suite, make_splits
from evolution.targets.gate import INVALID, _gate
from evolution.targets.policy import LexicalPolicy, PolicyError
from evolution.targets.search import COMPONENT, LMProposer, TermFeedbackProposer, _search, _select, iteration_reserve
from evolution.targets.source import SourceError, extract_text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evolution.targets.cli", description=__doc__.splitlines()[0])
    p.add_argument("suite", type=Path)
    p.add_argument("--mode", choices=("offline", "live"), default="offline")
    p.add_argument("--from-source", metavar="PATH:SYMBOL",
                   help="read the baseline text from hermes-agent source (AST, read-only)")
    p.add_argument("--max-metric-calls", type=int, default=200)
    p.add_argument("--seed", type=int, default=None, help="override the suite's split/search seed")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--task-model")
    p.add_argument("--direct", action="store_true", help="live: one exact-label LM invocation per decision")
    p.add_argument("--direct-max-tokens", type=int, help="live --direct: generation cap including reasoning (default 24)")
    p.add_argument("--served-task-model", help="live: exact task ID expected in every response")
    p.add_argument("--served-reflection-model", help="live: exact reflection ID expected in every response")
    p.add_argument("--reflection-model")
    p.add_argument("--reflection-max-tokens", type=int,
                   help=f"live: output budget per proposal including reasoning (default {LMProposer.DEFAULT_MAX_TOKENS})")
    return p


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not 0 < args.alpha < 1 or args.max_metric_calls <= 0:
            raise ContractError("invalid alpha or budget")
        suite = load_suite(args.suite)
        if args.from_source:
            path, _, symbol = args.from_source.rpartition(":")
            suite.target.text = extract_text(Path(path), symbol)
            from evolution.targets.contract import validate_suite
            validate_suite(suite)
        if args.seed is not None:
            suite.seed = args.seed
        splits = make_splits(suite)
        minimum = len(splits.val) + iteration_reserve(len(splits.train), len(splits.val))
        if args.max_metric_calls < minimum:
            raise ContractError(
                f"Budget of {args.max_metric_calls} cannot cover baseline validation and one search iteration. "
                f"Use --max-metric-calls {minimum} or higher for this split."
            )
    except (ValueError, TypeError, AttributeError, SourceError, OSError) as exc:
        print(json.dumps({"decision": "invalid", "error": str(exc)}))
        return INVALID

    for pin in (args.served_task_model, args.served_reflection_model):
        if pin is not None and (args.mode != "live" or not pin.strip()):
            print(json.dumps({"decision": "invalid", "error": "model pins require live mode and a model ID"}))
            return INVALID
    if args.direct and args.mode != "live":
        print(json.dumps({"decision": "invalid", "error": "--direct requires --mode live"}))
        return INVALID
    if args.direct_max_tokens is not None and (not args.direct or args.direct_max_tokens < 1):
        print(json.dumps({"decision": "invalid", "error": "--direct-max-tokens requires --direct and a positive count"}))
        return INVALID
    if args.reflection_max_tokens is not None and (args.mode != "live" or args.reflection_max_tokens < 1):
        print(json.dumps({"decision": "invalid", "error": "--reflection-max-tokens requires live mode and a positive count"}))
        return INVALID
    if args.mode == "live":
        if not (args.task_model and args.reflection_model):
            print(json.dumps({"decision": "invalid", "error": "live mode needs --task-model and --reflection-model"}))
            return INVALID
        import dspy

        from evolution.targets.policy import DSPyPolicy, DirectPolicy, verify_model

        class CheckedLM(dspy.LM):
            # Check each normalized response before the adapter can parse or retry it.
            def __init__(self, model, role, pin, **kwargs):
                super().__init__(model, **kwargs)
                self.role = role
                self.expected = pin or model.split("/", 1)[-1]
                self.checked = 0

            def __call__(self, *args, **kwargs):
                response = super().__call__(*args, **kwargs)
                verify_model(response, self.expected, self.role)
                if response.finish_reason != "stop":
                    raise PolicyError(f"incomplete {self.role} response")
                self.checked += 1
                return response

        if args.direct:
            lm = dspy.LM(args.task_model, timeout=60, num_retries=0, cache=False)
            policy = DirectPolicy(lm, max_tokens=args.direct_max_tokens or 24, served_model=args.served_task_model)
        else:
            lm = CheckedLM(args.task_model, "task", args.served_task_model, temperature=0.0, timeout=60)
            policy = DSPyPolicy(lm)
        reflection = CheckedLM(args.reflection_model, "reflection", args.served_reflection_model, timeout=120)
        reflection_limit = args.reflection_max_tokens or LMProposer.DEFAULT_MAX_TOKENS
        proposer = LMProposer(reflection, max_tokens=reflection_limit)
    else:
        policy, proposer = LexicalPolicy(), TermFeedbackProposer()

    out = args.out
    try:
        if out:
            out.mkdir(parents=True, exist_ok=False)
        search, result = _search(suite, policy, proposer, splits.train, splits.val,
                                 max_metric_calls=args.max_metric_calls, seed=suite.seed,
                                 run_dir=(out / "gepa") if out else None)

        def repick(rivals):
            search["selected_idx"] = idx = _select(result, splits.val, rivals)[0]
            return result.candidates[idx][COMPONENT]

        report = _gate(suite, splits, policy, search["best_text"], alpha=args.alpha,
                       repick=repick if suite.required_variants is not None else None)
    except (PolicyError, OSError, UnicodeError, ContractError) as exc:
        print(json.dumps({"decision": "incomplete", "error": str(exc)}))
        return INVALID

    doc = {"target": suite.target.name, "kind": suite.target.kind, "mode": args.mode,
           "policy": policy.name, "search": {k: v for k, v in search.items() if k != "best_text"},
           **report.to_dict()}
    if args.mode == "live":
        doc["reflection_max_tokens"] = reflection_limit
        doc["requested_models"] = {"task": args.task_model, "reflection": args.reflection_model}
        doc["verified_task_model"] = policy.served_model if args.direct else lm.expected
        doc["verified_reflection_model"] = reflection.expected if reflection.checked else None
    if args.direct:
        doc["direct_max_tokens"] = args.direct_max_tokens or 24
    if out:
        try:
            # Publish only complete files. The report is the final commit marker.
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                staged = Path(tmp)
                candidate = staged / "candidate.txt"
                if report.decision == "improved":
                    candidate.write_text(report.evolved_text + "\n", encoding="utf-8")
                result = staged / "report.json"
                result.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
                if report.decision == "improved":
                    candidate.replace(out / candidate.name)
                result.replace(out / result.name)
        except (OSError, UnicodeError) as exc:
            print(json.dumps({"decision": "incomplete", "error": f"could not save results: {exc}"}))
            return INVALID
    print(json.dumps(doc, indent=2))
    return report.exit_code


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()