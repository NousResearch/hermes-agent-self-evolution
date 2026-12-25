"""Command line interface: python -m evolution.verification <command>.

Exit codes: 0 accepted or done, 1 rejected by policy, 2 integrity failure.
All inputs are local files and are read as data, never executed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from evolution.verification import harness
from evolution.verification.arxiv import VerificationError, load_papers, papers_json


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _finite(text):
    value = float(text)
    if value - value:  # NaN, Infinity or an overflowing number
        raise ValueError("non-finite JSON number")
    return value


def _read(path) -> dict:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except ValueError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON in {path} must be an object")
    return data


def _write(path, value, *, exclusive=False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, sort_keys=True) + "\n"
    mode = "x" if exclusive else "w"
    with open(path, mode, encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as fh:
        fh.write(data)


def _eval_args(a):
    return (_read(a.manifest), _read(a.sealed), _read(a.freeze),
            Path(a.control).read_bytes(), Path(a.candidate).read_bytes(),
            _read(a.control_responses), _read(a.candidate_responses))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m evolution.verification", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("facts", help="convert a saved arXiv Atom response to a fact list")
    f.add_argument("atom")
    f.add_argument("--out", required=True)

    s = sub.add_parser("seal", help="split papers and seal the hidden set")
    s.add_argument("facts")
    s.add_argument("--manifest", required=True, help="public manifest (visible tasks)")
    s.add_argument("--sealed", required=True, help="hidden answers; keep outside the candidate workspace")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--preserve-primary", action="store_true",
                   help="reject any lost primary answer, even within an improved paper")
    s.add_argument("--hidden-fraction", type=float, default=1 / 3)

    q = sub.add_parser("questions", help="release hidden questions (no answers)")
    q.add_argument("--manifest", required=True)
    q.add_argument("--sealed", required=True)
    q.add_argument("--out", required=True)
    for key in ("freeze", "control", "candidate"):
        q.add_argument("--" + key, required=True)

    z = sub.add_parser("freeze", help="record control and candidate digests")
    z.add_argument("--manifest", required=True)
    z.add_argument("--control", required=True)
    z.add_argument("--candidate", required=True)
    z.add_argument("--out", required=True)

    for name in ("evaluate", "replay"):
        e = sub.add_parser(name)
        for opt in ("manifest", "sealed", "freeze", "control", "candidate",
                    "control-responses", "candidate-responses"):
            e.add_argument(f"--{opt}", required=True)
        if name == "evaluate":
            e.add_argument("--out", required=True)
        else:
            e.add_argument("--verdict", required=True)

    batch = sub.add_parser("batch-payback", help="charge setup against distinct matched grades")
    batch.add_argument("panel")
    order = sub.add_parser("select-order", help="screen pytest orders before timing")
    order.add_argument("panel")
    pay = sub.add_parser("order-payback", help="screen a timed shortlist against its discovery cost")
    pay.add_argument("panel")
    pay.add_argument("--sweeps", type=int, required=True)
    budget = sub.add_parser("generation-budget", help="screen artifact generation before spending")
    budget.add_argument("panel")
    order3 = sub.add_parser("three-arm-order", help="check direct contrasts under pair-specific carryover")
    order3.add_argument("panel")
    gain = sub.add_parser("paired-gain", help="bound a development pilot's paired gain, keeping unscored arms")
    gain.add_argument("verdict", help="output of the blinded pilot gate")
    gain.add_argument("--plan", required=True, help="roster and contrast fixed before the run")
    gain.add_argument("--plan-sha256", required=True, help="plan digest recorded before the run")
    matched = sub.add_parser("matched-baselines", help="hold an edit that does not beat no skill, current and handwritten")
    matched.add_argument("results", help="scored rows for all four arms")
    matched.add_argument("--plan", required=True, help="arms and roster fixed before scoring")
    matched.add_argument("--plan-sha256", required=True, help="plan digest recorded before scoring")
    matched.add_argument("--gate", required=True, help="metrics.json from the evolve_skill run")
    matched.add_argument("--old-repeat", help="second run of the current skill; reports recoveries and regressions beyond its noise")
    placebo = sub.add_parser("content-placebo", help="hold a learned skill whose gain other text could explain")
    placebo.add_argument("results", help="scored attempts for all four arms")
    placebo.add_argument("--plan", required=True, help="arms, roster and budget fixed before scoring")
    placebo.add_argument("--plan-sha256", required=True, help="plan digest recorded before scoring")
    placebo.add_argument("--texts", required=True, help="learned, unrelated and reminder bodies")
    placebo.add_argument("--matched-plan", required=True, help="plan of the earlier matched-baselines run")
    placebo.add_argument("--matched", required=True, help="output of that run")
    placebo.add_argument("--attempts", help="attempt ledger; required when the plan sets attempt_ledger")
    queue = sub.add_parser("queue-outcome", help="compare what two gates ship from the same ordered queues")
    queue.add_argument("traces", help="recorded decisions of both gates")
    queue.add_argument("--labels", required=True, help="independent outcome of every proposal")
    queue.add_argument("--plan", required=True, help="queues, budget and thresholds fixed before the run")
    queue.add_argument("--plan-sha256", required=True, help="plan digest recorded before the run")
    queue.add_argument("--order-weights", help="named proposal weights; adds exact results for other arrival orders")
    moved = sub.add_parser("compaction-cost", help="net modelled input cost when smaller requests move compaction")
    moved.add_argument("plan", help="arms, prices and sessions fixed before scoring")
    moved.add_argument("ledgers", nargs="+", help="JSON Lines run ledgers, plain or gzip")
    moved.add_argument("--sha256", required=True, help="plan digest recorded before scoring")
    cache = sub.add_parser("cache-sensitivity", help="stress-test a cost comparison for cache carryover")
    cache.add_argument("panel")
    paired = sub.add_parser("paired-requests", help="check matched tool-result prompt measurements")
    paired.add_argument("panel")
    timing = sub.add_parser("instruction-timing", help="check prerequisites before tool batches")
    timing.add_argument("panel")
    delivery = sub.add_parser("instruction-delivery", help="check exact skill delivery for one decision")
    delivery.add_argument("ledger")
    delivery.add_argument("capture")
    delivery.add_argument("--sha256", required=True)
    divergence = sub.add_parser("action-divergence", help="locate the first changed tool batch")
    divergence.add_argument("panel")
    fresh = sub.add_parser("pytest-freshness", help="compare declared inputs with a fresh collection")
    fresh.add_argument("report")
    fresh.add_argument("collection")
    scope = sub.add_parser("scope-evidence", help="check test coverage and pipeline exit evidence")
    scope.add_argument("panel")
    repair = sub.add_parser("repair-outcome", help="check a covered red control and its proposed fix")
    repair.add_argument("panel")
    repair.add_argument("--resource-contract", help="frozen shared-work cases and CPU/RSS limits")
    faults = sub.add_parser("fault-panel", help="screen a suite against frozen fault sources")
    faults.add_argument("manifest")
    faults.add_argument("panel")
    parity = sub.add_parser("environment-parity", help="check scratch probes and same-action replays")
    parity.add_argument("panel")
    shared = sub.add_parser("shared-decision", help="reconcile shared first requests with standalone arms")
    shared.add_argument("panel")
    ceiling = sub.add_parser("decision-ceiling", help="detect conflicting labels for identical observations")
    ceiling.add_argument("panel")
    sub.add_parser("nested-dispatch", help="verify named nested calls per session cell").add_argument("panel")
    sub.add_parser("intent-invariance", help="check runtime reminders against human intent").add_argument("panel")
    joint = sub.add_parser("all-routes", help="screen a candidate required to pass on every model")
    joint.add_argument("plan")
    joint.add_argument("evidence")
    joint.add_argument("--sha256", required=True)
    contract = sub.add_parser("dispatch-contract", help="check handler effects against pinned expectations")
    contract.add_argument("plan")
    contract.add_argument("evidence")
    contract.add_argument("--sha256", required=True)
    union = sub.add_parser("union-grades", help="derive proposal grades from shared build checks")
    union.add_argument("plan")
    union.add_argument("builds")
    bounds_parser = sub.add_parser("selection-bounds", help="bound shortlist gains with incomplete grading")
    bounds_parser.add_argument("plan")
    bounds_parser.add_argument("observed")
    bounds_parser.add_argument("--sha256", required=True)
    bounds_parser.add_argument("--next", action="store_true", help="suggest a grade to narrow undecided bounds")
    pair = sub.add_parser("patch-union", help="screen a joint repair against both parents and base")
    pair.add_argument("panel")
    for comparison in (pair, union):
        comparison.add_argument("--require-complete-gain", action="store_true",
                            help="also require additional fully passing cases over each comparator")
    sub.add_parser("interaction-plan", help="plan which edits to test together from declared footprints").add_argument("panel")
    sub.add_parser("replace-plan", help="plan which search-replace edits to test together").add_argument("panel")
    collisions = sub.add_parser("outcome-collisions", help="compare lost outcome distinctions on paired cases")
    collisions.add_argument("panel")
    lifecycle = sub.add_parser("kernel-lifecycle", help="check child state, isolation and disposal")
    lifecycle.add_argument("panel")
    stop = sub.add_parser("evidence-stop", help="count tool batches after sufficient evidence arrived")
    stop.add_argument("panel")
    sub.add_parser("futility", help="check if a partial candidate can still meet its cost target").add_argument("panel")
    curve = sub.add_parser("budget-frontier", help="compare verified cases at matched spend ceilings")
    curve.add_argument("panel")
    support = sub.add_parser("decision-support", help="check training coverage for positive outcomes")
    support.add_argument("panel")
    sub.add_parser("choice-transfer", help="audit autonomous control exposure per route").add_argument("panel")
    sub.add_parser("route-support", help="bound exact route versus family coverage").add_argument("panel")
    sub.add_parser("witness-replay", help="audit mined probes on origins and disjoint faults").add_argument("panel")
    sub.add_parser("mechanism-coverage", help="compare two-component repair responses").add_argument("panel")
    sub.add_parser("probe-preservation", help="check detection on a frozen fault panel").add_argument("panel")
    sub.add_parser("transition-coverage", help="compare historical test outcome changes").add_argument("panel")
    sub.add_parser("workload-reach", help="bound observed trial reach before sampling").add_argument("panel")
    sub.add_parser("workload-preflight", help="check planned case counts against target traffic").add_argument("panel")
    sub.add_parser("selector-ceiling", help="test joint hindsight cost and time feasibility").add_argument("panel")
    mix = sub.add_parser("workload-mix", help="stress paired costs under a target workload mix")
    mix.add_argument("panel")
    sub.add_parser("trace-audit", help="compare trace reach with observed failure recall").add_argument("panel")
    sub.add_parser("blind-witness", help="select unlabeled component probes for review").add_argument("panel")
    sub.add_parser("page-coverage", help="reconcile read-only page receipts").add_argument("panel")
    exposure = sub.add_parser("evidence-exposure", help="grade exact source rows shown before and after follow-up calls")
    exposure.add_argument("plan")
    exposure.add_argument("receipts")
    exposure.add_argument("--sha256", required=True)
    a = p.parse_args(argv)
    try:
        if a.cmd == "three-arm-order":
            from .three_arm_order import audit
            report = audit(_read(a.panel))
            print(json.dumps(report, sort_keys=True))
            return 0 if report["robust"] else 1
        if a.cmd == "paired-gain":
            from hashlib import sha256
            from .paired_gain import bound
            raw = {"plan": Path(a.plan).read_bytes(), "verdict": Path(a.verdict).read_bytes()}
            digests = {f"{k}_sha256": sha256(v).hexdigest() for k, v in raw.items()}
            if digests["plan_sha256"] != a.plan_sha256:
                raise ValueError("plan digest mismatch")
            try:
                data = {k: json.loads(v, object_pairs_hook=_unique) for k, v in raw.items()}
            except RecursionError as exc:
                raise ValueError("JSON is nested too deeply") from exc
            print(json.dumps({**bound(**data), **digests}, sort_keys=True))
            return 0
        if a.cmd == "matched-baselines":
            from hashlib import sha256
            from .matched_baselines import compare
            raw = {k: Path(getattr(a, k)).read_bytes() for k in ("plan", "results", "gate")}
            if a.old_repeat is not None:
                raw["repeat"] = Path(a.old_repeat).read_bytes()
            digests = {f"{k}_sha256": sha256(v).hexdigest() for k, v in raw.items()}
            if digests["plan_sha256"] != a.plan_sha256:
                raise ValueError("plan digest mismatch")
            try:
                data = {k: json.loads(v, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite) for k, v in raw.items()}
            except RecursionError as exc:
                raise ValueError("JSON is nested too deeply") from exc
            result = compare(**data)
            if digests["gate_sha256"] != data["plan"]["gate_sha256"]:
                raise ValueError("gate report digest mismatch")
            print(json.dumps({**result, **digests}, sort_keys=True))
            return int(result["decision"] != "clears")
        if a.cmd == "content-placebo":
            from hashlib import sha256
            from .content_placebo import compare as compare_placebo
            raw = {k: Path(getattr(a, k)).read_bytes() for k in ("plan", "texts", "results", "matched_plan", "matched")}
            digests = {f"{k}_sha256": sha256(v).hexdigest() for k, v in raw.items()}
            if digests["plan_sha256"] != a.plan_sha256:
                raise ValueError("plan digest mismatch")
            try:
                data = {k: json.loads(v, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite) for k, v in raw.items()}
            except RecursionError as exc:
                raise ValueError("JSON is nested too deeply") from exc
            if a.attempts:
                from .attempt_ledger import read as read_attempts
                ledger = Path(a.attempts).read_bytes()
                digests["attempts_sha256"] = sha256(ledger).hexdigest()
                data["recorded"] = read_attempts(ledger, data["plan"], a.plan_sha256)
            result = compare_placebo(**data)
            if digests["matched_sha256"] != data["plan"]["matched_sha256"]:
                raise ValueError("matched report digest mismatch")
            if data["matched"].get("plan_sha256") != digests["matched_plan_sha256"]:
                raise ValueError("matched report used another plan")
            print(json.dumps({**result, **digests}, sort_keys=True))
            return int(result["decision"] != "content_supported")
        if a.cmd == "queue-outcome":
            from hashlib import sha256
            from .queue_outcome import evaluate
            names = ("plan", "traces", "labels") + (("order_weights",) if a.order_weights else ())
            raw = {k: Path(getattr(a, k)).read_bytes() for k in names}
            digests = {f"{k}_sha256": sha256(v).hexdigest() for k, v in raw.items()}
            if digests["plan_sha256"] != a.plan_sha256:
                raise ValueError("plan digest mismatch")
            try:
                data = {k: json.loads(v, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite) for k, v in raw.items()}
            except RecursionError as exc:
                raise ValueError("JSON is nested too deeply") from exc
            weights = data.pop("order_weights", None)
            result = evaluate(**data)
            if digests["labels_sha256"] != data["plan"]["labels_sha256"]:
                raise ValueError("outcome labels digest mismatch")
            if a.order_weights:
                from .queue_order import order_sensitivity
                result["order"] = order_sensitivity(**data, weights=weights)
            print(json.dumps({**result, **digests}, sort_keys=True, allow_nan=False))
            return 1  # Descriptive replay never grants promotion.
        if a.cmd == "instruction-delivery":
            from hashlib import sha256
            from .instruction_delivery import verify
            raw = Path(a.ledger).read_bytes()
            if sha256(raw).hexdigest() != a.sha256:
                raise ValueError("dispatch ledger digest mismatch")
            result = verify(json.loads(raw, object_pairs_hook=_unique), _read(a.capture))
            print(json.dumps(result, sort_keys=True))
            return int(result["decision"] == "hold")
        if a.cmd == "trace-audit":
            from .trace_audit import audit
            result = audit(**_read(a.panel))
            print(json.dumps(result, sort_keys=True))
            return int(result["decision"] == "hold")
        if a.cmd == "blind-witness":
            from .blind_witness import select as select_witnesses
            result = select_witnesses(_read(a.panel))
            print(json.dumps(result, sort_keys=True))
            return int(result["selected"] is None)
        if a.cmd == "pytest-freshness":
            from .pytest_freshness import check
            result = check(_read(a.report), _read(a.collection))
            print(json.dumps(result, sort_keys=True))
            return int(result["decision"] == "hold")
        if a.cmd == "page-coverage":
            from .page_coverage import check
            result = check(**_read(a.panel))
            print(json.dumps(result, sort_keys=True))
            return int(result["decision"] == "hold")
        if a.cmd == "evidence-exposure":
            from hashlib import sha256
            from .evidence_exposure import compare
            raw = Path(a.plan).read_bytes()
            if sha256(raw).hexdigest() != a.sha256:
                raise ValueError("evidence plan digest mismatch")
            result = compare(json.loads(raw, object_pairs_hook=_unique), _read(a.receipts))
            print(json.dumps(result, sort_keys=True))
            return int(result["decision"] == "hold")
        if a.cmd == "compaction-cost":
            from hashlib import sha256
            from .compaction_cost import compare, read_ledger
            raw = Path(a.plan).read_bytes()
            if sha256(raw).hexdigest() != a.sha256:
                raise ValueError("compaction plan digest mismatch")
            result = compare(json.loads(raw, object_pairs_hook=_unique), read_ledger(a.ledgers))
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return int(result["decision"] == "hold")
        if a.cmd == "intent-invariance":
            from .intent_invariance import check
            result = check(_read(a.panel))
            print(json.dumps(result, sort_keys=True))
            return int(bool(result["failed"]))
        if a.cmd == "dispatch-contract":
            from hashlib import sha256
            from .dispatch_contract import compare
            raw = Path(a.plan).read_bytes()
            if sha256(raw).hexdigest() != a.sha256:
                raise ValueError("dispatch plan digest mismatch")
            result = compare(json.loads(raw, object_pairs_hook=_unique), _read(a.evidence), a.sha256)
            print(json.dumps(result, sort_keys=True))
            return int(result["hold"])
        if a.cmd in {"interaction-plan", "replace-plan"}:
            if a.cmd == "interaction-plan":
                from .interaction_plan import plan
            else:
                from .replace_plan import replace_plan as plan
            try:
                panel = _read(a.panel)
            except RecursionError as exc:
                raise ValueError("JSON is nested too deeply") from exc
            print(json.dumps(plan(**panel), sort_keys=True))
            return 0  # A plan was written; nothing was tested or approved.
        if a.cmd == "union-grades":
            from .patch_union import grades
            print(json.dumps(grades(_read(a.plan), _read(a.builds), require_complete_gain=a.require_complete_gain), sort_keys=True))
            return 0
        if a.cmd == "selection-bounds":
            from hashlib import sha256
            from .answer import _unique as plan_keys
            from .selection_bounds import bounds
            raw = Path(a.plan).read_bytes()
            if sha256(raw).hexdigest() != a.sha256:
                raise ValueError("selection plan digest mismatch")
            result = bounds(json.loads(raw.decode("utf-8"), object_pairs_hook=plan_keys), _read(a.observed),
                            suggest=a.next)
            print(json.dumps(result, sort_keys=True))
            return int(result["hold"])
        if a.cmd in ("futility", "all-routes"):
            from decimal import Decimal, InvalidOperation
            from .answer import _unique as unique_pairs
            from .futility import screen
            try:
                if a.cmd == "all-routes":
                    from hashlib import sha256
                    from .futility import all_routes
                    raw = Path(a.plan).read_bytes()
                    if sha256(raw).hexdigest() != a.sha256:
                        raise ValueError("route plan digest mismatch")
                    evidence = json.loads(Path(a.evidence).read_bytes(), object_pairs_hook=_unique, parse_float=Decimal)
                    result = all_routes(json.loads(raw, object_pairs_hook=_unique), evidence, a.sha256)
                else:
                    data = Path(a.panel).read_text(encoding="utf-8")
                    result = screen(**json.loads(data, object_pairs_hook=unique_pairs, parse_float=Decimal))
            except InvalidOperation as exc:
                raise ValueError("invalid receipt decimal") from exc
            print(json.dumps(result, sort_keys=True))
            return int(result["decision"].startswith("stop_"))
        if a.cmd == "batch-payback":
            from .batch_payback import screen
            result = screen(**_read(a.panel))
            print(json.dumps(result, sort_keys=True))
            return int(result["hold"])
        if a.cmd in ("select-order", "order-payback", "generation-budget", "cache-sensitivity", "paired-requests", "instruction-timing", "action-divergence", "scope-evidence", "repair-outcome", "fault-panel", "environment-parity", "shared-decision", "decision-ceiling", "patch-union", "outcome-collisions", "kernel-lifecycle", "nested-dispatch", "evidence-stop", "budget-frontier", "decision-support", "workload-mix", "selector-ceiling"):
            from .order_selection import payback, select

            if a.cmd in ("workload-mix", "selector-ceiling"):
                from decimal import Decimal, InvalidOperation
                from .answer import _unique as mix_keys
                if a.cmd == "selector-ceiling":
                    from .selector_ceiling import screen
                else:
                    from .workload_mix import screen
                try:
                    panel = json.loads(Path(a.panel).read_text(encoding="utf-8"),
                                       object_pairs_hook=mix_keys, parse_float=Decimal)
                except InvalidOperation as exc:
                    raise ValueError("invalid receipt decimal") from exc
                result = screen(**panel)
                print(json.dumps(result, sort_keys=True))
                if a.cmd == "selector-ceiling":
                    return int(result["decision"] != "possible")
                return int(result["hold"])
            panel = _read(a.panel)
            if a.cmd == "patch-union":
                from .patch_union import screen
                result = screen(**panel, require_complete_gain=a.require_complete_gain)
                print(json.dumps(result, sort_keys=True))
                return int(result["hold"])
            if a.cmd == "decision-support":
                from .decision_support import screen
                result = screen(**panel)
                print(json.dumps(result, sort_keys=True))
                return int(result["hold"])
            if a.cmd == "budget-frontier":
                from .evidence_stop import frontier
                result = frontier(**panel)
                print(json.dumps(result, sort_keys=True))
                return int(result["hold"])
            if a.cmd == "evidence-stop":
                from .evidence_stop import report
                print(json.dumps(report(**panel), sort_keys=True))
                return 0
            if a.cmd in ("kernel-lifecycle", "nested-dispatch"):
                if a.cmd == "nested-dispatch":
                    from .nested_dispatch import check
                else:
                    from .kernel_lifecycle import check
                result = check(panel)
                print(json.dumps(result, sort_keys=True))
                return 1 if result["failed"] else 0
            if a.cmd == "outcome-collisions":
                from .outcome_collisions import compare
                result = compare(**panel)
                print(json.dumps(result, sort_keys=True))
                return 1 if result["decision"] == "hold" else 0
            if a.cmd == "decision-ceiling":
                from .decision_ceiling import screen
                result = screen(**panel)
                print(json.dumps(result, sort_keys=True))
                return 1 if result["decision"] == "hold" else 0
            if a.cmd == "shared-decision":
                from .shared_decision import reconcile
                result = reconcile(**panel)
                print(json.dumps(result, sort_keys=True))
                return 1 if result["decision"] == "hold" else 0
            if a.cmd == "environment-parity":
                from .environment_parity import compare
                result = compare(**panel)
                print(json.dumps(result, sort_keys=True))
                return 1 if result["decision"] == "hold" else 0
            if a.cmd == "fault-panel":
                from .repair_outcome import fault_panel
                manifest = _read(a.manifest)
                if set(manifest) != {"required", "reference_sha256", "runtime", "faults"}:
                    raise ValueError("invalid frozen manifest")
                result = fault_panel(**manifest, **panel)
                print(json.dumps(result, sort_keys=True))
                return 1 if result["decision"] == "hold" else 0
            if a.cmd == "repair-outcome":
                from .repair_outcome import compare
                from .repair_resources import screen
                result = compare(**panel)
                if a.resource_contract is not None:
                    from .answer import _unique as contract_keys
                    contract = json.loads(Path(a.resource_contract).read_text(encoding="utf-8"), object_pairs_hook=contract_keys)
                    checks = screen(baseline=panel["baseline"], candidate=panel["candidate"], **contract)
                    result["resources"] = checks
                    if not (checks["correct"] and checks["cpu_ok"] and checks["rss_ok"]):
                        result["decision"] = "hold"
                elif any("resources" in panel[key] for key in ("baseline", "candidate")):
                    raise ValueError("resource evidence requires --resource-contract")
                print(json.dumps(result, sort_keys=True))
                return 0 if result["decision"] == "repair_only" else 1
            if a.cmd == "scope-evidence":
                from .scope_evidence import check
                result = check(**panel)
                print(json.dumps(result, sort_keys=True))
                return 0 if result["decision"] == "scope_only" else 1
            if a.cmd == "action-divergence":
                from .action_divergence import compare
                result = compare(**panel)
                print(json.dumps(result, sort_keys=True))
                return 0 if result["decision"] == "diagnostic_only" else 1
            if a.cmd == "instruction-timing":
                from .instruction_timing import screen
                result = screen(**panel)
                print(json.dumps(result, sort_keys=True))
                return 0 if result["decision"] == "screen_only" else 1
            if a.cmd == "paired-requests":
                from .paired_requests import compare
                result = compare(**panel)
                print(json.dumps(result, sort_keys=True, allow_nan=False))
                return 0 if result["decision"] == "prompt_only" else 1
            if a.cmd == "cache-sensitivity":
                from .economics import cache_sensitivity
                result = cache_sensitivity(**panel)
                print(json.dumps(result, sort_keys=True, allow_nan=False))
                return 0 if result["decision"] == "variant" else 1
            if a.cmd == "generation-budget":
                from .economics import generation_budget
                result = generation_budget(**panel)
                print(json.dumps(result, sort_keys=True, allow_nan=False))
                return 0 if result["decision"] == "feasible" else 1
            if a.cmd == "order-payback":
                result = payback(**panel, sweeps=a.sweeps)
            else:
                result = select(**panel)
            print(json.dumps(result, sort_keys=True))
            return 0 if result["selected"] is not None else 1
        if a.cmd in ("witness-replay", "probe-preservation", "mechanism-coverage", "transition-coverage", "workload-reach",
                     "workload-preflight", "route-support", "choice-transfer"):
            from .answer import _unique as panel_keys
            if a.cmd == "witness-replay":
                from .witness_replay import screen
            elif a.cmd == "probe-preservation":
                from .probe_preservation import screen
            elif a.cmd == "mechanism-coverage":
                from .transition_coverage import mechanisms as screen
            elif a.cmd == "transition-coverage":
                from .transition_coverage import screen
            elif a.cmd == "workload-reach":
                from .workload_reach import screen
            elif a.cmd == "choice-transfer":
                from .choice_transfer import screen
            elif a.cmd == "route-support":
                from .route_support import screen
            else:
                from .workload_preflight import screen
            try:
                panel = json.loads(Path(a.panel).read_text(encoding="utf-8"), object_pairs_hook=panel_keys)
            except RecursionError as exc:
                raise ValueError("workload panel JSON is nested too deeply") from exc
            result = screen(**panel)
            print(json.dumps(result, sort_keys=True))
            return int(result["hold"])
        if a.cmd == "facts":
            _write(a.out, papers_json(load_papers(a.atom)))
            return 0
        if a.cmd == "seal":
            manifest, sealed = harness.seal(load_papers(a.facts), seed=a.seed,
                                            hidden_fraction=a.hidden_fraction, preserve_primary=a.preserve_primary)
            if Path(a.sealed).resolve().parent == Path(a.manifest).resolve().parent:
                raise VerificationError("store the sealed file apart from the manifest")
            _write(a.sealed, sealed, exclusive=True)
            _write(a.manifest, manifest, exclusive=True)
            print(json.dumps({"train": len(manifest["train"]), "val": len(manifest["val"]),
                              "hidden": manifest["hidden"]}))
            return 0
        if a.cmd == "questions":
            manifest = _read(a.manifest)
            if _read(a.freeze) != harness.freeze(manifest, Path(a.control).read_bytes(), Path(a.candidate).read_bytes()):
                raise VerificationError("freeze record mismatch")
            _write(a.out, harness.hidden_questions(manifest, _read(a.sealed)), exclusive=True)
            return 0
        if a.cmd == "freeze":
            _write(a.out, harness.freeze(_read(a.manifest), Path(a.control).read_bytes(),
                                         Path(a.candidate).read_bytes()), exclusive=True)
            return 0
        if a.cmd == "evaluate":
            verdict = harness.evaluate(*_eval_args(a))
            _write(a.out, verdict)
        else:
            verdict = harness.replay(_read(a.verdict), *_eval_args(a))
        summary = {k: verdict[k] for k in ("decision", "reasons", "control_mean", "candidate_mean",
                                           "delta", "p_value", "improved_papers",
                                           "regressed_papers", "regressed_primary_tasks",
                                           "preserve_primary", "verdict_sha256")}
        print(json.dumps(summary))
        return 0 if verdict["decision"] == "accept" else 1
    except (VerificationError, OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2