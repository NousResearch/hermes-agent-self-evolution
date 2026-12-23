"""Offline replay of a recorded skill holdout verdict. Never calls a model.

Usage:
    python -m evolution.skills.holdout_replay output/<skill>/<timestamp>/
    python -m evolution.skills.holdout_replay output/<skill>/<timestamp>/ --json

Consumes ``holdout_evidence.jsonl`` written by ``evolve_skill --record-holdout``
and recomputes the verdict through the same fitness and aggregation code path
as the live run (``make_skill_metric``, ``_score_holdout``, ``_holdout_verdict``).
Judge dimensions are replayed from the record instead of re-asking a judge;
heuristic and exact scores are recomputed from the recorded responses. When
the run used protected categories, the header pins the rule and dataset digest
and replay re-derives the protected audit and any promotion veto from the
recorded rows and recomputed exact scores.

Exit codes:
    0  the recorded verdict reproduces exactly from the evidence
    1  refused: missing, incomplete, tampered or inconsistent evidence
    3  intact evidence recomputes to a different verdict than metrics.json
"""

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import click
from rich.console import Console

from evolution.core.dataset_builder import EvalExample, task_vote_key
from evolution.core.fitness import FitnessScore, make_skill_metric
from evolution.skills import protected_holdout as ph
from evolution.skills.evolve_skill import (
    EVIDENCE_FILENAME,
    EVIDENCE_SCHEMA,
    EvolutionError,
    _holdout_order,
    _holdout_units,
    _holdout_verdict,
    _score_holdout,
    _sha256,
)

console = Console()

_JUDGE_DIMENSIONS = ("correctness", "procedure_following", "conciseness", "length_penalty")


class ReplayError(ValueError):
    """Evidence is missing, incomplete, tampered or inconsistent; no verdict."""


class VerdictMismatch(ReplayError):
    """Intact evidence recomputes to a different verdict than metrics.json."""


class _ReplayJudge:
    """Return a recorded FitnessScore instead of calling a judge model."""

    def __init__(self, fitness_score):
        self._fitness_score = fitness_score

    def score(self, **kwargs):
        return self._fitness_score


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ReplayError("Duplicate evidence field")
    return obj


def _load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except FileNotFoundError as exc:
        raise ReplayError(f"Missing {path.name} in the run directory") from exc
    except (ValueError, RecursionError) as exc:
        raise ReplayError(f"Unreadable {path.name}") from exc


def _row_score(row):
    try:
        return Fraction(row["score"])
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ReplayError(f"Example {row['example']} arm {row['arm']}: unreadable recorded score") from exc


def _check_row(row, header, metric):
    i, arm = row.get("example"), row.get("arm")
    if type(i) is not int or type(arm) is not int or arm not in (0, 1) or type(row.get("first")) is not bool:
        raise ReplayError("Invalid example/arm/order field in evidence")
    for key in ("task_key", "task_input", "expected_behavior", "response", "response_sha256", "score"):
        if not isinstance(row.get(key), str):
            raise ReplayError(f"Example {i} arm {arm}: missing or non-text {key}")
    if row["response_sha256"] != _sha256(row["response"]):
        raise ReplayError(f"Example {i} arm {arm}: response does not match its recorded hash (truncated or edited)")
    if row["task_key"] != task_vote_key(row["task_input"]):
        raise ReplayError(f"Example {i} arm {arm}: task reference does not match the task text")
    fields = row.get("example_fields")
    if not isinstance(fields, dict) or fields.get("task_input") != row["task_input"] \
            or fields.get("expected_behavior") != row["expected_behavior"]:
        raise ReplayError(f"Example {i} arm {arm}: example fields do not match the recorded task")
    for key in ("difficulty", "category", "source"):
        if not isinstance(fields.get(key), str):
            raise ReplayError(f"Example {i} arm {arm}: missing or non-text example {key}")
    roles = header["models"]["roles"]
    expected_models = {"task": roles["task"]["model"],
                       "judge": roles["judge"]["model"] if metric == "judge" else None}
    if row.get("models") != expected_models:
        raise ReplayError(f"Example {i} arm {arm}: model IDs do not match the run header")
    if metric == "judge":
        judge = row.get("judge")
        if not isinstance(judge, dict) or not isinstance(judge.get("feedback"), str):
            raise ReplayError(f"Example {i} arm {arm}: missing judge dimensions or feedback")
        for key in _JUDGE_DIMENSIONS:
            value = judge.get(key)
            limit = 0.3 if key == "length_penalty" else 1.0
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= limit:
                raise ReplayError(f"Example {i} arm {arm}: invalid recorded judge {key}")
    elif not isinstance(row.get("detail"), dict) or not isinstance(row["detail"].get("feedback"), str):
        raise ReplayError(f"Example {i} arm {arm}: missing score detail")


def _recompute(row, metric):
    """Score one recorded response through the live fitness code path."""
    example = EvalExample(row["task_input"], row["expected_behavior"])
    pred = SimpleNamespace(output=row["response"])
    if metric == "judge":
        judge = row["judge"]
        fitness = FitnessScore(feedback=judge["feedback"], **{k: judge[k] for k in _JUDGE_DIMENSIONS})
        metric_fn = make_skill_metric(_ReplayJudge(fitness), holdout=True)
    else:
        detail = make_skill_metric(None, exact=metric == "exact")(example, pred, pred_name="replay")
        if detail.feedback != row["detail"]["feedback"]:
            raise ReplayError(f"Example {row['example']} arm {row['arm']}: feedback does not reproduce")
        metric_fn = make_skill_metric(None, exact=metric == "exact", holdout=True)
    try:
        score = _score_holdout(lambda **kwargs: pred, [example], metric_fn)[0]
    except (EvolutionError, ValueError) as exc:
        raise ReplayError(f"Example {row['example']} arm {row['arm']}: response does not score ({exc})") from exc
    if score != _row_score(row):
        raise ReplayError(f"Example {row['example']} arm {row['arm']}: recorded score does not reproduce "
                          "from the response and judge record")
    return score


def _check_protected(header, metrics, by_example, unit_ids, scores, n):
    """Verify the protected-row audit against the evidence; return whether it vetoes."""
    cfg = header.get("protected")
    audit = metrics.get("protected_holdout")
    if cfg is None:
        if audit is not None:
            raise VerdictMismatch("metrics.json claims a protected-row audit the evidence did not record")
        return False
    try:
        rule = ph.ProtectedRule.build(cfg.get("categories"), cfg.get("pass_threshold"), cfg.get("min_units"))
    except ValueError as exc:
        raise ReplayError(f"Invalid protected rule in the evidence header ({exc})") from exc
    if rule is None:
        raise ReplayError("Invalid protected rule in the evidence header")
    if not isinstance(audit, dict) or not isinstance(audit.get("rows"), list):
        raise VerdictMismatch("metrics.json has no protected-row verdict audit to replay")
    if audit.get("pass_threshold") != rule.pass_threshold or audit.get("min_units") != rule.min_units:
        raise VerdictMismatch("Protected audit rule does not match the evidence header")
    if audit.get("dataset_digest") != header.get("protected_dataset_digest"):
        raise VerdictMismatch("Protected audit dataset digest does not match the evidence header")
    bar = Fraction(str(rule.pass_threshold))
    totals = {name: {"rows": 0, "units": set(), "passing_units": set(), "passing_rows": 0, "regressed_rows": 0}
              for name in rule.categories}
    seen = set()
    for r in audit["rows"]:
        if not isinstance(r, dict):
            raise ReplayError("Expected one protected audit object per row")
        case = r.get("case")
        if type(case) is not int or not 1 <= case <= n or case in seen:
            raise ReplayError("Invalid or duplicate case in the protected audit")
        seen.add(case)
        a, b = by_example[(case - 1, 0)], by_example[(case - 1, 1)]
        fields = a["example_fields"]
        if fields != b["example_fields"]:
            raise ReplayError(f"Example {case - 1}: arms disagree on the example fields")
        category = fields["category"]
        if r.get("category") != category or category not in totals:
            raise VerdictMismatch(f"Case {case}: protected audit category does not match the evidence")
        if r.get("ref") != ph.row_ref(EvalExample.from_dict(fields)):
            raise VerdictMismatch(f"Case {case}: protected row reference does not match the evidence")
        before, after = scores[0][case - 1] >= bar, scores[1][case - 1] >= bar
        if r.get("baseline_passed") is not before or r.get("evolved_passed") is not after:
            raise VerdictMismatch(f"Case {case}: protected pass flags differ from the recomputed scores")
        total = totals[category]
        total["rows"] += 1
        total["units"].add(unit_ids[case - 1])
        if before:
            total["passing_units"].add(unit_ids[case - 1])
            total["passing_rows"] += 1
            total["regressed_rows"] += not after
    expected = {i + 1 for i in range(n) if by_example[(i, 0)]["example_fields"]["category"] in totals}
    if seen != expected:
        raise ReplayError("Protected audit does not cover every protected evidence row")
    categories = {
        name: {"rows": t["rows"], "units": len(t["units"]),
               "baseline_passing_rows": t["passing_rows"],
               "baseline_passing_units": len(t["passing_units"]),
               "regressed_rows": t["regressed_rows"],
               "covered": len(t["passing_units"]) >= rule.min_units}
        for name, t in totals.items()
    }
    if audit.get("categories") != categories:
        raise VerdictMismatch("Recomputed protected categories differ from metrics.json")
    if any(c["regressed_rows"] for c in categories.values()):
        verdict = ph.REGRESSION
    elif not all(c["covered"] for c in categories.values()):
        verdict = ph.INSUFFICIENT
    else:
        verdict = ph.PASSED
    if audit.get("verdict") != verdict:
        raise VerdictMismatch("Recomputed protected verdict differs from metrics.json")
    return verdict != ph.PASSED


def replay(run_dir: Path) -> dict:
    """Verify the evidence and reproduce the recorded verdict, or raise."""
    metrics = _load_json(run_dir / "metrics.json")
    block = metrics.get("holdout_evidence")
    if not isinstance(block, dict):
        raise ReplayError("Run recorded no holdout evidence; re-run with --record-holdout")
    if block.get("complete") is not True:
        raise ReplayError("Evidence is incomplete (cap hit or interrupted holdout); no verdict to replay")
    try:
        raw = (run_dir / EVIDENCE_FILENAME).read_bytes()
    except OSError as exc:
        raise ReplayError("Evidence file is missing") from exc
    if hashlib.sha256(raw).hexdigest() != block.get("sha256") or len(raw) != block.get("bytes"):
        raise ReplayError("Evidence digest mismatch: the file changed after the run "
                          "(edited score, deleted row or truncated response)")
    try:
        records = [json.loads(line, object_pairs_hook=_unique_object)
                   for line in raw.decode("utf-8").split("\n") if line.strip()]
    except (ValueError, RecursionError, UnicodeDecodeError) as exc:
        raise ReplayError("Unreadable evidence file") from exc
    if not records or not isinstance(records[0], dict) or records[0].get("record") != "header":
        raise ReplayError("Evidence has no header record")
    header, rows = records[0], records[1:]
    if header.get("schema") != EVIDENCE_SCHEMA:
        raise ReplayError("Unsupported evidence schema version")
    for key in ("seed", "timestamp", "trial_id", "baseline_sha256", "evolved_sha256",
                "models", "holdout_examples"):
        if header.get(key) != metrics.get(key):
            raise ReplayError(f"Evidence header {key} does not match metrics.json")
    metric = header.get("metric")
    if metric != metrics.get("fitness"):
        raise ReplayError("Evidence header metric does not match metrics.json")
    if metric not in ("judge", "heuristic", "exact") or type(header.get("seed")) is not int:
        raise ReplayError("Invalid fitness or seed in the evidence header")
    alpha = header.get("alpha")
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ReplayError("Invalid significance alpha in the evidence header")
    n = metrics.get("holdout_examples")
    if type(n) is not int or n < 1:
        raise ReplayError("metrics.json has no valid holdout_examples count")
    if len(rows) != 2 * n or block.get("rows") != len(rows):
        raise ReplayError("Evidence row count does not match the recorded holdout (deleted or extra rows)")

    by_example = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ReplayError("Expected one evidence object per line")
        if type(row.get("example")) is not int or type(row.get("arm")) is not int:
            raise ReplayError("Invalid example/arm index in evidence")
        key = (row["example"], row["arm"])
        if key in by_example:
            raise ReplayError("Duplicate evidence row")
        by_example[key] = row
    if set(by_example) != {(i, arm) for i in range(n) for arm in (0, 1)}:
        raise ReplayError("Missing or unexpected example/arm rows")

    unit_ids, order, scores = [], [], ([], [])
    for i in range(n):
        pair = by_example[(i, 0)], by_example[(i, 1)]
        for row in pair:
            _check_row(row, header, metric)
        a, b = pair
        if type(a.get("unit")) is not int or type(b.get("unit")) is not int or a["unit"] != b["unit"]:
            raise ReplayError(f"Example {i}: arms disagree on the inference unit")
        if a["task_input"] != b["task_input"] or a["expected_behavior"] != b["expected_behavior"]:
            raise ReplayError(f"Example {i}: arms disagree on the task or rubric")
        if a["example_fields"] != b["example_fields"]:
            raise ReplayError(f"Example {i}: arms disagree on the example fields")
        if a["first"] == b["first"]:
            raise ReplayError(f"Example {i}: arm order flags are inconsistent")
        unit_ids.append(a["unit"])
        order.append(0 if a["first"] else 1)
        for arm, row in enumerate(pair):
            scores[arm].append(_recompute(row, metric))
    # Reconstruct the producer's independent votes, not just their numbering.
    examples = []
    for i in range(n):
        fields = by_example[(i, 0)]["example_fields"]
        if not isinstance(fields.get("group", ""), str):
            raise ReplayError("Invalid conversation group for inference unit")
        examples.append(EvalExample(fields["task_input"], fields["expected_behavior"],
                                    group=fields.get("group", "")))
    try:
        keys = _holdout_units(SimpleNamespace(train=[], val=[], holdout=examples))
    except EvolutionError as exc:
        raise ReplayError(str(exc)) from exc
    indices = {}
    if unit_ids != [indices.setdefault(key, len(indices)) for key in keys]:
        raise ReplayError("Inference units do not match the recorded conversation groups")
    expected_order = _holdout_order(unit_ids, header["seed"])
    if order != [expected_order[u] for u in unit_ids] or order != metrics.get("holdout_first_arm"):
        if "holdout_first_arm" not in metrics:
            raise ReplayError("metrics.json recorded no holdout verdict fields (the run ended before a verdict, "
                              "e.g. source_changed); arm order cannot be verified against the run")
        raise ReplayError("Arm order does not reproduce from the recorded seed")

    vetoed = _check_protected(header, metrics, by_example, unit_ids, scores, n)
    verdict = _holdout_verdict(unit_ids, scores[0], scores[1], seed=header["seed"], alpha=alpha,
                               metric=metric)
    status = "not_improved"
    if verdict["significant"]:
        status = "protected_veto" if vetoed else ("improved" if metric != "heuristic" else "proxy_gain")
    checks = {
        "baseline_scores": verdict["baseline_scores"], "evolved_scores": verdict["evolved_scores"],
        "baseline_unit_scores": verdict["baseline_unit_scores"], "evolved_unit_scores": verdict["evolved_unit_scores"],
        "baseline_score": verdict["baseline_score"], "evolved_score": verdict["evolved_score"],
        "improvement": verdict["improvement"], "p_value": verdict["p_value"],
        "holdout_units": len(set(unit_ids)), "status": status,
    }
    if metric == "judge":
        checks["judge_unit_ratios"] = verdict["judge_unit_ratios"]
    if metric == "heuristic":
        checks["heuristic_unit_ratios"] = verdict["heuristic_unit_ratios"]
        checks["heuristic_exact_max_n"] = verdict["heuristic_exact_max_n"]
        checks["heuristic_histogram"] = verdict["heuristic_histogram"]
    for key, value in checks.items():
        if metrics.get(key) != value:
            raise VerdictMismatch(f"Recomputed {key} differs from metrics.json")
    return {"replayed": True, "examples": n, "rows": len(rows), "units": len(set(unit_ids)),
            "fitness": metric, "status": status,
            "baseline_score": verdict["baseline_score"], "evolved_score": verdict["evolved_score"],
            "improvement": verdict["improvement"], "p_value": verdict["p_value"],
            "models": header["models"]}


@click.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print the full replay report as JSON")
def main(run_dir, as_json):
    """Recompute a recorded holdout verdict offline; refuses tampered evidence."""
    try:
        report = replay(run_dir)
    except VerdictMismatch as exc:
        console.print(f"[red]✗ {exc}[/red]")
        sys.exit(3)
    except ReplayError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        sys.exit(1)
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        console.print(f"[green]✓ Verdict reproduced[/green] ({report['rows']} rows, {report['units']} votes)")
        console.print(f"  {report['status']}: baseline {report['baseline_score']:.3f} -> "
                      f"evolved {report['evolved_score']:.3f} "
                      f"({report['improvement']:+.3f}, p={report['p_value']:.3f})")
    sys.exit(0)


if __name__ == "__main__":
    main()