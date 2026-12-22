"""Offline replay of a recorded skill holdout verdict. Never calls a model.

Usage:
    python -m evolution.skills.holdout_replay output/<skill>/<timestamp>/
    python -m evolution.skills.holdout_replay output/<skill>/<timestamp>/ --json

Consumes ``holdout_evidence.jsonl`` written by ``evolve_skill --record-holdout``
and recomputes the verdict through the same fitness and aggregation code path
as the live run (``make_skill_metric``, ``_score_holdout``, ``_holdout_verdict``).
Judge dimensions are replayed from the record instead of re-asking a judge;
heuristic and exact scores are recomputed from the recorded responses.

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
from evolution.skills.evolve_skill import (
    EVIDENCE_FILENAME,
    EVIDENCE_SCHEMA,
    EvolutionError,
    _holdout_order,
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
        if type(a["unit"]) is not int or a["unit"] != b["unit"]:
            raise ReplayError(f"Example {i}: arms disagree on the inference unit")
        if a["task_input"] != b["task_input"] or a["expected_behavior"] != b["expected_behavior"]:
            raise ReplayError(f"Example {i}: arms disagree on the task or rubric")
        if a["first"] == b["first"]:
            raise ReplayError(f"Example {i}: arm order flags are inconsistent")
        unit_ids.append(a["unit"])
        order.append(0 if a["first"] else 1)
        for arm, row in enumerate(pair):
            scores[arm].append(_recompute(row, metric))
    if list(dict.fromkeys(unit_ids)) != list(range(len(set(unit_ids)))):
        raise ReplayError("Inference unit IDs are not dense first-appearance indices")
    expected_order = _holdout_order(unit_ids, header["seed"])
    if order != [expected_order[u] for u in unit_ids] or order != metrics.get("holdout_first_arm"):
        if "holdout_first_arm" not in metrics:
            raise ReplayError("metrics.json recorded no holdout verdict fields (the run ended before a verdict, "
                              "e.g. source_changed); arm order cannot be verified against the run")
        raise ReplayError("Arm order does not reproduce from the recorded seed")

    verdict = _holdout_verdict(unit_ids, scores[0], scores[1], seed=header["seed"], alpha=alpha,
                               metric=metric)
    status = ("improved" if metric != "heuristic" else "proxy_gain") if verdict["significant"] else "not_improved"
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