"""Evolve a Hermes Agent skill using DSPy + GEPA.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset-path datasets/skills/arxiv/
    python -m evolution.skills.evolve_skill --skill ~/.hermes/skills/my-skill --eval-source sessiondb

Exit codes:
    0  evolved skill passed every constraint and significantly beat the baseline
    1  error (skill not found, bad arguments, provider failure, ...)
    3  no deployable improvement (no change, constraints failed, no
       significant holdout gain, or a protected-row veto) — artifacts are still saved for inspection
    4  skipped: not enough evaluation examples to optimize and verify
    5  LM budget exhausted (--max-lm-calls / --max-wall-seconds); the
       baseline and any optimizer candidate are saved, no holdout verdict
"""

import difflib
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Optional, Sequence

import click
import dspy
from rich.console import Console
from rich.table import Table

from evolution.core.config import EvolutionConfig, _discover_hermes_agent_path
from evolution.core.constraints import ConstraintResult, ConstraintValidator
from evolution.core.dataset_builder import (
    EvalDataset, GoldenCaseError, GoldenDatasetLoader, SyntheticDatasetBuilder, SyntheticDatasetError, split_overlap_counts, task_vote_key,
)
from evolution.core.external_importers import RelevanceScoreError, build_dataset_from_external
from evolution.core.fitness import InvalidJudgeScore, LLMJudge, exact_target, make_skill_metric
from evolution.core.models import (
    DEFAULT_NUM_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    BudgetExhausted,
    Endpoint,
    IncompleteGeneration,
    ModelIdentityError,
    ModelConfigError,
    ModelFactory,
    accepts_lm,
    evolution_factory,
    validate_trial_id,
    with_role,
)
from evolution.core.stats import paired_permutation_pvalue
from evolution.skills import lesson_probes as lp
from evolution.skills import protected_holdout as ph
from evolution.skills.gepa_budget import MINIBATCH, GepaBudget
from evolution.skills.proposer import SkillEditProposer
from evolution.skills.skill_module import (
    CountedSkillModule,
    SkillModule,
    find_skill,
    load_skill,
    reassemble_skill,
    skill_search_dirs,
)

console = Console()

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NO_IMPROVEMENT = 3
EXIT_SKIPPED = 4
EXIT_BUDGET = 5

STATUS_EXIT_CODES = {
    "improved": EXIT_OK,
    "dry_run": EXIT_OK,
    "no_change": EXIT_NO_IMPROVEMENT,
    "constraints_failed": EXIT_NO_IMPROVEMENT,
    "not_improved": EXIT_NO_IMPROVEMENT,
    "proxy_gain": EXIT_NO_IMPROVEMENT,
    "protected_veto": EXIT_NO_IMPROVEMENT,
    "apply_blocked": EXIT_NO_IMPROVEMENT,
    "too_few_examples": EXIT_SKIPPED,
    "budget_exhausted": EXIT_BUDGET,
}

# MIPROv2 refuses trainsets smaller than this; GEPA needs a couple of examples
# to reflect on, and the holdout must be non-empty to verify anything.
MIN_TRAIN_EXAMPLES = 2
MIN_HOLDOUT_EXAMPLES = 1

EVIDENCE_FILENAME = "holdout_evidence.jsonl"
EVIDENCE_SCHEMA = 2
# Responses and judge feedback can be long; bound the local artifact and flag
# truncation instead of growing without limit. Incomplete evidence never replays.
MAX_EVIDENCE_BYTES = 8 * 1024 * 1024


class EvolutionError(Exception):
    """A fatal, user-facing error (exit code 1)."""


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "skill"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _print_constraints(results: list[ConstraintResult]) -> bool:
    all_pass = True
    for c in results:
        icon, color = ("✓", "green") if c.passed else ("✗", "red")
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if c.details and not c.passed:
            for line in c.details.splitlines():
                console.print(f"      [dim]{line}[/dim]")
        all_pass = all_pass and c.passed
    return all_pass


def _build_dataset(
    eval_source: str,
    dataset_path: Optional[str],
    skill: dict,
    skill_slug: str,
    config: EvolutionConfig,
    claude_projects: bool = False,
    factory: Optional[ModelFactory] = None,
    score_saved_task: bool = False,
) -> EvalDataset:
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")
    default_save = Path("datasets") / "skills" / skill_slug

    if eval_source == "golden":
        if not dataset_path:
            raise EvolutionError("--eval-source golden requires --dataset-path")
        dataset = GoldenDatasetLoader.load(Path(dataset_path).expanduser(), skill=skill["name"] or skill_slug)
        console.print(f"  Loaded golden dataset: {len(dataset.all_examples)} examples")
    elif eval_source == "sessiondb":
        save_path = Path(dataset_path).expanduser() if dataset_path else default_save
        dataset = build_dataset_from_external(
            skill_name=skill["name"] or skill_slug,
            skill_text=skill["raw"],
            sources=["claude-code", "copilot", "hermes"],
            output_path=save_path,
            model=config.eval_model,
            claude_projects=claude_projects,
            score_saved_task=score_saved_task,
            **_lm_hook(build_dataset_from_external, factory, "relevance"),
        )
        console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
    elif eval_source == "synthetic":
        save_path = Path(dataset_path).expanduser() if dataset_path else default_save
        dataset = SyntheticDatasetBuilder(config, **_lm_hook(SyntheticDatasetBuilder, factory, "dataset")).generate(
            artifact_text=skill["raw"],
            artifact_type="skill",
        )
        dataset.save(save_path)
        console.print(f"  Generated {len(dataset.all_examples)} synthetic examples")
        console.print(f"  Saved to {save_path}/ (reuse with --eval-source golden --dataset-path {save_path})")
    else:
        raise EvolutionError(f"Unknown eval source: {eval_source}")

    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")
    return dataset


def _lm_hook(consumer, factory: Optional[ModelFactory], role: str) -> dict:
    """``{"lm": factory.lm(role)}`` when ``consumer`` accepts an injected LM.

    The dataset builder and session relevance filter construct their own LM
    today; once they take ``lm=`` they get the role's configured endpoint,
    timeout, retries and budget. Until then a custom endpoint cannot be
    honored there, so refuse instead of silently calling a default provider.
    """
    if factory is None:
        return {}
    if accepts_lm(consumer):
        return {"lm": factory.lm(role)}
    spec = factory.roles.get(role)
    if spec is not None and spec.expected_served_model is not None:
        raise EvolutionError(f"Cannot verify {role} model identity without an injected LM")
    if spec is not None and (spec.endpoint or factory.endpoint) is not None:
        raise EvolutionError(
            f"{getattr(consumer, '__name__', consumer)} cannot use the configured endpoint yet "
            f"({role} role); use --eval-source golden with a saved dataset"
        )
    return {}


def _body_char_budget(skill: dict, config: EvolutionConfig) -> int:
    """Largest skill body that still passes the size and growth limits."""
    overhead = len(reassemble_skill(skill["frontmatter"], ""))
    max_full = min(int(len(skill["raw"]) * (1 + config.max_prompt_growth)), config.max_skill_size)
    return max(0, max_full - overhead)


def _make_optimizer(name: str, metric, config: EvolutionConfig, task_lm, reflection_lm, log_dir: Path,
                    proposer=None, budget: Optional[GepaBudget] = None):
    if name == "gepa":
        if budget is None:
            raise EvolutionError("GEPA needs an evaluation budget")
        return dspy.GEPA(
            metric=budget.counted(metric),
            max_metric_calls=budget.limit,
            reflection_minibatch_size=MINIBATCH,
            gepa_kwargs={"stop_callbacks": [budget.should_stop]},
            reflection_lm=reflection_lm,
            instruction_proposer=proposer,
            num_threads=config.num_threads,
            log_dir=str(log_dir),
            seed=config.seed,
        )
    if name == "mipro":
        # Zero demos: few-shot demos can't be written back into SKILL.md, so
        # only instruction (= skill body) proposals are useful here.
        return dspy.MIPROv2(
            metric=metric,
            prompt_model=reflection_lm,
            task_model=task_lm,
            auto="light",
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            num_threads=config.num_threads,
            seed=config.seed,
            log_dir=str(log_dir),
        )
    raise EvolutionError(f"Unknown optimizer: {name}")


def _holdout_units(dataset):
    """Reject repeated tasks or overlapping conversations before optimization."""
    groups, tasks, units = {}, set(), []
    for split in ("train", "val", "holdout"):
        for i, row in enumerate(getattr(dataset, split)):
            if not all(isinstance(t, str) and t.strip() for t in (row.task_input, row.expected_behavior)):
                raise EvolutionError("Every example needs a task and rubric")
            task = task_vote_key(row.task_input)
            if task in tasks:
                raise EvolutionError("Repeated task; deduplicate the dataset before scoring")
            tasks.add(task)
            key = ("group", row.group) if row.group else (None, split, i)
            if groups.setdefault(key, split) != split:
                raise EvolutionError("A conversation occurs in multiple splits")
            if split == "holdout":
                units.append(key)
    return units


def _means(units, scores):
    buckets = {}
    for key, score in zip(units, scores, strict=True):
        buckets.setdefault(key, []).append(score)
    return [sum(map(Fraction, values)) / len(values) for values in buckets.values()]


def _keyword_tail(baseline, evolved, *, max_n: int, max_states: int) -> float | None:
    """Exact sign-flip tail for 25 to ``max_n`` mixed changes, or None if out of bounds.

    Keyword ratios repeat few distinct sums. ``max_states`` limits both work and
    memory per vote. This stays out of core/stats.py, whose bytes pin sealed verdicts.
    """
    diffs = [Fraction(e) - Fraction(b) for b, e in zip(baseline, evolved, strict=True) if e != b]
    n = len(diffs)
    if not 24 < n <= max_n or len(set(map(abs, diffs))) == 1 or min(diffs) > 0 or max(diffs) < 0:
        return None
    scale = math.lcm(*(d.denominator for d in diffs))
    steps = [int(d * scale) for d in diffs]
    losses, gains = -sum(v for v in steps if v < 0), sum(v for v in steps if v > 0)
    # Count flipped subsets summing to at most losses, via the smaller side.
    cap = min(losses, gains - 1)
    counts = {0: 1}
    for weight in sorted(map(abs, steps), reverse=True):
        merged = counts.copy()
        for value, count in counts.items():
            target = value + weight
            if target <= cap:
                if target not in merged and len(merged) >= max_states:
                    return None
                merged[target] = merged.get(target, 0) + count
        counts = merged
    hits = sum(counts.values())
    return (hits if cap == losses else (1 << n) - hits) / (1 << n)


def _is_timeout(exc: BaseException) -> bool:
    """Whether a timeout caused this error, by class only: messages can quote the request.

    DSPy reports a client read timeout as LMTransportError, like a refused
    connection. Only the explicit cause chain tells them apart.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (TimeoutError, dspy.LMTimeoutError)):
            return True
        seen.add(id(exc))
        exc = exc.__cause__
    return False


def _score_holdout(module, examples, metric, record=None, at: Optional[dict] = None) -> list[float | Fraction]:
    at = {} if at is None else at
    scores = []
    for ex in examples:
        at["phase"] = "response"
        pred = module(task_input=ex.task_input)
        output = getattr(pred, "output", None)
        if not isinstance(output, str) or not output.strip():
            raise EvolutionError("Missing or blank holdout output")
        at["phase"] = "grading"
        score = metric(ex, pred)
        if not 0 <= score <= 1:
            raise EvolutionError("Invalid holdout score")
        if record is not None:
            record(ex, pred, score)
        scores.append(score)
    return scores


def _holdout_order(units, seed):
    """One independent order draw per inference unit, shared with offline replay."""
    rng = random.Random(f"holdout-order:{seed}")
    return {unit: rng.getrandbits(1) for unit in dict.fromkeys(units)}


def _holdout_verdict(units, baseline_scores, evolved_scores, *, seed, alpha, metric):
    """Aggregate per-turn scores into the paired verdict.

    Evolution and offline replay both call this so the reported score, ranking
    and p-value cannot drift between the live run and its replay.
    """
    base_units = _means(units, baseline_scores)
    new_units = _means(units, evolved_scores)
    avg_baseline = sum(base_units) / len(base_units)
    avg_evolved = sum(new_units) / len(new_units)
    improvement = avg_evolved - avg_baseline
    histogram = None
    if metric == "heuristic":
        # Use the full bounded meet-in-the-middle range for keyword scores.
        # Above 24, requesting enumeration would trigger an exponential walk.
        bounds = {"max_n": 512, "max_states": 20_000}
        p_value = _keyword_tail(base_units, new_units, **bounds)
        # Reports without this field used the shared test alone.
        histogram = {**bounds, "used": p_value is not None}
        if p_value is None:
            p_value = paired_permutation_pvalue(base_units, new_units, seed=seed, exact_max_n=24)
    else:
        p_value = paired_permutation_pvalue(base_units, new_units, seed=seed)
    significant = improvement > 0 and p_value < alpha
    ratios = keyword_ratios = None
    if metric == "judge":
        ratios = {"baseline": [str(v) for v in base_units], "evolved": [str(v) for v in new_units]}
    if metric == "heuristic":
        keyword_ratios = {"baseline": [str(v) for v in base_units], "evolved": [str(v) for v in new_units]}
    # Only reporting needs floats. Rounding before unit means or paired
    # subtraction can turn an exact tie into a deciding extra win.
    avg_baseline, avg_evolved, improvement = map(float, (avg_baseline, avg_evolved, improvement))
    base_units, new_units = list(map(float, base_units)), list(map(float, new_units))
    baseline_scores, evolved_scores = list(map(float, baseline_scores)), list(map(float, evolved_scores))
    return {
        "baseline_unit_scores": base_units, "evolved_unit_scores": new_units,
        "baseline_scores": baseline_scores, "evolved_scores": evolved_scores,
        "baseline_score": avg_baseline, "evolved_score": avg_evolved,
        "improvement": improvement, "p_value": p_value, "significant": significant,
        "judge_unit_ratios": ratios, "heuristic_unit_ratios": keyword_ratios,
        "heuristic_exact_max_n": 24, "heuristic_histogram": histogram,
    }


def _score_pairs(baseline, candidate, examples, metric, units, seed, recorder=None, at: Optional[dict] = None):
    """One independent order draw per inference unit, not per turn.

    ``at`` tracks the measurement in progress, so a caller can attribute an
    exception without wrapping it or reading its message.
    """
    at = {} if at is None else at
    first = _holdout_order(units, seed)
    modules = (baseline, candidate)
    scores = ([], [])
    order = []
    unit_ids = {}
    for case, (ex, unit) in enumerate(zip(examples, units, strict=True), 1):
        start = first[unit]
        order.append(start)
        uid = unit_ids.setdefault(unit, len(unit_ids))
        for position, arm in enumerate((start, 1 - start), 1):
            at.update(arm=("baseline", "evolved")[arm], case=case, arm_position=position)
            def record(ex, pred, score, _i=case - 1, _unit=uid, _arm=arm, _first=arm == start):
                recorder.record(_i, _unit, _arm, _first, ex, pred, score)
            scores[arm].extend(_score_holdout(modules[arm], [ex], metric,
                                              record=record if recorder is not None else None, at=at))
    return scores[0], scores[1], order


class _CaptureJudge:
    """Forward scoring to the real judge, keeping the last FitnessScore for evidence."""

    def __init__(self, judge):
        self._judge = judge
        self.last = None

    @property
    def failed(self):
        return self._judge.failed

    def score(self, **kwargs):
        self.last = self._judge.score(**kwargs)
        return self.last


class HoldoutRecorder:
    """Opt-in local record of holdout responses and scores for offline replay.

    Rows hold task text, full responses and judge feedback. This can be
    sensitive data: it stays in the run directory and is never uploaded.
    """

    def __init__(self, run_dir, *, metric, models, seed, alpha, trial_id, timestamp,
                 skill_name, baseline_sha256, evolved_sha256, examples, holdout_rows,
                 protected_rule=None, dataset_digest=None, max_bytes=None):
        self.path = run_dir / EVIDENCE_FILENAME
        self.metric = metric
        self.models = models
        self.holdout_rows = holdout_rows
        self.max_bytes = MAX_EVIDENCE_BYTES if max_bytes is None else max_bytes
        self.expected_rows = 2 * examples
        self.rows = 0
        self.bytes = 0
        self.capped = False
        self._capture = None
        self._stream = open(self.path, "x", encoding="utf-8",
                            opener=lambda path, flags: os.open(path, flags, 0o600))
        header = {"record": "header", "schema": EVIDENCE_SCHEMA, "metric": metric,
                  "seed": seed, "alpha": alpha, "trial_id": trial_id, "timestamp": timestamp,
                  "skill_name": skill_name, "baseline_sha256": baseline_sha256,
                  "evolved_sha256": evolved_sha256, "holdout_examples": examples,
                  "models": models, "max_bytes": max_bytes,
                  "protected": {"categories": list(protected_rule.categories),
                                "pass_threshold": protected_rule.pass_threshold,
                                "min_units": protected_rule.min_units} if protected_rule is not None else None,
                  "protected_dataset_digest": dataset_digest}
        self._write(json.dumps(header, ensure_ascii=False))

    def capture_judge(self, judge):
        self._capture = _CaptureJudge(judge)
        return self._capture

    def _write(self, line):
        self._stream.write(line + "\n")
        self.bytes += len(line.encode("utf-8")) + 1

    def record(self, example, unit, arm, first, ex, pred, score):
        if self.capped:
            return
        response = pred.output
        judge_block = detail = None
        if self.metric == "judge":
            fs = self._capture.last
            judge_block = {"correctness": fs.correctness, "procedure_following": fs.procedure_following,
                           "conciseness": fs.conciseness, "length_penalty": fs.length_penalty,
                           "feedback": fs.feedback}
        else:
            feedback = make_skill_metric(None, exact=self.metric == "exact")(ex, pred, pred_name="evidence").feedback
            detail = {"feedback": feedback}
        row = {"example": example, "unit": unit, "arm": arm, "first": first,
               "task_key": task_vote_key(ex.task_input), "task_input": ex.task_input,
               "expected_behavior": ex.expected_behavior,
               "example_fields": self.holdout_rows[example].to_dict(),
               "response": response,
               "response_sha256": _sha256(response), "score": str(score),
               "judge": judge_block, "detail": detail,
               "models": {"task": self.models["roles"]["task"]["model"],
                          "judge": self.models["roles"]["judge"]["model"] if self.metric == "judge" else None}}
        line = json.dumps(row, ensure_ascii=False)
        if self.bytes + len(line.encode("utf-8")) + 1 > self.max_bytes:
            self.capped = True
            console.print(f"[yellow]⚠ Holdout evidence reached the {self.max_bytes:,}-byte cap; recording stopped. "
                          "The incomplete file will not replay.[/yellow]")
            return
        self._write(line)
        self.rows += 1

    def finalize(self) -> dict:
        self._stream.close()
        return {"file": EVIDENCE_FILENAME,
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                "rows": self.rows, "bytes": self.bytes,
                "complete": self.rows == self.expected_rows and not self.capped,
                "max_bytes": self.max_bytes}


def evolve(
    skill_name: str,
    iterations: int = 10,
    eval_source: str = "synthetic",
    dataset_path: Optional[str] = None,
    optimizer_model: str = "",
    eval_model: str = "",
    hermes_repo: Optional[str] = None,
    run_tests: bool = False,
    dry_run: bool = False,
    optimizer: str = "gepa",
    metric: str = "judge",
    apply: bool = False,
    output_dir: Optional[str] = None,
    allow_session_data: bool = False,
    lesson_probes: bool = True,
    claude_projects: bool = False,
    judge_model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key_env: Optional[str] = None,
    reflection_api_base: Optional[str] = None,
    reflection_api_key_env: Optional[str] = None,
    allow_remote_endpoint: bool = False,
    request_timeout: float = DEFAULT_TIMEOUT_SECONDS,
    lm_retries: int = DEFAULT_NUM_RETRIES,
    max_lm_calls: Optional[int] = None,
    max_wall_seconds: Optional[float] = None,
    model_factory: Optional[ModelFactory] = None,
    score_saved_task: bool = False,
    dataset_model: Optional[str] = None,
    trial_id: Optional[str] = None,
    no_response_cache: bool = False,
    served_task_model: Optional[str] = None,
    served_judge_model: Optional[str] = None,
    served_dataset_model: Optional[str] = None,
    served_relevance_model: Optional[str] = None,
    served_reflection_model: Optional[str] = None,
    protected_categories: Optional[Sequence[str]] = None,
    protected_pass_threshold: Optional[float] = None,
    protected_min_units: Optional[int] = None,
    cap_task_starts: bool = False,
    *,
    record_holdout: bool = False,
) -> dict:
    """Run the full optimization loop. Returns a result dict with a ``status``.

    The three ``protected_*`` arguments go together. They veto a promotion when a
    holdout row in a named category passes before the edit and fails after it, or
    when too few independent units pass before it. They add no model calls.

    ``cap_task_starts`` (GEPA only) starts each search case once instead of letting
    DSPy repeat slow ones.

    Raises EvolutionError for fatal, user-facing problems.
    """
    try:
        protected = ph.ProtectedRule.build(protected_categories, protected_pass_threshold, protected_min_units)
    except ValueError as exc:
        raise EvolutionError(str(exc)) from None
    protected_report = {}  # stays empty, and out of metrics.json, unless requested

    hermes_path = Path(hermes_repo).expanduser() if hermes_repo else _discover_hermes_agent_path()
    config = EvolutionConfig(
        hermes_agent_path=hermes_path,
        iterations=iterations,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        judge_model=judge_model or eval_model,
        run_pytest=run_tests,
    )
    if output_dir:
        config.output_dir = Path(output_dir).expanduser()

    # ── 1. Find and load the skill ──────────────────────────────────────
    console.print(f"\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving skill: [bold]{skill_name}[/bold]\n")

    skill_path = find_skill(skill_name, hermes_path)
    if not skill_path:
        searched = ", ".join(str(d) for d in skill_search_dirs(hermes_path))
        raise EvolutionError(f"Skill '{skill_name}' not found (searched: {searched})")

    skill = load_skill(skill_path)
    skill_slug = _slug(skill["name"] or skill_path.parent.name)
    console.print(f"  Loaded: {skill_path}")
    console.print(f"  Name: {skill['name']}")
    console.print(f"  Size: {len(skill['raw']):,} chars")
    console.print(f"  Description: {skill['description'][:80]}")

    try:  # absent sidecar -> None; malformed/orphaned -> fail before spending calls
        probes = lp.load_probes(lp.sidecar_for(skill_path), skill["body"]) if lesson_probes else None
    except lp.ProbeFileError as e:
        raise EvolutionError(f"Invalid lesson probes: {e}") from None
    if probes is not None:
        console.print(f"  Lesson probes: {len(probes)} probe(s), ≤{probes.worst_case_calls} uncached model calls "
                      f"(sidecar budget {probes.max_model_calls}, {probes.samples} samples/arm)")
    if probes is None and lesson_probes:
        console.print(f"  [yellow]No {lp.SIDECAR_NAME}: {len(lp.unguarded_lessons(skill['body'], []))} "
                      "lesson-like passage(s) are unguarded[/yellow]")

    if run_tests and hermes_path is None:
        raise EvolutionError("--run-tests needs a hermes-agent repo (--hermes-repo or HERMES_AGENT_REPO)")

    if metric not in ("judge", "heuristic", "exact") or (apply and metric != "judge"):
        raise EvolutionError("Choose judge, heuristic or exact; --apply requires judge")
    if metric == "exact" and eval_source != "golden":
        raise EvolutionError("--metric exact requires --eval-source golden")
    # Let large existing manuals shrink without allowing any further growth.
    # Freeze this once, from the original, before proposing or contacting an LM.
    config.max_skill_size = max(config.max_skill_size, min(len(skill["raw"]), 100_000))
    validator = ConstraintValidator(config)
    if not _print_constraints(validator.validate_all(skill["raw"], "skill")):
        raise EvolutionError("Invalid baseline skill; repair it before optimization")
    if iterations < 1:
        raise EvolutionError("Iterations must be positive")
    if cap_task_starts and optimizer != "gepa":
        raise EvolutionError("--cap-task-starts requires --optimizer gepa")
    if score_saved_task and (eval_source != "sessiondb" or not allow_session_data):
        raise EvolutionError("--score-saved-task requires --eval-source sessiondb and --allow-session-data")
    if claude_projects and (eval_source != "sessiondb" or not allow_session_data):
        raise EvolutionError("--claude-projects requires --eval-source sessiondb and --allow-session-data")
    if not dry_run and eval_source == "sessiondb" and not allow_session_data:
        raise EvolutionError("Session scoring sends history to model providers. Pass --allow-session-data to proceed.")
    if not dry_run and model_factory is None and not all(
        isinstance(m, str) and m.strip() for m in (eval_model, optimizer_model)
    ):
        raise EvolutionError("Choose --eval-model and --optimizer-model explicitly for live evolution.")
    if dataset_model is not None and eval_source != "synthetic":
        raise EvolutionError("--dataset-model applies only to --eval-source synthetic")
    if dataset_model is not None and not (isinstance(dataset_model, str) and dataset_model.strip()):
        raise EvolutionError("--dataset-model must be a non-empty model ID")

    # All LMs come from one per-role factory: explicit endpoints, finite
    # timeouts, bounded retries and a shared call/wall-clock budget.
    try:
        if no_response_cache and model_factory is not None:
            raise ModelConfigError("For an injected factory set cache=False at construction instead")
        factory = model_factory or evolution_factory(
            optimizer_model=optimizer_model or "offline/reflection",
            eval_model=eval_model or "offline/task",
            judge_model=judge_model,
            dataset_model=dataset_model,
            endpoint=Endpoint(api_base, api_key_env, allow_remote_endpoint) if api_base else None,
            reflection_endpoint=(
                Endpoint(reflection_api_base, reflection_api_key_env, allow_remote_endpoint)
                if reflection_api_base else None
            ),
            timeout=request_timeout,
            num_retries=lm_retries,
            cache=not no_response_cache,
            max_calls=max_lm_calls,
            max_seconds=max_wall_seconds,
            trial_id=trial_id,
        )
        if served_judge_model is not None and metric != "judge":
            raise ModelConfigError("--served-judge-model requires --metric judge")
        if served_dataset_model is not None and eval_source != "synthetic":
            raise ModelConfigError("--served-dataset-model requires --eval-source synthetic")
        if served_relevance_model is not None and eval_source != "sessiondb":
            raise ModelConfigError("--served-relevance-model requires --eval-source sessiondb")
        for role, pin in (("task", served_task_model), ("judge", served_judge_model),
                          ("dataset", served_dataset_model), ("relevance", served_relevance_model),
                          ("reflection", served_reflection_model)):
            if pin is not None:
                if model_factory is not None:
                    raise ModelConfigError("For an injected factory set expected_served_model on its RoleSpec")
                factory = with_role(factory, role, expected_served_model=pin)
                factory.budget.stop_on_identity_error = True
        effective_trial = validate_trial_id(getattr(factory, "trial_id", None))
        if trial_id is not None and effective_trial != trial_id:
            # Never rewrite a caller's factory (its LMs may already be built); tag it there.
            raise ModelConfigError("trial_id conflicts with model_factory.trial_id; set it on the factory")
        if reflection_api_key_env and not reflection_api_base:
            raise ModelConfigError("--reflection-api-key-env needs --reflection-api-base")
        if api_key_env and not api_base:
            raise ModelConfigError("--api-key-env needs --api-base")
        preflight = ("task", "judge", "reflection") + (("dataset",) if eval_source == "synthetic" else ())
        for role in preflight:
            factory.kwargs_for(role)  # resolves keys now: fail before any work
    except ModelConfigError as exc:
        raise EvolutionError(str(exc)) from exc

    if eval_source == "synthetic":
        # Disclose before any dataset call: the generator writing the benchmark
        # and the judge scoring it may be the same model. Only exact IDs are
        # compared; distinct IDs may still share a model family.
        gen = factory.roles["dataset"].model
        if dataset_model is not None and gen != dataset_model:
            raise EvolutionError("--dataset-model conflicts with the injected model factory's dataset role")
        shared = [r for r in ("judge", "task") if r in factory.roles and factory.roles[r].model == gen]
        relation = (f"same exact model ID as {' and '.join(shared)}" if shared
                    else "differs from judge/task IDs; model family not checked")
        console.print(f"  Dataset model: {gen} ({relation})", markup=False)

    if dry_run:
        console.print("\n[bold green]DRY RUN — local setup validated; model availability not checked.[/bold green]")
        console.print(f"  Would build eval dataset (source: {eval_source})")
        limit = (f"at most {iterations} x (train + val) logical GEPA slots" if optimizer == "gepa"
                 else "auto=light; --iterations does not apply")
        console.print(f"  Would run {optimizer.upper()} optimization ({limit})")
        console.print("  Would validate constraints and score baseline vs evolved on the holdout set")
        return {"status": "dry_run", "skill_path": str(skill_path)}

    # Sequential boundaries avoid instrumenting DSPy's parallel worker calls.
    stage_starts = {}

    def start_stage(name):
        stage_starts[name] = factory.budget.snapshot()["calls"]

    def record_stages(budget):
        previous = {}
        by_stage = {}
        names = ["before_run", *stage_starts]
        for name, current in zip(names, [*stage_starts.values(), budget["calls"]], strict=True):
            by_stage[name] = {role: n - previous.get(role, 0) for role, n in current.items()
                              if n != previous.get(role, 0)}
            previous = current
        budget["calls_by_stage"] = by_stage

    def open_run():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = config.output_dir / skill_slug / timestamp
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "baseline_skill.md").write_text(baseline_full, encoding="utf-8")
        return timestamp, run_dir

    baseline_full = skill["raw"]
    gepa_budget = None

    def early_stop(stage, exc):
        # Nothing trustworthy came back; keep the baseline and the budget ledger.
        if isinstance(exc, BudgetExhausted) or factory.budget.exhausted:
            outcome = {"status": "budget_exhausted", "budget_stage": stage}
            reason = factory.budget.exhausted_reason or str(exc)
            console.print(f"[yellow]⚠ LM budget exhausted during {stage} ({reason}) — saved baseline only[/yellow]")
        else:
            # Provider errors may include request data. Persist only the error class.
            kind = type(exc).__name__
            outcome = {"status": "evaluation_failed", "failure_stage": stage, "failure_type": kind}
            console.print(f"[red]Model evaluation failed during {stage} ({kind}) — saved baseline only[/red]")
        metrics = {
            "skill_name": skill["name"], "skill_path": str(skill_path), "timestamp": timestamp,
            "optimizer": optimizer, "fitness": metric, "iterations": iterations,
            "models": factory.describe(), "lm_budget": factory.budget.snapshot(),
            "trial_id": effective_trial, "seed": config.seed,
            "elapsed_seconds": time.monotonic() - run_start, "candidate_preserved": False, **outcome,
            "baseline_score": None, "evolved_score": None, "improvement": None, "p_value": None,
            **protected_report,
            **({"gepa_budget": gepa_budget.report()} if gepa_budget else {}),
        }
        record_stages(metrics["lm_budget"])
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        console.print(f"\n  Output saved to {run_dir}/")
        return {**metrics, "output_dir": str(run_dir)}

    run_start = time.monotonic()
    # ── 2. Build or load evaluation dataset ─────────────────────────────
    start_stage("dataset")
    try:
        dataset = _build_dataset(eval_source, dataset_path, skill, skill_slug, config, claude_projects, factory,
                                 score_saved_task=score_saved_task)
    except (BudgetExhausted, IncompleteGeneration, SyntheticDatasetError, RelevanceScoreError,
            dspy.LMError, dspy.AdapterParseError) as exc:
        timestamp, run_dir = open_run()
        return early_stop("dataset", exc)
    except ModelIdentityError as exc:
        timestamp, run_dir = open_run()
        return early_stop("dataset", exc)
    if eval_source == "golden" and metric == "judge" and any(
        row.expected_behavior.startswith(("exact:", "json:")) for row in dataset.all_examples
    ):
        raise EvolutionError(
            "Golden exact: or json: labels require --metric exact, not a model judge. "
            "Separate prose rubrics from exact labels and omit --apply."
        )
    units = _holdout_units(dataset)
    overlap = split_overlap_counts(dataset)
    if any(overlap.values()):
        counts = ", ".join(f"{pair}: {n}" for pair, n in overlap.items())
        console.print(f"[yellow]Possible task overlap across splits ({counts}). "
                      "Review similar pairs before relying on scores; no examples removed.[/yellow]")
    if metric == "exact":
        try:
            for row in dataset.all_examples:
                exact_target(row.expected_behavior)
        except (ValueError, RecursionError) as exc:
            raise EvolutionError("Expected exact:<nonblank answer> or json:<valid object>") from exc
    if len(dataset.train) < MIN_TRAIN_EXAMPLES or len(dataset.holdout) < MIN_HOLDOUT_EXAMPLES:
        console.print(
            f"[yellow]⚠ Skipping: need ≥{MIN_TRAIN_EXAMPLES} train and ≥{MIN_HOLDOUT_EXAMPLES} holdout "
            f"examples (got {len(dataset.train)} / {len(dataset.holdout)}).[/yellow]"
        )
        return {"status": "too_few_examples", "skill_path": str(skill_path)}

    if protected is not None:
        plan = protected.plan(dataset, units)
        protected_report["protected_holdout"] = plan
        if plan["verdict"] == ph.INSUFFICIENT:
            counts = ", ".join(f"{name}: {c['units']}" for name, c in plan["categories"].items())
            console.print(f"Skipping before optimization: protected categories need {protected.min_units} "
                          f"independent holdout units each ({counts}).", style="yellow", markup=False)
            return {"status": "too_few_examples", "skill_path": str(skill_path), **protected_report}

    # Even a clean sweep has one equally extreme sign assignment. Count the
    # same independent votes as the final test, not individual turns.
    votes = len(set(units))
    best_p = 2.0 ** -votes
    if best_p >= config.significance_alpha:
        console.print(
            f"Holdout rows: {len(units)}. Independent votes: {votes}. Best possible p={best_p:g}; "
            f"need p < {config.significance_alpha:g}. Add independent holdout cases.",
            style="yellow",
        )
        if apply:
            console.print("Skipping --apply before optimization. Omit --apply to explore without promotion.")
            return {"status": "too_few_examples", "skill_path": str(skill_path)}

    limit = "auto=light; --iterations does not apply"
    if optimizer == "gepa":
        gepa_budget = GepaBudget(iterations, len(dataset.train), len(dataset.val))
        if gepa_budget.limit < gepa_budget.minimum:
            raise EvolutionError(
                f"--iterations {iterations} allows {gepa_budget.limit} logical GEPA slots, but GEPA needs "
                f"{gepa_budget.minimum} on this split to validate the baseline and test one edit. "
                f"Use --iterations {gepa_budget.min_iterations} or more."
            )
        limit = f"at most {gepa_budget.limit} logical GEPA slots"

    # ── 4. Set up DSPy + optimizer ──────────────────────────────────────
    console.print("\n[bold]Configuring optimizer[/bold]")
    console.print(f"  Optimizer: {optimizer.upper()} ({limit})")
    for role in ("task", "reflection", "judge" if metric == "judge" else None):
        if role:
            console.print(f"  {role.title()} model: {factory.roles[role].model}", markup=False)
    console.print(f"  Fitness: {metric}")

    start_stage("optimization")
    task_lm = factory.lm("task")
    # Reasoning models spend output budget on thinking first; the factory's
    # reflection role keeps GEPA's recommended 32k output tokens.
    reflection_lm = factory.lm("reflection")

    judge = LLMJudge(config, lm=factory.lm("judge")) if metric == "judge" else None
    metric_fn = make_skill_metric(judge, exact=metric == "exact")

    baseline_module = SkillModule(skill["body"])
    trainset = dataset.to_dspy_examples("train")
    valset = dataset.to_dspy_examples("val") or None
    holdout = dataset.to_dspy_examples("holdout")

    timestamp, run_dir = open_run()

    # ── 5. Optimize ─────────────────────────────────────────────────────
    console.print(f"\n[bold cyan]Running {optimizer.upper()} optimization...[/bold cyan]\n")
    optimization_start = time.monotonic()
    proposer = SkillEditProposer(
        baseline_body=skill["body"],
        max_chars=_body_char_budget(skill, config),
        min_retention=config.min_content_retention,
    )
    opt = _make_optimizer(optimizer, metric_fn, config, task_lm, reflection_lm, run_dir / f"{optimizer}_logs",
                          proposer=proposer, budget=gepa_budget)
    compile_kwargs = {"trainset": trainset, "valset": valset}
    if optimizer == "mipro":
        compile_kwargs["requires_permission_to_run"] = False
    student, scope = baseline_module, {"lm": task_lm}
    if cap_task_starts:
        starts = gepa_budget.cap_starts()
        student = CountedSkillModule(skill["body"], starts)
        scope["callbacks"] = [*dspy.settings.callbacks, starts]
    # Scoped, not dspy.configure(): the task LM is the default only for this run.
    try:
        with dspy.context(**scope):
            optimized_module = opt.compile(student, **compile_kwargs)
    except (InvalidJudgeScore, BudgetExhausted, IncompleteGeneration, ModelIdentityError, dspy.LMError, dspy.AdapterParseError) as exc:
        return early_stop("optimization", exc)
    if cap_task_starts:
        optimized_module = SkillModule(optimized_module.skill_text)  # the holdout is not capped
    optimization_seconds = time.monotonic() - optimization_start
    console.print(f"\n  Optimization completed in {optimization_seconds:.1f}s")
    if gepa_budget:
        spent = gepa_budget.report()
        calls = spent["metric_calls"]
        console.print(f"  Logical GEPA slots: {spent['evaluations_charged']} of {gepa_budget.limit}. "
                      f"Metric calls: {calls['scoring']} scoring, {calls['feedback']} feedback (not in the limit)")
    if optimizer == "gepa" and proposer.rejected:
        console.print(f"  [dim]{proposer.rejected} proposal(s) discarded for failing skill checks[/dim]")

    # ── 6. Extract evolved skill text ───────────────────────────────────
    evolved_body = optimized_module.skill_text.strip()
    evolved_full = reassemble_skill(skill["frontmatter"], evolved_body)
    candidate = run_dir / "evolved_candidate.md"
    candidate.write_text(evolved_full, encoding="utf-8")
    diff = "".join(difflib.unified_diff(
        baseline_full.splitlines(keepends=True),
        evolved_full.splitlines(keepends=True),
        fromfile="baseline/SKILL.md",
        tofile="evolved/SKILL.md",
    ))

    metrics = {
        "skill_name": skill["name"],
        "skill_path": str(skill_path),
        "timestamp": timestamp,
        "optimizer": optimizer,
        "fitness": metric,
        "iterations": iterations,
        "optimizer_model": factory.roles["reflection"].model,
        "eval_model": factory.roles["task"].model,
        "models": factory.describe(),
        "trial_id": effective_trial,
        "seed": config.seed,
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        "holdout_examples": len(dataset.holdout),
        "optimization_seconds": optimization_seconds,
        "near_duplicate_pairs_by_split": overlap,
        "baseline_sha256": _sha256(skill["body"].strip()),
        "evolved_sha256": _sha256(evolved_body),
        "baseline_size": len(baseline_full),
        "evolved_size": len(evolved_full),
        **protected_report,
        **({"gepa_budget": gepa_budget.report()} if gepa_budget else {}),
    }
    recorder = None

    def finish(status: str, **extra) -> dict:
        # An incomplete evaluation has no reviewable change. Preserve the
        # proposal separately, including when the holdout parser raises.
        output = run_dir / "evolved_skill.md"
        stopped = status in {"budget_exhausted", "evaluation_failed"}
        if stopped:
            metrics["candidate_preserved"] = True
            output.write_text(baseline_full, encoding="utf-8")
            (run_dir / "candidate.diff").write_text(diff, encoding="utf-8")
        else:
            candidate.replace(output)
        (run_dir / "skill.diff").write_text("" if stopped else diff, encoding="utf-8")
        metrics.update(extra)
        metrics["lm_budget"] = factory.budget.snapshot()
        metrics["elapsed_seconds"] = time.monotonic() - run_start
        metrics["status"] = status
        record_stages(metrics["lm_budget"])
        if recorder is not None:
            metrics["holdout_evidence"] = recorder.finalize()
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        console.print(f"\n  Output saved to {run_dir}/")
        return {**metrics, "output_dir": str(run_dir)}

    def budget_stop(stage: str) -> dict:
        # Scores would rest on refused calls (GEPA scores failed rollouts as
        # misses), so report N/A — never 0.0 — and keep the candidate for reuse.
        console.print(f"[yellow]⚠ LM budget exhausted during {stage} ({factory.budget.exhausted_reason}); "
                      "no holdout verdict. Candidate kept as evolved_candidate.md[/yellow]")
        return finish("budget_exhausted", budget_stage=stage,
                      baseline_score=None, evolved_score=None, improvement=None, p_value=None)

    if factory.budget.exhausted:
        return budget_stop("optimization")

    if factory.budget.failures or (judge is not None and judge.failed):
        console.print("[red]Incomplete optimization: model or judge failure. No holdout verdict.[/red]")
        return finish("evaluation_failed", failure_stage="optimization", baseline_score=None,
                      evolved_score=None, improvement=None, p_value=None)

    if gepa_budget and not gepa_budget.starts_reconciled:
        console.print("[red]Task starts do not match the GEPA cases charged. No holdout verdict.[/red]")
        return finish("evaluation_failed", failure_stage="optimization", baseline_score=None,
                      evolved_score=None, improvement=None, p_value=None)

    if evolved_body == skill["body"].strip():
        console.print("\n[yellow]⚠ NO_CHANGE — the optimizer returned the baseline skill unchanged.[/yellow]")
        console.print("  Try: more iterations, a larger/harder eval dataset, or a stronger --optimizer-model")
        return finish("no_change", constraints_passed=None)

    # ── 7. Validate evolved skill (the full file that would ship) ───────
    console.print("\n[bold]Validating evolved skill[/bold]")
    evolved_constraints = validator.validate_all(evolved_full, "skill", baseline_text=baseline_full)
    if run_tests and all(c.passed for c in evolved_constraints):
        evolved_constraints.append(validator.test_candidate(hermes_path, skill_path, baseline_full, evolved_full))
    if probes is not None and all(c.passed for c in evolved_constraints):
        try:
            start_stage("lesson_probes")
            probe_result, probe_report = lp.gate(
                probes, skill["body"].strip(), evolved_body, lp.dspy_responder(task_lm))
        except BudgetExhausted:
            return budget_stop("lesson_probes")
        # Bind offline repeats to the configured task route, not just the skill and its sidecar.
        role = factory.roles["task"]
        endpoint = role.endpoint or factory.endpoint
        route = [role.model, role.expected_served_model, role.temperature, role.max_tokens,
                 endpoint.api_base if endpoint else None]
        probe_report.identity["responder"] = "task:" + _sha256(json.dumps(route))
        evolved_constraints.append(probe_result)
        (run_dir / "lesson_probes.json").write_text(json.dumps(probe_report.to_dict(), indent=2), encoding="utf-8")
        if probe_report.verdict in {"error", "invalid"}:
            # A missing measurement cannot establish that the edit lost a lesson.
            console.print("[red]Lesson probe evaluation failed; no verdict. See lesson_probes.json.[/red]")
            return finish("evaluation_failed", failure_stage="lesson_probes",
                          failure_type=f"lesson_probe_{probe_report.verdict}", constraints_passed=None,
                          baseline_score=None, evolved_score=None, improvement=None, p_value=None)
    all_pass = _print_constraints(evolved_constraints)
    constraint_report = [
        {"name": c.constraint_name, "passed": c.passed, "message": c.message} for c in evolved_constraints
    ]
    if not all_pass:
        console.print("[red]✗ Evolved skill FAILED constraints — not deploying[/red]")
        return finish("constraints_failed", constraints_passed=False, constraints=constraint_report)

    # ── 8. Evaluate on holdout set ──────────────────────────────────────
    start_stage("holdout")
    console.print(f"\n[bold]Evaluating on holdout set ({len(holdout)} examples)[/bold]")
    if record_holdout:
        recorder = HoldoutRecorder(
            run_dir, metric=metric, models=factory.describe(), seed=config.seed,
            alpha=config.significance_alpha, trial_id=effective_trial, timestamp=timestamp,
            skill_name=skill["name"], baseline_sha256=metrics["baseline_sha256"],
            evolved_sha256=metrics["evolved_sha256"], examples=len(holdout),
            holdout_rows=dataset.holdout,
            protected_rule=protected,
            dataset_digest=ph.dataset_digest(dataset) if protected is not None else None)
        console.print(f"  Recording holdout evidence to {recorder.path} (local only; may contain sensitive text)")
    holdout_judge = recorder.capture_judge(judge) if recorder is not None and judge is not None else judge
    at, failed = {}, None
    try:
        with dspy.context(lm=task_lm):
            baseline_scores, evolved_scores, order = _score_pairs(
                baseline_module, optimized_module, holdout,
                make_skill_metric(holdout_judge, exact=metric == "exact", holdout=True),
                units, config.seed, recorder=recorder, at=at)
    except Exception as exc:
        failed = (type(exc).__name__, isinstance(exc, BudgetExhausted))
        metrics["holdout_failure"] = {**at, "timed_out": _is_timeout(exc)}
    if failed is not None:
        # Outside the handler, so the provider error is not chained: its message
        # and traceback can carry the held-out request or the response.
        kind, budget_spent = failed
        if budget_spent:
            return budget_stop("holdout")
        finish("evaluation_failed", failure_stage="holdout", failure_type=kind,
               baseline_score=None, evolved_score=None, improvement=None, p_value=None)
        where = f"{at['arm']} arm, case {at['case']}, {at['phase']}" if at else "before the first case"
        raise EvolutionError(f"Incomplete holdout ({kind}): {where}; no verdict")
    vetoed = False
    if protected is not None:
        # Exact scores, before the verdict's float conversion. Statistics stay as computed.
        audit = protected.evaluate(dataset, units, baseline_scores, evolved_scores)
        metrics["protected_holdout"] = audit
        vetoed = audit["verdict"] != ph.PASSED
    verdict = _holdout_verdict(units, baseline_scores, evolved_scores, seed=config.seed,
                               alpha=config.significance_alpha, metric=metric)
    if judge is not None:
        # Keep the exact inputs alongside the existing numeric JSON fields for replay.
        metrics["judge_unit_ratios"] = verdict["judge_unit_ratios"]
    if metric == "heuristic":
        metrics["heuristic_exact_max_n"] = verdict["heuristic_exact_max_n"]
        metrics["heuristic_histogram"] = verdict["heuristic_histogram"]
        metrics["heuristic_unit_ratios"] = verdict["heuristic_unit_ratios"]
    avg_baseline, avg_evolved = verdict["baseline_score"], verdict["evolved_score"]
    improvement, p_value, significant = verdict["improvement"], verdict["p_value"], verdict["significant"]
    base_units, new_units = verdict["baseline_unit_scores"], verdict["evolved_unit_scores"]
    baseline_scores, evolved_scores = verdict["baseline_scores"], verdict["evolved_scores"]

    # ── 9. Report results ───────────────────────────────────────────────
    table = Table(title="Evolution Results")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Evolved", justify="right")
    table.add_column("Change", justify="right")
    change_color = "green" if significant and not vetoed and metric != "heuristic" else ("yellow" if improvement > 0 else "red")
    table.add_row(
        "Holdout Score",
        f"{avg_baseline:.3f}",
        f"{avg_evolved:.3f}",
        f"[{change_color}]{improvement:+.3f}[/{change_color}]",
    )
    table.add_row("p-value (paired, one-sided)", "", f"{p_value:.3f}", f"α={config.significance_alpha}")
    table.add_row(
        "Skill Size",
        f"{len(baseline_full):,} chars",
        f"{len(evolved_full):,} chars",
        f"{len(evolved_full) - len(baseline_full):+,} chars",
    )
    table.add_row("Time to verdict", "", f"{time.monotonic() - run_start:.1f}s", "")
    console.print()
    console.print(table)

    if apply and significant and not vetoed and skill_path.read_text(encoding="utf-8") != baseline_full:
        finish("source_changed")
        raise EvolutionError("Skill changed during optimization; refusing to overwrite it")
    status = "not_improved"
    if significant:
        status = "protected_veto" if vetoed else "improved" if metric != "heuristic" else "proxy_gain"
    if apply and significant and not vetoed and probes is not None:
        # Reuse the frozen probes. A passing paraphrase can orphan the next run's anchors.
        invalid = [p.lesson_id for p in probes if lp.lesion_text(evolved_body, p.anchor) is None]
        if invalid:
            status = "apply_blocked"
            metrics["invalid_probe_anchors"] = invalid
    result = finish(
        status,
        constraints_passed=True,
        constraints=constraint_report,
        baseline_score=avg_baseline,
        evolved_score=avg_evolved,
        improvement=improvement,
        p_value=p_value,
        holdout_units=len(base_units),
        holdout_first_arm=order,
        baseline_unit_scores=base_units,
        evolved_unit_scores=new_units,
        baseline_scores=baseline_scores,
        evolved_scores=evolved_scores,
    )

    if protected is not None:
        for name, c in audit["categories"].items():
            console.print(f"  Protected {name}: {c['regressed_rows']} of {c['baseline_passing_rows']} passing rows broken; "
                          f"{c['baseline_passing_units']} passing units (need {protected.min_units})",
                          style="yellow" if c["regressed_rows"] or not c["covered"] else None, markup=False)

    if status == "protected_veto":
        why = ("the edit broke protected rows" if audit["verdict"] == ph.REGRESSION
               else "too few protected units passed before the edit to check for losses")
        console.print(f"[red]✗ Not promoting: {why}. The skill is unchanged; see protected_holdout in metrics.json.[/red]")
    elif status == "apply_blocked":
        console.print(
            "Not applied. Review the candidate and update missing or ambiguous probe anchors for "
            + ", ".join(metrics["invalid_probe_anchors"]), markup=False,
        )
    elif status == "proxy_gain":
        console.print("[yellow]Keyword overlap increased, not evidence of task quality. "
                      "Confirm with an independent evaluator on fresh cases.[/yellow]")
    elif significant:
        pct = improvement / max(0.001, avg_baseline) * 100
        console.print(f"\n[bold green]✓ Evolution improved skill by {improvement:+.3f} ({pct:+.1f}%, p={p_value:.3f})[/bold green]")
        console.print(f"  Review the diff: {run_dir}/skill.diff")
        if apply:
            skill_path.write_text(evolved_full, encoding="utf-8")
            console.print(f"  [bold]Applied[/bold] evolved skill to {skill_path} (baseline kept at {run_dir}/baseline_skill.md)")
    elif improvement > 0:
        console.print(
            f"\n[yellow]⚠ Holdout gain {improvement:+.3f} is not significant (p={p_value:.3f} ≥ {config.significance_alpha}).[/yellow]"
        )
        console.print("  Not treating this as an improvement. A larger holdout set makes real gains detectable.")
    else:
        console.print(f"\n[yellow]⚠ Evolution did not improve skill (change: {improvement:+.3f})[/yellow]")
        console.print("  Try: more iterations, better eval dataset, or different optimizer model")
    return result


@click.command()
@click.option("--skill", required=True, help="Skill name, or path to a SKILL.md / skill directory")
@click.option("--iterations", default=10, show_default=True,
              help="GEPA only: limit logical GEPA slots to this many times the train + val cases. "
                   "Feedback scoring, reflection and the holdout are extra")
@click.option("--eval-source", default="synthetic", show_default=True,
              type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None,
              help="golden: dataset dir or .jsonl to load. synthetic/sessiondb: where to save the built dataset")
@click.option("--optimizer", default="gepa", show_default=True, type=click.Choice(["gepa", "mipro"]),
              help="DSPy optimizer. GEPA edits the skill body reflectively; MIPROv2 proposes whole new instructions")
@click.option("--metric", "metric", default="judge", show_default=True, type=click.Choice(["judge", "heuristic", "exact"]),
              help="Fitness: LLM judge, exact golden answers (exact:<answer> or json:<object>), or diagnostic keyword overlap")
@click.option("--optimizer-model", default="", help="Required for live runs. Model for GEPA reflection / MIPROv2 proposals")
@click.option("--eval-model", default="", help="Required for live runs. Model that runs the skill; also the default judge")
@click.option("--judge-model", default=None, help="Judge model (default: --eval-model)")
@click.option("--dataset-model", default=None,
              help="synthetic only: model that writes the eval dataset (default: the judge model)")
@click.option("--api-base", default=None,
              help="OpenAI-compatible endpoint for all roles, e.g. http://127.0.0.1:8000/v1 (models need a provider prefix such as openai/)")
@click.option("--api-key-env", default=None, help="NAME of the env var holding the --api-base key (never the key itself)")
@click.option("--reflection-api-base", default=None, help="Separate endpoint for the reflection/optimizer model")
@click.option("--reflection-api-key-env", default=None, help="NAME of the env var holding the reflection endpoint key")
@click.option("--allow-remote-endpoint", is_flag=True, help="Permit a non-loopback/private (https) endpoint")
@click.option("--request-timeout", default=DEFAULT_TIMEOUT_SECONDS, show_default=True, type=float,
              help="Request timeout in seconds, excluding retry delays")
@click.option("--lm-retries", default=DEFAULT_NUM_RETRIES, show_default=True, type=int,
              help="Retries per LM request for transient errors (auth errors are not retried)")
@click.option("--max-lm-calls", default=None, type=int,
              help="Limit LM calls across roles, including cache hits; retries do not count separately")
@click.option("--max-wall-seconds", default=None, type=float,
              help="Refuse new LM calls after this many seconds; active calls and retries continue")
@click.option("--no-response-cache", is_flag=True,
              help="Bypass DSPy response caching for all model roles in this run. May increase API costs.")
@click.option("--served-task-model", help="Require this exact provider-reported ID on task responses")
@click.option("--served-judge-model", help="Require this exact provider-reported ID on judge responses")
@click.option("--served-dataset-model", help="Require this provider ID for synthetic dataset generation")
@click.option("--served-relevance-model", help="Require this provider ID for session relevance scoring")
@click.option("--served-reflection-model", help="Require this provider ID for optimizer proposals")
@click.option("--trial-id", default=None,
              help="Separate task and judge response caches by trial. New tags may increase costs. "
                   "Reuse a tag to allow cache hits. Tags are saved in metrics; do not use secrets.")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo (default: auto-discover)")
@click.option("--output-dir", default=None, help="Where run artifacts are written (default: ./output)")
@click.option("--run-tests", is_flag=True, help="Run the hermes-agent pytest suite as a constraint gate")
@click.option("--apply", is_flag=True, help="Overwrite the source SKILL.md when the evolved skill significantly improves")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
@click.option("--allow-session-data", is_flag=True, help="Allow sending session content to model providers")
@click.option("--score-saved-task", is_flag=True, help="Send the saved task to --eval-model for relevance scoring (first 2,000 raw characters, then scrubbed)")
@click.option("--claude-projects", is_flag=True, help="Include Claude project transcripts with session consent")
@click.option("--protect-category", "protected_categories", multiple=True,
              help="Holdout category whose passing rows must keep passing. Repeat for more. "
                   "Needs --protect-pass-threshold and --protect-min-units")
@click.option("--protect-pass-threshold", "protected_pass_threshold", default=None, type=float,
              help="Row score that counts as a pass for protected categories (above 0, at most 1)")
@click.option("--protect-min-units", "protected_min_units", default=None, type=int,
              help="Independent holdout units per protected category that must pass before the edit")
@click.option("--cap-task-starts", is_flag=True,
              help="GEPA only: start each search case once and count it. By default DSPy may repeat cases "
                   "that run past 120s. LM retries, reflection and the holdout are extra")
@click.option("--no-lesson-probes", is_flag=True, help="Skip the SKILL.probes.jsonl behavioral gate")
@click.option("--record-holdout", is_flag=True,
              help="Write holdout_evidence.jsonl (responses, judge feedback, scores) for offline verdict replay. "
                   "Local only; may contain sensitive text. Capped at 8 MiB.")
def main(skill, iterations, eval_source, dataset_path, optimizer, metric, optimizer_model, eval_model,
         judge_model, dataset_model, api_base, api_key_env, reflection_api_base, reflection_api_key_env,
         allow_remote_endpoint,
         request_timeout, lm_retries, no_response_cache, max_lm_calls, max_wall_seconds,
         hermes_repo, output_dir, run_tests, apply, dry_run, allow_session_data, no_lesson_probes, claude_projects,
         score_saved_task, trial_id, served_task_model, served_judge_model, served_dataset_model,
         served_relevance_model, served_reflection_model, protected_categories, protected_pass_threshold,
         protected_min_units, cap_task_starts, record_holdout):
    """Evolve a Hermes Agent skill using DSPy + GEPA optimization."""
    try:
        result = evolve(
            skill_name=skill,
            iterations=iterations,
            eval_source=eval_source,
            dataset_path=dataset_path,
            optimizer_model=optimizer_model,
            eval_model=eval_model,
            hermes_repo=hermes_repo,
            run_tests=run_tests,
            dry_run=dry_run,
            optimizer=optimizer,
            metric=metric,
            apply=apply,
            output_dir=output_dir,
            allow_session_data=allow_session_data,
            lesson_probes=not no_lesson_probes,
            record_holdout=record_holdout,
            claude_projects=claude_projects,
            score_saved_task=score_saved_task,
            judge_model=judge_model,
            dataset_model=dataset_model,
            api_base=api_base,
            api_key_env=api_key_env,
            reflection_api_base=reflection_api_base,
            reflection_api_key_env=reflection_api_key_env,
            allow_remote_endpoint=allow_remote_endpoint,
            request_timeout=request_timeout,
            lm_retries=lm_retries,
            no_response_cache=no_response_cache,
            served_task_model=served_task_model,
            served_judge_model=served_judge_model,
            served_dataset_model=served_dataset_model,
            served_relevance_model=served_relevance_model,
            served_reflection_model=served_reflection_model,
            max_lm_calls=max_lm_calls,
            max_wall_seconds=max_wall_seconds,
            trial_id=trial_id,
            protected_categories=protected_categories,
            protected_pass_threshold=protected_pass_threshold,
            protected_min_units=protected_min_units,
            cap_task_starts=cap_task_starts,
        )
    except GoldenCaseError as e:
        console.print(f"✗ {e}", style="red", markup=False)
        sys.exit(EXIT_ERROR)
    except EvolutionError as e:
        console.print(f"[red]✗ {e}[/red]")
        sys.exit(EXIT_ERROR)
    sys.exit(STATUS_EXIT_CODES.get(result["status"], EXIT_ERROR))


if __name__ == "__main__":
    main()