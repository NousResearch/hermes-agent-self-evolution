"""GEPA search over one target text, through gepa's supported adapter API.

``gepa.optimize`` (the engine behind ``dspy.GEPA``) is driven with a custom
``GEPAAdapter``: ``evaluate`` scores a candidate text by exact label match
under a pluggable policy, ``make_reflective_dataset`` turns misroutes into
feedback, and ``propose_new_texts`` is a constraint-checked proposer. The
budget is ``max_metric_calls`` (a supported GEPA budget; ``max_steps`` does
not exist), the seed and run_dir are explicit, and nothing falls back to a
different optimizer on error.

Two proposers:
- ``TermFeedbackProposer`` (offline, deterministic): appends request terms
  from missed train cases and drops terms that caused false positives.
- ``LMProposer`` (live): asks a reflection LM for a revision within budget,
  re-asks once with the named violation, else keeps the parent text.
Both are checked by ``target_problems`` — the same check the final gate uses.
"""

from __future__ import annotations

import re
from threading import Lock
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import mean
from typing import Any

from filelock import FileLock, Timeout
from gepa.core.adapter import EvaluationBatch

from evolution.core.constraints import code_span_retention
from evolution.targets.contract import ContractError, DecisionExample, Suite, complete_scenarios
from evolution.targets.policy import NO_DECISION, Policy, PolicyError, tokens

COMPONENT = "target_text"


def target_problems(text: str, suite: Suite) -> list[str]:
    """Constraint violations for a candidate target text (empty = valid)."""
    t = suite.target
    found = []
    if not text.strip():
        found.append("text is empty")
    limit = min(t.max_chars, int(len(t.text) * (1 + t.max_growth)))
    if len(text) > limit:
        found.append(f"{len(text)} chars exceeds limit {limit}")
    for pat in t.protected:
        if pat not in text:
            found.append(f"lost protected content /{pat}/")
    retention, lost = code_span_retention(text, t.text)
    if retention < 1.0:
        found.append(f"dropped code spans: {'; '.join(lost[:5])}")
    return found


@dataclass
class Scored:
    scores: list[float | Fraction]
    predictions: list[str]

    @property
    def mean(self) -> float:
        return float(mean(self.scores)) if self.scores else 0.0


def score_text(policy: Policy, suite: Suite, text: str, examples: list[DecisionExample]) -> Scored:
    """Exact-match scores. ``PolicyError`` propagates: incomplete is not zero."""
    cards = suite.cards_with(text)
    preds = [policy.decide(cards, e.request) for e in examples]
    return Scored([1.0 if p == e.gold else 0.0 for p, e in zip(preds, examples)], preds)


class TargetAdapter:
    def __init__(self, suite: Suite, policy: Policy, proposer, limit: int):
        self.suite = suite
        self.policy = policy
        self.proposer = proposer
        self.limit = limit
        self.calls = 0
        self.lock = Lock()
        # GEPA may swallow a failed proposal and retry even with raise_on_exception.
        self.failure: PolicyError | None = None

    def evaluate(self, batch, candidate, capture_traces=False):
        # Final backstop if GEPA changes its iteration shape. Never score a partial batch.
        with self.lock:
            if self.calls + len(batch) > self.limit:
                raise ContractError("GEPA batch exceeds remaining search metric budget")
            self.calls += len(batch)
        if self.failure:
            raise self.failure
        try:
            s = score_text(self.policy, self.suite, candidate[COMPONENT], batch)
        except PolicyError as exc:
            self.failure = exc
            raise
        traj = [{"example": e, "pred": p} for e, p in zip(batch, s.predictions)] if capture_traces else None
        return EvaluationBatch(outputs=s.predictions, scores=s.scores, trajectories=traj)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        label = self.suite.target.label
        rows = []
        for tr, score in zip(eval_batch.trajectories or [], eval_batch.scores):
            e, pred = tr["example"], tr["pred"]
            if score >= 1.0:
                fb = "correct"
            elif e.gold == label:
                fb = f"missed: should have chosen {label}, chose {pred}"
            elif pred == label:
                fb = f"false positive: chose {label}, correct was {e.gold}"
            else:
                fb = f"wrong between other options: chose {pred}, correct was {e.gold}"
            rows.append({"Inputs": e.request, "Generated Outputs": pred, "Feedback": fb})
        return {c: rows for c in components_to_update}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        if self.failure:
            raise self.failure
        try:
            return {
                c: self.proposer(candidate[c], list(reflective_dataset.get(c, [])), self.suite)
                for c in components_to_update
            }
        except Exception as exc:
            self.failure = exc if isinstance(exc, PolicyError) else PolicyError(type(exc).__name__)
            raise self.failure


class TermFeedbackProposer:
    """Offline proposer: edit the target's vocabulary from train feedback only."""

    def __init__(self, max_terms: int = 4, min_support: int = 2):
        self.max_terms = max_terms
        # A term must recur in >= min_support distinct missed requests: one-off
        # identifiers (``load_config``) memorize train cases and do not transfer.
        self.min_support = min_support
        self.rejected = 0
        # Missed train requests seen across GEPA minibatches (train feedback only).
        self.missed_seen: dict[str, set[str]] = {}

    def __call__(self, current: str, rows: list[dict[str, Any]], suite: Suite) -> str:
        have = set(tokens(current))
        harmful = Counter()
        for r in rows:
            fb = r["Feedback"]
            if fb.startswith("missed"):
                self.missed_seen[r["Inputs"]] = set(tokens(r["Inputs"]))
            elif fb.startswith("false positive"):
                harmful.update(t for t in set(tokens(r["Inputs"])) if t in have)
        missed = Counter(t for toks in self.missed_seen.values() for t in toks if t not in have)
        text = current
        # Edit only the "Covers:" line we added; the baseline may end with one of its own.
        baseline = suite.target.text
        start = len(baseline) if text.startswith(baseline) else 0
        m = re.compile(r"\s*Covers: ([^.]*)\.$").search(text, start)
        added = [w.strip() for w in m.group(1).split(",")] if m else []
        added = [w for w in added if w and w not in harmful]
        # Set iteration order varies between processes, so break count ties by name.
        ranked = sorted(missed.items(), key=lambda item: (-item[1], item[0]))
        fresh = [t for t, c in ranked if c >= self.min_support and t not in added]
        base = text[: m.start()] if m else text
        # An oversized term must not displace every shorter term ranked after it.
        accepted = 0
        for term in fresh:
            if accepted >= self.max_terms:
                break
            trial = base + f" Covers: {', '.join([*added, term])}."
            if not target_problems(trial, suite):
                added.append(term)
                accepted += 1
        proposal = base + (f" Covers: {', '.join(added)}." if added else "")
        while target_problems(proposal, suite) and added:
            added.pop()  # shed the newest term until the budget holds
            proposal = base + (f" Covers: {', '.join(added)}." if added else "")
        if target_problems(proposal, suite):
            self.rejected += 1
            return current
        return proposal


LM_TEMPLATE = """You are revising the {kind} text for the option "{label}" that an AI agent sees when choosing among: {labels}.

Current text:
<text>
{current}
</text>

Recent decisions with feedback:
{feedback}

Revise the text so the agent picks "{label}" exactly when it should. Keep every protected phrase, command and code span. Revise, don't rewrite. At most {limit} characters.
{issues}Return only the revised text between <text> and </text>."""


class _FileLogger:
    """GEPA ``LoggerProtocol`` sink: keep iteration logs out of the CLI's JSON stdout."""

    def __init__(self, path: Path | None):
        self.path = path

    def log(self, message: str):
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(message + "\n")


class LMProposer:
    DEFAULT_MAX_TOKENS = 4000

    def __init__(self, lm, max_attempts: int = 2, *, max_tokens: int = DEFAULT_MAX_TOKENS):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ContractError("reflection max_tokens must be a positive integer")
        self.max_tokens = max_tokens
        self.lm = lm
        self.max_attempts = max(1, max_attempts)
        self.rejected = 0

    def __call__(self, current: str, rows: list[dict[str, Any]], suite: Suite) -> str:
        t = suite.target
        limit = min(t.max_chars, int(len(t.text) * (1 + t.max_growth)))
        fb = "\n".join(f"- request: {r['Inputs']!r} -> {r['Feedback']}" for r in rows[:12])
        issues = ""
        for _ in range(self.max_attempts):
            prompt = LM_TEMPLATE.format(
                kind=t.kind.replace("_", " "), label=t.label, labels=", ".join(suite.labels),
                current=current, feedback=fb, limit=limit, issues=issues,
            )
            # String calls discard provider metadata before the identity check.
            from dspy.lm15 import Config, Message, Request
            response = self.lm(Request(model=self.lm.model, messages=(Message.user(prompt),),
                                       config=Config(temperature=1.0, max_tokens=self.max_tokens)))
            out = response.text or ""
            m = re.search(r"<text>\s*(.*?)\s*</text>", out, re.DOTALL)
            proposal = m.group(1).strip() if m else ""
            problems = target_problems(proposal, suite)
            if not problems:
                return proposal
            issues = f"Your previous attempt was rejected because: {'; '.join(problems)}.\n"
        self.rejected += 1
        return current


def select_complete(result, val: list[DecisionExample]) -> tuple[int, list[int]]:
    """Pick a candidate using only the validation rows GEPA already scored.

    The gate refuses text that does not beat the baseline on both the mean and
    complete scenarios, so prefer the best mean among candidates that do. Keep
    GEPA's choice when none does; the gate then reports why it fails.
    """
    return _select(result, val)


def _select(result, val: list[DecisionExample], rivals=()) -> tuple[int, list[int]]:
    """``select_complete``, preferring candidates that also beat each rival's row scores."""
    expected = set(range(len(val)))
    if len(result.val_subscores) != len(result.candidates) or any(
        set(sub) != expected for sub in result.val_subscores
    ):
        return result.best_idx, []  # Sparse evaluations cannot support a paired comparison.
    rows = [[sub[i] for i in range(len(val))] for sub in result.val_subscores]
    complete = [sum(complete_scenarios(val, r).values()) for r in rows]
    keys = [(sum(r), c) for r, c in zip(rows, complete, strict=True)]
    # Candidate 0 is the baseline; ties go to the earliest candidate.
    baseline = result.candidates[0][COMPONENT].split()
    eligible = [i for i, (total, c) in enumerate(keys)
                if total > keys[0][0] and c > keys[0][1]
                and result.candidates[i][COMPONENT].split() != baseline]
    bars = [(sum(r), sum(complete_scenarios(val, r).values())) for r in rivals]
    # If nobody clears the rivals, keep the choice made against the baseline alone.
    eligible = [i for i in eligible if all(keys[i][0] > t and keys[i][1] > c for t, c in bars)] or eligible
    if result.best_idx in eligible:
        return result.best_idx, complete  # Never replace a potentially deployable winner on a tie.
    return max(eligible, key=keys.__getitem__, default=result.best_idx), complete


DEFAULT_MINIBATCH = 4


def iteration_reserve(n_train: int, n_val: int, minibatch: int = DEFAULT_MINIBATCH) -> int:
    """With merge disabled, allow two minibatches and one full validation."""
    return 2 * min(minibatch, n_train) + n_val


def run_gepa(
    suite: Suite,
    policy: Policy,
    proposer,
    train: list[DecisionExample],
    val: list[DecisionExample],
    *,
    max_metric_calls: int,
    seed: int,
    run_dir: Path | None,
    minibatch: int = DEFAULT_MINIBATCH,
) -> dict:
    return _search(suite, policy, proposer, train, val, max_metric_calls=max_metric_calls,
                   seed=seed, run_dir=run_dir, minibatch=minibatch)[0]


@contextmanager
def _claim_run_dir(run_dir):
    if not run_dir:
        yield None
        return
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock = FileLock(run_dir / ".gepa.lock").acquire(timeout=0)
    except Timeout as exc:
        raise ContractError(f"GEPA search already running in {run_dir}; use a fresh run_dir") from exc
    with lock:
        # GEPA silently resumes old candidates and scores, even for a different split.
        if (run_dir / "gepa_state.bin").exists():
            raise ContractError(f"GEPA checkpoint already exists in {run_dir}; use a fresh run_dir")
        yield run_dir


def _search(suite, policy, proposer, train, val, *, max_metric_calls, seed, run_dir,
            minibatch=DEFAULT_MINIBATCH) -> tuple[dict, Any]:
    """``run_gepa`` plus GEPA's own result, which the CLI needs to choose again in the gate."""
    import gepa

    if type(max_metric_calls) is not int or max_metric_calls < len(val):
        raise ContractError(f"search needs at least {len(val)} calls for baseline validation")
    adapter = TargetAdapter(suite, policy, proposer, max_metric_calls)
    batch_size = min(minibatch, len(train))
    reserve = iteration_reserve(len(train), len(val), minibatch)

    # GEPA's built-in stopper only checks the total *after* the iteration.
    def stop_before_overrun(state):
        return adapter.failure is not None or adapter.calls + reserve > max_metric_calls

    with _claim_run_dir(run_dir) as path:
        result = gepa.optimize(
            seed_candidate={COMPONENT: suite.target.text},
            trainset=train,
            valset=val,
            adapter=adapter,
            max_metric_calls=max_metric_calls,
            reflection_minibatch_size=batch_size,
            stop_callbacks=[stop_before_overrun],
            use_merge=False,
            candidate_selection_strategy="pareto",
            skip_perfect_score=True,
            seed=seed,
            run_dir=str(path) if path else None,
            logger=_FileLogger(path / "gepa.log" if path else None),
            raise_on_exception=True,
            display_progress_bar=False,
        )
    if adapter.failure:
        raise adapter.failure
    best_idx, extra = result.best_idx, {}
    if suite.required_variants is not None:
        best_idx, complete = select_complete(result, val)
        extra = {"val_complete": complete, "gepa_best_idx": result.best_idx, "selected_idx": best_idx}
    best = result.candidates[best_idx][COMPONENT]
    return {
        "best_text": best,
        "num_candidates": len(result.candidates),
        "val_scores": list(result.val_aggregate_scores),
        "metric_calls": adapter.calls,
        "metric_limit": max_metric_calls,
        "proposer_rejections": getattr(proposer, "rejected", 0),
        **extra,
    }, result
