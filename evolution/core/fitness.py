"""Fitness functions for evaluating evolved artifacts.

Two scorers share one metric interface:

- ``LLMJudge`` — rubric-based LLM-as-judge (correctness / procedure /
  conciseness) that also returns actionable textual feedback. GEPA reads that
  feedback when it reflects on failures, so this is the default.
- ``heuristic_score`` — free, offline keyword-overlap proxy against the
  expected-behavior rubric. Useful for smoke runs and tests; a weak signal.

``make_skill_metric`` adapts either scorer to the metric signature GEPA
(``gold, pred, trace, pred_name, pred_trace``) and MIPROv2 / plain evaluation
(``example, pred, trace``) call.
"""

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Callable, Optional

import dspy

from evolution.core.config import EvolutionConfig
from evolution.core.models import TrackedChainOfThought


@dataclass
class FitnessScore:
    """Multi-dimensional fitness score."""
    correctness: float = 0.0  # Did the agent produce correct output? (0-1)
    procedure_following: float = 0.0  # Did it follow the skill's procedure? (0-1)
    conciseness: float = 0.0  # Was it appropriately concise? (0-1)
    length_penalty: float = 0.0  # Penalty for being too verbose (0-1, 0 = no penalty)
    feedback: str = ""  # Textual feedback for GEPA's reflective analysis

    def holdout_composite(self) -> Fraction:
        """Weight the parsed decimal scores without splitting ties before the paired test."""
        c, p, q, penalty = (Fraction(str(x)) for x in (
            self.correctness, self.procedure_following, self.conciseness, self.length_penalty))
        return max(Fraction(0), (5 * c + 3 * p + 2 * q) / 10 - penalty)

    @property
    def composite(self) -> float:
        """Weighted composite score."""
        raw = (
            0.5 * self.correctness
            + 0.3 * self.procedure_following
            + 0.2 * self.conciseness
        )
        return max(0.0, raw - self.length_penalty)


class JudgeSignature(dspy.Signature):
    """Evaluate an agent's response against an expected-behavior rubric.

    Score the response on three dimensions (0.0 to 1.0 each):
    1. correctness: Did the response correctly address the task?
    2. procedure_following: Did it take the approach the rubric expects?
    3. conciseness: Was it appropriately concise without omitting important info?

    Then give specific, actionable feedback: what the response got wrong or
    missed relative to the rubric, phrased so the agent's instructions could be
    revised to fix it. Judge the response only against the task and rubric.
    """
    task_input: str = dspy.InputField(desc="The task the agent was given")
    expected_behavior: str = dspy.InputField(desc="Rubric describing what a good response looks like")
    agent_output: str = dspy.InputField(desc="The agent's actual response")
    # Keep scores as text until validation: DSPy float fields coerce true/false to 1/0.
    correctness: str = dspy.OutputField(desc="Score 0.0-1.0: Did the response correctly address the task?")
    procedure_following: str = dspy.OutputField(desc="Score 0.0-1.0: Did it follow the expected procedure?")
    conciseness: str = dspy.OutputField(desc="Score 0.0-1.0: Appropriately concise?")
    feedback: str = dspy.OutputField(desc="Specific, actionable feedback on what could be improved")


class InvalidJudgeScore(ValueError):
    """A malformed judge field; never include the response in reports."""


def _judge_dimension(value) -> float:
    text = str(value).strip()
    # Chat replies may quote a numeric field even outside JSON.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    try:
        # Check before binary rounding can turn an invalid value into 1 or -0.
        score = Decimal(text)
    except InvalidOperation:
        raise InvalidJudgeScore("Judge dimensions must be numeric") from None
    if not score.is_finite() or not 0 <= score <= 1:
        raise InvalidJudgeScore("Judge dimensions must be in [0, 1]")
    return float(score)


class _JudgeJSON(dspy.JSONAdapter):
    def parse(self, signature, completion):
        # DSPy's JSON repair parser otherwise rounds bare numbers before
        # string fields see them. Require one unambiguous JSON object.
        def unique(pairs):
            if len(dict(pairs)) != len(pairs):
                raise InvalidJudgeScore("Duplicate judge field")
            return dict(pairs)

        text = completion.strip()
        if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
            text = text.split("\n", 1)[1][:-3]
        try:
            fields = json.loads(text, parse_float=str, object_pairs_hook=unique)
        except (ValueError, RecursionError):
            # Keep parse failures in DSPy's adapter accounting, without raw text.
            raise dspy.AdapterParseError("JSONAdapter", signature, "[omitted]") from None
        if not isinstance(fields, dict):
            raise dspy.AdapterParseError("JSONAdapter", signature, "[omitted]")
        return super().parse(signature, json.dumps(fields))


def _judge_adapter():
    # Preserve the configured adapter and DSPy's implicit XML wire format.
    from copy import copy
    from functools import partial

    adapter = dspy.settings.adapter
    if adapter is None:
        adapter = dspy.XMLAdapter(use_native_function_calling=True)
    if type(adapter) is dspy.JSONAdapter:
        return _JudgeJSON(callbacks=adapter.callbacks, use_native_function_calling=adapter.use_native_function_calling,
                          parallel_tool_calls=adapter.parallel_tool_calls)
    if type(adapter) in (dspy.ChatAdapter, dspy.XMLAdapter):
        adapter = copy(adapter)
        adapter._make_json_adapter_fallback = partial(
            _JudgeJSON, use_native_function_calling=adapter.use_native_function_calling,
            parallel_tool_calls=adapter.parallel_tool_calls)
    return adapter


class LLMJudge:
    """LLM-as-judge scorer with rubric-based evaluation.

    Scores agent outputs on multiple dimensions and provides
    textual feedback that GEPA can use for reflective mutation.
    """

    # Kept as a class attribute for backwards compatibility.
    JudgeSignature = JudgeSignature

    def __init__(self, config: EvolutionConfig, lm: Optional[dspy.LM] = None):
        self.failed = False
        self.config = config
        self.judge = TrackedChainOfThought(JudgeSignature)
        # Build the LM once; temperature 0 keeps repeat judgments of the same
        # output stable (DSPy's cache then makes them identical).
        self.lm = lm if lm is not None else dspy.LM(config.judge_model or config.eval_model, temperature=0.0)

    def score(
        self,
        task_input: str,
        expected_behavior: str,
        agent_output: str,
        artifact_size: Optional[int] = None,
        max_size: Optional[int] = None,
    ) -> FitnessScore:
        """Score an agent output using LLM-as-judge."""
        try:
            with dspy.context(lm=self.lm, adapter=_judge_adapter()):
                result = self.judge(
                    task_input=task_input,
                    expected_behavior=expected_behavior,
                    agent_output=agent_output,
                )
            scores = tuple(_judge_dimension(x) for x in (
                result.correctness, result.procedure_following, result.conciseness))
        except Exception:
            # DSPy may swallow a metric error and continue with a zero score.
            # Remember it even if subsequent evaluations succeed.
            self.failed = True
            raise

        # Length penalty
        length_penalty = 0.0
        if artifact_size is not None and max_size:
            ratio = artifact_size / max_size
            if ratio > 0.9:
                # Penalty ramps from 0 at 90% to 0.3 at 100%+
                length_penalty = min(0.3, (ratio - 0.9) * 3.0)

        return FitnessScore(
            correctness=scores[0],
            procedure_following=scores[1],
            conciseness=scores[2],
            length_penalty=length_penalty,
            feedback=str(result.feedback or ""),
        )


# ── Heuristic scorer ─────────────────────────────────────────────────────

_STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the
    this to was were will with should would could must may can do does not no
    if then than so such into about over under what when where which who how
    response good agent user""".split()
)


def _keywords(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9][a-z0-9_\-]*", text.lower())
        if len(w) > 2 and w not in _STOPWORDS
    }


def heuristic_score(expected_behavior: str, agent_output: str) -> tuple[float, str]:
    """Keyword-overlap proxy between the rubric and the output.

    Returns (score in [0, 1], feedback). Empty output scores 0.
    """
    if not agent_output.strip():
        return 0.0, "The response was empty."
    expected = _keywords(expected_behavior)
    if not expected:
        return 0.5, "No rubric keywords to compare against."
    got = _keywords(agent_output)
    overlap = len(expected & got) / len(expected)
    missing = sorted(expected - got)
    feedback = (
        "Response covers the rubric's key terms."
        if not missing
        else "Response did not address these rubric terms: " + ", ".join(missing[:15])
    )
    return min(1.0, 0.3 + 0.7 * overlap), feedback


def heuristic_ratio(expected_behavior: str, agent_output: str) -> Fraction:
    """Exact holdout counterpart of heuristic_score; keeps equal keyword changes tied."""
    if not agent_output.strip():
        return Fraction(0)
    expected = _keywords(expected_behavior)
    if not expected:
        return Fraction(1, 2)
    return Fraction(3, 10) + Fraction(7, 10) * Fraction(len(expected & _keywords(agent_output)), len(expected))


def _canonical_object(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    def reject(_):
        raise ValueError("Only integer JSON numbers supported")

    obj = json.loads(text, object_pairs_hook=unique, parse_float=reject, parse_constant=reject)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    # Canonical text keeps true distinct from 1, including inside arrays.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def exact_target(expected):
    if expected.startswith("json:"):
        return _canonical_object(expected[5:])
    if not expected.startswith("exact:") or not expected[6:].strip():
        raise ValueError("Missing exact answer")
    return expected[6:].strip()


def make_skill_metric(
    judge: Optional[LLMJudge] = None,
    artifact_size: Optional[int] = None,
    max_size: Optional[int] = None,
    *, exact: bool = False, holdout: bool = False,
) -> Callable:
    """Build a DSPy/GEPA-compatible metric.

    With ``judge`` the metric uses LLM-as-judge scoring, otherwise the
    heuristic scorer unless exact=True selects literal golden answers. When GEPA asks for predictor-level feedback
    (``pred_name`` is set) the metric returns ``dspy.Prediction(score,
    feedback)``; otherwise it returns a bare float, which is what MIPROv2 and
    ordinary evaluation expect. For ``holdout=True``, preserve judge and
    keyword ratios as fractions; never pass that metric to the optimizer.
    """

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None, *args, **kwargs):
        agent_output = str(getattr(pred, "output", "") or "")
        expected = str(getattr(gold, "expected_behavior", "") or "")
        task = str(getattr(gold, "task_input", "") or "")

        if exact:
            target = exact_target(expected)
            if not isinstance(getattr(pred, "output", None), str) or not agent_output.strip():
                raise ValueError("Missing exact response")
            actual = agent_output.strip()
            structured = expected.startswith("json:")
            if structured:
                try:
                    actual = _canonical_object(actual)
                except (ValueError, RecursionError):
                    actual = None
            score = float(actual == target)
            if score:
                feedback = "Exact match."
            elif structured:
                feedback = ("Return only a JSON object, no prose, duplicate keys or decimal numbers."
                            if actual is None else "Check the requested keys, types and values; omit extra fields.")
            elif target in agent_output:
                feedback = "The target string occurs inside extra text. Return only the answer, no explanation."
            else:
                feedback = "Returned a different value. Check the task and return the literal answer only."
        elif not agent_output.strip():
            score, feedback = 0.0, "The response was empty."
        elif judge is not None:
            # Infrastructure failures are not measurements. In particular, do
            # not mix a fallback proxy with rubric scores on the holdout.
            fs = judge.score(task_input=task, expected_behavior=expected, agent_output=agent_output,
                             artifact_size=artifact_size, max_size=max_size)
            if holdout:
                return fs.holdout_composite()
            score, feedback = fs.composite, fs.feedback
        elif holdout:
            return heuristic_ratio(expected, agent_output)
        else:
            score, feedback = heuristic_score(expected, agent_output)

        if not math.isfinite(score):
            raise ValueError("Non-finite score")
        score = min(1.0, max(0.0, float(score)))
        if pred_name is not None:
            return dspy.Prediction(score=score, feedback=feedback)
        return score

    return metric


# Backwards-compatible heuristic metric (no LLM calls).
skill_fitness_metric = make_skill_metric()


def _parse_score(value) -> float:
    """Parse a score value, handling various LLM output formats.

    Accepts floats, numeric strings, percentages ("85%") and fractions
    ("8/10"). Scores on a 0-10 or 0-100 scale are normalized to 0-1.
    """
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        text = str(value).strip()
        frac = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
        pct = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*%", text)
        num_match = re.search(r"-?\d+(?:\.\d+)?", text)
        if frac and float(frac.group(2)) > 0:
            num = float(frac.group(1)) / float(frac.group(2))
        elif pct:
            num = float(pct.group(1)) / 100.0
        elif num_match:
            num = float(num_match.group())
        else:
            return 0.5  # Neutral on parse failure
    if num > 1.0:
        num = num / 10.0 if num <= 10.0 else num / 100.0
    return min(1.0, max(0.0, num))