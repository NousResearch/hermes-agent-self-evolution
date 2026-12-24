"""Lesson probes: a lesion-validated behavioral gate for incident-derived lessons.

Problem (#200): the eval set is drawn from ordinary tasks, so a lesson that only
matters in a rare situation is invisible to the fitness score. Deleting it reads
as "more concise" and scores higher. Text retention checks cannot tell whether a
lesson ever changed what the agent does.

A *probe* is a scenario that reproduces the original incident plus an
expectation on the agent's output. A *lesion* removes the anchored paragraph
or a verified insertion from the baseline skill. A probe is trusted only if it
discriminates — baseline passes, lesion fails — and only discriminating probes
gate the candidate:

    discriminating  baseline passes, lesion fails  -> candidate must pass
    dead            baseline passes, lesion passes -> reported, never gates
    broken          baseline fails                 -> reported, never gates
    error           responder raised / bad output  -> gate fails closed

A dead probe may be dead because a *paraphrase* elsewhere keeps the behavior, so
the behavior can still be lost in a candidate that deletes both copies (#355).
The opt-in header flag ``"diagnose_dead": true`` samples the candidate on dead
probes and reports a lost behavior separately (``ProbeOutcome.lost_behavior``,
``ProbeReport.lost_behaviors``); it never changes attribution or the verdict.
The ``probes × 3 arms × samples`` preflight already bounds these calls.

Sidecar handling fails closed: ``SKILL.probes.jsonl`` absent means "no gate"
(lesson-like passages are listed as unguarded); present but malformed, oversized,
ambiguous or orphaned means the gate fails. A present sidecar whose probes all
turn out dead or broken also fails, since it guards nothing. A probe marked
``required: true`` must discriminate even when other probes already gate.

Opt-in is explicit: the sidecar's first entry is a header
``{"lesson_probes": {"version": 1, "samples": N, "max_model_calls": M}}``. The worst case,
``probes × 3 arms × samples``, must fit ``M``, and this is checked at load time before any model call.
Each arm is sampled ``N ≥ 2`` times with independent, uncached calls. If baseline or lesion samples disagree
(A/A), the probe is vetoed as ``unstable``. A candidate whose samples are mixed is ``inconclusive``, which is
not a regression. Enumerated probes (``choices`` and ``expect``) match the final answer line exactly, never
by substring.

Salvaged from #202 (lesion-validated lesson probes) and #201 (lesson-loss as the
failure mode behind #200). This module has no LLM dependency: the agent is an
injected ``(skill_text, scenario) -> output`` callable. ``extractive_responder``
is an offline deterministic stand-in used for tests and ``--responder extractive``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

Responder = Callable[[str, str], str]

SIDECAR_NAME = "SKILL.probes.jsonl"
MAX_SIDECAR_BYTES = 64 * 1024
MAX_PROBES = 25
MAX_FIELD_CHARS = 2000
MAX_PHRASES = 10
MAX_OUTPUT_CHARS = 20_000
_KEYS = {"lesson_id", "anchor", "scenario", "must_include", "must_not_include", "must_include_any",
         "choices", "expect", "note", "prior_body_sha256", "required"}
_HEADER_KEYS = {"version", "samples", "max_model_calls"}
_HEADER_OPTIONAL_KEYS = {"diagnose_dead"}
MIN_SAMPLES, MAX_SAMPLES = 2, 5
MAX_MODEL_CALLS = MAX_PROBES * 3 * MAX_SAMPLES
MAX_CHOICES = 10
_ANSWER_PREFIX = re.compile(r"^(?:final\s+)?answer\s*[:\-]\s*", re.IGNORECASE)


class UnparseableChoice(ValueError):
    """No observable decision. Do not treat this as choosing the wrong answer."""


class ProbeFileError(ValueError):
    """The sidecar exists but cannot be trusted; the gate must fail closed."""


@dataclass(frozen=True)
class LessonProbe:
    lesson_id: str
    anchor: str
    scenario: str
    must_include: tuple[str, ...] = ()
    must_not_include: tuple[str, ...] = ()
    must_include_any: tuple[str, ...] = ()
    choices: tuple[str, ...] = ()
    expect: Optional[str] = None
    prior_body_sha256: Optional[str] = None
    required: bool = False

    def lesion(self, baseline: str) -> Optional[str]:
        if self.prior_body_sha256 is None:
            return lesion_text(baseline, self.anchor)
        # The exact span includes its delimiters. Reject even overlapping matches.
        pos = baseline.find(self.anchor)
        if pos < 0 or pos != baseline.rfind(self.anchor):
            return None
        prior = baseline[:pos] + baseline[pos + len(self.anchor):]
        return prior if hashlib.sha256(prior.encode()).hexdigest() == self.prior_body_sha256 else None

    @property
    def prompt(self) -> str:
        """Scenario as sent to the agent; enumerated probes ask for a final ANSWER line."""
        if not self.choices:
            return self.scenario
        return (f"{self.scenario}\n\nEnd your reply with one final line of the form `ANSWER: <choice>`, "
                f"where <choice> is exactly one of: {' | '.join(self.choices)}")

    def check(self, output: str) -> tuple[bool, str]:
        if len(output) > MAX_OUTPUT_CHARS:
            raise ValueError("oversized response")
        if self.choices:
            got = parse_choice(output, self.choices)
            if got is None:
                raise UnparseableChoice("no single enumerated answer on the final line")
            return (got == self.expect), f"answered {got!r}, expected {self.expect!r}"
        low = output.casefold()
        missing = [s for s in self.must_include if s.casefold() not in low]
        if missing:
            return False, f"missing {missing}"
        present = [s for s in self.must_not_include if s.casefold() in low]
        if present:
            return False, f"forbidden {present}"
        if self.must_include_any and not any(s.casefold() in low for s in self.must_include_any):
            return False, "no permitted alternative found"
        return True, "ok"


def _strings(value, where: str, key: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or len(value) > MAX_PHRASES:
        raise ProbeFileError(f"{where}: {key} must be a list of at most {MAX_PHRASES} strings")
    out = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_FIELD_CHARS:
            raise ProbeFileError(f"{where}: {key} entries must be non-empty strings")
        out.append(item.strip())
    return tuple(out)


def _norm(text: str) -> str:
    return " ".join(text.strip().strip("*_`'\".!").split()).casefold()


def parse_choice(output: str, choices: tuple[str, ...]) -> Optional[str]:
    """Exact match of the last non-empty line against the enumerated choices.

    No substring search: "commit" never matches "do not commit", and a line that
    names two choices or none is unparseable (returns None)."""
    lines = [ln for ln in output.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    last = _ANSWER_PREFIX.sub("", lines[-1].strip().strip("*_`").strip())
    last = _norm(last)
    hits = [c for c in choices if _norm(c) == last]
    return hits[0] if len(hits) == 1 else None


def _probe(obj, where: str) -> LessonProbe:
    if not isinstance(obj, dict) or "controls" not in obj:
        return _parse_probe(obj, where)
    fields = obj.copy()
    controls = fields.pop("controls")
    probe = _parse_probe(fields, where)
    # Keep examples local: they test the scorer and must never enter the prompt.
    if not isinstance(controls, dict) or set(controls) != {"accept", "reject"}:
        raise ProbeFileError(f"{where}: controls require exactly accept and reject")
    for group, expected in (("accept", True), ("reject", False)):
        answers = controls[group]
        if not isinstance(answers, list) or not 1 <= len(answers) <= MAX_PHRASES:
            raise ProbeFileError(f"{where}: controls.{group} needs 1-{MAX_PHRASES} answers")
        for index, answer in enumerate(answers, 1):
            label = f"{where}: controls.{group} example {index}"
            if not isinstance(answer, str) or not answer.strip() or len(answer) > MAX_OUTPUT_CHARS:
                raise ProbeFileError(f"{label} must be a nonempty answer of at most {MAX_OUTPUT_CHARS} characters")
            try:
                passed, _ = probe.check(answer)
            except UnparseableChoice:
                raise ProbeFileError(f"{label} is not a recognized choice") from None
            if passed != expected:
                raise ProbeFileError(f"{label} was {'accepted' if passed else 'rejected'} by the probe")
    return probe


def _parse_probe(obj, where: str) -> LessonProbe:
    if not isinstance(obj, dict):
        raise ProbeFileError(f"{where}: expected a JSON object")
    unknown = set(obj) - _KEYS
    if unknown:
        raise ProbeFileError(f"{where}: unknown key(s) {sorted(unknown)}")
    required = obj.get("required", False)
    if type(required) is not bool:
        raise ProbeFileError(f"{where}: required must be a boolean")
    fields = {"required": required}
    for key in ("lesson_id", "anchor", "scenario"):
        val = obj.get(key)
        if not isinstance(val, str) or not val.strip() or len(val) > MAX_FIELD_CHARS:
            raise ProbeFileError(f"{where}: {key} must be a non-empty string (≤{MAX_FIELD_CHARS} chars)")
        fields[key] = val.strip()
    if "prior_body_sha256" in obj:
        digest = obj["prior_body_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ProbeFileError(f"{where}: prior_body_sha256 must be a lowercase SHA-256 hex digest")
        fields.update(anchor=obj["anchor"], prior_body_sha256=digest)
    inc = _strings(obj.get("must_include"), where, "must_include")
    exc = _strings(obj.get("must_not_include"), where, "must_not_include")
    alternatives = _strings(obj.get("must_include_any"), where, "must_include_any")
    choices = _strings(obj.get("choices"), where, "choices")
    expect = obj.get("expect")
    if choices or expect is not None:
        if inc or exc or alternatives:
            raise ProbeFileError(f"{where}: enumerated probes (choices/expect) cannot mix substring checks")
        normed = [_norm(c) for c in choices]
        if not 2 <= len(choices) <= MAX_CHOICES or len(set(normed)) != len(normed) or "" in normed:
            raise ProbeFileError(f"{where}: choices must be 2-{MAX_CHOICES} distinct strings")
        if not isinstance(expect, str) or expect not in choices:
            raise ProbeFileError(f"{where}: expect must be one of choices")
        return LessonProbe(choices=choices, expect=expect, **fields)
    if not (inc or exc or alternatives):
        raise ProbeFileError(f"{where}: probe has no expectation")
    return LessonProbe(must_include=inc, must_not_include=exc, must_include_any=alternatives, **fields)


class ProbeSet(list):
    """Probes plus the sidecar's explicit opt-in: samples per arm and model-call budget."""

    def __init__(self, probes=(), samples: int = MIN_SAMPLES, max_model_calls: int = 0,
                 diagnose_dead: bool = False):
        super().__init__(probes)
        self.samples = samples
        self.max_model_calls = max_model_calls
        self.diagnose_dead = diagnose_dead

    @property
    def worst_case_calls(self) -> int:
        return worst_case_calls(len(self), self.samples)


def worst_case_calls(n_probes: int, samples: int) -> int:
    return n_probes * 3 * samples


def _header(obj, where: str) -> tuple[int, int, bool]:
    if not isinstance(obj, dict) or set(obj) != {"lesson_probes"} or not isinstance(obj["lesson_probes"], dict):
        raise ProbeFileError(f"{where}: first entry must be the opt-in header "
                             '{"lesson_probes": {"version": 1, "samples": N, "max_model_calls": M}}')
    h = obj["lesson_probes"]
    unknown = set(h) - (_HEADER_KEYS | _HEADER_OPTIONAL_KEYS)
    if unknown or not _HEADER_KEYS <= set(h) or type(h["version"]) is not int or h["version"] != 1:
        raise ProbeFileError(f"{where}: header needs exactly version=1, samples, max_model_calls "
                             f"(optional: {', '.join(sorted(_HEADER_OPTIONAL_KEYS))})")
    samples, budget = h["samples"], h["max_model_calls"]
    if type(samples) is not int or not MIN_SAMPLES <= samples <= MAX_SAMPLES:
        raise ProbeFileError(f"{where}: samples must be an integer {MIN_SAMPLES}-{MAX_SAMPLES} (A/A needs ≥2)")
    if type(budget) is not int or not 1 <= budget <= MAX_MODEL_CALLS:
        raise ProbeFileError(f"{where}: max_model_calls must be an integer 1-{MAX_MODEL_CALLS}")
    diagnose_dead = h.get("diagnose_dead", False)
    if type(diagnose_dead) is not bool:
        raise ProbeFileError(f"{where}: diagnose_dead must be a boolean")
    return samples, budget, diagnose_dead



def load_probes(path: Path, baseline_body: Optional[str] = None) -> Optional[list[LessonProbe]]:
    """Load a sidecar. Returns None when absent; raises ProbeFileError when untrustworthy.

    With ``baseline_body`` check each paragraph anchor or exact insertion
    before sending any probe to the responder.
    """
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise ProbeFileError(f"{path.name}: not a regular file")
    if path.stat().st_size > MAX_SIDECAR_BYTES:
        raise ProbeFileError(f"{path.name}: larger than {MAX_SIDECAR_BYTES} bytes")
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ProbeFileError(f"{path.name}: not UTF-8") from None
    probes: list[LessonProbe] = []
    seen: set[str] = set()
    header: Optional[tuple[int, int, bool]] = None

    def unique_object(pairs):
        # A later field must not silently replace a control, label or budget.
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ProbeFileError(f"{where}: duplicate JSON key")
        return obj

    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        where = f"{path.name}:{n}"
        try:
            obj = json.loads(line, object_pairs_hook=unique_object)
        except json.JSONDecodeError as e:
            raise ProbeFileError(f"{where}: invalid JSON ({e.msg})") from None
        if header is None:
            header = _header(obj, where)
            continue
        probe = _probe(obj, where)
        if probe.lesson_id in seen:
            raise ProbeFileError(f"{where}: duplicate lesson_id {probe.lesson_id!r}")
        seen.add(probe.lesson_id)
        probes.append(probe)
        if len(probes) > MAX_PROBES:
            raise ProbeFileError(f"{path.name}: more than {MAX_PROBES} probes")
    if header is None or not probes:
        raise ProbeFileError(f"{path.name}: present but contains no opt-in header and probes")
    probes = ProbeSet(probes, *header)
    if probes.worst_case_calls > probes.max_model_calls:  # preflight, before any transmission
        raise ProbeFileError(f"{path.name}: needs up to {probes.worst_case_calls} model calls "
                             f"({len(probes)} probes × 3 arms × {probes.samples} samples) but "
                             f"max_model_calls is {probes.max_model_calls}")
    if baseline_body is not None:
        for p in probes:
            if p.prior_body_sha256 is not None:
                if p.lesion(baseline_body) is None:
                    raise ProbeFileError(f"{path.name}: exact removal for {p.lesson_id!r} is ambiguous or stale")
                continue
            hits = sum(p.anchor in para for para in paragraphs(baseline_body))
            if hits != 1:
                kind = "not found in" if hits == 0 else "ambiguous in"
                raise ProbeFileError(f"{path.name}: anchor of {p.lesson_id!r} {kind} the baseline")
    return probes


# ── Lesion ──────────────────────────────────────────────────────────────────

def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n[ \t]*\n", text.strip()) if p.strip()]


def lesion_text(baseline: str, anchor: str) -> Optional[str]:
    """Baseline with the single paragraph containing ``anchor`` removed."""
    paras = paragraphs(baseline)
    kept = [p for p in paras if anchor not in p]
    if len(paras) - len(kept) != 1:
        return None
    return "\n\n".join(kept)


# ── Runner ──────────────────────────────────────────────────────────────────

@dataclass
class ProbeOutcome:
    lesson_id: str
    status: str  # discriminating | dead | broken | unstable | error
    baseline_passed: Optional[bool] = None
    lesion_passed: Optional[bool] = None
    candidate_passed: Optional[bool] = None  # None for non-gating or inconclusive candidate
    detail: str = ""
    samples: dict = field(default_factory=dict)  # arm -> list of per-sample pass/fail
    required: bool = False
    diagnostic: str = ""  # report-only finding for a non-gating probe (e.g. lost behavior)

    @property
    def regressed(self) -> bool:
        return self.status == "discriminating" and self.candidate_passed is False

    @property
    def inconclusive(self) -> bool:
        return self.status == "discriminating" and self.candidate_passed is None

    @property
    def lost_behavior(self) -> bool:
        """Report-only: a dead probe whose candidate samples all failed (#355)."""
        return self.status == "dead" and self.candidate_passed is False


@dataclass
class ProbeReport:
    outcomes: list[ProbeOutcome] = field(default_factory=list)
    responder_calls: int = 0
    call_budget: int = 0
    samples: int = 0
    unguarded: list[str] = field(default_factory=list)
    error: Optional[str] = None  # sidecar-level failure
    identity: dict = field(default_factory=dict)  # what was compared; pool_repeats requires equality
    run_id: Optional[str] = None  # which execution drew the samples; pool_repeats requires distinct ids

    def count(self, status: str) -> int:
        return sum(o.status == status for o in self.outcomes)

    @property
    def regressions(self) -> list[ProbeOutcome]:
        return [o for o in self.outcomes if o.regressed]

    @property
    def uncovered_required(self) -> list[str]:
        return [o.lesson_id for o in self.outcomes if o.required and o.status != "discriminating"]

    @property
    def lost_behaviors(self) -> list[ProbeOutcome]:
        """Dead probes where the candidate lost the behavior; report only, never gates."""
        return [o for o in self.outcomes if o.lost_behavior]

    @property
    def verdict(self) -> str:
        """invalid | error | regression | inconclusive | pass (first match wins)."""
        if self.error:
            return "invalid"
        if self.count("error"):
            return "error"
        if self.regressions:
            return "regression"
        if self.uncovered_required or any(o.inconclusive for o in self.outcomes) or not self.count("discriminating"):
            return "inconclusive"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    def summary(self) -> str:
        if self.error:
            return f"invalid probe sidecar: {self.error}"
        parts = [f"verdict {self.verdict}", f"{self.count('discriminating')}/{len(self.outcomes)} probes gate",
                 f"{len(self.regressions)} regression(s)"]
        if self.uncovered_required:
            parts.append("required probes not gating: " + ", ".join(self.uncovered_required))
        inc = sum(o.inconclusive for o in self.outcomes)
        if inc:
            parts.append(f"{inc} inconclusive")
        for st in ("unstable", "dead", "broken", "error"):
            if self.count(st):
                parts.append(f"{self.count(st)} {st}")
        if self.lost_behaviors:
            parts.append(f"{len(self.lost_behaviors)} lost behavior(s) on dead probe(s) [report only]")
        parts.append(f"{self.responder_calls}/{self.call_budget} calls")
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "verdict": self.verdict, "summary": self.summary(), "error": self.error,
                "responder_calls": self.responder_calls, "call_budget": self.call_budget, "samples": self.samples,
                "uncovered_required": self.uncovered_required,
                "outcomes": [{**asdict(o), "regressed": o.regressed, "inconclusive": o.inconclusive,
                              "lost_behavior": o.lost_behavior}
                             for o in self.outcomes],
                "lost_behaviors": [o.lesson_id for o in self.lost_behaviors],
                "unguarded": self.unguarded, "identity": self.identity, "run_id": self.run_id}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _valid_run_id(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def run_identity(baseline: str, candidate: str, probes: list[LessonProbe], samples: int,
                 diagnose_dead: bool) -> dict:
    """Digests of everything a repeat must hold fixed. Responder identity is added by the caller."""
    spec = json.dumps([asdict(p) for p in probes], sort_keys=True)
    return {"baseline_sha256": _sha(baseline), "candidate_sha256": _sha(candidate),
            "probes_sha256": _sha(spec), "roster": [[p.lesson_id, p.required] for p in probes],
            "samples": samples, "diagnose_dead": bool(diagnose_dead),
            "identical": candidate == baseline}


def run_probes(baseline: str, candidate: str, probes: list[LessonProbe], responder: Responder,
               samples: Optional[int] = None, max_model_calls: Optional[int] = None, *,
               responder_id: Optional[str] = None, stop_on: tuple[type[Exception], ...] = (),
               diagnose_dead: Optional[bool] = None, run_id: Optional[str] = None) -> ProbeReport:
    """Classify each probe by lesion with an A/A reliability veto, then test the candidate.

    Every arm (baseline, lesion, candidate) is sampled ``samples`` times with
    independent calls. Baseline or lesion samples that disagree with each other
    (A/A instability) make the probe ``unstable``: it never gates. On a stable
    discriminating probe, the candidate regresses only if *every* sample fails;
    mixed samples are ``inconclusive`` (the gate fails, but not as a regression).
    With ``diagnose_dead`` a dead probe additionally samples the candidate and
    reports a lost behavior (``lost_behavior``/``lost_behaviors``) without
    changing attribution or the verdict.
    The worst-case call count is checked against ``max_model_calls`` before any call.
    Each execution gets a fresh ``run_id``. When ``responder`` replays saved answers, pass the
    original report's ``run_id``: rescoring them is not a new repeat.
    """
    if run_id is not None and not _valid_run_id(run_id):
        raise ValueError("run_id must be 32 lowercase hex characters")
    samples = samples if samples is not None else getattr(probes, "samples", MIN_SAMPLES)
    budget = max_model_calls if max_model_calls is not None else getattr(probes, "max_model_calls", None)
    if diagnose_dead is None:
        diagnose_dead = getattr(probes, "diagnose_dead", False)
    if len(probes) > MAX_PROBES:
        raise ProbeFileError(f"more than {MAX_PROBES} probes")
    if not MIN_SAMPLES <= samples <= MAX_SAMPLES:
        raise ProbeFileError(f"samples must be {MIN_SAMPLES}-{MAX_SAMPLES}")
    need = worst_case_calls(len(probes), samples)
    if budget is None or need > budget:
        raise ProbeFileError(f"preflight: up to {need} model calls needed, budget {budget}")
    report = ProbeReport(call_budget=need, samples=samples, run_id=run_id or uuid.uuid4().hex,
                         identity=run_identity(baseline, candidate, probes, samples, diagnose_dead))
    if responder_id is not None:
        report.identity["responder"] = responder_id
    # Callers can supply a ProbeSet loaded without a baseline. Check the whole
    # exact-control set before the first responder call, not one probe at a time.
    for p in probes:
        if p.prior_body_sha256 is not None and p.lesion(baseline) is None:
            report.error = f"exact removal for {p.lesson_id!r} is ambiguous or stale"
            return report
    identical = candidate == baseline

    def ask(text: str, prompt: str) -> str:
        if report.responder_calls >= report.call_budget:  # defensive; cannot happen
            raise RuntimeError("responder call budget exhausted")
        report.responder_calls += 1
        out = responder(text, prompt)
        if not isinstance(out, str):
            raise TypeError(f"responder returned {type(out).__name__}, not str")
        return out

    def arm(p: LessonProbe, text: str) -> tuple[list[bool], str]:
        results, why = [], ""
        for _ in range(samples):
            ok, w = p.check(ask(text, p.prompt))
            results.append(ok)
            why = why if ok else w
        return results, why

    for p in probes:
        o = ProbeOutcome(p.lesson_id, "error", required=p.required)
        report.outcomes.append(o)
        lesion = p.lesion(baseline)
        if lesion is None:
            o.detail = "anchor not unique in baseline"
            continue
        try:
            base, why = arm(p, baseline)
            o.samples["baseline"] = base
            if len(set(base)) > 1:
                o.status, o.detail = "unstable", "baseline A/A samples disagree; probe cannot gate"
                continue
            o.baseline_passed = base[0]
            if not base[0]:
                o.status, o.detail = "broken", f"baseline fails: {why}"
                continue
            les, _ = arm(p, lesion)
            o.samples["lesion"] = les
            if len(set(les)) > 1:
                o.status, o.detail = "unstable", "lesion A/A samples disagree; probe cannot gate"
                continue
            o.lesion_passed = les[0]
            if les[0]:
                o.status, o.detail = "dead", "passes without the lesson"
                continue
            if identical:  # same text as a stably passing baseline: cannot have lost the behavior
                o.status = "discriminating"
                o.candidate_passed, o.detail = True, "identical text; baseline reused, candidate not sampled"
                continue
            cand, why = arm(p, candidate)
            o.samples["candidate"] = cand
        except stop_on:  # A shared run limit cannot recover on the next probe.
            raise
        except Exception as e:  # fail closed on any responder failure
            o.status, o.detail = "error", type(e).__name__
            continue
        o.status = "discriminating"
        if all(cand):
            o.candidate_passed, o.detail = True, "kept"
        elif not any(cand):
            o.candidate_passed, o.detail = False, f"candidate lost behavior in {samples}/{samples} samples: {why}"
        else:
            o.detail = f"candidate passed {sum(cand)}/{samples} samples; inconclusive, not a regression"
    # Optional observations must not move a gate sample later in the call stream.
    if diagnose_dead:
        for p, o in zip(probes, report.outcomes):
            if o.status != "dead":
                continue
            if identical:
                o.candidate_passed = True
                o.diagnostic = "identical text; baseline reused, candidate not sampled"
                continue
            try:
                cand, why = arm(p, candidate)
            except stop_on:
                raise
            except Exception as e:
                o.diagnostic = f"candidate diagnostic error: {type(e).__name__}"
                continue
            o.samples["candidate"] = cand
            if all(cand):
                o.candidate_passed = True
                o.diagnostic = "candidate kept behavior on dead probe"
            elif not any(cand):
                o.candidate_passed = False
                o.diagnostic = f"candidate lost behavior in {samples}/{samples} diagnostic samples: {why}"
            else:
                o.diagnostic = f"candidate passed {sum(cand)}/{samples} diagnostic samples; inconclusive"

    # An anchor alone does not protect a passage. Another probe for the same
    # passage can still gate it even when one check is broken or insensitive.
    gating = [p for p, o in zip(probes, report.outcomes) if o.status == "discriminating"]
    report.unguarded = unguarded_lessons(baseline, gating)
    return report


# ── Offline pooled instability diagnostic (report only) ─────────────────────

ARMS = ("baseline", "lesion", "candidate")
_IDENTITY_KEYS = {"roster", "baseline_sha256", "candidate_sha256", "probes_sha256", "samples", "diagnose_dead", "identical"}


class IncompatibleEvidence(ValueError):
    """Saved reports cannot be pooled: different inputs, a repeated run, legacy shape or inconsistent samples."""


def _expected(s: dict, identical: bool, diagnose_dead: bool) -> tuple[str, set]:
    """Status and permitted arms that ``run_probes`` would record for these raw samples."""
    mixed = lambda arm: len(set(s[arm])) > 1  # noqa: E731
    if "baseline" not in s:
        return "error", set()
    if mixed("baseline"):
        return "unstable", {"baseline"}
    if not s["baseline"][0]:
        return "broken", {"baseline"}
    if "lesion" not in s:
        return "error", {"baseline"}
    if mixed("lesion"):
        return "unstable", {"baseline", "lesion"}
    if s["lesion"][0]:  # incomplete diagnostic runs cannot be pooled
        return "dead", set(ARMS) if diagnose_dead and not identical else {"baseline", "lesion"}
    if identical:
        return "discriminating", {"baseline", "lesion"}
    if "candidate" not in s:
        return "error", {"baseline", "lesion"}
    return "discriminating", set(ARMS)


def pool_repeats(reports: list) -> dict:
    """Pool raw per-arm samples from repeated runs of the *same* gate (report only).

    A whole-gate rerun can flip between constant labels (e.g. dead, then kept) without
    any single run seeing mixed samples. Pooling the raw outcomes detects that more often
    than comparing status labels (e86/noise). Each arm is ``mixed``, ``pass`` or ``fail``
    over the samples actually drawn; ``skipped`` when no repeat reached it, and
    ``identical_shortcut`` for a candidate equal to the baseline (never sampled). It never
    changes a probe status or a verdict. Raises ``IncompatibleEvidence`` unless every report
    carries the same identity, a ``run_id`` no other report has, and exactly the samples
    ``run_probes`` records. Reports saved before run ids are refused: equal results are normal
    for real repeats, so nothing in them can tell a repeat from a copy.
    """
    if not reports:
        raise IncompatibleEvidence("no reports to pool")
    dicts = [r.to_dict() if isinstance(r, ProbeReport) else r for r in reports]
    first = None
    seen: dict[str, int] = {}
    for i, d in enumerate(dicts, 1):
        if not isinstance(d, dict):
            raise IncompatibleEvidence(f"report {i}: not a JSON object")
        if d.get("error"):
            raise IncompatibleEvidence(f"report {i}: invalid sidecar run ({d['error']})")
        ident = d.get("identity")
        if not isinstance(ident, dict) or not _IDENTITY_KEYS <= set(ident) <= _IDENTITY_KEYS | {"responder"}:
            raise IncompatibleEvidence(f"report {i}: missing or unknown identity (legacy report?)")
        if not isinstance(ident.get("responder"), str) or not ident["responder"].strip():
            raise IncompatibleEvidence(f"report {i}: missing responder identity")
        if (type(ident["samples"]) is not int or not MIN_SAMPLES <= ident["samples"] <= MAX_SAMPLES
                or type(ident["identical"]) is not bool or type(ident["diagnose_dead"]) is not bool
                or any(not isinstance(ident[k], str) or not re.fullmatch(r"[0-9a-f]{64}", ident[k])
                       for k in ("baseline_sha256", "candidate_sha256", "probes_sha256"))
                or ident["identical"] != (ident["baseline_sha256"] == ident["candidate_sha256"])):
            raise IncompatibleEvidence(f"report {i}: invalid gate identity")
        if first is None:
            first = ident
        elif ident != first:
            diff = sorted(k for k in set(ident) | set(first) if ident.get(k) != first.get(k))
            raise IncompatibleEvidence(f"report {i}: identity differs from report 1 in {diff}")
        run_id = d.get("run_id")
        if not _valid_run_id(run_id):
            raise IncompatibleEvidence(f"report {i}: missing or invalid run_id (saved before run ids?); "
                                       "cannot tell a repeat from a copy")
        if run_id in seen:
            raise IncompatibleEvidence(f"report {i}: same run_id as report {seen[run_id]}; one run is not two repeats")
        seen[run_id] = i
        if d.get("samples") != ident["samples"] or not isinstance(d.get("outcomes"), list):
            raise IncompatibleEvidence(f"report {i}: samples/outcomes do not match identity")
    n, identical, dd = first["samples"], first["identical"], first["diagnose_dead"]
    order = [o.get("lesson_id") if isinstance(o, dict) else None for o in dicts[0]["outcomes"]]
    if not order or not all(isinstance(k, str) and k for k in order) or len(set(order)) != len(order):
        raise IncompatibleEvidence("report 1: outcomes need unique lesson_ids")
    for i, d in enumerate(dicts, 1):
        if [o.get("lesson_id") if isinstance(o, dict) else None for o in d["outcomes"]] != order:
            raise IncompatibleEvidence(f"report {i}: probe roster or order differs from report 1")
        roster = [[o["lesson_id"], o.get("required")] for o in d["outcomes"]]
        if any(type(flag) is not bool for _, flag in roster) or roster != first["roster"]:
            raise IncompatibleEvidence(f"report {i}: roster or required flags differ from identity")
        expected = ProbeReport(samples=n, call_budget=worst_case_calls(len(order), n))
        for o in d["outcomes"]:
            s, where = o.get("samples"), f"report {i} probe {o['lesson_id']!r}"
            if not isinstance(s, dict) or not set(s) <= set(ARMS) or any(
                    not isinstance(v, list) or len(v) != n or any(type(x) is not bool for x in v)
                    for v in s.values()):
                raise IncompatibleEvidence(f"{where}: samples must be {n} booleans per known arm")
            status, allowed = _expected(s, identical, dd)
            if status == "error" or o.get("status") != status or set(s) != allowed:
                raise IncompatibleEvidence(f"{where}: status {o.get('status')!r} inconsistent with raw samples")
            def value(arm):
                draws = s.get(arm, [])
                return draws[0] if len(set(draws)) == 1 else None

            reused = identical and (status == "discriminating" or (dd and status == "dead"))
            row = ProbeOutcome(o["lesson_id"], status, value("baseline"), value("lesion"),
                               True if reused else value("candidate"), required=o["required"])
            for attr in ("baseline_passed", "lesion_passed", "candidate_passed", "regressed",
                          "inconclusive", "lost_behavior"):
                if attr not in o or o[attr] is not getattr(row, attr):
                    raise IncompatibleEvidence(f"{where}: {attr} inconsistent with raw samples")
            expected.outcomes.append(row)
        drawn_count = sum(len(v) for o in d["outcomes"] for v in o["samples"].values())
        if type(d.get("responder_calls")) is not int or d["responder_calls"] != drawn_count:
            raise IncompatibleEvidence(f"report {i}: responder_calls inconsistent with raw samples")
        expected.responder_calls = drawn_count
        canonical = expected.to_dict()
        for key in ("passed", "verdict", "summary", "lost_behaviors", "uncovered_required", "call_budget"):
            if type(d.get(key)) is not type(canonical[key]) or d[key] != canonical[key]:
                raise IncompatibleEvidence(f"report {i}: {key} inconsistent with raw samples")
    probes = []
    for j, lid in enumerate(order):
        outs = [d["outcomes"][j] for d in dicts]
        arms = {}
        for arm in ARMS:
            drawn = [o["samples"][arm] for o in outs if arm in o["samples"]]
            pooled = [x for v in drawn for x in v]
            # The shortcut only applies where run_probes reached the candidate step.
            reached = any(o["status"] == "discriminating" or (dd and o["status"] == "dead") for o in outs)
            if not drawn:
                state = "identical_shortcut" if arm == "candidate" and identical and reached else "skipped"
            else:
                state = "mixed" if len(set(pooled)) > 1 else "pass" if pooled[0] else "fail"
            arms[arm] = {"state": state, "repeats_sampled": len(drawn), "passed": sum(pooled),
                         "drawn": len(pooled), "mixed_within_a_repeat": any(len(set(v)) > 1 for v in drawn)}
        statuses = sorted({o["status"] for o in outs})
        probes.append({"lesson_id": lid, "statuses": statuses, "status_changed": len(statuses) > 1,
                       "unstable_arms": [a for a in ARMS if arms[a]["state"] == "mixed"], "arms": arms})
    return {"report_only": True, "repeats": len(dicts), "identity": first,
            "run_ids": list(seen), "verdicts": [d.get("verdict") for d in dicts],
            "unstable": [p["lesson_id"] for p in probes if p["unstable_arms"]],
            "status_changed": [p["lesson_id"] for p in probes if p["status_changed"]],
            "probes": probes}


_MARKERS = re.compile(
    r"\b(never|always|must|do not|don't|refuse|reject|only (?:if|when)|instead of|incident|"
    r"lesson|post-?mortem|regression|root cause|because)\b", re.IGNORECASE)


def unguarded_lessons(body: str, probes: list[LessonProbe], preview: int = 90) -> list[str]:
    """Lesson-like paragraphs no probe anchors (visibility only, never a verdict)."""
    out = []
    legacy = [p.anchor for p in probes if p.prior_body_sha256 is None]
    spans = []
    for p in probes:
        if p.prior_body_sha256 is not None and p.lesion(body) is not None:
            start = body.index(p.anchor)
            spans.append((start, start + len(p.anchor)))
    cursor = 0
    for para in paragraphs(body):
        # Advance even over ignored paragraphs: identical text can occur elsewhere.
        start = body.index(para, cursor)
        cursor = start + len(para)
        lines = [ln for ln in para.strip().splitlines() if not ln.lstrip().startswith("#")]
        text = " ".join(" ".join(lines).split())
        if not text or text.startswith("```") or not _MARKERS.search(text):
            continue
        if any(anchor in para for anchor in legacy) or any(lo <= start and cursor <= hi for lo, hi in spans):
            continue
        out.append(text if len(text) <= preview else text[: preview - 1] + "…")
    return out


# ── Responders ──────────────────────────────────────────────────────────────

_WORD = re.compile(r"[a-z0-9][a-z0-9_-]{2,}")
_STOP = {"the", "and", "for", "with", "that", "this", "you", "your", "are", "from", "into", "when",
         "then", "what", "should", "would", "will", "have", "has", "not", "but", "can", "its"}


def extractive_responder(skill_text: str, scenario: str, k: int = 2) -> str:
    """Offline deterministic agent stand-in: return the k skill paragraphs that
    share the most words with the scenario (ties broken by position)."""
    want = set(_WORD.findall(scenario.casefold())) - _STOP
    scored = []
    for i, para in enumerate(paragraphs(skill_text)):
        score = len(want & set(_WORD.findall(para.casefold())))
        if score:
            scored.append((-score, i, para))
    return "\n\n".join(p for _, _, p in sorted(scored)[:k])


def dspy_responder(lm) -> Responder:
    """Responder backed by SkillModule under ``lm`` (makes model calls)."""
    import dspy

    from evolution.skills.skill_module import SkillModule

    if hasattr(lm, "copy"):  # A/A samples must be independent calls, never cache hits
        lm = lm.copy(cache=False)

    def respond(skill_text: str, scenario: str) -> str:
        # A JSON fallback would dispatch a second LM call for one charged sample.
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False)):
            out = SkillModule(skill_text)(task_input=scenario).output
            if not isinstance(out, str) or not out.strip():
                raise ValueError("empty model output")
            return out

    return respond


# ── Integration helpers ─────────────────────────────────────────────────────

def sidecar_for(skill_path: Path) -> Path:
    return skill_path.parent / SIDECAR_NAME


def gate(probes: Optional[list[LessonProbe]], baseline: str, candidate: str, responder: Responder):
    """Return (ConstraintResult | None, ProbeReport | None). None when no sidecar."""
    from evolution.core.constraints import ConstraintResult

    if probes is None:
        return None, None
    from evolution.core.models import BudgetExhausted

    report = run_probes(baseline, candidate, probes, responder, stop_on=(BudgetExhausted,))
    if report.passed:
        msg = f"Lesson probes OK: {report.summary()}"
    elif report.verdict == "regression":
        msg = "Lost behavior guarded by lesson(s): " + ", ".join(o.lesson_id for o in report.regressions)
    elif report.verdict == "inconclusive" and report.uncovered_required:
        msg = f"Required lesson coverage missing: {report.summary()}"
    elif report.verdict == "inconclusive":
        msg = f"Lesson probes inconclusive (unstable behavior, not a regression): {report.summary()}"
    else:
        msg = f"Lesson probes cannot vouch for candidate: {report.summary()}"
    details = "\n".join(f"{o.lesson_id}: {o.status} — {o.detail}"
                        + (f" [{o.diagnostic}]" if o.diagnostic else "") for o in report.outcomes)
    return ConstraintResult(report.passed, "lesson_probes", msg, details or None), report


# ── CLI ─────────────────────────────────────────────────────────────────────

def _body(path: Path) -> str:
    from evolution.skills.skill_module import split_frontmatter

    return split_frontmatter(path.read_text(encoding="utf-8"))[1]


def pool_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m evolution.skills.lesson_probes pool",
                                 description="Offline, report-only: pool raw samples from repeated reports.")
    ap.add_argument("reports", nargs="+", type=Path, help="lesson_probes.json reports from identical runs")
    ap.add_argument("--report", type=Path, help="write pooled JSON here")
    a = ap.parse_args(argv)
    try:
        pooled = pool_repeats([json.loads(p.read_text(encoding="utf-8")) for p in a.reports])
    except (IncompatibleEvidence, json.JSONDecodeError) as e:
        print(f"REFUSED {e}")
        return 2
    for p in pooled["probes"]:
        arms = " ".join(f"{k}={v['state']}({v['passed']}/{v['drawn']})" for k, v in p["arms"].items())
        print(f"  {p['lesson_id']}: {'/'.join(p['statuses'])}; {arms}")
    print(f"{pooled['repeats']} repeats; unstable: {', '.join(pooled['unstable']) or 'none'}; "
          f"status changed: {', '.join(pooled['status_changed']) or 'none'} [report only]")
    if a.report:
        a.report.write_text(json.dumps(pooled, indent=2), encoding="utf-8")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["pool"]:
        return pool_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m evolution.skills.lesson_probes",
                                 description="Run lesion-validated lesson probes against a candidate skill.")
    ap.add_argument("--baseline", required=True, type=Path, help="baseline SKILL.md")
    ap.add_argument("--candidate", required=True, type=Path, help="candidate SKILL.md")
    ap.add_argument("--probes", type=Path, help=f"sidecar (default: {SIDECAR_NAME} next to baseline)")
    ap.add_argument("--responder", default="extractive",
                    help="'extractive' (offline, deterministic) or 'model:<litellm id>' (makes paid calls)")
    ap.add_argument("--report", type=Path, help="write JSON report here")
    a = ap.parse_args(argv)
    baseline, candidate = _body(a.baseline), _body(a.candidate)
    path = a.probes or sidecar_for(a.baseline)
    try:
        probes = load_probes(path, baseline)
    except ProbeFileError as e:
        report = ProbeReport(error=str(e))
    else:
        if probes is None:
            print(f"no probe sidecar at {path}; nothing gates. Unguarded lesson-like passages:")
            for line in unguarded_lessons(baseline, []):
                print(f"  · {line}")
            if a.report and a.report.exists():
                # Exit 0 would pass an earlier run's verdict off as this candidate's.
                print(f"REFUSED no probes ran; {a.report} is from an earlier run and was left unchanged")
                return 2
            return 0
        if a.responder == "extractive":
            responder = extractive_responder
        elif a.responder.startswith("model:"):
            import dspy

            responder = dspy_responder(dspy.LM(a.responder[6:], cache=False))
        else:
            ap.error("--responder must be 'extractive' or 'model:<id>'")
        print(f"preflight: ≤{probes.worst_case_calls} model calls (budget {probes.max_model_calls}, "
              f"{probes.samples} samples/arm)")
        report = run_probes(baseline, candidate, probes, responder, responder_id=a.responder)
    for o in report.outcomes:
        note = f" [{o.diagnostic}]" if o.diagnostic else ""
        print(f"  {o.status:15} {o.lesson_id}: {o.detail}{note}")
    for line in report.unguarded:
        print(f"  unguarded: {line}")
    print(("PASS " if report.passed else "FAIL ") + report.summary())
    if a.report:
        a.report.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0 if report.passed else 2


if __name__ == "__main__":
    sys.exit(main())