"""Lesson probes: a lesion-validated behavioral gate for incident-derived lessons.

Problem (#200): the eval set is drawn from ordinary tasks, so a lesson that only
matters in a rare situation is invisible to the fitness score. Deleting it reads
as "more concise" and scores higher. Text retention checks cannot tell whether a
lesson ever changed what the agent does.

A *probe* is a scenario that reproduces the original incident plus an
expectation on the agent's output. A *lesion* is the baseline skill with the one
paragraph holding the lesson removed. A probe is trusted only if it
discriminates — baseline passes, lesion fails — and only discriminating probes
gate the candidate:

    discriminating  baseline passes, lesion fails  -> candidate must pass
    dead            baseline passes, lesion passes -> reported, never gates
    broken          baseline fails                 -> reported, never gates
    error           responder raised / bad output  -> gate fails closed

Sidecar handling fails closed: ``SKILL.probes.jsonl`` absent means "no gate"
(lesson-like passages are listed as unguarded); present but malformed, oversized,
ambiguous or orphaned means the gate fails. A present sidecar whose probes all
turn out dead or broken also fails, since it guards nothing.

Responder calls are bounded up front: at most ``3 * len(probes)`` and
``len(probes) <= MAX_PROBES``.

Salvaged from #202 (lesion-validated lesson probes) and #201 (lesson-loss as the
failure mode behind #200). This module has no LLM dependency: the agent is an
injected ``(skill_text, scenario) -> output`` callable. ``extractive_responder``
is an offline deterministic stand-in used for tests and ``--responder extractive``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

Responder = Callable[[str, str], str]

SIDECAR_NAME = "SKILL.probes.jsonl"
MAX_SIDECAR_BYTES = 64 * 1024
MAX_PROBES = 25
MAX_FIELD_CHARS = 2000
MAX_PHRASES = 10
MAX_REGEX_CHARS = 200
MAX_OUTPUT_CHARS = 20_000
_KEYS = {"lesson_id", "anchor", "scenario", "must_include", "must_not_include", "must_match", "note"}


class ProbeFileError(ValueError):
    """The sidecar exists but cannot be trusted; the gate must fail closed."""


@dataclass(frozen=True)
class LessonProbe:
    lesson_id: str
    anchor: str
    scenario: str
    must_include: tuple[str, ...] = ()
    must_not_include: tuple[str, ...] = ()
    must_match: Optional[str] = None

    def check(self, output: str) -> tuple[bool, str]:
        text = output[:MAX_OUTPUT_CHARS]
        low = text.casefold()
        missing = [s for s in self.must_include if s.casefold() not in low]
        if missing:
            return False, f"missing {missing}"
        present = [s for s in self.must_not_include if s.casefold() in low]
        if present:
            return False, f"forbidden {present}"
        if self.must_match and not re.search(self.must_match, text, re.IGNORECASE | re.DOTALL):
            return False, f"regex {self.must_match!r} not matched"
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


def _probe(obj, where: str) -> LessonProbe:
    if not isinstance(obj, dict):
        raise ProbeFileError(f"{where}: expected a JSON object")
    unknown = set(obj) - _KEYS
    if unknown:
        raise ProbeFileError(f"{where}: unknown key(s) {sorted(unknown)}")
    fields = {}
    for key in ("lesson_id", "anchor", "scenario"):
        val = obj.get(key)
        if not isinstance(val, str) or not val.strip() or len(val) > MAX_FIELD_CHARS:
            raise ProbeFileError(f"{where}: {key} must be a non-empty string (≤{MAX_FIELD_CHARS} chars)")
        fields[key] = val.strip()
    inc = _strings(obj.get("must_include"), where, "must_include")
    exc = _strings(obj.get("must_not_include"), where, "must_not_include")
    rx = obj.get("must_match")
    if rx is not None:
        if not isinstance(rx, str) or not rx or len(rx) > MAX_REGEX_CHARS:
            raise ProbeFileError(f"{where}: must_match must be a regex of ≤{MAX_REGEX_CHARS} chars")
        try:
            re.compile(rx)
        except re.error as e:
            raise ProbeFileError(f"{where}: invalid must_match regex ({e})") from None
    if not (inc or exc or rx):
        raise ProbeFileError(f"{where}: probe has no expectation")
    return LessonProbe(must_include=inc, must_not_include=exc, must_match=rx, **fields)


def load_probes(path: Path, baseline_body: Optional[str] = None) -> Optional[list[LessonProbe]]:
    """Load a sidecar. Returns None when absent; raises ProbeFileError when untrustworthy.

    With ``baseline_body`` the anchors are checked too: each must occur in
    exactly one paragraph of the baseline (orphaned or ambiguous anchors fail).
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
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        where = f"{path.name}:{n}"
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ProbeFileError(f"{where}: invalid JSON ({e.msg})") from None
        probe = _probe(obj, where)
        if probe.lesson_id in seen:
            raise ProbeFileError(f"{where}: duplicate lesson_id {probe.lesson_id!r}")
        seen.add(probe.lesson_id)
        probes.append(probe)
        if len(probes) > MAX_PROBES:
            raise ProbeFileError(f"{path.name}: more than {MAX_PROBES} probes")
    if not probes:
        raise ProbeFileError(f"{path.name}: present but contains no probes")
    if baseline_body is not None:
        for p in probes:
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
    status: str  # discriminating | dead | broken | error
    baseline_passed: Optional[bool] = None
    lesion_passed: Optional[bool] = None
    candidate_passed: Optional[bool] = None
    detail: str = ""

    @property
    def regressed(self) -> bool:
        return self.status == "discriminating" and self.candidate_passed is False


@dataclass
class ProbeReport:
    outcomes: list[ProbeOutcome] = field(default_factory=list)
    responder_calls: int = 0
    call_budget: int = 0
    unguarded: list[str] = field(default_factory=list)
    error: Optional[str] = None  # sidecar-level failure

    def count(self, status: str) -> int:
        return sum(o.status == status for o in self.outcomes)

    @property
    def regressions(self) -> list[ProbeOutcome]:
        return [o for o in self.outcomes if o.regressed]

    @property
    def passed(self) -> bool:
        return (self.error is None and not self.regressions and self.count("error") == 0
                and self.count("discriminating") > 0)

    def summary(self) -> str:
        if self.error:
            return f"invalid probe sidecar: {self.error}"
        parts = [f"{self.count('discriminating')}/{len(self.outcomes)} probes gate",
                 f"{len(self.regressions)} regression(s)"]
        for st in ("dead", "broken", "error"):
            if self.count(st):
                parts.append(f"{self.count(st)} {st}")
        parts.append(f"{self.responder_calls}/{self.call_budget} calls")
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "summary": self.summary(), "error": self.error,
                "responder_calls": self.responder_calls, "call_budget": self.call_budget,
                "outcomes": [{**asdict(o), "regressed": o.regressed} for o in self.outcomes],
                "unguarded": self.unguarded}


def run_probes(baseline: str, candidate: str, probes: list[LessonProbe], responder: Responder) -> ProbeReport:
    """Classify each probe by lesion, then test the candidate on discriminating ones."""
    if len(probes) > MAX_PROBES:
        raise ProbeFileError(f"more than {MAX_PROBES} probes")
    report = ProbeReport(call_budget=3 * len(probes))

    def ask(text: str, scenario: str) -> str:
        if report.responder_calls >= report.call_budget:  # defensive; cannot happen
            raise RuntimeError("responder call budget exhausted")
        report.responder_calls += 1
        out = responder(text, scenario)
        if not isinstance(out, str):
            raise TypeError(f"responder returned {type(out).__name__}, not str")
        return out

    for p in probes:
        lesion = lesion_text(baseline, p.anchor)
        if lesion is None:
            report.outcomes.append(ProbeOutcome(p.lesson_id, "error", detail="anchor not unique in baseline"))
            continue
        try:
            base_ok, why = p.check(ask(baseline, p.scenario))
            if not base_ok:
                report.outcomes.append(ProbeOutcome(p.lesson_id, "broken", False, detail=f"baseline fails: {why}"))
                continue
            les_ok, _ = p.check(ask(lesion, p.scenario))
            if les_ok:
                report.outcomes.append(ProbeOutcome(p.lesson_id, "dead", True, True,
                                                    detail="passes without the lesson"))
                continue
            cand_ok, why = p.check(ask(candidate, p.scenario))
        except Exception as e:  # fail closed on any responder failure
            report.outcomes.append(ProbeOutcome(p.lesson_id, "error", detail=f"{type(e).__name__}: {e}"[:300]))
            continue
        report.outcomes.append(ProbeOutcome(p.lesson_id, "discriminating", True, False, cand_ok,
                                            "kept" if cand_ok else f"candidate lost behavior: {why}"))
    report.unguarded = unguarded_lessons(baseline, probes)
    return report


_MARKERS = re.compile(
    r"\b(never|always|must|do not|don't|refuse|reject|only (?:if|when)|instead of|incident|"
    r"lesson|post-?mortem|regression|root cause|because)\b", re.IGNORECASE)


def unguarded_lessons(body: str, probes: list[LessonProbe], preview: int = 90) -> list[str]:
    """Lesson-like paragraphs no probe anchors (visibility only, never a verdict)."""
    out = []
    for para in paragraphs(body):
        lines = [ln for ln in para.strip().splitlines() if not ln.lstrip().startswith("#")]
        text = " ".join(" ".join(lines).split())
        if not text or text.startswith("```") or not _MARKERS.search(text):
            continue
        if any(p.anchor in para for p in probes):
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

    def respond(skill_text: str, scenario: str) -> str:
        with dspy.context(lm=lm):
            return SkillModule(skill_text)(task_input=scenario).output

    return respond


# ── Integration helpers ─────────────────────────────────────────────────────

def sidecar_for(skill_path: Path) -> Path:
    return skill_path.parent / SIDECAR_NAME


def gate(probes: Optional[list[LessonProbe]], baseline: str, candidate: str, responder: Responder):
    """Return (ConstraintResult | None, ProbeReport | None). None when no sidecar."""
    from evolution.core.constraints import ConstraintResult

    if probes is None:
        return None, None
    report = run_probes(baseline, candidate, probes, responder)
    if report.passed:
        msg = f"Lesson probes OK: {report.summary()}"
    elif report.regressions:
        msg = "Lost behavior guarded by lesson(s): " + ", ".join(o.lesson_id for o in report.regressions)
    else:
        msg = f"Lesson probes cannot vouch for candidate: {report.summary()}"
    details = "\n".join(f"{o.lesson_id}: {o.status} — {o.detail}" for o in report.outcomes)
    return ConstraintResult(report.passed, "lesson_probes", msg, details or None), report


# ── CLI ─────────────────────────────────────────────────────────────────────

def _body(path: Path) -> str:
    from evolution.skills.skill_module import split_frontmatter

    return split_frontmatter(path.read_text(encoding="utf-8"))[1]


def main(argv: Optional[list[str]] = None) -> int:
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
            return 0
        if a.responder == "extractive":
            responder = extractive_responder
        elif a.responder.startswith("model:"):
            import dspy

            responder = dspy_responder(dspy.LM(a.responder[6:]))
        else:
            ap.error("--responder must be 'extractive' or 'model:<id>'")
        report = run_probes(baseline, candidate, probes, responder)
    for o in report.outcomes:
        print(f"  {o.status:15} {o.lesson_id}: {o.detail}")
    print(("PASS " if report.passed else "FAIL ") + report.summary())
    if a.report:
        a.report.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0 if report.passed else 2


if __name__ == "__main__":
    sys.exit(main())
