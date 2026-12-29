"""Sealed hidden-set evaluation of a frozen control against a frozen candidate.

The flow addresses issue #118 (and is the verifier groundwork #116 needs):

1. ``seal`` splits papers so no paper is in more than one split. Visible
   train/val tasks go into the manifest. Hidden tasks, with their answers and
   a random salt, go into a separate sealed file kept outside the candidate
   workspace. The manifest stores only a salted SHA-256 commitment and the
   number of hidden tasks.
2. ``freeze`` records the SHA-256 of the control and candidate artifacts
   (for example two SKILL.md files) before hidden questions are released.
3. Both arms answer the hidden questions elsewhere. This module never runs
   arms. It reads their text responses as data.
4. ``evaluate`` checks every digest, the commitment, split disjointness,
   hidden-answer leakage into either artifact and complete response
   coverage, then grades per paper and runs a paired sign-flip test across
   papers.
5. ``replay`` recomputes the verdict from the raw inputs and requires
   byte-identical output.

Any integrity problem raises :class:`VerificationError` and nothing gets
scored. An underpowered or tied comparison is rejected, never accepted.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

from evolution.core.stats import paired_permutation_pvalue
from evolution.verification.arxiv import (
    Paper, VerificationError, assert_disjoint, _grade, papers_json, title_key,
    split_by_paper, tasks_for, validate_papers,
)

SCHEMA = "hermes.verification.arxiv/2"
MAX_RESPONSE_CHARS = 20_000
_SOURCES = ("arxiv.py", "harness.py", "../core/stats.py")


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def grader_digest() -> str:
    """Digest of the grading code, so a changed grader cannot replay old verdicts."""
    here = Path(__file__).parent
    return sha256(b"".join(sha256((here / n).read_bytes()).encode() for n in _SOURCES))


def commitment(salt: str, hidden: list[dict]) -> str:
    return sha256(bytes.fromhex(salt) + canonical(hidden))


def seal(papers, *, seed: int, hidden_fraction: float = 1 / 3,
         salt: str | None = None, preserve_primary: bool = False) -> tuple[dict, dict]:
    papers = validate_papers(papers)
    split = split_by_paper(papers, seed=seed, hidden_fraction=hidden_fraction)
    salt = salt or secrets.token_hex(32)
    hidden = tasks_for(split["hidden"])
    manifest = {
        "schema": SCHEMA,
        "seed": seed,
        "preserve_primary": preserve_primary,
        "grader_sha256": grader_digest(),
        "train": tasks_for(split["train"]),
        "val": tasks_for(split["val"]),
        "hidden": {"count": len(hidden), "commitment": commitment(salt, hidden)},
    }
    _scan_manifest(manifest, split["hidden"])
    sealed = {"schema": SCHEMA, "salt": salt, "tasks": hidden,
              "papers": papers_json(papers),
              "manifest_sha256": sha256(canonical(manifest))}
    return manifest, sealed


def hidden_questions(manifest: dict, sealed: dict) -> list[dict]:
    hidden, _ = _open(manifest, sealed)
    return [{"id": t["id"], "question": t["question"]} for t in hidden]


def freeze(manifest: dict, control: bytes, candidate: bytes) -> dict:
    if not control.strip() or not candidate.strip() or control == candidate:
        raise VerificationError("require distinct nonempty arms")
    return {"schema": SCHEMA, "manifest_sha256": sha256(canonical(manifest)),
            "control_sha256": sha256(control), "candidate_sha256": sha256(candidate)}


def _open(manifest: dict, sealed: dict):
    if manifest.get("schema") != SCHEMA or sealed.get("schema") != SCHEMA:
        raise VerificationError("unknown schema")
    if sealed.get("manifest_sha256") != sha256(canonical(manifest)):
        raise VerificationError("sealed file belongs to a different manifest")
    if manifest.get("grader_sha256") != grader_digest():
        raise VerificationError("grader changed since the hidden set was sealed")
    if not isinstance(manifest.get("preserve_primary"), bool):
        raise VerificationError("invalid primary task policy")
    hidden = sealed.get("tasks")
    salt = sealed.get("salt")
    if not isinstance(hidden, list) or not isinstance(salt, str) or len(salt) != 64:
        raise VerificationError("malformed sealed file")
    if commitment(salt, hidden) != manifest["hidden"]["commitment"] \
            or len(hidden) != manifest["hidden"]["count"]:
        raise VerificationError("hidden set does not match its commitment")
    universe = validate_papers(sealed.get("papers", []))
    by_id = {p.arxiv_id: p for p in universe}
    if sorted(map(_task_key, tasks_for(universe))) != sorted(
            map(_task_key, manifest["train"] + manifest["val"] + hidden)):
        raise VerificationError("tasks do not match the sealed fact list")
    groups = {name: [t["paper"] for t in manifest[name]] for name in ("train", "val")}
    groups["hidden"] = [t["paper"] for t in hidden]
    assert_disjoint(groups)
    hidden_papers = [by_id[i] for i in sorted(set(groups["hidden"]))]
    _scan_manifest(manifest, hidden_papers)
    return hidden, universe


def _task_key(t: dict) -> str:
    return sha256(canonical(t))


def _scan_manifest(manifest: dict, hidden_papers: list[Paper]) -> None:
    # JSON escapes for accented letters change title_key. Scan the visible
    # spelling while keeping canonical bytes unchanged for the commitment.
    _scan_leaks(json.dumps(manifest, sort_keys=True, ensure_ascii=False), hidden_papers, "manifest")


def _scan_leaks(text: str, hidden_papers: list[Paper], where: str) -> None:
    compact = title_key(text)
    for p in hidden_papers:
        if p.arxiv_id in text or title_key(p.title) in compact:
            raise VerificationError(f"hidden paper {p.arxiv_id} leaked into {where}")


def _responses(doc: dict, frozen: str, ids: list[str], arm: str) -> dict:
    if not isinstance(doc, dict) or doc.get("artifact_sha256") != frozen:
        raise VerificationError(f"{arm} responses are not from the frozen {arm} artifact")
    out = doc.get("responses")
    if not isinstance(out, dict) or sorted(out) != sorted(ids):
        raise VerificationError(f"{arm} responses must cover exactly the hidden tasks")
    for value in out.values():
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_RESPONSE_CHARS:
            raise VerificationError(f"{arm} response is not text or is too long")
    return out


def evaluate(manifest: dict, sealed: dict, frozen: dict, control: bytes, candidate: bytes,
             control_responses: dict, candidate_responses: dict, *, alpha: float = 0.05,
             min_delta: float = 0.05, max_regressions: int = 0) -> dict:
    if (alpha, min_delta, max_regressions) != (0.05, 0.05, 0):
        raise VerificationError("policy differs from the pinned grader")
    hidden, universe = _open(manifest, sealed)
    expected = freeze(manifest, control, candidate)
    for key in ("schema", "manifest_sha256", "control_sha256", "candidate_sha256"):
        if frozen.get(key) != expected[key]:
            raise VerificationError(f"freeze record mismatch: {key}")
    hidden_papers = [p for p in universe if p.arxiv_id in {t["paper"] for t in hidden}]
    for arm, blob in (("control", control), ("candidate", candidate)):
        _scan_leaks(blob.decode("utf-8", "replace"), hidden_papers, f"{arm} artifact")
    ids = [t["id"] for t in hidden]
    arms = {"control": _responses(control_responses, expected["control_sha256"], ids, "control"),
            "candidate": _responses(candidate_responses, expected["candidate_sha256"], ids, "candidate")}

    per_paper: dict[str, dict[str, list[float]]] = {}
    trace = sha256(canonical(expected))
    by_kind = {}
    feedback = []
    author_forms = {}
    for task in sorted(hidden, key=lambda t: t["id"]):
        row = per_paper.setdefault(task["paper"], {"control": [], "candidate": []})
        for arm, answers in arms.items():
            score, note = _grade(task, answers[task["id"]], universe, author_forms)
            scores = by_kind.setdefault(task['kind'], {'control': [], 'candidate': []})
            scores[arm].append(score)
            # YYMM is already present in the year question. Diagnostic only.
            if task['kind'] != 'year':
                row[arm].append(score)
            trace = sha256(f"{trace}:{task['id']}:{arm}:{score}".encode())
            if arm == "candidate" and score < 1:
                feedback.append({"task": task["id"], "kind": task["kind"], "note": note})
    papers = sorted(per_paper)
    base = [sum(per_paper[p]["control"]) / len(per_paper[p]["control"]) for p in papers]
    cand = [sum(per_paper[p]["candidate"]) / len(per_paper[p]["candidate"]) for p in papers]
    # Every sealed paper has the same primary tasks. Count binary scores first:
    # summing six rounded thirds can put a true 6/120 gain below the 0.05 gate.
    primary_tasks = sum(len(row["control"]) for row in per_paper.values())
    control_hits = sum(sum(row["control"]) for row in per_paper.values())
    candidate_hits = sum(sum(row["candidate"]) for row in per_paper.values())
    delta = (candidate_hits - control_hits) / primary_tasks
    regressions = sum(c < b for b, c in zip(base, cand))
    task_losses = sum(c < b for row in per_paper.values()
                      for b, c in zip(row["control"], row["candidate"], strict=True))
    p_value = paired_permutation_pvalue(base, cand)
    reasons = []
    if 2 ** -len(papers) > alpha:
        reasons.append(f"underpowered: {len(papers)} hidden papers cannot reach p<={alpha}")
    if delta < min_delta:
        reasons.append(f"mean gain {delta} below {min_delta}")
    if p_value > alpha:
        reasons.append(f"p={p_value} above {alpha}")
    if manifest["preserve_primary"] and task_losses:
        reasons.append(f"{task_losses} primary tasks regressed (limit 0)")
    if regressions > max_regressions:
        reasons.append(f"{regressions} papers regressed (limit {max_regressions})")
    body = {
        "schema": SCHEMA,
        "decision": "reject" if reasons else "accept",
        "reasons": reasons,
        "policy": {"alpha": alpha, "min_delta": min_delta, "max_regressions": max_regressions},
        "inputs": dict(expected, commitment=manifest["hidden"]["commitment"],
                       grader_sha256=manifest["grader_sha256"],
                       control_responses_sha256=sha256(canonical(control_responses)),
                       candidate_responses_sha256=sha256(canonical(candidate_responses))),
        "hidden_papers": len(papers),
        "hidden_tasks": len(hidden),
        "primary_tasks": primary_tasks,
        "diagnostic_only": ["year"],
        "by_kind": {kind: {arm: round(sum(values) / len(values), 6)
                           for arm, values in scores.items()} for kind, scores in by_kind.items()},
        "control_mean": round(control_hits / primary_tasks, 6),
        "candidate_mean": round(candidate_hits / primary_tasks, 6),
        "delta": delta,
        "p_value": p_value,
        "improved_papers": sum(c > b for b, c in zip(base, cand)),
        "regressed_papers": regressions,
        "regressed_primary_tasks": task_losses,
        "preserve_primary": manifest["preserve_primary"],
        "tied_papers": sum(c == b for b, c in zip(base, cand)),
        "trace_sha256": trace,
        "candidate_feedback": feedback,
    }
    return dict(body, verdict_sha256=sha256(canonical(body)))


def replay(verdict: dict, *args, **kwargs) -> dict:
    """Independently recompute a verdict; raise unless it matches exactly."""
    body = {k: v for k, v in verdict.items() if k != "verdict_sha256"}
    if verdict.get("verdict_sha256") != sha256(canonical(body)):
        raise VerificationError("verdict file was edited after it was written")
    kwargs = dict(verdict.get("policy", {}), **kwargs)
    again = evaluate(*args, **kwargs)
    if canonical(again) != canonical(verdict):
        raise VerificationError("replay disagrees with the recorded verdict")
    return again