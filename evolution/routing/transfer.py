"""Four-cell transfer audit: lexical x model selectors over two catalog versions.

Issue #186: a description edit can win the lexical proxy while regressing the
model that actually routes in Hermes. ``compare`` runs one selector over both
catalogs; it cannot say whether a lexical gain transfers to a model. This module
aligns the *same* pinned request batch across four cells -- (original, edited)
catalog x (lexical, model) selector -- and attributes every change by stable
query ID, never by row order or shared question text.

The lexical cells are computed live offline. The model cells come from two
separately recorded traces, each bound to its own catalog version, so a single
recording can never stand in for both arms (the #480/#503 rule). Decisions reuse
``parse_selection``/``is_correct``; evidence reuses the catalog, dataset and
prompt digests and the ``trace_model`` identity rules from the order/shortlist
replays. Missing rows are missing evidence, not wrong answers: they are excluded
from the paired denominator and counted, never scored as UNKNOWN.

This is a diagnostic, not a promotion gate. It does not accept or reject edits;
``regression_gate`` still owns that. Incomplete or incomparable material yields a
clear refusal of confirmation (``confirmatory=False``) or exploratory-only output.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Iterable, Optional

from evolution.routing.catalog import SkillCatalog, validate_candidate
from evolution.routing.dataset import RoutingDataset, check_integrity
from evolution.routing.evaluate import (
    _SINGLE_REPLAY_ERROR, _UnboundReplay, _paired_outcomes, is_correct, mcnemar_p, run, score,
)
from evolution.routing.selectors import Decision, PredictionsSelector, parse_selection, selection_prompt

# (lexical delta, model delta) -> attribution bucket. Exhaustive 3x3 grid.
CATEGORIES = {
    ("win", "win"): "both_improved",
    ("win", "tie"): "lexical_only_improved",
    ("tie", "win"): "model_only_improved",
    ("loss", "loss"): "both_regressed",
    ("loss", "tie"): "lexical_only_regressed",
    ("tie", "loss"): "model_only_regressed",
    ("win", "loss"): "lexical_gain_model_loss",
    ("loss", "win"): "lexical_loss_model_gain",
    ("tie", "tie"): "unchanged",
}


class TransferError(ValueError):
    """A refusal carrying a stable privacy-safe ``code`` and a detailed message.

    ``code`` is a fixed category suitable for redacted (summary) output; the
    inherited message (``detail``) keeps the full diagnostic for normal mode.
    """

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(detail)


class TraceBindingError(TransferError):
    """Structural trace binding failure located by arm and 1-based row number.

    ``index`` is 0 for arm-level failures (mixed prompt digests or model
    identity). The ``code`` never embeds raw IDs, catalog content or outputs, so
    summary mode can report ``arm``/``index``/``code`` without leaking sentinels.
    """

    def __init__(self, arm: str, index: int, code: str, detail: str):
        self.arm = arm
        self.index = index
        super().__init__(code, detail)


def read_rows(stream: Iterable[str]):
    """Parse JSONL, rejecting duplicate keys within a row (as order replay does)."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    for line in stream:
        if line.strip():
            yield json.loads(line, object_pairs_hook=unique)


def trace_plan(dataset: RoutingDataset, catalog: SkillCatalog):
    """Yield (example, row template) bound to this catalog and batch.

    The caller fills ``output`` and ``model`` from its own selector call (e.g.
    ``text_selector`` over a local completion). No inference happens here. The
    template pins the exact ``selection_prompt`` digest so replay can verify the
    model saw the canonical input for this catalog version.
    """
    pin = dataset.digest()
    digest = catalog.digest()
    for ex in dataset.examples:
        prompt_sha = hashlib.sha256(selection_prompt(ex.query, catalog).encode("utf-8")).hexdigest()
        yield ex, dict(id=ex.id, catalog=digest, dataset=pin, prompt_sha=prompt_sha)


@dataclass
class _TraceArm:
    by_id: dict
    model: Optional[str]
    prompt_present: bool


def _bind_trace(rows, dataset: RoutingDataset, catalog: SkillCatalog, arm: str) -> _TraceArm:
    """Validate that every row belongs to this catalog version and request batch.

    Structural binding failures (wrong catalog/batch, duplicate or extra ID,
    blank output, inconsistent prompt-digest presence, mixed model identity)
    raise ``ValueError``. Absent rows and prompt/model gaps are handled later as
    missing or incomparable evidence, not as errors.
    """
    from evolution.routing.shortlist import trace_model

    rows = list(rows)
    ids = {e.id for e in dataset.examples}
    cat_digest, pin = catalog.digest(), dataset.digest()
    by_id: dict = {}
    prompt_flags = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise TraceBindingError(arm, index, "row_not_object", f"{arm}: trace row must be a JSON object")
        for key in ("id", "catalog", "dataset", "output"):
            if key not in row:
                raise TraceBindingError(arm, index, "missing_key", f"{arm}: trace row missing {key!r}")
        rid = row["id"]
        # Validate the ID contract before any set membership or dict dedup lookup,
        # so unhashable types (list/dict) are binding errors, not TypeErrors.
        if not isinstance(rid, str) or not rid:
            raise TraceBindingError(arm, index, "bad_id",
                                    f"{arm}: trace id must be a non-empty string (got {type(rid).__name__})")
        if row["catalog"] != cat_digest:
            raise TraceBindingError(arm, index, "wrong_catalog",
                                    f"{arm}: trace bound to catalog {row['catalog']} != {cat_digest}")
        if row["dataset"] != pin:
            raise TraceBindingError(arm, index, "wrong_batch", f"{arm}: trace bound to a different request batch")
        if rid not in ids:
            raise TraceBindingError(arm, index, "unknown_id", f"{arm}: trace id {rid!r} is not in the evaluated split")
        if rid in by_id:
            raise TraceBindingError(arm, index, "duplicate_id",
                                    f"{arm}: duplicate or conflicting prediction for id {rid!r}")
        if not isinstance(row["output"], str) or not row["output"].strip():
            raise TraceBindingError(arm, index, "blank_output", f"{arm}: incomplete prediction for id {rid!r}")
        prompt_flags.add("prompt_sha" in row)
        by_id[rid] = row
    if len(prompt_flags) > 1:
        raise TraceBindingError(arm, 0, "mixed_prompt", f"{arm}: missing or inconsistent prompt digests")
    try:
        model = trace_model(rows)
    except ValueError as exc:
        raise TraceBindingError(arm, 0, "model_identity", f"{arm}: {exc}") from exc
    return _TraceArm(by_id, model, prompt_flags == {True})


def _prompt_mismatches(arm: _TraceArm, dataset: RoutingDataset, catalog: SkillCatalog) -> list:
    if not arm.prompt_present:
        return []
    out = []
    for ex in dataset.examples:
        row = arm.by_id.get(ex.id)
        if row is None:
            continue
        expected = hashlib.sha256(selection_prompt(ex.query, catalog).encode("utf-8")).hexdigest()
        if row.get("prompt_sha") != expected:
            out.append(ex.id)
    return out


def _delta(id_, wins, losses) -> str:
    if id_ in wins:
        return "win"
    if id_ in losses:
        return "loss"
    return "tie"


@dataclass
class TransferReport:
    confirmatory: bool
    status: str
    reasons: list
    split: str
    dataset_digest: str
    catalogs: dict
    changed_skills: list
    n: int
    complete_n: int
    missing: dict
    evidence: dict
    lexical: dict
    model: dict
    category_counts: dict
    categories: dict
    per_query: list

    def as_dict(self) -> dict:
        return asdict(self)


def _arm_block(outcomes, metrics_b, metrics_c, n) -> dict:
    changed, wins, losses, captured, victims = outcomes
    return dict(n=n, baseline=metrics_b.as_dict(), candidate=metrics_c.as_dict(),
                wins=wins, losses=losses, mcnemar_p=mcnemar_p(len(wins), len(losses)),
                captured=captured, victims=victims, changed_skills=changed)


def audit_transfer(dataset: RoutingDataset, baseline: SkillCatalog, candidate: SkillCatalog,
                   selector, original_rows, candidate_rows, *,
                   pinned_digest: Optional[str] = None, summary_only: bool = False) -> TransferReport:
    """Align four cells on the same batch and attribute changes by query ID.

    ``dataset`` is the evaluated split. ``original_rows``/``candidate_rows`` are
    JSONL rows bound to the baseline/candidate catalog respectively (see
    ``trace_plan``). Raises ``TransferError`` (a ``ValueError``) on integrity,
    contract, pin, identical-catalog or trace binding failures; trace binding
    failures are ``TraceBindingError`` carrying ``arm``/``index``/``code``. A
    no-op edit whose candidate digest equals the baseline is refused, so a single
    recording copied to both arms cannot reach confirmation. Returns a report
    whose ``confirmatory`` flag is False for incomplete or incomparable evidence.
    """
    if not dataset.examples:
        raise TransferError("empty_split", "empty split")
    integrity = check_integrity(dataset, baseline)
    if not integrity.ok:
        raise TransferError("integrity", "split integrity failed: " + "; ".join(integrity.errors[:5]))
    contract = validate_candidate(baseline, candidate)
    if contract:
        raise TransferError("contract", "; ".join(contract))
    # A no-op edit (empty rewrite, self-overwrite, or one recording copied to both
    # arms) has identical content digests and must never reach confirmation. Compare
    # content digests, not file paths or selection answers: distinct catalogs that
    # happen to select identically are still a valid audit.
    if baseline.digest() == candidate.digest():
        raise TransferError("identical_catalog",
                            "candidate catalog is identical to the original; no description edit to audit")
    if pinned_digest is not None and dataset.digest() != pinned_digest:
        raise TransferError("pin_mismatch", f"held-out digest {dataset.digest()} != pinned {pinned_digest}")

    # The lexical arm must be live: a single recording cannot represent both catalogs.
    if isinstance(selector, PredictionsSelector):
        raise _UnboundReplay(_SINGLE_REPLAY_ERROR)
    bd = run(dataset, baseline, selector)
    if any(d.replayed for d in bd):
        raise _UnboundReplay(_SINGLE_REPLAY_ERROR)
    cd = run(dataset, candidate, selector)
    if any(d.replayed for d in cd):
        raise _UnboundReplay(_SINGLE_REPLAY_ERROR)

    arm_a = _bind_trace(original_rows, dataset, baseline, "model_original")
    arm_b = _bind_trace(candidate_rows, dataset, candidate, "model_candidate")

    examples = dataset.examples
    split_ids = [e.id for e in examples]
    a_dec = {e.id: replace(parse_selection(arm_a.by_id[e.id]["output"], baseline), replayed=True)
             if e.id in arm_a.by_id else None for e in examples}
    b_dec = {e.id: replace(parse_selection(arm_b.by_id[e.id]["output"], candidate), replayed=True)
             if e.id in arm_b.by_id else None for e in examples}
    complete = [e for e in examples if a_dec[e.id] is not None and b_dec[e.id] is not None]
    subset = RoutingDataset(complete)

    lex_out = _paired_outcomes(dataset, baseline, candidate, bd, cd)
    lex_block = _arm_block(lex_out, score(dataset, baseline, bd), score(dataset, candidate, cd), len(examples))
    mod_out = _paired_outcomes(subset, baseline, candidate,
                               [a_dec[e.id] for e in complete], [b_dec[e.id] for e in complete])
    mod_block = _arm_block(mod_out, score(subset, baseline, [a_dec[e.id] for e in complete]),
                           score(subset, candidate, [b_dec[e.id] for e in complete]), len(complete))

    lex_wins, lex_losses = set(lex_out[1]), set(lex_out[2])
    mod_wins, mod_losses = set(mod_out[1]), set(mod_out[2])
    lex_label = {e.id: (bd[i].outcome_label, cd[i].outcome_label) for i, e in enumerate(examples)}
    categories: dict = {name: [] for name in CATEGORIES.values()}
    categories["incomplete"] = []
    per_query = []
    for e in examples:
        a, b = a_dec[e.id], b_dec[e.id]
        if a is None or b is None:
            bucket = "incomplete"
        else:
            bucket = CATEGORIES[(_delta(e.id, lex_wins, lex_losses), _delta(e.id, mod_wins, mod_losses))]
        categories[bucket].append(e.id)
        per_query.append(dict(id=e.id, lexical=list(lex_label[e.id]),
                              model=[a.outcome_label if a is not None else None,
                                     b.outcome_label if b is not None else None],
                              category=bucket))
    category_counts = {name: len(ids) for name, ids in categories.items()}

    missing_a = [i for i in split_ids if i not in arm_a.by_id]
    missing_b = [i for i in split_ids if i not in arm_b.by_id]
    mismatch_a = _prompt_mismatches(arm_a, dataset, baseline)
    mismatch_b = _prompt_mismatches(arm_b, dataset, candidate)
    verified_a = arm_a.prompt_present and not mismatch_a
    verified_b = arm_b.prompt_present and not mismatch_b
    same_model = arm_a.model is not None and arm_a.model == arm_b.model

    reasons: list = []
    if missing_a:
        reasons.append(f"model_original missing {len(missing_a)} request(s)")
    if missing_b:
        reasons.append(f"model_candidate missing {len(missing_b)} request(s)")
    for arm, present, mismatch in (("model_original", arm_a.prompt_present, mismatch_a),
                                   ("model_candidate", arm_b.prompt_present, mismatch_b)):
        if not present:
            reasons.append(f"{arm} trace has no prompt digests (legacy)")
        elif mismatch:
            reasons.append(f"{arm} prompt differs from the canonical template on {len(mismatch)} request(s)")
    if arm_a.model is None or arm_b.model is None:
        reasons.append("model identity not recorded on both arms")
    elif not same_model:
        reasons.append("model identities differ across arms")
    if pinned_digest is None:
        reasons.append("held-out split not pinned")
    if any(e.split != "test" for e in examples):
        reasons.append("confirmation requires the test split")

    confirmatory = not reasons
    status = "incomplete" if (missing_a or missing_b) else ("incomparable" if reasons else "complete")
    report = TransferReport(
        confirmatory=confirmatory, status=status, reasons=reasons,
        split=examples[0].split if examples else "", dataset_digest=dataset.digest(),
        catalogs=dict(original=baseline.digest(), candidate=candidate.digest()),
        changed_skills=lex_out[0], n=len(examples), complete_n=len(complete),
        missing=dict(model_original=missing_a, model_candidate=missing_b),
        evidence=dict(model=dict(original=arm_a.model, candidate=arm_b.model, same=same_model),
                      prompt_verified=dict(original=verified_a, candidate=verified_b),
                      prompt_mismatches=dict(original=mismatch_a, candidate=mismatch_b)),
        lexical=lex_block, model=mod_block, category_counts=category_counts,
        categories=categories, per_query=per_query,
    )
    if summary_only:
        return _redact(report)
    return report


def _redact(report: TransferReport) -> TransferReport:
    """Counts-only view: drop query IDs and row-level tables for privacy."""
    d = report.as_dict()
    d["per_query"] = []
    d["categories"] = {}
    d["missing"] = {k: len(v) for k, v in d["missing"].items()}
    d["evidence"]["prompt_mismatches"] = {k: len(v) for k, v in d["evidence"]["prompt_mismatches"].items()}
    for block in (d["lexical"], d["model"]):
        block["wins"] = len(block["wins"])
        block["losses"] = len(block["losses"])
        block["captured"] = {k: len(v) for k, v in block["captured"].items()}
        block["victims"] = {k: len(v) for k, v in block["victims"].items()}
    return TransferReport(**d)