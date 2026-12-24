"""Independent expectations for the four-cell lexical x model transfer audit."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from evolution.routing import (
    Decision, LexicalSelector, PredictionsSelector, RoutingDataset, RoutingExample,
    SkillCatalog, SkillEntry, audit_transfer, check_integrity, compare, trace_plan,
)
from evolution.routing.cli import main
from evolution.routing.evaluate import _UnboundReplay
from evolution.routing.transfer import read_rows

CAT = SkillCatalog((
    SkillEntry("notes", "capture meeting minutes and action items", "productivity"),
    SkillEntry("tasks", "track todo checklist deadlines", "productivity"),
    SkillEntry("weather", "forecast rain temperature climate", "science"),
))
CAND = CAT.with_descriptions({"notes": "capture meeting minutes action items standup"})
MODEL = "unit-model"


def _examples():
    pos = [
        ("both_win", "zz k0"), ("lex_only", "zz k1"), ("mod_only", "zz k2"),
        ("both_loss", "zz k3"), ("lex_loss_only", "zz k4"), ("mod_loss_only", "zz k5"),
        ("lex_gain_mod_loss", "zz k6"), ("lex_loss_mod_gain", "zz k7"), ("unchanged", "zz k8"),
        ("unknown", "zz k10"), ("missing", "zz k11"),
    ]
    exs = [RoutingExample(i, q, "notes") for i, q in pos]
    exs.append(RoutingExample("refusal", "zz k9", None, kind="no_skill"))
    exs.append(RoutingExample("d1", "zz shared", "notes"))
    exs.append(RoutingExample("d2", "zz shared", "notes"))
    return exs


DS = RoutingDataset(_examples())

# Desired lexical correctness per id: (baseline_correct, candidate_correct).
LEX = {
    "both_win": (False, True), "lex_only": (False, True), "lex_gain_mod_loss": (False, True),
    "both_loss": (True, False), "lex_loss_only": (True, False), "lex_loss_mod_gain": (True, False),
}
# Model raw outputs per id: (baseline, candidate); None means the row is absent.
MOD = {
    "both_win": ("tasks", "notes"), "lex_only": ("notes", "notes"), "mod_only": ("tasks", "notes"),
    "both_loss": ("notes", "tasks"), "lex_loss_only": ("notes", "notes"), "mod_loss_only": ("notes", "tasks"),
    "lex_gain_mod_loss": ("notes", "tasks"), "lex_loss_mod_gain": ("tasks", "notes"),
    "unchanged": ("notes", "notes"), "refusal": ("NONE", "NONE"), "unknown": ("notes", "ghost"),
    "missing": ("notes", None), "d1": ("notes", "notes"), "d2": ("notes", "tasks"),
}


def _selector():
    table = {}
    for ex in DS.examples:
        base_ok, cand_ok = LEX.get(ex.id, (True, True))
        if ex.expected is None:
            table[(ex.query, CAT.digest())] = Decision(None, abstained=True)
            table[(ex.query, CAND.digest())] = Decision(None, abstained=True)
            continue
        table[(ex.query, CAT.digest())] = Decision("notes") if base_ok else Decision(None, abstained=True)
        table[(ex.query, CAND.digest())] = Decision("notes") if cand_ok else Decision(None, abstained=True)

    def select(query, catalog):
        return table[(query, catalog.digest())]
    return select


def _trace(catalog, arm):
    rows = []
    for ex, tpl in trace_plan(DS, catalog):
        out = MOD[ex.id][0 if arm == "original" else 1]
        if out is None:
            continue
        rows.append(dict(tpl, output=out, model=MODEL))
    return rows


def _audit(**kw):
    return audit_transfer(DS, CAT, CAND, _selector(), _trace(CAT, "original"),
                          _trace(CAND, "candidate"), pinned_digest=DS.digest(), **kw)


def test_case_passes_integrity():
    assert check_integrity(DS, CAT).ok


def test_exhaustive_four_cell_categories():
    d = _audit().as_dict()
    assert d["n"] == 14 and d["complete_n"] == 13
    assert d["category_counts"] == {
        "both_improved": 1, "lexical_only_improved": 1, "model_only_improved": 1,
        "both_regressed": 1, "lexical_only_regressed": 1, "model_only_regressed": 3,
        "lexical_gain_model_loss": 1, "lexical_loss_model_gain": 1, "unchanged": 3, "incomplete": 1,
    }
    assert d["lexical"]["n"] == 14 and d["model"]["n"] == 13
    assert set(d["lexical"]["wins"]) == {"both_win", "lex_only", "lex_gain_mod_loss"}
    assert set(d["lexical"]["losses"]) == {"both_loss", "lex_loss_only", "lex_loss_mod_gain"}
    assert set(d["model"]["wins"]) == {"both_win", "mod_only", "lex_loss_mod_gain"}
    assert set(d["model"]["losses"]) == {"both_loss", "mod_loss_only", "lex_gain_mod_loss", "unknown", "d2"}
    assert d["missing"] == {"model_original": [], "model_candidate": ["missing"]}
    by_id = {r["id"]: r for r in d["per_query"]}
    assert by_id["lex_gain_mod_loss"]["category"] == "lexical_gain_model_loss"
    assert by_id["lex_gain_mod_loss"]["lexical"] == ["NONE", "notes"]
    assert by_id["lex_gain_mod_loss"]["model"] == ["notes", "tasks"]
    assert by_id["missing"]["model"] == ["notes", None]
    assert by_id["missing"]["category"] == "incomplete"
    assert by_id["unknown"]["model"] == ["notes", "UNKNOWN"]
    assert by_id["refusal"]["model"] == ["NONE", "NONE"] and by_id["refusal"]["category"] == "unchanged"
    # Shared query text, distinct IDs, distinct model outcomes.
    assert by_id["d1"]["category"] == "unchanged" and by_id["d2"]["category"] == "model_only_regressed"
    assert by_id["d1"]["model"] == ["notes", "notes"] and by_id["d2"]["model"] == ["notes", "tasks"]


def test_complete_evidence_is_confirmatory():
    rows_a = [dict(tpl, output=MOD[ex.id][0], model=MODEL) for ex, tpl in trace_plan(DS, CAT)]
    rows_b = [dict(tpl, output=(MOD[ex.id][1] or "notes"), model=MODEL) for ex, tpl in trace_plan(DS, CAND)]
    rep = audit_transfer(DS, CAT, CAND, _selector(), rows_a, rows_b, pinned_digest=DS.digest())
    assert rep.confirmatory and rep.status == "complete" and not rep.reasons
    assert rep.as_dict()["complete_n"] == 14


def test_alignment_survives_row_reordering():
    import random
    a, b = _trace(CAT, "original"), _trace(CAND, "candidate")
    random.Random(7).shuffle(a)
    random.Random(11).shuffle(b)
    base = _audit().as_dict()["per_query"]
    shuffled = audit_transfer(DS, CAT, CAND, _selector(), a, b, pinned_digest=DS.digest()).as_dict()["per_query"]
    assert {r["id"]: r for r in base} == {r["id"]: r for r in shuffled}


def test_missing_evidence_is_not_a_wrong_answer():
    d = _audit().as_dict()
    assert "missing" not in d["model"]["losses"] and "missing" not in d["model"]["wins"]
    assert d["model"]["baseline"]["n"] == d["model"]["candidate"]["n"] == 13
    assert d["model"]["candidate"]["unknowns"] == 1  # only the hallucinated 'ghost', not the absent row
    assert d["category_counts"]["incomplete"] == 1
    assert _audit().status == "incomplete" and not _audit().confirmatory


def test_unknown_output_is_wrong_not_abstention():
    d = _audit().as_dict()
    assert "unknown" in d["model"]["losses"]
    assert d["model"]["candidate"]["unknown_rate"] > 0
    assert d["model"]["candidate"]["abstention_recall"] == 1.0  # refusal still correct


def test_binding_failures_raise():
    good_a, good_b = _trace(CAT, "original"), _trace(CAND, "candidate")
    wrong_cat = [dict(r, catalog=CAT.digest()) for r in good_b]  # candidate arm bound to original
    wrong_batch = [dict(r, dataset="0" * 64) for r in good_b]
    extra = good_b + [dict(good_b[0], id="not-in-split")]
    dup = good_b + [good_b[0]]
    blank = [dict(good_b[0], output="  "), *good_b[1:]]
    mixed_prompt = [ {k: v for k, v in good_b[0].items() if k != "prompt_sha"}, *good_b[1:] ]
    mixed_model = [dict(good_b[0], model="other"), *good_b[1:]]
    partial_model = [{k: v for k, v in good_b[0].items() if k != "model"}, *good_b[1:]]
    for bad in (wrong_cat, wrong_batch, extra, dup, blank, mixed_prompt, mixed_model, partial_model):
        with pytest.raises(ValueError):
            audit_transfer(DS, CAT, CAND, _selector(), good_a, bad, pinned_digest=DS.digest())


def test_duplicate_json_key_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        list(read_rows(['{"id": "a", "id": "b"}']))


def test_single_recording_cannot_serve_both_arms():
    # The original-catalog recording is bound to the original digest; using it for
    # the candidate arm is a wrong-catalog binding error, not a free second arm.
    with pytest.raises(ValueError, match="catalog"):
        audit_transfer(DS, CAT, CAND, _selector(), _trace(CAT, "original"),
                       _trace(CAT, "original"), pinned_digest=DS.digest())


def test_comparability_gaps_refuse_confirmation():
    good_a = [dict(tpl, output=MOD[ex.id][0], model=MODEL) for ex, tpl in trace_plan(DS, CAT)]
    good_b = [dict(tpl, output=(MOD[ex.id][1] or "notes"), model=MODEL) for ex, tpl in trace_plan(DS, CAND)]
    # prompt mismatch (e.g. a leaky format example changed the prompt)
    mismatch = [dict(good_b[0], prompt_sha="f" * 64), *good_b[1:]]
    rep = audit_transfer(DS, CAT, CAND, _selector(), good_a, mismatch, pinned_digest=DS.digest())
    assert not rep.confirmatory and rep.status == "incomparable"
    assert rep.as_dict()["evidence"]["prompt_mismatches"]["candidate"] == [good_b[0]["id"]]
    # legacy trace without prompt digests
    legacy = [{k: v for k, v in r.items() if k != "prompt_sha"} for r in good_b]
    rep = audit_transfer(DS, CAT, CAND, _selector(), good_a, legacy, pinned_digest=DS.digest())
    assert not rep.confirmatory and "legacy" in " ".join(rep.reasons)
    # different model versions across arms
    other = [dict(r, model="other-model") for r in good_b]
    rep = audit_transfer(DS, CAT, CAND, _selector(), good_a, other, pinned_digest=DS.digest())
    assert not rep.confirmatory and "differ" in " ".join(rep.reasons)
    # anonymous rows: historical only
    anon_a = [{k: v for k, v in r.items() if k != "model"} for r in good_a]
    anon_b = [{k: v for k, v in r.items() if k != "model"} for r in good_b]
    rep = audit_transfer(DS, CAT, CAND, _selector(), anon_a, anon_b, pinned_digest=DS.digest())
    assert not rep.confirmatory and rep.as_dict()["evidence"]["model"]["same"] is False
    # unpinned
    assert not audit_transfer(DS, CAT, CAND, _selector(), good_a, good_b).confirmatory


def test_pin_mismatch_and_contract_are_hard_errors():
    with pytest.raises(ValueError, match="pinned"):
        audit_transfer(DS, CAT, CAND, _selector(), _trace(CAT, "original"),
                       _trace(CAND, "candidate"), pinned_digest="deadbeef")
    bad_cand = SkillCatalog((replace(CAT.entries[0], description="x" * 501), *CAT.entries[1:]))
    with pytest.raises(ValueError):
        audit_transfer(DS, CAT, bad_cand, _selector(), _trace(CAT, "original"),
                       _trace(CAND, "candidate"), pinned_digest=DS.digest())


def test_lexical_arm_rejects_replay():
    saved = PredictionsSelector({e.query: "notes" for e in DS.examples})
    with pytest.raises(_UnboundReplay):
        audit_transfer(DS, CAT, CAND, saved, _trace(CAT, "original"),
                       _trace(CAND, "candidate"), pinned_digest=DS.digest())

    def forwarded(query, catalog):
        return replace(Decision("notes"), replayed=True)
    with pytest.raises(_UnboundReplay):
        audit_transfer(DS, CAT, CAND, forwarded, _trace(CAT, "original"),
                       _trace(CAND, "candidate"), pinned_digest=DS.digest())


def test_empty_split_raises():
    with pytest.raises(ValueError, match="empty"):
        audit_transfer(RoutingDataset([]), CAT, CAND, _selector(), [], [], pinned_digest="x")


def test_privacy_default_and_summary_only():
    rep = _audit()
    text = json.dumps(rep.as_dict(), ensure_ascii=False)
    for ex in DS.examples:
        assert ex.query not in text  # no raw request text
    assert "ghost" not in text  # raw hallucinated output is not echoed
    summary = _audit(summary_only=True).as_dict()
    assert summary["per_query"] == [] and summary["categories"] == {}
    assert summary["missing"] == {"model_original": 0, "model_candidate": 1}
    assert isinstance(summary["model"]["wins"], int)
    assert summary["category_counts"]["lexical_gain_model_loss"] == 1
    assert "zz" not in json.dumps(summary)


def test_label_leakage_is_refused():
    leaky = RoutingDataset(DS.examples + [RoutingExample("leak", "use notes now", "notes")])
    with pytest.raises(ValueError, match="integrity"):
        audit_transfer(leaky, CAT, CAND, _selector(), _trace(CAT, "original"),
                       _trace(CAND, "candidate"), pinned_digest=leaky.digest())


def test_capture_and_victims_reused_for_model_arm():
    # A foreign query (expected tasks) newly pulled by edited notes in the model arm.
    ds = RoutingDataset([RoutingExample("f", "zz foreign", "tasks")])
    cat = CAT
    cand = CAND
    sel = lambda q, c: Decision("tasks")
    a = [dict(tpl, output="tasks", model=MODEL) for _, tpl in trace_plan(ds, cat)]
    b = [dict(tpl, output="notes", model=MODEL) for _, tpl in trace_plan(ds, cand)]
    d = audit_transfer(ds, cat, cand, sel, a, b, pinned_digest=ds.digest()).as_dict()
    assert d["model"]["captured"] == {"notes": ["f"]}
    assert d["model"]["victims"] == {"tasks": ["f"]}
    assert d["model"]["losses"] == ["f"]


def _write_fixtures(tmp_path, rows_a, rows_b, dataset=DS, candidate=CAND):
    skills = tmp_path / "skills"
    for e in CAT.entries:
        d = skills / e.category / e.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {e.name}\ndescription: {e.description}\n---\n# body\n", encoding="utf-8")
    data = tmp_path / "d.jsonl"
    dataset.save(data)
    cand = tmp_path / "c.json"
    cand.write_text(json.dumps({e.name: e.description for e in candidate.entries
                                if e.description != CAT.get(e.name).description}), encoding="utf-8")
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    pa.write_text("".join(json.dumps(r) + "\n" for r in rows_a), encoding="utf-8")
    pb.write_text("".join(json.dumps(r) + "\n" for r in rows_b), encoding="utf-8")
    return skills, data, cand, pa, pb


def test_cli_success_incomplete_and_errors(tmp_path, capsys):
    skills, data, cand, pa, pb = _write_fixtures(tmp_path, _trace(CAT, "original"), _trace(CAND, "candidate"))
    pin = DS.digest()
    args = ["transfer", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cand),
            "--pin", pin, "--threshold", "0", "--model-original", str(pa), "--model-candidate", str(pb)]
    # incomplete (missing row) -> exit 1, report still emitted
    assert main(args) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "incomplete" and out["confirmatory"] is False
    # complete -> exit 0
    rows_b = [dict(tpl, output=(MOD[ex.id][1] or "notes"), model=MODEL) for ex, tpl in trace_plan(DS, CAND)]
    pb.write_text("".join(json.dumps(r) + "\n" for r in rows_b), encoding="utf-8")
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["confirmatory"] is True
    # summary-only privacy
    assert main(args + ["--summary-only"]) == 0
    assert json.loads(capsys.readouterr().out)["per_query"] == []
    # wrong pin -> exit 2
    assert main(["transfer", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cand),
                 "--pin", "deadbeef", "--threshold", "0", "--model-original", str(pa), "--model-candidate", str(pb)]) == 2
    capsys.readouterr()
    # missing --pin -> exit 2
    assert main(["transfer", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cand),
                 "--threshold", "0", "--model-original", str(pa), "--model-candidate", str(pb)]) == 2
    capsys.readouterr()
    # wrong-catalog trace -> exit 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps(dict(r, catalog=CAT.digest())) + "\n" for r in rows_b), encoding="utf-8")
    assert main(["transfer", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cand),
                 "--pin", pin, "--threshold", "0", "--model-original", str(pa), "--model-candidate", str(bad)]) == 2
    capsys.readouterr()


def test_cli_empty_split_and_bad_candidate(tmp_path, capsys):
    skills, data, cand, pa, pb = _write_fixtures(tmp_path, _trace(CAT, "original"), _trace(CAND, "candidate"))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main(["transfer", "--skills-dir", str(skills), "--dataset", str(empty), "--candidate", str(cand),
                 "--pin", "x", "--threshold", "0", "--model-original", str(pa), "--model-candidate", str(pb)]) == 2
    capsys.readouterr()
    ghost = tmp_path / "ghost.json"
    ghost.write_text(json.dumps({"ghost": "x"}), encoding="utf-8")
    assert main(["transfer", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(ghost),
                 "--pin", DS.digest(), "--threshold", "0", "--model-original", str(pa), "--model-candidate", str(pb)]) == 2
    capsys.readouterr()


def test_existing_compare_semantics_unchanged():
    # The shared attribution helper must not alter single-selector compare.
    held = DS.split("test")
    c = compare(held, CAT, CAND, LexicalSelector())
    assert c.changed_skills == ["notes"]
    assert isinstance(c.mcnemar_p, float)


def test_public_fixture_exposes_masked_model_regression():
    # The committed synthetic example: lexical accuracy rises while the scripted
    # model regresses on a request the lexical proxy newly wins.
    root = Path(__file__).resolve().parents[2] / "examples" / "routing-transfer"
    catalog = SkillCatalog.from_skills_dir(root / "skills")
    candidate = catalog.with_descriptions(json.loads((root / "candidate.json").read_text(encoding="utf-8")))
    ds = RoutingDataset.load(root / "requests.jsonl")
    assert check_integrity(ds, catalog).ok
    a = list(read_rows((root / "model_original.jsonl").read_text(encoding="utf-8").splitlines()))
    b = list(read_rows((root / "model_candidate.jsonl").read_text(encoding="utf-8").splitlines()))
    rep = audit_transfer(ds, catalog, candidate, LexicalSelector(threshold=0.0), a, b, pinned_digest=ds.digest())
    d = rep.as_dict()
    assert rep.confirmatory and d["complete_n"] == 5
    assert d["lexical"]["baseline"]["accuracy"] == 0.4 and d["lexical"]["candidate"]["accuracy"] == 0.8
    assert d["lexical"]["wins"] == ["n1", "n2"] and d["lexical"]["losses"] == []
    assert d["model"]["baseline"]["accuracy"] == 1.0 and d["model"]["candidate"]["accuracy"] == 0.8
    assert d["model"]["losses"] == ["n1"]
    assert d["categories"]["lexical_gain_model_loss"] == ["n1"]
    assert d["category_counts"]["lexical_only_improved"] == 1