"""Offline pooled per-arm instability diagnostic over repeated lesson-probe reports (report only)."""

import copy
import json
import random

import pytest

from evolution.skills import lesson_probes as lp
from evolution.skills.lesson_probes import IncompatibleEvidence, pool_repeats, run_probes
from tests.skills.lesson_probe_fixtures import LESSONS, baseline_body, probe_dicts, variant, write_sidecar

IDS = [lid for lid, *_ in LESSONS]
BASE = baseline_body()
PROBES = [lp._parse_probe(d, f"fixture:{d['lesson_id']}") for d in probe_dicts()]


def _run(candidate, responder, samples=2, probes=PROBES, **kw):
    return run_probes(BASE, candidate, probes, responder, samples=samples, responder_id="fixture:v1",
                      max_model_calls=len(probes) * 3 * samples, **kw).to_dict()


def _flaky(seed, q=0.1):
    """e85/e86 responder model: k ~ U{1,2,3}, empty reply with probability q."""
    rng = random.Random(seed)

    def respond(text, prompt):
        k = rng.choice((1, 2, 3))
        return "" if rng.random() < q else lp.extractive_responder(text, prompt, k=k)
    return respond


def test_deterministic_repeats_flag_nothing_and_keep_verdicts():
    cand = variant(reword=IDS[:4], vocab=IDS[4:6])
    reports = [_run(cand, lp.extractive_responder) for _ in range(3)]
    before = copy.deepcopy(reports)
    pooled = pool_repeats(reports)
    assert reports == before  # inputs untouched
    assert pooled["report_only"] and pooled["repeats"] == 3
    assert pooled["unstable"] == pooled["status_changed"] == []
    assert pooled["verdicts"] == [r["verdict"] for r in reports] == ["regression"] * 3
    for p in pooled["probes"]:
        assert all(a["state"] in {"pass", "fail"} and a["repeats_sampled"] == 3 for a in p["arms"].values())


def test_identical_shortcut_and_skipped_arms_are_not_instability():
    broken = dict(probe_dicts()[0], lesson_id="broken", must_include=["no such phrase anywhere"])
    probes = PROBES[:2] + [lp._parse_probe(broken, "fixture:broken")]
    pooled = pool_repeats([_run(BASE, lp.extractive_responder, probes=probes) for _ in range(2)])
    by = {p["lesson_id"]: p["arms"] for p in pooled["probes"]}
    assert by[IDS[0]]["candidate"]["state"] == "identical_shortcut"
    assert by[IDS[0]]["candidate"]["drawn"] == 0
    assert by["broken"]["baseline"]["state"] == "fail"
    assert by["broken"]["lesion"]["state"] == by["broken"]["candidate"]["state"] == "skipped"
    assert pooled["unstable"] == []


def test_cross_repeat_flip_is_mixed_even_when_no_single_run_is():
    """Lesion constant within each run, different across runs: dead then discriminating."""
    lesion = PROBES[0].lesion(BASE)

    def scripted(lesion_passes):
        def respond(text, prompt):
            if text == lesion and lesion_passes:
                return LESSONS[0][3]  # contains the required phrase
            return lp.extractive_responder(text, prompt)
        return respond

    cand = variant(reword=IDS)
    pooled = pool_repeats([_run(cand, scripted(True), probes=PROBES[:1]),
                           _run(cand, scripted(False), probes=PROBES[:1])])
    p = pooled["probes"][0]
    assert p["statuses"] == ["dead", "discriminating"] and p["status_changed"]
    assert p["unstable_arms"] == ["lesion"]
    assert p["arms"]["lesion"] == {"state": "mixed", "repeats_sampled": 2, "passed": 2, "drawn": 4,
                                   "mixed_within_a_repeat": False}
    # Candidate was reached once (only when discriminating): pooled over what was drawn.
    assert p["arms"]["candidate"]["repeats_sampled"] == 1


def test_mixed_raw_samples_with_unchanged_label_are_reported():
    flip = iter([True, False] * 50)

    def respond(text, prompt):  # baseline alternates within every run -> unstable both times
        return lp.extractive_responder(text, prompt) if next(flip) else ""

    pooled = pool_repeats([_run(BASE, respond, probes=PROBES[:1]) for _ in range(2)])
    p = pooled["probes"][0]
    assert p["statuses"] == ["unstable"] and not p["status_changed"]
    assert p["unstable_arms"] == ["baseline"] and p["arms"]["baseline"]["mixed_within_a_repeat"]
    assert p["arms"]["lesion"]["state"] == "skipped"


@pytest.mark.parametrize("cand_name", ["identical", "reword_keep", "vocab_lost"])
def test_public_fixture_pooled_detects_at_least_status_changes(cand_name):
    """Pathwise e86 property on the real fixture: label changes imply mixed pooled samples."""
    cand = {"identical": BASE, "reword_keep": variant(reword=IDS), "vocab_lost": variant(vocab=IDS)}[cand_name]
    only_pooled = status_only = 0
    for g in range(20):
        reports = [_run(cand, _flaky(9000 + 2 * g + r)) for r in range(2)]
        pooled = pool_repeats(reports)
        for j, p in enumerate(pooled["probes"]):
            # e86's label: status, refined by kept/regressed/inconclusive on discriminating probes.
            labels = {(r["outcomes"][j]["status"], r["outcomes"][j]["candidate_passed"]) for r in reports}
            labels_differ = len(labels) > 1
            assert p["status_changed"] <= labels_differ
            if labels_differ and not p["unstable_arms"]:
                status_only += 1
            only_pooled += bool(p["unstable_arms"]) and not labels_differ
    assert status_only == 0
    assert only_pooled > 0


def _pair():
    return [_run(variant(reword=IDS), lp.extractive_responder) for _ in range(2)]


@pytest.mark.parametrize("label", [None, "", "  ", 1])
def test_unbound_responder_is_not_repeat_evidence(label):
    reports = _pair()
    for report in reports:
        if label is None:
            report["identity"].pop("responder", None)
        else:
            report["identity"]["responder"] = label
    with pytest.raises(IncompatibleEvidence, match="responder"):
        pool_repeats(reports)


def test_diagnostic_arm_is_a_separate_sample_stream():
    candidate = variant(reword=IDS[:1])
    rows = [_run(candidate, lp.extractive_responder, diagnose_dead=True) for _ in range(2)]
    assert pool_repeats(rows)["identity"]["diagnose_dead"] is True
    rows[1]["identity"]["diagnose_dead"] = False
    with pytest.raises(IncompatibleEvidence, match="diagnose_dead"):
        pool_repeats(rows)


@pytest.mark.parametrize("change", ["shortcut", "skipped", "diagnostic", "renamed", "required", "verdict"])
def test_pool_rejects_contradictions_even_when_repeated(change):
    def respond(text, prompt):
        return lp.extractive_responder(BASE, prompt) if change == "diagnostic" and text != "other" else ""

    if change == "diagnostic":
        r = _run("other", respond, probes=PROBES[:1], diagnose_dead=True)
        assert r["outcomes"][0]["lost_behavior"]
    elif change == "skipped":
        r = _run(BASE, respond)
    else:
        r = _run(BASE, lp.extractive_responder)
    pool_repeats([r, r])
    row = r["outcomes"][0]
    if change == "renamed":
        row["lesson_id"] += "-changed"
    elif change == "required":
        row["required"] = not row["required"]
    elif change == "verdict":
        r["verdict"] = "regression"
    else:
        row["candidate_passed"] = not row["candidate_passed"]
    with pytest.raises(IncompatibleEvidence):
        pool_repeats([r, r])


def test_escaped_surrogate_in_scenario_does_not_break_identity():
    p = lp._parse_probe(dict(probe_dicts()[0], scenario="alpha\ud800"), "fixture")
    assert _run(BASE, lp.extractive_responder, probes=[p])["identity"]["probes_sha256"]


def _mut_legacy(r):
    r.pop("identity")


def _mut_candidate(r):
    r["identity"]["candidate_sha256"] = "0" * 64


def _mut_samples(r):
    r["identity"]["samples"] = 3


def _mut_responder(r):
    r["identity"]["responder"] = "model:other"


def _mut_order(r):
    r["outcomes"].reverse()


def _mut_flip(r):
    r["outcomes"][0]["samples"]["lesion"][1] = True  # mixed lesion but status still discriminating


def _mut_length(r):
    r["outcomes"][0]["samples"]["baseline"].append(True)


def _mut_int(r):
    r["outcomes"][0]["samples"]["baseline"][0] = 1


def _mut_candidate_passed(r):
    r["outcomes"][0]["candidate_passed"] = None


def _mut_error(r):
    r["error"] = "bad sidecar"


@pytest.mark.parametrize("mutate, match", [
    (_mut_legacy, "identity"), (_mut_candidate, "candidate_sha256"), (_mut_samples, "samples"),
    (_mut_responder, "responder"), (_mut_order, "roster or order"), (_mut_flip, "inconsistent"),
    (_mut_length, "booleans"), (_mut_int, "booleans"), (_mut_candidate_passed, "candidate_passed"),
    (_mut_error, "invalid sidecar"),
])
def test_incompatible_evidence_is_refused(mutate, match):
    reports = _pair()
    mutate(reports[1])
    with pytest.raises(IncompatibleEvidence, match=match):
        pool_repeats(reports)


def test_injected_candidate_samples_on_identical_run_are_refused():
    reports = [_run(BASE, lp.extractive_responder) for _ in range(2)]
    reports[1]["outcomes"][0]["samples"]["candidate"] = [True, True]
    with pytest.raises(IncompatibleEvidence, match="inconsistent"):
        pool_repeats(reports)
    with pytest.raises(IncompatibleEvidence):
        pool_repeats([])


def test_cli_pool_accepts_matching_and_refuses_mismatched_reports(tmp_path, capsys):
    base, good = tmp_path / "base.md", tmp_path / "good.md"
    base.write_text(BASE, encoding="utf-8")
    good.write_text(variant(reword=IDS), encoding="utf-8")
    write_sidecar(tmp_path / lp.SIDECAR_NAME, probe_dicts())
    paths = []
    for i, cand in enumerate((good, good, base)):
        paths.append(tmp_path / f"r{i}.json")
        lp.main(["--baseline", str(base), "--candidate", str(cand), "--report", str(paths[-1])])
    assert json.loads(paths[0].read_text())["identity"]["responder"] == "extractive"
    out = tmp_path / "pooled.json"
    assert lp.main(["pool", str(paths[0]), str(paths[1]), "--report", str(out)]) == 0
    assert "unstable: none" in capsys.readouterr().out
    assert json.loads(out.read_text())["repeats"] == 2
    assert lp.main(["pool", str(paths[0]), str(paths[2])]) == 2
    assert "REFUSED" in capsys.readouterr().out
