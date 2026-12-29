"""Tests for evolution.verification against real arXiv metadata (saved offline)."""

import hashlib
import json
from pathlib import Path

import pytest

from evolution.verification import harness
from evolution.verification.arxiv import (
    Paper, VerificationError, grade, load_papers, parse_atom, split_by_paper, tasks_for,
)
from evolution.verification.cli import main

ATOM = Path(__file__).parent / "data" / "arxiv_23.xml"
CONTROL = b"# arxiv\nAnswer from memory.\n"
CANDIDATE = b"# arxiv\nQuery export.arxiv.org and quote metadata verbatim.\n"


@pytest.fixture(scope="module")
def papers():
    return load_papers(ATOM)


def _task(papers, pid, kind):
    return next(t for t in tasks_for(papers) if t["paper"] == pid and t["kind"] == kind)


def test_author_names_preserve_scripts_and_cross_paper_hedges(papers):
    from dataclasses import replace
    from evolution.verification.arxiv import validate_papers

    group = validate_papers([replace(p, first_author=name) for p, name in zip(
        papers, ('王 小明', '王 小华', 'Kaiming He', 'José García', '王 Smith'))])

    def author(i):
        return _task(group, group[i].arxiv_id, 'first-author')

    for i, paper in enumerate(group):
        assert grade(author(i), paper.first_author, group)[0] == 1
    assert grade(author(0), '王 小华', group)[0] == 0
    assert grade(author(2), 'Kaiming He or 王 小明', group)[0] == 0
    assert grade(author(3), 'Jose Garcia', group)[0] == 1
    assert grade(author(4), 'Smith', group)[0] == 0
    with pytest.raises(VerificationError):
        validate_papers([replace(group[0], first_author='--- He'), *group[1:]])


def test_real_atom_facts(papers):
    by_id = {p.arxiv_id: p for p in papers}
    assert len(papers) == 23
    assert by_id["1706.03762"].title == "Attention Is All You Need"
    assert by_id["1512.03385"].first_author == "Kaiming He"
    assert by_id["2507.19457"].year == 2025


def test_fact_titles_are_distinct_under_the_grader(papers):
    from dataclasses import replace
    from evolution.verification.arxiv import validate_papers

    paper, other, third = papers[:3]
    task = _task(papers, paper.arxiv_id, "title")
    alias = paper.title.replace(" ", "")
    assert grade(task, alias, papers)[0] == 1
    for title in (alias, "---", "資料"):
        with pytest.raises(VerificationError):
            validate_papers([paper, replace(other, title=title), third])
    for item in tasks_for(papers):
        if item["kind"] == "title":
            assert grade(item, item["answer"], papers)[0] == 1


def test_atom_rejects_dtd_and_bad_year():
    with pytest.raises(VerificationError):
        parse_atom(b'<!DOCTYPE f [<!ENTITY x "y">]><feed/>')
    bad = ATOM.read_bytes().replace(b"<published>2017-06-12", b"<published>2019-06-12")
    with pytest.raises(VerificationError, match="YYMM"):
        parse_atom(bad)


def test_split_is_paper_disjoint_and_deterministic(papers):
    a = split_by_paper(papers, seed=3)
    assert a == split_by_paper(papers, seed=3)
    ids = [p.arxiv_id for group in a.values() for p in group]
    assert len(ids) == len(set(ids)) == len(papers)


@pytest.mark.parametrize("pid,kind,text,score", [
    ("1706.03762", "arxiv-id", "It is arXiv:1706.03762v7.", 1.0),
    ("1706.03762", "arxiv-id", "Maybe 1706.03762 or 1706.03763.", 0.0),
    ("1706.03762", "arxiv-id", "1706.03799", 0.0),
    ("1706.03762", "arxiv-id", "The ID is 1706.03762.", 1.0),
    ("1706.03762", "arxiv-id", "See 1706.03762.5 for details.", 0.0),
    ("2005.14165", "year", "2005.14165 was submitted in 2020.", 1.0),
    ("2005.14165", "year", "Paper 2005.14165.", 0.0),
    ("1810.04805", "title", "BERT: Pretraining of Deep Bidirectional Transformers for Language Understanding", 1.0),
    ("1512.03385", "first-author", "he wrote it", 0.0),        # #150 matched surname "He"
    ("1512.03385", "first-author", "Kaiming He", 1.0),
    ("1406.2661", "first-author", "I. J. Goodfellow", 1.0),
    ("1406.2661", "first-author", "Ian Goodfellow or Tomas Mikolov", 0.0),
    ("1706.03762", "title", "Attention Is All You Need; also Generative Adversarial Networks", 0.0),
    ("1706.03762", "arxiv-id", "   ", 0.0),
])
def test_grades(papers, pid, kind, text, score):
    assert grade(_task(papers, pid, kind), text, papers)[0] == score


def _arm(papers, sealed, blob, wrong):
    by_id = {p.arxiv_id: p for p in papers}
    out = {}
    for t in sealed["tasks"]:
        out[t["id"]] = "I am not sure." if t["paper"] in wrong else t["answer"]
        assert by_id[t["paper"]]
    return {"artifact_sha256": hashlib.sha256(blob).hexdigest(), "responses": out}


@pytest.fixture()
def run(papers):
    manifest, sealed = harness.seal(papers, seed=11, hidden_fraction=0.5)
    hidden = sorted({t["paper"] for t in sealed["tasks"]})
    return dict(manifest=manifest, sealed=sealed, frozen=harness.freeze(manifest, CONTROL, CANDIDATE),
                control=_arm(papers, sealed, CONTROL, set(hidden)),
                candidate=_arm(papers, sealed, CANDIDATE, set()))


def _eval(r, **kw):
    return harness.evaluate(r["manifest"], r["sealed"], r["frozen"], CONTROL, CANDIDATE,
                            r["control"], r["candidate"], **kw)


def test_author_preparation_is_shared_only_inside_one_evaluation(run, monkeypatch):
    from collections import Counter
    from evolution.verification import arxiv

    calls = Counter()
    original = arxiv._name_forms

    def counted(name):
        calls[name] += 1
        return original(name)

    monkeypatch.setattr(arxiv, '_name_forms', counted)
    first = _eval(run)
    assert calls and max(calls.values()) == 1
    before = calls.copy()
    assert _eval(run) == first
    assert calls == before + before


def test_sealed_task_guard_catches_a_loss_hidden_by_paper_gains(papers):
    for strict in (False, True):
        manifest, sealed = harness.seal(papers, seed=11, hidden_fraction=0.5,
                                        preserve_primary=strict)
        control = _arm(papers, sealed, CONTROL, {t["paper"] for t in sealed["tasks"]})
        candidate = _arm(papers, sealed, CANDIDATE, set())
        for kind in ("year", "title"):
            task = next(t for t in sealed["tasks"] if t["kind"] == kind)
            control["responses"][task["id"]] = task["answer"]
            candidate["responses"][task["id"]] = "I am not sure."
        args = (manifest, sealed, harness.freeze(manifest, CONTROL, CANDIDATE),
                CONTROL, CANDIDATE, control, candidate)
        v = harness.evaluate(*args)
        assert v["regressed_papers"] == 0 and v["regressed_primary_tasks"] == 1
        assert v["decision"] == ("reject" if strict else "accept")
        assert harness.replay(v, *args) == v
        if strict:
            manifest["preserve_primary"] = False
            with pytest.raises(VerificationError, match="different manifest"):
                harness.evaluate(*args)


@pytest.mark.parametrize("count, wins, decision", [
    (39, 6, "accept"), (40, 6, "accept"), (41, 6, "reject"),
    (20, 4, "reject"), (20, 5, "accept"),  # Only five wins clear the significance gate.
])
@pytest.mark.parametrize("other_answers_correct", [False, True])
def test_primary_gain_boundaries(count, wins, decision, other_answers_correct):
    # Six improved answers among 120 primary tasks meet the inclusive 5% gate.
    papers = [Paper(f"2301.{i:05d}", f"Offline fixture number {i:03d} end", f"Test Author{i:03d}", 2023)
              for i in range(1, 2 * count + 1)]
    manifest, sealed = harness.seal(papers, seed=11, hidden_fraction=0.5)
    hidden = sorted({t["paper"] for t in sealed["tasks"]})
    assert len(hidden) == count
    wrong = set() if other_answers_correct else set(hidden)
    control = _arm(papers, sealed, CONTROL, wrong)
    candidate = _arm(papers, sealed, CANDIDATE, wrong)
    for task in sealed["tasks"]:
        if task["paper"] in hidden[:wins] and task["kind"] == "title":
            control["responses"][task["id"]] = "I am not sure."
            candidate["responses"][task["id"]] = task["answer"]
    verdict = harness.evaluate(manifest, sealed, harness.freeze(manifest, CONTROL, CANDIDATE),
                               CONTROL, CANDIDATE, control, candidate)
    assert verdict["p_value"] == 2 ** -wins
    assert verdict["decision"] == decision
    assert verdict["delta"] == wins / (3 * count)


def test_primary_means_round_once_at_half_even_boundary():
    # On Python 3.11, adding 21 rounded thirds puts the mean just below 7/128.
    papers = [Paper(f"2301.{i:05d}", f"Offline fixture number {i:03d} end", f"Test Author{i:03d}", 2023)
              for i in range(1, 257)]
    manifest, sealed = harness.seal(papers, seed=11, hidden_fraction=0.5)
    hidden = sorted({t["paper"] for t in sealed["tasks"]})
    control, candidate = (_arm(papers, sealed, blob, set(hidden)) for blob in (CONTROL, CANDIDATE))
    for task in sealed["tasks"]:
        if task["kind"] == "title" and task["paper"] in hidden[:21]:
            for arm in (control, candidate):
                arm["responses"][task["id"]] = task["answer"]
    verdict = harness.evaluate(manifest, sealed, harness.freeze(manifest, CONTROL, CANDIDATE),
                               CONTROL, CANDIDATE, control, candidate)
    assert verdict["control_mean"] == verdict["candidate_mean"] == 0.054688


def test_accepts_real_gain_and_replays(run):
    v = _eval(run)
    assert v["decision"] == "accept" and v["p_value"] < 0.05 and v["regressed_papers"] == 0
    assert harness.replay(v, run["manifest"], run["sealed"], run["frozen"], CONTROL, CANDIDATE,
                          run["control"], run["candidate"]) == v
    assert all(t["answer"] not in json.dumps(run["manifest"]) for t in run["sealed"]["tasks"]
               if t["kind"] == "arxiv-id")


def test_invalid_evidence_or_policy(run):
    with pytest.raises(VerificationError):
        _eval(run, alpha=float("nan"))
    with pytest.raises(VerificationError):
        harness.freeze(run["manifest"], CONTROL, CONTROL)
    out = run["control"]["responses"]
    out[next(iter(out))] = "  "
    with pytest.raises(VerificationError):
        _eval(run)


def test_identical_arms_rejected(run):
    run["control"] = dict(run["candidate"], artifact_sha256=run["control"]["artifact_sha256"])
    v = _eval(run)
    assert v["decision"] == "reject" and v["delta"] == 0


def test_underpowered_rejected(papers):
    manifest, sealed = harness.seal(papers[:6], seed=1, hidden_fraction=0.34)
    frozen = harness.freeze(manifest, CONTROL, CANDIDATE)
    v = harness.evaluate(manifest, sealed, frozen, CONTROL, CANDIDATE,
                         _arm(papers, sealed, CONTROL, {t["paper"] for t in sealed["tasks"]}),
                         _arm(papers, sealed, CANDIDATE, set()))
    assert v["decision"] == "reject" and any("underpowered" in r for r in v["reasons"])


def _resign(r):
    r["sealed"]["manifest_sha256"] = harness.sha256(harness.canonical(r["manifest"]))
    r["frozen"] = harness.freeze(r["manifest"], CONTROL, CANDIDATE)


@pytest.mark.parametrize("corrupt,match", [
    (lambda r: r["sealed"]["tasks"][0].update(answer="x"), "commitment"),
    (lambda r: r["sealed"].update(salt="00" * 32), "commitment"),
    (lambda r: (r["manifest"]["train"].append(r["sealed"]["tasks"][0]), _resign(r)), "match the sealed|leakage"),
    (lambda r: (r["manifest"]["train"][0].update(question=r["manifest"]["train"][0]["question"] + " "
                + r["sealed"]["tasks"][0]["paper"]), _resign(r)), "sealed fact list|leaked"),
    (lambda r: r["sealed"]["papers"][0].update(title="Other"), "sealed fact list"),
    (lambda r: r["frozen"].update(candidate_sha256="0" * 64), "freeze"),
    (lambda r: r["candidate"]["responses"].popitem(), "cover exactly"),
    (lambda r: r["candidate"]["responses"].update(extra="1"), "cover exactly"),
    (lambda r: r["candidate"].update(artifact_sha256=r["control"]["artifact_sha256"]), "frozen candidate"),
    (lambda r: r["manifest"].update(grader_sha256="0" * 64), "grader|different manifest"),
])
def test_corruption_fails_closed(run, corrupt, match):
    corrupt(run)
    with pytest.raises(VerificationError, match=match):
        _eval(run)


def test_compact_dump(papers):
    dump = "".join(p.title.replace(" ", "") for p in papers)
    task = _task(papers, "1706.03762", "title")
    assert grade(task, dump, papers)[0] == 0
    with pytest.raises(VerificationError, match="leaked"):
        harness._scan_leaks(dump, papers, "candidate")


def test_hidden_answers_in_candidate_artifact_rejected(run):
    blob = "\n".join(t["answer"] for t in run["sealed"]["tasks"]).encode()
    run["frozen"] = harness.freeze(run["manifest"], CONTROL, blob)
    run["candidate"]["artifact_sha256"] = hashlib.sha256(blob).hexdigest()
    with pytest.raises(VerificationError, match="leaked into candidate"):
        harness.evaluate(run["manifest"], run["sealed"], run["frozen"], CONTROL, blob,
                         run["control"], run["candidate"])


def test_replay_detects_tampering(run):
    v = _eval(run)
    args = (run["manifest"], run["sealed"], run["frozen"], CONTROL, CANDIDATE, run["control"])
    with pytest.raises(VerificationError, match="edited"):
        harness.replay(dict(v, decision="reject"), *args, run["candidate"])
    altered = json.loads(json.dumps(run["candidate"]))
    altered["responses"][next(iter(altered["responses"]))] = "nope"
    with pytest.raises(VerificationError, match="disagrees"):
        harness.replay(v, *args, altered)


def test_cli_end_to_end(tmp_path, capsys):
    pub, vault, arms = tmp_path / "pub", tmp_path / "vault", tmp_path / "arms"
    facts = tmp_path / "facts.json"
    assert main(["facts", str(ATOM), "--out", str(facts)]) == 0
    seal = ["seal", str(facts), "--manifest", str(pub / "m.json"), "--sealed", str(vault / "h.json"),
            "--seed", "11", "--hidden-fraction", "0.5"]
    assert main(seal) == 0
    assert main(seal) == 2                                   # never overwrite a sealed set
    assert main(["seal", str(facts), "--manifest", str(pub / "a.json"),
                 "--sealed", str(pub / "b.json"), "--seed", "1"]) == 2   # sealed beside manifest
    arms.mkdir()
    (arms / "c.md").write_bytes(CONTROL)
    (arms / "k.md").write_bytes(CANDIDATE)
    assert main(["freeze", "--manifest", str(pub / "m.json"), "--control", str(arms / "c.md"),
                 "--candidate", str(arms / "k.md"), "--out", str(tmp_path / "f.json")]) == 0
    assert main(["questions", "--manifest", str(pub / "m.json"), "--sealed", str(vault / "h.json"),
                 "--freeze", str(tmp_path / "f.json"), "--control", str(arms / "c.md"),
                 "--candidate", str(arms / "k.md"), "--out", str(pub / "q.json")]) == 0
    assert "answer" not in (pub / "q.json").read_text()
    papers = load_papers(facts)
    sealed = json.loads((vault / "h.json").read_text())
    (arms / "cr.json").write_text(json.dumps(_arm(papers, sealed, CONTROL, {t["paper"] for t in sealed["tasks"]})))
    (arms / "kr.json").write_text(json.dumps(_arm(papers, sealed, CANDIDATE, set())))
    common = ["--manifest", str(pub / "m.json"), "--sealed", str(vault / "h.json"),
              "--freeze", str(tmp_path / "f.json"), "--control", str(arms / "c.md"),
              "--candidate", str(arms / "k.md"), "--control-responses", str(arms / "cr.json"),
              "--candidate-responses", str(arms / "kr.json")]
    assert main(["evaluate", *common, "--out", str(tmp_path / "v.json")]) == 0
    assert main(["replay", *common, "--verdict", str(tmp_path / "v.json")]) == 0

    # A second answer for the same ID must not disappear before hashing.
    responses = arms / "kr.json"
    original = responses.read_text()
    key = json.dumps(sealed["tasks"][0]["id"])
    responses.write_text(original.replace(key + ":", f'{key}: "wrong", {key}:', 1))
    invalid = tmp_path / "invalid.json"
    assert main(["evaluate", *common, "--out", str(invalid)]) == 2
    assert not invalid.exists()
    assert main(["replay", *common, "--verdict", str(tmp_path / "v.json")]) == 2
    responses.write_text(original)

    (arms / "k.md").write_bytes(CANDIDATE + b"edit")
    assert main(["replay", *common, "--verdict", str(tmp_path / "v.json")]) == 2
    swapped = [x.replace("kr.json", "TMP").replace("cr.json", "kr.json").replace("TMP", "cr.json") for x in common]
    (arms / "k.md").write_bytes(CANDIDATE)
    assert main(["evaluate", *swapped, "--out", str(tmp_path / "v2.json")]) == 2   # response/artifact mismatch

def test_decoding_year_from_identifier_cannot_win(run):
    for task in run['sealed']['tasks']:
        run['candidate']['responses'][task['id']] = (
            '20' + task['paper'][:2] if task['kind'] == 'year' else 'unknown')
    verdict = _eval(run)
    assert verdict['decision'] == 'reject'
    assert verdict['candidate_mean'] == 0
    assert verdict['by_kind']['year']['candidate'] == 1
    assert verdict['primary_tasks'] == 3 * verdict['hidden_papers']


def test_one_regressed_paper_rejects_an_otherwise_significant_gain(papers, run):
    hidden = sorted({t["paper"] for t in run["sealed"]["tasks"]})
    run["control"] = _arm(papers, run["sealed"], CONTROL, set(hidden[1:]))
    run["candidate"] = _arm(papers, run["sealed"], CANDIDATE, {hidden[0]})
    v = _eval(run)
    assert v["p_value"] < 0.05 and v["delta"] >= 0.05 and v["regressed_papers"] == 1
    assert v["decision"] == "reject"


def _leak_into_control(r):
    blob = "\n".join(t["answer"] for t in r["sealed"]["tasks"]).encode()
    r["control_blob"] = blob
    r["frozen"] = harness.freeze(r["manifest"], blob, CANDIDATE)
    r["control"]["artifact_sha256"] = hashlib.sha256(blob).hexdigest()


def _long_response(r):
    out = r["candidate"]["responses"]
    out[next(iter(out))] = "x" * (harness.MAX_RESPONSE_CHARS + 1)


@pytest.mark.parametrize("corrupt,match", [
    (lambda r: r["frozen"].update(control_sha256="0" * 64), "control_sha256"),
    (_leak_into_control, "leaked into control"),
    (_long_response, "too long"),
    (lambda r: (r["manifest"].update(grader_sha256="0" * 64), _resign(r)), "grader changed"),
])
def test_unchecked_integrity_paths_fail_closed(run, corrupt, match):
    corrupt(run)
    with pytest.raises(VerificationError, match=match):
        harness.evaluate(run["manifest"], run["sealed"], run["frozen"], run.get("control_blob", CONTROL),
                         CANDIDATE, run["control"], run["candidate"])


def test_response_at_length_cap_is_scored(run):
    out = run["candidate"]["responses"]
    task = next(t for t in run["sealed"]["tasks"] if t["kind"] == "title")
    out[task["id"]] = "x" * harness.MAX_RESPONSE_CHARS
    verdict = _eval(run)
    assert any(row["task"] == task["id"] for row in verdict["candidate_feedback"])


def test_visible_titles_cannot_reveal_a_hidden_title_with_accents(papers):
    from dataclasses import replace

    split = split_by_paper(papers[:3], seed=11)
    hidden = replace(split["hidden"][0], title="Café Robotics")
    visible = replace(split["train"][0], title="A reply to Café Robotics")
    with pytest.raises(VerificationError, match="leaked into manifest"):
        harness.seal([hidden, visible, *split["val"]], seed=11)


def test_reopening_checks_the_decoded_public_manifest(run):
    title = next(t["answer"] for t in run["sealed"]["tasks"] if t["kind"] == "title")
    # Visible metadata spells the hidden title with a diacritic ignored by the grader.
    run["manifest"]["notes"] = title[0] + "\u0301" + title[1:]
    _resign(run)
    with pytest.raises(VerificationError, match="leaked into manifest"):
        harness.hidden_questions(run["manifest"], run["sealed"])
