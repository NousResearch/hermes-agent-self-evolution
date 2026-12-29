"""Tests for dataset splitting and synthetic test-case parsing."""

from evolution.core.dataset_builder import EvalExample, _extract_json_array, split_examples


def _ex(i, group=""):
    return EvalExample(task_input=f"task {i}", expected_behavior="b", source="hermes", group=group)


def test_groups_never_straddle_splits_and_holdout_is_nonempty():
    examples = [_ex(i, group=f"s{i % 4}") for i in range(12)]  # 4 sessions x 3 turns
    ds = split_examples(examples)
    where = {}
    for name in ("train", "val", "holdout"):
        for ex in getattr(ds, name):
            where.setdefault(ex.group, set()).add(name)
    assert all(len(splits) == 1 for splits in where.values())
    assert ds.train and ds.val and ds.holdout
    assert split_examples(examples).holdout == ds.holdout  # deterministic


def test_ungrouped_split_hits_ratios():
    ds = split_examples([_ex(i) for i in range(20)])
    assert (len(ds.train), len(ds.val), len(ds.holdout)) == (10, 5, 5)


def test_extract_json_array_from_messy_output():
    text = 'Sure! Note {braces} here.\n```json\n{"test_cases": [{"task_input": "a", "expected_behavior": "b"}]}\n```'
    assert _extract_json_array(text) == [{"task_input": "a", "expected_behavior": "b"}]


# --- #205: parser precedence and singleton cases -----------------------------

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest


def test_mixed_source_component_with_late_explicit_group():
    examples = [EvalExample(task_input=text, expected_behavior="ok", source=source, group=g)
                for text, source, g in [("same prompt", "a", ""), ("same prompt", "b", "B"),
                                        ("other", "b", "B")]]
    linked = link_related(examples)
    assert len({ex.group for ex in linked}) == 1
    assert len(split_examples(linked).train) == 3

from evolution.core.dataset_builder import (
    EvalDataset,
    GoldenCaseError,
    GoldenDatasetLoader,
    audit_leakage,
    compare_sampling,
    dedupe_near_duplicates,
    diversity_report,
    leakage_errors,
    link_related,
    normalize_case,
    select_diverse,
)

REPO = Path(__file__).resolve().parents[2]
SUITES = {"research-bot": 30, "ops-bot": 27, "knowledge-bot": 30, "intel-bot": 27}


def test_named_case_key_beats_earlier_unrelated_list():
    text = '{"tags": ["a", "b"], "test_cases": [{"task_input": "x", "expected_behavior": "y"}]}'
    assert _extract_json_array(text) == [{"task_input": "x", "expected_behavior": "y"}]


def test_singleton_case_object_and_trailing_bracket_prose():
    assert _extract_json_array('{"task_input": "x", "expected_behavior": "y"}') == [
        {"task_input": "x", "expected_behavior": "y"}
    ]
    text = '```json\n[{"task_input": "x", "expected_behavior": "y"}]\n```\nCovered [easy] and [hard].'
    assert _extract_json_array(text) == [{"task_input": "x", "expected_behavior": "y"}]


def test_wrapper_without_cases_is_not_mistaken_for_cases():
    assert _extract_json_array('{"tags": ["a"]}') is None
    assert _extract_json_array("[Error] model refused") is None


# --- structured cases (#77-#80) ---------------------------------------------

def test_structured_case_keeps_every_rubric_field():
    ex = normalize_case({
        "id": "c1", "skill": "s", "input": {"scenario": "disk full", "question": "severity?"},
        "expected": {"severity": "high", "must_include": ["free space"], "must_avoid": ["rm -rf /"]},
        "judge": {"criteria": ["names severity"]},
    })
    assert json.loads(ex.task_input) == {"scenario": "disk full", "question": "severity?"}
    for needle in ("severity: high", "Must include:", "free space", "Must avoid:", "rm -rf /",
                   "Judge:", "Criteria:", "names severity"):
        assert needle in ex.expected_behavior
    assert (ex.case_id, ex.skill, ex.source) == ("c1", "s", "golden")


def test_category_falls_back_to_expected_category():
    ex = normalize_case({"id": "i", "input": "x", "expected": {"category": "edge"}, "judge": "ok"})
    assert ex.category == "edge"


@pytest.mark.parametrize("row,msg", [
    ({"expected": "x"}, "missing task_input"),
    ({"input": "x"}, "missing expected"),
    ({"input": "", "expected": "x"}, "missing task_input"),
    ({"input": "x", "expected": 5}, "expected must be"),
    ({"input": "x", "expected": "y", "difficulty": "extreme"}, "difficulty"),
    ({"input": "x", "expected": "y", "category": 3}, "category must be a string"),
    ({"input": "x", "expected": {"must_include": ["A"], "must_avoid": ["a"]}}, "contradict"),
    ([1, 2], "JSON object"),
])
def test_malformed_rows_raise_value_error_not_type_error(row, msg):
    with pytest.raises(GoldenCaseError, match=msg):
        normalize_case(row)


def test_loader_reports_line_numbers_duplicates_and_skill_mismatch(tmp_path):
    f = tmp_path / "golden.jsonl"
    f.write_text('{"id": "a1", "input": "x", "expected": "y"}\n\n{"id": "a1", "input": "z", "expected": "y"}\n')
    with pytest.raises(GoldenCaseError, match=r"golden.jsonl:3: duplicate id 'a1'"):
        GoldenDatasetLoader.load(tmp_path)
    f.write_text('{"id": "a1", "skill": "other", "input": "x", "expected": "y"}\n')
    with pytest.raises(GoldenCaseError, match="not 'mine'"):
        GoldenDatasetLoader.load(tmp_path, skill="mine")
    f.write_text("{not json\n")
    with pytest.raises(GoldenCaseError, match=":1: invalid JSON"):
        GoldenDatasetLoader.load(f)


@pytest.mark.parametrize("skill,count", sorted(SUITES.items()))
def test_packaged_suites_load_split_and_stay_disjoint(skill, count):
    path = REPO / "golden" / skill
    ds = GoldenDatasetLoader.load(path, skill=skill)
    assert len(ds.all_examples) == count
    assert ds.train and ds.val and ds.holdout
    assert all(ex.skill == skill and ex.case_id for ex in ds.all_examples)
    assert audit_leakage(ds) == []
    ids = [ex.case_id for ex in ds.all_examples]
    assert len(set(ids)) == len(ids)
    dspy_rows = ds.to_dspy_examples("holdout")
    assert all(r.task_input and r.expected_behavior for r in dspy_rows)


def test_packaged_suites_exclude_abuse_rows():
    blob = "".join((REPO / "golden" / s / "golden.jsonl").read_text() for s in SUITES).lower()
    for banned in ("capsolver", "2captcha", "parasite seo", "blackhatworld"):
        assert banned not in blob


def test_cross_referencing_cases_share_a_split():
    ds = GoldenDatasetLoader.load(REPO / "golden/knowledge-bot")
    where = {ex.case_id: s for s in ("train", "val", "holdout") for ex in getattr(ds, s)}
    reviews = [ex for ex in ds.all_examples if ex.case_id.startswith("KB-DR-")]
    linked = 0
    for ex in reviews:
        for ref in json.loads(ex.task_input).get("criteria_used", []):
            assert where[ref] == where[ex.case_id], (ex.case_id, ref)
            linked += 1
    assert linked == 9


# --- leakage: positive and negative controls ---------------------------------

def _g(text, **kw):
    return EvalExample(task_input=text, expected_behavior="b", source="golden", **kw)


def test_duplicates_and_id_mentions_are_linked_before_splitting():
    rows = [_g(f"distinct topic number {i} about item{i}") for i in range(12)]
    rows += [_g("Distinct topic NUMBER 3, about item3!"),  # same normalized text as row 3
             _g("review outcome for rule R-0007", case_id="R-0099"),
             _g("rule body", case_id="R-0007")]
    linked = link_related(rows)
    assert linked[3].group and linked[3].group == linked[12].group
    assert linked[13].group == linked[14].group
    assert not linked[0].group  # negative control: unrelated rows stay ungrouped
    for seed in range(20):
        from evolution.core.dataset_builder import split_examples
        assert leakage_errors(audit_leakage(split_examples(linked, seed=seed))) == []


def test_unlinked_split_would_leak_negative_control():
    """Without linking, a duplicate pair lands in different splits for some seed."""
    from evolution.core.dataset_builder import split_examples
    rows = [_g(f"case {i} alpha{i}") for i in range(10)] + [_g("case 0 alpha0")]
    assert any(leakage_errors(audit_leakage(split_examples(rows, seed=s))) for s in range(20))
    assert not any(leakage_errors(audit_leakage(split_examples(link_related(rows), seed=s))) for s in range(20))


@pytest.mark.parametrize("split", ["train", "val", "holdout"])
def test_offline_audit_rejects_repeated_votes_without_printing_tasks(tmp_path, capsys, split):
    from evolution.core.dataset_builder import _main

    rows = [EvalExample("Private result from Straße!", "exact:7"),
            EvalExample("PRIVATE result from STRASSE", "exact:0")]
    EvalDataset(**{split: rows}).save(tmp_path)
    assert _main(["audit", str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["repeated_tasks"] == [{"first_split": split, "split": split, "first": 1, "repeat": 2}]
    assert not report["ok"] and "private" not in str(report).lower()


def test_single_file_audit_distinguishes_punctuation_only_inputs(tmp_path, capsys):
    from evolution.core.dataset_builder import _main

    path = tmp_path / "golden.jsonl"
    rows = [EvalExample(text, "exact:0") for text in ("!", "?", "!")]
    path.write_text("".join(json.dumps(row.to_dict()) + "\n" for row in rows))
    assert _main(["audit", str(path)]) == 1
    assert len(json.loads(capsys.readouterr().out)["repeated_tasks"]) == 1


@pytest.mark.parametrize("suffix", ["", " extra"])
def test_audit_locates_leaks_without_echoing_task_text(tmp_path, capsys, suffix):
    from evolution.core.dataset_builder import _main

    text = "privatecanary " + " ".join(f"w{i}" for i in range(20))
    EvalDataset(train=[_g("unrelated"), _g(text)], holdout=[_g(text + suffix)]).save(tmp_path)
    assert _main(["audit", str(tmp_path)]) == (0 if suffix else 1)
    output = capsys.readouterr().out
    assert "privatecanary" not in output
    assert "train:2" in output and "holdout:1" in output
    assert ("near_duplicate" if suffix else "duplicate_input") in output


def test_presplit_leak_is_rejected_and_clean_presplit_loads(tmp_path):
    EvalDataset(train=[_g("same question")], val=[_g("other")], holdout=[_g("same  QUESTION")]).save(tmp_path)
    with pytest.raises(GoldenCaseError, match="duplicate_input"):
        GoldenDatasetLoader.load(tmp_path)
    assert len(GoldenDatasetLoader.load(tmp_path, strict=False).all_examples) == 3
    EvalDataset(train=[_g("one")], val=[_g("two")], holdout=[_g("three")]).save(tmp_path)
    assert len(GoldenDatasetLoader.load(tmp_path).all_examples) == 3


def test_presplit_references_are_not_independent_votes(tmp_path):
    rule = _g("original rule", case_id="R-0007")
    review = _g("review outcome for R-0007", case_id="R-0008")
    control = _g("ignore R-0007-extra and XR-0008")
    EvalDataset(train=[rule], val=[control], holdout=[review]).save(tmp_path)
    with pytest.raises(GoldenCaseError, match="case_reference"):
        GoldenDatasetLoader.load(tmp_path)
    EvalDataset(train=[control], val=[_g("other")], holdout=[rule, review]).save(tmp_path)
    loaded = GoldenDatasetLoader.load(tmp_path)
    assert loaded.holdout[0].group and loaded.holdout[0].group == loaded.holdout[1].group
    assert not loaded.train[0].group


def test_prefix_join_matches_exhaustive_sets():
    from evolution.core.dataset_builder import _near_pairs, _similarity

    sets = [frozenset(str(i) for i in range(7) if mask & (1 << i)) for mask in range(128)]
    sets += sets[:10]
    for threshold in (0, 1/3, 0.5, 0.8, 0.9, 1):
        expected = [(j, i, _similarity(a, b)) for i, a in enumerate(sets)
                    for j, b in enumerate(sets[:i]) if _similarity(a, b) >= threshold]
        assert list(_near_pairs(sets, threshold)) == expected


def test_near_duplicate_checks_do_not_disappear_after_3000_rows():
    base = " ".join(f"word{i}" for i in range(9))
    rows = [_g(base)] + [_ex(i) for i in range(2999)] + [_g(base + " more")]
    findings = audit_leakage(EvalDataset(train=rows[:-1], holdout=rows[-1:]))
    assert [f["similarity"] for f in findings] == [0.9]
    linked = link_related(rows)
    assert linked[0].group and linked[0].group == linked[-1].group


def test_near_duplicates_are_warnings_not_errors():
    a = " ".join(f"w{i}" for i in range(20))
    ds = EvalDataset(train=[_g(a)], holdout=[_g(a + " extra")])
    findings = audit_leakage(ds)
    assert [f["kind"] for f in findings] == ["near_duplicate"]
    assert leakage_errors(findings) == []


# --- #44: seeded diversity vs random baseline --------------------------------

def _collapsed_pool():
    """A pool dominated by one scenario family, like a collapsed generator."""
    rng = random.Random(7)
    pool = [EvalExample(task_input=f"summarize the quarterly report section {i} briefly",
                        expected_behavior="b", category="summary") for i in range(40)]
    for cat in ("debug", "plan", "refuse", "translate"):
        pool += [EvalExample(task_input=f"{cat} task {rng.random():.6f} {cat}{j} unique words {j}",
                             expected_behavior="b", category=cat) for j in range(3)]
    return pool


def test_select_diverse_beats_random_baseline_and_is_deterministic():
    pool = _collapsed_pool()
    result = compare_sampling(pool, k=10, trials=40)
    assert result["diverse"]["categories"] == 5
    assert result["diverse"]["categories"] > result["random"]["categories"]
    assert result["diverse"]["category_entropy"] > result["random"]["category_entropy"]
    assert result["diverse"]["mean_pairwise_distance"] > result["random"]["mean_pairwise_distance"]
    assert select_diverse(pool, 10, seed=3) == select_diverse(pool, 10, seed=3)
    state = random.getstate()
    select_diverse(pool, 10, seed=1)
    assert random.getstate() == state  # never touches the global RNG


def test_compare_sampling_reuses_pairs_only_within_one_comparison(monkeypatch):
    from evolution.core import dataset_builder as builder

    pool = [_ex(i) for i in range(12)]
    original = builder._similarity
    calls = 0

    def count(a, b):
        nonlocal calls
        calls += 1
        return original(a, b)

    monkeypatch.setattr(builder, "_similarity", count)
    first = compare_sampling(pool, k=12, trials=10)
    assert 0 < calls <= len(pool) * (len(pool) + 1) // 2
    pool[1].task_input = pool[0].task_input
    second = compare_sampling(pool, k=12, trials=10)
    for arm in ("diverse", "random"):
        assert first[arm]["near_duplicate_pairs"] == 0
        assert second[arm]["near_duplicate_pairs"] == 1


def test_select_diverse_edges():
    pool = _collapsed_pool()
    assert select_diverse(pool, 0) == [] and select_diverse([], 3) == []
    assert len(select_diverse(pool, 1000)) == len(pool)


def test_diversity_negative_control_single_category_gains_nothing():
    pool = [EvalExample(task_input=f"same words here {i}", expected_behavior="b") for i in range(20)]
    r = compare_sampling(pool, k=5, trials=10)
    assert r["diverse"]["categories"] == r["random"]["categories"] == 1


def test_dedupe_near_duplicates_keeps_first():
    base = " ".join(f"w{i}" for i in range(20))
    rows = [_g(base), _g(base + " w0"), _g("something else entirely")]
    assert dedupe_near_duplicates(rows) == [rows[0], rows[2]]
    assert diversity_report(rows)["near_duplicate_pairs"] == 1


def test_synthetic_groups_survive_deduplication_and_reload(tmp_path):
    from types import SimpleNamespace
    from evolution.core.config import EvolutionConfig
    from evolution.core.dataset_builder import GoldenDatasetLoader, SyntheticDatasetBuilder

    # A duplicate belongs to both families. Dropping it before linking loses the bridge.
    rows = [("alpha", "left"), ("beta", "left"), ("alpha", "right"), ("gamma", "right"),
            ("delta", " other "), ("epsilon", "other"), ("zeta", "")]
    cases = [{"task_input": t, "expected_behavior": "rubric", "group": g} for t, g in rows]
    builder = SyntheticDatasetBuilder(EvolutionConfig(), lm=object())
    builder.generator = lambda **kwargs: SimpleNamespace(test_cases=json.dumps(cases))
    data = builder.generate("fixture")
    data.save(tmp_path)
    for ds in (data, GoldenDatasetLoader.load(tmp_path)):
        assert len(ds.all_examples) == 6
        assert {e.group for e in ds.all_examples if e.task_input in ("delta", "epsilon")} == {"other"}
        assert sorted(sorted(e.task_input for e in part) for part in (ds.train, ds.val, ds.holdout)) == [
            ["alpha", "beta", "gamma"], ["delta", "epsilon"], ["zeta"]]


def test_synthetic_invalid_group_is_not_silently_ungrouped():
    from types import SimpleNamespace
    from evolution.core.config import EvolutionConfig
    from evolution.core.dataset_builder import SyntheticDatasetBuilder, SyntheticDatasetError

    builder = SyntheticDatasetBuilder(EvolutionConfig(), lm=object())
    cases = [{"task_input": "example", "expected_behavior": "rubric", "group": 0}]
    builder.generator = lambda **kwargs: SimpleNamespace(test_cases=json.dumps(cases))
    with pytest.raises(SyntheticDatasetError, match="group must be a string"):
        builder.generate("fixture")


def test_synthetic_generate_dedupes_and_parses_singleton(monkeypatch):
    import dspy
    from evolution.core.config import EvolutionConfig
    from evolution.core.dataset_builder import SyntheticDatasetBuilder

    base = " ".join(f"w{i}" for i in range(20))
    payload = json.dumps({"tags": ["x"], "test_cases": [
        {"task_input": base, "expected_behavior": "r", "difficulty": "HARD", "category": "a"},
        {"task_input": base + " w1", "expected_behavior": "r"},
        {"task_input": "other one", "expected_behavior": "r", "difficulty": 3},
        None,
        {"task_input": "third", "expected_behavior": "r"},
    ]})
    builder = SyntheticDatasetBuilder(EvolutionConfig())
    monkeypatch.setattr(dspy, "LM", lambda *a, **k: object())
    monkeypatch.setattr(builder, "generator", lambda **k: type("R", (), {"test_cases": payload})())
    ds = builder.generate("skill text", num_cases=5)
    exs = sorted(ds.all_examples, key=lambda e: e.task_input)
    assert [e.task_input for e in exs] == ["other one", "third", base]
    assert {e.task_input: e.difficulty for e in exs}[base] == "hard"
    assert {e.task_input: e.difficulty for e in exs}["other one"] == "medium"
    monkeypatch.setattr(builder, "generator", lambda **k: type("R", (), {"test_cases": "[Error] no"})())
    with pytest.raises(ValueError):
        builder.generate("skill text", num_cases=1)


# --- CLI -----------------------------------------------------------------------

def _cli(*args):
    return subprocess.run([sys.executable, "-m", "evolution.core.dataset_builder", *args],
                          cwd=REPO, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("command", ["audit", "compare-sampling"])
def test_offline_commands_without_site_packages(command):
    result = subprocess.run(
        [sys.executable, "-S", "-m", "evolution.core.dataset_builder", command, "golden/intel-bot"],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == json.loads(_cli(command, "golden/intel-bot").stdout)


def test_cli_audit_previous_exposure_is_directional_and_private(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    EvalDataset(train=[_g("private text", group="secret-family")],
                val=[_g("development", case_id="private-id")], holdout=[_g("retained")]).save(old)
    current = EvalDataset(train=[_g("other")], val=[_g("check")], holdout=[_g("retained")])
    current.save(new)
    assert _cli("audit", new, "--previous", old).returncode == 0
    current.holdout.extend([_g("PRIVATE text!"), _g("variant", group="secret-family"),
                            _g("reworded", case_id="private-id")])
    current.save(new)
    assert _cli("audit", new).returncode == 0
    result = _cli("audit", new, "--previous", old)
    assert result.returncode == 1 and not result.stderr
    assert "private" not in result.stdout.lower() and "secret-family" not in result.stdout
    report = json.loads(result.stdout)
    assert not report["ok"]
    assert report["previous_exposure"] == [
        {"holdout": 2, "previous": "train:1", "kind": "task"},
        {"holdout": 3, "previous": "train:1", "kind": "group"},
        {"holdout": 4, "previous": "val:1", "kind": "id"},
    ]


def test_cli_audit_previous_requires_evidence_not_row_positions(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    EvalDataset(train=[_g("past", group="linked:0:")]).save(old)
    EvalDataset(train=[_g("fresh")], holdout=[_g("independent", group="linked:0:")]).save(new)
    assert _cli("audit", new, "--previous", old).returncode == 0
    (old / "val.jsonl").unlink()
    for invalid in (old, old / "train.jsonl"):
        result = _cli("audit", new, "--previous", invalid)
        assert result.returncode == 1 and not json.loads(result.stdout)["ok"]
    EvalDataset().save(old)
    assert _cli("audit", new, "--previous", old).returncode == 1
    EvalDataset(train=[_g("past")]).save(old)
    EvalDataset(train=[_g("fresh")]).save(new)
    assert _cli("audit", new, "--previous", old).returncode == 1


@pytest.mark.parametrize("missing", ["train", "val", "holdout"])
def test_history_audit_never_substitutes_a_rebuilt_holdout(tmp_path, missing):
    old, new = tmp_path / "old", tmp_path / "new"
    EvalDataset(train=[_g("prior")]).save(old)
    EvalDataset(holdout=[_g("prior")]).save(new)
    golden = new / "golden.jsonl"
    golden.write_text("".join(json.dumps(_g(f"fresh{i}").to_dict()) + "\n" for i in range(12)))
    assert _cli("audit", new, "--previous", old).returncode == 1
    (new / f"{missing}.jsonl").unlink()
    result = _cli("audit", new, "--previous", old)
    assert result.returncode == 1 and not result.stderr
    assert f"{missing}.jsonl" in json.loads(result.stdout)["error"]
    assert _cli("audit", golden, "--previous", old).returncode == 0
    assert _cli("audit", new).returncode == 0
    for path in new.glob("*.jsonl"):
        if path != golden:
            path.unlink()
    assert _cli("audit", new, "--previous", old).returncode == 0


def test_history_audit_does_not_silently_ignore_first_history(tmp_path):
    old, other, new = tmp_path / "old", tmp_path / "other", tmp_path / "new"
    EvalDataset(train=[_g("seen")]).save(old)
    EvalDataset(train=[_g("unrelated")]).save(other)
    EvalDataset(holdout=[_g("seen")]).save(new)
    result = _cli("audit", new, "--previous", old, "--previous", other)
    assert result.returncode == 1 and "--previous" in json.loads(result.stdout)["error"]


def test_cli_audit_ok_and_failure(tmp_path):
    ok = _cli("audit", "golden/research-bot", "--skill", "research-bot")
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["ok"] is True
    bad = tmp_path / "golden.jsonl"
    bad.write_text('{"id": "x", "input": "a"}\n')
    out = _cli("audit", str(bad))
    assert out.returncode == 1 and "missing expected" in json.loads(out.stdout)["error"]


def test_cli_compare_sampling():
    out = _cli("compare-sampling", "golden/intel-bot", "--k", "9", "--trials", "10")
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout)
    assert data["diverse"]["categories"] >= data["random"]["categories"]

@pytest.mark.parametrize("key,label", [("expected", "exact:17"), ("expected_behavior", 'json:{"limit":17}')])
def test_golden_contract_cannot_be_rendered_as_judge_prose(key, label):
    row = {"input": "Read the first lines", key: f"  {label}  "}
    for empty in (None, {}, [], "  "):
        assert normalize_case(dict(row, judge=empty)).expected_behavior == label
    with pytest.raises(GoldenCaseError, match="cases:7: .*judge"):
        normalize_case(dict(row, judge={"criteria": ["Use prose"]}), "cases:7")


# --- #601: cross-split expected_behavior leakage -----------------------------

def test_issue_601_exact_expected_behavior_leak_with_reworded_inputs(tmp_path):
    rubric = "Call out permanent failures, bounded retries and backoff."
    ds = EvalDataset(
        train=[EvalExample(
            task_input="Review this change: A retry loop retries every HTTP status indefinitely.",
            expected_behavior=rubric,
        )],
        holdout=[EvalExample(
            task_input="Review this change: the client reattempts failed calls forever regardless of response code.",
            expected_behavior=rubric,
        )],
    )
    findings = audit_leakage(ds)
    assert findings == [{
        "kind": "duplicate_expected_behavior",
        "key": "train:1 / holdout:1",
        "splits": ["holdout", "train"],
        "similarity": 1.0,
    }]
    assert leakage_errors(findings) == []
    assert leakage_errors(findings, fail_on_expected=True) == findings

    ds.save(tmp_path)
    warn_run = _cli("audit", str(tmp_path))
    assert warn_run.returncode == 0 and not warn_run.stderr
    warn_report = json.loads(warn_run.stdout)
    assert warn_report["ok"] is True
    assert warn_report["leakage"] == findings
    assert "backoff" not in warn_run.stdout.lower()

    strict_run = _cli("audit", str(tmp_path), "--fail-on-expected-leak")
    assert strict_run.returncode == 1 and not strict_run.stderr
    strict_report = json.loads(strict_run.stdout)
    assert strict_report["ok"] is False
    assert strict_report["leakage"] == findings
    assert "backoff" not in strict_run.stdout.lower()


def test_expected_behavior_normalization_handles_case_punctuation_unicode_and_structures(tmp_path):
    ds = EvalDataset(
        train=[
            EvalExample("alpha question", "Call out permanent failures, bounded retries and backoff."),
            EvalExample("beta question", "Prüfe Straße für permanente Fehler und Backoff."),
            EvalExample("gamma question", {"must_include": ["permanent failures", "bounded retries"], "severity": "high"}),
            EvalExample("delta question", ["check permanent failures", "enforce bounded retries", "add backoff"]),
        ],
        holdout=[
            EvalExample("reworded alpha", "  CALL   OUT: permanent failures; bounded retries, and backoff! "),
            EvalExample("reworded beta", "prüfe STRASSE für permanente fehler und backoff"),
            EvalExample("reworded gamma", {"severity": "high", "must_include": ["permanent failures", "bounded retries"]}),
            EvalExample("reworded delta", ["check permanent failures", "enforce bounded retries", "add backoff"]),
        ],
    )
    findings = audit_leakage(ds)
    assert [(f["kind"], f["key"], f["similarity"]) for f in findings] == [
        ("duplicate_expected_behavior", "train:1 / holdout:1", 1.0),
        ("duplicate_expected_behavior", "train:2 / holdout:2", 1.0),
        ("duplicate_expected_behavior", "train:3 / holdout:3", 1.0),
        ("duplicate_expected_behavior", "train:4 / holdout:4", 1.0),
    ]

    # Curated structured golden rows with identical rendered rubric across splits.
    row_a = {"id": "c1", "input": "Review retry loop",
             "expected": {"severity": "high", "must_include": ["permanent failures", "bounded retries", "backoff"]}}
    row_b = {"id": "c2", "input": "Inspect HTTP client loop",
             "expected": {"must_include": ["permanent failures", "bounded retries", "backoff"], "severity": "high"}}
    (tmp_path / "train.jsonl").write_text(json.dumps(row_a) + "\n", encoding="utf-8")
    (tmp_path / "holdout.jsonl").write_text(json.dumps(row_b) + "\n", encoding="utf-8")
    loaded = GoldenDatasetLoader.load(tmp_path)
    structured_findings = audit_leakage(loaded)
    assert len(structured_findings) == 1
    assert structured_findings[0]["kind"] == "near_duplicate_expected_behavior"
    assert structured_findings[0]["similarity"] == 1.0


def test_expected_behavior_near_duplicate_and_threshold_controls(tmp_path):
    rubric_a = "Call out permanent HTTP failures, bounded retries, exponential backoff, jitter, and idempotency keys."
    rubric_b = "Call out permanent HTTP failures, bounded retries, exponential backoff, jitter, and idempotency."
    rubric_c = "Call out permanent HTTP failures, bounded retries, exponential backoff, and circuit breakers."
    ds = EvalDataset(
        train=[EvalExample("review retry handler implementation", rubric_a)],
        val=[EvalExample("inspect client network fallback", rubric_c)],
        holdout=[EvalExample("check upstream timeout recovery", rubric_b)],
    )
    # Default threshold 0.9 catches rubric_a vs rubric_b (12/13 = 0.923), not rubric_c.
    default_findings = audit_leakage(ds)
    assert default_findings == [{
        "kind": "near_duplicate_expected_behavior",
        "key": "train:1 / holdout:1",
        "splits": ["holdout", "train"],
        "similarity": 0.923,
    }]

    # Lower custom threshold catches train/val and val/holdout near-duplicates too.
    relaxed = audit_leakage(ds, expected_threshold=0.65)
    assert len(relaxed) == 3
    assert all(f["kind"] == "near_duplicate_expected_behavior" for f in relaxed)

    # Disabling expected_threshold skips rubric checks while preserving input checks.
    assert audit_leakage(ds, expected_threshold=None) == []
    # threshold=None returns hard errors only; explicit expected_threshold still runs rubric checks.
    assert audit_leakage(ds, threshold=None) == []
    assert audit_leakage(ds, threshold=None, expected_threshold=0.9) == default_findings

    ds.save(tmp_path)
    cli_relaxed = _cli("audit", str(tmp_path), "--expected-threshold", "0.65", "--fail-on-expected-leak")
    assert cli_relaxed.returncode == 1 and not cli_relaxed.stderr
    assert len(json.loads(cli_relaxed.stdout)["leakage"]) == 3


def test_expected_behavior_false_positive_guards_and_empty_values(tmp_path):
    ds = EvalDataset(
        train=[
            EvalExample("t1", "The response should clearly explain how to configure retry backoff for transient errors."),
            EvalExample("t2", "return valid json"),
            EvalExample("t3", "exact:yes"),
            EvalExample("t4", "ok ok ok ok"),
            EvalExample("t5", ""),
            EvalExample("t6", "   --- !!!   "),
            EvalExample("t7", None),
            EvalExample("t8", {}),
            EvalExample("t9", []),
        ],
        holdout=[
            EvalExample("h1", "The response should clearly explain how to validate webhook signatures before processing."),
            EvalExample("h2", "return valid json"),
            EvalExample("h3", "exact:yes"),
            EvalExample("h4", "ok ok ok ok"),
            EvalExample("h5", ""),
            EvalExample("h6", "   --- !!!   "),
            EvalExample("h7", None),
            EvalExample("h8", {}),
            EvalExample("h9", []),
        ],
    )
    assert audit_leakage(ds) == []

    # Even with min_expected_tokens=1, empty/punctuation-only/None/empty-container rubrics never match.
    low_min = audit_leakage(ds, min_expected_tokens=1)
    assert [f["key"] for f in low_min] == [
        "train:2 / holdout:2",
        "train:3 / holdout:3",
        "train:4 / holdout:4",
    ]

    short_ds = EvalDataset(
        train=[EvalExample("t1", "return valid json")],
        holdout=[EvalExample("h1", "return valid json")],
    )
    short_ds.save(tmp_path)
    assert json.loads(_cli("audit", str(tmp_path)).stdout)["leakage"] == []
    custom = _cli("audit", str(tmp_path), "--min-expected-tokens", "3", "--fail-on-expected-leak")
    assert custom.returncode == 1
    assert json.loads(custom.stdout)["leakage"] == [{
        "kind": "duplicate_expected_behavior",
        "key": "train:1 / holdout:1",
        "splits": ["holdout", "train"],
        "similarity": 1.0,
    }]


def test_expected_behavior_same_split_vs_multi_split_and_dedup_scaling():
    rubric = "Call out permanent failures, bounded retries and backoff."
    # Same-split duplicates are not cross-split leaks.
    same_split = EvalDataset(
        train=[EvalExample("first prompt", rubric), EvalExample("second prompt", rubric)],
        holdout=[EvalExample("third prompt", "Explain SQL index selectivity and composite key ordering clearly.")],
    )
    assert audit_leakage(same_split) == []

    # Multi-split: train + val + holdout plus val/holdout-only pair.
    val_holdout_rubric = "Verify webhook HMAC signatures using constant-time comparison."
    multi = EvalDataset(
        train=[EvalExample("t1", rubric), EvalExample("t2", rubric)],
        val=[EvalExample("v1", rubric), EvalExample("v2", val_holdout_rubric)],
        holdout=[EvalExample("h1", rubric), EvalExample("h2", val_holdout_rubric)],
    )
    findings = audit_leakage(multi)
    assert findings == [
        {"kind": "duplicate_expected_behavior", "key": "train:1 / val:1", "splits": ["train", "val"], "similarity": 1.0},
        {"kind": "duplicate_expected_behavior", "key": "train:1 / holdout:1", "splits": ["holdout", "train"], "similarity": 1.0},
        {"kind": "duplicate_expected_behavior", "key": "val:2 / holdout:2", "splits": ["holdout", "val"], "similarity": 1.0},
    ]

    # Many rows sharing one exact boilerplate rubric deduplicate before the prefix join.
    many = EvalDataset(
        train=[EvalExample(f"train case {i}", rubric) for i in range(400)],
        holdout=[EvalExample("holdout case 0", rubric)],
    )
    assert audit_leakage(many) == [{
        "kind": "duplicate_expected_behavior",
        "key": "train:1 / holdout:1",
        "splits": ["holdout", "train"],
        "similarity": 1.0,
    }]


@pytest.mark.parametrize("bad_kwargs", [
    {"expected_threshold": -0.1},
    {"expected_threshold": 1.1},
    {"expected_threshold": float("nan")},
    {"expected_threshold": True},
    {"min_expected_tokens": 0},
    {"min_expected_tokens": -2},
    {"min_expected_tokens": False},
])
def test_expected_behavior_invalid_parameters_rejected(bad_kwargs):
    with pytest.raises(ValueError):
        audit_leakage(EvalDataset(), **bad_kwargs)


def test_cli_audit_rejects_invalid_expected_flags(tmp_path):
    EvalDataset(train=[_g("one")], holdout=[_g("two")]).save(tmp_path)
    for extra in (["--expected-threshold", "1.5"], ["--expected-threshold", "nan"], ["--min-expected-tokens", "0"]):
        res = _cli("audit", str(tmp_path), *extra)
        assert res.returncode == 1 and not res.stderr
        payload = json.loads(res.stdout)
        assert payload["ok"] is False and payload["error"]


def test_offline_audit_with_expected_behavior_flags_needs_no_site_packages(tmp_path):
    rubric = "Call out permanent failures, bounded retries and backoff."
    EvalDataset(
        train=[EvalExample("first case", rubric)],
        holdout=[EvalExample("second case", rubric)],
    ).save(tmp_path)
    result = subprocess.run(
        [sys.executable, "-S", "-m", "evolution.core.dataset_builder", "audit", str(tmp_path), "--fail-on-expected-leak"],
        cwd=REPO, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 1 and not result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] is False
    assert report["leakage"][0]["kind"] == "duplicate_expected_behavior"
