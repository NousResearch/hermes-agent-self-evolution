import json
from pathlib import Path

import pytest

from evolution.routing import (
    Decision, GatePolicy, LexicalSelector, PredictionsSelector, RoutingDataset, RoutingExample,
    SkillCatalog, SkillEntry, calibrate_lexical, check_integrity, compare, evaluate,
    examples_from_events, mcnemar_p, parse_selection, regression_gate, text_selector,
)
from evolution.routing.cli import main

CAT = SkillCatalog((
    SkillEntry("github", "Manage pull requests and issues on the forge.", "dev"),
    SkillEntry("debugging", "Find root cause of crashes and failing tests.", "dev"),
    SkillEntry("maps", "Driving routes, geocoding, nearby places.", "productivity"),
))


def ex(i, q, exp, split="test", kind=None, decoy=None):
    return RoutingExample(i, q, exp, split, kind or ("positive" if exp else "no_skill"), decoy)


DS = RoutingDataset([
    ex("a", "open pull requests list", "github"),
    ex("b", "segfault crashes my app", "debugging"),
    ex("c", "best routes to berlin by car", "maps"),
    ex("d", "tell me a joke", None),
    ex("e", "review pull requests queue", "github", "dev"),
    ex("f", "a poem about cats", None, "dev"),
])


def test_parse_selection_never_turns_unknown_into_abstention():
    assert parse_selection("NONE", CAT) == Decision(None, abstained=True)
    assert parse_selection("`github`", CAT).selected == "github"
    assert parse_selection("/maps", CAT).selected == "maps"
    assert parse_selection("GitHub", CAT).selected == "github"
    for bad in ["", "/", "/ ", "gitlab", "github, maps", None]:
        d = parse_selection(bad, CAT)
        assert d.unknown is not None and not d.abstained and d.selected is None


def test_hallucinated_names_score_wrong_on_no_skill_examples():
    m = evaluate(DS.split("test"), CAT, lambda q, c: parse_selection("made-up", c))
    assert m.abstention_recall == 0.0 and m.accuracy == 0.0 and m.unknown_rate == 1.0


@pytest.mark.parametrize("invalid", [
    Decision("unlisted"),
    Decision(None),
    Decision("github", abstained=True),
])
def test_gate_counts_invalid_custom_decisions_as_unknown(invalid):
    live = LexicalSelector()
    candidate = CAT.with_descriptions({"maps": "Driving routes."})

    def select(query, catalog):
        return invalid if query == DS.examples[0].query else live(query, catalog)

    result = regression_gate(DS, CAT, candidate, select)
    assert not result.accepted and result.checks["unknown_rate"] == 0.25
    assert any("unknown" in reason for reason in result.reasons)
    assert regression_gate(DS, CAT, candidate, live).accepted


def test_unlisted_selection_matches_text_parser_on_no_skill_requests():
    held = DS.split("test")
    custom = evaluate(held, CAT, lambda q, c: Decision("unlisted"))
    parsed = evaluate(held, CAT, text_selector(lambda prompt: "unlisted"))
    assert custom == parsed
    with pytest.raises(ValueError, match="prediction"):
        compare(held, CAT, CAT, lambda q, c: Decision("unlisted", replayed=True))


def test_metrics_vector():
    sel = LexicalSelector()
    m = evaluate(DS.split("test"), CAT, sel)
    assert m.accuracy == 1.0 and m.abstention_recall == 1.0 and m.false_load_rate == 0.0
    assert m.catalog_tokens == CAT.token_cost > 0
    assert m.accuracy_ci95[0] < 1.0


def test_threshold_abstains_and_counts_missed():
    m = evaluate(DS.split("test"), CAT, LexicalSelector(threshold=1e9))
    assert m.missed_rate == 1.0 and m.abstention_recall == 1.0 and m.positive_accuracy == 0.0


def test_calibration_uses_only_dev():
    sel = calibrate_lexical(DS.split("dev"), CAT)
    assert isinstance(sel, LexicalSelector)
    with pytest.raises(ValueError, match="dev"):
        calibrate_lexical(DS, CAT)


def test_calibration_can_reject_even_the_strongest_match():
    cat = SkillCatalog((SkillEntry("alpha", ""), SkillEntry("beta", "")))
    dev = RoutingDataset([ex("n", "alpha", None, "dev")])
    for grid in (None, [0, 1]):
        sel = calibrate_lexical(dev, cat, fields=iter(["name"]),
                                thresholds=grid, margins=iter([0]))
        assert sel.fields == ("name",)
        assert sel.threshold > LexicalSelector().scores("alpha", cat)[0][1]
        assert sel("alpha", cat).abstained


def test_integrity_detects_leaks_and_bad_labels():
    bad = RoutingDataset([
        ex("x", "open pull requests list", "github", "train"),
        ex("y", "Open pull-requests list!", "github", "test"),
        ex("x", "foo bar baz", "nonexistent", "test"),
        ex("z", "hello", "github", "test", kind="no_skill"),
        ex("w", "use github now", "github", "test"),
        ex("h", "route me", "maps", "test", kind="hard_negative"),
    ])
    rep = check_integrity(bad, CAT)
    text = "\n".join(rep.errors)
    for needle in ["duplicate id x", "identical query", "not in catalog", "no_skill example must",
                   "names skill 'github'", "hard_negative needs a decoy"]:
        assert needle in text, needle
    assert check_integrity(DS, CAT).ok


def test_near_duplicate_across_splits():
    d = RoutingDataset([ex("a", "list all my open pull requests today please", "github", "train"),
                        ex("b", "list all my open pull requests today", "github", "test")])
    assert any("near-duplicate" in e for e in check_integrity(d).errors)


def test_paired_compare_detects_capture_and_victims():
    greedy = CAT.with_descriptions({"maps": CAT.get("maps").description + " pull requests crashes segfault root cause"})
    c = compare(DS.split("test"), CAT, greedy, LexicalSelector())
    assert c.changed_skills == ["maps"]
    assert c.losses and set(c.victims) <= {"github", "debugging"} and c.captured.get("maps")


def test_description_only_contract():
    from dataclasses import replace
    for field in ("body", "category", "path"):
        candidate = SkillCatalog((replace(CAT.entries[0], **{field: "changed"}), *CAT.entries[1:]))
        assert not regression_gate(DS, CAT, candidate, LexicalSelector(), pinned_digest=DS.split("test").digest()).accepted


def test_gate_rejects_greedy_and_accepts_identity():
    sel = LexicalSelector()
    greedy = CAT.with_descriptions({"maps": CAT.get("maps").description + " pull requests crashes segfault root cause"})
    rej = regression_gate(DS, CAT, greedy, sel, GatePolicy(max_token_increase=1000))
    assert not rej.accepted and any("captured" in r for r in rej.reasons)
    ok = regression_gate(DS, CAT, CAT, sel, pinned_digest=DS.split("test").digest())
    assert ok.accepted, ok.reasons


def test_gate_refuses_integrity_digest_unknowns_and_execution():
    sel = LexicalSelector()
    leaky = RoutingDataset(DS.examples + [ex("dup", "tell me a joke", None, "train")])
    assert "integrity" in regression_gate(leaky, CAT, CAT, sel).reasons[0]
    assert "digest" in regression_gate(DS, CAT, CAT, sel, pinned_digest="deadbeef").reasons[0]
    hallu = regression_gate(DS, CAT, CAT, lambda q, c: Decision(None, unknown="zzz"))
    assert any("unknown" in r for r in hallu.reasons)
    worse = regression_gate(DS, CAT, CAT, sel, baseline_execution=0.9, candidate_execution=0.8)
    assert any("execution" in r for r in worse.reasons)
    assert not regression_gate(DS, CAT, CAT, sel, GatePolicy(require_split="nope")).accepted


def test_candidate_contract():
    with pytest.raises(ValueError):
        CAT.with_descriptions({"ghost": "x"})
    long_ = CAT.with_descriptions({"maps": "x" * 501})
    r = regression_gate(DS, CAT, long_, LexicalSelector(), GatePolicy(max_token_increase=10**6))
    assert not r.accepted and "501" in r.reasons[0]


def test_gate_refuses_vacuous_or_unmeasured_edits():
    changed = CAT.with_descriptions({"maps": "Nearby places."})
    silent = regression_gate(DS, CAT, changed, LexicalSelector(threshold=1e9))
    assert not silent.accepted and any("zero" in r for r in silent.reasons)
    missing = RoutingDataset([e for e in DS.examples if e.expected != "maps"])
    unseen = regression_gate(missing, CAT, changed, LexicalSelector())
    assert not unseen.accepted and any("maps" in r for r in unseen.reasons)


def test_forwarded_predictions_are_still_replay_not_fresh_votes():
    from functools import partial, wraps

    held = DS.split("test")
    live = LexicalSelector()
    saved = PredictionsSelector({e.query: live(e.query, CAT).outcome_label for e in held.examples})
    candidate = CAT.with_descriptions({"maps": "Nearby places."})

    @wraps(saved)
    def traced(q, c):
        return saved(q, c)

    for selector in (traced, partial(saved), saved.__call__, lambda q, c: saved(q, c),
                     lambda q, c: live(q, c) if c is CAT else saved(q, c)):
        assert evaluate(held, CAT, selector) == evaluate(held, CAT, live)
        gate = regression_gate(DS, CAT, candidate, selector, check_reverse=True)
        assert not gate.accepted and not gate.checks and "prediction" in gate.reasons[0]
        with pytest.raises(ValueError, match="prediction"):
            compare(held, CAT, candidate, selector)

    assert compare(held, CAT, CAT, partial(live)) == compare(held, CAT, CAT, live)


def test_single_catalog_predictions_cannot_certify_an_edit():
    test = DS.split("test")
    selector = LexicalSelector()
    saved = PredictionsSelector({e.query: selector(e.query, CAT).outcome_label for e in test.examples})
    assert evaluate(test, CAT, saved) == evaluate(test, CAT, selector)

    changed = CAT.with_descriptions({"maps": "Nearby places."})
    assert not regression_gate(DS, CAT, changed, selector).accepted
    result = regression_gate(DS, CAT, changed, saved)
    assert not result.accepted and "prediction" in result.reasons[0]
    with pytest.raises(ValueError, match="prediction"):
        compare(test, CAT, changed, saved)


def test_gate_rejects_lost_discovery_even_when_execution_offsets_it():
    changed = CAT.with_descriptions({"maps": "Nearby places."})
    def route(q, c):
        if q == "tell me a joke" and c is CAT:
            return Decision("maps")
        return LexicalSelector()(q, c)

    result = regression_gate(DS, CAT, changed, route, baseline_execution=0.5)
    assert result.checks["wins"] == result.checks["losses"] == 1
    assert not result.accepted and any("positive" in r for r in result.reasons)


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(10, 0) < 0.01
    assert mcnemar_p(3, 3) == 1.0


def test_predictions_and_text_selector():
    p = PredictionsSelector({"open pull requests list": "github", "tell me a joke": "NONE"})
    m = evaluate(DS.split("test"), CAT, p)
    assert m.unknown_rate == 0.5  # two queries have no recorded output -> unknown, not abstain
    sel = text_selector(lambda prompt: "maps" if "berlin" in prompt else "none")
    assert sel("best routes to berlin by car", CAT).selected == "maps"
    assert "- github:" in CAT.listing()


def test_events_salvage_handles_bare_slash():
    out = examples_from_events([
        {"query": "q1", "manual_command": "/github extra"},
        {"query": "q2", "manual_command": "/"},
        {"query": "q3", "should_load_skill": False},
        {"query": "q4", "loaded_skill": "github"},
    ])
    assert [(e.query, e.expected, e.kind) for e in out] == [("q1", "github", "positive"), ("q3", None, "no_skill")]


def _skills(tmp_path):
    for cat, name, desc in [("dev", "github", "Manage pull requests and issues on the forge."),
                            ("dev", "debugging", "Find root cause of crashes and failing tests."),
                            ("productivity", "maps", "Driving routes, geocoding, nearby places.")]:
        d = tmp_path / "skills" / cat / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n# body\n")
    (tmp_path / "skills" / "broken").mkdir()
    (tmp_path / "skills" / "broken" / "SKILL.md").write_text("no frontmatter")
    return tmp_path / "skills"


def test_cli_end_to_end(tmp_path, capsys):
    skills = _skills(tmp_path)
    data = tmp_path / "d.jsonl"
    DS.save(data)
    assert SkillCatalog.from_skills_dir(skills).families() == {"dev": ("debugging", "github"), "productivity": ("maps",)}
    assert not regression_gate(DS, CAT, CAT, LexicalSelector(), candidate_execution=float('nan')).accepted
    assert not regression_gate(DS, CAT, CAT, LexicalSelector(), GatePolicy(require_split='dev')).accepted
    pred = tmp_path / 'pred.jsonl'
    pred.write_text(json.dumps({'id': 'a', 'output': 'github'}))
    assert PredictionsSelector.load(pred, DS.examples)(DS.examples[0].query, CAT).selected == 'github'
    assert main(["catalog", "--skills-dir", str(skills)]) == 0
    assert main(["check", "--skills-dir", str(skills), "--dataset", str(data)]) == 0
    assert main(["eval", "--skills-dir", str(skills), "--dataset", str(data), "--output", str(tmp_path / "m.json")]) == 0
    assert json.loads((tmp_path / "m.json").read_text())["accuracy"] == 1.0
    cand = tmp_path / "c.json"
    cand.write_text(json.dumps({"maps": "Driving routes. pull requests crashes segfault root cause"}))
    assert main(["compare", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cand),
                 "--pin", DS.split("test").digest(), "--max-token-increase", "100"]) == 1
    cand.write_text(json.dumps({"ghost": "x"}))
    assert main(["compare", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cand)]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "1", "query": "q", "expected": "nope"}\n')
    assert main(["eval", "--skills-dir", str(skills), "--dataset", str(bad)]) == 2
    assert main(["catalog", "--skills-dir", str(tmp_path / "empty_missing")]) == 2


def test_bundled_public_dataset_is_well_formed():
    data = Path(__file__).resolve().parents[2] / "evolution" / "routing" / "data" / "hermes_public_v1.jsonl"
    ds = RoutingDataset.load(data)
    assert len(ds.examples) == 163
    assert check_integrity(ds).ok  # catalog-independent checks (catalog lives outside this repo)
    kinds = {e.kind for e in ds.split("test").examples}
    assert kinds == {"positive", "hard_negative", "no_skill"}

def test_shortlist_replay_requires_matched_arms_and_rescores_visible_names_only():
    from evolution.routing import shortlist

    sample = DS.split('test')
    rows = [dict(id=e.id, k=k, output=e.expected or 'NONE', input_tokens=100*k,
                 output_tokens=2, prefill_ns=100, seconds=0.1)
            for e in sample.examples for k in (3, 1)]
    rows[-1]['output'] = 'maps'  # absent from a one-card zero-overlap shortlist
    report = shortlist.summarize(sample, CAT, rows, 1)
    mixed = [dict(r, model='full' if r['k'] == 3 else 'short') for r in rows]
    with pytest.raises(ValueError, match='model'):
        shortlist.summarize(sample, CAT, mixed, 1)
    assert report['model'] is None
    assert report['full']['correct'] == 4
    assert report['short']['unknown'] == 1
    assert report['losses'] == 1 and report['short']['input_tokens'] == 400
    for broken in (rows[:-1], rows + rows[:1], [*rows[:-1], dict(rows[-1], output='')]):
        with pytest.raises(ValueError):
            shortlist.summarize(sample, CAT, broken, 1)

def test_format_pilot_does_not_credit_invalid_or_out_of_range_answers():
    from evolution.routing.formats import decode

    assert decode('index', '1', CAT).selected == 'github'
    assert decode('index', '0', CAT).abstained
    assert decode('enum', '"NONE"', CAT).abstained
    for arm, raw in [('index', '-1'), ('index', '4'), ('index', 'NONE'),
                     ('enum', 'null'), ('enum', '"none"'), ('enum', 'NONE')]:
        assert decode(arm, raw, CAT).unknown is not None

def test_exact_p_does_not_round_small_tail_to_zero():
    assert mcnemar_p(0, 28) == 2 ** -27


def test_body_fill_only_replaces_zero_scores_and_reports_losses():
    from evolution.routing.shortlist import body_fill, fill_audit
    catalog = SkillCatalog((SkillEntry("a", "alpha"), SkillEntry("b", "beta"),
                            SkillEntry("c", "gamma", body="private keyword")))
    lex, body = LexicalSelector(), LexicalSelector(("body",))
    pool = body_fill(lex, body, "beta keyword", catalog, 2)
    assert pool.names == {"b", "c"} and "private" not in pool.listing()
    assert body_fill(lex, body, "beta keyword", catalog, 1).names == {"b"}
    ds = RoutingDataset([ex(1, "keyword", "c"), ex(2, "private", "a"), ex(3, "zzz", None)])
    result = fill_audit(ds, catalog, 1)
    assert result["rescued"] == result["lost"] == 1
    assert result["labelled"] == 2 and result["changed"] == 2
    with pytest.raises(ValueError):
        fill_audit(ds, catalog, 0)


def test_frontier_distinguishes_tied_targets_from_strict_misses():
    from evolution.routing import shortlist
    sample = RoutingDataset([ex(1, "zzzz", "maps"), ex(2, "zzzz", "debugging"),
                             ex(3, "driving routes", "github"), ex(4, "zzzz", None)])
    rows = shortlist.frontier(sample, CAT)
    for k, row in enumerate(rows, 1):
        expected = shortlist.ceiling(sample, CAT, k)
        assert {key: row[key] for key in expected} == expected
    assert [(r["strict_misses"], r["tie_excluded"], r["tie_included"]) for r in rows] == [
        (1, 1, 1), (0, 2, 1), (0, 0, 0)]
    assert [r["zero_target_included"] for r in rows] == [1, 1, 3]


def test_shortlist_ceiling_counts_unreachable_targets_not_abstentions():
    from evolution.routing import shortlist
    sample = RoutingDataset([ex(1, 'driving routes', 'github'), ex(2, 'failing tests', 'debugging'),
                             ex(3, 'write a haiku', None)])
    assert shortlist.ceiling(sample, CAT, 1) == dict(n=3, k=1, labelled=2, excluded=1, max_correct=2)
    assert shortlist.ceiling(sample, CAT, 3)['max_correct'] == 3
    for k in (0, 4):
        with pytest.raises(ValueError):
            shortlist.ceiling(sample, CAT, k)
    with pytest.raises(ValueError):
        shortlist.ceiling(RoutingDataset([ex(1, 'a query', 'absent')]), CAT, 1)


def test_replay_keeps_repeated_requests_separate_by_id(tmp_path, capsys):
    query = "tell me a joke"
    ds = RoutingDataset([ex("a", query, None), ex("b", query, None)])
    assert check_integrity(ds, CAT).ok
    path = tmp_path / "pred.jsonl"
    path.write_text('{"id":"a","output":"NONE"}\n')
    selector = PredictionsSelector.load(path, ds.examples)
    metrics = evaluate(ds, CAT, selector)
    assert metrics.accuracy == metrics.unknown_rate == 0.5
    assert selector(query, CAT).unknown is not None  # no ID to disambiguate

    data = tmp_path / "requests.jsonl"
    ds.save(data)
    args = ["eval", "--skills-dir", str(_skills(tmp_path)), "--dataset", str(data),
            "--predictions", str(path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["accuracy"] == 0.5

    path.write_text('{"id":"b","output":"maps"}\n{"id":"a","output":"NONE"}\n')
    selector = PredictionsSelector.load(path, ds.examples)
    assert evaluate(RoutingDataset(ds.examples[:1]), CAT, selector).accuracy == 1
    assert evaluate(RoutingDataset(ds.examples[1:]), CAT, selector).accuracy == 0

    path.write_text(json.dumps({"query": query, "output": "NONE"}))
    assert main(args) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        PredictionsSelector.load(path, ds.examples)
    with pytest.raises(ValueError, match="ambiguous"):
        evaluate(ds, CAT, PredictionsSelector.load(path))


@pytest.mark.parametrize("by", ["id", "query"])
def test_eval_refuses_predictions_recorded_for_another_task_or_arm(tmp_path, capsys, by):
    held = DS.split("test")
    data, path = tmp_path / "requests.jsonl", tmp_path / "pred.jsonl"
    skills = _skills(tmp_path)
    cat = SkillCatalog.from_skills_dir(skills)

    def run(rows, dataset=DS):
        dataset.save(data)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        code = main(["eval", "--skills-dir", str(skills), "--dataset", str(data), "--predictions", str(path)])
        return code, capsys.readouterr()

    rows = [{by: getattr(e, by), "output": e.expected or "NONE", "arm": "a", "model": "m",
             "dataset": held.digest(), "catalog": cat.digest()} for e in held.examples]
    code, out = run(rows)
    report = json.loads(out.out)
    assert code == 0 and report["accuracy"] == 1
    for change, why in (({"dataset": "0" * 64}, "dataset"), ({"catalog": "0" * 16}, "catalog"),
                        ({"arm": "b"}, "arms"), ({"model": "n"}, "model"), ({"requested": "n"}, "model")):
        code, out = run([*rows[:-1], {**rows[-1], **change}])
        assert code == 2 and why in out.err and not out.out
    for name in ("dataset", "catalog", "arm", "model"):  # identity on only some rows
        assert run([*rows[:-1], {k: v for k, v in rows[-1].items() if k != name}])[0] == 2
    assert report["replay"] == {"dataset_bound": True, "catalog_bound": True, "arm": "a", "model": "m"}

    edited = RoutingDataset([ex(e.id, e.query, "maps") if e.id == "d" else e for e in DS.examples])
    assert run(rows, edited)[0] == 2
    # A label correction can be rescored without the dataset digest; the report says so.
    code, out = run([{k: v for k, v in r.items() if k != "dataset"} for r in rows], edited)
    assert code == 0 and json.loads(out.out)["accuracy"] == 0.75
    assert json.loads(out.out)["replay"]["dataset_bound"] is False


def test_edited_request_under_the_same_id_is_refused_or_reported(tmp_path):
    path = tmp_path / "pred.jsonl"
    old = DS.split("test")
    new = RoutingDataset([ex(e.id, "bake sourdough bread", e.expected) if e.id == "c" else e for e in old.examples])
    rows = [{"id": e.id, "output": e.expected or "NONE"} for e in old.examples]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    legacy = PredictionsSelector.load(path, new.examples)
    assert evaluate(new, CAT, legacy).accuracy == 1  # older files still score
    path.write_text("".join(json.dumps({**r, "dataset": old.digest()}) + "\n" for r in rows))
    with pytest.raises(ValueError, match="dataset"):
        evaluate(new, CAT, PredictionsSelector.load(path, new.examples))
    assert evaluate(old, CAT, PredictionsSelector.load(path, old.examples)).accuracy == 1
    assert legacy.provenance(new.examples, CAT) == {
        "dataset_bound": False, "catalog_bound": False, "arm": None, "model": None}


def test_replay_rejects_conflicting_keys_and_preserves_query_lookup(tmp_path):
    path = tmp_path / "pred.jsonl"
    row = json.dumps({"query": DS.examples[0].query, "output": "github"})
    path.write_text(row)
    assert evaluate(DS.split("test"), CAT, PredictionsSelector.load(path)).accuracy == 0.25
    by_id = '{"id":"a","output":"github"}'
    for invalid in (by_id + "\n" + by_id, row + "\n" + by_id, by_id + "\n" + row,
                    '{"id":"a","query":"wrong","output":"github"}'):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            PredictionsSelector.load(path, DS.examples)
