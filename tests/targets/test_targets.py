import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pytest

from evolution.targets import cli
from evolution.targets.contract import ContractError, Splits, make_splits, parse_suite
from evolution.targets.gate import IMPROVED, INVALID, NO_IMPROVEMENT, gate
from evolution.targets.policy import NO_DECISION, LexicalPolicy, PolicyError
from evolution.targets.search import TermFeedbackProposer, run_gepa, target_problems
from evolution.targets.source import SourceError, extract_text

EXAMPLE = Path(__file__).resolve().parents[2] / "evolution/targets/examples/search_files_tool.json"


def raw():
    return json.loads(EXAMPLE.read_text())


def test_example_suite_splits_are_disjoint_and_deterministic():
    s = parse_suite(raw())
    a, b = make_splits(s), make_splits(s)
    assert [e.id for e in a.test] == [e.id for e in b.test]
    ids = [{e.id for e in p} for p in (a.train, a.val, a.test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == len(s.examples)


def test_duplicate_request_with_conflicting_groups_is_a_leak():
    r = raw()
    r["examples"].append({"id": "dup1", "request": "Grep the repo for TODO comments!", "gold": "search_files", "group": "g1"})
    r["examples"].append({"id": "dup2", "request": "grep the repo for todo comments", "gold": "search_files", "group": "g2"})
    s = parse_suite(r)
    for seed in range(6):  # some seed places the two groups apart
        s.seed = seed
        try:
            make_splits(s)
        except ContractError as exc:
            assert "leak" in str(exc)
            return
    pytest.fail("conflicting groups never detected")


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r.update(alternatives={}), "alternative"),
    (lambda r: r["examples"][0].update(gold="nope"), "gold"),
    (lambda r: r["target"].update(kind="code"), "kind"),
    (lambda r: r["target"].update(protected=["NOT_IN_TEXT"]), "protected"),
])
def test_invalid_contracts_fail_closed(mutate, msg):
    r = raw()
    mutate(r)
    with pytest.raises(ContractError, match=msg):
        parse_suite(r)


def test_lexical_policy_depends_on_target_text_and_abstains_on_ties():
    s = parse_suite(raw())
    p = LexicalPolicy()
    req = "grep for occurrences of the token"
    assert p.decide(s.cards_with(s.target.text), req) != "search_files"
    assert p.decide(s.cards_with(s.target.text + " grep occurrences"), req) == "search_files"
    assert p.decide({"a": "same words", "b": "same words"}, "same words") == NO_DECISION


def test_constraints_reject_bloat_protected_loss_and_code_loss():
    s = parse_suite(raw())
    assert target_problems(s.target.text, s) == []
    assert target_problems(s.target.text + " x" * 300, s)
    assert any("protected" in p for p in target_problems(s.target.text.replace("Ripgrep", "rip"), s))
    s.target.text = "Ripgrep-backed search. Prefer `rg -n PATTERN` over grep."
    s.target.protected = ["Ripgrep"]
    assert target_problems(s.target.text, s) == []
    assert any("code spans" in p for p in target_problems(s.target.text.replace("`rg -n PATTERN`", "rg"), s))


def test_offline_gepa_and_gate_reproduce_a_real_win():
    s = parse_suite(raw())
    s.seed = 0
    sp = make_splits(s)
    pol = LexicalPolicy()
    found = run_gepa(s, pol, TermFeedbackProposer(), sp.train, sp.val, max_metric_calls=200, seed=0, run_dir=None)
    rep = gate(s, sp, pol, found["best_text"])
    assert rep.exit_code == IMPROVED, rep.reasons
    assert rep.test["evolved"] > max(v for k, v in rep.test.items() if k != "evolved")
    assert rep.p_vs_baseline < 0.05
    assert found["best_text"].startswith(s.target.text)


def test_run_gepa_rejects_checkpoint_from_another_split(tmp_path):
    suite = parse_suite(raw())

    def search(seed, budget=None):
        suite.seed = seed
        sp = make_splits(suite)
        return run_gepa(suite, LexicalPolicy(), TermFeedbackProposer(), sp.train, sp.val,
                        max_metric_calls=budget or len(sp.val), seed=seed, run_dir=tmp_path)

    assert search(0, 200)["num_candidates"] > 1
    with pytest.raises(ContractError, match="fresh run_dir"):
        search(1)


def test_run_gepa_rejects_concurrent_search_before_first_checkpoint(tmp_path):
    suite = parse_suite(raw())
    sp = make_splits(suite)
    search = partial(run_gepa, suite, proposer=TermFeedbackProposer(), train=sp.train, val=sp.val,
                     max_metric_calls=len(sp.val), seed=suite.seed, run_dir=tmp_path)

    class OverlappingSearch(LexicalPolicy):
        checked = False

        def decide(self, cards, request):
            # Start the other process during baseline scoring, before GEPA saves state.
            if not self.checked:
                assert not (tmp_path / "gepa_state.bin").exists()
                with pytest.raises(ContractError, match="already running"):
                    pool.submit(search, LexicalPolicy()).result(timeout=30)
                self.checked = True
            return super().decide(cards, request)

    policy = OverlappingSearch()
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        search(policy)
    assert policy.checked
    assert (tmp_path / "gepa_state.bin").is_file()


def test_negative_control_shuffled_labels_never_ships():
    r = raw()
    golds = [e["gold"] for e in r["examples"]]
    random.Random(3).shuffle(golds)
    for e, g in zip(r["examples"], golds):
        e["gold"] = g
    s = parse_suite(r)
    sp = make_splits(s)
    pol = LexicalPolicy()
    found = run_gepa(s, pol, TermFeedbackProposer(), sp.train, sp.val, max_metric_calls=150, seed=0, run_dir=None)
    assert gate(s, sp, pol, found["best_text"]).exit_code == NO_IMPROVEMENT


def test_gate_rejects_unchanged_text_and_alternative_wins():
    s = parse_suite(raw())
    sp = make_splits(s)
    rep = gate(s, sp, LexicalPolicy(), s.target.text)
    assert rep.exit_code == NO_IMPROVEMENT and any("equals baseline" in x for x in rep.reasons)
    # An evolved text identical in effect to the handwritten alternative loses the tie.
    rep = gate(s, sp, LexicalPolicy(), s.alternatives["handwritten"] + " ")
    assert rep.exit_code == NO_IMPROVEMENT and rep.selected_on_val != "evolved"


def test_gate_underpowered_test_split_fails_closed():
    s = parse_suite(raw())
    sp = make_splits(s)
    good = s.target.text + " Covers: grep, occurrence, regex, locate, mention, usage, reference."
    small = Splits(sp.train, sp.val, [e for e in sp.test if e.gold == "search_files"][:4])
    rep = gate(s, small, LexicalPolicy(), good)
    assert rep.exit_code == NO_IMPROVEMENT
    assert any("underpowered" in r or "beat" in r or "val" in r for r in rep.reasons)


class FlakyPolicy(LexicalPolicy):
    name = "flaky"

    def __init__(self):
        self.n = 0

    def decide(self, cards, request):
        self.n += 1
        if self.n == 5:
            raise PolicyError("timeout")
        return super().decide(cards, request)


def test_policy_failure_is_incomplete_not_zero():
    s = parse_suite(raw())
    with pytest.raises(PolicyError):
        gate(s, make_splits(s), FlakyPolicy(), s.target.text + " grep")


def test_prompt_section_kind_runs_through_same_contract():
    r = {
        "target": {"kind": "prompt_section", "name": "MEMORY_GUIDANCE", "label": "memory",
                   "text": "Save durable facts about the user to memory."},
        "labels": {"memory": "", "none": "Ordinary task chatter; nothing to keep."},
        "alternatives": {"hand": "Save durable user preferences and facts to memory."},
        "examples": [{"id": str(i), "request": q, "gold": g} for i, (q, g) in enumerate(
            [("remember I prefer tabs", "memory"), ("my name is Ada, keep that", "memory"),
             ("I always use vim", "memory"), ("note that I live in Paris", "memory"),
             ("what is 2+2", "none"), ("fix this typo", "none"), ("thanks!", "none"),
             ("summarize this paragraph", "none")])],
    }
    s = parse_suite(r)
    rep = gate(s, make_splits(s), LexicalPolicy(), s.target.text + " Covers: prefer, always.")
    assert rep.exit_code in (IMPROVED, NO_IMPROVEMENT) and rep.n_test >= 1


def test_ast_source_extraction(tmp_path):
    src = tmp_path / "tool.py"
    src.write_text(
        'X_SCHEMA = {"name": "x", "function": {"description": "Find " "things.", "parameters": {}}}\n'
        'GUIDE: str = """Be brief."""\nBAD = {"description": f"{1}"}\n'
    )
    assert extract_text(src, "X_SCHEMA") == "Find things."
    assert extract_text(src, "GUIDE") == "Be brief."
    with pytest.raises(SourceError):
        extract_text(src, "BAD")
    with pytest.raises(SourceError):
        extract_text(src, "MISSING")


def test_direct_policy_never_retries_or_credits_a_partial_label():
    from evolution.targets.policy import DirectPolicy
    from types import SimpleNamespace
    from unittest.mock import Mock
    outputs = [SimpleNamespace(text=t, finish_reason="stop", provider_data={"model": "example"}) for t in ("read_file", "read_file or terminal", "", None)]
    outputs.append(SimpleNamespace(text="read_file", finish_reason="length", provider_data={"model": "example"}))
    policy = DirectPolicy(Mock(model="example", side_effect=outputs))
    cards = {"read_file": "Read one path", "terminal": "Run a command"}
    assert policy.decide(cards, "a") == "read_file"
    assert policy.decide(cards, "b") == NO_DECISION
    for request in ("c", "d", "truncated"):
        with pytest.raises(PolicyError):
            policy.decide(cards, request)
    config = policy.lm.call_args.args[0].config
    assert (config.max_tokens, config.temperature) == (24, 0.0)
    assert cli.run([str(EXAMPLE), "--direct"]) == INVALID
    assert cli.run([str(EXAMPLE), "--direct-max-tokens", "1024"]) == INVALID
    assert cli.run([str(EXAMPLE), "--mode", "live", "--direct", "--direct-max-tokens", "0"]) == INVALID


def test_direct_model_identity_uses_wire_not_dspy_fallback(monkeypatch):
    import dspy
    from evolution.targets.policy import DirectPolicy
    from tests.core import openai_fixture as http

    completion = http.completion
    replies = iter(["served-v1", "served-v2", None, "served-v1"])
    monkeypatch.setattr(http, "completion", lambda text, model: {**completion(text), "model": next(replies)})
    with http.OpenAIFixture(lambda body: "read_file") as server:
        lm = dspy.LM("openai/served-v1", api_base=server.base_url, api_key="local", model_type="chat", cache=False, num_retries=0)
        policy = DirectPolicy(lm)
        cards = {"read_file": "Read one path"}
        assert policy.decide(cards, "first") == "read_file"
        for request in ("changed", "missing"):
            with pytest.raises(PolicyError, match="model"):
                policy.decide(cards, request)
        with pytest.raises(PolicyError, match="model"):
            DirectPolicy(lm, served_model="different").decide(cards, "wrong from start")
        assert len(server.requests) == 4


@pytest.mark.parametrize("bad_role", ["task", "reflection"])
def test_live_cli_rejects_wrong_model_before_scoring(tmp_path, monkeypatch, bad_role):
    import dspy
    from tests.core import openai_fixture as http

    original = http.completion
    init = dspy.LM.__init__
    monkeypatch.setattr(http, "completion", lambda text, model: original(
        text, "unexpected" if model == bad_role else model))
    with http.OpenAIFixture(lambda body: http.fields_answer(choice="search_files")) as server:
        def local(self, model, **kwargs):
            init(self, model, api_base=server.base_url, api_key="local", model_type="chat",
                      cache=False, **kwargs)

        monkeypatch.setattr(dspy.LM, "__init__", local)
        out = tmp_path / "out"
        assert cli.run([str(EXAMPLE), "--mode", "live", "--task-model", "openai/task",
                        "--reflection-model", "openai/reflection", "--out", str(out),
                        "--max-metric-calls", "60"]) == INVALID
        assert [req["body"]["model"] for req in server.requests].count(bad_role) == 1
        assert not (out / "report.json").exists()


def test_reflection_budget_reaches_only_proposal_requests(tmp_path, monkeypatch):
    import dspy
    from tests.core import openai_fixture as http

    for args in ([], ['--mode', 'live']):
        assert cli.run([str(EXAMPLE), *args, '--reflection-max-tokens', '0']) == INVALID
    assert cli.run([str(EXAMPLE), '--reflection-max-tokens', '8192']) == INVALID
    init = dspy.LM.__init__
    with http.OpenAIFixture(lambda body: http.fields_answer(choice='search_files')) as server:
        def local(self, model, **kwargs):
            init(self, model, api_base=server.base_url, api_key='local', model_type='chat',
                 cache=False, **kwargs)

        monkeypatch.setattr(dspy.LM, '__init__', local)
        for limit in (4000, 8192):
            out = tmp_path / str(limit)
            start = len(server.requests)
            extra = [] if limit == 4000 else ['--reflection-max-tokens', str(limit)]
            cli.run([str(EXAMPLE), '--mode', 'live', '--task-model', 'openai/task',
                     '--reflection-model', 'openai/reflection', '--out', str(out),
                     '--max-metric-calls', '60', *extra])
            bodies = [r['body'] for r in server.requests[start:]]
            assert {b['max_completion_tokens'] for b in bodies if b['model'] == 'reflection'} == {limit}
            assert all(b.get('max_completion_tokens') != limit for b in bodies if b['model'] == 'task')
            assert json.loads((out / 'report.json').read_text())['reflection_max_tokens'] == limit


def test_cli_offline_exit_codes_and_outputs(tmp_path, capsys):
    out = tmp_path / "run"
    assert cli.run([str(EXAMPLE), "--seed", "0", "--out", str(out)]) == IMPROVED
    doc = json.loads((out / "report.json").read_text())
    assert doc["decision"] == "improved" and (out / "candidate.txt").exists()
    assert (out / "gepa" / "gepa.log").exists()
    assert cli.run([str(EXAMPLE), "--seed", "1", "--out", str(tmp_path / "r1")]) == NO_IMPROVEMENT
    assert not (tmp_path / "r1" / "candidate.txt").exists()
    bad = tmp_path / "bad.json"
    r = raw()
    r["alternatives"] = {}
    bad.write_text(json.dumps(r))
    assert cli.run([str(bad)]) == INVALID
    assert cli.run([str(EXAMPLE), "--mode", "live"]) == INVALID  # models required
    capsys.readouterr()


def test_cli_from_source_overrides_baseline(tmp_path, capsys):
    src = tmp_path / "t.py"
    src.write_text('S_SCHEMA = {"description": "Ripgrep search, use instead of `rg` in terminal."}\n')
    code = cli.run([str(EXAMPLE), "--from-source", f"{src}:S_SCHEMA", "--max-metric-calls", "60"])
    assert code in (IMPROVED, NO_IMPROVEMENT)
    assert '"evolved_text"' in capsys.readouterr().out

def test_invalid_alpha_and_stale_run_are_refused(tmp_path):
    for value in ('nan', '0', '1', 'inf'):
        assert cli.run([str(EXAMPLE), '--alpha', value]) == INVALID
    assert cli.run([str(EXAMPLE), '--out', str(tmp_path)]) == INVALID


def test_repeating_one_train_family_cannot_promote_a_constant_predictor():
    from evolution.targets.contract import DecisionExample

    suite = parse_suite(raw())
    candidate = suite.target.text + " Include symbols."

    class Constant:
        name = "constant"

        def decide(self, cards, request):
            return "search_files" if cards["search_files"] == candidate else "read_file"

    def examples(prefix, count, label, group=""):
        return [DecisionExample(f"{prefix}{i}", f"{prefix} task {i}", label, group) for i in range(count)]

    train = examples("a", 2, "search_files") + examples("b", 8, "read_file", "one-session")
    splits = Splits(train, examples("v", 2, "search_files"), examples("t", 6, "search_files"))
    result = gate(suite, splits, Constant(), candidate)
    assert result.p_vs_baseline < 0.05
    assert result.decision == "no_improvement"
    assert result.test["control:majority"] == 0
    assert result.test["control:group_majority"] == 1


def test_fractional_group_scores_cannot_win_by_rounding():
    from evolution.targets.contract import DecisionExample
    from evolution.targets.gate import group_scores, majority_score
    from evolution.targets.search import Scored

    rows = [DecisionExample(str(i), str(i), "a" if i % 10 == 0 else "b", str(i // 10))
            for i in range(60)]
    labels = [e.gold for e in rows]
    splits = Splits([DecisionExample("train", "a", "a")], [], rows)
    constant = Scored(group_scores(rows, [float(g == "a") for g in labels]), [])
    assert constant.mean == majority_score(splits, labels, grouped=True)


def test_test_set_is_not_spent_on_val_loser_and_pairs_are_clustered():
    from evolution.targets.gate import group_scores
    from evolution.targets.contract import DecisionExample
    examples = [DecisionExample(str(i), str(i), 'x', 'one') for i in range(6)]
    assert group_scores(examples, [1] * 3 + [0] * 3) == [0.5]
    s = parse_suite(raw())
    assert not gate(s, make_splits(s), LexicalPolicy(), s.target.text).test

def test_cli_requires_room_for_one_search_iteration(tmp_path, capsys):
    out = tmp_path / "run"
    args = [str(EXAMPLE), "--out", str(out), "--max-metric-calls"]
    assert cli.run(args + ["43"]) == INVALID
    refusal = json.loads(capsys.readouterr().out)
    assert refusal["decision"] == "invalid" and "--max-metric-calls 44" in refusal["error"]
    assert not out.exists()
    assert cli.run(args + ["44"]) != INVALID
    assert json.loads((out / "report.json").read_text())["search"]["metric_limit"] == 44


@pytest.mark.parametrize("limit", [1, 18, 19, 43, 44, 50, 71, 200])
def test_search_budget_counts_actual_decisions_before_dispatch(limit):
    suite = parse_suite(raw())
    sp = make_splits(suite)
    seen = []

    class Counting(LexicalPolicy):
        def decide(self, cards, request):
            seen.append(request)
            return super().decide(cards, request)

    def search():
        return run_gepa(suite, Counting(), TermFeedbackProposer(), sp.train, sp.val,
                        max_metric_calls=limit, seed=0, run_dir=None)

    if limit < len(sp.val):
        with pytest.raises(ContractError):
            search()
        assert not seen
    else:
        result = search()
        assert len(seen) == result["metric_calls"] <= limit
        assert not set(seen).intersection(e.request for e in sp.test)

@pytest.mark.parametrize('first', ['', 'session-zero'])
def test_relabeling_one_request_as_independent_sessions_cannot_win(first):
    from evolution.targets.contract import DecisionExample

    suite = parse_suite(raw())
    splits = Splits(
        [DecisionExample('t', 'open page', 'read_file')],
        [DecisionExample('v', 'needle validation', 'search_files')],
        [DecisionExample(str(i), 'needle test' + '!' * i, 'search_files',
                         str(i) if i else first) for i in range(10)],
    )
    with pytest.raises(ContractError, match='conflicting groups'):
        gate(suite, splits, LexicalPolicy(), suite.target.text + ' needle')


def _scripted_suite():
    return parse_suite({
        "target": {"kind": "tool_description", "name": "SEARCH", "label": "a", "text": "Baseline card."},
        "labels": {"a": "Baseline card.", "b": "Other card.", "c": "Unused card."},
        "alternatives": {"hand": "Handwritten card."},
        "examples": [{"id": "0", "request": "seed a", "gold": "a"},
                     {"id": "1", "request": "seed b", "gold": "b"}],
    })


class _ByArmPolicy:
    name = "by_arm"

    def __init__(self, baseline_text, alt_text, evolved_text, hits):
        self._arms = {baseline_text: "base", alt_text: "alt", evolved_text: "ev"}
        self._hits = hits

    def decide(self, cards, request):
        arm = self._arms[cards["a"]]
        return "a" if request in self._hits[arm] else "b"


def test_exact_rational_val_tie_goes_to_baseline_without_touching_test():
    from evolution.targets.contract import DecisionExample

    suite = _scripted_suite()
    evolved = "Baseline card. Revised."
    # Five 3-turn groups (15 requests): baseline scores 3 * (1/3) = 1/5, evolved scores 1 * (3/3) = 1/5.
    val = [DecisionExample(f"v{g}_{t}", f"val {g} {t}", "a", f"vg{g}")
           for g in range(5) for t in range(3)]
    test = [DecisionExample(f"t{g}", f"test {g}", "a", f"tg{g}") for g in range(6)]
    train = [DecisionExample("tr", "train row", "b", "trg")]
    policy = _ByArmPolicy(
        suite.target.text, suite.alternatives["hand"], evolved,
        {
            "base": {f"val {g} 0" for g in range(3)},
            "alt": set(),
            "ev": {f"val 0 {t}" for t in range(3)} | {e.request for e in test},
        },
    )
    rep = gate(suite, Splits(train, val, test), policy, evolved)
    assert rep.decision == "no_improvement" and rep.exit_code == NO_IMPROVEMENT
    assert rep.selected_on_val == "baseline"
    assert not rep.test


@pytest.mark.parametrize("tie_target", ["alt", "majority", "group_majority"])
def test_exact_rational_test_ties_cannot_promote_candidate(tie_target):
    from evolution.targets.contract import DecisionExample

    suite = _scripted_suite()
    evolved = "Baseline card. Revised."
    val = [DecisionExample("v0", "val win", "a", "vg0")]
    # Thirteen 3-turn groups (39 requests): evolved scores 6 * (3/3) = 6/13,
    # tied comparator scores 9 * (2/3) = 6/13 (exact rational tie 18/39 == 18/39).
    test = [
        DecisionExample(
            f"t{g}_{t}", f"test {g} {t}",
            "a" if (tie_target == "alt" or (g < 9 and t < 2)) else "b",
            f"tg{g}",
        )
        for g in range(13) for t in range(3)
    ]
    if tie_target == "group_majority":
        # Row majority is 'c' (8 vs 2, scoring 0 on test), while group-weighted majority is 'a' (2 vs 1).
        train = ([DecisionExample(f"tra{i}", f"train a {i}", "a", f"tra{i}") for i in range(2)]
                 + [DecisionExample(f"trc{i}", f"train c {i}", "c", "trc_one") for i in range(8)])
    elif tie_target == "majority":
        train = [DecisionExample("tra0", "train a 0", "a", "tra0")]
    else:
        train = [DecisionExample("trb0", "train b 0", "b", "trb0")]

    ev_hits = {"val win"}
    for g in range(13):
        for t in range(3):
            ex = test[g * 3 + t]
            want_correct = g < 6
            if (ex.gold == "a") == want_correct:
                ev_hits.add(ex.request)
    base_hits = {ex.request for ex in test if ex.gold == "b"}  # 0/39 correct on test
    alt_hits = {f"test {g} {t}" for g in range(9) for t in range(2)} if tie_target == "alt" else base_hits
    policy = _ByArmPolicy(
        suite.target.text, suite.alternatives["hand"], evolved,
        {"base": base_hits, "alt": alt_hits, "ev": ev_hits},
    )
    rep = gate(suite, Splits(train, val, test), policy, evolved)
    assert rep.p_vs_baseline < 0.05
    assert rep.decision == "no_improvement" and rep.exit_code == NO_IMPROVEMENT
    assert json.loads(json.dumps(rep.to_dict()))["decision"] == "no_improvement"


def test_paired_permutation_preserves_equal_fractional_group_steps():
    from evolution.targets.contract import DecisionExample

    suite = _scripted_suite()
    evolved = "Baseline card. Revised."
    train = [DecisionExample("tr", "train b", "b", "trg")]
    val = [DecisionExample("v0", "val win", "a", "vg0")]
    # Six 3-turn conversations: five gains (2/3 -> 3/3, +1/3) and one loss (1/3 -> 0/3, -1/3).
    # All six nonzero differences have equal magnitude 1/3, so exact p = (1 + 6) / 64 = 7/64 > 0.05.
    test = [DecisionExample(f"t{g}_{t}", f"test {g} {t}", "a", f"tg{g}")
            for g in range(6) for t in range(3)]
    base_hits = {f"test {g} {t}" for g in range(5) for t in range(2)} | {"test 5 0"}
    ev_hits = {"val win"} | {f"test {g} {t}" for g in range(5) for t in range(3)}
    policy = _ByArmPolicy(
        suite.target.text, suite.alternatives["hand"], evolved,
        {"base": base_hits, "alt": set(), "ev": ev_hits},
    )
    rep = gate(suite, Splits(train, val, test), policy, evolved)
    assert rep.p_vs_baseline == 7 / 64
    assert rep.decision == "no_improvement" and rep.exit_code == NO_IMPROVEMENT
    assert any("not significant" in r for r in rep.reasons)


def _variant_suite(outcomes, required=("old", "new"), golds=None):
    """outcomes: per scenario {arm: tuple of correct flags by variant}; same mix in every split."""
    from evolution.targets.contract import DecisionExample, Suite, Target

    names, table, parts = list(required or ("old", "new")), {}, []
    for part in ("train", "val", "test"):
        rows = []
        for i, arms in enumerate(outcomes[part] if isinstance(outcomes, dict) else outcomes):
            for j, variant in enumerate(names):
                request = f"{part} scenario {i} {variant}"
                gold = golds(i, j) if golds else f"label{i % 7}"
                table[request] = gold, {arm: flags[j] for arm, flags in arms.items()}
                rows.append(DecisionExample(request, request, gold, f"{part}-{i:02}", variant))
        parts.append(rows)

    class Table:
        name = "table"
        seen = []

        def decide(self, cards, request):
            self.seen.append(request)
            gold, passed = table[request]
            return gold if passed.get(cards["label0"], 0) else NO_DECISION

    suite = Suite(Target("prompt_section", "t", "label0", "baseline"),
                  {f"label{i}": "baseline" if i == 0 else f"card{i}" for i in range(7)},
                  {"alt": "alternative"}, sum(parts, []),
                  required_variants=list(required) if required else None)
    return suite, Splits(*parts), Table()


def _arms(before, after):
    return {"baseline": before, "evolved": after}


BOTH, NEITHER, NEW, OLD = (1, 1), (0, 0), (0, 1), (1, 0)


@pytest.mark.parametrize("cells,default,required", [
    ([_arms(NEITHER, NEW)] * 12 + [_arms(BOTH, NEW)] * 2, "improved", "no_improvement"),  # joint losses
    ([_arms(NEITHER, NEW)] * 12 + [_arms(BOTH, BOTH)] * 2, "improved", "no_improvement"),  # partial only
    ([_arms(OLD, NEW)] * 14, "no_improvement", "no_improvement"),
    ([_arms(NEITHER, BOTH)] * 12 + [_arms(BOTH, BOTH)] * 2, "improved", "improved"),
    ([_arms(NEITHER, NEITHER)] * 12 + [_arms(BOTH, BOTH)] * 2, "no_improvement", "no_improvement"),
])
def test_required_variants_add_a_complete_scenario_gate(cells, default, required):
    suite, splits, policy = _variant_suite(cells, None)
    plain = gate(suite, splits, policy, "evolved")
    assert plain.decision == default
    assert "complete" not in plain.to_dict()
    suite, splits, policy = _variant_suite(cells)
    rep = gate(suite, splits, policy, "evolved")
    assert rep.decision == required, rep.reasons
    assert rep.val == plain.val  # mean arithmetic is untouched
    if required == "improved":
        assert (rep.test, rep.p_vs_baseline) == (plain.test, plain.p_vs_baseline)
        c = rep.to_dict()["complete"]
        assert (c["n_before"], c["n_after"], len(c["gained"]), c["lost"]) == (2, 14, 12, [])
        assert c["p_vs_baseline"] == 2.0 ** -12


def test_mean_stays_mandatory_when_complete_scenarios_rise():
    # Six scenarios go 2/3 -> 3/3 while five go 2/3 -> 0/3: completion alone has p = 1/64.
    cells = [_arms((1, 1, 0), (1, 1, 1))] * 6 + [_arms((1, 1, 0), (0, 0, 0))] * 5
    suite, splits, policy = _variant_suite(cells, ("a", "b", "c"))
    rep = gate(suite, splits, policy, "evolved")
    assert rep.complete["val"]["evolved"] > rep.complete["val"]["baseline"]
    assert rep.selected_on_val == "baseline" and rep.decision == "no_improvement"
    # Same trade on test only, behind a real validation win.
    win = [_arms((0, 0, 0), (1, 1, 1))] * 11
    suite, splits, policy = _variant_suite({"train": win, "val": win, "test": cells}, ("a", "b", "c"))
    rep = gate(suite, splits, policy, "evolved")
    assert rep.complete["p_vs_baseline"] == 1 / 64
    assert not any("complet" in r for r in rep.reasons)
    assert "test: evolved does not beat baseline" in rep.reasons and rep.exit_code == NO_IMPROVEMENT


def test_complete_scenario_checks_apply_on_each_split():
    win = [_arms(NEITHER, BOTH)] * 14
    trade = [_arms(NEITHER, NEW)] * 12 + [_arms(BOTH, NEW)] * 2
    suite, splits, policy = _variant_suite({"train": win, "val": trade, "test": win})
    policy.seen = []
    rep = gate(suite, splits, policy, "evolved")
    assert "val: evolved does not complete more scenarios than baseline" in rep.reasons
    assert rep.test == {} and not any(r.startswith("test") for r in policy.seen)

    suite, splits, policy = _variant_suite({"train": win, "val": win, "test": trade})
    rep = gate(suite, splits, policy, "evolved")
    assert rep.p_vs_baseline < 0.05 and rep.decision == "no_improvement"
    assert "test: evolved does not complete more scenarios than baseline" in rep.reasons
    assert rep.complete["lost"] == ["test-12", "test-13"]


def test_complete_gain_must_itself_be_significant():
    cells = [_arms(NEITHER, NEW)] * 10 + [_arms(NEITHER, BOTH)] * 4
    suite, splits, policy = _variant_suite(cells)
    rep = gate(suite, splits, policy, "evolved")
    assert rep.p_vs_baseline == 2.0 ** -14
    assert rep.reasons == ["test complete-scenario gain not significant (p=0.0625 >= 0.05)"]


@pytest.mark.parametrize("split", ["val", "test"])
def test_alternative_completing_more_scenarios_blocks_promotion(split):
    # Rows: evolved 22/28, alternative 18/28. Complete: evolved 8/14, alternative 9/14.
    cells = [{"evolved": BOTH if i >= 6 else NEW, "alternative": BOTH if i < 9 else NEITHER} for i in range(14)]
    win = [_arms(NEITHER, BOTH)] * 14
    suite, splits, policy = _variant_suite({"train": win, "val": win, "test": win, split: cells})
    rep = gate(suite, splits, policy, "evolved")
    assert rep.selected_on_val == "evolved"
    assert rep.reasons == [f"{split}: evolved does not complete more scenarios than alt:alt"]


def test_constant_label_controls_cover_complete_scenarios():
    # Label a completes 8/20 scenarios; evolved wins on rows but completes only 7.
    def golds(i, j):
        return "label1" if i < 8 else f"label{2 + (i + j) % 5}"
    cells = [_arms(NEITHER, BOTH if i < 7 else NEW) for i in range(20)]
    suite, splits, policy = _variant_suite(cells, golds=golds)
    rep = gate(suite, splits, policy, "evolved")
    assert rep.test["evolved"] > rep.test["control:majority"] == rep.test["control:group_majority"] == 0.4
    assert rep.complete["test"]["control:complete_majority"] == 0.4
    assert rep.reasons == ["test: evolved does not complete more scenarios than control:complete_majority"]


def test_mean_majority_control_still_rejects_a_constant_answer():
    def golds(i, j):
        return "label1" if i < 12 else f"label{2 + (i + j) % 5}"
    cells = [_arms(NEITHER, BOTH if i < 12 else NEITHER) for i in range(20)]
    suite, splits, policy = _variant_suite(cells, golds=golds)
    rep = gate(suite, splits, policy, "evolved")
    assert "test: evolved does not beat the majority-label control" in rep.reasons


def _roster_raw():
    r = raw()
    labels = sorted(r["labels"])
    r["required_variants"] = ["old", "new"]
    r["examples"] = [{"id": f"{i}-{v}", "request": f"scenario {i} {v}", "gold": labels[i % len(labels)],
                      "group": f"g{i}", "variant": v} for i in range(60) for v in ("old", "new")]
    return r


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r["examples"].pop(0), "missing variants"),
    (lambda r: r["examples"][0].update(variant="odl"), "unknown variant"),
    (lambda r: r["examples"][0].pop("variant"), "unknown variant"),
    (lambda r: r["examples"][0].update(variant="new"), "repeated variant"),
    (lambda r: r["examples"][0].update(group="g0-typo"), "missing variants"),
    (lambda r: r["examples"][0].pop("group"), "explicit group"),
    (lambda r: r["examples"][0].update(request=r["examples"][1]["request"]), "identical requests"),
    (lambda r: r.update(required_variants=None), "required_variants"),
    (lambda r: r.update(required_variants=[]), "required_variants"),
    (lambda r: r.update(required_variants=["old"]), "required_variants"),
    (lambda r: r.update(required_variants=["old", "old"]), "required_variants"),
    (lambda r: r.update(required_variants="old"), "required_variants"),
    (lambda r: r.update(required_variants=["old", 1]), "required_variants"),
])
def test_invalid_variant_rosters_fail_before_search(tmp_path, capsys, mutate, msg):
    r = _roster_raw()
    parse_suite(r)
    mutate(r)
    path, out = tmp_path / "suite.json", tmp_path / "out"
    path.write_text(json.dumps(r))
    assert cli.run([str(path), "--out", str(out)]) == INVALID
    assert msg in json.loads(capsys.readouterr().out)["error"]
    assert not out.exists()


@pytest.mark.parametrize("key", ["group", "variant"])
def test_null_is_not_a_scenario_name(key):
    r = _roster_raw()
    original = r["examples"][0][key]
    for row in r["examples"]:
        if row[key] == original:
            row[key] = None
    if key == "variant":
        r["required_variants"][0] = "None"
    with pytest.raises(ContractError, match="must be strings"):
        parse_suite(r)


@pytest.mark.parametrize("omit", [True, False])
def test_gate_requires_original_scenario_membership(omit):
    from dataclasses import replace
    suite, splits, policy = _variant_suite([_arms(NEITHER, BOTH)] * 14)
    if omit:
        del splits.test[:2]
    else:
        a, b = splits.test[0], splits.test[2]
        splits.test[0], splits.test[2] = replace(a, group=b.group), replace(b, group=a.group)
    with pytest.raises(ContractError, match="suite examples"):
        gate(suite, splits, policy, "evolved")
    assert not policy.seen


def test_gate_rechecks_hand_built_rosters():
    suite, splits, policy = _variant_suite([_arms(NEITHER, BOTH)] * 14)
    splits.test.pop()
    with pytest.raises(ContractError, match="missing variants"):
        gate(suite, splits, policy, "evolved")


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("evolved_row", [NEW, BOTH])
def test_cli_search_report_and_promotion_with_required_variants(tmp_path, capsys, monkeypatch, declared, evolved_row):
    r = _roster_raw()
    if not declared:
        del r["required_variants"]  # row variants alone never opt in
    evolved = r["target"]["text"] + " evolved"
    golds = {e["request"]: e["gold"] for e in r["examples"]}

    class ScriptedPolicy:
        name = "scripted"

        def decide(self, cards, request):
            passed = cards[r["target"]["label"]] == evolved and evolved_row[request.endswith("new")]
            return golds[request] if passed else NO_DECISION

    monkeypatch.setattr(cli, "LexicalPolicy", ScriptedPolicy)
    monkeypatch.setattr(cli, "TermFeedbackProposer", lambda: lambda current, rows, suite: evolved)
    path, out = tmp_path / "suite.json", tmp_path / "out"
    path.write_text(json.dumps(r))
    code = cli.run([str(path), "--out", str(out), "--max-metric-calls", "200"])
    doc = json.loads((out / "report.json").read_text())
    assert doc == json.loads(capsys.readouterr().out)
    improves = not declared or evolved_row == BOTH
    assert doc["evolved_text"] == evolved  # real GEPA search chose it from row scores
    assert ("complete" in doc) is declared
    assert code == (IMPROVED if improves else NO_IMPROVEMENT)
    assert (out / "candidate.txt").exists() is improves


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("first", ["joint", "partial"])
def test_search_hands_over_a_complete_candidate_it_already_scored(tmp_path, capsys, monkeypatch, declared, first):
    # partial: 2 of 3 variants everywhere (mean 2/3, none complete); joint: all 3 on half the scenarios.
    r = _roster_raw()
    labels = sorted(r["labels"])
    r["examples"] = [{"id": f"{i}-{v}", "request": f"scenario {i} {v}", "gold": labels[i % len(labels)],
                      "group": f"g{i}", "variant": v} for i in range(80) for v in ("a", "b", "c")]
    r["required_variants"] = ["a", "b", "c"]
    if not declared:
        del r["required_variants"]
    base = r["target"]["text"]
    texts = {k: f"{base} {k}" for k in ("joint", "partial")}
    golds = {e["request"]: e["gold"] for e in r["examples"]}
    order = [texts[first], *(t for k, t in texts.items() if k != first)]
    calls = []

    class ScriptedPolicy:
        name = "scripted"

        def decide(self, cards, request):
            calls.append(request)
            _, i, v = request.split()
            text = cards[r["target"]["label"]]
            ok = int(i) % 4 < 2 if text == texts["joint"] else text == texts["partial"] and v != "c"
            return golds[request] if ok else NO_DECISION

    def proposer():
        count = iter(range(1000))
        return lambda current, rows, suite: order[next(count) % 2]

    monkeypatch.setattr(cli, "LexicalPolicy", ScriptedPolicy)
    monkeypatch.setattr(cli, "TermFeedbackProposer", proposer)
    searched = []
    real_gate = cli._gate
    monkeypatch.setattr(cli, "_gate", lambda *a, **k: (searched.append(len(calls)), real_gate(*a, **k))[1])
    path, out = tmp_path / "suite.json", tmp_path / "out"
    path.write_text(json.dumps(r))
    code = cli.run([str(path), "--out", str(out), "--max-metric-calls", "600"])
    doc = json.loads(capsys.readouterr().out)
    search = doc["search"]
    assert search["num_candidates"] >= 3  # both proposals were fully validated
    assert searched == [search["metric_calls"]]  # selection made no decisions of its own
    if not declared:
        assert doc["evolved_text"] == texts["partial"] and "selected_idx" not in search
        return
    assert search["val_complete"][search["gepa_best_idx"]] == 0
    assert doc["evolved_text"] == texts["joint"]
    assert code == IMPROVED, doc["reasons"]


@pytest.mark.parametrize("rows,gepa_best,expected", [
    ([(0, 0, 0, 0), (1, 0, 1, 1), (1, 1, 0, 0)], 1, 1),  # eligible GEPA pick stays
    ([(0, 0, 0, 0), (1, 0, 1, 0), (1, 1, 0, 0)], 1, 2),  # equal mean, only one completes a scenario
    ([(1, 1, 0, 0), (1, 0, 1, 1), (1, 0, 0, 1)], 1, 1),  # completing no more than the baseline is not enough
    ([(1, 0, 1, 0), (1, 1, 0, 0)], 0, 0),  # complete gain without a mean gain
    ([(0, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 1)], 1, 1),  # exact tie: earliest
    # An eligible incumbent is not displaced even by a tie with more complete scenarios.
    ([(0,) * 6, (1, 1, 1, 0, 1, 0), (1, 1, 1, 1, 0, 0)], 1, 1),
    # The higher mean stays even if another completes more, so no validation pass is given up.
    ([(0,) * 8, (1, 1, 1, 0, 1, 0, 1, 0), (1, 1, 1, 1, 0, 0, 0, 0)], 1, 1),
])
def test_select_complete_only_replaces_picks_the_gate_must_refuse(rows, gepa_best, expected):
    from types import SimpleNamespace

    from evolution.targets.contract import DecisionExample
    from evolution.targets.search import select_complete
    val = [DecisionExample(f"{g}{v}", f"{g} {v}", "x", g, v) for g in ("g1", "g2", "g3", "g4") for v in ("old", "new")][:len(rows[0])]
    result = SimpleNamespace(val_subscores=[dict(enumerate(map(float, r))) for r in rows], best_idx=gepa_best)
    result.candidates = [{"target_text": str(i)} for i in range(len(rows))]
    assert select_complete(result, val)[0] == expected


@pytest.mark.parametrize("rival,expected", [
    ((1, 1, 0, 0, 0, 0, 0, 0), 1),  # GEPA's pick clears the alternative: keep it
    ((1, 1, 1, 1, 0, 0, 0, 0), 2),  # it completes too few; candidate 2 clears both bars
    ((1, 1, 1, 1, 1, 0, 1, 0), 1),  # nobody clears both bars: unchanged choice
])
def test_rivals_apply_the_bar_the_gate_applies(rival, expected):
    from types import SimpleNamespace
    from evolution.targets.search import COMPONENT, _select, select_complete
    _, splits, _ = _variant_suite([_arms(NEITHER, BOTH)] * 4)
    rows = [(0,) * 8, (1, 1, 1, 1, 1, 0, 1, 0), (1, 1, 1, 1, 1, 1, 0, 0)]
    result = SimpleNamespace(best_idx=1, candidates=[{COMPONENT: t} for t in ("base", "one", "two")],
                             val_subscores=[dict(enumerate(r)) for r in rows])
    assert select_complete(result, splits.val)[0] == 1
    assert _select(result, splits.val, [(0,) * 8, rival])[0] == expected


def test_unbeatable_rival_keeps_the_choice_made_against_the_baseline():
    from types import SimpleNamespace
    from evolution.targets.search import COMPONENT, _select, select_complete
    _, splits, _ = _variant_suite([_arms(NEITHER, BOTH)] * 2)
    result = SimpleNamespace(best_idx=1, candidates=[{COMPONENT: t} for t in ("base", "one", "two")],
                             val_subscores=[dict(enumerate(r)) for r in ((0,) * 4, (1, 0, 1, 0), (1, 1, 0, 0))])
    assert _select(result, splits.val, [(1,) * 4])[0] == select_complete(result, splits.val)[0] == 2


@pytest.mark.parametrize("stale", [None, "alternative improves", "candidate degrades"])
def test_cli_gate_repicks_against_alternatives_but_trusts_only_fresh_scores(tmp_path, capsys, monkeypatch, stale):
    # GEPA prefers "wide" on rows, but it completes only what the alternative does; "deep" beats both bars.
    r = _roster_raw()
    r["alternatives"] = {"hand": "Hand card."}
    target = r["target"]["label"]
    other = next(k for k in r["labels"] if k != target)
    base = r["target"]["text"]
    wide, deep = base + " wide", base + " deep"
    golds = {e["request"]: e["gold"] for e in r["examples"]}
    calls = []

    class ScriptedPolicy:
        name = "scripted"

        def decide(self, cards, request):
            calls.append((cards[target], request))
            _, i, v = request.split()
            kind, changed = int(i) % 4, cards[other] == "changed"
            hand = kind < 2 if changed and stale == "alternative improves" else kind == 0
            ok = {wide: kind == 0 or v == "old", "Hand card.": hand,
                  deep: kind < 2 and not (changed and stale == "candidate degrades")}.get(cards[target], False)
            return golds[request] if ok else NO_DECISION

    def proposer():
        order = iter([wide, deep] * 500)
        return lambda current, rows, suite: next(order)

    real_search = cli._search

    def search_then_edit(suite, *args, **kwargs):
        found = real_search(suite, *args, **kwargs)
        assert found[0]["best_text"] == wide and json.dumps(found[0])
        if stale:
            suite.cards[other] = "changed"  # search rows are now out of date
        return found

    monkeypatch.setattr(cli, "LexicalPolicy", ScriptedPolicy)
    monkeypatch.setattr(cli, "TermFeedbackProposer", proposer)
    monkeypatch.setattr(cli, "_search", search_then_edit)
    path, out = tmp_path / "suite.json", tmp_path / "out"
    path.write_text(json.dumps(r))
    code = cli.run([str(path), "--max-metric-calls", "400", "--out", str(out)])
    doc = json.loads(capsys.readouterr().out)
    search = doc["search"]
    after = calls[search["metric_calls"]:]
    assert code == (NO_IMPROVEMENT if stale else IMPROVED), doc["reasons"]
    assert (out / "candidate.txt").exists() is (not stale) and bool(doc["test"]) is (not stale)
    # Each arm is scored exactly once per split it reaches, with no spare candidate evaluated.
    assert len(after) == len(set(after)) == 3 * (doc["n_val"] + (0 if stale else doc["n_test"]))
    if stale != "alternative improves":
        assert doc["evolved_text"] == deep and search["selected_idx"] != search["gepa_best_idx"]


def test_handover_requires_complete_scores_and_a_real_edit():
    from types import SimpleNamespace
    from evolution.targets.search import COMPONENT, select_complete
    _, splits, _ = _variant_suite([_arms(NEITHER, BOTH)] * 2)
    result = SimpleNamespace(best_idx=1, candidates=[{COMPONENT: text} for text in
                             ("Use this", "Use that", "Use\nthis", "Use either")],
                             val_subscores=[dict(enumerate(row)) for row in
                                            [(0, 0, 0, 0), (1, 0, 1, 0), (1, 1, 0, 0), (0, 0, 1, 1)]])
    assert select_complete(result, splits.val)[0] == 3
    del result.val_subscores[3][1]
    assert select_complete(result, splits.val)[0] == 1
