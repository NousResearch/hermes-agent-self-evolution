"""Offline tests for the two-stage sealed code-repair verifier (issue #118).

Deterministic, no model calls. The distinguishing test is
``test_overfit_wins_selection_but_is_rejected_on_confirmation``: a patch that
memorizes the selection set passes stage one (as #128's single sealed set
would accept) and is rejected only by the disjoint confirmation set.
"""

import copy
import json

import pytest

from evolution.code import repair_fixture as fixture
from evolution.code import verified_search as vs
from evolution.code.repair_trace import (
    cache_digest, cache_key, canonical, head, read_source, replay_cache,
    replay_patches, sha256, verify,
)

SALT = "11" * 32


@pytest.fixture()
def env(tmp_path):
    manifest, sealed = vs.seal(seed=2026, salt=SALT)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "tool.py").write_bytes(fixture.BUGGY_SOURCE.encode())
    return {"manifest": manifest, "sealed": sealed, "workspace": workspace,
            "store": tmp_path / "receipts"}


def _search(env, roster=None, budget=20000):
    return vs.search(env["manifest"], env["sealed"], env["workspace"],
                     roster if roster is not None else fixture.roster(), budget=budget)


def _freeze_confirm(env, report, roster=None):
    roster = roster if roster is not None else fixture.roster()
    frozen = vs.freeze(env["manifest"], env["sealed"], report, env["workspace"])
    verdict = vs.confirm(env["manifest"], env["sealed"], frozen, report, env["workspace"],
                         roster, store=env["store"])
    return frozen, verdict


def test_replay_binds_search_order(env):
    report = _search(env)
    frozen, verdict = _freeze_confirm(env, report)
    with pytest.raises(ValueError, match="roster"):
        vs.replay(verdict, env["manifest"], env["sealed"], frozen, report,
                  env["workspace"], _overfit_roster(env)[0], store=env["store"])


def test_seal_beside_tool_rejected_before_search_and_freeze(env):
    report = _search(env)
    (env["workspace"] / "sealed.json").write_bytes(canonical(env["sealed"]))
    with pytest.raises(ValueError, match="workspace"):
        _search(env)
    with pytest.raises(ValueError, match="workspace"):
        vs.freeze(env["manifest"], env["sealed"], report, env["workspace"])


def test_repeat_confirmation_does_not_grade_again(env, monkeypatch):
    report = _search(env)
    _freeze_confirm(env, report)
    check = fixture.check

    def guarded(source, case):
        assert case not in env["sealed"]["confirmation"], "repeated hidden grade"
        return check(source, case)

    monkeypatch.setattr(fixture, "check", guarded)
    with pytest.raises(ValueError, match="already consumed"):
        _freeze_confirm(env, report)


def test_noncanonical_baseline_refused_without_rewriting(env):
    path = env["workspace"] / "tool.py"
    raw = fixture.BUGGY_SOURCE.replace("\n", "\r\n").encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="fixture bug"):
        _search(env)
    assert path.read_bytes() == raw


def test_candidate_crlf_roundtrip(env):
    roster = [{"id": "crlf", "source": fixture.GENERAL_SOURCE.replace("\n", "\r\n")}]
    _freeze_confirm(env, _search(env, roster), roster)


def _overfit_roster(env):
    sel, _ = vs._open(env["manifest"], env["sealed"])
    memorizer = {"id": "memorizer", "source": fixture.overfit_source([*env["manifest"]["visible"], *sel])}
    roster = list(fixture.roster())
    roster.insert(-1, memorizer)
    return roster, memorizer


def test_seal_is_deterministic_and_commits_without_revealing(env):
    again, sealed_again = vs.seal(seed=2026, salt=SALT)
    assert again == env["manifest"] and sealed_again == env["sealed"]
    manifest, sealed = env["manifest"], env["sealed"]
    sel, con = vs._open(manifest, sealed)
    assert manifest["selection"] == {"count": len(sel), "commitment": vs.commitment(SALT, "selection", sel)}
    assert manifest["confirmation"] == {"count": len(con), "commitment": vs.commitment(SALT, "confirmation", con)}
    text = canonical(manifest).decode()
    for case in [*sel, *con]:
        assert case["id"] not in text
        assert canonical([case["total"], case["width"], case["start"]]).decode() not in text
    assert len(sel) + len(con) + len(manifest["visible"]) == manifest["universe_count"]


def test_seal_requires_a_reproduced_failure_and_a_preserved_pass():
    preserved = [c for c in fixture.cases() if fixture.check(fixture.BUGGY_SOURCE, c) is None]
    with pytest.raises(ValueError, match="reproduced failure"):
        vs.seal(seed=1, salt=SALT, visible=preserved[:4])
    with pytest.raises(ValueError, match="reproduced failure"):
        vs.seal(seed=1, salt=SALT, visible=fixture.VISIBLE[:2])


@pytest.mark.parametrize("mutate", [
    lambda m, s: m["selection"].update(commitment="0" * 64),
    lambda m, s: m["confirmation"].update(count=1),
    lambda m, s: s.update(salt="22" * 32),
    lambda m, s: s["selection"][0].update(expected=[-1, -1]),
    lambda m, s: s["confirmation"][0].update(start=999),
    lambda m, s: m["visible"][0].update(start=999),
    lambda m, s: m.update(grader_sha256="0" * 64),
    lambda m, s: m.update(fixture_sha256="0" * 64),
    lambda m, s: s.update(universe=[]),
])
def test_open_rejects_tampered_inputs(env, mutate):
    manifest, sealed = copy.deepcopy(env["manifest"]), copy.deepcopy(env["sealed"])
    mutate(manifest, sealed)
    sealed["manifest_sha256"] = sha256(canonical(manifest))
    with pytest.raises(ValueError):
        vs._open(manifest, sealed)


def test_open_rejects_overlap_even_with_recomputed_commitments(env):
    manifest, sealed = copy.deepcopy(env["manifest"]), copy.deepcopy(env["sealed"])
    stolen = sealed["selection"][0]
    sealed["confirmation"].append(stolen)
    manifest["confirmation"]["count"] += 1
    manifest["confirmation"]["commitment"] = vs.commitment(SALT, "confirmation", sealed["confirmation"])
    sealed["manifest_sha256"] = sha256(canonical(manifest))
    with pytest.raises(ValueError, match="overlap"):
        vs._open(manifest, sealed)


def test_splits_are_pairwise_disjoint_by_id_and_content(env):
    sel, con = vs._open(env["manifest"], env["sealed"])
    groups = [env["manifest"]["visible"], sel, con]
    ids = [c["id"] for g in groups for c in g]
    content = [canonical([c["total"], c["width"], c["start"]]) for g in groups for c in g]
    assert len(ids) == len(set(ids))
    assert len(content) == len(set(content))
    with pytest.raises(ValueError, match="overlap"):
        vs._assert_disjoint(groups[0], groups[1], [groups[1][0]])


def test_confirmation_leak_into_candidate_or_workspace_is_rejected(env):
    _, con = vs._open(env["manifest"], env["sealed"])
    inputs = canonical([con[0]["total"], con[0]["width"], con[0]["start"]]).decode()
    leaky = {"id": "leaky", "source": fixture.GENERAL_SOURCE + f"# {inputs}\n"}
    with pytest.raises(ValueError, match="leaked into candidate"):
        _search(env, [leaky])
    (env["workspace"] / "tool.py").write_text(fixture.BUGGY_SOURCE + f"# {con[0]['id']}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leaked into workspace"):
        _search(env)


def test_freeze_rejects_confirmation_leak_in_cache(env):
    report = _search(env)
    _, con = vs._open(env["manifest"], env["sealed"])
    key = next(iter(report["cache"]))
    report["cache"][key]["reason"] += f" {con[0]['id']}"
    report["cache_sha256"] = cache_digest(report["cache"])
    with pytest.raises(ValueError, match="leaked into frozen"):
        vs.freeze(env["manifest"], env["sealed"], report, env["workspace"])


def test_search_trace_and_cache_carry_no_confirmation_content(env):
    report = _search(env)
    _, con = vs._open(env["manifest"], env["sealed"])
    text = canonical([report["events"], report["cache"], report["rejections"]]).decode()
    for case in con:
        assert case["id"] not in text
    assert read_source(env["workspace"]) == fixture.BUGGY_SOURCE


def test_general_repair_is_accepted_with_a_confirmed_gain(env):
    report = _search(env)
    assert report["status"] == "candidate" and report["winner"]["id"] == "general"
    frozen, verdict = _freeze_confirm(env, report)
    _, con = vs._open(env["manifest"], env["sealed"])
    assert verdict["decision"] == "accept" and verdict["reasons"] == []
    assert verdict["adaptive_pass"] == len(con)
    assert verdict["frozen_pass"] == sum(fixture.check(fixture.BUGGY_SOURCE, c) is None for c in con)
    assert verdict["delta"] > 0 and verdict["regressions"] == 0
    assert verdict["improvements"] == len(con) - verdict["frozen_pass"]
    assert frozen["winner_sha256"] == sha256(fixture.GENERAL_SOURCE.encode())


def test_overfit_wins_selection_but_is_rejected_on_confirmation(env):
    roster, memorizer = _overfit_roster(env)
    sel, con = vs._open(env["manifest"], env["sealed"])
    # Single-stage evidence: the memorizer passes every check that selects it.
    assert all(fixture.check(memorizer["source"], c) is None for c in env["manifest"]["visible"])
    assert all(fixture.check(memorizer["source"], c) is None for c in sel)
    assert any(fixture.check(memorizer["source"], c) is not None for c in con)
    report = _search(env, roster)
    assert report["winner"]["id"] == "memorizer"
    _, verdict = _freeze_confirm(env, report, roster)
    assert verdict["decision"] == "reject"
    assert verdict["adaptive_pass"] == verdict["frozen_pass"]
    assert verdict["delta"] == 0.0
    assert any("confirmation cases fail" in r for r in verdict["reasons"])


def test_frozen_arm_never_adopts_the_patch(env):
    report = _search(env)
    _, verdict = _freeze_confirm(env, report)
    _, con = vs._open(env["manifest"], env["sealed"])
    independent = sum(fixture.check(fixture.BUGGY_SOURCE, c) is None for c in con)
    assert verdict["frozen_pass"] == independent
    assert read_source(env["workspace"]) == fixture.BUGGY_SOURCE


def test_trace_replay_reproduces_patches_and_reverts(env, tmp_path):
    report = _search(env)
    verify(report["events"], report["trace_sha256"])
    fresh = tmp_path / "replay"
    fresh.mkdir()
    (fresh / "tool.py").write_bytes(fixture.BUGGY_SOURCE.encode())
    assert replay_patches(fresh, report["events"], fixture.BUGGY_SOURCE) == sha256(fixture.BUGGY_SOURCE.encode())
    tampered = copy.deepcopy(report["events"])
    apply_event = next(e for e in tampered if e["kind"] == "apply")
    apply_event["source"] = fixture.GENERAL_SOURCE
    with pytest.raises(ValueError):
        verify(tampered, report["trace_sha256"])
    with pytest.raises(ValueError, match="hash"):
        replay_patches(fresh, tampered, fixture.BUGGY_SOURCE)
    (fresh / "tool.py").write_bytes(fixture.GENERAL_SOURCE.encode())
    with pytest.raises(ValueError, match="baseline"):
        replay_patches(fresh, report["events"], fixture.BUGGY_SOURCE)


def test_cache_hit_skips_checks_and_replay_reproduces_rejections(env):
    report = _search(env)
    hits = [e for e in report["events"] if e["kind"] == "cache_hit"]
    assert len(hits) == 1 and hits[0]["candidate"] == "edge_only_again"
    assert report["cache"]
    assert replay_cache(report["cache"], report["contract"], fixture.check) == len(report["cache"])
    for entry in report["cache"].values():
        assert fixture.check(entry["source"], entry["case"]) == entry["reason"]
    with pytest.raises(ValueError, match="contract"):
        replay_cache(report["cache"], "0" * 64, fixture.check)
    bad = copy.deepcopy(report["cache"])
    next(iter(bad.values()))["reason"] = "wrong_lo"
    with pytest.raises(ValueError, match="reproduce"):
        replay_cache(bad, report["contract"], fixture.check)


def test_cache_key_binds_patch_and_contract(env):
    report = _search(env)
    for key, entry in report["cache"].items():
        assert key == cache_key(sha256(entry["source"].encode()), report["contract"])


def test_budget_exhaustion_fails_closed_and_reverts(env):
    report = _search(env, budget=1)
    assert report["status"] == "exhausted" and report["winner"] is None
    assert read_source(env["workspace"]) == fixture.BUGGY_SOURCE
    with pytest.raises(ValueError, match="budget"):
        _search(env, budget=0)


def test_no_solution_and_crashing_candidate_are_rejected(env):
    report = _search(env, [{"id": "noop", "source": fixture.BUGGY_SOURCE}])
    assert report["status"] == "no_solution" and report["winner"] is None
    crash = {"id": "crash", "source": "def window(total, width, start):\n    raise RuntimeError('x')\n"}
    report = _search(env, [crash, {"id": "general", "source": fixture.GENERAL_SOURCE}])
    assert report["rejections"][0]["reason"] == "crash"
    assert report["winner"]["id"] == "general"


def test_uninformative_confirmation_set_is_rejected(tmp_path):
    vids = {c["id"] for c in fixture.VISIBLE}
    preserved = [fixture.make_case(t, w, s) for t in range(5, 9)
                 for w in range(1, t) for s in range(t - w)
                 if fixture.make_case(t, w, s)["id"] not in vids]
    universe = [*fixture.VISIBLE, *preserved]
    manifest, sealed = vs.seal(seed=1, salt=SALT, universe=universe)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "tool.py").write_bytes(fixture.BUGGY_SOURCE.encode())
    report = vs.search(manifest, sealed, workspace, fixture.roster(), budget=20000)
    frozen = vs.freeze(manifest, sealed, report, workspace)
    verdict = vs.confirm(manifest, sealed, frozen, report, workspace, fixture.roster(),
                         store=tmp_path / "store")
    assert verdict["decision"] == "reject"
    assert any("does not distinguish" in r for r in verdict["reasons"])


def test_full_suite_gate_rejects_a_winner_that_breaks_visible_checks(env, monkeypatch):
    report = _search(env)
    target = env["manifest"]["visible"][2]["id"]
    original = fixture.check

    def drift(source, case):
        if case["id"] == target and source == report["winner"]["source"]:
            return "wrong_hi"
        return original(source, case)

    monkeypatch.setattr(fixture, "check", drift)
    frozen = vs.freeze(env["manifest"], env["sealed"], report, env["workspace"])
    verdict = vs.confirm(env["manifest"], env["sealed"], frozen, report, env["workspace"],
                         fixture.roster(), store=env["store"])
    assert verdict["decision"] == "reject"
    assert verdict["visible_failures"] == [target]
    assert verdict["adaptive_pass"] is None


def test_confirmation_is_one_shot_per_freeze(env):
    report = _search(env)
    frozen, verdict = _freeze_confirm(env, report)
    with pytest.raises(ValueError, match="already consumed"):
        vs.confirm(env["manifest"], env["sealed"], frozen, report, env["workspace"],
                   fixture.roster(), store=env["store"])
    assert vs.replay(verdict, env["manifest"], env["sealed"], frozen, report,
                     env["workspace"], fixture.roster(), store=env["store"]) == verdict


def test_replay_requires_an_intact_verdict_and_receipt(env, tmp_path):
    report = _search(env)
    frozen, verdict = _freeze_confirm(env, report)
    args = (env["manifest"], env["sealed"], frozen, report, env["workspace"], fixture.roster())
    edited = dict(verdict, delta=0.999)
    with pytest.raises(ValueError, match="edited"):
        vs.replay(edited, *args, store=env["store"])
    with pytest.raises(ValueError, match="receipt"):
        vs.replay(verdict, *args, store=tmp_path / "empty")
    receipt = vs._receipt_path(env["store"], frozen)
    receipt.write_text(json.dumps({"frozen_sha256": "0" * 64, "verdict_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt"):
        vs.replay(verdict, *args, store=env["store"])


def test_freeze_requires_a_reverted_workspace_and_a_successful_search(env):
    report = _search(env)
    (env["workspace"] / "tool.py").write_bytes(fixture.GENERAL_SOURCE.encode())
    with pytest.raises(ValueError, match="reverted"):
        vs.freeze(env["manifest"], env["sealed"], report, env["workspace"])
    (env["workspace"] / "tool.py").write_bytes(fixture.BUGGY_SOURCE.encode())
    failed = _search(env, [{"id": "noop", "source": fixture.BUGGY_SOURCE}])
    with pytest.raises(ValueError, match="successful search"):
        vs.freeze(env["manifest"], env["sealed"], failed, env["workspace"])


def test_search_requires_the_fixture_baseline_workspace(env):
    (env["workspace"] / "tool.py").write_bytes(fixture.GENERAL_SOURCE.encode())
    with pytest.raises(ValueError, match="fixture bug"):
        _search(env)


def test_trace_head_is_order_sensitive(env):
    report = _search(env)
    reordered = list(reversed(report["events"]))
    assert head(reordered) != report["trace_sha256"]
    with pytest.raises(ValueError):
        verify(reordered, report["trace_sha256"])