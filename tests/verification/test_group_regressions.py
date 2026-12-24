import json
from fractions import Fraction as F

import pytest

from evolution.verification.content_placebo import _contrast
from evolution.verification.group_regressions import _gains, main as group_main, regressions
from tests.verification.test_content_placebo import ARMS
from tests.verification.test_label_sensitivity import files, small
from tests.verification.test_learned_selection import Learned
from tests.verification.test_rival_confirmation import Campaign
from tests.verification.test_shared_confirmation import Shared, pick

TWO = {f"f{i}": {f"t{i}": ["new"], f"t{i + 20}": ["new"]} for i in range(6, 14)}


def ask(camp, digest):
    before = files(camp.root)
    got = camp.call(group_main, camp.root, digest)
    assert files(camp.root) == before
    return got


@pytest.fixture
def camp(tmp_path, capsys):
    """Eight families of two tasks at the ordinary 5% cutoff."""
    camp = Campaign(tmp_path / "campaign", capsys)
    camp.edit(lambda plan: plan.update(families=TWO))
    camp.screen()
    assert camp.do("select")[0] == 0
    return camp


def confirm(camp, lost=(), absent=(), skip=()):
    """The learned text passes every task but `lost`; no skill passes only `absent`."""
    for arm in ARMS:
        for i in (t + n for t in range(6, 14) for n in (0, 20)):
            if (arm, i) not in skip:
                won = i not in lost if arm == "learned" else arm == "absent" and i in absent
                assert camp.launch("beta", "confirm", arm, i, won) == 0


def test_a_supported_pooled_gain_can_hide_a_family_that_got_worse(camp):
    confirm(camp, lost=(13, 33), absent=(13,))
    code, pooled = camp.do("confirm")
    assert (code, pooled["decision"], pooled["against"]["absent"]["gain_points"]) == (0, "content_supported", 81.25)
    code, got = ask(camp, camp.pin)
    assert (code, got["decision"], got["worse_than_no_skill"]) == (1, "group_loss", ["f13"])
    assert got["pooled_gain_points"]["absent"] == 81.25
    assert got["groups"]["f13"] == {"tasks": 2, "gain_points": {"unrelated": 0.0, "reminder": 0.0, "absent": -50.0},
                                    "fewer_passes_than_no_skill": [{"task": "t13", "variant": "new", "learned_passes": 0, "absent_passes": 1}]}


def test_the_same_pooled_gain_without_a_worse_family_is_not_flagged(camp):
    confirm(camp, lost=(6, 7, 8))
    assert camp.do("confirm")[1]["against"]["absent"]["gain_points"] == 81.25
    code, got = ask(camp, camp.pin)
    assert (code, got["decision"], got["worse_than_no_skill"]) == (0, "no_group_loss", [])


def test_a_loss_offset_inside_its_family_is_listed_but_not_flagged(camp):
    confirm(camp, lost=(13,), absent=(13,))
    code, got = ask(camp, camp.pin)
    assert (code, got["groups"]["f13"]["gain_points"]["absent"]) == (0, 0.0)
    assert [x["task"] for x in got["groups"]["f13"]["fewer_passes_than_no_skill"]] == ["t13"]


def test_a_loss_that_depends_on_a_retry_is_unknown(camp):
    camp.launch("beta", "confirm", "absent", 13, mode="crash")
    confirm(camp, lost=(13, 33))
    code, got = ask(camp, camp.pin)
    assert (code, got["confirmation"], got["decision"]) == (1, "content_supported", "unknown")
    assert (got["worse_than_no_skill"], got["worse_if_retries_count_against"]) == ([], ["f13"])


def test_missing_evidence_gives_no_group_figures(camp):
    camp.launch("beta", "confirm", "absent", 13, mode="crash")
    confirm(camp, skip=[("absent", 13)])
    code, got = ask(camp, camp.pin)
    assert (code, got["decision"], got["confirmation"], got["groups"]) == (1, "not_supported", "unknown", None)
    path = camp.root / "beta" / "confirm.jsonl"
    path.write_bytes(b"".join(x for x in path.read_bytes().splitlines(True)[:-2]))  # the last run was never recorded
    code, err = ask(camp, camp.pin)
    assert code == 2 and "exactly the planned runs" in err
    assert "campaign digest" in ask(camp, "0" * 64)[1]


def test_an_unsupported_confirmation_shows_no_families_to_pick_from(camp):
    confirm(camp, lost=range(6, 40))
    code, got = ask(camp, camp.pin)
    assert (code, got["confirmation"], got["groups"], "pooled_gain_points" in got) == (1, "hold", None, False)


def test_learned_only_and_shared_cutoff_campaigns_are_read_under_their_own_rule(tmp_path, capsys):
    learned = Learned(tmp_path / "learned", capsys)
    learned.screen()
    assert learned.do("select")[0] == 0
    learned.fill("beta", "confirm", 6)
    assert ask(learned, learned.contract)[1]["decision"] == "no_group_loss"
    shared = Shared(tmp_path / "shared", capsys)
    shared.resize(12)
    pick(shared)
    shared.confirm(range(11), worse=(11,))  # eleven wins and one loss: 13/4096 passes 5% but not 1/400
    code, got = ask(shared, shared.contract)
    assert (code, got["confirmation"], got["groups"]) == (1, "hold", None)


def test_family_gains_rebuild_the_pooled_gain():
    families = {f"f{i}": {f"f{i}t{j}": ["a", "b"] for j in range(1 + i % 3)} for i in range(7)}
    plan, labels = small(families, repeats=3)
    for n, cell in enumerate(sorted(labels)):
        labels[cell] = n % 5 < 3 if cell[0] == "learned" else n % 7 < 3
    units = [["f0", "f1", "f2"], *([f"f{i}"] for i in range(3, 7))]
    gains = _gains(plan, labels)
    for c in ARMS[1:]:
        rebuilt = sum(sum(gains[f][c] for f in unit) / F(len(unit)) for unit in units) / len(units)
        assert rebuilt == _contrast(plan, labels, c, exact=True, units=units)["gain_points"]


def test_result_does_not_depend_on_how_repeats_are_numbered():
    plan, labels = small({f"f{i}": {f"t{i}": ["a"]} for i in range(5)}, repeats=3)
    labels.update({("learned", "t0", "a", 0): False, ("absent", "t0", "a", 0): True})
    moved = {**labels, ("absent", "t0", "a", 0): False, ("absent", "t0", "a", 2): True}
    assert regressions(plan, labels, set()) == regressions(plan, moved, set())
