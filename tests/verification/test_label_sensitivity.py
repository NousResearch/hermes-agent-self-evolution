import json
from fractions import Fraction as F
from itertools import combinations

import pytest

from evolution.verification import label_sensitivity
from evolution.verification.label_sensitivity import main as sensitivity_main, sensitivity
from evolution.verification.shared_confirmation import _against
from tests.verification.test_content_placebo import ARMS
from tests.verification.test_learned_selection import Learned
from tests.verification.test_rival_confirmation import CONFIRM, Campaign
from tests.verification.test_shared_confirmation import Shared, pick


def files(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def ask(camp, digest):
    before = files(camp.root)
    got = camp.call(sensitivity_main, camp.root, digest)
    assert files(camp.root) == before
    return got


@pytest.fixture
def camp(tmp_path, capsys):
    camp = Shared(tmp_path / "campaign", capsys)
    camp.resize(9)
    return camp


@pytest.mark.parametrize("origins, changes", [(9, 1), (10, 2), (11, 2)])
def test_shared_cutoff_sets_the_number(camp, origins, changes):
    """Nine gains are the fewest that reach 1/400. With eleven, two labels turn one origin into a loss: 12/2048."""
    camp.resize(origins)
    pick(camp)
    camp.confirm(range(origins))
    code, got = ask(camp, camp.contract)
    assert (code, got["decision"], got["changes"], got["cutoff"]) == (0, "content_supported", changes, "1/400")
    assert len(got["example"]) == changes and got["labels"] == 4 * origins


def test_flipping_the_example_in_a_new_ledger_loses_the_support(camp):
    camp.resize(10)
    pick(camp)
    camp.confirm(range(10))
    example = ask(camp, camp.contract)[1]["example"]
    path = camp.root / "beta" / "confirm.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    cell = {x["start"]: x for x in lines if "start" in x}
    for n in (1, 2):
        wrong = [tuple(x[k] for k in ("arm", "task")) for x in example[:n]]
        path.write_text("".join(json.dumps({**x, "passed": not x["passed"]} if "end" in x and
                                           (cell[x["end"]]["arm"], cell[x["end"]]["task"]) in wrong else x) + "\n" for x in lines))
        assert camp.do("confirm")[0] == n - 1


def test_a_retried_row_already_counts_against_the_learned_text(camp):
    camp.resize(10)
    pick(camp)
    camp.launch("beta", "confirm", "learned", 6, mode="null")
    camp.confirm(range(10))
    code, got = ask(camp, camp.contract)
    assert (code, got["changes"]) == (0, 1)
    assert (got["example"][0]["arm"], got["example"][0]["task"]) != ("learned", "t6")


def test_unfinished_and_unsupported_confirmations_get_no_number(camp):
    pick(camp)
    camp.launch("beta", "confirm", "learned", 6, mode="crash")
    camp.confirm(range(9), skip=[("learned", 6)])
    code, got = ask(camp, camp.contract)
    assert (code, got["decision"], got["changes"], "example" in got) == (1, "unknown", None, False)
    camp.launch("beta", "confirm", "learned", 6, False)
    code, got = ask(camp, camp.contract)
    assert (code, got["decision"], got["changes"], "example" in got) == (1, "hold", None, False)


def test_wrong_digest_missing_selection_and_missing_rows_are_refused(camp):
    assert "campaign digest" in ask(camp, "0" * 64)[1]
    assert ask(camp, camp.contract)[0] == 2  # nothing selected yet
    pick(camp)
    camp.confirm(range(9), skip=[("absent", 7)])
    assert "exactly the planned runs" in ask(camp, camp.contract)[1]


def test_ordinary_and_learned_only_campaigns_use_five_percent(tmp_path, capsys):
    plain, learned = Campaign(tmp_path / "plain", capsys), Learned(tmp_path / "learned", capsys)
    for camp, digest in ((plain, plain.pin), (learned, learned.contract)):
        camp.screen()
        assert camp.do("select")[0] == 0
        camp.fill("beta", "confirm", 6)
        code, got = ask(camp, digest)
        assert (code, got["changes"], got["cutoff"]) == (0, 2, "0.05")  # six gains; four of five needed are 1/16


def small(families, repeats=1, points=10, learned=1, control=0):
    plan = {"families": families, "repeats": repeats, "min_gain_points": points}
    return plan, {(a, t, v, r): bool(learned if a == "learned" else control)
                  for a in ARMS for ts in families.values() for t, vs in ts.items() for v in vs for r in range(repeats)}


def test_a_control_repeat_needs_all_its_variants_and_siblings_share_one_origin():
    plan, labels = small({f"f{i}": {f"t{i}": ["a", "b"]} for i in range(6)})
    units = [["f0", "f1"], *([f"f{i}"] for i in range(2, 6))]
    # Five origins, all needed: one failed variant of the learned text is enough where a control would need two.
    got = sensitivity(plan, labels, set(), units, F(1, 20))
    assert (got["changes"], got["example"][0]["arm"]) == (1, "learned")
    assert got["example"][0]["task"] not in ("t0", "t1")
    labels.update({k: True for k in labels if k[0] == "absent" and k[2] == "a"})
    assert sensitivity(plan, labels, set(), units, F(1, 20))["changes"] == 1


def test_minimum_gain_can_be_what_breaks_first():
    plan, labels = small({f"f{i}": {f"t{i}": ["v"]} for i in range(12)}, points=90)
    assert sensitivity(plan, labels, set(), None, F(1, 20))["changes"] == 2


@pytest.mark.parametrize("grid", [None, 1])
def test_matches_enumeration_on_uneven_panels(monkeypatch, grid):
    """With a grid of one step nearly every lead is rounded. That may cost the number, never make it wrong."""
    if grid:
        monkeypatch.setattr(label_sensitivity, "GRID", grid)
    families = {f"f{i}": {f"f{i}t{j}": ["a", "b"][:1 + (i == 1)] for j in range(1 + i % 2)} for i in range(6)}
    plan, labels = small(families)
    shown = lambda s: all(x["shown"] for x in _against(plan, s, [[f] for f in families], F(1, 20)).values())
    for lost in ((), ("f1t0",), ("f3t1",), ("f5t0", "f1t1")):
        for retried in (set(), {("absent", "f3t0", "a", 0)}):
            now = {k: v and not (k[0] == "learned" and k[1] in lost) for k, v in labels.items()}
            worst = {k: k[0] != "learned" if k in retried else v for k, v in now.items()}
            if not shown(worst):
                continue
            brute = next(n for n in range(1, 5) for some in combinations(worst.keys() - retried, n)
                         if not shown({**worst, **{k: not worst[k] for k in some}}))
            got = sensitivity(plan, now, retried, None, F(1, 20))
            assert got["at_least"] <= brute <= got["at_most"]
            assert grid or got["changes"] == brute


def test_bounds_instead_of_a_number_when_the_search_stops_or_p_is_sampled():
    plan, labels = small({f"f{i}": {f"t{i}": ["v"]} for i in range(12)})
    true = sensitivity(plan, labels, set(), None, F(1, 20))["changes"]
    got = sensitivity(plan, labels, set(), None, F(1, 20), width=0)
    assert got["changes"] is None and got["at_least"] <= true < got["at_most"]
    plan, labels = small({f"f{i}": {f"t{i}": ["v"]} for i in range(25)})
    got = sensitivity(plan, labels, set(), None, F(1, 20))
    assert (got["changes"], got["at_least"], got["at_most"]) == (None, 1, 23)


@pytest.mark.parametrize("sizes,wins", [
    ([1,3,4,5,7,9,11,13,8], [1,3,1,1,2,6,3,10,8]),
    ([1,3,4,5,7,9,11,13,8,6], [1,1,3,4,1,2,7,10,2,1]),
])
def test_rounding_cannot_hide_an_exact_small_panel(sizes, wins):
    # On the nine-origin panel two changes reach 25 of 512 subsets, not the required 26.
    plan, labels = small({f"f{i}": {f"{i}:{j}": ["v"] for j in range(s)} for i, s in enumerate(sizes)})
    for key in labels:
        i, j = map(int, key[1].split(":"))
        labels[key] = key[0] == "learned" and j < wins[i]
    got = sensitivity(plan, labels, set(), None, F(1, 20))
    assert got["changes"] == got["at_least"] == got["at_most"] == 3


def test_a_large_panel_that_survives_many_changes_still_gets_a_number():
    """Sixteen origins, two tasks each, three repeats."""
    plan, labels = small({f"f{i}": {f"f{i}t{j}": ["v"] for j in range(2)} for i in range(16)}, repeats=3)
    got = sensitivity(plan, labels, set(), None, F(1, 100))
    assert got["changes"] == got["at_least"] == got["at_most"] == len(got["example"]) == 36
