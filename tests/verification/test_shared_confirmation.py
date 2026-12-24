import json
import shutil
import sys
from fractions import Fraction as F

import pytest

from evolution.verification.content_placebo import _contrast
from evolution.verification.shared_confirmation import _against, main as shared_main
from tests.verification.test_attempt_ledger import CHILD
from tests.verification.test_content_placebo import ARMS
from tests.verification.test_rival_confirmation import CONFIRM, NAMES, SELECT, Campaign, pin


class Shared(Campaign):
    """Nine confirmation origins by default: the fewest that can reach 1/400."""
    attempts, size = 20, 9

    def seal(self):
        prior = json.loads((self.root / "alpha" / "matched-plan.json").read_text())["scenarios"]
        plan = json.loads((self.root / "alpha" / "confirm.json").read_text())
        names = ["seen", *(f"f{i}" for i in SELECT), *plan["families"]]
        self.origins = {"families": {f: [f"repo-{f}"] for f in names}, "matched_tasks": {t: ["repo-prior"] for t in prior}}
        super().seal()
        self.agree()

    def agree(self, **change):
        path = self.root / "shared-confirmation.json"
        path.write_text(json.dumps({"campaign_sha256": self.pin, "promotion_attempts": self.attempts, **change}))
        self.contract = pin(path)

    def resize(self, n):
        self.size = n
        self.edit(lambda plan: plan.update(families={f"f{i}": {f"t{i}": ["new"]} for i in range(6, 6 + n)}))

    def do(self, cmd, *rest):
        return self.call(shared_main, cmd, self.root, "--contract-sha256", self.contract, *rest)

    def plain(self, cmd):
        return super().do(cmd)

    def ledger(self, cmd, name, stage, *rest):
        if cmd == "new":
            return shared_main(["new", str(self.root), "--contract-sha256", self.contract, "--rival", name])
        return self.do(cmd, "--rival", name, "--stage", stage, *rest)

    def confirm(self, wins, skip=(), worse=()):
        """The learned arm passes `wins` families and every control passes `worse`."""
        for arm in ARMS:
            for i in range(6, 6 + self.size):
                if (arm, i) not in skip:
                    assert self.launch("beta", "confirm", arm, i, i - 6 in (wins if arm == "learned" else worse)) == 0


@pytest.fixture
def camp(tmp_path, capsys):
    camp = Shared(tmp_path / "campaign", capsys)
    camp.resize(9)
    return camp


def pick(camp):
    camp.screen()
    code, got = camp.do("select")
    assert (code, got["winner"], got["cutoff"]) == (0, "beta", "1/400")


def test_nine_steady_gains_pass_and_the_cutoff_is_reported(camp):
    assert camp.do("check")[1]["cutoff"] == "1/400"
    pick(camp)
    camp.confirm(range(9))
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["cutoff"], got["reasons"]) == (0, "content_supported", "1/400", [])
    assert all(c == {"gain_points": 100.0, "p_value": 1 / 512, "shown": True} for c in got["against"].values())
    assert got["against_if_retries_count_against"] == got["against"]


def test_a_tied_origin_drops_out_and_misses_the_cutoff(camp):
    """Eight gains and a tie give 1/256: enough at 5%, not at 1/400."""
    pick(camp)
    camp.confirm(range(8))
    code, got = camp.do("confirm")
    assert (code, got["decision"]) == (1, "hold")
    assert got["against"]["absent"] == {"gain_points": 88.89, "p_value": 1 / 256, "shown": False}


def test_one_weak_control_is_enough_to_hold(camp):
    pick(camp)
    camp.confirm(range(9), skip=[("reminder", 6)])
    camp.launch("beta", "confirm", "reminder", 6, True)
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["reasons"]) == (1, "hold", ["gain over reminder not shown"])


@pytest.mark.parametrize("arm", ["learned", "absent"])
def test_retried_rows_must_pass_the_shared_cutoff_too(camp, arm):
    """Counting the retry against the learned text leaves eight gains, 1/256. The 5% rule would clear this."""
    pick(camp)
    camp.launch("beta", "confirm", arm, 6, mode="crash")
    camp.confirm(range(9))
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["retried_rows"][arm]) == (1, "unknown", 1)
    assert got["against"]["absent"]["shown"] and got["against_if_retries_count_against"]["absent"]["p_value"] == 1 / 256
    assert "gain over absent depends on retried rows" in got["reasons"]


def test_a_retry_that_cannot_matter_does_not_block(camp):
    camp.resize(10)
    pick(camp)
    camp.launch("beta", "confirm", "learned", 6, mode="null")
    camp.confirm(range(10))
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["against_if_retries_count_against"]["absent"]["p_value"]) == (0, "content_supported", 1 / 512)


def test_unscored_rows_show_no_p_values(camp):
    pick(camp)
    camp.launch("beta", "confirm", "learned", 6, mode="crash")
    camp.confirm(range(9), skip=[("learned", 6)])
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["against"]) == (1, "unknown", None)


def test_contract_must_match_before_opening_a_second_rival(camp):
    assert camp.ledger("new", "alpha", "select") == 0
    camp.agree(promotion_attempts=1)
    assert camp.do("check")[0] == 2
    assert camp.ledger("new", "beta", "select") == 2
    assert not (camp.root / "beta" / "select.jsonl").exists()
    camp.agree(promotion_attempts=20)
    assert camp.ledger("new", "beta", "select") == 0


def test_attempts_cannot_change_after_the_first_run(camp):
    old = camp.contract
    assert camp.ledger("new", "alpha", "select") == 0
    camp.agree(promotion_attempts=1)
    assert "another plan" in camp.ledger("run", "alpha", "select", "--arm", "absent", "--task", "t0", "--variant", "new",
                                         "--repeat", 0, "--", "true")[1]
    camp.contract = old
    assert "contract digest" in camp.do("check")[1]


def test_attempts_cannot_change_after_selection_or_a_miss(camp):
    pick(camp)
    camp.confirm(range(8))
    assert camp.do("confirm")[1]["decision"] == "hold"
    camp.agree(promotion_attempts=1)  # 1/256 would pass at 1/20
    assert "another plan" in camp.do("confirm")[1]
    # Selecting again under the new contract, from the old runs, does not help either.
    (camp.root / "selection.json").unlink()
    shutil.move(camp.root / "beta" / "confirm.jsonl", camp.root / "kept")
    assert "another plan" in camp.do("select")[1]


def test_a_miss_cannot_be_read_again_at_five_percent(camp):
    pick(camp)
    camp.confirm(range(8))
    assert camp.do("confirm")[1]["decision"] == "hold"
    assert "another plan" in camp.plain("confirm")[1]
    # Nor by the panel commands that know nothing of a campaign.
    assert "another plan" in Campaign.ledger(camp, "results", "beta", "confirm")[1]
    assert "another plan" in camp.old_scorer("beta", "confirm", {"rows": []})[1]


def test_ordinary_runs_cannot_be_moved_under_a_contract(camp):
    for name in NAMES:
        assert Campaign.ledger(camp, "new", name, "select") == 0
    assert "another plan" in camp.do("select")[1]


def test_a_panel_that_can_never_pass_is_refused_before_any_run(camp):
    camp.resize(8)
    code, err = camp.do("check")
    assert code == 2 and "8 independent origins can never reach p < 1/400" in err
    camp.resize(9)
    camp.origins["families"].update(f6=["a"], f7=["a"])
    Campaign.seal(camp)
    camp.agree()
    assert "8 independent origins" in camp.do("check")[1]


def test_siblings_are_one_origin_in_both_tests(camp):
    camp.resize(10)
    camp.origins["families"].update(f6=["a"], f7=["a"])
    Campaign.seal(camp)
    camp.agree()
    pick(camp)
    camp.launch("beta", "confirm", "learned", 8, mode="null")
    camp.confirm(range(10))
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["independent_units"]) == (1, "unknown", 9)
    assert got["against"]["absent"]["p_value"] == 1 / 512
    assert got["against_if_retries_count_against"]["absent"]["p_value"] == 1 / 256


@pytest.mark.parametrize("value", [0, -1, 10_001, 20.0, True, "20", None])
def test_unusable_counts_are_refused(camp, value):
    camp.agree(promotion_attempts=value)
    code, err = camp.do("check")
    assert code == 2 and "promotion_attempts" in err


def test_extra_fields_and_missing_origins_are_refused(camp):
    camp.agree(note="x")
    assert "contract must hold" in camp.do("check")[1]
    camp.origins = None
    Campaign.seal(camp)
    camp.agree()
    assert "records no origins" in camp.do("check")[1]


def test_minimum_gain_still_applies():
    """Twenty origins, one in ten tasks each: p is tiny, and the plan asks for more points."""
    fams = {i: {10 * i + j: ["v"] for j in range(10)} for i in range(20)}
    score = {(a, 10 * i + j, "v", 0): j < 5 + (a == "learned") for a in ARMS for i in range(20) for j in range(10)}
    for points, shown in ((10, True), (11, False)):
        plan = {"families": fams, "repeats": 1, "min_gain_points": points}
        assert _against(plan, score, [[i] for i in range(20)], F(1, 400))["absent"]["shown"] is shown
        assert _contrast(plan, score, "absent")["shown"] is shown
