import json
import random
import shutil
import sys
from hashlib import sha256

import pytest

from evolution.verification.content_placebo import _contrast
from evolution.verification.learned_selection import learned_mean, main as learned_main
from tests.verification.test_attempt_ledger import CHILD
from tests.verification.test_content_placebo import ARMS, digest
from tests.verification.test_rival_confirmation import CONFIRM, NAMES, SELECT, Campaign, label, pin


class Learned(Campaign):
    def seal(self):
        super().seal()
        path = self.root / "learned-selection.json"
        path.write_text(json.dumps({"campaign_sha256": self.pin, "estimator": "learned_mean"}))
        self.contract = pin(path)

    def do(self, cmd, *rest):
        return self.call(learned_main, cmd, self.root, "--contract-sha256", self.contract, *rest)

    def new(self, name):
        return learned_main(["new", str(self.root), "--contract-sha256", self.contract, "--rival", name])

    def try_learned(self, name, i, won, mode="ok"):
        return self.do("run", "--rival", name, "--task", f"t{i}", "--variant", "new", "--repeat", 0, "--",
                       sys.executable, "-Ic", CHILD, mode, self.ids[name]["learned"], int(won))

    def screen(self, alpha=3, beta=6):
        for name, wins in zip(NAMES, (alpha, beta)):
            assert self.new(name) == 0
            for i in SELECT:
                assert self.try_learned(name, i, i < wins)[0] == 0


@pytest.fixture
def camp(tmp_path, capsys):
    return Learned(tmp_path / "campaign", capsys)


def test_learned_runs_select_and_four_fresh_arms_confirm(camp):
    assert camp.do("check")[0] == 0
    camp.screen()
    code, got = camp.do("select")
    assert (code, got["winner"], got["estimator"], got["learned_points"]) == (0, "beta", "learned_mean", {"alpha": 50.0, "beta": 100.0})
    assert "gain_points" not in got and not (camp.root / "alpha" / "confirm.jsonl").exists()
    camp.fill("beta", "confirm", 6, skip=[("reminder", 11)])
    assert "exactly the planned runs" in camp.do("confirm")[1]
    camp.launch("beta", "confirm", "reminder", 11)
    code, got = camp.do("confirm")
    assert (code, got["decision"], set(got["against"])) == (0, "content_supported", set(ARMS[1:]))
    # The strict scorer of the winner's panel gives the same result.
    assert camp.old_scorer("beta", "confirm")[1]["against"] == got["against"]


def test_lucky_leader_is_held(camp):
    camp.screen()
    camp.do("select")
    camp.fill("beta", "confirm", 1)
    assert camp.do("confirm")[1]["decision"] == "hold"


@pytest.mark.parametrize("arm", ["unrelated", "reminder"])
def test_different_controls_are_refused_before_any_run(camp, arm):
    path = camp.root / "beta" / "texts.json"
    texts = json.loads(path.read_text())
    texts[arm] = texts[arm][:-1] + ("!" if texts[arm][-1] != "!" else "?")
    path.write_text(json.dumps(texts))
    camp.edit(lambda plan: plan["arms"].update({arm: digest(texts[arm])}), ("select", "confirm"), ("beta",))
    assert Campaign.do(camp, "check")[0] == 0  # sound as an ordinary campaign
    assert f"share one {arm} control" in camp.do("check")[1]
    assert camp.new("alpha") == 2 and not list(camp.root.rglob("*.jsonl"))


def test_runs_cannot_move_between_the_two_selection_rules(camp):
    Campaign.screen(camp)
    assert "another plan" in camp.do("select")[1]
    for name in NAMES:
        (camp.root / name / "select.jsonl").unlink()
    camp.screen()
    assert "another plan" in Campaign.do(camp, "select")[1]
    assert camp.launch("alpha", "select", "absent", 0) == 2


def test_contract_is_pinned_before_the_first_run(camp):
    camp.screen()
    path = camp.root / "learned-selection.json"
    path.write_text(path.read_text() + " ")
    assert "contract digest" in camp.do("select")[1]
    camp.contract = pin(path)  # pinning again does not adopt the old runs
    assert "another plan" in camp.do("select")[1]
    path.write_text(json.dumps({"campaign_sha256": camp.pin, "estimator": "gain"}))
    camp.contract = pin(path)
    code, err = camp.do("check")
    assert code == 2 and "estimator" in err


def test_one_run_cannot_count_for_two_rivals(camp):
    camp.screen()
    first, second = (camp.root / n / "select.jsonl" for n in NAMES)
    ids = [json.loads(p.read_bytes().splitlines()[1])["start"] for p in (first, second)]
    second.write_text(second.read_text().replace(ids[1], ids[0]))
    assert "two ledgers" in camp.do("select")[1]


def test_selection_run_cannot_count_in_confirmation(camp):
    camp.screen()
    camp.do("select")
    camp.fill("beta", "confirm", 6)
    old, path = camp.root / "alpha" / "select.jsonl", camp.root / "beta" / "confirm.jsonl"
    ids = [json.loads(p.read_bytes().splitlines()[1])["start"] for p in (old, path)]
    path.write_text(path.read_text().replace(ids[1], ids[0]))
    assert "two ledgers" in camp.do("confirm")[1]


def test_missing_and_unscored_runs_name_no_leader(camp):
    for name in NAMES:
        camp.new(name)
        for i in SELECT[:-1]:
            camp.try_learned(name, i, True)
    assert "exactly the planned learned runs" in camp.do("select")[1]
    camp.try_learned("alpha", 5, True)
    assert camp.try_learned("beta", 5, True, "crash")[0] == 1
    code, got = camp.do("select")
    assert (code, got["decision"], got["winner"], got["unscored_rows"]) == (1, "unknown", None, {"alpha": 0, "beta": 1})
    assert "learned_points" not in got and not (camp.root / "selection.json").exists()
    assert camp.try_learned("beta", 5, True)[0] == 0
    code, got = camp.do("select")
    assert (code, got["winner"], got["retried_rows"]) == (0, "alpha", {"alpha": 0, "beta": 1})  # a tie: first listed


def test_wrong_skill_loaded_is_refused(camp):
    camp.screen()
    path = camp.root / "beta" / "select.jsonl"
    path.write_text(path.read_text().replace(camp.ids["beta"]["learned"], camp.ids["alpha"]["learned"]))
    assert "loaded other skills" in camp.do("select")[1]


def test_changed_selection_record_is_refused(camp):
    camp.screen()
    camp.do("select")
    path = camp.root / "selection.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "winner": "alpha"}))
    camp.fill("beta", "confirm", 6)
    assert "does not follow" in camp.do("confirm")[1]


def test_origins_still_group_siblings_and_refuse_leaks(camp):
    label(camp, f0=["x"], f6=["x"])
    assert "one origin is used in both" in camp.do("check")[1]
    camp.edit(lambda plan: plan["families"].update(s1={"t20": ["new"]}, s2={"t21": ["new"]}), stages=("select",))
    label(camp, f0=["a"])
    camp.origins["families"].update(s1=["a"], s2=["a"])
    camp.seal()
    for name, wins in (("alpha", (0, 20, 21)), ("beta", (1, 2))):  # three siblings against two sources
        camp.new(name)
        for i in (*SELECT, 20, 21):
            camp.try_learned(name, i, i in wins)
    got = camp.do("select")[1]
    assert (got["winner"], got["learned_points"], got["independent_units"]) == ("beta", {"alpha": 16.67, "beta": 33.33}, 6)


def test_equal_control_outcomes_give_the_four_arm_ranking():
    rng = random.Random(163)
    for _ in range(200):
        families = {f"f{i}": {f"t{i}.{j}": ["a", "b"][:rng.randint(1, 2)] for j in range(rng.randint(1, 4))} for i in range(6)}
        plan = {"families": families, "repeats": rng.randint(1, 3), "min_gain_points": 1}
        units = rng.choice([None, [["f0", "f1"], *([f"f{i}"] for i in range(2, 6))]])
        cells = [(t, v, r) for ts in families.values() for t, vs in ts.items() for v in vs for r in range(plan["repeats"])]
        controls = {(a, *c): rng.random() < .5 for a in ARMS[1:] for c in cells}
        learned = [{("learned", *c): rng.random() < .7 for c in cells} for _ in range(4)]
        gains = [min(_contrast(plan, {**controls, **x}, a, exact=True, units=units)["gain_points"] for a in ARMS[1:]) for x in learned]
        means = [learned_mean(plan, x, units) for x in learned]
        assert len({m - g for m, g in zip(means, gains)}) == 1  # one common offset, so the same order and the same ties
