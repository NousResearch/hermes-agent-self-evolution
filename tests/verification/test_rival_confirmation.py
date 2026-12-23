import json
import shutil
import sys
from hashlib import sha256

import pytest

from evolution.verification.attempt_ledger import main as ledger_main
from evolution.verification.cli import main
from evolution.verification.rival_confirmation import main as rival_main
from tests.verification.test_attempt_ledger import CHILD
from tests.verification.test_content_placebo import ARMS, TEXTS, bundle, digest

NAMES = ("alpha", "beta")
SELECT, CONFIRM = range(6), range(6, 12)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


class Campaign:
    def __init__(self, root, capsys):
        self.root, self.capsys, self.ids, self.origins = root, capsys, {}, None
        for name, word in zip(NAMES, ("seventy", "sixty")):
            here = root / name
            here.mkdir(parents=True)
            b = bundle(dict.fromkeys(ARMS, 0))
            texts = {**TEXTS, "learned": TEXTS["learned"].replace("seventy", word)}
            ids = self.ids[name] = {**{a: digest(t) for a, t in texts.items()}, "absent": None}
            b["matched_plan"]["arms"]["candidate"] = b["gate"]["evolved_sha256"] = ids["learned"]
            for row in b["matched_results"]["rows"]:
                if row["arm"] == "candidate":
                    row["artifact_sha256"] = ids["learned"]
            (here / "gate.json").write_text(json.dumps(b["gate"]))
            b["matched_plan"]["gate_sha256"] = pin(here / "gate.json")
            for file, value in (("matched-plan", b["matched_plan"]), ("matched-results", b["matched_results"]), ("texts", texts)):
                (here / f"{file}.json").write_text(json.dumps(value))
            code, out = self.call(main, "matched-baselines", here / "matched-results.json", "--plan", here / "matched-plan.json",
                                  "--plan-sha256", pin(here / "matched-plan.json"), "--gate", here / "gate.json")
            assert code == 0
            (here / "matched.json").write_text(json.dumps(out))
            for stage, families in (("select", SELECT), ("confirm", CONFIRM)):
                plan = {**b["plan"], "arms": ids, "tasks_sha256": digest(stage), "repeats": 1, "attempt_ledger": True,
                        "matched_sha256": pin(here / "matched.json"),
                        "families": {f"f{i}": {f"t{i}": ["new"]} for i in families}}
                (here / f"{stage}.json").write_text(json.dumps(plan))
        self.seal()

    def call(self, entry, *args):
        self.capsys.readouterr()
        code = entry(list(map(str, args)))
        out, err = self.capsys.readouterr()
        return code, json.loads(out) if code < 2 else err

    def seal(self):
        path = self.root / "campaign.json"
        path.write_text(json.dumps({"rivals": [
            {"name": n, **{f"{s}_sha256": pin(self.root / n / f"{s}.json") for s in ("select", "confirm")}} for n in NAMES],
            **({} if self.origins is None else {"origins": self.origins})}))
        self.pin = pin(path)

    def edit(self, change, stages=("confirm",), names=NAMES):
        for name in names:
            for stage in stages:
                path = self.root / name / f"{stage}.json"
                plan = json.loads(path.read_text())
                change(plan)
                path.write_text(json.dumps(plan))
        self.seal()

    def do(self, cmd):
        return self.call(rival_main, cmd, self.root, "--campaign-sha256", self.pin)

    def ledger(self, cmd, name, stage, *rest):
        here = self.root / name
        return self.call(ledger_main, cmd, here / f"{stage}.jsonl", "--plan", here / f"{stage}.json", *rest) \
            if cmd != "new" else ledger_main([cmd, str(here / f"{stage}.jsonl"), "--plan", str(here / f"{stage}.json")])

    def launch(self, name, stage, arm, i, won=False, mode="ok"):
        return self.ledger("run", name, stage, "--arm", arm, "--task", f"t{i}", "--variant", "new", "--repeat", 0, "--",
                           sys.executable, "-Ic", CHILD, mode, self.ids[name][arm] or "", int(won))[0]

    def fill(self, name, stage, wins, skip=()):
        """The learned arm passes its first `wins` families; the controls pass none."""
        for arm in ARMS:
            for n, i in enumerate(SELECT if stage == "select" else CONFIRM):
                if (arm, i) not in skip:
                    assert self.launch(name, stage, arm, i, arm == "learned" and n < wins) == 0

    def screen(self, alpha=3, beta=6):
        for name, wins in zip(NAMES, (alpha, beta)):
            assert self.ledger("new", name, "select") == 0
            self.fill(name, "select", wins)

    def old_scorer(self, name, stage, results=None):
        """The existing command, which knows nothing about the other rival or stage."""
        here = self.root / name
        path = here / f"{stage}-results.json"
        path.write_text(json.dumps(results or self.ledger("results", name, stage)[1]))
        return self.call(main, "content-placebo", path, "--plan", here / f"{stage}.json", "--plan-sha256",
                         pin(here / f"{stage}.json"), "--texts", here / "texts.json", "--matched-plan",
                         here / "matched-plan.json", "--matched", here / "matched.json", "--attempts", here / f"{stage}.jsonl")


@pytest.fixture
def camp(tmp_path, capsys):
    return Campaign(tmp_path / "campaign", capsys)


def test_leader_is_confirmed_on_fresh_families(camp):
    assert camp.do("check") == (0, {"scope": camp.do("check")[1]["scope"], "decision": "ready", "rivals": list(NAMES)})
    camp.screen()
    code, got = camp.do("select")
    assert (code, got["winner"], got["gain_points"]) == (0, "beta", {"alpha": 50.0, "beta": 100.0})
    assert not (camp.root / "alpha" / "confirm.jsonl").exists()
    camp.fill("beta", "confirm", 6)
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["winner"], got["families"]) == (0, "content_supported", "beta", 6)


def test_lucky_leader_is_held_on_fresh_families(camp):
    camp.screen()
    assert camp.old_scorer("beta", "select")[1]["decision"] == "content_supported"  # its own screen would clear it
    camp.do("select")
    camp.fill("beta", "confirm", 1)
    code, got = camp.do("confirm")
    assert (code, got["decision"]) == (1, "hold")


def test_tie_goes_to_the_rival_listed_first(camp):
    camp.screen(6, 6)
    assert camp.do("select")[1]["winner"] == "alpha"


def test_close_gains_are_not_a_tie(camp):
    sizes = (1, 3, 4, 5, 7, 11)
    ids = [[100 + 20 * i + j for j in range(n)] for i, n in enumerate(sizes)]
    families = {f"f{i}": {f"t{t}": ["new"] for t in ts} for i, ts in enumerate(ids)}
    camp.edit(lambda plan: plan.update(families=families), stages=("select",))
    for name, wins in (("alpha", (0, 0, 1, 1, 5, 4)), ("beta", (0, 1, 0, 0, 2, 10))):
        assert camp.ledger("new", name, "select") == 0
        for ts, won in zip(ids, wins):
            for j, task in enumerate(ts):
                for arm in ARMS:
                    assert camp.launch(name, "select", arm, task, arm == "learned" and j < won) == 0
    code, got = camp.do("select")
    assert (code, got["winner"], got["gain_points"]) == (0, "beta", {"alpha": 25.47, "beta": 25.47})


def test_leader_is_ranked_by_its_smallest_gain(camp):
    for name, wins in (("alpha", 6), ("beta", 3)):
        camp.ledger("new", name, "select")
        camp.fill(name, "select", wins, skip=[("reminder", i) for i in SELECT])
        for i in SELECT:
            camp.launch(name, "select", "reminder", i, name == "alpha" and i < 5)
    code, got = camp.do("select")
    assert (code, got["winner"], got["gain_points"]) == (0, "beta", {"alpha": 16.67, "beta": 50.0})


def test_unscored_selection_is_unknown_and_can_resume(camp):
    camp.screen(6, 6)
    path = camp.root / "beta" / "select.jsonl"
    lines = path.read_bytes().splitlines(True)
    path.write_bytes(b"".join(lines[:-1]))  # the last recorder died before its outcome
    code, got = camp.do("select")
    assert (code, got["decision"], got["winner"], got["unscored_rows"]) == (1, "unknown", None, {"alpha": 0, "beta": 1})
    assert "gain_points" not in got and not (camp.root / "selection.json").exists()
    assert camp.launch("beta", "select", "absent", 5) == 0
    code, got = camp.do("select")
    assert (code, got["decision"], got["retried_rows"]["beta"]) == (0, "selected", 1)


def test_unscored_or_retried_confirmation_is_unknown(camp):
    camp.screen()
    camp.do("select")
    assert camp.launch("beta", "confirm", "learned", 6, mode="crash") == 1
    camp.fill("beta", "confirm", 5, skip=[("learned", 6)])
    assert camp.do("confirm")[1]["reasons"] == ["unscored rows"]
    assert camp.launch("beta", "confirm", "learned", 6, True) == 0
    code, got = camp.do("confirm")
    assert (code, got["decision"], got["retried_rows"]["learned"], got["unfinished_attempts"]["learned"]) == (1, "unknown", 1, 1)


def test_unfinished_stages_show_no_scores(camp):
    camp.ledger("new", "alpha", "select")
    camp.ledger("new", "beta", "select")
    camp.fill("alpha", "select", 6)
    assert "exactly the planned runs" in camp.do("select")[1]
    camp.fill("beta", "select", 3)
    camp.do("select")
    camp.fill("alpha", "confirm", 6, skip=[("absent", 11)])
    assert "exactly the planned runs" in camp.do("confirm")[1]


def rename(old, new):
    def change(plan):
        plan["families"] = {new if f == old else f: t for f, t in plan["families"].items()}
    return change


def test_same_family_passes_the_old_scorer_but_not_the_campaign(camp):
    camp.edit(rename("f6", "f0"))
    assert "selection family" in camp.do("check")[1]
    camp.ledger("new", "beta", "confirm")
    camp.fill("beta", "confirm", 6)
    assert camp.old_scorer("beta", "confirm")[0] == 0


def test_swapped_winner_passes_the_old_scorer_but_not_the_campaign(camp):
    camp.screen()
    camp.do("select")
    camp.ledger("new", "alpha", "confirm")
    camp.fill("alpha", "confirm", 6)
    assert camp.old_scorer("alpha", "confirm")[0] == 0
    camp.fill("beta", "confirm", 6)
    assert "alpha: confirmation was already started" in camp.do("confirm")[1]
    path = camp.root / "selection.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "winner": "alpha"}))
    shutil.move(camp.root / "beta" / "confirm.jsonl", camp.root / "beta" / "hidden")
    assert "does not follow" in camp.do("confirm")[1]


def test_confirmation_cannot_start_before_or_restart_after_selection(camp):
    camp.screen()
    camp.ledger("new", "alpha", "confirm")
    assert "already started" in camp.do("select")[1]
    (camp.root / "alpha" / "confirm.jsonl").unlink()
    assert "No such file" in camp.do("confirm")[1]
    assert camp.do("select")[0] == 0
    (camp.root / "beta" / "confirm.jsonl").unlink()
    assert "already selected" in camp.do("select")[1]


def test_dropped_retry_is_refused(camp):
    camp.screen(6, 3)
    camp.do("select")
    camp.launch("alpha", "confirm", "learned", 6, mode="null")
    camp.fill("alpha", "confirm", 6)
    path = camp.root / "alpha" / "confirm.jsonl"
    lines = path.read_bytes().splitlines(True)
    path.write_bytes(b"".join(lines[:1] + lines[3:]))
    assert "missing or moved" in camp.do("confirm")[1]


def test_one_run_cannot_count_in_two_ledgers(camp):
    camp.screen()
    first, second = (camp.root / n / "select.jsonl" for n in NAMES)
    ids = [json.loads(p.read_bytes().splitlines()[1])["start"] for p in (first, second)]
    second.write_text(second.read_text().replace(ids[1], ids[0]))
    assert "two ledgers" in camp.do("select")[1]


def put(**change):
    return lambda plan: plan.update(change)


def reuse_task(plan):
    plan["families"]["f6"] = {"t0": ["new"]}


@pytest.mark.parametrize("change, names, stages, why", [
    (reuse_task, NAMES, ("confirm",), "selection task"),
    (put(tasks_sha256=digest("select")), NAMES, ("confirm",), "one task set"),
    (put(base_sha256="4" * 64), NAMES, ("confirm",), "more than their tasks"),
    (put(max_requests=40), NAMES, ("confirm",), "more than their tasks"),
    (put(min_gain_points=1), NAMES, ("confirm",), "more than their tasks"),
    (put(learned_from=["other"]), NAMES, ("confirm",), "more than their tasks"),
    (put(settings_sha256="4" * 64), NAMES, ("confirm",), "another grader or settings"),
    (put(max_attempts=5), ("beta",), ("select", "confirm"), "share the select panel"),
    (rename("f6", "f99"), ("beta",), ("confirm",), "share the confirm panel"),
    (put(learned_from=["f7"]), NAMES, ("select", "confirm"), "used for learning"),
    (put(matched_sha256="4" * 64), ("beta",), ("select", "confirm"), "matched report digest"),
    (lambda plan: plan.pop("attempt_ledger"), NAMES, ("select", "confirm"), "must set attempt_ledger"),
])
def test_unsound_plans_are_refused_before_any_run(camp, change, names, stages, why):
    camp.edit(change, stages, names)
    code, err = camp.do("check")
    assert code == 2 and why in err


def test_campaign_and_rivals_are_pinned(camp):
    path = camp.root / "beta" / "confirm.json"
    path.write_text(path.read_text() + " ")
    assert "confirm plan digest" in camp.do("check")[1]
    camp.seal()
    assert camp.do("check")[0] == 0
    camp.pin = "0" * 64
    assert "campaign digest" in camp.do("check")[1]
    shutil.rmtree(camp.root / "beta")
    shutil.copytree(camp.root / "alpha", camp.root / "beta")
    camp.seal()
    assert "same skill" in camp.do("check")[1]


def test_rival_that_failed_matched_baselines_is_refused(camp):
    here = camp.root / "beta" / "matched.json"
    here.write_text(json.dumps({**json.loads(here.read_text()), "decision": "hold"}))
    camp.edit(put(matched_sha256=pin(here)), ("select", "confirm"), ("beta",))
    assert "did not clear" in camp.do("check")[1]


def test_matched_plan_changed_after_its_report_is_refused(camp):
    path = camp.root / "beta" / "matched-plan.json"
    path.write_text(path.read_text() + " ")
    assert "matched report used another plan" in camp.do("check")[1]


def label(camp, **shared):
    """Give every family its own origin, except those named in `shared`."""
    prior = json.loads((camp.root / "alpha" / "matched-plan.json").read_text())["scenarios"]
    names = ["seen", *(f"f{i}" for i in (*SELECT, *CONFIRM))]
    camp.origins = {"families": {f: shared.get(f, [f"repo-{f}"]) for f in names},
                    "matched_tasks": {t: ["repo-prior"] for t in prior}}
    camp.seal()


def test_unrelated_origins_change_no_score(camp):
    camp.screen()
    before = camp.do("select")[1]
    camp.fill("beta", "confirm", 6)
    old = camp.do("confirm")[1]
    assert "independent_units" not in {**before, **old}
    label(camp)
    (camp.root / "selection.json").unlink()
    shutil.move(camp.root / "beta" / "confirm.jsonl", camp.root / "kept")
    assert camp.do("check")[1]["independent_units"] == {"select": 6, "confirm": 6}
    after = camp.do("select")[1]
    shutil.move(camp.root / "kept", camp.root / "beta" / "confirm.jsonl")
    new = camp.do("confirm")[1]
    for a, b in ((before, after), (old, new)):
        assert b.pop("independent_units") == 6
        moved = {"campaign_sha256", "selection_sha256"}
        assert {k: v for k, v in a.items() if k not in moved} == {k: v for k, v in b.items() if k not in moved}


def test_missing_origins_are_reported_as_unchecked(camp):
    assert camp.do("check")[0] == 0
    rival_main(["check", str(camp.root), "--campaign-sha256", camp.pin])
    assert "no origins recorded" in camp.capsys.readouterr().err
    label(camp)
    rival_main(["check", str(camp.root), "--campaign-sha256", camp.pin])
    assert camp.capsys.readouterr().err == ""


@pytest.mark.parametrize("shared", [
    {"f0": ["repo-x"], "f6": ["repo-x"]}, {"f0": ["repo-x", "repo-f7"]},
    {"seen": ["repo-f3"]}, {"seen": ["repo-f9"]}, {"f2": ["repo-prior"]}, {"f8": ["repo-prior"]}])
def test_origin_used_in_two_stages_is_refused_before_any_run(camp, shared):
    assert camp.do("check")[0] == 0  # names alone show nothing
    label(camp, **shared)
    code, err = camp.do("check")
    assert code == 2 and "one origin is used in both" in err


@pytest.mark.parametrize("a, b, c", [(["a"], ["a", "b"], ["b"]), (["a"], ["b"], ["a", "b"])])
def test_siblings_count_once(camp, a, b, c):
    """Seven families, five sources: the three siblings contribute one source mean, not three votes."""
    camp.edit(lambda plan: plan["families"].update(f12={"t12": ["new"]}))
    label(camp, f6=a, f7=b, f8=c)
    camp.origins["families"]["f12"] = ["repo-f12"]
    camp.seal()
    assert camp.do("check")[1]["independent_units"] == {"select": 6, "confirm": 5}
    camp.screen()
    camp.do("select")
    for arm in ARMS:
        for i in (*CONFIRM, 12):
            assert camp.launch("beta", "confirm", arm, i, arm == "learned" and i not in (6, 9)) == 0
    code, got = camp.do("confirm")
    # Units: (0+1+1)/3, 0, 1, 1, 1. By family it would be 5/7 with p = 1/32.
    assert got["against"]["absent"] == {"gain_points": 73.33, "p_value": 0.0625, "shown": False}
    assert (code, got["decision"], got["families"], got["independent_units"]) == (1, "hold", 7, 5)
    assert camp.old_scorer("beta", "confirm")[1]["against"]["absent"] == {"gain_points": 71.43, "p_value": 0.03125, "shown": True}


def test_siblings_are_one_unit_in_the_retry_check(camp):
    camp.edit(lambda plan: plan["families"].update(f12={"t12": ["new"]}))
    label(camp, f6=["a"], f7=["a"])
    camp.origins["families"]["f12"] = ["repo-f12"]
    camp.seal()
    camp.screen()
    camp.do("select")
    camp.launch("beta", "confirm", "learned", 8, mode="null")
    camp.fill("beta", "confirm", 6)
    for arm in ARMS:
        camp.launch("beta", "confirm", arm, 12, False)
    code, got = camp.do("confirm")
    # Five winning units reach 1/32; losing the retried one leaves 1/16. Six winning families would leave 1/32.
    assert (code, got["decision"], got["independent_units"]) == (1, "unknown", 6)
    assert camp.old_scorer("beta", "confirm")[0] == 0


def test_siblings_do_not_choose_the_leader(camp):
    camp.edit(lambda plan: plan["families"].update(s1={"t20": ["new"]}, s2={"t21": ["new"]}), stages=("select",))
    label(camp, f0=["a"])
    camp.origins["families"].update(s1=["a"], s2=["a"])
    camp.seal()
    for name, wins in (("alpha", (0, 20, 21)), ("beta", (1, 2))):  # three siblings against two sources
        camp.ledger("new", name, "select")
        for arm in ARMS:
            for i in (*SELECT, 20, 21):
                camp.launch(name, "select", arm, i, arm == "learned" and i in wins)
    got = camp.do("select")[1]
    assert (got["winner"], got["gain_points"], got["independent_units"]) == ("beta", {"alpha": 16.67, "beta": 33.33}, 6)


def test_too_few_independent_origins_is_refused(camp):
    label(camp, f6=["a"], f7=["a", "b"], f8=["b"])
    assert "confirm: 4 independent origin groups" in camp.do("check")[1]


def without(kind, name):
    return lambda o: o[kind].pop(name)


@pytest.mark.parametrize("change, why", [
    (without("families", "f0"), "exactly"), (without("families", "f11"), "exactly"), (without("families", "seen"), "exactly"),
    (lambda o: o["matched_tasks"].popitem(), "exactly"), (lambda o: o["families"].update(typo=["a"]), "exactly"),
    (lambda o: o["families"].update(f0=[]), "f0 needs"), (lambda o: o["families"].update(f0="repo"), "f0 needs"),
    (lambda o: o["families"].update(f0=["Repo-f6"]), "f0 needs"), (lambda o: o["families"].update(f0=["repo-f6 "]), "f0 needs"),
    (lambda o: o["families"].update(f0=["a", "a"]), "f0 needs"), (lambda o: o.pop("matched_tasks"), "must label"),
    (lambda o: o.clear(), "must label"),
])
def test_incomplete_origins_are_refused(camp, change, why):
    label(camp)
    change(camp.origins)
    camp.seal()
    code, err = camp.do("check")
    assert code == 2 and why in err


def test_null_origins_do_not_count_as_absent(camp):
    path = camp.root / "campaign.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "origins": None}))
    camp.pin = pin(path)
    assert "must label" in camp.do("check")[1]


def test_origins_cannot_change_after_the_campaign_is_pinned(camp):
    label(camp)
    old = camp.pin
    label(camp, f6=["a"], f7=["a"])
    camp.pin = old
    assert "campaign digest" in camp.do("check")[1]
