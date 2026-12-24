import json
import os
import random
import shutil
import sys
from pathlib import Path

import pytest

from evolution.verification.campaign_usage import main as usage_main
from tests.verification.test_content_placebo import ARMS
from tests.verification.test_learned_selection import Learned
from tests.verification.test_rival_confirmation import CONFIRM, NAMES, SELECT, Campaign
from tests.verification.test_shared_confirmation import Shared

KINDS = ("ordinary", "learned", "shared")
SAVED = ("ok", "null", "badexit", "over")
# Writes the true request count to its own log first, then answers or dies as a real runner might.
CHILD = """import json,os,signal,sys
log,mode,skill,won,n=sys.argv[1:]
with open(log,'a') as f: f.write(json.dumps({'run':os.environ['ATTEMPT_RUN'],'requests':int(n),'mode':mode})+'\\n')
if mode=='crash': sys.exit(3)
if mode=='junk': print('oops'); sys.exit()
if mode=='kill': os.kill(os.getppid(),signal.SIGKILL); sys.exit()
print(json.dumps(dict(loaded=[skill] if skill else [],base_sha256='e'*64,settings_sha256='c'*64,requests=int(n),passed=None if mode=='null' else won=='1')))
sys.exit(mode=='badexit')"""


class SmallShared(Shared):
    attempts, size = 2, 6


class Site:
    """Campaigns that share one log of what was really launched."""
    def __init__(self, tmp, capsys):
        self.tmp, self.capsys, self.log = tmp, capsys, tmp / "truth.jsonl"

    def campaign(self, kind, name="one", first=6):
        c = {"ordinary": Campaign, "learned": Learned, "shared": SmallShared}[kind](self.tmp / name, self.capsys)
        c.kind = kind
        c.tasks = range(first, first + 6)
        c.edit(lambda p: p.update(max_attempts=3), ("select", "confirm"))
        if first != 6:
            c.edit(lambda p: p.update(families={f"f{i}": {f"t{i}": ["new"]} for i in c.tasks}))
        return c

    def key(self, c):
        return c.pin if c.kind == "ordinary" else c.contract

    def run(self, c, name, stage, arm, i, mode="ok", won=False, n=5):
        tail = ["--task", f"t{i}", "--variant", "new", "--repeat", 0, "--", sys.executable, "-Ic", CHILD, self.log, mode,
                c.ids[name][arm] or "", int(won), n]
        if c.kind == "learned" and stage == "select":
            cmd = ["learned_selection", "run", c.root, "--contract-sha256", c.contract, "--rival", name]
        elif c.kind == "shared":
            cmd = ["shared_confirmation", "run", c.root, "--contract-sha256", c.contract, "--rival", name, "--stage", stage, "--arm", arm]
        else:
            here = c.root / name
            cmd = ["attempt_ledger", "run", here / f"{stage}.jsonl", "--plan", here / f"{stage}.json", "--arm", arm]
        args = list(map(str, [sys.executable, "-B", "-m", f"evolution.verification.{cmd[0]}", *cmd[1:], *tail]))
        code = os.spawnve(os.P_WAIT, sys.executable, args, {**os.environ, "PYTHONPATH": os.getcwd()})
        self.capsys.readouterr()
        assert code == {"crash": 1, "junk": 1, "kill": -9}.get(mode, 0)

    def new(self, c, name="beta"):
        assert (c.new(name) if c.kind == "learned" else c.ledger("new", name, "select")) == 0

    def fill(self, c, name, stage, faults=lambda: "ok", count=lambda: 5):
        for arm in ARMS if stage == "confirm" or c.kind != "learned" else ARMS[:1]:
            for k, i in enumerate(c.tasks if stage == "confirm" else SELECT):
                for go in range(3):
                    mode, won = faults() if go < 2 else "ok", arm == "learned" and (name == "beta" or k < 2)
                    mode = "ok" if mode == "badexit" and not won else mode  # a failed run stays final
                    self.run(c, name, stage, arm, i, mode, won, count())
                    if mode == "ok":
                        break

    def screen(self, c, **how):
        for name in NAMES:
            self.new(c, name)
            self.fill(c, name, "select", **how)
        assert c.do("select")[1]["winner"] == "beta"

    def usage(self, *campaigns):
        """Pairs of (folder, digest) or campaigns. Reading must leave every file as it was."""
        pairs = [c if isinstance(c, tuple) else (c.root, self.key(c)) for c in campaigns]
        files = {p: (p.stat().st_mtime_ns, p.is_file() and p.read_bytes()) for p in self.tmp.rglob("*")}
        self.capsys.readouterr()
        code = usage_main([str(x) for pair in pairs for x in pair])
        out, err = self.capsys.readouterr()
        assert files == {p: (p.stat().st_mtime_ns, p.is_file() and p.read_bytes()) for p in self.tmp.rglob("*")}
        return code, json.loads(out) if code < 2 else err

    def truth(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()]


@pytest.fixture
def site(tmp_path, capsys):
    return Site(tmp_path, capsys)


def agrees(total, truth):
    lost = [t for t in truth if t["mode"] not in SAVED]
    known = sum(t["requests"] for t in truth) - sum(t["requests"] for t in lost)
    assert (total["runs"], total["unfinished_runs"], total["requests_known"]) == (len(truth), len(lost), known)
    assert total["relaunches"] == sum(t["mode"] != "ok" for t in truth)
    assert total["requests_at_most"] == known + 20 * len(lost)
    assert known <= sum(t["requests"] for t in truth) <= total["requests_at_most"]


@pytest.mark.parametrize("kind", KINDS)
def test_total_matches_what_was_launched(site, kind):
    rng = random.Random(168 + KINDS.index(kind))
    how = {"faults": lambda: rng.choice(("crash", "junk", "kill", "null", "badexit")) if rng.random() < .15 else "ok",
           "count": lambda: rng.randint(1, 20)}
    c = site.campaign(kind)
    assert site.usage(c)[1]["total"]["runs"] == 0
    site.screen(c, **how)
    opened = site.usage(c)[1]
    assert "beta/confirm" in opened["campaigns"][0]["recorded"] and opened["confirmations_started"] == 0
    site.fill(c, "beta", "confirm", **how)
    code, got = site.usage(c)
    agrees(got["total"], site.truth())
    assert (code, got["confirmations_started"], got["copied_runs_not_added"]) == (0, 1, 0)
    assert got["total"]["unfinished_runs"] and "no money" in got["scope"]
    assert (got["campaigns"][0]["declared_confirmations"], got["within_declared"]) == ((2, True) if kind == "shared" else (None, None))


def test_reused_selection_and_copied_folders_are_added_once(site):
    one, two = site.campaign("ordinary"), site.campaign("ordinary", "two", 12)
    site.screen(one)
    for name in NAMES:
        shutil.copy(one.root / name / "select.jsonl", two.root / name / "select.jsonl")
    site.run(one, "beta", "confirm", "learned", 6, "crash")
    shutil.copytree(one.root, site.tmp / "old")
    old = site.tmp / "old", one.pin
    site.run(one, "beta", "confirm", "learned", 6)
    assert two.do("select")[1]["winner"] == "beta"
    site.run(two, "beta", "confirm", "learned", 12)
    reports = [site.usage(*order)[1] for order in ((one, two, old), (old, two, one))]
    for got in reports:
        agrees(got["total"], site.truth())
        assert (got["copied_runs_not_added"], got["confirmations_started"]) == (48 + 49, 2)
    assert reports[0]["total"] == reports[1]["total"] == site.usage(one, two)[1]["total"]


def test_a_copy_made_during_a_run_takes_the_later_outcome(site):
    c = site.campaign("ordinary")
    site.new(c)
    site.run(c, "beta", "select", "absent", 0, n=7)
    shutil.copytree(c.root, site.tmp / "early")
    path = site.tmp / "early" / "beta" / "select.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(True)[:-1]))
    early = site.tmp / "early", c.pin
    assert site.usage(early)[1]["total"]["requests_at_most"] == 20
    for order in ((c, early), (early, c)):
        total = site.usage(*order)[1]["total"]
        assert (total["runs"], total["unfinished_runs"], total["requests_known"], total["requests_at_most"]) == (1, 0, 7, 7)


def test_retry_after_a_snapshot_is_a_separate_confirmation(site):
    c = site.campaign("shared")
    c.agree(promotion_attempts=1)
    site.screen(c)
    site.run(c, "beta", "confirm", "learned", c.tasks[0])
    copy = shutil.copytree(c.root, site.tmp / "snapshot")
    path = copy / "beta" / "confirm.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(True)[:-1]))
    old = c.root
    c.root = copy
    original = old, c.contract
    assert site.usage(c, original)[1]["confirmations_started"] == 1
    site.run(c, "beta", "confirm", "learned", c.tasks[0])
    for order in ((c, original), (original, c)):
        code, got = site.usage(*order)
        assert (code, got["confirmations_started"], got["within_declared"]) == (1, 2, False)
        assert got["total"]["runs"] == len(site.truth())


def test_conflicting_copies_are_refused(site):
    c = site.campaign("ordinary")
    site.new(c)
    site.run(c, "beta", "select", "absent", 0)
    shutil.copytree(c.root, site.tmp / "edited")
    path = site.tmp / "edited" / "beta" / "select.jsonl"
    path.write_text(path.read_text().replace('"requests": 5', '"requests": 4'))
    code, err = site.usage(c, (site.tmp / "edited", c.pin))
    assert code == 2 and "copies of one run disagree" in err


def test_more_confirmations_than_declared(site):
    camps = [site.campaign("shared", str(i), 6 + 6 * i) for i in range(3)]
    for c in camps:
        site.screen(c)
        site.run(c, "beta", "confirm", "learned", c.tasks[0], "crash")  # interrupted confirmations count too
    code, got = site.usage(*camps[:2])
    assert (code, got["confirmations_started"], got["within_declared"]) == (0, 2, True)
    code, got = site.usage(*camps)
    assert (code, got["confirmations_started"], got["within_declared"]) == (1, 3, False)
    agrees({**got["total"], "relaunches": 3}, site.truth())
    assert got["total"]["relaunches"] == 0  # none of the three was launched again


def test_no_upper_limit_once_the_cap_was_broken(site):
    c = site.campaign("ordinary")
    site.new(c)
    site.run(c, "beta", "select", "absent", 0, "over", n=21)
    total = site.usage(c)[1]["total"]
    assert (total["over_cap_runs"], total["requests_known"], total["requests_at_most"]) == (1, 21, 21)
    site.run(c, "beta", "select", "absent", 1, "crash")
    total = site.usage(c)[1]["total"]
    assert (total["requests_known"], total["unfinished_runs"], total["requests_at_most"]) == (21, 1, None)


@pytest.mark.parametrize("kind", KINDS)
def test_refusals(site, kind):
    c = site.campaign(kind)
    site.new(c)
    site.run(c, "beta", "select", "learned", 0)
    assert "digest mismatch" in site.usage((c.root, "0" * 64))[1]
    assert "digest after every folder" in site.usage((c.root,))[1]
    if kind != "ordinary":
        assert "another plan" in site.usage((c.root, c.pin))[1]  # the campaign digest is not the one it ran under
    (c.root / "beta" / "select.jsonl").unlink()
    code, err = site.usage(c)
    assert code == 2 and "their ledger is missing" in err
