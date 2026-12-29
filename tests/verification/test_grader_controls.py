import json
import shutil
import sys
from functools import partial
from hashlib import sha256

import pytest

from evolution.verification.grader_controls import bad_answers, main
from tests.verification import test_rival_confirmation as rival
from tests.verification.test_content_placebo import ARMS, bundle

GOOD = "name,size\na,3\nb,2\nc,1\n"
GRADER = '''import sys
MODE = %r
GOOD = "name,size\\na,3\\nb,2\\nc,1\\n"
got, want = sys.stdin.read().split(), GOOD.split()
print(str({"strict": got == want, "any_order": sorted(got) == sorted(want), "first_rows": got[:3] == want[:3],
           "no": False}[MODE]).lower() if MODE != "crash" or got == want else 1 / 0)
'''
# One scripted agent: the learned arm gives WRONG, every other arm gives prose. The real grader scores it.
RUN = '''import json, subprocess, sys
grader, arm, digest, wrong = sys.argv[1:]
answer = wrong if arm == "learned" else "I could not do it."
done = subprocess.run([sys.executable, grader, "t", "new"], input=answer.encode(), stdout=subprocess.PIPE, check=True)
print(json.dumps(dict(loaded=[digest] if digest else [], base_sha256="e" * 64, settings_sha256="c" * 64, requests=5,
                      passed=done.stdout.strip() == b"true")))
'''


def test_json_fields_probe_valid_single_omissions_without_reformatting():
    source = '{"label":"a,b}","precision":1.234567890123456789,"note":null}'
    result = bad_answers(cell(header=0, notice=["fields"], good=[source, '{"note":null,"label":"a,b}"}']))
    assert list(result.values()) == ['{"precision":1.234567890123456789,"note":null}',
                                    '{"label":"a,b}","precision":1.234567890123456789}']
    assert all("label" not in key for key in result)
    assert list(bad_answers(cell(header=0, notice=["fields"], good=['{"only":1}'])).values()) == ['{}']


def test_json_fields_refuse_ambiguous_or_vacuous_controls():
    cases = [
        ('{"x":1,"x":2}', 'duplicate JSON key'),
        ('{}', 'no fields edit'),
        ('[]', 'fields requires JSON objects'),
        ('{"x":NaN}', 'expected standard JSON numbers'),
    ]
    for source, reason in cases:
        with pytest.raises(ValueError, match=reason):
            bad_answers(cell(header=0, notice=["fields"], good=[source]))
    with pytest.raises(json.JSONDecodeError):
        bad_answers(cell(header=0, notice=["fields"], good=['not json']))


def cell(**change):
    return {"good": [GOOD], "header": 1, "notice": ["rows", "order"], "bad": {}, **change}


@pytest.fixture
def check(tmp_path, capsys):
    grader, plan_path, controls = (tmp_path / n for n in ("grade.py", "plan.json", "controls.json"))

    def go(mode, control=None, plan=None, command=None, pin=None, helpers=(), **change):
        grader.write_text(GRADER % mode)
        if plan is None:
            plan = bundle(dict.fromkeys(ARMS, 0))["plan"]
            plan["matched_sha256"] = "d" * 64
        plan["grader_sha256"] = pin or sha256(grader.read_bytes()).hexdigest()
        plan_path.write_text(json.dumps(plan))
        whole = {t: {v: cell(**change) for v in vs} for f in plan["families"].values() for t, vs in f.items()}
        controls.write_text(json.dumps(whole if control is None else control(whole)))
        capsys.readouterr()
        code = main([str(controls), "--plan", str(plan_path), "--grader", str(grader),
                     *(x for h in helpers for x in ("--helper", str(h))), "--",
                     *(command or [sys.executable, "-I", str(grader)])])
        out, err = capsys.readouterr()
        return code, json.loads(out) if code < 2 else err
    return go


def test_filter_with_no_matches_accepts_exactly_zero_bytes(check, monkeypatch):
    monkeypatch.setitem(globals(), "GRADER", 'import sys; mode=%r; print(str(sys.stdin.buffer.read() == b"").lower())')
    code, report = check("empty", good=[""], header=0, notice=[], bad={"extra row": "x\n", "blank": "\n"})
    assert code == 0, report
    assert report["decision"] == "sees_listed_faults"


def test_a_watchful_grader_passes(check):
    code, got = check("strict")
    assert (code, got["decision"], got["missed"], got["rejected"]) == (0, "sees_listed_faults", [], [])
    assert got["grader_runs"] == 6 * 2 * (1 + 3 + 2)
    assert got["covered"] == {f"t{i}": ["new", "old"] for i in range(6)}


@pytest.mark.parametrize("mode, labels", [
    ("any_order", {"rows 1 and 2 swapped", "rows 2 and 3 swapped"}), ("first_rows", {"row 3 missing"})])
def test_a_blind_grader_is_held(check, mode, labels):
    code, got = check(mode)
    assert (code, got["decision"], got["rejected"]) == (1, "hold", [])
    assert {label for _, _, label in got["missed"]} == labels


def test_a_grader_that_fails_everything_is_held(check):
    code, got = check("no")
    assert (code, got["missed"], len(got["rejected"])) == (1, [], 12)


def test_accepted_alternative_must_pass(check):
    other = "name,size\nb,2\na,3\nc,1\n"
    code, got = check("strict", good=[GOOD, other])
    assert code == 1 and {label for *_, label in got["rejected"]} == {"good 2"}


def test_order_is_not_required_unless_declared(check):
    assert check("any_order", notice=["rows"])[0] == 0


def test_listed_fault_is_tried(check):
    code, got = check("strict", notice=[], bad={"typo": GOOD.replace("3", "4"), "same words": GOOD.replace("\n", " ")})
    assert code == 1 and {label for *_, label in got["missed"]} == {"listed: same words"}


def test_edits_skip_header_blank_lines_and_accepted_ties():
    text = "h\n\na\n\nb\nc"
    assert bad_answers(cell(good=[text, "h\n\na\n\nc\nb"])) == {
        "row 1 missing": "h\n\n\nb\nc", "row 2 missing": "h\n\na\n\nc", "row 3 missing": "h\n\na\n\nb",
        "rows 1 and 2 swapped": "h\n\nb\n\na\nc"}


@pytest.mark.parametrize("change, why", [
    (dict(notice=[]), "at least one"), (dict(notice=["order"], good=["h\na\n"]), "no order edit"),
    (dict(notice=["rows"], good=["h\n"]), "no rows edit"), (dict(notice=["value"]), "may only name"),
    (dict(good=[]), "good must"), (dict(good=["", ""]), "good must"), (dict(good=[{}]), "good must"),
    (dict(header=-1), "header"), (dict(header=True), "header"),
    (dict(bad={"x": GOOD}), "both good and bad"), (dict(bad={"x": None}), "bad must"), (dict(extra=1), "extra fields")])
def test_unusable_control_is_refused(check, change, why):
    code, err = check("strict", **change)
    assert code == 2 and why in err


@pytest.mark.parametrize("control", [
    lambda c: {k: v for k, v in c.items() if k != "t5"}, lambda c: {**c, "t9": c["t0"]},
    lambda c: {**c, "t0": {"new": c["t0"]["new"]}}])
def test_every_planned_variant_needs_a_control(check, control):
    code, err = check("strict", control)
    assert code == 2 and "cover exactly" in err


def test_a_crash_is_not_a_failed_answer(check):
    code, err = check("crash")
    assert code == 2 and "no true or false" in err


def test_another_grader_is_refused(check):
    assert "not the planned one" in check("strict", pin="b" * 64)[1]
    assert "does not run the grader" in check("strict", command=[sys.executable, "-c", "print('true')"])[1]


class Graded(rival.Campaign):
    """A campaign scored by a real grader file, with control reports for both stages."""

    def __init__(self, root, capsys, monkeypatch, check, mode):
        self.grader = root.parent / "real.py"
        self.grader.write_text(GRADER % mode)
        real, self.controls = sha256(self.grader.read_bytes()).hexdigest(), None

        def with_grader(*a):
            b = bundle(*a)
            for part in (b["plan"], b["matched_plan"], b["matched_results"]):
                part["grader_sha256"] = real
            return b
        monkeypatch.setattr(rival, "bundle", with_grader)
        super().__init__(root, capsys)
        self.reports = {s: check(mode, plan=json.loads((root / "alpha" / f"{s}.json").read_text())) for s in ("select", "confirm")}

    def seal(self):
        super().seal()
        if getattr(self, "controls", None):
            path = self.root / "campaign.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "grader_controls": self.controls}))
            self.pin = rival.pin(path)

    def use(self, **reports):
        reports = {**{s: r for s, (_, r) in self.reports.items()}, **reports}
        for stage, report in reports.items():
            (self.root / f"{stage}-controls.json").write_text(json.dumps(report))
        self.controls = {s: rival.pin(self.root / f"{s}-controls.json") for s in reports}
        self.seal()

    def fill(self, name, stage, wins, skip=(), answer=GOOD):
        for arm in ARMS:
            for n, i in enumerate(rival.SELECT if stage == "select" else rival.CONFIRM):
                assert self.ledger("run", name, stage, "--arm", arm, "--task", f"t{i}", "--variant", "new", "--repeat", 0, "--",
                                   sys.executable, "-Ic", RUN, self.grader, arm, self.ids[name][arm] or "",
                                   answer if n < wins else "nothing")[0] == 0

    def play(self, answer):
        for name, wins in (("alpha", 3), ("beta", 6)):
            assert self.ledger("new", name, "select") == 0
            self.fill(name, "select", wins, answer=answer)
        assert self.do("select")[0] == 0
        self.fill("beta", "confirm", 6, answer=answer)
        return self.do("confirm")


@pytest.fixture
def graded(tmp_path, capsys, monkeypatch, check):
    return lambda mode: Graded(tmp_path / "campaign", capsys, monkeypatch, check, mode)


@pytest.mark.parametrize("mode, wrong", [("any_order", "name,size\nc,1\nb,2\na,3\n"), ("first_rows", "name,size\na,3\nb,2\n")])
def test_blind_grader_confirms_wrong_answers_unless_checked_first(graded, mode, wrong):
    camp = graded(mode)
    camp.use()
    code, err = camp.do("check")
    assert code == 2 and "grader controls hold" in err
    camp.controls = None  # the same campaign without the opt-in check
    camp.seal()
    assert camp.do("check")[0] == 0
    code, got = camp.play(wrong)
    assert (code, got["decision"], got["against"]["absent"]["gain_points"]) == (0, "content_supported", 100.0)


def test_watchful_grader_changes_nothing_else(graded):
    camp = graded("strict")
    plain = camp.do("check")
    camp.use()
    assert camp.do("check") == plain
    code, got = camp.play(GOOD)
    assert (code, got["decision"]) == (0, "content_supported")


def test_incomplete_or_foreign_control_reports_are_refused(graded):
    camp = graded("strict")
    select, confirm = (camp.reports[s][1] for s in ("select", "confirm"))
    for change, why in (({"confirm": select}, "another task set"), ({"select": {**select, "covered": {}}}, "do not cover"),
                        ({"select": {**select, "grader_sha256": "b" * 64}}, "another task set or grader"),
                        ({"select": {**select, "scope": "x"}}, "not a grader control report")):
        camp.use(**change)
        code, err = camp.do("check")
        assert code == 2 and why in err
    camp.use(select=select, confirm=confirm)
    (camp.root / "select-controls.json").write_text("{}")
    assert "digest mismatch" in camp.do("check")[1]
    camp.controls.pop("select")
    camp.seal()
    assert "each stage" in camp.do("check")[1]


HELPED = """import json, sys
from pathlib import Path
from rows import same
MODE = %r
print(str(same(sys.stdin.read(), json.loads(Path(__file__).with_name("key.json").read_text()))).lower())
"""
ROWS = "def same(got, want):\n    return got.split() == want.split()\n"
BLIND = "def same(got, want):\n    return sorted(got.split()) == sorted(want.split())\n"
SWAPPED = "name,size\nc,1\nb,2\na,3\n"


@pytest.fixture
def helped(tmp_path, capsys, monkeypatch, check):
    """A campaign whose grader imports rows.py and reads key.json."""
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setitem(globals(), "GRADER", HELPED)
    (tmp_path / "rows.py").write_text(ROWS)
    (tmp_path / "key.json").write_text(json.dumps(GOOD))

    def go(*names):
        run = partial(check, command=[sys.executable, str(tmp_path / "grade.py")], helpers=[tmp_path / n for n in names])
        camp = Graded(tmp_path / "campaign", capsys, monkeypatch, run, "helped")
        camp.use()
        return camp
    return go


@pytest.mark.parametrize("name, text", [("rows.py", BLIND), ("key.json", json.dumps(SWAPPED)), ("grade.py", HELPED % "other"),
                                        ("rows.py", None)])
def test_changed_grader_file_stops_the_campaign(helped, tmp_path, name, text):
    camp, path = helped("rows.py", "key.json"), tmp_path / name
    assert camp.do("check")[0] == 0
    old = path.read_bytes()
    path.write_text(text) if text else path.unlink()
    code, err = camp.do("check")
    assert code == 2 and name in err
    path.write_bytes(old)
    assert camp.do("check")[0] == 0


def test_helper_edited_before_confirmation_cannot_confirm_wrong_answers(helped, tmp_path):
    for names, want in (((), (0, "content_supported")), (("rows.py", "key.json"), (2, "rows.py"))):
        (tmp_path / "rows.py").write_text(ROWS)
        camp = helped(*names)
        for name, wins in (("alpha", 3), ("beta", 6)):
            camp.ledger("new", name, "select")
            camp.fill(name, "select", wins)
        assert camp.do("select")[0] == 0
        (tmp_path / "rows.py").write_text(BLIND)
        camp.fill("beta", "confirm", 6, answer=SWAPPED)
        code, got = camp.do("confirm")
        assert code == want[0] and want[1] in (got["decision"] if code == 0 else got)
        shutil.rmtree(camp.root)


def test_helpers_are_recorded_only_when_named(helped, tmp_path):
    assert all("files" not in report for _, report in helped().reports.values())
    shutil.rmtree(tmp_path / "campaign")
    for _, report in helped("rows.py").reports.values():
        assert report["files"] == {str(tmp_path / n): sha256((tmp_path / n).read_bytes()).hexdigest() for n in ("grade.py", "rows.py")}


def test_helper_edited_while_the_controls_run_is_refused(check, tmp_path, monkeypatch):
    helper = tmp_path / "log.py"
    helper.write_text("")
    monkeypatch.setitem(globals(), "GRADER", GRADER + f"open({str(helper)!r}, 'a').write('#')\n")
    code, err = check("strict", helpers=[helper])
    assert code == 2 and "while the controls ran" in err


def test_standalone_grader_edited_while_the_controls_run_is_refused(check, monkeypatch):
    monkeypatch.setitem(globals(), "GRADER", GRADER + "open(__file__, 'a').write('#')\n")
    code, err = check("strict")
    assert code == 2 and "while the controls ran" in err
