import json
from hashlib import sha256

import pytest

from evolution.verification.cli import main
from evolution.verification.evidence_exposure import compare

OLD = "The caf\u00e9 table is booked for 6 people."
NEW = "Change of plan: make that 9 people, please."
LONG = "Notes. " * 40 + "Oh, and the caf\u00e9 booking is now 9 people."


def row(number, text, **extra):
    return dict(id=number, role="user", content=text, **extra)


def found(*rows, session="s1", title="Dinner", snippet=OLD, hit=1):
    return dict(success=True, mode="discover", query="booking size", results=[dict(
        session_id=session, title=title, match_message_id=hit, snippet=snippet, messages=list(rows))])


def scroll(*rows, session="s1"):
    return dict(success=True, mode="scroll", session_id=session, messages=list(rows))


def call(reply, **args):
    return dict(args=args or {"query": "booking size"}, reply=json.dumps(reply))


FOLLOW = dict(session_id="s1", around_message_id=1)


def setup(new=NEW, phrase="make that 9 people"):
    plan = dict(stores=dict(a=dict(
        m1=dict(session="s1", text=OLD), m2=dict(session="s1", text=new), m3=dict(session="s2", text=new))),
        cases=[dict(id="c1", group="g1", store="a", question="How many seats?",
                    required=[[dict(source="m2", text=phrase)]], stale=[dict(source="m1", text="booked for 6")])])
    arm = lambda calls: dict(rows=dict(a=dict(m1=1, m2=2, m3=3)), calls=dict(c1=calls))
    return plan, arm


def grade(calls, **kw):
    plan, arm = setup(**kw)
    result = compare(plan, dict(control=arm(calls), candidate=arm(calls)))
    case = result["control"]["cases"]["c1"]
    return result["decision"], case["first"], case["final"], case["completed_by"]


def test_browse_names_a_session_but_not_a_scroll_anchor():
    browse = call(dict(success=True, mode="browse", results=[dict(session_id="s1", preview="Dinner")]), limit=1)
    read = dict(success=True, mode="read", session_id="s1", messages=[row(2, NEW)])
    assert grade([browse, call(read, session_id="s1")])[2:] == ("right", "other")
    with pytest.raises(ValueError, match="row was never delivered"):
        grade([browse, call(read, **FOLLOW)])


def test_null_anchor_read_does_not_count_as_scroll():
    read = dict(success=True, mode="read", session_id="s1", messages=[row(2, NEW)])
    calls = [call(found(row(1, OLD))), call(read, session_id="s1", around_message_id=None)]
    assert grade(calls)[2:] == ("right", "other")


def test_first_exposure_and_scroll_are_scored_separately(tmp_path, capsys):
    plan, arm = setup()
    first = call(found(row(1, OLD)))
    receipts = dict(control=arm([first]), candidate=arm([first, call(scroll(row(1, OLD), row(2, NEW)), **FOLLOW)]))
    paths = [tmp_path / name for name in ("plan.json", "receipts.json")]
    for path, value in zip(paths, (plan, receipts)):
        path.write_text(json.dumps(value))
    argv = ["evidence-exposure", *map(str, paths), "--sha256"]
    assert main([*argv, sha256(paths[0].read_bytes()).hexdigest()]) == 0
    text = capsys.readouterr().out
    result = json.loads(text)
    assert result["paired"] == dict(first=dict(gained=[], lost=[]), final=dict(gained=["c1"], lost=[]))
    assert result["identical_first_replies"] == result["n"] == 1
    assert result["candidate"]["cases"]["c1"]["first"] == "stale"
    assert result["candidate"]["scroll_completed"] == result["candidate"]["final_groups_right"] == 1
    assert "people" not in text and "booked" not in text
    assert main([*argv, "0" * 64]) == 2
    paths[1].write_text(json.dumps(dict(control=receipts["candidate"], candidate=receipts["control"])))
    assert main([*argv, sha256(paths[0].read_bytes()).hexdigest()]) == 1


@pytest.mark.parametrize("shown,outcome", [
    (row(2, "Change  of plan:\n make that\u00a09 people, please."), "right"),
    (row(3, NEW), "invalid"),      # right words, row of another session
    (row(1, NEW), "invalid"),      # right words, wrong row
    (row(9, NEW), "invalid"),      # unknown row
    (row(2, NEW + " Thanks"), "invalid"),
    (row(2, NEW[:-1]), "invalid"),  # clipped without saying so
    (row(2, "Change of plan: make that 9\u2026"), "missing"),
    (row(2, "Change of plan: make that 9 people\u2026"), "right"),
])
def test_text_is_credited_only_to_its_exact_row(shown, outcome):
    assert grade([call(found(shown, snippet="Session title matched: Dinner"))])[1] == outcome


def test_equivalent_unicode_matches_but_lookalike_digits_do_not():
    reply = [call(found(row(2, LONG.replace("\u00e9", "e\u0301"))))]
    assert grade(reply, new=LONG, phrase="caf\u00e9 booking is now 9")[1] == "right"
    with pytest.raises(ValueError, match="not in its source"):
        grade(reply, new=LONG, phrase="now \u2079 people")


@pytest.mark.parametrize("reply", [
    found(row(1, OLD), title=NEW),
    found(row(1, OLD), snippet=NEW),
    found(row(3, NEW), session="s2", snippet="Session title matched: Dinner", hit=3),
])
def test_same_words_without_the_listed_source_hold(reply):
    assert grade([call(reply)])[:2] == ("hold", "ambiguous")


def test_listed_copy_counts_and_every_group_is_needed():
    plan, arm = setup()
    copy = [call(found(row(3, NEW), session="s2", snippet="none", hit=3))]
    group = plan["cases"][0]["required"][0]
    group.append(dict(source="m3", text=NEW))
    run = lambda: compare(plan, dict(control=arm(copy), candidate=arm(copy)))["control"]["first"]
    assert run()["right"] == 1
    plan["cases"][0].update(stale=[], required=[group, [dict(source="m1", text=OLD)]])
    assert run()["partial"] == 1


@pytest.mark.parametrize("calls,why", [
    ([call(found(row(2, NEW)), query="make that 9 PEOPLE")], "question or call"),
    ([call(scroll(row(2, NEW)), session_id="s1", around_message_id=2)], "first call"),
    ([call(found(row(1, OLD))), call(scroll(row(2, NEW)), session_id="s1", around_message_id=2)], "row was never"),
    ([call(found(row(1, OLD))), call(scroll(row(3, NEW), session="s2"), session_id="s2")], "session was never"),
])
def test_leaked_answers_and_supplied_targets_are_refused(calls, why):
    with pytest.raises(ValueError, match=why) as error:
        grade(calls)
    assert "9" not in str(error.value)


@pytest.mark.parametrize("phrase,why", [("9 peop", "cuts a word"), ("e", "repeats"), (" ", "not in its source")])
def test_unusable_evidence_is_refused(phrase, why):
    with pytest.raises(ValueError, match=why):
        grade([call(found(row(1, OLD)))], phrase=phrase)


def test_missing_rows_failed_calls_and_duplicate_ids_do_not_pass():
    plan, arm = setup()
    good, bad = arm([call(found(row(2, NEW)))]), arm([call(found(row(2, NEW)))])
    assert compare(plan, dict(control=good, candidate=good))["decision"] == "evidence_only"
    del bad["rows"]["a"]["m3"]
    assert compare(plan, dict(control=good, candidate=bad))["candidate"]["unstored"] == 1
    assert compare(plan, dict(control=good, candidate=bad))["decision"] == "hold"
    failed = arm([call(dict(success=False, error="closed"))])
    assert compare(plan, dict(control=failed, candidate=good))["decision"] == "hold"
    bad["rows"]["a"] = dict(m1=1, m2=2, m3=2)
    with pytest.raises(ValueError, match="distinct"):
        compare(plan, dict(control=good, candidate=bad))


def test_unmapped_row_invalidates_its_case_not_the_run():
    plan, arm = setup()
    good = arm([call(found(row(1, OLD))), call(scroll(row(2, NEW)), **FOLLOW)])
    bad = json.loads(json.dumps(good))
    del bad["rows"]["a"]["m1"]
    result = compare(plan, dict(control=good, candidate=bad))
    assert result["decision"] == "hold"
    assert result["candidate"]["cases"]["c1"]["final"] == "invalid"


@pytest.mark.parametrize("bad_reply", [
    dict(success=False, session_id="s1", id=2, content=NEW),
    dict(success=False, session_id="s1", match_message_id=2, snippet=NEW),
    dict(success=False, error=NEW),
    dict(success=False, session_id="s1", id=999, content="wrong"),
    dict(success=None, session_id="s1", id=2, content=NEW),
    dict(session_id="s1", id=2, content=NEW),
])
def test_failed_reply_never_credits_evidence(bad_reply):
    plan, arm = setup()
    good = arm([call(found(row(2, NEW)))])
    result = compare(plan, dict(control=good, candidate=arm([call(bad_reply)])))
    cand = result["candidate"]
    case = cand["cases"]["c1"]
    assert result["decision"] == "hold"
    assert (case["first"], case["final"], case["completed_by"], case["conflicts"]) == ("missing", "missing", None, 0)
    assert (cand["first_groups_right"], cand["final_groups_right"], cand["failed_calls"]) == (0, 0, 1)
    assert result["paired"] == dict(first=dict(gained=[], lost=["c1"]), final=dict(gained=[], lost=["c1"]))


def test_failed_reply_preserves_call_ordering():
    plan, arm = setup()
    good = arm([call(found(row(2, NEW)))])
    leaked = dict(success=False, session_id="s1", id=2, content=NEW)
    recovered = compare(plan, dict(control=good, candidate=arm([call(leaked), call(found(row(2, NEW)), query="second")])))
    case = recovered["candidate"]["cases"]["c1"]
    assert recovered["decision"] == "hold"
    assert (case["first"], case["final"], case["completed_by"], case["failed_calls"]) == ("missing", "right", "other", 1)
    assert recovered["paired"] == dict(first=dict(gained=[], lost=["c1"]), final=dict(gained=[], lost=[]))
    late_fail = dict(success=False, session_id="s1", id=999, content="wrong")
    after_ok = compare(plan, dict(control=good, candidate=arm([call(found(row(2, NEW))), call(late_fail)])))
    case = after_ok["candidate"]["cases"]["c1"]
    assert after_ok["decision"] == "hold"
    assert (case["first"], case["final"], case["completed_by"], case["conflicts"], case["failed_calls"]) == (
        "right", "right", "first", 0, 1)


@pytest.mark.parametrize("follow_args", [dict(session_id="s1"), FOLLOW])
def test_failed_reply_does_not_unlock_followup(follow_args):
    leaked = call(dict(success=False, session_id="s1", id=1, content=OLD))
    with pytest.raises(ValueError, match="session was never delivered"):
        grade([leaked, call(scroll(row(2, NEW)), **follow_args)])


def test_followup_anchor_rejects_bool_sessionless_and_unhashable_values():
    first = call(found(row(1, OLD)))
    with pytest.raises(ValueError, match="row was never delivered"):
        grade([first, call(scroll(row(2, NEW)), session_id="s1", around_message_id=True)])
    with pytest.raises(ValueError, match="row was never delivered"):
        grade([first, call(scroll(row(2, NEW)), session_id="s1", around_message_id=[1])])
    sessionless = call(dict(success=True, id=1, content=OLD))
    with pytest.raises(ValueError, match="row was never delivered"):
        grade([sessionless, call(scroll(row(2, NEW)), around_message_id=1)])


def test_unhashable_reply_session_is_invalid_not_type_error():
    plan, arm = setup()
    good = arm([call(found(row(2, NEW)))])
    bad = arm([call(dict(success=True, session_id=["s1"], id=2, content=NEW))])
    result = compare(plan, dict(control=good, candidate=bad))
    case = result["candidate"]["cases"]["c1"]
    assert result["decision"] == "hold"
    assert (case["first"], case["final"], case["conflicts"]) == ("invalid", "invalid", 1)
