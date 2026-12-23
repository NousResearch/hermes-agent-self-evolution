import json

import pytest

from evolution.verification.cli import main
from evolution.verification.interaction_plan import plan
from evolution.verification.replace_plan import MAX_TEXTS, footprints, replace_plan


def ed(name, old, new):
    return {"id": name, "old": old, "new": new}


def run(text, *edits, reads=("1",)):
    result = replace_plan(filename="a.txt", text=text, edits=list(edits), requirements=[{"id": "r", "reads": list(reads)}])
    return result["builds"][0]["edits"], {r["edit"]: r["after"] for r in result["applicability"]}, result


def test_edit_that_adds_a_duplicate_can_block_a_later_edit():
    add, use, other = ed("add", "one", "two"), ed("use", "two", "2"), ed("other", "red", "blue")
    text = "one\ntwo\nred"
    assert run(text, add, other, use, reads=["2"])[:2] == (["add", "use"], {"add": [], "other": [], "use": ["add"]})
    # Applied afterwards, it cannot have blocked anything.
    assert run(text, use, other, add, reads=["2"])[:2] == (["use"], {"add": [], "other": [], "use": []})
    assert run(text, add, other, use, reads=["3"])[0] == ["other"]


def test_edit_that_removes_a_duplicate_can_unblock_a_later_edit():
    free, use = ed("free", "a two", "a one"), ed("use", "two", "2")
    assert run("a two\nb two", free, use, reads=["2"])[:2] == (["free", "use"], {"free": [], "use": ["free"]})


def test_duplicate_that_never_goes_away_needs_no_other_edit():
    edits = [ed("use", "two", "2"), ed("other", "red", "blue")]
    sites, rows = footprints("two two\nred", edits, filename="a.md")
    assert sites == ["1", "2"] and rows[0] == {"id": "use", "reads": [], "guard": [], "writes": []}
    assert run("two two\nred", *edits)[0] == []


@pytest.mark.parametrize("text, last", [
    ("one\nred", ed("use", "one", "1")),
    ("one\nred", ed("use", "missing", "1")),
    ("zone\nred\nz", ed("use", "z\nred", "1")),
    ("one z\nred", ed("use", "z", "a\\b")),
    ("one\rz\nred", ed("use", "z", "1")),
])
def test_possibly_absent_anchor_and_unsupported_text_use_the_full_build(text, last):
    build, after, result = run(text, ed("other", "red", "blue"), ed("gone", "one", "zero"), last, reads=["2"])
    assert build == ["other", "gone", "use"] and "use" in result["unknown_edits"]
    assert after["use"] == ["other", "gone"]


def test_an_edit_after_an_unknown_one_is_unknown():
    rows = footprints("one\nred", [ed("m", "missing", "1"), ed("other", "red", "blue")], filename="a.txt")[1]
    assert [r["guard"] for r in rows] == ["unknown", "unknown"]


def test_too_many_possible_texts_are_unknown():
    rows = footprints("abcdefgh", [ed(c, c, c.upper()) for c in "abcdefgh"], filename="a.txt")[1]
    assert [r["guard"] != "unknown" for r in rows] == [2 ** i <= MAX_TEXTS for i in range(8)]


def test_declared_guard_acts_as_a_read_and_plans_earlier_edits_only():
    sites, req = ["x", "y", "z"], [{"id": "r", "reads": ["y"]}]
    edits = [{"id": "a", "reads": [], "writes": ["x"]}, {"id": "b", "reads": [], "guard": ["x"], "writes": ["y"]},
             {"id": "c", "reads": [], "guard": ["z"], "writes": ["x"]}]
    result = plan(sites=sites, edits=edits, requirements=req)
    assert result["builds"][0]["edits"] == ["a", "b"]
    assert result["applicability"] == [{"edit": "b", "after": ["a"]}, {"edit": "c", "after": []}]
    result = plan(sites=sites, edits=[*edits[:2], dict(edits[2], guard="unknown")], requirements=req)
    assert result["full_build_required"] and result["applicability"][1]["after"] == ["a", "b"]
    # A known guard after an edit with unknown writes still needs every earlier edit.
    result = plan(sites=sites, edits=[edits[0], dict(edits[1], writes="unknown"), edits[2]], requirements=req)
    assert result["applicability"][1] == {"edit": "c", "after": ["a", "b"]}
    assert "applicability" not in plan(sites=sites, edits=edits[:1], requirements=req)
    for bad in (dict(edits[1], guard=["typo"]), dict(edits[0], writes=[]), dict(edits[1], guard=None)):
        with pytest.raises(ValueError):
            plan(sites=sites, edits=[bad], requirements=req)


@pytest.mark.parametrize("filename", ["settings.toml", "config.JSON", "db.yaml", "db.yml", "unknown"])
@pytest.mark.parametrize("replacement", ["gamma", "alpha"])
def test_whole_file_validation_can_block_or_enable_a_later_edit(filename, replacement):
    result = replace_plan(filename=filename, text="alpha = 1\nbeta = 2\n",
                          edits=[ed("a", "alpha", "gamma"), ed("b", "beta", replacement)],
                          requirements=[{"id": "line-two", "reads": ["2"]}])
    assert result["full_build_required"] and result["unknown_edits"] == ["a", "b"]
    assert result["applicability"][1] == {"edit": "b", "after": ["a"]}


def test_cli_reports_a_plan_only(tmp_path, capsys):
    path = tmp_path / "panel.json"
    data = {"filename": "sample.txt", "text": "one\ntwo", "edits": [ed("a", "one", "two"), ed("b", "two", "2")],
            "requirements": [{"id": "r", "reads": ["2"]}, {"id": "size", "reads": "shared-budget"}]}
    path.write_text(json.dumps(data))
    assert main(["replace-plan", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decision"] == "plan_only" and report["builds"][0]["edits"] == ["a", "b"]
    for bad in ({k: v for k, v in data.items() if k != "filename"}, dict(data, filename=""), dict(data, text=1), dict(data, edits=[ed("a", "one", "one")]), dict(data, edits=[ed("a", " ", "x")]),
                dict(data, edits=[]), dict(data, requirements=[{"id": "r", "reads": ["3"]}])):
        path.write_text(json.dumps(bad))
        assert main(["replace-plan", str(path)]) == 2
        assert not capsys.readouterr().out
