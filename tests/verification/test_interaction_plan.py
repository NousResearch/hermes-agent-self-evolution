import itertools
import json

import pytest

from evolution.verification.cli import main
from evolution.verification.interaction_plan import plan


def edit(name, reads, writes):
    return {"id": name, "reads": reads, "writes": writes}


def needs(edits, reads, sites=("x", "y", "z")):
    result = plan(sites=list(sites), edits=edits, requirements=[{"id": "r", "reads": reads}])
    return result["builds"][0]["edits"]


def _run(steps, chosen, sites):
    """Run edits as uninterpreted functions, so equal terms mean equal for all edits."""
    state = {s: s for s in sites}
    for i in chosen:
        reads, writes = steps[i]
        seen = tuple(state[s] for s in reads)
        state.update({s: (i, s, state[s], seen) for s in writes})
    return state


def test_projection_is_exact_on_every_small_world():
    sites = ("x", "y")
    sets = [c for n in range(3) for c in itertools.combinations(sites, n)]
    for size in (1, 2, 3):
        subsets = [c for n in range(size + 1) for c in itertools.combinations(range(size), n)]
        for steps in itertools.product(itertools.product(sets, sets[1:]), repeat=size):
            runs = {c: _run(steps, c, sites) for c in subsets}
            edits = [edit(str(i), list(r), list(w)) for i, (r, w) in enumerate(steps)]
            for reads in sets[1:]:
                needed = set(map(int, needs(edits, list(reads), sites)))
                for chosen, state in runs.items():
                    same = all(state[s] == runs[subsets[-1]][s] for s in reads)
                    assert same == (needed <= set(chosen)), (steps, reads, chosen)


def test_reads_chain_through_edits_in_application_order():
    first, second, third = edit("a", [], ["x"]), edit("b", ["x"], ["y"]), edit("c", ["y"], ["z"])
    assert needs([first, second, third], ["z"]) == ["a", "b", "c"]
    # An edit applied after its reader cannot have influenced it.
    assert needs([third, second, first], ["z"]) == ["c"]
    # Overlapping writers both stay; the last one may leave the site alone.
    assert needs([first, edit("d", [], ["x"])], ["x"]) == ["a", "d"]
    assert needs([first], ["z"]) == []


def test_unknown_and_shared_budget_force_the_full_build():
    edits = [edit("a", [], ["x"]), edit("b", [], ["y"])]
    requirements = [{"id": "x", "reads": ["x"]}, {"id": "size", "reads": "shared-budget"},
                    {"id": "odd", "reads": "unknown"}]
    result = plan(sites=["x", "y"], edits=edits, requirements=requirements)
    assert result["builds"] == [{"edits": ["a"], "requirements": ["x"]},
                                {"edits": ["a", "b"], "requirements": ["size", "odd"]}]
    assert result["forced_full"] == {"size": "shared-budget", "odd": "unknown"}
    assert result["full_build_required"] and result["decision"] == "plan_only"
    for field in ("reads", "writes"):
        result = plan(sites=["x", "y"], edits=[edits[0], dict(edits[1], **{field: "unknown"})],
                      requirements=requirements[:1])
        assert result["builds"] == [{"edits": ["a", "b"], "requirements": ["x"]}]
        assert result["unknown_edits"] == ["b"]
        assert result["forced_full"] == {"x": "unknown-edit"}


def test_cli_plans_without_approving(tmp_path, capsys):
    path = tmp_path / "edits.json"
    data = {"sites": ["x", "y"], "edits": [edit("a", [], ["x"]), edit("b", [], ["y"])],
            "requirements": [{"id": "r", "reads": ["x"]}]}
    path.write_text(json.dumps(data))
    assert main(["interaction-plan", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decision"] == "plan_only" and not report["full_build_required"]
    assert report["builds"] == [{"edits": ["a"], "requirements": ["r"]}]
    for raw in ("[" * 200000, "[]", '{"sites":["x"],"sites":["x"]}', json.dumps(dict(data, extra=1))):
        path.write_text(raw)
        assert main(["interaction-plan", str(path)]) == 2
        assert not capsys.readouterr().out


@pytest.mark.parametrize("sites, edits, requirements", [
    (["x"], [], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], ["x"])], []),
    ([], [edit("a", [], ["x"])], [{"id": "r", "reads": ["x"]}]),
    (["x", "x"], [edit("a", [], ["x"])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], ["typo"])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", ["typo"], ["x"])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], ["x"])], [{"id": "r", "reads": ["typo"]}]),
    (["x"], [edit("a", [], [])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], ["x"])], [{"id": "r", "reads": []}]),
    (["x"], [edit("a", None, ["x"])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", "shared-budget", ["x"])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], "x")], [{"id": "r", "reads": ["x"]}]),
    (["x"], [{"id": "a", "writes": ["x"]}], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], ["x"])], [{"id": "r"}]),
    (["x"], [edit("a", [], ["x"])] * 2, [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], ["x"])], [{"id": "r", "reads": ["x"]}] * 2),
    (["x"], [edit(" ", [], ["x"])], [{"id": "r", "reads": ["x"]}]),
    (["x"], [edit("a", [], [["x"]])], [{"id": "r", "reads": ["x"]}]),
])
def test_incomplete_or_malformed_declarations_are_rejected(sites, edits, requirements):
    with pytest.raises(ValueError):
        plan(sites=sites, edits=edits, requirements=requirements)
