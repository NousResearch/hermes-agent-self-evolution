"""The GEPA proposer must only hand back skills the final constraint gate accepts."""

import dspy

from evolution.skills.proposer import SkillEditProposer

BASE = "# Skill\nRun `tool --flag` then `tool --verify`.\n"


class ScriptedLM:
    """Returns canned reflection outputs in order and records prompts."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def __call__(self, prompt=None, messages=None, **_):
        self.prompts.append(prompt or messages)
        return [self.outputs.pop(0)]


def _propose(lm, max_chars=200):
    proposer = SkillEditProposer(BASE, max_chars=max_chars, min_retention=0.8)
    with dspy.context(lm=lm):
        out = proposer({"p": BASE}, {"p": [{"Feedback": "be clearer"}]}, ["p"])
    return proposer, out["p"]


def test_rejected_proposal_is_repaired_with_the_violation_named():
    good = "# Skill\nFirst run `tool --flag`, then `tool --verify`.\n"
    lm = ScriptedLM("<skill>" + "x" * 500 + "</skill>", f"<skill>{good}</skill>")
    proposer, text = _propose(lm)
    assert text == good.strip() and proposer.rejected == 0
    assert "over the 200-character limit" in lm.prompts[1]
    assert "tool --flag" in lm.prompts[1]  # original is shown so dropped commands can be restored


def test_unfixable_proposal_keeps_parent_text():
    lm = ScriptedLM("<skill># Skill\nJust do it.</skill>", "<skill># Skill\nStill nothing.</skill>")
    proposer, text = _propose(lm)
    assert text == BASE and proposer.rejected == 1


def test_proposer_repairs_prose_losses_before_scoring():
    warning = "Never publish the unredacted report."
    body = "Review the report and remove private identifiers. " * 3
    baseline = warning + "\n" + body.strip()
    fixed = baseline + "\nDouble check the summary."
    proposer = SkillEditProposer(baseline, max_chars=300, min_retention=0.8)
    for bad, reason in [(body, "warning"), (warning, "half"),
                        ("---\nname: second\n---\n" + baseline, "frontmatter")]:
        lm = ScriptedLM(f"<skill>{bad}</skill>", f"<skill>{fixed}</skill>")
        with dspy.context(lm=lm):
            assert proposer({"p": baseline}, {}, ["p"])["p"] == fixed
        assert reason in lm.prompts[1].lower()


def test_proposer_accepts_reflow_and_exact_half_without_retry():
    body = "Never share data."
    baseline = body + "\n" + "x" * (len(body) - 1)
    proposer = SkillEditProposer(baseline, max_chars=100, min_retention=0.8)
    assert not proposer.problems("Never\nshare data.")
    assert not proposer.problems("---\ncategory: report\n---\n" + body)
