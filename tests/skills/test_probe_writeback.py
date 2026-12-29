"""A winning candidate must still support the next run's lesson probes."""

import json
from types import SimpleNamespace

import pytest

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.fitness import FitnessScore
from evolution.skills import evolve_skill as cli
from evolution.skills import lesson_probes as lp
from tests.skills.lesson_probe_fixtures import LESSONS, baseline_body, probe_dicts, variant, write_sidecar


@pytest.mark.parametrize("edit, apply, status", [
    ("append", True, "improved"),
    ("reword", True, "apply_blocked"),
    ("duplicate", True, "apply_blocked"),
    ("reword", False, "improved"),
])
def test_winning_candidate_can_be_the_next_baseline(tmp_path, monkeypatch, edit, apply, status):
    skill = tmp_path / "SKILL.md"
    base = baseline_body()
    original = f"---\nname: release\ndescription: Release helper.\n---\n\n{base}\n"
    skill.write_text(original)
    write_sidecar(tmp_path / lp.SIDECAR_NAME, probe_dicts())
    body = {
        "append": base + "\n\nCheck logs.",
        "reword": variant(reword={"exit-code"}),
        "duplicate": base + "\n\n" + LESSONS[0][1],
    }[edit]
    data = tmp_path / "data"
    rows = [EvalExample(f"Check release {i}", "Return OK.") for i in range(12)]
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)

    # Script a holdout win while running the real probe gate and writeback.
    def answer(self, task_input):
        return SimpleNamespace(output="OK" if self.skill_text == body else "FAIL")

    def score(self, agent_output, **kwargs):
        value = float(agent_output == "OK")
        return FitnessScore(value, value, value)

    optimizer = SimpleNamespace(compile=lambda *a, **kw: cli.SkillModule(body))
    monkeypatch.setattr(cli, "_make_optimizer", lambda *a, **kw: optimizer)
    monkeypatch.setattr(lp, "dspy_responder", lambda lm: lp.extractive_responder)
    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli.LLMJudge, "score", score)
    options = dict(skill_name=str(skill), eval_source="golden", dataset_path=str(data),
                   output_dir=str(tmp_path / "out"), eval_model="openai/task", optimizer_model="openai/refl")
    result = cli.evolve(**options, apply=apply)
    assert result["p_value"] == 1 / 256
    assert json.loads(next(tmp_path.rglob("lesson_probes.json")).read_text())["passed"]
    assert cli.load_skill(next(tmp_path.rglob("evolved_skill.md")))["body"].strip() == body
    cli.evolve(**options, dry_run=True)
    assert result["status"] == status
    if status == "apply_blocked":
        assert result["invalid_probe_anchors"] == ["exit-code"]
        assert cli.STATUS_EXIT_CODES[status] == 3
    if apply and status == "improved":
        assert cli.load_skill(skill)["body"].strip() == body
    else:
        assert skill.read_text() == original
