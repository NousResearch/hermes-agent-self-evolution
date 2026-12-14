"""An optimizer can win keyword overlap by violating the output contract."""
import json
from types import SimpleNamespace

from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.skills import evolve_skill as cli


def test_keyword_win_is_not_a_quality_verdict(tmp_path, monkeypatch):
    skill = tmp_path / "SKILL.md"
    body = "# Addition\nReturn only the decimal sum of the two supplied integers."
    skill.write_text("---\nname: addition\ndescription: Add integers.\n---\n" + body + "\n")
    rubric = "Return only the decimal sum without explanation."
    rows = [EvalExample(f"{i} + {i+1}", rubric) for i in range(12)]
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)

    # Script only proposal and responses. Use the real CLI, dataset loader,
    # constraints, scoring, paired test, artifact writer and exit mapping.
    def answer(self, task_input):
        a, _, b = task_input.split()
        output = str(int(a) + int(b)) if self.skill_text == body else rubric
        return SimpleNamespace(output=output)

    candidate = cli.SkillModule(body.replace("decimal sum", "rubric text"))
    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer", lambda *a, **k: SimpleNamespace(compile=lambda *a, **k: candidate))
    monkeypatch.setattr(cli.dspy, "configure", lambda **kwargs: None)
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "heuristic",
        "--eval-source", "golden", "--dataset-path", str(data), "--output-dir", str(tmp_path / "out")],
        catch_exceptions=False)
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    assert metrics["baseline_scores"] == [0.3] * 8 and metrics["evolved_scores"] == [1.0] * 8
    assert metrics["p_value"] == 1 / 256
    assert metrics["status"] == "proxy_gain" and run.exit_code == 3
    assert "Evolution improved skill" not in run.output
