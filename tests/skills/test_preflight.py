import pytest
from evolution.skills import evolve_skill as cli


def test_preflight_before_provider_access(tmp_path, monkeypatch):
    path = tmp_path / "SKILL.md"
    monkeypatch.setattr(cli, "_build_dataset", lambda *a: pytest.fail("dataset access"))
    header = "---\nname: manual\ndescription: docs\n---\n\n"
    for raw in ("no metadata", header + header + "copy", header + "x" * 100_001):
        path.write_text(raw)
        with pytest.raises(cli.EvolutionError, match="Invalid baseline"):
            cli.evolve(str(path))
    path.write_text(header + "x" * 16_000)
    assert cli.evolve(str(path), dry_run=True)["status"] == "dry_run"
    with pytest.raises(cli.EvolutionError, match="positive"):
        cli.evolve(str(path), iterations=0)


@pytest.mark.parametrize("options", [{}, {"eval_model": "openai/task"}, {"optimizer_model": "openai/reflection"}])
def test_live_evolution_requires_explicit_roles(tmp_path, monkeypatch, options):
    path = tmp_path / "SKILL.md"
    path.write_text("---\nname: manual\ndescription: docs\n---\n\nFollow the instructions carefully.")
    monkeypatch.setattr(cli, "_build_dataset", lambda *a, **k: pytest.fail("implicit dataset model"))
    with pytest.raises(cli.EvolutionError, match="--eval-model and --optimizer-model"):
        cli.evolve(str(path), output_dir=str(tmp_path / "out"), **options)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("groups, apply, skip", [(4, True, True), (5, True, False), (4, False, False)])
def test_holdout_resolution_before_optimizer(tmp_path, monkeypatch, groups, apply, skip):
    from click.testing import CliRunner
    from evolution.core.dataset_builder import EvalDataset, EvalExample

    skill = tmp_path / "SKILL.md"
    original = "---\nname: manual\ndescription: docs\n---\n\nFollow the instructions carefully."
    skill.write_text(original)
    data = tmp_path / "data"
    EvalDataset(train=[EvalExample("first", "ok"), EvalExample("second", "ok")],
                holdout=[EvalExample(f"case {i}", "ok", group=str(i % groups)) for i in range(6)]).save(data)
    calls = []

    def stop(self, role):
        calls.append(role)
        raise cli.EvolutionError("reached optimizer setup")

    monkeypatch.setattr(cli.ModelFactory, "lm", stop)
    args = ["--skill", str(skill), "--eval-source", "golden", "--dataset-path", str(data),
            "--output-dir", str(tmp_path / "out"), "--eval-model", "openai/task", "--optimizer-model", "openai/refl"]
    result = CliRunner().invoke(cli.main, args + (["--apply"] if apply else []), catch_exceptions=False)
    assert calls == ([] if skip else ["task"]), result.output
    assert result.exit_code == (cli.EXIT_SKIPPED if skip else cli.EXIT_ERROR)
    assert ("0.0625" in result.output) == (groups == 4)
    assert skill.read_text() == original and not (tmp_path / "out").exists()
