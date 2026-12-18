import pytest
from click.testing import CliRunner
from evolution.core.models import evolution_factory
from evolution.skills import evolve_skill as cli

SKILL = "---\nname: manual\ndescription: docs\n---\n\nFollow the instructions carefully."
LIVE = {"eval_model": "openai/task", "optimizer_model": "openai/opt"}


class _Stop(Exception):
    pass


def _setup(tmp_path, monkeypatch):
    path = tmp_path / "SKILL.md"
    path.write_text(SKILL)
    log, seen = [], {}
    monkeypatch.setattr(cli.console, "print", lambda *a, **k: log.append(" ".join(map(str, a))))

    def build(source, dpath, skill, slug, config, claude, factory, **kw):
        seen["dataset"] = factory.roles["dataset"].model
        seen["log_at_build"] = list(log)
        raise _Stop

    monkeypatch.setattr(cli, "_build_dataset", build)
    return str(path), log, seen


@pytest.mark.parametrize("options, model, shared", [
    ({}, "openai/task", True),                                # omitted: falls back to the judge (= eval) model
    ({"judge_model": "openai/judge"}, "openai/judge", True),  # omitted: still the judge
    ({"dataset_model": "openai/gen"}, "openai/gen", False),   # explicit override
    ({"dataset_model": "openai/judge", "judge_model": "openai/judge"}, "openai/judge", True),
])
def test_dataset_model_role_is_disclosed_before_any_dataset_call(tmp_path, monkeypatch, options, model, shared):
    path, log, seen = _setup(tmp_path, monkeypatch)
    args = ["--skill", path, "--dry-run", "--output-dir", str(tmp_path / "o")]
    for name, value in {**LIVE, **options}.items():
        args.extend(["--" + name.replace("_", "-"), value])
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    dry = [line for line in log if "Dataset model:" in line]
    assert dry and model in dry[0]
    assert ("same exact model ID" in dry[0]) is shared
    assert ("family not checked" in dry[0]) is (not shared)
    log.clear()
    with pytest.raises(_Stop):
        cli.evolve(path, output_dir=str(tmp_path / "o"), **LIVE, **options)
    assert seen["dataset"] == model
    assert any("Dataset model:" in line for line in seen["log_at_build"])  # disclosed before spending


def test_dataset_model_refusals_and_compatibility(tmp_path, monkeypatch):
    path, log, seen = _setup(tmp_path, monkeypatch)
    for source in ("golden", "sessiondb"):  # only synthetic generation has a dataset LM
        with pytest.raises(cli.EvolutionError, match="--dataset-model"):
            cli.evolve(path, eval_source=source, dataset_path=str(tmp_path), allow_session_data=True,
                       dataset_model="openai/gen", **LIVE)
    with pytest.raises(cli.EvolutionError, match="provider prefix"):  # preflight on a custom endpoint
        cli.evolve(path, api_base="http://127.0.0.1:8000/v1", dataset_model="gen", **LIVE)
    injected = evolution_factory(optimizer_model="o/opt", eval_model="o/task", dataset_model="o/inj")
    with pytest.raises(cli.EvolutionError, match="--dataset-model"):  # injected factory wins; no silent ignore
        cli.evolve(path, model_factory=injected, dataset_model="o/other")
    with pytest.raises(_Stop):
        cli.evolve(path, model_factory=injected)
    from evolution.core.models import RoleSpec, with_role

    injected.lm("dataset")
    injected.roles["dataset"] = RoleSpec("o/writer")
    with pytest.raises(cli.EvolutionError, match="dataset"):
        cli.evolve(path, model_factory=injected, dataset_model="o/writer", dry_run=True)
    fresh = with_role(injected, "dataset", model="o/writer")
    builder = cli.SyntheticDatasetBuilder(cli.EvolutionConfig(), **cli._lm_hook(cli.SyntheticDatasetBuilder, fresh, "dataset"))
    assert builder.lm is not None and builder.lm.model == "o/writer"
    builder.lm.model = "o/unexpected"
    with pytest.raises(cli.EvolutionError, match="dataset"):
        cli.evolve(path, model_factory=fresh, dataset_model="o/writer", dry_run=True)
    with pytest.raises(cli.ModelConfigError, match="dataset"):
        fresh.lm("dataset")
    del injected.roles["dataset"]
    with pytest.raises(cli.EvolutionError, match="dataset"):
        cli.evolve(path, model_factory=injected)
    assert seen["dataset"] == "o/inj"
