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
