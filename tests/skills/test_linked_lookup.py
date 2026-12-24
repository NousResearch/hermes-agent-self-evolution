import pytest

from evolution.skills.skill_module import find_skill


def test_installed_links_and_cycles(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    installed = tmp_path / "skills"
    target = tmp_path / "external"
    checkout = tmp_path / "checkout"
    for directory in (installed, target, checkout):
        directory.mkdir()
    (target / "SKILL.md").write_text("---\nname: metadata\n---\nBody")
    for root in (installed, checkout):
        (root / "linked").symlink_to(target, target_is_directory=True)
    (target / "loop").symlink_to(installed, target_is_directory=True)
    assert find_skill("metadata", search_dirs=[checkout]) is None
    assert find_skill("missing") is None
    assert find_skill("linked") == find_skill("metadata") == installed / "linked/SKILL.md"


@pytest.mark.parametrize("installed", [True, False], ids=["installed", "checkout"])
def test_lookup_skips_archived_copies(tmp_path, monkeypatch, installed):
    root = tmp_path / "skills"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path if installed else tmp_path / "elsewhere"))

    def add(rel, name):
        path = root / rel / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {name}\n---\nBody")
        return path

    archived = add(".archive/demo", "titled")
    active = add("zeta/demo", "titled")
    add(".archive/retired", "retired")
    hidden = add(".team/helper", "helper")

    def find(name):
        return find_skill(name, search_dirs=[root])

    assert find("demo") == find("titled") == active
    assert find("retired") is None
    assert find("helper") == hidden  # Hermes loads hidden folders it does not exclude
    assert find(str(archived)) == find(str(archived.parent)) == archived
