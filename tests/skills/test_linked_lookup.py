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
