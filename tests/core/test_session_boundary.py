import sqlite3
from unittest.mock import patch

from click.testing import CliRunner

from evolution.core.external_importers import HermesSessionImporter, _contains_secret, main
from evolution.skills.evolve_skill import main as evolve


def test_no_profile_fallback_or_auth_headers(tmp_path, monkeypatch):
    assert _contains_secret('Authorization: Bearer tiny')
    assert _contains_secret('{"Authorization":"Basic xyz"}')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sessions = tmp_path / 'sessions'
    sessions.mkdir()
    (sessions / 'old.json').write_text('{"messages":[{"role":"user","content":"Legacy example only"}]}')
    assert len(HermesSessionImporter.extract_messages()) == 1
    with sqlite3.connect(tmp_path / 'state.db') as db:
        db.execute('create table sessions(id text)')
        db.execute('create table messages(id integer, session_id text, role text, content text)')
    assert not HermesSessionImporter.extract_messages()


def test_cli_requires_explicit_opt_in_before_scoring(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    skill = tmp_path / 'skills' / 'fixture'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\nname: fixture\ndescription: fixture\n---\nDo this.')
    for cmd, opts in [(main, []), (evolve, ['--eval-source', 'sessiondb'])]:
        with patch(cmd.callback.__module__ + '.build_dataset_from_external') as build:
            result = CliRunner().invoke(cmd, ['--skill', 'fixture', *opts])
            assert result.exit_code and '--allow-session-data' in result.output
            build.assert_not_called()


def test_import_consent_does_not_choose_a_provider(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    skill = tmp_path / 'skills' / 'fixture'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('Local fixture skill')
    with patch('evolution.core.external_importers.build_dataset_from_external') as build:
        result = CliRunner().invoke(main, ['--skill', 'fixture', '--allow-session-data'])
        assert result.exit_code and '--model' in result.output
        build.assert_not_called()
