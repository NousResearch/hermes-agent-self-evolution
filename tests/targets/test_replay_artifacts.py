import json, os, subprocess, sys
from pathlib import Path

import pytest

from evolution.targets import cli
from evolution.targets.contract import load_suite

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "evolution/targets/examples/search_files_tool.json"


def test_offline_proposal_does_not_depend_on_hash_seed():
    # Five equally supported terms compete for four slots.
    code = ("import sys; from pathlib import Path; from evolution.targets.contract import load_suite;"
            "from evolution.targets.search import TermFeedbackProposer as P; s = load_suite(Path(sys.argv[1]));"
            "rows = [dict(Inputs=f'alpha bravo carbon delta eagle {i}', Feedback='missed: x') for i in ('p', 'q')];"
            "print(P()(s.target.text, rows, s))")
    texts = {subprocess.run([sys.executable, "-B", "-c", code, str(SUITE)], cwd=ROOT, check=True, capture_output=True,
                            text=True, env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout for h in range(8)}
    assert len(texts) == 1, texts


@pytest.mark.parametrize("name", ["candidate.txt", "report.json"])
def test_unsaved_result_is_incomplete(tmp_path, capsys, monkeypatch, name):
    real = Path.write_text

    def write(self, *a, **k):
        if self.name == name:
            real(self, a[0][:-1], **k)  # Valid JSON without the final LF, then a write error.
            raise OSError(28, "No space left on device")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "write_text", write)
    assert cli.run([str(SUITE), "--seed", "0", "--out", str(tmp_path / "out")]) == 2
    assert json.loads(capsys.readouterr().out)["decision"] == "incomplete"
    assert not (tmp_path / "out/report.json").exists()
    assert not (tmp_path / "out/candidate.txt").exists()


def test_oversized_first_term_does_not_displace_a_fitting_term():
    from dataclasses import replace
    from evolution.targets.search import TermFeedbackProposer

    suite = load_suite(SUITE)
    text = suite.target.text
    suite = replace(suite, target=replace(suite.target, max_chars=len(text) + len(" Covers: bravo."), max_growth=3))
    rows = [dict(Inputs=f"alphabeticallyfirstbutimpossiblylong bravo {i}", Feedback="missed: x") for i in (1, 2)]
    assert TermFeedbackProposer()(text, rows, suite) == text + " Covers: bravo."


def test_unencodable_candidate_is_incomplete(tmp_path, capsys, monkeypatch):
    baseline = load_suite(SUITE).target.text
    monkeypatch.setattr(cli, "TermFeedbackProposer", lambda: lambda cur, rows, suite: baseline + " \ud800")
    assert cli.run([str(SUITE), "--seed", "0", "--out", str(tmp_path / "out")]) == 2
    assert json.loads(capsys.readouterr().out)["decision"] == "incomplete"


@pytest.mark.parametrize("ending", [" Covers: grep, listing.", " Covers: grep,listing.\n", " Covers: grep", " \n"])
def test_term_edits_keep_a_baseline_covers_line(ending):
    from dataclasses import replace
    from evolution.targets.search import TermFeedbackProposer

    suite = load_suite(SUITE)
    text = suite.target.text + ending
    suite = replace(suite, target=replace(suite.target, text=text))
    propose = TermFeedbackProposer()
    missed = [dict(Inputs=f"bravo carbon {i}", Feedback="missed: x") for i in (1, 2)]
    added = propose(text, missed, suite)
    assert added == text + " Covers: bravo, carbon."
    # Terms we added can still be dropped; the author's cannot.
    harmful = [dict(Inputs="grep listing carbon", Feedback="false positive: x")]
    assert propose(added, harmful, suite) == text + " Covers: bravo."
