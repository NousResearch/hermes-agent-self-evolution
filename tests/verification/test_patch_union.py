import itertools
import json

from evolution.verification.cli import main


def test_union_requires_every_previous_pass_and_beats_each_arm(tmp_path, capsys):
    path = tmp_path / "panel.json"
    arms = ("base", "left", "right", "joint")
    for bits in itertools.product((False, True), repeat=4):
        # Complementary repairs alone suffice, even without a joint-only gain.
        rows = [(False, True, False, True), (False, False, True, True), bits]
        panel = {k: {str(i): row[j] for i, row in enumerate(rows)} for j, k in enumerate(arms)}
        path.write_text(json.dumps(panel))
        lost = any(bits[:3]) and not bits[3]
        assert main(["patch-union", str(path)]) == int(lost)
        report = json.loads(capsys.readouterr().out)
        assert report["lost"] == (["2"] if lost else [])
        assert report["joint_only"] == (["2"] if bits == (False, False, False, True) else [])


def test_dominated_or_incomplete_union(tmp_path):
    path = tmp_path / "panel.json"
    panel = dict(base={"a": False}, left={"a": True}, right={"a": False}, joint={"a": True})
    path.write_text(json.dumps(panel))
    assert main(["patch-union", str(path)]) == 1
    for bad in ({"b": True}, {"a": 1}, {}, None):
        path.write_text(json.dumps(dict(panel, joint=bad)))
        assert main(["patch-union", str(path)]) == 2
