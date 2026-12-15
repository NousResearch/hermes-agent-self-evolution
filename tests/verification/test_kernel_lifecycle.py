import json

from evolution.verification.cli import main


def test_continuity_cannot_offset_sibling_leak_or_process_retention(tmp_path, capsys):
    path = tmp_path / "probe.json"
    good = dict(parent_before="11", first_read="absent", rotated="42", sibling_read="absent",
                child_retry="41", sibling_after="17", parent_after="11", reset="absent",
                live_children=0, tracked_children=0)
    for key, value in [("rotated", "missing"), ("sibling_read", "41"), ("sibling_after", "missing"),
                       ("live_children", 1), ("tracked_children", 1), ("reset", "17")]:
        path.write_text(json.dumps(dict(good, **{key: value})))
        assert main(["kernel-lifecycle", str(path)]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report == {"decision": "hold", "failed": [key]}
    path.write_text(json.dumps(good))
    assert main(["kernel-lifecycle", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "probe_only"
    for bad in [dict(good, live_children=False), dict(good, tracked_children=-1), {}]:
        path.write_text(json.dumps(bad))
        assert main(["kernel-lifecycle", str(path)]) == 2
