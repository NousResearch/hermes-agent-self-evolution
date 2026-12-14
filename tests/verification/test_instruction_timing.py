import json

from evolution.verification.cli import main


def panel():
    return dict(model="m", provider="p", minimum_percent=5, required=["core", "test"],
                cases=[dict(id="case", family="family", model="m", provider="p",
                            baseline=100, initial=85, deliveries=[dict(batch=1, tokens=10)],
                            rules={"core": dict(ready=0, first=1), "test": dict(ready=1, first=2)})])


def test_delivery_is_only_visible_in_the_next_decision(tmp_path, capsys):
    path = tmp_path / "case.json"
    for first, code in [(2, 0), (1, 1), (None, 0)]:
        data = panel()
        data["cases"][0]["rules"]["test"]["first"] = first
        path.write_text(json.dumps(data))
        assert main(["instruction-timing", str(path)]) == code
        out = json.loads(capsys.readouterr().out)
        assert out["saved"] == 5 and out["late"] == int(first == 1)
        assert out["decision"] == ("hold" if code else "screen_only")

def test_reject_incomplete_timing_or_unmetered_delivery(tmp_path):
    path = tmp_path / "case.json"
    for change in [dict(provider="elsewhere"), dict(model="other"), dict(deliveries=[]),
                   dict(baseline=True), dict(initial=0), dict(rules={}), dict(family=""),
                   dict(deliveries=[dict(batch=1, tokens=-1)])]:
        data = panel()
        data["cases"][0].update(change)
        path.write_text(json.dumps(data))
        assert main(["instruction-timing", str(path)]) == 2
    data = panel()
    data["cases"] *= 2
    path.write_text(json.dumps(data))
    assert main(["instruction-timing", str(path)]) == 2
