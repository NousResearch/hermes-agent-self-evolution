import json

import pytest

from evolution.verification.cli import main


def panel():
    def receipt(key, actions, cost):
        return dict(id=key, actions=actions, model="model", provider="cloud", wire="a" * 64,
                    prompt=100, output=10, cache_read=20, cache_write=30, cost_nusd=cost)

    return dict(receipts=[receipt("s", ["private-action"], 7), receipt("r", ["retry"], 3),
                          receipt("a", [], 2), receipt("b", [], 2)],
                pairs=[dict(control=dict(ids=["s", "r", "a"], success=True),
                            candidate=dict(ids=["s", "b"], success=True))])


def test_shared_decision_counts_receipt_not_wire(tmp_path, capsys):
    data = panel()
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(data))
    assert main(["shared-decision", str(path)]) == 0
    text = capsys.readouterr().out
    result = json.loads(text)
    assert "private-action" not in text
    assert result["decision"] == "diagnostic_only"
    assert result["unique"] == dict(requests=4, prompt=400, output=40, cache_read=80,
                                    cache_write=120, cost_nusd=14)
    assert result["control"]["cost_nusd"] == 12
    assert result["candidate"]["cost_nusd"] == 9
    data["pairs"][0]["control"]["success"] = False
    path.write_text(json.dumps(data))
    assert main(["shared-decision", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["unique"]["cost_nusd"] == 14


@pytest.mark.parametrize("change", [
    lambda r, p: r.append(dict(r[0])),
    lambda r, p: r.append(dict(r[0], id="unattached")),
    lambda r, p: p.append(p[0]),
    lambda r, p: p[0]["candidate"].update(ids=["s", "a"]),
    lambda r, p: p[0]["candidate"].update(ids=["r", "b"]),
    lambda r, p: p[0]["candidate"].update(ids=["s", "r", "b"]),
    lambda r, p: p[0]["candidate"].update(ids=["s", "s", "b"]),
    lambda r, p: p[0]["candidate"].update(ids=[]),
    lambda r, p: r[-1].update(model="switched"),
    lambda r, p: r[-1].update(cache_read=90),
    lambda r, p: r[-1].update(wire="missing"),
    lambda r, p: p.clear(),
])
def test_invalid_receipt_graph_fails_closed(change, tmp_path):
    data = panel()
    change(data["receipts"], data["pairs"])
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    assert main(["shared-decision", str(path)]) == 2

