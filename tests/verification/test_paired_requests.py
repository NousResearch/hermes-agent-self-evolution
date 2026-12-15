import json

from evolution.verification.cli import main


def panel():
    def receipt(wire, prompt, price):
        return dict(models=["m"], provider="p", masked="a"*64, body="b"*64,
                    wire=wire*64, gold_hash="c"*64, answer_hash="c"*64,
                    finish=["stop", "stop"], indices=[0], tools_requested=False,
                    prompt=prompt, output=4, cost=price,
                    cache={"cached_tokens": 0, "cache_write_tokens": prompt})
    return dict(model="m", provider="p", pairs=[dict(
        control=receipt("d", 120, 0.01), variant=receipt("e", 100, 0.02))])


def test_prompt_reduction_is_not_a_cost_win(tmp_path, capsys):
    path = tmp_path / "panel.json"
    data = panel()
    path.write_text(json.dumps(data))
    assert main(["paired-requests", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["prompt_saved"] == 20 and result["observed_cost_delta"] == 0.01
    assert result["decision"] == "prompt_only"
    data["pairs"][0]["variant"]["answer_hash"] = "f"*64
    path.write_text(json.dumps(data))
    assert main(["paired-requests", str(path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "hold" and result["variant"]["cost"] == 0.02

def test_reject_incomparable_or_reused_receipts(tmp_path):
    path = tmp_path / "panel.json"
    for change in (dict(masked="0"*64), dict(body="0"*64), dict(gold_hash="0"*64),
                   dict(wire="d"*64), dict(wire="invalid"), dict(provider="other"),
                   dict(cache={"cached_tokens": 0}), dict(cache={"cache_write_tokens": 0}),
                   dict(models=["other"]), dict(cache={}), dict(cache={"cached_tokens": 99,
                   "cache_write_tokens": 2}), dict(indices=[False]), dict(tools_requested=0)):
        data = panel()
        data["pairs"][0]["variant"].update(change)
        path.write_text(json.dumps(data))
        assert main(["paired-requests", str(path)]) == 2
    data = panel()
    data["pairs"] *= 2
    path.write_text(json.dumps(data))
    assert main(["paired-requests", str(path)]) == 2
