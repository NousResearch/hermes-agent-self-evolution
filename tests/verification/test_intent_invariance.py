import json

from evolution.verification.cli import main


def test_intent_invariance(tmp_path, capsys):
    receipt = tmp_path / "receipt"
    panel = {source: {case: [True, True] for case in ("runtime", "quoted", "newer")}
             for source in ("kanban", "todo")}

    panel["todo"]["bare"] = [False, False]

    def check():
        receipt.write_text(json.dumps(panel))
        return main(["intent-invariance", str(receipt)])

    assert check() == 0
    capsys.readouterr()
    panel["kanban"]["runtime"][0] = False
    panel["todo"]["newer"][1] = False
    assert check() == 1
    assert json.loads(capsys.readouterr().out)["failed"] == ["kanban/runtime/anchor", "todo/newer/memory"]
    panel["todo"]["quoted"] = [True, 1]
    assert check() == 2
    del panel["todo"]
    assert check() == 2
