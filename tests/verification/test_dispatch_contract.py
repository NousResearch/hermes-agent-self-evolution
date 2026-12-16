import hashlib
import json

from evolution.verification.cli import main


def test_dispatch_contract(tmp_path, capsys):
    plan, evidence = tmp_path / "plan", tmp_path / "evidence"
    sent, denied, missed = [1, False, True], [0, True, False], [0, False, False]
    plan.write_text(json.dumps({"allow": [True, denied], "deny": [False, missed]}))
    pin = hashlib.sha256(plan.read_bytes()).hexdigest()

    def run(allow, deny):
        evidence.write_text(json.dumps({"commitment": pin, "observed": {"allow": allow, "deny": deny}}))
        return main(["dispatch-contract", str(plan), str(evidence), "--sha256", pin])

    # The deny case still fails, but now it ran a handler before returning an error.
    assert run(sent, [1, True, False]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["gained"] == ["allow"] and not result["lost"]
    assert result["forbidden"] == result["new_forbidden"] == ["deny"]
    assert run(sent, denied) == 0
    assert run(denied, missed) == 1
    assert run([2, False, False], denied) == 1
    assert run([1, False, False], denied) == 1
    for bad in ([True, False, True], [0, True, True], [-1, False, False], [1, 0, True]):
        assert run(bad, denied) == 2
    plan.write_text("{}")
    assert run(sent, denied) == 2
