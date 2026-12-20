import hashlib
import json

from evolution.verification.cli import main


def test_decision_bound_delivery(tmp_path, capsys):
    scope = dict(case="demo", model="model", provider="fixture", decision=3)
    args = {"name": "style"}
    text = "Use sentence case."
    digest = hashlib.sha256(text.encode()).hexdigest()
    call = dict(id="c1", batch=1, args=args, sha256=digest)
    ledger = dict(**scope, rules={"title": ["c1"]}, calls=[call])
    receipt = dict(id="c1", batch=1, text=text)
    events = [dict(id="c1", kind="call", tool="skill_view", args=args),
              dict(id="c1", kind="result", text=text)]
    capture = dict(**scope, receipts=[receipt], events=events)
    plan, trace = tmp_path / "ledger", tmp_path / "capture"

    def run(code, **updates):
        plan.write_text(json.dumps(ledger))
        trace.write_text(json.dumps({**capture, **updates}))
        pin = hashlib.sha256(plan.read_bytes()).hexdigest()
        assert main(["instruction-delivery", str(plan), str(trace), "--sha256", pin]) == code
        output = capsys.readouterr().out
        assert text not in output
        return json.loads(output) if output else None

    assert run(0)["decision"] == "evidence_only"
    assert run(1, events=None)["unknown"] == 1
    for rows in (events[::-1], events * 2, [events[0], dict(events[1], text="Use")],
                 [dict(events[0], args={"name": "other"}), events[1]]):
        assert run(1, events=rows)["not_exact"] == 1
    run(1, receipts=[dict(receipt, batch=3)])
    run(1, receipts=[dict(receipt, id="other")], events=[dict(x, id="other") for x in events])
    run(1, events=[events[0], dict(events[1], is_error=True)])
    run(1, receipts=[receipt, receipt])
    run(2, case="other")
    run(2, decision=True)
    ledger["calls"].append(dict(call, id="c2", args={**args, "file_path": "references/x.md"},
                                owner="c1", batch=2))
    ledger["rules"] = {"title": ["c2"]}
    child = [dict(events[0], id="c2", args=ledger["calls"][1]["args"]), dict(events[1], id="c2")]
    delivered = [receipt, dict(receipt, id="c2", batch=2)]
    run(0, receipts=delivered, events=events + child)
    run(1, receipts=delivered, events=child + events)
    run(1, receipts=[dict(receipt, batch=2), delivered[1]], events=events + child)
    run(1)  # another call in the ledger is not a substitute
    ledger["rules"]["title"].append("c1")
    run(0)  # explicitly allowed substitute
    assert main(["instruction-delivery", str(plan), str(trace), "--sha256", "0" * 64]) == 2
    assert "digest mismatch" in capsys.readouterr().err
    run(0, receipts=delivered, events=events + [child[0], dict(child[1], text="")])
    run(1, events=[events[0], dict(events[1], text="")])
    run(1, receipts=[dict(receipt, text="")])
    run(2, events=events + [{"id": "unknown"}])
    run(2, receipts=[receipt, {"id": "unknown"}])
    run(2, complete=False)
    run(2, events=events + [dict(events[0], id="x")] * 2)
    ledger["calls"].append(call)
    run(2)
