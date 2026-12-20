"""Offline paired replay of process-handle predictions. Never dispatch a tool or model."""
import argparse
import hashlib
import json
from pathlib import Path

from evolution.core.process_outcome import assess
from tests.skills.check_schema_transfer import fixtures


def process_cases(root, targets):
    templates = {gold["action"]: (name, task, gold, prompt)
                 for name, task, gold, prompt in fixtures(root)
                 if name == "process_manage" and "session_id" in gold}
    for i, target in enumerate(targets):
        name, task, gold, prompt = templates[("poll", "wait", "log")[i % 3]]
        yield name, task.replace(gold["session_id"], target), dict(gold, session_id=target), prompt


def replay(cases, visible, rows, model):
    if not cases or not model.strip() or not isinstance(visible, list):
        raise ValueError("Expected cases, a model ID and a complete visible ID list")
    arms = ("baseline", "direct")
    counts = {arm: dict(total=0, literal=0, resolved=0) for arm in arms}
    pending = {(i, a) for i in range(len(cases)) for a in range(2)}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected one prediction object per line")
        i, arm = row.get("index"), row.get("arm")
        if type(i) is not int or type(arm) is not int or (i, arm) not in pending:
            raise ValueError("Duplicate or unexpected process fixture/arm")
        pending.remove((i, arm))
        calls = row.get("calls")
        if (type(row.get("rep")) is not int or row["rep"] != 0
                or row.get("verified") is not True or row.get("model") != model
                or row.get("sha") != hashlib.sha256(json.dumps(cases[i]).encode()).hexdigest()
                or not isinstance(calls, list) or not calls
                or any(not isinstance(c, dict) or c.get("model") != model or c.get("reason") != "stop"
                       for c in calls)
                or "error" not in row or row["error"] not in (None, "parse") or "output" not in row
                or (row["error"] is None and not isinstance(row["output"], str))):
            raise ValueError("Unverified, incomplete or mismatched process prediction")
        outcome = assess(cases[i][2], "" if row.get("error") else row["output"], visible)
        score = counts[arms[arm]]
        score["total"] += 1
        score["literal"] += outcome.literal
        score["resolved"] += outcome.resolves_target
    if pending:
        raise ValueError("Missing process predictions")
    return counts


def _receipt(line):
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate prediction field")
        return fields

    return json.loads(line, object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Hermes checkout used for the recorded prompts")
    parser.add_argument("targets", type=Path, help="ordered JSON list of generated target IDs")
    parser.add_argument("visible", type=Path, help="complete visible ID snapshot (JSON list)")
    parser.add_argument("predictions", type=Path, help="paired JSONL for one model")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    targets = json.loads(args.targets.read_text(encoding="utf-8"))
    if not isinstance(targets, list):
        parser.error("targets must be a JSON list")
    cases = list(process_cases(args.root, targets))
    visible = json.loads(args.visible.read_text(encoding="utf-8"))
    with args.predictions.open(encoding="utf-8") as stream:
        print(json.dumps(replay(cases, visible, map(_receipt, stream), args.model)))


if __name__ == "__main__":
    main()
