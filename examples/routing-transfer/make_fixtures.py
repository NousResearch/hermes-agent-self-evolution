"""Regenerate the synthetic routing-transfer fixtures offline (no model, no network).

Run from anywhere:  python examples/routing-transfer/make_fixtures.py

The "model" here is a scripted stand-in whose recorded answers are written to two
catalog-bound traces. It demonstrates the audit mechanism only; it is NOT evidence
about any real model's routing accuracy. The candidate edit helps the lexical proxy
on two requests while the scripted model regresses on one of them -- a gain the
single lexical metric hides and the four-cell audit exposes.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, trace_plan  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_TAG = "synthetic-scripted"

ENTRIES = [
    ("inbox", "triage email messages and replies", "productivity"),
    ("calendar", "schedule events and reminders", "productivity"),
    ("notes", "capture meeting minutes and action items", "productivity"),
]
EDIT = {"notes": "capture meeting minutes action items standup sync huddle"}
EXAMPLES = [
    ("n1", "jot down standup decisions", "notes", "positive"),
    ("n2", "record the huddle outcomes", "notes", "positive"),
    ("n3", "write up the follow ups we agreed", "notes", "positive"),
    ("none1", "totally unrelated plugh", None, "no_skill"),
    ("cal1", "schedule a reminder for the event", "calendar", "positive"),
]
# Scripted model answers per request ID: (original catalog, edited catalog).
MODEL_OUTPUT = {
    "n1": ("notes", "inbox"),
    "n2": ("notes", "notes"),
    "n3": ("notes", "notes"),
    "none1": ("NONE", "NONE"),
    "cal1": ("calendar", "calendar"),
}


def main():
    skills = HERE / "skills"
    for name, desc, cat in ENTRIES:
        d = skills / cat / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n# {name}\n", encoding="utf-8")
    # Load through the same path the CLI uses so catalog order/digest match replay.
    catalog = SkillCatalog.from_skills_dir(skills)
    candidate = catalog.with_descriptions(EDIT)
    ds = RoutingDataset([RoutingExample(i, q, e, "test", k) for i, q, e, k in EXAMPLES])
    ds.save(HERE / "requests.jsonl")
    (HERE / "candidate.json").write_text(json.dumps(EDIT, indent=2) + "\n", encoding="utf-8")
    for arm, pool, index in (("original", catalog, 0), ("candidate", candidate, 1)):
        rows = [dict(tpl, output=MODEL_OUTPUT[ex.id][index], model=MODEL_TAG)
                for ex, tpl in trace_plan(ds, pool)]
        (HERE / f"model_{arm}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({
        "test_pin": ds.digest(),
        "original_catalog": catalog.digest(),
        "candidate_catalog": candidate.digest(),
        "requests": len(ds.examples),
        "model_tag": MODEL_TAG,
    }, indent=2))


if __name__ == "__main__":
    main()