"""Local split audit on deduplicated importer rows, before skill selection. No LMs."""
import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from statistics import median

from evolution.core.dataset_builder import EvalExample, split_examples
from evolution.core.external_importers import HermesSessionImporter
from evolution.core.session_import import group_key, normalize_prompt


def components(db):
    # Independent oracle: undirected connected components, not ancestor walks.
    edges = defaultdict(set)
    with closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
        for child, parent in conn.execute("SELECT id, parent_session_id FROM sessions"):
            if parent not in (None, ""):
                edges[child].add(parent)
                edges[parent].add(child)
    labels = {}
    for node in edges:
        if node not in labels:
            todo = [node]
            while todo:
                item = todo.pop()
                if item not in labels:
                    labels[item] = node
                    todo.extend(edges[item])
    return labels


def collect(db):
    labels = components(db)
    seen, pairs = set(), []
    for row in HermesSessionImporter._extract_from_state_db(db):
        key = sha256(normalize_prompt(row["task_input"]).encode()).digest()
        if key in seen:
            continue
        seen.add(key)
        sid = row["session_id"]
        old = group_key({"source": "hermes", "session_id": sid})
        pairs.append((old, group_key(row), labels.get(sid, sid)))
    if len({r[2] for r in pairs}) < 3:
        raise ValueError("Need three independent conversations")
    if len(set((b, c) for _, b, c in pairs)) != len({r[2] for r in pairs}) or (
        len({r[1] for r in pairs}) != len({r[2] for r in pairs})
    ):
        raise ValueError("Grouping disagrees with graph; retry on stable data")
    return pairs


def audit(pairs, column):
    examples = [EvalExample(str(i), "unused", source="hermes", group=r[column])
                for i, r in enumerate(pairs)]
    results = defaultdict(list)
    for seed in range(100):
        ds = split_examples(examples, seed=seed)
        train, val, hold = [[pairs[int(e.task_input)][2] for e in split]
                            for split in (ds.train, ds.val, ds.holdout)]
        shared = (set(train) | set(val)) & set(hold)
        overlap = sum(x in shared for x in hold)
        results["crossing_components"].append(len(shared | (set(train) & set(val))))
        results["shared_holdout_rows"].append(overlap)
        results["holdout_rows"].append(len(hold))
        results["shared_percent"].append(100 * overlap / len(hold))
    if column == 1 and any(results["crossing_components"]):
        raise ValueError("Lineage crossed split boundaries")
    for name, values in results.items():
        print(name, *(round(f(values), 3) for f in (min, median, max)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    rows = collect(parser.parse_args().db)
    print("unique prompts", len(rows))
    for index, variant in enumerate(("physical", "lineage")):
        print(variant, len({r[index] for r in rows}), "groups; min median max")
        audit(rows, index)
