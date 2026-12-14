"""Replay physical row splits of the public knowledge suite, without inference."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from evolution.core.dataset_builder import GoldenCaseError, GoldenDatasetLoader, split_examples


def main():
    rows = GoldenDatasetLoader.read_examples(Path("golden/knowledge-bot/golden.jsonl"))
    # Independent oracle for this suite's explicit rule references.
    rules = {r.case_id for r in rows if r.case_id.startswith("KB-RE-")}
    edges = {(r.case_id, ref) for r in rows for ref in re.findall(r"KB-RE-\d+", r.task_input)
             if ref in rules and ref != r.case_id}
    assert edges
    accepted_leaks = rejected_clean = leaks = 0
    with TemporaryDirectory() as tmp:
        for seed in range(100):
            ds = split_examples(rows, seed=seed)
            part = {r.case_id: i for i, split in enumerate((ds.train, ds.val, ds.holdout)) for r in split}
            leak = any(part[a] != part[b] for a, b in edges)
            leaks += leak
            ds.save(Path(tmp))
            try:
                GoldenDatasetLoader.load(Path(tmp))
            except GoldenCaseError as exc:
                if "case_reference" not in str(exc):
                    raise
                rejected_clean += not leak
            else:
                accepted_leaks += leak
            linked = GoldenDatasetLoader.load(Path("golden/knowledge-bot"), seed=seed)
            linked.save(Path(tmp))
            GoldenDatasetLoader.load(Path(tmp))
    print(f"{len(rows)} rows, {len(edges)} edges; {leaks}/100 crossing, "
          f"{accepted_leaks} accepted leaks, {rejected_clean} rejected clean; 100 grouped reloads OK")


if __name__ == "__main__":
    main()
