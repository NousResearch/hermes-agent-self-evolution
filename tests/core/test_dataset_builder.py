"""Tests for dataset splitting and synthetic test-case parsing."""

from evolution.core.dataset_builder import EvalExample, _extract_json_array, split_examples


def _ex(i, group=""):
    return EvalExample(task_input=f"task {i}", expected_behavior="b", source="hermes", group=group)


def test_groups_never_straddle_splits_and_holdout_is_nonempty():
    examples = [_ex(i, group=f"s{i % 4}") for i in range(12)]  # 4 sessions x 3 turns
    ds = split_examples(examples)
    where = {}
    for name in ("train", "val", "holdout"):
        for ex in getattr(ds, name):
            where.setdefault(ex.group, set()).add(name)
    assert all(len(splits) == 1 for splits in where.values())
    assert ds.train and ds.val and ds.holdout
    assert split_examples(examples).holdout == ds.holdout  # deterministic


def test_ungrouped_split_hits_ratios():
    ds = split_examples([_ex(i) for i in range(20)])
    assert (len(ds.train), len(ds.val), len(ds.holdout)) == (10, 5, 5)


def test_extract_json_array_from_messy_output():
    text = 'Sure! Note {braces} here.\n```json\n{"test_cases": [{"task_input": "a", "expected_behavior": "b"}]}\n```'
    assert _extract_json_array(text) == [{"task_input": "a", "expected_behavior": "b"}]
