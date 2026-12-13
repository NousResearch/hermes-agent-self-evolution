"""Evaluation dataset generation for hermes-agent-self-evolution.

Sources:
A) Synthetic generation — LLM reads a skill/tool/prompt and generates test cases
B) SessionDB mining — extract real usage patterns and score with LLM-as-judge
C) Golden sets — hand-curated JSONL files
"""

import json
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import dspy

from evolution.core.config import EvolutionConfig


@dataclass
class EvalExample:
    """A single evaluation example."""
    task_input: str  # What the user asks
    expected_behavior: str  # Rubric — what a good response looks like
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"  # Category for stratified eval
    source: str = "synthetic"  # synthetic, sessiondb, golden
    # Examples sharing a group (e.g. turns mined from one conversation) are
    # always placed in the same split, so near-duplicates can't leak from
    # train into holdout. Empty = the example is its own group.
    group: str = ""

    def to_dict(self) -> dict:
        d = {
            "task_input": self.task_input,
            "expected_behavior": self.expected_behavior,
            "difficulty": self.difficulty,
            "category": self.category,
            "source": self.source,
        }
        if self.group:
            d["group"] = self.group
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EvalExample":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class EvalDataset:
    """Train/val/holdout split of evaluation examples."""
    train: list[EvalExample] = field(default_factory=list)
    val: list[EvalExample] = field(default_factory=list)
    holdout: list[EvalExample] = field(default_factory=list)

    @property
    def all_examples(self) -> list[EvalExample]:
        return self.train + self.val + self.holdout

    def save(self, path: Path):
        """Save dataset splits to JSONL files."""
        path.mkdir(parents=True, exist_ok=True)
        for split_name, split_data in [("train", self.train), ("val", self.val), ("holdout", self.holdout)]:
            with open(path / f"{split_name}.jsonl", "w", encoding="utf-8") as f:
                for ex in split_data:
                    f.write(json.dumps(ex.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path) -> "EvalDataset":
        """Load dataset splits from JSONL files."""
        dataset = cls()
        for split_name in ["train", "val", "holdout"]:
            split_file = path / f"{split_name}.jsonl"
            if split_file.exists():
                examples = []
                with open(split_file, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            examples.append(EvalExample.from_dict(json.loads(line)))
                setattr(dataset, split_name, examples)
        return dataset

    def to_dspy_examples(self, split: str = "train") -> list[dspy.Example]:
        """Convert a split to DSPy Example objects."""
        data = getattr(self, split)
        return [
            dspy.Example(
                task_input=ex.task_input,
                expected_behavior=ex.expected_behavior,
            ).with_inputs("task_input")
            for ex in data
        ]


def split_examples(
    examples: list[EvalExample],
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    seed: int = 0,
) -> EvalDataset:
    """Deterministic, group-aware train/val/holdout split.

    Examples with the same ``group`` always land in the same split. Groups are
    shuffled with ``seed`` (never the global RNG), the first three groups seed
    train/val/holdout so each is non-empty whenever there are at least three
    groups, and every remaining group goes to the split furthest below its
    target size — so ungrouped data hits the requested ratios closely.
    """
    groups: dict[str, list[EvalExample]] = {}
    for i, ex in enumerate(examples):
        key = f"{ex.source}:{ex.group}" if ex.group else f"__example_{i}"
        groups.setdefault(key, []).append(ex)

    ordered = [groups[k] for k in sorted(groups)]
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)  # place big groups while there is room

    dataset = EvalDataset()
    splits = (dataset.train, dataset.val, dataset.holdout)
    n = len(examples)
    holdout_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    targets = (n * train_ratio, n * val_ratio, n * holdout_ratio)
    for split, group in zip(splits, ordered[:3]):
        split.extend(group)
    for group in ordered[3:]:
        idx = max(range(3), key=lambda i: (targets[i] - len(splits[i]), -i))
        splits[idx].extend(group)
    return dataset


def _extract_json_array(text: str) -> Optional[list]:
    """Pull a JSON array of test cases out of free-form LLM output.

    Handles clean JSON, ```json fences, prose before/after the JSON, and an
    object wrapper such as {"test_cases": [...]}.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            for v in value.values():
                if isinstance(v, list):
                    return v
    return None


def _as_text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


class SyntheticDatasetBuilder:
    """Generate evaluation datasets using a strong LLM.

    Reads the target artifact (skill file, tool description, etc.)
    and generates realistic (task_input, expected_behavior) pairs.
    """

    class GenerateTestCases(dspy.Signature):
        """Generate realistic evaluation test cases for an agent skill or tool.

        Given the full text of a skill/tool description, generate diverse test cases
        that would exercise different aspects of the skill. Each test case should include:
        - A realistic task_input (what a user would actually ask)
        - An expected_behavior rubric (what a good response should contain/do, NOT exact text)
        - A difficulty level (easy, medium, hard)
        - A category (what aspect of the skill this tests)
        """
        artifact_text: str = dspy.InputField(desc="The full text of the skill/tool/prompt being tested")
        artifact_type: str = dspy.InputField(desc="Type: 'skill', 'tool_description', or 'prompt_section'")
        num_cases: int = dspy.InputField(desc="Number of test cases to generate")
        test_cases: str = dspy.OutputField(desc="JSON array of test cases, each with: task_input, expected_behavior, difficulty, category")

    def __init__(self, config: EvolutionConfig, *, lm=None):
        self.config = config
        self.lm = lm
        self.generator = dspy.ChainOfThought(self.GenerateTestCases)

    def generate(
        self,
        artifact_text: str,
        artifact_type: str = "skill",
        num_cases: Optional[int] = None,
    ) -> EvalDataset:
        """Generate a full eval dataset with train/val/holdout splits."""

        n = num_cases or self.config.eval_dataset_size

        # Configure DSPy to use the judge model for generation
        lm = self.lm if self.lm is not None else dspy.LM(self.config.judge_model)

        with dspy.context(lm=lm):
            result = self.generator(
                artifact_text=artifact_text,
                artifact_type=artifact_type,
                num_cases=n,
            )

        cases_raw = _extract_json_array(result.test_cases)
        if cases_raw is None:
            raise ValueError(f"Could not parse test cases from LLM output: {str(result.test_cases)[:200]}")

        examples = []
        for c in cases_raw:
            if not isinstance(c, dict):
                continue
            task_input = _as_text(c.get("task_input"))
            expected = _as_text(c.get("expected_behavior"))
            if not task_input or not expected:
                continue
            difficulty = _as_text(c.get("difficulty")).lower()
            examples.append(EvalExample(
                task_input=task_input,
                expected_behavior=expected,
                difficulty=difficulty if difficulty in ("easy", "medium", "hard") else "medium",
                category=_as_text(c.get("category")) or "general",
                source="synthetic",
            ))
        if not examples:
            raise ValueError("LLM returned no usable test cases (each needs task_input and expected_behavior)")

        return split_examples(examples, self.config.train_ratio, self.config.val_ratio)


class GoldenDatasetLoader:
    """Load hand-curated evaluation datasets from JSONL files."""

    @staticmethod
    def load(path: Path) -> EvalDataset:
        """Load a golden dataset. If no splits exist, auto-split the single file."""
        if (path / "train.jsonl").exists():
            return EvalDataset.load(path)

        # Single file — auto-split
        golden_file = path if path.suffix == ".jsonl" else path / "golden.jsonl"
        if not golden_file.exists():
            raise FileNotFoundError(f"No golden dataset found at {golden_file}")

        examples = []
        with open(golden_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(EvalExample.from_dict(json.loads(line)))

        return split_examples(examples)