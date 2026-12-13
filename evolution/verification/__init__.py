"""Objective, fail-closed verification of evolved artifacts (see docs/gates.md)."""

from evolution.verification.arxiv import Paper, VerificationError, grade, split_by_paper
from evolution.verification.harness import evaluate, freeze, hidden_questions, replay, seal

__all__ = ["Paper", "VerificationError", "grade", "split_by_paper",
           "evaluate", "freeze", "hidden_questions", "replay", "seal"]
