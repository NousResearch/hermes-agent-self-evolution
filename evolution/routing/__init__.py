"""Cross-skill routing (discovery) evaluation — offline oracle for description edits.

Stable API (see docs/routing.md):
    SkillCatalog.from_skills_dir, SkillCatalog.with_descriptions
    RoutingDataset.load / .split / .digest, check_integrity
    LexicalSelector, calibrate_lexical, parse_selection, PredictionsSelector, text_selector
    evaluate, compare, regression_gate, GatePolicy
"""

from evolution.routing.catalog import SkillCatalog, SkillEntry, validate_candidate
from evolution.routing.dataset import RoutingDataset, RoutingExample, check_integrity, examples_from_events
from evolution.routing.evaluate import (
    GatePolicy, GateResult, PairedComparison, RoutingMetrics, calibrate_lexical, compare,
    evaluate, is_correct, mcnemar_p, regression_gate,
)
from evolution.routing.selectors import (
    Decision, LexicalSelector, PredictionsSelector, RandomSelector, parse_selection, text_selector,
)

__all__ = [
    "SkillCatalog", "SkillEntry", "validate_candidate",
    "RoutingDataset", "RoutingExample", "check_integrity", "examples_from_events",
    "GatePolicy", "GateResult", "PairedComparison", "RoutingMetrics", "calibrate_lexical", "compare",
    "evaluate", "is_correct", "mcnemar_p", "regression_gate",
    "Decision", "LexicalSelector", "PredictionsSelector", "RandomSelector", "parse_selection", "text_selector",
]
