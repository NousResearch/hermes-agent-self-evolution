"""EvolutionConfig.max_skill_size honors the EVO_MAX_SKILL_SIZE override.

A skill that already sits near the 15,000-char cap leaves the proposer almost
no room: the body budget is ``min(raw * (1 + growth), max_skill_size)`` and
every proposal is rejected by the size check before it can be evaluated.
``EVO_MAX_SKILL_SIZE`` lets operators widen the cap for a run without editing
the dataclass default.
"""

from evolution.core.config import EvolutionConfig


def test_max_skill_size_defaults_to_15000(monkeypatch):
    monkeypatch.delenv("EVO_MAX_SKILL_SIZE", raising=False)
    assert EvolutionConfig().max_skill_size == 15_000


def test_max_skill_size_honors_env_override(monkeypatch):
    monkeypatch.setenv("EVO_MAX_SKILL_SIZE", "16500")
    assert EvolutionConfig().max_skill_size == 16_500
