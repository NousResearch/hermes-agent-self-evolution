import pytest


ROW = dict(models=["example"], prompt=100, output=5, cost=0.1,
           cache={"cached_tokens": 70, "cache_write_tokens": 10})


def test_charge_all_attempts_and_keep_cache_writes_inside_prompt():
    from evolution.verification.economics import summarize

    attempts = {"failed": [ROW, ROW], "verified": [ROW]}
    assert summarize("example", attempts, {"verified"}) == {
        "model": "example", "attempts": 2, "verified": 1, "requests": 3,
        "prompt": 300, "output": 15, "cost": pytest.approx(0.3),
        "cost_per_verified": pytest.approx(0.3), "cache_reports": 3,
        "cached": 210, "prompt_minus_cached": 90,
    }
    partial = summarize("example", {"a": [ROW, dict(ROW, cache={})]}, set())
    assert partial["cache_reports"] == 1
    assert partial["cost_per_verified"] is partial["cached"] is partial["prompt_minus_cached"] is None

def test_reject_incomplete_or_inconsistent_evidence():
    from evolution.verification.economics import summarize

    for invalid in (dict(models=["other"]), dict(cost=None), dict(cost=-1),
                    dict(cost=float("nan")), dict(cost=True), dict(prompt=False),
                    dict(output=-1), dict(cache={"cached_tokens": 101}),
                    dict(cache={"cached_tokens": None}), dict(cache=False)):
        with pytest.raises(ValueError):
            summarize("example", {"a": [ROW, dict(ROW, **invalid)]}, {"a"})
    for attempts, verified in [({}, set()), ({"a": []}, set()),
                               ({"a": [ROW]}, {"b"}), ({"a": [ROW]}, ["a", "a"])]:
        with pytest.raises(ValueError):
            summarize("example", attempts, verified)
