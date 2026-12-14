import json

from evolution.verification.cli import main


def plan():
    def receipt(cost):
        return dict(models=["repair"], provider="api", cost=cost, prompt=100, output=20)
    return dict(model="repair", provider="api", objective="efficiency", uses=2,
                attempts={"fail": [receipt(0.1)], "pass": [receipt(0.2)]}, verified=["pass"],
                saving_fraction=0.5, generation_cost=0.25, per_use_cost=0.025)


def test_preflight_charges_failures_and_rejects_exact_ties(tmp_path, capsys):
    path = tmp_path / "plan.json"
    for uses, status, decision in [(1, 1, "reject"), (2, 1, "reject"), (3, 0, "feasible")]:
        path.write_text(json.dumps(dict(plan(), uses=uses)))
        assert main(["generation-budget", str(path)]) == status
        row = json.loads(capsys.readouterr().out)
        assert row["decision"] == decision and row["minimum_uses"] == 3
        assert row["baseline_per_verified"] == 0.3
        assert row["possible_at_full_saving"] == (uses > 0)

def test_invalid_receipts_and_non_efficiency_goals_cannot_pass(tmp_path, capsys):
    path = tmp_path / "plan.json"

    def run(**changes):
        path.write_text(json.dumps(dict(plan(), **{"uses": 10, **changes})))
        return main(["generation-budget", str(path)])

    assert run(objective="quality") == 1
    assert json.loads(capsys.readouterr().out)["decision"] == "review"
    assert run(per_use_cost=0.3) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["minimum_uses"] is None and not result["possible_at_full_saving"]
    for changes in (dict(provider="different"), dict(verified=[]), dict(verified=["pass", "pass"]),
                    dict(model="other"), dict(generation_cost=-1), dict(uses=True), dict(uses=0),
                    dict(saving_fraction=1.01), dict(per_use_cost=float("nan")), dict(objective="typo")):
        assert run(**changes) == 2
