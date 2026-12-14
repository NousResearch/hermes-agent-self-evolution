import json

from evolution.verification.cli import main


def arm(*batches, success=True):
    return dict(model="m", provider="p", initial="a" * 64, success=success,
                turns=[dict(actions=list(b), prompt=100, output=10, cache_read=5,
                            cache_write=0, cost_nusd=12) for b in (*batches, ())])


def test_detour_then_recovery_still_charges_failed_task(tmp_path, capsys):
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(dict(control=arm("a", "bc"),
                                    candidate=arm("a", "bx", "c", success=False))))
    assert main(["action-divergence", str(path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["first_batch"] == 2
    assert result["later_matched"] == 1
    assert (result["added"], result["omitted"]) == (1, 0)
    assert result["delta"]["requests"] == 1
    assert result["delta"]["cost_nusd"] == 12
    assert result["decision"] == "hold"

def test_parallel_order_is_immaterial_but_multiplicity_and_receipts_matter(tmp_path, capsys):
    path = tmp_path / "panel.json"
    for batch, first in [("baa", None), ("ba", 1)]:
        path.write_text(json.dumps(dict(control=arm("aab"), candidate=arm(batch))))
        assert main(["action-divergence", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["first_batch"] == first
    for key, value in [("model", "other"), ("initial", "b" * 64), ("success", 1),
                       ("turns", []), ("turns", arm("a")["turns"][:-1])]:
        path.write_text(json.dumps(dict(control=arm(), candidate={**arm(), key: value})))
        assert main(["action-divergence", str(path)]) == 2
    for key, value in [("cost_nusd", -1), ("cache_read", 101), ("output", True),
                       ("actions", "abc"), ("actions", []), ("actions", [""])]:
        bad = arm("a")
        bad["turns"][0][key] = value
        path.write_text(json.dumps(dict(control=arm(), candidate=bad)))
        assert main(["action-divergence", str(path)]) == 2
