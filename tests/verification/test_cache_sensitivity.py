import json

from evolution.verification.cli import main


def panel():
    def run(cost):
        return [dict(models=["m"], provider="p", prompt=n, output=1, cost=price,
                     cache=dict(cached_tokens=r, cache_write_tokens=n-r-3))
                for n, r, price in [(103, 0, 0.01), (203, 200, cost)]]
    return dict(model="m", provider="p", control=run(0.002), variant=run(0.001),
                write_premium_per_million=10, residual_tokens=3)


def test_equal_later_reuse_can_hide_a_one_sided_tie(tmp_path, capsys):
    path = tmp_path / "pair.json"
    for reads, code, verdict in [(200, 1, "replicate"), (199, 0, "variant")]:
        data = panel()
        data["variant"][1]["cache"] = dict(cached_tokens=reads, cache_write_tokens=200-reads)
        path.write_text(json.dumps(data))
        assert main(["cache-sensitivity", str(path)]) == code
        result = json.loads(capsys.readouterr().out)
        assert result["decision"] == verdict
        assert result["observed_delta"] == -0.001
        assert result["control_excess"] == 100 and result["variant_excess"] == reads-100
        assert result["maximum_delta"] == (0 if reads == 200 else -0.00001)

def test_incompatible_meter_conventions_are_not_evidence(tmp_path):
    path = tmp_path / "pair.json"
    for change in (dict(provider="other"), dict(models=["other"]), dict(cache={}),
                   dict(cache=dict(cached_tokens=0, cache_write_tokens=0)),
                   dict(cache=dict(cached_tokens=201, cache_write_tokens=-1)),
                   dict(cache=dict(cached_tokens=199, cache_write_tokens=True)),
                   dict(prompt=53, cache=dict(cached_tokens=50, cache_write_tokens=0))):
        data = panel()
        data["variant"][1].update(change)
        path.write_text(json.dumps(data))
        assert main(["cache-sensitivity", str(path)]) == 2
    for change in (dict(control=[]), dict(residual_tokens=True), dict(write_premium_per_million=0)):
        path.write_text(json.dumps(dict(panel(), **change)))
        assert main(["cache-sensitivity", str(path)]) == 2
