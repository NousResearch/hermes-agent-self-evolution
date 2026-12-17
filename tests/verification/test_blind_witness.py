import json
from hashlib import sha256

from evolution.verification.cli import main


def test_only_single_component_disagreements_survive_and_order_is_immaterial(tmp_path, capsys):
    path = tmp_path / "panel.json"
    a, b, c, d, base, x, y = sorted(sha256(bytes([i])).hexdigest() for i in range(7))
    left = [b, base, x, x, base, y, y, base]
    right = [c, base, x, base, x, y, base, y]
    mixed = [a, base, x, x, x, y, y, base]
    later = [d, base, x, x, base, y, y, base]

    def run(rows, code):
        path.write_text(json.dumps(rows))
        assert main(["blind-witness", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)

    panel = [later, right, mixed, left, left]
    result = run(panel, 0)
    assert result == run(panel[::-1], 0)
    assert result == dict(decision="review_only", selected=[b, c], eligible=[2, 1], distinct=4)
    assert run([left, mixed], 1)["selected"] is None
    run([left, [b, *right[1:]]], 2)
    run([left + [True], right], 2)
    run([left, [False, *right[1:]]], 2)
