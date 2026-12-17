import json

from evolution.verification.cli import main


def test_equal_counts_can_hide_wrong_tool_and_wrong_cell(tmp_path, capsys):
    path = tmp_path / "rows.json"
    rows = [
        ["seed", "success", False, 1, ["read_file"]],
        ["define", "success", True, 0, []],
        ["invoke", "success", True, 2, ["read_file", "read_file"]],
        ["shadow", "success", True, 1, ["search_files"]],
        ["late_error", "error", True, 1, ["read_file"]],
        ["reset", "success", False, 0, []],
    ]

    def run(code):
        path.write_text(json.dumps(rows))
        assert main(["nested-dispatch", str(path)]) == code
        if code != 2:
            return json.loads(capsys.readouterr().out)["failed"]

    assert run(0) == []
    rows[3][4], rows[4][4] = rows[4][4], rows[3][4]
    assert run(1) == ["shadow", "late_error"]
    rows[2][3] = 0
    assert run(1) == ["invoke", "shadow", "late_error"]
    rows[2][3] = False
    run(2)
    rows.pop()
    run(2)
