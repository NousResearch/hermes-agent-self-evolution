from evolution.verification.pipe_variants import expand


def test_padding_and_unquoting_change_only_one_cell_at_a_time():
    panel = expand(["left", "`x|y`", "`c|d`"])
    assert len(panel) == 4
    assert panel["| left | `x | y` | `c|d` |"] == ["left", "`x | y`", "`c|d`"]
    assert panel["| left | x | y | `c|d` |"] == ["left", "x", "y", "`c|d`"]


def test_abstain_on_ambiguous_cells_and_retain_escaped_neighbors():
    for cell in ["`| a |`", "``x|y``", "`x | y`", r"`a\|b`", "`a||b`", "`x|y\nz`"]:
        assert not expand([cell])
    assert expand([r"a\|b", "`x|y`"])[r"| a\|b | x | y |"] == [r"a\|b", "x", "y"]
