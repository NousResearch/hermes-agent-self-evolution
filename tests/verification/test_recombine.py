import pytest


def test_restore_only_stale_bindings():
    from evolution.verification.recombine import proposals

    base = 'A = 0\nB = 0\nC = 0\n'
    current = 'A = 1\nB = 1\nC = 1\n'
    donor = 'A = 0  # preserve\nB = 0\nC = 2\n'
    assert list(proposals(base, current, donor, limit=3)) == [
        (('A',), 'A = 1  # preserve\nB = 0\nC = 2\n'),
        (('B',), 'A = 0  # preserve\nB = 1\nC = 2\n'),
        (('A', 'B'), 'A = 1  # preserve\nB = 1\nC = 2\n'),
    ]
    assert len(list(proposals(base, current, donor, limit=1))) == 1
    assert not list(proposals(base, current, base, limit=3))
    assert not list(proposals(base, current, 'A = 0\nA = 0\nC = 2\n', limit=3))
    with pytest.raises(ValueError):
        list(proposals(base, current, donor, limit=0))

def test_shared_call_argument_in_changed_function():
    from evolution.verification.recombine import proposals

    base = "A = 0\ndef f(x): return split('a', x)\n"
    current = base.replace('0', '1').replace("'a'", "'b'")
    donor = base.replace('return', 'π = 1; return')
    assert list(proposals(base, current, donor, limit=3))[-1][1] == donor.replace(
        '0', '1').replace("'a'", "'b'")
