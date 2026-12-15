"""Grade observations from scripts/probe_kernel_lifecycle.py without importing Hermes."""
_EXPECTED = dict(parent_before="11", first_read="absent", rotated="42", sibling_read="absent",
                 child_retry="41", sibling_after="17", parent_after="11", reset="absent",
                 live_children=0, tracked_children=0)


def check(panel):
    if not isinstance(panel, dict) or panel.keys() != _EXPECTED.keys():
        raise ValueError("expected complete lifecycle receipt")
    failed = []
    for key, expected in _EXPECTED.items():
        value = panel[key]
        if type(value) is not type(expected) or (isinstance(value, int) and value < 0):
            raise ValueError("invalid kernel observation")
        if value != expected:
            failed.append(key)
    return dict(decision="hold" if failed else "probe_only", failed=failed)
