"""Offline payback screen for a single serial verification batch."""


import re


_DIGEST = re.compile(r"[0-9a-f]{64}")


_ALL = object()


def screen(*, control, variant, setup_ns, calibration_ns, audit_ns, target_bps, eligible=_ALL):
    for value in (setup_ns, calibration_ns, audit_ns, target_bps):
        if type(value) is not int or value < 0:
            raise ValueError("expected nonnegative integer costs and basis points")
    if target_bps >= 10000:
        raise ValueError("target must be below 100%")
    if (not isinstance(control, dict) or not control or not isinstance(variant, dict)
            or control.keys() != variant.keys()):
        raise ValueError("expected matching nonempty source rosters")
    for key, left in control.items():
        if not _DIGEST.fullmatch(key):
            raise ValueError("invalid source digest")
        for row in (left, variant[key]):
            if (not isinstance(row, dict) or row.keys() != {"ns", "verdict"}
                    or type(row["ns"]) is not int or row["ns"] <= 0
                    or not _DIGEST.fullmatch(row["verdict"])):
                raise ValueError("expected positive nanoseconds and a verdict digest")
        if left["verdict"] != variant[key]["verdict"]:
            raise ValueError("grade changed for a matched source")

    measured = len(control)
    if eligible is not _ALL:
        if (not isinstance(eligible, list) or not eligible or len(set(eligible)) != len(eligible)
                or not set(eligible) <= control.keys()):
            raise ValueError("expected distinct eligible sources from the measured roster")
        control = {key: control[key] for key in eligible}
        variant = {key: variant[key] for key in eligible}
    fixed = setup_ns + calibration_ns + audit_ns
    count = len(control)
    elapsed = sum(row["ns"] for row in control.values())
    warm = sum(row["ns"] for row in variant.values())
    # Margin over the target, scaled by 10,000 for exact strict comparisons.
    margins = [(10000 - target_bps) * row["ns"] - 10000 * variant[key]["ns"]
               for key, row in control.items()]
    total = sum(margins)
    return dict(pairs=count, excluded=measured - count, control_ns=elapsed, variant_ns=warm + fixed,
                net_ns=elapsed - warm - fixed,
                target_uses=(fixed * 10000 * count // total + 1 if total > 0 else None),
                meets_target=total > fixed * 10000,
                hold=total - max(0, max(margins)) <= fixed * 10000)
