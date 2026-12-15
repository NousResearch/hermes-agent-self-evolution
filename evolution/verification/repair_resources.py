"""Optional resource veto for a paired, externally measured repair panel."""
from fractions import Fraction
import re
from statistics import median


def _positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError("expected a positive integer resource measurement or limit")
    return value


def _read(run, cases):
    data = run["resources"]
    if any(data[key] != run["report"][key] for key in ("source_sha256", "runtime")):
        raise ValueError("resource evidence differs from tested source or runtime")
    rows = data["samples"]
    if not isinstance(rows, list) or len(rows) != len(cases):
        raise ValueError("incomplete resource observations")
    cpu = []
    for digest, row in zip(cases, rows):
        if not isinstance(row, list) or len(row) != 3 or row[0] != digest or type(row[1]) is not bool:
            raise ValueError("expected ordered [case digest, output correct, median CPU ns] rows")
        cpu.append(_positive(row[2]))
    return cpu, _positive(data["peak_rss_bytes"]), all(row[1] for row in rows)


def screen(*, baseline, candidate, cases, cpu_percent, rss_percent):
    """Apply exact inclusive ceilings; this cannot promote a failed behavioral result."""
    if (not isinstance(cases, list) or not cases
            or not all(isinstance(c, str) and re.fullmatch(r"[0-9a-f]{64}", c) for c in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError("expected distinct frozen case digests")
    before, base_peak, clean = _read(baseline, cases)
    if not clean:
        raise ValueError("resource controls must already succeed on baseline")
    after, peak, correct = _read(candidate, cases)
    cpu = median(Fraction(b, a) for a, b in zip(before, after))
    rss = Fraction(peak, base_peak)
    return dict(cases=len(cases), correct=correct, median_cpu_ratio=float(cpu), peak_rss_ratio=float(rss),
                cpu_ok=cpu * 100 <= _positive(cpu_percent), rss_ok=rss * 100 <= _positive(rss_percent))
