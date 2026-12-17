"""Compile proposed Kanban test data, never model-supplied Python or format strings."""

from datetime import datetime
from itertools import product


def expand(templates, dates):
    """Map rendered reason strings to proposed epoch, 'absent' or 'reject' outcomes."""
    if not isinstance(templates, list) or not 1 <= len(templates) <= 64:
        raise ValueError("expected 1–64 templates")
    if not isinstance(dates, (tuple, list)) or not 1 <= len(dates) <= 32:
        raise ValueError("expected 1–32 host dates")
    stamps = {}
    for date in dates:
        if type(date) is not str or datetime.fromisoformat(date).isoformat(timespec="seconds") != date:
            raise ValueError("expected YYYY-MM-DDTHH:MM:SS")
        if len(date) != 19:
            raise ValueError("host dates must have no offset")
        for zone, fraction in product(("Z", "+05:30", "-07:00"), ("", ".125", ",125")):
            instant = datetime.fromisoformat(date + fraction.replace(",", ".") + zone.replace("Z", "+00:00"))
            stamps[date + fraction + zone] = int(instant.timestamp())

    panel = {}
    for item in templates:
        if not isinstance(item, dict) or item.keys() != {"pattern", "expect"}:
            raise ValueError("invalid deadline template")
        pattern, expected = item["pattern"], item["expect"]
        if (type(pattern) is not str or len(pattern) > 400 or pattern.count("{STAMP}") != 1
                or type(expected) is not str or expected not in ("deadline", "absent", "reject")):
            raise ValueError("expected one literal {STAMP} and a known outcome")
        for stamp, epoch in stamps.items():
            text = pattern.replace("{STAMP}", stamp)
            value = epoch if expected == "deadline" else expected
            if panel.setdefault(text, value) != value:
                raise ValueError("conflicting expectations for the same reason")
    return panel
