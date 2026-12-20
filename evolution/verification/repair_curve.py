"""Retrospective checkpoints for one trusted, independently graded repair run."""


def curve(rows, *, completed, limits=(8, 16, 24, 32, 48)):
    """Report evidence through each request limit, never simulate a different policy."""
    if type(completed) is not bool or not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("expected a nonempty run and explicit completion flag")
    if (not isinstance(limits, (list, tuple)) or not limits
            or any(type(n) is not int or n < 1 for n in limits)
            or sorted(set(limits)) != list(limits)):
        raise ValueError("expected strictly increasing positive request limits")
    points = []
    spent = 0
    first = first_cost = loss = None
    for i, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or type(row.get("request")) is not int
                or row["request"] != i or type(row.get("usd_nano")) is not int
                or row["usd_nano"] < 0
                or row.get("state") not in ("pass", "fail", "ineligible", "unknown")
                or (row["state"] == "unknown" and (completed or i != len(rows)))):
            raise ValueError(f"invalid receipt or missing observation at request {i}")
        spent += row["usd_nano"]
        state = row["state"]
        if state == "pass" and first is None:
            first, first_cost = i, spent
        if first and state in ("fail", "ineligible") and loss is None:
            loss = i
        points.append(dict(requests=i, spent_nano=spent, state=state,
                           first_pass=first, first_pass_nano=first_cost, first_loss=loss))

    result = []
    for limit in limits:
        point = points[min(limit, len(points)) - 1]
        done = completed and limit >= len(points)
        status = "prefix"
        if limit >= len(points):
            status = "interrupted" if limit == len(points) else "censored"
            if done:
                status = "completed"
        result.append(dict(point, limit=limit, status=status,
                           verified_submission=point["state"] == "pass" if done else None))
    return result
