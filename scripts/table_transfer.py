"""Paired gateway repair benchmark. Run only inside an isolated candidate worker."""
import json
import random
import re


def units(text):
    return len(text.encode("utf-16-le")) // 2


def specimen(seed, cap, measure, delimiter):
    rng = random.Random(seed)
    headers, groups, expected, blocks = [], {}, [], []
    for j in range(2):
        prose = ["## Daily report", f"Read {delimiter} compare before deciding."][j]
        blocks.append(prose)
        expected.append(prose)
        columns = 2 + (seed + j) % 4
        outer = bool((seed // 4 >> j) & 1)

        def row(cells):
            line = " | ".join(cells)
            return f"| {line} |" if outer else line

        head = [row([f"H{j}_{i}" for i in range(columns)]), row(["---"] * columns)]
        headers.append(head)
        rows = []
        for i in range(rng.randrange(6, 14)):
            token = rng.choice(["x", "🌱", "海"])
            value = token * rng.randint(3, int(.48 * cap) // measure(token))
            line = row([f"k{j}_{i}"] + ["ok"] * (columns - 2) + [value])
            assert measure("\n".join(head + [line])) + 18 <= cap
            groups[line] = j
            rows.append(line)
        expected.extend(rows)
        blocks.append("\n".join(head + rows))
    expected.append("Report ends.")
    blocks.append(expected[-1])
    return "\n\n".join(blocks), headers, groups, expected


def assess(chunks, limit, measure, headers, groups, expected):
    issues, seen = set(), []
    for chunk in chunks:
        if measure(chunk) > limit:
            issues.add("overflow")
        text = re.sub(r" \(\d+/\d+\)$", "", chunk)
        raw = [line for line in text.splitlines() if line]
        body = [line for line in raw if line not in headers[0] + headers[1]]
        seen.extend(body)
        ideal, previous = [], None
        for line in body:
            current = groups.get(line)
            if current is not None and current != previous:
                ideal.extend(headers[current])
            ideal.append(line)
            previous = current
        if raw != ideal:
            issues.add("header")
    if seen != expected:
        issues.add("content")
    return sorted(issues)


def run(split):
    failures = {}
    count = 0
    for seed in range(96):
        for cap in (300, 500, 2000):
            for measure in (len, units):
                for delimiter in ("|", ":"):
                    text, *oracle = specimen(seed, cap, measure, delimiter)
                    for limit in (cap, measure(text) + 200):
                        count += 1
                        chunks = split(text, limit, len_fn=measure)
                        errors = assess(chunks, limit, measure, *oracle)
                        if errors:
                            key = f"{seed}/{cap}/{measure.__name__}/{delimiter}/{limit}"
                            failures[key] = errors
    return {"count": count, "failures": failures}


if __name__ == "__main__":
    from gateway.platforms.base import BasePlatformAdapter

    report = run(BasePlatformAdapter.truncate_message)
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(int(bool(report["failures"])))
