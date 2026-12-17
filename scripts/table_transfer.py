"""Paired gateway repair benchmark. Run only inside an isolated candidate worker."""
import argparse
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
        # The gateway may break a prose line at a space between messages.
        # Never normalize rows or whitespace inside an individual message.
        if (seen and body and len(seen) <= len(expected) and raw[0] == body[0]
                and expected[len(seen) - 1] not in groups
                and expected[len(seen) - 1].startswith(seen[-1] + " ")):
            seen[-1] += " " + body[0]
            seen.extend(body[1:])
        else:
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


def _orphan(chunks, headers, groups, marker):
    for chunk in chunks:
        lines = re.sub(r" \(\d+/\d+\)$", "", chunk).splitlines()
        if (marker in lines and headers[0][0] in lines
                and lines.index(headers[0][0]) < lines.index(marker)
                and not any(groups.get(line) == 0 for line in lines)):
            return True
    return False


def _reduce(split, text, limit, measure, oracle, key):
    headers, groups, expected = oracle
    marker = next(line for line in expected if line.startswith("Read "))
    rows = text.splitlines()
    counts = [list(groups.values()).count(i) for i in (0, 1)]
    for i in reversed(range(len(rows))):
        group = groups.get(rows[i])
        if group is None or counts[group] == 1:
            continue
        trial = rows[:i] + rows[i + 1:]
        chunks = list(split("\n".join(trial), limit, len_fn=measure))
        if not _orphan(chunks, headers, groups, marker):
            continue
        wanted = [line for line in expected if line != rows[i]]
        if assess(chunks, limit, measure, headers, groups, wanted) == ["header"]:
            rows, expected = trial, wanted
            counts[group] -= 1
    return {"case": key, "limit": limit, "measure": measure.__name__,
            "text": "\n".join(rows), "row_counts": counts}


def run(split, delimiters=("|", ":"), *, fail_fast=False, evidence=False):
    if evidence and fail_fast:
        raise ValueError("evidence requires full screening")
    failures = {}
    witness = None
    count = 0
    for seed in range(96):
        for cap in (300, 500, 2000):
            for measure in (len, units):
                for delimiter in delimiters:
                    text, *oracle = specimen(seed, cap, measure, delimiter)
                    for limit in (cap, measure(text) + 200):
                        count += 1
                        chunks = split(text, limit, len_fn=measure)
                        if evidence and witness is None:
                            chunks = list(chunks)
                        errors = assess(chunks, limit, measure, *oracle)
                        if errors:
                            key = f"{seed}/{cap}/{measure.__name__}/{delimiter}/{limit}"
                            failures[key] = errors
                            if (evidence and witness is None and errors == ["header"]
                                    and _orphan(chunks, oracle[0], oracle[1],
                                                f"Read {delimiter} compare before deciding.")):
                                witness = (text, limit, measure, oracle, key)
                            if fail_fast and not evidence:
                                return {"count": count, "failures": failures, "incomplete": True}
    report = {"count": count, "failures": failures}
    if evidence:
        report["evidence"] = _reduce(split, *witness) if witness else None
    return report


if __name__ == "__main__":
    from gateway.platforms.base import BasePlatformAdapter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrap-controls", action="store_true",
                        help="Include unmatched bracket and backtick in prose")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evidence", action="store_true",
                      help="Reduce the first orphan header after full screening")
    mode.add_argument("--fail-fast", action="store_true",
                        help="Reject at the first failed check; never shortcut a pass")
    args = parser.parse_args()
    delimiters = ("|", ":", "[", "`") if args.wrap_controls else ("|", ":")
    report = run(BasePlatformAdapter.truncate_message, delimiters, fail_fast=args.fail_fast,
                 evidence=args.evidence)
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(int(bool(report["failures"])))
