"""Synthesize and differential-check a bounded Hermes summary allocator."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile
import shutil

from evolution.code.search import digest, synthesize

# Candidate grammar: equal share vs one-step surplus vs iterative policies.
# Vary how demand is charged, midpoint rounding, equality and bound updates.
PROGRAMS = (("equal",), ("surplus",), *(
    ("bisect", *args) for args in product(("flat", "clipped"), (0, 1), (1, 0), (1, 0), (0, 1))
))
CASES = tuple((s, u, xs) for n in range(1, 5) for xs in product(range(1, 7), repeat=n)
              for s in range(1, 4) for u in (s, s + 1, s + 3) if u <= max(xs))


def run(program, case):
    share, upper, lengths = case
    budget = share * len(lengths)
    if program[0] == "equal":
        return share
    if program[0] == "surplus":
        spare = sum(max(0, share - x) for x in lengths)
        hungry = sum(x > share for x in lengths)
        return min(upper, share + spare // hungry) if hungry else upper
    _, charge, rounding, strict, inc, dec = program
    lo, hi = share, upper
    while lo < hi:
        mid = (lo + hi + rounding) // 2
        cost = sum(min(x, mid) for x in lengths) if charge == "clipped" else mid * len(lengths)
        if cost + strict <= budget:
            if mid + inc <= lo:
                return None
            lo = mid + inc
        else:
            if mid - dec >= hi:
                return None
            hi = mid - dec
    return lo


def check(program, case):
    s, u, xs = case
    c = run(program, case)
    if c is None:
        return "stalled"
    if not s <= c <= u:
        return "bounds"
    if sum(min(x, c) for x in xs) > len(xs) * s:
        return "overspend"
    if c < u and sum(min(x, c + 1) for x in xs) <= len(xs) * s:
        return "unused capacity"
    return None


def contract():
    return [hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("search.py", "summary.py", "Cap.lean")]


def certify(program, lean, cases):
    source = Path(__file__).with_name("Cap.lean")
    data = "".join(" ".join(map(str, (s, u, *xs))) + "\n" for s, u, xs in cases)
    lean = str(Path(shutil.which(lean) or lean).absolute())
    version = subprocess.check_output([lean, "--version"], text=True, timeout=10)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("challenge requires Lean 4.36.0")
    # Rebuild the reference from source without project-local build products.
    # The Lean binary, its environment and the checked-in sources are trusted.
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory) / source.name
        snapshot.write_bytes(source.read_bytes())
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != contract()[-1]:
            raise ValueError("reference changed while staging")
        result = subprocess.run([lean, "--run", str(snapshot)], input=data, text=True,
                                capture_output=True, check=True, timeout=90, cwd=directory)
    lines = result.stdout.splitlines()
    if not lines or lines[0] != "'summaryBudget' depends on axioms: [propext, Quot.sound]":
        raise ValueError("unexpected proof diagnostics or axioms")
    try:
        actual = list(map(int, lines[1:]))
    except ValueError as exc:
        raise ValueError(f"unexpected non-integer Lean output: {exc}") from exc
    if [run(program, case) for case in cases] != actual:
        raise ValueError("Python/Lean disagreement")
    return lines[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--budget", default=20000, type=int)
    parser.add_argument("--fingerprint", action="store_true")
    args = parser.parse_args()
    frozen = contract()
    if args.fingerprint:
        print(digest([frozen, PROGRAMS, CASES]))
        return
    pinned = Path(__file__).with_name("challenge.sha256").read_text().strip()
    report = synthesize(PROGRAMS, CASES, check, contract=frozen, expected=pinned, budget=args.budget)
    if report["status"] != "candidate":
        print(json.dumps(report))
        raise SystemExit(3)
    # An unavailable proof is not a counterexample to the program.
    try:
        report["lean"] = certify(report["program"], args.lean, CASES)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        report.update(status="verification_failed", error=str(exc))
        print(json.dumps(report))
        raise SystemExit(1) from exc
    if contract() != frozen:
        raise ValueError("challenge changed during verification")
    report["cases"] = len(CASES)
    report["status"] = "model_proved_python_sampled"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()