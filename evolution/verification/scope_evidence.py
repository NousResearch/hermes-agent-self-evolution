"""Check a frozen pytest node inventory against trusted pipeline receipts."""
from .order_equivalence import _skipped, _validate


def check(*, source_sha256, required, runs, skips=False):
    if (not isinstance(required, list) or not required
            or not all(isinstance(n, str) and n.strip() for n in required)
            or len(set(required)) != len(required)):
        raise ValueError("expected distinct required node IDs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("missing pytest evidence")
    passed, failed = set(), set()
    masked = pipeline_failures = 0
    for run in runs:
        report = run["report"]
        red = _validate(report, skips)
        if report["source_sha256"] != source_sha256:
            raise ValueError("source changed across verification")
        stages, shell = run["stages"], run["shell_exit"]
        if (not isinstance(stages, list) or not stages
                or any(type(code) is not int or not 0 <= code <= 255 for code in [shell, *stages])):
            raise ValueError("expected shell and pipeline statuses")
        pipefail = next((code for code in reversed(stages) if code), 0)
        if stages[0] != report["exit"] or shell not in (stages[-1], pipefail):
            raise ValueError("inconsistent pipeline receipt")
        failed.update(red)
        passed.update(report["nodes"].keys() - red - (_skipped(report) if skips else set()))
        masked += int(shell == 0 and bool(pipefail))
        pipeline_failures += int(bool(pipefail))
    missing = set(required) - passed - failed
    hold = missing or failed or pipeline_failures
    return dict(decision="hold" if hold else "scope_only", runs=len(runs),
                missing=len(missing), failed_nodes=len(failed), masked=masked,
                conflicting_nodes=len(passed & failed), pipeline_failures=pipeline_failures)