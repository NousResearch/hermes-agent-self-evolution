"""Check a frozen pytest node inventory against trusted pipeline receipts."""
import re

from .order_equivalence import _skipped, _validate


def retry_feedback(*, source_sha256, run, visible, expected_sites=None):
    """Return only host-authored labels for failed public cases, never pytest text."""
    if not isinstance(visible, dict) or not all(
        isinstance(label, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", label)
        for label in visible.values()
    ):
        raise ValueError("expected a public node-to-label mapping")
    scope = check(source_sha256=source_sha256, required=list(visible), runs=[run])
    if scope["missing"] or any(run["stages"][1:]):
        raise ValueError("incomplete public inventory or failed downstream stage")
    nodes = run["report"]["nodes"]
    if expected_sites is not None:
        if (not isinstance(expected_sites, dict) or expected_sites.keys() != visible.keys()
                or not all(isinstance(site, str) and re.fullmatch("[0-9a-f]{64}", site)
                           for site in expected_sites.values())):
            raise ValueError("expected one calibrated failure site per public node")
        if "failure_sites" not in run["report"]:
            raise ValueError("missing failure site evidence")
    return list(dict.fromkeys(
        label for node, label in visible.items()
        if nodes[node] == [["call", "failed"]]
        and (expected_sites is None or run["report"]["failure_sites"][node] == expected_sites[node])
    ))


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