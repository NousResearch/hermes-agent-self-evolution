"""Host-side recovery of intermediate repair candidates, never completion claims.

Call capture at a tool boundary with a frozen workspace (no subprocess writers),
an immutable trusted source snapshot and a private store outside worker mounts.
Keep the returned receipt on the host. On interruption, pass its digest to
recover and grade the *whole* mapping in a fresh sandbox before considering it.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from .repair_edits import _files, collect


def _base(snapshot: Path) -> str:
    files = _files(snapshot)
    manifest = []
    for p, mode in sorted(files.items()):
        if not stat.S_ISREG(mode):
            raise ValueError("expected regular source files")
        sha = hashlib.sha256((snapshot / p).read_bytes()).hexdigest()
        manifest.append((p.as_posix(), mode & 0o111, sha))
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def capture(work: Path, snapshot: Path, store: Path, *, step: int, allowed_files=None) -> dict:
    """Return a content address, not private code. Repeated states share a blob."""
    if type(step) is not int or step < 0:
        raise ValueError("expected nonnegative decision index")
    for root in (work, snapshot):
        if store.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(store.resolve()):
            raise ValueError("use a separate private store")
    result = collect(work, snapshot, allowed_files=allowed_files)
    if not result["eligible"]:
        return {"step": step, **result}
    payload = {"base": _base(snapshot), "patches": result.pop("patches")}
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(data).hexdigest()
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = {"step": step, **result, "sha256": digest}
    target = store / digest
    if target.exists() and target.read_bytes() == data:
        return receipt
    tmp = tempfile.NamedTemporaryFile(dir=store, delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    return receipt


def recover(snapshot: Path, store: Path, digest: str) -> dict[str, str]:
    """Verify against a trusted capture receipt. Never apply or execute edits."""
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid checkpoint address")
    data = (store / digest).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("checkpoint content changed")
    payload = json.loads(data)
    if payload["base"] != _base(snapshot):
        raise ValueError("different source snapshot")
    return payload["patches"]


def _identity(receipt, contract):
    digest = receipt.get("sha256")
    if receipt.get("eligible") is not True or not all(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
        for value in (digest, contract)
    ):
        raise ValueError("expected eligible checkpoint and frozen grading contract")
    return digest, contract


def recover_verified(snapshot, store, receipts, contract, verify, *, max_checks):
    """Regrade distinct prior edits newest first. Never accept a submission.

    Pass one stopped attempt's trusted capture history, not a worker-provided
    list. The host verifier must run the whole edit in a fresh isolated sandbox
    against the supplied current contract. No historical verdicts are reused.
    """
    if type(max_checks) is not int or max_checks < 1:
        raise ValueError("expected a positive recovery budget")
    previous = -1
    candidates = []
    for row in receipts:
        step = row.get("step")
        if type(step) is not int or step <= previous or type(row.get("eligible")) is not bool:
            raise ValueError("expected ordered capture receipts")
        previous = step
        if row["eligible"]:
            digest, _ = _identity(row, contract)
            candidates.append((step, digest))

    seen = set()
    for step, digest in reversed(candidates):
        if digest in seen:
            continue
        seen.add(digest)
        edits = recover(snapshot, store, digest)
        passed = verify(edits, contract)
        if type(passed) is not bool:
            raise ValueError("expected explicit verification verdict")
        if passed:
            if recover(snapshot, store, digest) != edits:
                raise ValueError("verifier modified the candidate")
            return dict(decision="candidate_only", sha256=digest, step=step,
                        contract=contract, checks=len(seen))
        if len(seen) == max_checks:
            break
    return None


@contextmanager
def speculative_grade(snapshot, store, first, contract, grade):
    """Start one isolated grade during generation; join against a trusted final capture.

    The host callback grade(edits, contract_sha256) must enforce the pinned
    contract in its own bounded sandbox. This schedules work, not execution
    of the edits in this process. Use one scope per attempt, not a global cache.
    """
    initial = _identity(first, contract)
    edits = recover(snapshot, store, initial[0])
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(grade, edits, contract)
        closed = False

        def finish(final, final_contract):
            nonlocal closed
            if closed:
                raise RuntimeError("checkpoint grade already closed")
            closed = True
            key = _identity(final, final_contract)
            job = pending
            if key != initial:
                pending.cancel()
                job = pool.submit(grade, recover(snapshot, store, key[0]), final_contract)
            result = job.result()
            # Recheck the trusted blob and source even on a cache hit.
            recover(snapshot, store, key[0])
            return result

        try:
            yield finish
        finally:
            closed = True
            pending.cancel()


def challenge_submission(snapshot, store, earlier, final, *, submitted, contract,
                         required, probes, grade):
    """Nominate bytes for independent acceptance, never apply or approve them.

    Supply trusted eligible receipts in step order from one normal submission.
    The deterministic host grader runs a frozen suite in isolation and returns
    {case_id: bool}. An incomplete grade aborts rather than changing the roster.
    """
    if submitted is not True:
        raise ValueError("expected normal submission")
    required, probes = tuple(required), tuple(probes)
    cases = required + probes
    if (not required or not probes or not all(isinstance(k, str) and k for k in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError("expected distinct required and probe cases")
    rows = []
    for receipt in (*earlier, final):
        digest, _ = _identity(receipt, contract)
        step = receipt.get("step")
        if type(step) is not int or step < 0 or (rows and step <= rows[-1][0]):
            raise ValueError("expected increasing checkpoint steps")
        rows.append((step, digest))

    def failures(digest):
        scores = grade(recover(snapshot, store, digest), contract)
        if (not isinstance(scores, dict) or scores.keys() != set(cases)
                or any(type(v) is not bool for v in scores.values())):
            raise ValueError("expected complete boolean grade")
        if not all(scores[k] for k in required):
            return None
        return {k for k in probes if not scores[k]}

    chosen = rows.pop()
    best = failures(chosen[1])
    if best is None:
        raise ValueError("submission failed required checks")
    original = len(best)
    seen = {chosen[1]}
    for step, digest in reversed(rows):
        if not best:
            break
        if digest in seen:
            continue
        seen.add(digest)
        failed = failures(digest)
        if failed is not None and failed < best:
            best, chosen = failed, (step, digest)
    recover(snapshot, store, chosen[1])
    return dict(decision="candidate_only", step=chosen[0], sha256=chosen[1],
                contract=contract, fixed=original - len(best), remaining=len(best))
