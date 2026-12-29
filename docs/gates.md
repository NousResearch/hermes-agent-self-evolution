# Verification gates (`evolution.verification`)

## Before scoring edits: can the reference itself pass the preservation rule?

For a fixed field inventory, declare the allowed edits from the task **before**
examining the answer. Use this optional host-side check on each recorded case:

```rust
use hermes_evolve_verification::reference_scope::audit;
use serde_json::json;

fn check_reference_scope() -> Result<(), Box<dyn std::error::Error>> {
    let before = json!({"label": "bin-7", "stock": 2});
    let reference = json!({"label": "7", "stock": 3});
    let candidate = json!({"label": "7", "stock": 2});
    assert_eq!(
        audit(&before, &reference, &candidate, &["label"])?["decision"],
        "hold"
    );
    Ok(())
}
```

Here the reference also changes stock. Keep the case in the ledger and review
its contract; neither copying the answer nor ignoring that field earns credit.
`different` means a candidate missed a target or edited protected data against
a consistent reference. `match` covers only the supplied snapshot, not general
correctness. Provide complete, flat JSON objects of finite scalar values with
identical keys. Comparisons include types; normalize consistently upstream if
the contract requires it. Missing keys are invalid, not blanks. The result
contains only counts and the decision. This does not change existing graders.


Objective, fail-closed comparison of a frozen control against a frozen
candidate on a sealed hidden set. The reference task is arXiv retrieval.
Grading is regex and normalization only: no model calls, no network, and no
arm code is ever executed. Arms are judged on text responses they produced
elsewhere.

## Before metered historical repairs: offline tool dispatch

An older module overlaid on a newer Hermes install can import at startup but
fail during tool dispatch. A first request alone does not establish readiness.
Use `evolution.verification.dispatch.preflight(model, exchange)` in the trusted
broker **before** giving a separate trial access to paid inference:

```python
def exchange(path, marker, respond):
    # Runner-specific context manager: fresh workspace, identical image,
    # mounts, tools, model and cwd; no credentials or external network.
    with disposable_worker(timeout=30) as worker:
        worker.stage_text(path, marker)  # relative to the agent cwd, before start
        worker.start()
        stream = respond(worker.receive_request())
        worker.reply(stream, content_type="text/event-stream")
        return worker.receive_request()  # do not forward; destroy this worker

preflight(model, exchange)  # any exception or timeout blocks the paid launch
```

The callback is the runner's adapter, not a hosted endpoint. The probe sends a
scripted streaming Chat Completions tool call and requires its fresh file contents
in the next request under the matching call ID. A retry without a tool result
fails. Never attach the marker to the prompt, reuse the probe session for training
or count this offline exchange as model performance. This checks one read path,
not all tools, provider health, sandbox integrity or defect reproduction. Keep
historical red/green controls and candidate grading separate.

## Collect edits after an isolated repair

After stopping the writer, compare the frozen workspace against the trusted
read-only source snapshot. This opt-in collector is for small, regular-file
`agent/` snapshots (each file at most 1,000,000 bytes). It scans the final
files, not Git history or ignore rules. Root `.git` and empty directories
are not candidate files. Keep scratch output outside the tree.

For Python workers, set `PYTHONPYCACHEPREFIX` to an absolute, disposable
writable directory outside both trees before launch. Use a fresh directory
per worker, never shared with the grader. `PYTHONDONTWRITEBYTECODE=1` alone
does not prevent explicit `python -m py_compile` from writing bytecode.

For local Hermes `execute_code`, a worker-level environment variable alone
can be stripped. In the disposable worker profile, explicitly allow the
non-secret variable in `terminal.env_passthrough` before the kernel starts:

```yaml
terminal:
  env_passthrough: [PYTHONPYCACHEPREFIX]
```

Before paying for a run, compile an existing module in a disposable copy
through `terminal`, `execute_code` and its Python subprocess. Check where
the bytecode actually landed, not just the exit code. A deliberately added
unrelated file must still cause refusal. Never mount that cache in a later
trial or use the candidate's interpreter environment to grade the result.

The collector still rejects new regular `__pycache__/*.pyc` files, counting
these as `cache_path` rather than `outside`. This describes the path, not
who created it or whether it is harmless. Do not filter it out or retry
silently. Record the worker environment consistently across comparison arms.

```python
from evolution.verification.repair_edits import collect

receipt = collect(work_path, snapshot_path)  # pathlib.Path roots
if not receipt["eligible"]:
    save_refusal(receipt)  # persist before teardown; retain usage separately
else:
    grade_in_fresh_tree(receipt["patches"])  # private, not a log record
```

Only changed UTF-8 Python files already in `agent/` can be exported. A
refusal contains aggregate reason counts, never paths or partial sources.
Count covers candidate and rejected files (zero for unchanged, null on
inventory failure). Executable-bit changes count as mode failures. Never
score a refusal as a behavioral failure or silently replace the attempt.
This is not a sandbox or a live-tree race guard. Keep the collector and
both trees isolated from new writes; grade in a separate environment.

## Measure workspace changes independently of tool choice

```python
from evolution.verification.repair_transitions import transitions

report = transitions(snapshot, store, receipts)
```

Use trusted host `capture` receipts from one attempt, frozen at consecutive
request boundaries, with one immutable base, private store and fixed scope.
`initial` is the first observed state. Against an adjacent observation,
`repeat` means identical bytes, `restore` a return to the original snapshot,
`new` a candidate not seen earlier in this stream and `return` a previously
observed candidate. Counts include files restored to their original bytes.
An unsafe or unreadable workspace is `unobserved`, not a clean checkout;
the next valid observation or a gap in step numbers yields `unknown`.
Unavailable counts are `None`. The report emits no paths, code or digests.

This reopens candidate blobs; use it offline. It cannot see writes undone
between observations, assign authorship, establish quality or imply completion.
Verify the intact submission separately.

## Preserve destination cache policy at a relay

A worker talking to a local broker can send plain strings even when Hermes
would add cache markers for the upstream provider. For **text-only Chat
Completions** trials, prepare each request in the trusted broker after the
worker dispatch preflight. Use the approved upstream configuration, never a
worker-supplied URL. Preserve the operator's cache setting. For example:

```python
from agent.agent_runtime_helpers import plan_cache_sections_for_destination
from evolution.verification.relay import prepare

route = dict(provider=provider, base_url=upstream_url)
packet = prepare(worker_request, planner=plan_cache_sections_for_destination,
                 model=model, cache_disabled=disabled, cache_ttl=ttl, **route)
body = packet.body()
# Check the final JSON and actual route after all broker middleware.
packet.verify(body, provider=outbound_provider, base_url=outbound_url)
```

On any exception stop **before** forwarding. Use a fresh body for each call;
do not replace the worker's history. The guard checks ordered JSON including
marker locations, tools and effort. No markers is valid when the upstream
planner expects none. Only text-block wrapping and block cache metadata may
differ from the source; apply this to undecorated worker requests, not native
Messages, image blocks or schema-rewriting transports. The planner is a trusted
injected dependency, not bundled here. Pin its revision and the model/route
outside the sandbox. This is not a network allowlist or a guarantee of cache
hits: check provider usage and charges separately. Never publish packet bodies.

## Reversed-order cost screen (follow-up only)

Call `evolution.verification.crossover.screen(model, runs, minimum=0.10)` on
four chronological runs of **one** task, ordered ABBA or BAAB. Each run has a
unique string `id`, `arm` (A control, B candidate), boolean `verified` from
the same independent grading contract and `receipts` as below. Pin the task,
order, threshold, model, route and grading before generation. Verify ordering,
request completeness and equivalent settings outside the helper.

Advance to fresh evaluation only if all four runs pass, total reported cost
falls by at least the threshold and B costs less both within each adjacent
pair and at each matching position (first vs first, second vs second). This
is equivalent to requiring the most expensive B to beat the cheapest A.
It can reject good but noisy candidates. It does not isolate a cache effect,
prove significance, measure latency or authorize deployment. Keep failures and
their costs; an incomplete quality comparison has no relative saving.

## Replaying repeated judge calls

`evolution.verification.judge_repeats.compare(model=..., provider=...,
wires=[left_sha256, right_sha256], rounds=3, threshold=0.05, pairs=...)`
compares four policies on **one** task and rubric: first pair, mean of all
pairs, strict unanimity (otherwise abstain), and stopping when the absolute
running mean margin reaches the threshold. At the cap the latter uses the
mean even below threshold. Exact ties have no winner. Margins are left minus
right. Freeze the request hashes, repeat count and threshold before testing.

Pass an ordered list of rounds, each `[left, right]`. Each entry is a receipt
as below plus `provider`, `wire` (the frozen SHA-256 of that outbound request),
`finish: ["stop"]`, unique `request_id` from the collection ledger, and numeric
`score` in [0, 1]. Use the same task, rubric and settings; change only the answer
between sides. Validate that pairing and score provenance upstream: opaque
hashes cannot prove semantic equivalence or that calls were independently run.
Only complete single-attempt panels are supported. Do not drop failures to fit.

`billed` includes **every** call, with no external verification labels supplied.
`replay_cost` prices only the observed prefix, not actual savings on a different
cache schedule. Order matters. Repeats measure variance, not independent tasks;
compare winners against external gold across fresh families before deployment.

## Comparing metered attempts (diagnostic only)

Use `evolution.verification.economics.summarize(model, attempts, verified)`
separately per arm, provider, currency and model. `attempts` maps unique attempt
IDs to nonempty lists of normalized provider receipts, e.g.
`{"models": ["example"], "prompt": 100, "output": 5, "cost": 0.1,
"cache": {"cached_tokens": 70}}`. `verified` is the set of IDs passing the
independent grader. Include failed attempts and retries exactly once. Check the
attempt roster, request counts and provider identity upstream: this helper cannot
detect omitted receipts. Never fill a missing price with zero.

`cost_per_verified` divides **all** spend by verified completions; it is null
when none passed. Normalize cache reads and writes to disjoint subsets of the
prompt. Per request, their sum cannot exceed the prompt. `cache_reports` and
`cache_write_reports` count requests reporting each field; `cached` and
`cache_writes` are independently null unless all requests report that field.
Never add writes to prompt tokens. `prompt_minus_cached` subtracts only reads
and is not a price class: it may include writes. Avoid attributing savings to
cache behavior from counts alone. Compare quality and elapsed time separately.

## Check scratch capabilities before blaming an agent

Before inference run `python3 -I -S -B environment_parity.py` (the standalone
file under `evolution/verification/`) in each **disposable trusted Linux**
worker, as the actual tool user in its working directory, with the exact tool
PATH, mounts and environment. Use a trusted shell and utilities, no secrets or
host mounts. Record stdout externally. It exercises creation, writing and
cleanup in cwd, Python default temporary storage and shell `mktemp`. Python
can silently fall back to cwd. Do not probe only the harness parent if the
child resets its environment. A probe exception is missing evidence.

Run `python -m evolution.verification environment-parity panel.json` on the
trusted host with a measured reference and trial, e.g.:

```json
{"reference":{"cwd":true,"python_temp":true,"mktemp":true},
 "trial":{"cwd":true,"python_temp":true,"mktemp":false}}
```

This example exits 1 (`hold`) **before** spending on a model. Check intended
capabilities separately: two equally broken workers can match. Fix the runner
or explicitly separate the stress condition. Do not broaden sandbox access.

For already generated, safe-to-repeat actions, optionally add nonempty `pairs`.
Each item has `reference` and `trial` objects, each with `action`, `fixture`,
`grader` (lowercase SHA-256 of exact command bytes, frozen input manifest and
scoring rules) and `passed` (independent boolean verdict). Fix everything but
the tested environment dimension; use separate clean workers. Never replay
live side effects. Pin the roster externally; submit one result per distinct
triple, investigate inconsistent repeats separately. Retain truncations and
costs outside this executable-only comparison. The CLI never executes panel
contents. Exit 2 rejects malformed, duplicate or mismatched receipts. Exit 1
holds any capability difference or outcome flip in either direction. Exit 0
means only equal observed capabilities (`preflight_only`) or also matching
verdicts (`matched_only`), **not** success, causal proof or complete parity.

## Give a retry only preapproved failure labels

Use `evolution.verification.scope_evidence.retry_feedback` on one trusted
single-process run (format below). Freeze `visible` on the host **before**
grading: map exact public node IDs to short lowercase labels such as
`{"test_public.py::test_route[agent]": "routing"}`. Do not derive the
allowlist or labels from test output or from the candidate. Pass the expected
`source_sha256`, `run` and `visible` by keyword. Only failed public cases
produce labels, deduplicated in policy order, including failures outside the
instrumented file. No traceback, parameter values or hidden counts are sent.
Missing public cases, invalid evidence or a downstream stage error raise;
keep exceptions host-side. Bind the test inventory, runtime and other files
separately. An empty list is **not** a passing verdict. Use a fixed feedback
schedule independent of hidden outcomes and keep the final acceptance gate
separate. This helper does not itself send a message or change any default.

For a behavioral label, pass `expected_sites` mapping every visible node to
its failure-site digest from a trusted reproducer with the same tests and
runtime. Freeze it before evaluating candidates. A lazy import error can
fail a row-conservation test without reaching the assertion; a different
failure site produces no label. Missing site evidence raises in this mode.
Site matching is deliberately conservative: a changed call chain may hide
a legitimate failure. Omit this option only for generic case-failed labels.

## Check focused and expanded pytest evidence

`python -m evolution.verification scope-evidence panel.json` reads a trusted
panel with `source_sha256` (one frozen Python source), `required` (nonempty
list of distinct pytest node IDs fixed before testing), and nonempty `runs`.
Each run contains `report` (the full object written by `pytest_evidence`),
`stages` (Bash pipeline statuses, pytest first), and `shell_exit` (the
pipeline's status). For a direct invocation use a one-element stage list.
Capture statuses together, immediately after the pipeline:

```bash
python -m pytest -p evolution.verification.pytest_evidence \
  --evidence-source module.py --evidence-out fresh.json tests/ | tail -n 8
rc=$? stages=("${PIPESTATUS[@]}")
```

Use a trusted single-process runner, an immutable checkout, identical tests
and environment across runs, and a fresh report per run. Only plain Bash
pipelines with or without pipefail are supported. No parsing of terminal
prose. `masked` counts pipelines with a zero shell status and a failed stage.
Exit 1 (`hold`) for missing required nodes, **any** observed failure (even
outside the required set or outside the instrumented source), or any failed
stage. Passing retries cannot erase failures. Exit 2 rejects inconsistent
reports, changed source, or invalid receipts. Exit 0 (`scope_only`) means
the union of runs satisfies the listed scope, not that the tests exercised
the intended behavior, the whole repository was unchanged, or the task is
complete. The caller must verify checkout identity, inventory and provenance.

## Does a proposed suite still catch known faults?

`python -m evolution.verification fault-panel manifest.json evidence.json`
checks a test suite, not a repair. First calibrate with a reviewed suite:
run one known-good source and each independently chosen faulty version of
that same module under identical conditions. Verify each expected failure
is for the intended reason. Freeze these manifest fields outside the agent:

- `required`: exact ordered node IDs; `runtime`: observer runtime object.
- `reference_sha256`: known-good source digest.
- `faults`: object mapping each distinct faulty source SHA-256 to its
  nonempty list of expected failing node IDs. Do not infer these from the
  proposed suite or discard a fault that survived.

For the proposed suite, supply `reference` (one full pipeline receipt) and
`runs` (one receipt per fault) in evidence.json. Use the same read-only
suite throughout this panel. The test files may differ from calibration,
but node identities and order must remain fixed. Review and recalibrate
renames, changed contracts and environment upgrades separately.

Exit 0 (`panel_only`) means all pinned faults produced exactly the expected
covered failures and the reference passed. Exit 1 (`hold`) counts silent
misses separately from unexpected or uncovered failures. Exit 2 rejects
invalid evidence, including an unusable reference. This cannot prove why
an assertion fired, prevent overfitting, or detect unrepresented faults.
Keep independent holdouts and full verification.

## Separate request limits from repair completion

```python
from evolution.verification.repair_curve import curve

points = curve(rows, completed=normal_stop, limits=[8, 16, 24, 32, 48])
```

Use one trusted host ledger per attempt, including unsuccessful runs. Supply
`request` (consecutive from 1), `usd_nano` (that request’s nonnegative integer
charge in billionths of a dollar), and `state` **after** that request. A snapshot
before request 9 belongs to request 8. Use `pass` or `fail` for an eligible
candidate independently graded under the same frozen contract, `ineligible`
for an observed noncandidate, and `unknown` only for a missing final observation
on interruption. Validate provider, cache counters, costs and grade bindings
upstream. Set `completed=True` only for a reconciled normal submission with
an observed final state; a passing snapshot alone is not a submission.

`prefix` means the run continued; `interrupted` marks the observed cutoff and
`censored` means a requested horizon exceeds that cutoff. Censored rows retain
only the last observed evidence and spend, never hypothetical later success.
`first_loss` includes loss of eligibility after a pass. `verified_submission`
is null until normal completion. Do not sum cumulative spend across limits,
interpret first-pass spend as attainable savings, or use this replay to infer
what an agent told about a different budget would do.

## Overlap a checkpoint grade with the rest of a repair (opt-in)

After an eligible `capture`, start **one** bounded check on the host while
an isolated worker finishes. Never use a live working directory as the
checker input. `grade` is the caller's trusted adapter: reconstruct the
whole edit on a fresh copy of the immutable baseline, check the supplied
contract digest against the actual frozen inputs and run the existing
isolated grader with a timeout. Never import candidate code on the host.

```python
from evolution.verification.repair_checkpoint import capture, speculative_grade

with speculative_grade(snapshot, store, first, contract_sha, grade) as finish:
    # The host stops all worker writers and verifies normal submission.
    step = await_submission()
    final = capture(work, snapshot, store, step=step)
    report = finish(final, freeze_grading_contract())
```

Use trusted capture receipts, not worker-supplied addresses. The contract
is a host-computed SHA-256 over the test bytes, ordered selection, fixture
inputs, environment, runtime, grader and limits. If these cannot be pinned,
or if timing or side effects make reuse unsafe, grade after submission only.
The scheduler compares identities; it cannot discover undeclared inputs or
prove the callback used them. No reuse across attempts. A different edit
or contract queues a fresh grade behind any running check, even if the
first check passed. A stale exception cannot replace the final verdict.
An ineligible final capture or corrupt blob raises. Exiting waits for any
running check, including on interruption. Call `finish` once, on the host
thread, only after final capture. The result is evidence, not a success
flag: apply the same outcome gate below. Account for discarded checks and
snapshot cost; a late edit can make this slower than serial execution.

### Can an earlier checkpoint challenge a normal submission?

`repair_checkpoint.challenge_submission` is an optional host-side screen, not
an interruption handler. Pass only trusted eligible captures from one attempt,
in increasing step order, with the normal final capture separate. Confirm
scope, authorization and reconciliation **before** setting `submitted=True`.

```python
pick = challenge_submission(snapshot, store, earlier, final, submitted=submitted,
                            contract=contract_sha, required=["regression"],
                            probes=["mixed", "unicode"], grade=grade_cases)
```

The isolated adapter `grade_cases(edits, contract_sha)` must enforce the frozen
contract above and return one boolean per named case. Include both lists in the
contract. An unverified grade or a failed required check on the submission
aborts selection. Older primary failures cannot win. Starting at the final
capture, walk backwards once per distinct digest. Switch only to a strict subset
of failed probes. Ties and incomparable results keep the incumbent; this is
order-sensitive, not a global minimum. A perfect incumbent ends the search.

`fixed` and `remaining` count probes, not repairs. The returned `candidate_only`
digest identifies bytes to recover and grade independently, even if `remaining`
is zero. Never apply edits or claim completion from this result. Account for
extra grades; leave acceptance cases out of selection.


## Recover a candidate after a failed attempt (opt-in)

After the worker stops, retain its original failure and all costs. For a
trusted host ledger from **one** attempt, try a bounded number of distinct
snapshots, latest first. The private store must be outside worker mounts.

```python
from evolution.verification.repair_checkpoint import recover_verified, recover

found = recover_verified(snapshot, store, receipts, contract_sha, verify, max_checks=2)
if found is not None:
    edits = recover(snapshot, store, found["sha256"])  # separate review, not submission
```

`capture(work, snapshot, store, step=i, allowed_files={"tools/args.py", "tools/device/dispatch.py"})`
restricts edits to those exact existing Python files **instead of** the default
`agent/` Python scope. Freeze the set on the host before starting the worker;
never derive it from the returned edits. One out-of-scope edit rejects the
whole capture. The address identifies bytes, not permission: bind the file
set to the grading contract and recheck it in the verifier before execution.

`receipts` are ordered host capture records, including ineligible steps.
The trusted `verify(edits, contract_sha)` adapter must enforce the current
scope and frozen inputs, grade **all** files together in a fresh bounded
sandbox, and return a boolean, not a report. It must raise on infrastructure
or evidence errors. The helper skips ineligible steps, ignores old scores,
and stops at the first fresh pass. It returns `candidate_only` plus the
address, step, contract and check count, or `None` if none passed within
budget. Invalid ordering, failed integrity checks and verifier errors abort
recovery. A contract change requires a new check. Do not use recovery after
an isolation breach or contaminated inputs. Never restore the live worker,
mark the task complete or treat regrading as an independent holdout.

## Did a candidate repair the intended failure?

Run `python -m evolution.verification repair-outcome panel.json` with
`required` (frozen node IDs), `targets` (nonempty subset expected to fail),
`baseline` and `candidate` (one full pipeline receipt each, as above).
Freeze tests, runtime, selection, order and environment **outside** the
candidate before collecting either receipt. Both reports must include
`execution_order` and matching `runtime` metadata from the pytest observer
(Python implementation and version, OS platform, machine, pytest version).
The observer also records `test_files`, mapping each collected node ID to
its test file’s SHA-256 at collection. The same test name with a changed
assertion is not the same check. When migrating a fixture, freeze the
reviewed new suite and rerun **both** sources against it. Matching bytes
cannot establish that the suite is adequate or that imported helpers,
plugins, fixtures in other files or data are identical. Keep the test tree
read-only and independent of the candidate.

For checks that depend on files outside the test module, pass repeatable
`--evidence-input` arguments to pytest on both sides, e.g.
`--evidence-input plugins/platforms/telegram/plugin.yaml --evidence-input tests/conftest.py`.
Use the same working directory layout, with relative paths to existing files.
Freeze these inputs before collecting evidence; do not include the source being repaired.
The observer binds sorted path names and file contents into one `inputs_sha256`
digest, checks again at session finish, and does not export the paths or contents.
`repair-outcome` and `fault-panel` reject mismatched or one-sided bindings.
They also compare the observer's loaded `conftest.py` and collection-time
local import digests. A helper first imported during execution is not bound
by collection: declare it with `--evidence-input` on both runs and recollect.
Otherwise these gates reject the comparison (exit 2), even if all tests pass.
Use the same absolute checkout path for both runs: the conftest digest
includes paths. Even a comment in an imported helper can invalidate a pair.
Legacy pairs without these fields do not acquire this protection. These
checks do not cover arbitrary file reads, external packages or removed
modules; continue to freeze the environment independently.

Two reports without explicit input bindings remain compatible; the observer cannot discover
omissions on both sides or detect a temporary change reverted before session end.
Use trusted read-only mounts and verify the reference behavior independently.

Recollect legacy reports for this gate; do not infer their runtime from the
machine doing the grading. Other gates such as `scope-evidence` can still
read them. A matching tuple cannot establish dependency, image, or test
identity; freeze those separately.

For multi-version repairs, compare each pair on its own runtime. If the
old code already passes on a newer runtime, use `scope-evidence` there as
a compatibility check, not as evidence that the patch fixed the bug.
Never pair a failure on one runtime with a pass on another.

Use isolated, trusted workers; do not take receipts
from generated code or select a passing retry. This is a single-pair
check, not authentication or a stability test.

Exit 2 rejects malformed evidence or a baseline that fails to reproduce
exactly the covered target failures. A masked pytest failure is still a
valid red control if downstream stages succeeded. Exit 1 holds a candidate
for any pipeline failure, changed node sequence, unchanged source, or loss
of previously observed source entry. Exit 0 (`repair_only`) means a distinct
source passed that same panel. Counts describe the candidate, not the red
control. Source entry is not branch coverage; a passing panel does not
prove general correctness, faster execution or readiness for deployment.

### Can the fix still handle ordinary inputs within budget?

Use `repair-outcome panel.json --resource-contract limits.json` for a resource
veto. Freeze `limits.json` separately before the run: `cases` is a nonempty
ordered list of distinct lowercase SHA-256 digests of the complete input and
expected output for each shared-work case. Set positive integer `cpu_percent`
and `rss_percent` (100 means no growth, 200 allows up to twice baseline).
Use cases already solved by the baseline, not failures that return early.

Add `resources` next to `report` on **both** runs. Include the measured
`source_sha256` and `runtime` matching that report, `peak_rss_bytes` for the
whole benchmark process and `samples`, one `[case_digest, correct, median_cpu_ns]`
row per case in order. `correct` is a boolean from checking every repetition
against the frozen expected result. Measure positive integer CPU nanoseconds
and RSS bytes with a trusted external harness; use fresh processes on the same
worker with identical limits, warmups and repetition counts. The command
compares receipts, not hardware or provenance. Keep candidate code isolated.

The CPU check uses the median of per-case candidate/baseline ratios; memory
uses the ratio of process peaks. A candidate output mismatch or a ratio above
its ceiling holds the repair (exit 1). A failed baseline control, missing or
mismatched evidence, or supplying resource data without limits is an integrity
error (exit 2). Without either, the original behavior-only check is unchanged.
A pass cannot override a behavioral hold or establish an agent speedup.

## Would a shortlist still beat uniform selection if missing grades went against it?

Freeze the **entire** eligible roster and selection before grading, including
proposals you do not expect to run. Store its `sha256sum` externally. For
example, `plan.json` = `{"task":{"a":true,"b":false,"c":false}}` selects
`a`. Use opaque, globally unique proposal IDs. `observed.json` = `{"a":true}`
records one verified success; omit unknowns, never label them false. For
composition, success can mean `patch-union` exit 0, failure exit 1; an invalid
or missing evaluation is unknown, not failure.

Run `python -m evolution.verification selection-bounds plan.json observed.json --sha256 "$PIN"`.
The example yields `[0, 2/3]`: if both missing candidates pass, selection only
ties. Observing `b` fail narrows it to `[1/3, 2/3]`. Each decision gets equal
weight; compare a uniform draw from its shortlist with one from its whole
roster. Each unknown outcome contributes either zero or the difference in its
two selection probabilities. Bounds are exact fractions for unrestricted
binary completions, not confidence intervals. Exit 0 requires a strictly
positive lower bound; 1 holds, 2 rejects a changed plan or invalid data.

Add `--next` to return the ungraded ID with the largest absolute difference
in selection probability after weighting decisions equally. Ties use lexical
ID order. Either binary result narrows the interval by exactly `width_drop`.
Grade that proposal, add its result to the observed map and reuse the pinned
plan. `next` is null once the lower bound is positive **or** the upper bound
is nonpositive; the latter still exits 1. This minimizes remaining interval
width per equal-cost observation, not elapsed time or expected time to a
verdict. Do not skip safety or final regression checks on a selected repair.

The digest cannot prove the original roster was complete, selection was blind,
or that results transfer to other tasks. Repeated builds under different IDs
may have linked outcomes; ignoring that link gives conservative bounds.

## Did a repair dispatch a tool it should have refused?

For fixtures requiring exactly one unchanged delivery or an explicit refusal,
run `python -m evolution.verification dispatch-contract plan.json evidence.json --sha256 PIN`.
Pin the exact plan bytes before testing candidates. Use trusted handler spies
in an isolated environment, not tool replies or candidate-reported counters.
Record each observation as `[call_count, error_present, exactly_one_unchanged_delivery]`.
The last field compares the entire ordered handler log with the expected
single invocation. Use opaque case IDs bound to inputs and grader version.

Plan (case ID to `[allow, baseline_observation]`):
`{"ok":[true,[0,true,false]],"blocked":[false,[0,false,false]]}`.
Candidate evidence (replace PIN with the same lowercase SHA-256):
`{"commitment":"PIN","observed":{"ok":[1,false,true],"blocked":[1,true,false]}}`.

Here `ok` improves and `blocked` fails both times, but now the handler ran.
`new_forbidden` separates newly affected cases from all `forbidden` cases.
Exit 1 holds any forbidden call, duplicate or altered delivery, loss of a
passing case, or absence of gains. Exit 2 means invalid evidence. Exit 0 is
relative improvement, not acceptance: check `remaining` and run independent
acceptance tests. The runner owns evidence provenance and build identity.
Do not apply to tools that intentionally transform arguments or retry.

## Can several comparisons reuse one build evaluation?

Use `python -m evolution.verification union-grades comparisons.json builds.json`
to produce an observed proposal map for `selection-bounds`. Freeze both the
selection roster and the comparison mapping before grading. For example:

```json
{"p":["a","b","c","d"],"q":["a","b","d","d"],"r":["a","b","c","e"]}
```

Arrays are in base, left, right, joint order. Use opaque build IDs bound to
the complete source tree, environment, grader and ordered input manifest.
Only reuse deterministic checks within one such experiment. With builds
`{"a":{"t":false},"b":{"t":false},"c":{"t":false},"d":{"t":true}}`
the output is `{"p":true,"q":false}`: the same joint build improves on
one set of parents but ties another. Proposal `r` remains unknown until `e`
is graded. Do not remove `r` from the selection roster. Exit 0 means the
translation succeeded, even for zero completed comparisons; exit 2 rejects
malformed panels or mismatched check IDs. The command cannot authenticate
build keys. Count shared builds once for cost, not as independent trials.

## Does combining two repairs beat either alone?

Run `python -m evolution.verification patch-union panel.json` on four builds
from one base. Freeze the same atomic checks and environment before grading;
use opaque case IDs, not prompts. For example:

```json
{"base":{"a":false,"b":false,"c":false},
 "left":{"a":true,"b":false,"c":false},
 "right":{"a":false,"b":true,"c":false},
 "joint":{"a":true,"b":true,"c":true}}
```

Here `c` passes only in the combination. Without `c`, the complementary
fixes still qualify. Exit 0 requires a strict superset of each individual
pass set, including the base. Exit 1 holds ties and any lost check, even
when total passes increase. `lost_from` attributes losses to each comparator.
Exit 2 rejects missing cases or non-boolean outcomes; never encode a failed
build or missing observation as false. The screen does not verify build
identity, independent tasks, statistical significance or deployment safety.

For a case with several requirements, both commands also accept a map of
property IDs to booleans **instead of** one boolean per case. Use the same
shape and the same nonempty set of properties for each case across builds:

```json
{"base":{"reply":{"marker":false,"size":true},"file":{"read":false,"write":false}},
 "left":{"reply":{"marker":false,"size":true},"file":{"read":true,"write":false}},
 "right":{"reply":{"marker":false,"size":true},"file":{"read":false,"write":true}},
 "joint":{"reply":{"marker":true,"size":false},"file":{"read":true,"write":true}}}
```

Here the reply still fails, but for a different reason. `patch-union` holds
and reports `"lost": [["reply", "size"]]`; `union-grades` grades the proposal
false. Property reports use `[case, property]` pairs so delimiters in IDs
are unambiguous. Flat panels still return string IDs. Record each result
independently: a single pass/fail bit cannot recover a lost requirement.
A gain on one property is not proof the entire case passes.

For selection by solved cases, add `--require-complete-gain` to `patch-union`
or `union-grades`. The joint build must retain all previous property passes
**and** complete at least one more case than each comparator. A case is complete
when every listed property passes. If both parents fail a two-check case and
the joint build fixes only one check, the default screen can clear it; the
stricter mode holds it if there are no other gains. Conversely, combining the
parents' complementary successes can qualify without solving a case new to
both. `patch-union` reports the newly completed case IDs by comparator in
`completed_over`. Flat panels have one check per case and the same verdict
in either mode. Missing builds remain ungraded. This does not license using
an incomplete panel or skipping independent validation.

## Which edits must be tested together?

Before combining several edits, declare what each edit and requirement touches,
then run `evolve verify interaction-plan edits.json`:

```json
{"sites":["opening","closing","limit"],
 "edits":[{"id":"open","reads":[],"writes":["opening"]},
          {"id":"close","reads":["opening"],"writes":["closing"]},
          {"id":"wrap","reads":[],"writes":["limit"]}],
 "requirements":[{"id":"closer","reads":["closing"]},
                 {"id":"opener","reads":["opening"]},
                 {"id":"size","reads":"shared-budget"}]}
```

A site is any piece of state an edit can change. `closer` must be tested with
`open` and `close`, because the closing edit reads what the opening edit wrote.
`opener` needs only `open`. `size` needs all three. An empty `edits` list in
the plan means the unedited base is enough.

- List edits in the order they are applied, and build every subset from the
  same base in that order.
- An edit's `writes` are all sites it may change. Its `reads` are everything
  that can affect what it writes, whether it applies, or which branch it takes.
  A site's own previous value is always assumed to matter.
- A requirement's `reads` must cover every site that can affect its verdict on
  **any** of these builds. A trace of the base run alone can miss a branch that
  an edit opens.
- Write `"unknown"` when a list may be incomplete. An unknown requirement needs
  the full build; one unknown edit sends every requirement there.
- Use `"shared-budget"` for size, time, token or call limits. These always need
  the full build.
- Optionally supply `guard` on each edit: all sites that decide whether it
  applies, or `"unknown"`. The planner includes guard dependencies in builds.
  To test applicability, apply the `after` subset from the original base, in
  order, then check the named edit. No guard means no separate applicability
  check. `full_build_required` describes requirements, not whether edits apply.

For single-line replacements in one file, `evolve verify replace-plan
edits.json` derives conservative dependencies without editing disk:

```json
{"filename":"example.txt","text":"alpha\nbeta\nnotes",
 "edits":[{"id":"rename","old":"alpha","new":"beta"},
          {"id":"revise","old":"beta","new":"gamma"},
          {"id":"annotate","old":"notes","new":"footer"}],
 "requirements":[{"id":"line-two","reads":["2"]}]}
```

`rename` makes `beta` ambiguous, so testing `revise` alone is misleading.
The plan includes both edits for line 2 and checks `revise` after `rename`.
Line numbers are one-based strings. Supply the actual target `filename`.
Only `.txt` and `.md` allow smaller builds: whole-file validation can reject
otherwise independent edits, for example when TOML keys collide. For every
other extension the plan requires all edits and checks each after its full
prefix. If an anchor might disappear, looser matching could change other
lines. That edit and subsequent edits are then unknown. Check the full build
in that case. This command does not validate patches, handle `replace_all`,
or prove that smaller builds will save time.

For complete unguarded declarations, a build settles a requirement exactly
when it contains every edit listed for it: leave one out and some edits with
the same declarations give a different result. One full build therefore covers
every requirement, and the plan never needs fewer builds than that. It helps
when smaller builds have already been graded or are reused across combinations.

The command reads declarations only. It cannot detect a missing site, does not
apply edits or run tests, and always reports `plan_only`. Exit 0 means a plan
was written, **not** that the combination passed; exit 2 rejects malformed
input or undeclared site names. Grade the builds separately and use
`patch-union` to compare the results. Requirements must be deterministic.

## Does a child keep only its own Python state?

In a **fresh disposable worker** with a trusted target Hermes checkout on
`PYTHONPATH`, run `python scripts/probe_kernel_lifecycle.py` and capture its JSON.
It starts real local Python kernels, changes session context and tears down all
kernels in that interpreter. Use an isolated home, writable scratch, read-only
root and no network. Never run in a serving process. No provider is needed.

Run `python -m evolution.verification kernel-lifecycle receipt.json` offline for
each revision. The fixed probe rotates a child's session, interleaves a sibling
sharing its batch ID, re-enters the first child's context, closes it and checks
the sibling before and after explicit reset. The parent must keep its own value.
`live_children` counts the maximum excess observed processes at the two closes
(one allowed after the first, none after the second); `tracked_children` counts
remaining non-parent registry entries before global cleanup. Each discrepancy
holds the result independently (exit 1); malformed receipts exit 2. Exit 0 is
`probe_only`, not approval. Verify the checkout, loaded modules and worker
identity externally. This staged test uses the target's owner helpers, real
session rebinding and resource cleanup with minimal child records; it does not
exercise spawning, model generation, actual summarization or remote kernels.

## Can the decision be made from the available evidence?

Run `python -m evolution.verification decision-support panel.json` before using
an empirical positive-outcome estimate to prioritize requests. Supply a positive
integer `min_families` and nonempty `training` and `target` lists. Every row
contains a globally unique decision `id`, a stable `family` string and an
`observation` (lowercase SHA-256 of the canonical decision-time state). Only
training rows include `verified` (boolean outcome of the next request). Group
related variants and repeated arms under the same family. Split families before
fitting. Hash the route, workload stage (including any supplied opening) and
features available before dispatch, never the answer or future receipt.

Target rows are counted once, in order of precedence: unseen state, too few
independent training families (`sparse`), enough families but no observed
success (`no_positive`), or supported. Exit 1 if any target row lacks support,
2 on invalid input including overlapping families or target labels, 0 otherwise.
A hold means abstain from this estimate, not that the task will fail. This does
not authenticate family IDs, prove calibration or authorize deployment.

Run `python -m evolution.verification outcome-collisions panel.json` to compare two
renderers on the same executed cases. Pass `{"cases":[...]}` with exactly four
nonempty strings per row: unique `id`, independently checked `outcome` (e.g.
`failed` vs `completed`), `control` and `candidate` (lowercase SHA-256 of each
visible representation). Freeze the cases and distinctions first. Use one panel
per observation surface; never include hidden fixture IDs or labels in a digest.
If executions differ between versions, check outcomes agree before pairing.

For every unordered pair with different outcomes, count identical observations
on control only (`resolved`), candidate only (`introduced`), or both (`remaining`).
One fix can hide one new regression in aggregate counts. The command prints only
counts and a decision. Any candidate collision holds (exit 1); malformed panels
or fewer than two outcomes give exit 2. Exit 0 only rules out exact collisions
here: noise like a random timestamp can distinguish two outputs without conveying
the outcome. Pair counts weight frequent cases heavily and are not independent
trials. For multiple acceptable actions use the decision ceiling instead.

Run `python -m evolution.verification decision-ceiling panel.json` before optimizing
a one-shot router or evaluator. Supply `{"cases":[...]}`. Each row has a unique
string `id`, `observation` (lowercase SHA-256 of exactly what the policy can see),
and `accepts` (nonempty list of distinct accepted action strings). Use consistent
labels, include all valid alternatives, and include abstention only if it is graded
correct. Do not hash hidden case IDs, future observations or grading labels into
policy inputs. Freeze the renderer and panel before looking at results.

For each identical observation choose the action covering the most rows. For
example, `{a,b}`, `{b,c}`, `{a,c}` overlap pairwise but no one choice satisfies all
three. The best fixed policy gets two. Exit 1 holds contradictory panels; restore
missing evidence, fix labels or allow a justified clarification. Exit 2 means
malformed input. Exit 0 means only that no exact conflict was found. This is a
uniform, in-sample ceiling for a deterministic mapping, not a prediction of model
quality, a split audit, or a bound on agents that can gather more information.
The caller verifies observations and labels. No prompts or action labels are
needed in the output.

When every case accepts the same safe fallback, set `"recheck": "probe"`
(where `probe` is the fallback action) and optionally `"max_rechecks": 10`.
The ceiling counts one probe per case in every observation group with no
shared direct answer. If two indistinguishable cases need opposite actions,
both need a probe, not just the minority. Exit 1 holds a panel if this
zero-error floor exceeds the budget even when `min_errors` is zero. With
context, the budget applies to the full supplied context; compare
`base_min_rechecks` to see the cost without it. Omit the budget for the
original diagnostic. A budget requires a recheck and a nonnegative integer.
This assumes the probe resolves the ambiguity; it does not prove a probe
exists, price its latency, or forecast real traffic.

## Locate a changed tool decision

`python -m evolution.verification shared-decision panel.json` reconciles forked
rollouts. Supply `receipts` (one per charged inference, including retries) and
`pairs` (each contains `control` and `candidate`, each with ordered `ids` and
boolean `success`). Each receipt has a distinct string `id`, provider, model,
`wire` (lowercase SHA-256 of the request), and the action-divergence turn fields
below. Example IDs: `["start","retry","answer"]` vs `["start","reply"]`.
Only the first receipt is shared. Identical requests billed twice need distinct
IDs. `unique` counts actual submitted receipts once; each standalone total
includes the shared decision. Do not add the two standalone costs as spend.
A failed arm or cost increase holds the panel (exit 1); invalid accounting exits
2. Exit 0 is diagnostic only. This checks internal consistency, not provider
authenticity, unreported requests, independence or production savings. Use
separate panels per workload and route when comparing effects.

`python -m evolution.verification action-divergence pair.json` compares one
completed `control` and `candidate`. Each arm has the following shape:

```json
{"model":"m","provider":"p","success":true,
 "initial":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
 "turns":[{"actions":["A","B"],"prompt":300,"output":40,"cache_read":50,"cache_write":0,"cost_nusd":2500},
          {"actions":[],"prompt":600,"output":25,"cache_read":100,"cache_write":0,"cost_nusd":4200}]}
```

Use the same initial request SHA-256 and route; one receipt per request,
including the final answer (the only empty action list). Map tool name and
canonical arguments to consistent opaque IDs locally. Only group simultaneous
calls whose order is immaterial. Keep duplicate calls. Prompt includes cache
reads and writes; use nonnegative integer tokens and nanodollars from actual
receipts. Do not substitute estimates or missing counters. `success` comes
from the independent task grader, not an inferred stop reason.

`first_batch` is one-based or null. `later_matched` counts missing calls at
that batch found later in the candidate, not proof of semantic recovery.
`added` and `omitted` compare multisets across the whole task. Deltas are
candidate minus control; prompt counts include repeated history, not just
new tool results. Exit 1 (`hold`) if either task failed or cost rose, 2 for
invalid panels, otherwise 0 (`diagnostic_only`). No promotion: the caller
must verify provenance, completeness, cache comparability and task coverage.
Do not exclude aborted runs from campaign spend; account separately for
attempts with no terminal answer. Never publish raw arguments or trajectories.

## Verify skill delivery for one decision

`evolve verify instruction-delivery ledger.json capture.json --sha256 DIGEST`
checks a prerequisite that `instruction-timing` deliberately leaves to its caller:
was the approved skill result visible **at this decision**, not just fetched in
some earlier batch? Use a separate check per dependent decision, including after
compaction. This does not change the timing command or grant promotion authority.

* Freeze a ledger independently of candidate output. Pin its exact file bytes
  with SHA-256 from a trusted record. Use a unique episode ID as `case` and
  one-based batch numbers. In this example the approved UTF-8 result is `abc`.
  The digest covers the complete tool result, not just a passage or source file.

```json
{"case":"run/1","provider":"fixture","model":"m","decision":2,
 "calls":[{"id":"c1","batch":1,"args":{"name":"style"},
           "sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}],
 "rules":{"title":["c1"]}}
```

* Record successful handler receipts and the ordered call/result events in
  the final outbound request independently. Each row uses the original ID.
  Do not manufacture events from the ledger or from a prior view. Pass `null`
  for an unavailable stream (including opaque checkpoints); `[]` means a
  complete capture with no matching evidence. This is a normalized local
  interface, not a live recorder. Treat captures as private.

```json
{"case":"run/1","provider":"fixture","model":"m","decision":2,
 "receipts":[{"id":"c1","batch":1,"text":"abc"}],
 "events":[{"kind":"call","id":"c1","tool":"skill_view","args":{"name":"style"}},
           {"kind":"result","id":"c1","text":"abc"}]}
```

All rules must pass. Each rule lists alternative approved dispatch IDs, not
conjunctive requirements. For a reference, add `file_path` to `args` and set
`owner` to a preceding root dispatch ID for the same skill. Its result must
arrive before the reference is dispatched and precede the child call in the
captured request. IDs are unique per dispatch within this episode. A missing
or duplicated pair in a complete stream, mismatched text, or a late receipt
cannot qualify. Only exact successful string results are supported. Result strings are compared
byte-for-byte, including blank or whitespace-only strings. A truncated empty
result cannot block an independently verified alternative. Supply only the
capture keys shown above. Even rows unrelated to the approved ledger must
use the documented schema and may not repeat an event kind for the same ID.
Duplicate evidence for a required ID withholds credit for that ID.

Exit 0 means `evidence_only`, 1 `hold` (including unknown), 2 invalid input or
ledger pin. The output counts rules, never tokens. This checks consistency of
trusted observations, not their authenticity, the author's choice of approved
sources, the model's use of them, or whether the provider retained them.

## Check instruction timing before deferring a workflow

Run `python -m evolution.verification instruction-timing panel.json` with a
frozen list of `required` rule names, `model`, `provider`, integer
`minimum_percent` (1–100), and nonempty `cases`. Example case:

```json
{"id":"one", "family":"root", "model":"m", "provider":"p",
 "baseline":100, "initial":85, "deliveries":[{"batch":1,"tokens":10}],
 "rules":{"core":{"ready":0,"first":1}, "test":{"ready":1,"first":2}}}
```

With `required` set to `["core","test"]` this saves 5 of 100 instruction
tokens. Batch numbers start at 1. `first` is the first decision needing the
rule (null if unobserved); `ready` is 0 for initial context, the batch after
which the instruction became available, or null for never. Same-batch tool
results cannot inform a decision already issued. Record each delivery once,
including unused fetches, even if several rules share it. Every positive
ready batch must have a receipt. The caller supplies the mapping and evidence;
the screen cannot prove the delivered text was sufficient or detect omissions
from the frozen inventory. Never defer mandatory policy based on this screen.

Exit 0 (`screen_only`) requires an observed need, zero late or absent
prerequisites for observed needs, and aggregate savings meeting the threshold.
Exit 1 (`hold`) retains misses and retrieval costs. Exit 2 rejects inconsistent
panels. Use one token convention and one route. This does not measure money,
additional model turns, or compliance. Confirm separately on held-out tasks.

## Check workload coverage before collecting outcomes

Run `python -m evolution.verification workload-preflight panel.json` before
funding a representative panel. Use **the same unit and classifier** on
both sides (e.g. individual terminal payloads, not tasks versus calls).
Freeze the target population, route, mutually exclusive strata and integer
percentage tolerance in advance. Supply positive integer counts, omitting
zeros. Keep unseen shapes visible rather than filtering them out.

```json
{"target":{"single":5,"compound":311},"planned":{"single":12},"max_distance_pct":10}
```

Exit 1 (`hold`) if the sets differ or total variation (half the sum of
absolute differences in proportions) exceeds the tolerance. Here 11 of
12 slots must change to hit 10%; at 5% no allocation this small can both
include every target shape and meet the distance limit. Exit 0 for a match,
2 for malformed input. `distance` is a fraction; decisions use exact counts.
`missing` lists absent target strata; `unobserved` lists planned strata not
seen in this sample, **not** impossible behavior. The proposal replaces the
fewest slots at fixed size, with both `proposal` and `replacements` null if
infeasible. Rerun after redesign. No input is rewritten or inference launched.

This measures composition, not independent task coverage or model quality.
Keep rare stress tests separate; an intentionally balanced experiment can
still be useful. Use `workload-mix` below for reweighting actual paired costs.

## Stress a savings claim against a different workload mix

`python -m evolution.verification workload-mix panel.json` checks a single
`model` and `provider`. Supply `weights` (positive integer counts by stratum,
e.g. `{"visible":3,"hidden":47}`) and `pairs`. Each pair has a unique `id`,
a `family` grouping related tasks, a `stratum` common to both arms, and
`control` and `variant` objects. Each arm has an externally graded boolean
`verified` and nonempty `receipts`: one per request including retries, e.g.
`{"id":"r1","models":["m"],"provider":"p","prompt":50,"output":8,"cost":0.02}`.
Use unique receipt IDs across the whole panel; shared calls are not supported.
Use a single currency. Fix strata before observing outcomes. Include every
measured stratum and no unsupported target strata.

Savings are control minus variant cost per verified task. Reweight the mean
spend and mean success rate within strata separately, then divide. Exit 1
holds a claim on any lost success, missing denominator, nonpositive observed
or target savings, or if dropping any one family makes target savings
nonpositive or undefined. Hold the target mix fixed when dropping a family.
Exit 2 means invalid data. Exit 0 means only that this sensitivity check
passed: it neither validates the proposed weights nor measures uncertainty.
Use measured exposure to make deployment claims, not a hypothetical mix.

Optionally freeze `"min_saving_pct": 20` in the panel before collecting data
(integer 0–100, default 0). Each check above must also save at least that
percentage of its own control cost per verified task. A positive exact tie
passes; zero savings still fails. For example, three equal-cost families
saving 90%, 10%, and 10% clear 20% overall, but removing the first leaves
only 10%, so `unstable_families` flags it. This floor applies again after
exposure. The reported saving amounts remain in currency units, not percent.

Even without a floor, the CLI compares JSON decimal costs exactly. For example,
`1.00000000000000001` versus `1` saves `1e-17` rather than tying as it did
with float parsing. If a nonzero saving would round to zero in the numeric
report, the CLI rejects the panel (exit 2) instead of printing a misleading zero.

For a change that first affects a later request, include `"exposed": 0` on
all earlier receipts and a positive integer on the first affected request.
Record the actual count on every subsequent request, even if it falls back
to zero. On control, run the same eligibility check without applying the
change. Supply receipts in chronological order, with retries. The first
positive count starts each arm's `post_exposure` comparison, including all
later spend. Both the full and suffix comparisons must pass. Missing exposure
on either side holds the panel rather than dropping pairs (`unmatched_exposure`
for one side, `unexposed` for neither). Partial annotations are invalid.

For a matched intervention, freeze `"require_matched_decisions": true` and
supply `decision_sha256` (64 lowercase hex digits) on the first exposed
receipt of each arm. Commit to the same canonical pre-change state on both
sides: the full ordered request history, current unmodified request, tool
schemas, candidate snapshot and verification contract. Compute this before
inserting any variant notice; the actual outbound wire hash is a different
commitment. A mismatch lists the pair in `decision_drift` and holds the
whole panel without removing its spend. Missing or malformed commitments
on exposed arms are invalid. The screen compares caller commitments; it
cannot authenticate them, reconstruct missing messages, or equate cache
residency. Leave this off for unmatched descriptive comparisons.

When cache reuse is a nuisance variable, predeclare `"max_cache_delta_tokens": 0`
for exact balance or a nonnegative integer tolerance in tokens. This option
requires exposure labels and both `cache.cached_tokens` and
`cache.cache_write_tokens` on the first exposed request of each exposed arm.
It holds the full panel if either absolute difference exceeds the tolerance
in any pair (`cache_drift`). Read and write differences never cancel. Billed
costs and later retries stay intact. Combine with `require_matched_decisions`
for matched interventions; neither check implies the other. Equal counters
do not prove identical cache residency. Balance the initial warm-up protocol
before collection. Do not use this filter to estimate the benefit of a change
whose purpose is to alter cache behavior, or select a tolerance after the run.

For example, costs `[10,5]` versus `[1,3,3]` save 8 overall but **lose 1**
from the second request onward. The extra retry counts. This is a sensitivity
check, not causal identification: trajectories and cache states may already
differ. Without any exposure fields only the original whole-task check runs.

## Stop only when a fixed efficiency target is unreachable

Run `python -m evolution.verification futility panel.json` between completed
cases of an exploratory screen, with a **complete**, positive-cost control and
any subset of final candidate cases. Freeze the control IDs, grader, route and
integer `min_saving_pct` (0–100) first. For example, this candidate can still
meet the target if its last success costs zero:

```json
{
  "model": "openai/gpt-6.3-astra", "provider": "nous", "min_saving_pct": 20,
  "control": {
    "a": {"verified": true, "receipts": [{"id":"1","models":["openai/gpt-6.3-astra"],"provider":"nous","prompt":100,"output":10,"cost":0.1}]},
    "b": {"verified": true, "receipts": [{"id":"2","models":["openai/gpt-6.3-astra"],"provider":"nous","prompt":100,"output":10,"cost":0.1}]}
  },
  "candidate": {
    "b": {"verified": true, "receipts": [{"id":"3","models":["openai/gpt-6.3-astra"],"provider":"nous","prompt":120,"output":20,"cost":0.16}]}
  }
}
```

Supply every charge including retries and failed cases, in one currency,
with distinct request IDs across both arms. Decimal costs are compared exactly
(adjusted exponent from −1000 to 1000); token counters must be nonnegative
JSON integers, with reads plus writes no greater than the inclusive prompt.
The caller owns receipt completeness,
case identity, and final grading. Do not omit failures or revise settled costs.
`stop_regression` means a control pass was lost. `stop_cost` means even granting
every remaining case a free success would miss the required reduction in total
cost per verified case. Both exit 1. Exit 0 means `continue` (incomplete) or
`met` (complete); inspect the decision, not just the exit code. Invalid inputs
exit 2. This offline command neither schedules calls nor authorizes promotion.
Do not shorten a fixed-sample study or report a partial panel as an effect estimate.

## Isolate a tool-result representation change

`python -m evolution.verification budget-frontier panel.json` compares two
recorded arms. Supply `model`, `provider`, and `control` and `candidate`
mappings in the `attempts` format below. Case IDs must match. Request IDs
must be distinct except for an identical shared opening row in the same pair.
For every control request cap, use its total recorded cost as a ceiling and
select the deepest affordable **uniform** candidate cap, including zero if
not even the first round fits. Shorter runs stay terminal. Count gained and
lost verified case IDs separately, never credit unfinished requests, and
charge shared openings to both standalone arms. Do not sum arms or points
as billed spend. Exit 1 if any point loses a case, 2 for malformed input,
0 otherwise (including ties). This retrospective screen does not predict
future prices, estimate unobserved continuations or authorize promotion.
A cap is a maximum per attempt, not a shared pool to reallocate by outcome.

For verification coverage, attach `state` (lowercase SHA-256 of the relevant
snapshot after each batch and at termination) to every row in both arms.
On every batch also supply `checks`, a list of distinct successful probe IDs
on **that snapshot**, e.g. `["normalize:mixed-case", "banner:nightly"]`.
Use `[]` for no passes. Either field enables validation of the entire panel.
A trusted recorder must bind probes to the observed bytes, including dependencies
and test inputs; exclude stale checks within a batch. Never infer passes from
command strings, a clean exit alone, or the agent's claims. Freeze IDs across
arms. Repeating a check gives no extra credit; one call can pass several checks.

At each ceiling `lost_checks` counts missing (case, probe) pairs among cases
verified in both arms. Only checks matching each arm's own final snapshot count.
Any loss also exits 1. A case absent from the candidate is already counted by
`lost`. Omit both fields for legacy case-only scoring. This is a relative floor,
not a minimum suite: two equally untested runs can tie. It does not validate
the recorder, freshness outside the snapshot, or the adequacy of the checks.

Alternatively, replace `checks` on **every** batch with `probes` (empty list
if none). The trusted harness can build each record with:

```python
from evolution.verification.evidence_stop import probe_receipt

receipt = probe_receipt(request=row["id"], state=row["state"], check="ordering",
                        contract=assertion_bytes, fixture=input_bytes, passed=verdict)
```

Use canonical bytes for the assertion and its environment/dependency manifest
(`contract`) and the specific input (`fixture`). Keep implementation bytes in
`state`, not in the contract: different solutions can satisfy the same test.
The helper hashes the two byte strings with SHA-256; it does not run the check
or authenticate a recorder. Use opaque identifiers and non-sensitive fixtures:
hashes do not conceal low-entropy data. Record failures too. A receipt must
match its batch request and state, and `passed` must be a boolean. Only a
matching (check, contract digest, fixture digest) gets credit. A failure cancels
credit for that identity on the same final snapshot even across retries.
This compares successful coverage, not suite health: a failed control probe
sets no floor. Mixed formats and mismatched bindings exit 2.

For trusted, deterministic, single-source pytest runs, use the existing
`pytest_evidence` plugin with `--evidence-input` for the frozen dependencies
and inputs. After independently matching the run to the executed request:

```python
from evolution.verification.evidence_stop import pytest_probes

row["probes"] = pytest_probes(report, request=row["id"], state=row["state"])
```

Here `state` is the observed source SHA-256. Use isolated read-only inputs,
a complete run and stable parameter IDs. The contract binds runtime, input
manifest digest and the node's test module digest. `pytest-call-v3` also
binds the available conftest and collection-time local import digests plus the
full collected node-to-file digest map. Another test module can supply constants
or fixtures even without calling the source. Reordering the same inventory is
fine; changing a sibling file or selecting a different subset changes **all**
contracts. Recollect v2 evidence rather than comparing across versions. Declare
late imports via `--evidence-input`; unbound runtime imports are rejected.
Legacy reports without either binding still produce `pytest-call-v1` and
cannot substitute for v3 checks. Recollect both arms together. Even an unused
helper edit can change this identity. The fixture digest hashes
the node ID, **not** dynamic fixture values: freeze those in the input manifest
or use explicit receipts instead. Only call-phase entries into the source on the
main thread or on a thread started after the test's setup began count. A printed pass, setup-only call or unrelated test earns no credit.
A call is not proof that an assertion examined the right behavior. Keep the full
suite verdict separately; failures outside the observed source still matter.
This adapter checks the source, not the provenance of the caller's request ID.
Never use an untrusted worker's self-report as evidence.

`python -m evolution.verification evidence-stop panel.json` reports one arm of
an autonomous retrieval trial with no initial answer evidence. Supply `model`,
`provider` and `attempts` mapping distinct case IDs to nonempty request lists.
Each row needs a globally unique request `id`, `models: [model]`, `provider`,
inclusive `prompt`, `output`, reported `cost`, disjoint `cache` counts
(`cached_tokens`, `cache_write_tokens`), `kind`, `calls` and `evidence`.
Use `kind: batch` for a completed tool batch, positive executed call count and
a boolean marking whether its results supplied sufficient evidence under the
frozen task rubric. Only later batches count as post-evidence; these may still
be necessary verification. End with `verified`, `other`, `empty`, `length` or
`pending` (unexecuted tool request), zero calls and false evidence. Only verified
answers backed by an earlier batch count toward cost per success. Charge all
requests, including unfinished cases. Labels come from the external grader;
exit 0 means a valid report, not permission to stop or promote a policy.

Optionally set `"request_cap": 3` (positive integer) to replay a shorter
budget on the same recorded requests. Full totals remain at the top level.
`at_cap` charges through the last allowed response but treats any tool batch
requested there as pending: it executes no calls and adds no evidence.
`beyond_cap` counts attempts with observed continuations (`continued`), those
verified later (`verified`), additional metered requests and their cost, and
pending attempts with no recorded continuation from that cutoff (`unobserved`).
Do not add these costs to full spend. This is a prefix comparison, not a
prediction for missing turns or a controller that changes prompts near its
limit. Use only when the controller stops before dispatch at the cutoff.

`python -m evolution.verification paired-requests panel.json` checks fixed
single-response measurements, **not** autonomous repairs. Supply `model`,
`provider` and a nonempty `pairs` list of `{control, variant}` receipt objects.
Each receipt contains `models: [model]`, `provider`, inclusive `prompt`, `output`,
reported `cost`, `cache: {cached_tokens, cache_write_tokens}` (disjoint counts),
`indices` (distinct streamed choice indices, must be `[0]`), `finish` (nonempty
array of finish reasons), boolean `tools_requested` and lowercase SHA-256 digests:

- `wire`: full outbound request JSON; no repeats within the panel.
- `masked`: same request with only the selected tool content replaced by `""`.
- `body`: original canonical tool result before either representation.
- `gold_hash`, `answer_hash`: expected and observed typed answers.

Commit consistently (e.g. SHA-256 of `json.dumps(value, sort_keys=True).encode()`)
at capture time. Check the codec round trip separately. This trusts capture and
external grading, not a proof of provenance. Do not submit raw prompts. Keep
repeats in separate panels and account for retries outside this one-shot test.
Exit 0 (`prompt_only`) requires every pair to shrink with both exact answers,
normal stops and no further tools. Exit 1 (`hold`) retains metered failures and
ties. Exit 2 rejects malformed or incomparable panels. Observed cost delta is
variant minus control, never a promotion verdict. Check cache sensitivity and
verified end-to-end performance separately.

## Check whether a cost ranking depends on warm starts

`python -m evolution.verification cache-sensitivity pair.json` takes `model`,
`provider`, `control` and `variant` (one chronological request list each),
`residual_tokens` (fixed unclassified tokens per request), and a positive
`write_premium_per_million` (write minus read price in the cost currency).
Use the economics receipt format above, adding `provider` to each row and
requiring `cache.cached_tokens` + `cache.cache_write_tokens` + residual =
`prompt`. Only use append-only runs with nondecreasing prompt counts and a
validated linear price difference. Do not fill in missing cache counters.

Count reads beyond the preceding prompt minus residual (zero capacity at
start) as excess. For each arm independently reprice anywhere from none to
all of this excess as writes, holding generation and all other charges fixed.
For variant minus control, the minimum charges only control and the maximum
charges only variant. `both_adjusted_delta` reprices both fully. Exit 0 only
if variant stays cheaper throughout; 1 for control or `replicate` (including
ties); 2 for invalid inputs. This bounds a scenario, not statistical uncertainty.
It cannot establish cache provenance or detect a rewritten prefix from lengths.
Freeze prices and matched work externally. Verify outcome parity separately,
keep actual expenditure and repeat ambiguous comparisons with controlled cache
conditions before promotion. No live requests or automatic policy changes.

## Check whether smaller requests still pay once compaction moves

Smaller requests reach the compaction trigger later, so a long cached history
is resent for longer. Repricing stock's own requests misses that cost.

`evolve verify compaction-cost plan.json RUNS.jsonl.gz ... --sha256 DIGEST`

```json
{"stock":"raw","candidate":"packed","minimum_saving":0.05,
 "prices":{"base":{"read":0.1,"new":1.25,"summary":1}},
 "sessions":[[128000,"coding",1821,0]]}
```

Freeze the plan before scoring. Prices are relative input prices; `sessions` lists
every `[window, family, seed, rep]`. Each ledger line (plain or gzip) is one run
with those four fields and `arm`, `trigger`, `T`, `asked`, `ok`, `failed`, `cuts`,
`sums` and `led`. `led[arm]` lists requests in order as `k`, `q`, `inp` (inclusive
input), `cached` and `out`; `sums` lists summary calls. The stock run must also
carry `led[candidate]`: the same requests priced for the candidate.

Record integer `requests_sent` (including retries) and `summaries_sent` separately
at dispatch in each run. Do not derive them from exported arrays: this would
hide missing charges. Historical exports without counters are not eligible.
Each `q` from zero through `T` (final answer inclusive) begins with `k: main`;
additional `main` or `re` calls within a round are charged. Summaries may run
ahead of compaction, so the number of cuts is not a summary counter. This
checks coverage against producer counters, not the accuracy of the producer.

`change` = `matched_change` (same requests, same compactions) + `shift_change`
(the candidate's own run, including any repeated calls). Sessions are averaged
within a family, then families equally, separately per window. Exit 0
(`cheaper_in_model`) needs the minimum saving and no dearer family in every window
and price set; 1 is `hold`; 2 rejects missing, failed, repeated or incomparable runs.

Compaction timing varies between identical runs. Rerun stock and score the rerun
as the candidate on the same sessions: a change of similar size is noise, even
with exit 0. The exit code does not test this.

Requests start with a cold cache and cannot read more than the previous request
held. This is a price model over saved ledgers, not a provider bill or a
confidence interval. Output is not priced; compare `output_tokens` and task
success separately. Every ledger file and the decompressed gzip total are capped
at 64 MiB, so oversized or expanding ledgers are refused, never read.

## Screen generation cost before buying an artifact

Run `python -m evolution.verification generation-budget plan.json` before
spending. Example (illustrative prices only):

```json
{"model":"repair","provider":"api","verified":["r1"],
 "attempts":{"r1":[{"models":["repair"],"provider":"api","prompt":100,"output":10,"cost":0.3}]},
 "objective":"efficiency","uses":2,"saving_fraction":0.5,
 "generation_cost":0.25,"per_use_cost":0.025}
```

Use one normalized baseline route and currency. Include failed attempts and
retries; `verified` lists distinct externally graded successful attempt IDs.
Freeze expected applicable completions, gross downstream saving fraction (0–1),
one-time generation and validation expense, and incremental delivery expense
per use. Do not double count delivery in the gross reduction. For a rejection
bound use optimistic assumptions, including a defensible lower bound on cost.

Net = uses × (baseline cost per verified completion × saving fraction −
per-use expense) − fixed expense. The example ties, so retain baseline.
`minimum_uses` requires strictly positive savings (null when impossible at the
assumed rate); `possible_at_full_saving` sets the gross saving to 100%.
Exit 0 means economically feasible under assumptions only, **not** spend
approval, proof of transfer or deployment. Exit 1 rejects nonpositive efficiency
or routes `quality`/`research` to separate review. Exit 2 rejects malformed
inputs. Compare cache conditions and recheck realized outcomes separately.

## Measuring programmatic tool use (diagnostic only)

Call `evolution.verification.composition.summarize(messages)` once per ordered,
deduplicated session. Supply assistant `tool_calls` as lists of `{id, function:
{name}}` objects and tool results with `tool_call_id` and raw JSON `content`.
The result contains counts only. No code is executed or arguments inspected.

- `tool_turns` counts assistant messages requesting tools; parallel calls
  contribute one turn but multiple `outer_calls`. Neither is a billing meter.
- `code_calls - unknown` is the denominator for `multi_dispatch_cells` (two
  or more reported RPCs). Missing, malformed and ambiguous receipts are not
  zero-work cells. Never concatenate sessions: IDs can repeat.
- `reported_dispatches` sums Hermes `tool_calls_made`, including work in
  `non_success_cells` (also broken out as `non_success_dispatches`). This
  excludes ordinary Python operations. Dispatch does not prove successful
  execution or persistence. Compare against separately verified outcomes.

### Calibrate nested tool attribution

For a trusted Hermes checkout in a fresh, disposable offline worker, use a
writable scratch cwd and isolated HOME, HERMES_HOME and TMPDIR. Enable the
local session kernel, make the checkout importable and run
`python scripts/probe_nested_dispatch.py` (use an absolute script path from
scratch). Capture its stdout to a JSON file outside the worker. Then run
`python -m evolution.verification nested-dispatch panel.json` in the evaluator.

Each row contains step, cell status, kernel reuse, reported count and the
ordered names from the host RPC log since the cell boundary. No arguments,
output, paths or error text are exported. Exit 1 holds a disagreement; 2 means
malformed observations. Exit 0 covers these fixtures only. A function definition
can mention a tool without running it, a later call can invoke it twice, and a
failed cell can already have performed work. A successful cell with one dispatch
can also have called a different tool than its source suggests.

Use only on an otherwise idle local worker with no outstanding calls. This uses
private kernel fields, not a general logger. Neither counts nor names prove
success or persistence. Do not infer names for older count-only receipts.

### Does a forced-tool result transfer to autonomous choices?

`python -m evolution.verification choice-transfer panel.json` is a reach
screen for a specific mechanism, **not** a causal estimate or promotion rule.
Freeze the routes, cases, independent families, dispatch criterion and positive
`min_families` before collecting. Supply trusted, paired observations:

```json
{"routes":[["provider","model"]],"min_families":1,
 "cases":[["a","family","choice"]],
 "pairs":[["a","provider","model",[true,false,true,true,3000],[true,true,true,true,2000]]]}
```

A case is `[id, family, mode]` with mode `forced` (diagnostic) or `choice`
(tool selection free within the tested menu). Each route needs every case
exactly once. Each arm, control then candidate, is `[visible, dispatched,
compliant, verified, cost_nusd]`: the relevant tool was visible before the
decision, its target operation actually ran, method constraints were respected,
the task independently passed, and all requests including retries were metered
in integer nanodollars. For a nested reader, invoking Python alone is not a
dispatch. Unknown evidence is not false or free: withhold the panel. Validate
receipts, route, paired inputs and tool availability upstream.

Only visible, dispatched, compliant **control** choices supply family support,
even if their answer failed. Never select controls by candidate behavior.
`both`, `control_only`, `candidate_only` and `neither` partition choice pairs
by this same eligibility on each side. Per-arm `invisible`, `bypass` (visible
without dispatch) and `violations` can overlap. Costs retain every attempt,
separately by mode. Losses compare compliant verified outcomes across **all**
choice cases including bypasses. A gain cannot cancel a loss. Exit 1 holds
any route with a loss or insufficient control families; 2 rejects invalid
inputs. Exit 0 means sufficient opportunity without observed loss, not proof
of benefit. A tool description can affect selection itself; evaluate that as
a whole-policy intervention rather than claiming a within-tool effect.

### Audit representative tests against a complete run

To separate calls reaching the same Python function with different bound
arguments, record each case in a dedicated synchronous test worker:

```python
from evolution.verification.caller_modes import observe, panel

cases = []
for case in fixtures:
    with observe(target) as seen:
        run(case)
    cases.append(seen)
columns = panel(cases)  # add independently recorded failed and selected lists
```

Pin one target code object and revision per panel. Use ordinary Python
functions in the current thread, without another profiler. Closures sharing
code are pooled; generators and coroutines are unsupported. Record only
completed observations: never treat worker errors as missing calls. `not-called`
is its own stratum, not proof of reach. Each call token describes positional,
keyword-only, then variadic slots in code order after defaults. Exact built-in
containers, strings and bytes distinguish empty from nonempty; boolean modes
and None are explicit. No payloads, names, lengths or call order are recorded.
Keep profiles private: branch choices can still convey information. One
representative per shape is not correctness evidence; different strings can
hit different behavior. Keep outcome labels out of selection.

`python -m evolution.verification trace-audit panel.json` checks one suite
on one pinned revision. Collect every case after the same warmup. Freeze
selection before seeing test outcomes and independently replay the selected
cases to check that the traces still match. Example:

```json
{"profiles":[["A"],["B"],["A","B"]],"events":[0,0,1,1,2],"failed":[1,3],"selected":[4]}
```

Profiles are distinct nonempty sets of call target IDs (include path,
qualified name and line). Each event is a profile index for one case;
`failed` and `selected` index cases, all zero-based. Do not encode an
unobserved outcome as a pass. Here the selected case reaches both targets
but misses two failures. `missing_profiles` counts unrepresented target
sets. `profile_error_floor` sums minority outcomes per profile: the fewest
mistakes possible if predicting pass/fail from the profile alone.
`random_miss` is a **different** comparator: exact [numerator, denominator]
for missing every observed failure when choosing one independent uniform
case from each profile; null if none failed. It is not a future risk bound.
Exit 1 holds incomplete target coverage, omitted failures or mixed outcomes;
2 rejects invalid input. Exit 0 permits dependency screening only, never
omitting correctness tests. The caller owns roster completeness, independent
replay and data provenance.

### Mine argument probes from proposal edits

In a disposable, network-disabled, read-only candidate worker with Hermes
Agent on `PYTHONPATH`, run `python -B scripts/argument_probes.py --pair
/parent/tools/arg_validation.py /candidate/tools/arg_validation.py` and
repeat `--pair OLD NEW` for each modified module. Bind the new paths to the
actual imported candidate upstream. The script imports candidate code and
changes the worker registry temporarily; it is not a sandbox.

`review_index` is a zero-based index into the sorted union of `candidates`
from all pairs. Resolve locally rather than exporting potential source
literals. For example, `sorted(candidates(old_bytes, new_bytes))[index]`
for one file. Null means abstain, not pass. The extractor considers public
identifier strings in comparisons, subscripts, get/pop in new or changed
top-level functions, excluding `tag` reserved for follow-up controls. It
can include values and miss computed names. With at least three fields,
probe an echo handler under two namespaces using an open dynamic schema.
Each nonmodal normalized result gets one vote per namespace with a unique
mode. Review only a unique positive leader. This detects asymmetry, not
correctness: shared breakage produces no contrast, and legitimate special
fields can be unusual. Independently verify the proposed key with fresh
values, closed schemas and ordinary controls. Never auto-promote a repair.

For a trusted repair loop, add `--evidence`. Instead of an index it prints
`{"candidate_count": n, "evidence": null | {...}}`: the selected namespace,
the probe arguments, the handler calls and error flag observed for that field,
and the same observation for the namespace's peer majority, with the field
name restored. This exports one source literal and the candidate's observed
behavior. Use it only inside the worker or a loop that already sees the
candidate source. The peer majority is a contrast, not an oracle; confirm the
expectation with the controls above before sending it as repair feedback.

### Transfer prose contrasts to timestamp and file round trips

On the host, import `EPOCH, roster, grade` from
`evolution.verification.text_roundtrip`. Freeze `keys = roster()` and send
`json.dumps([[kind, text, EPOCH] for kind, text in keys])` to standard input
of `scripts/probe_text_roundtrip.py` copied into an isolated read-only Hermes
checkout with its dependencies. Run with `python -B` in a disposable,
networkless worker. No file targets should be opened. Decode its sole JSON
array, then `grade(dict(zip(keys, outputs, strict=True)))` on the host. Check
both counts are zero and repeat in reverse order with the corresponding keys.

The fixed panel checks 388 gateway timestamp render/strip/rerender cases
and 756 built-in file-reference targets and spans. A common empty parse is
a failure, even when both peers agree. Do not feed `@image` directives to
this parser: the image history consumer has a different contract. This
panel does not test actual file expansion, media rendering or model behavior.

For historical transfer, use `history_support(kind, rows)` on one fixed
ordered panel per consumer. Supply each exact decoded module source and
its full list of JSON observations, not pass bits. Verify source digests,
input order and dependency identity separately. The worker omits the
`plugins` keyword for parsers predating it; use an isolated checkout with
no registered providers. Count incompatible imports separately.

Report unique module texts, distinct pairs of direct function ASTs (without
docstrings), and distinct serialized output vectors. The middle count
ignores globals and helper changes; it is not a behavior fingerprint. One
output vector means this panel did not distinguish any versions, even if
all passed. Do not infer power to catch real defects from that result.

### Separate patch placements before grading them

`placement.separate(rows)` accepts 2–64 variant IDs, each mapped to the
same 1–512 probe IDs and canonical observation strings. Serialize typed
observations consistently; include both target and reference kind, not
only a Boolean. Keep expected answers and submission labels outside the
selector. Preserve the full roster; absent observations are not passing
checks. Remove volatile fields only under an explicit comparison contract.

The result is a minimum-cardinality set of probes preserving every observed
pairwise difference, plus groups the full panel could not distinguish.
An empty selection means no evidence of separation. The exact search
refuses more than 16 distinct nonempty split patterns. No check here
establishes which variant is right. Review absolute invariants, including
shared failures, then recheck on new inputs and all required consumers.
Collecting the entire panel up front is a diagnostic cost, not a saving.
Pass `required={...}` to retain specific consumer controls even if the
calibration patches show identical behavior. For example, when file and
folder handling always change together, one can disappear from a minimum
panel and leave a folder-only defect invisible. Pin at least one real
case for each independently required contract before reducing the panel.

### Preserve repair decisions on an observed panel

`placement.separate(rows, preserve_failures=True)` accepts only `"P"` and `"F"`
for each observation. Use it to audit a fixed set of already graded revisions
when a repair must fix something without losing any passing case. For example,
`FP` and `PF` are distinguishable by the first check alone. That check makes
the second revision look better even though the second check regressed.

The selector keeps a witness for each direction in which a pass became a
failure, plus a failure for every non-clean revision. This preserves equality,
strict inclusion and incomparability of failure sets on those rows, not the
number or identity of all failures. Required probes, context coverage and the
16-split search limit still apply. Identical all-pass rows can yield no probes;
that is not a passing verification run. Do not supply the reduced panel as the
acceptance contract for a new repair. Grade unseen revisions on the full suite.

### Check both sides of ordered transitions

For a reviewed discrete sweep, call `placement.transition_pairs(axis, baseline)`
with `{probe: (domain, integer_coordinate)}` and matching `{probe: string}`
observations on the intact build. Pass the returned set as `required` to
`separate`. Different types or units should have different domains. Adjacent
means one coordinate step; missing values never imply a measured edge.

When every value changes, a reviewed projection such as replacing digit runs
with `#` can expose unit or layout changes. Use it only for selecting probes,
not for grading them. Keep full-value checks and independent controls: a
wrong numeric value inside a stable format can evade all transition probes.
A threshold calibrated in one direction need not catch the opposite shift.

### Preserve consumer coverage while separating placements

Pass `coverage={probe_id: set_of_context_ids}` to `placement.separate`.
Record the intact consumer on the same inputs, check instrumented and
unmodified outputs agree, then use frozen IDs such as caller location plus
argument kind. Pass an explicit empty set for observed non-use; reject a
missing trace upstream. Pin non-calling controls separately via `required`.
The exact search jointly covers observed contexts and distinguishes outputs.
The 16-pattern limit applies to the combined masks, not consumer count.

A shared caller can process files and folders. A single caller hit does not
prove both were checked. Conversely, argument kinds do not guarantee edge
cases: a plain path and a punctuation-ending path can reach the same call.
Use `stratify=True` to cover both varying and constant examples for each
context where observed. This uses output diversity, not pass labels.
Perturb probe tie order and test new edits before trusting a smaller panel.
Never treat missing consumers, unobserved inputs, or stale traces as covered.

### Trace a shared formatter before changing its output

Call `consumer_roles.sites(source, module, symbol)` on each Python source
that mentions the symbol. Review `(line, owner, role)` results, especially
comparisons: a reader may reserialize an old value and require an exact
match. Replay old rows through the proposed reader, not just fresh output.
Interpolation and comparison are immediate syntax contexts, not inferred
semantics. This only follows direct absolute `from` imports, including
aliases. Shadowing may yield false matches; wrappers, attributes, and
non-Python mirrors require separate inspection. Never prune verification
based on an empty result. Confirm the actual consumer observes the edit.

### Check filename boundaries separately from prose

`text_roundtrip.filename_boundaries()` generates synthetic POSIX names with
paired quote delimiters or terminal punctuation. Send `("file", name, EPOCH)`
rows to the same probe and compare each output to
`[["file", name, True, True, True]]`. Keep this separate from `grade`, which
checks only the original frozen roster. Do not infer correctness from
agreement between formatters: a shared consumer can strip literal punctuation.

For a shared formatter change, persist `@image:` text with the **old**
formatter and verify the new history reader still projects the original
caption and directive with matching synthetic file and image bytes. Testing
only newly serialized rows conceals compatibility losses. Keep ordinary
handwritten sentence punctuation distinct from machine-generated filenames.

### Challenge a deadline repair with matched prose

For a reviewed seed such as `SCHEDULED_UNTIL={STAMP} then resume`, call
`evolution.verification.prose_contrast.contrasts(seed)`. It returns pairs
of templates differing only in the initial after the timestamp. Replace
`{STAMP}` in both with the same complete zoned timestamp. Cover both past
and future deadlines. Compare the stored deadline, scheduling event, state
and wake events after two readiness passes on fresh tasks. A mismatch
flags inconsistent handling for review. Check both sides independently
against the expected instant as well: identical refusals are not a pass.

The ASCII punctuation sweep includes synthetically awkward prose. Use
only where wording cannot change intent. An empty tuple is abstention;
exclude multiple markers and ambiguous time continuations during review.
Group failures by punctuation and seed before counting distinct defects.

### Expand Kanban deadline proposals as data

Use `deadline_templates.expand(templates, dates)` on synthetic inputs only.
Each proposal has one literal `{STAMP}` slot and an `expect` value of
`deadline`, `absent` or `reject`. For example:

```python
panel = expand([{"pattern": "SCHEDULED_UNTIL={STAMP} then retry", "expect": "deadline"}],
               ["2028-02-29T00:03:22", "2027-07-01T23:59:59"])
```

The host supplies timezone-free dates. Each expands across UTC and two signed
offsets, with whole seconds and dot/comma fractions. Identical strings are
collapsed; contradictory expectations raise. No template expression is executed.
Review the resulting proposals before freezing a contract. In particular,
multiple markers and marker substrings inside other identifiers may have
unspecified semantics. Preserve disagreements for review rather than silently
changing the expected result. Pass only strings to the isolated worker. Call
`resolve_deadline(reason, None)` without scheduling anything: map `None` to
`absent` and `ValueError` to `reject`, otherwise compare exact epoch seconds.
Record host-supplied formatting separately from model discoveries, and keep a
bare-marker control. This checks parsing, not dispatcher wake-ups.

### Pair literal and structural pipes in table rows

`evolution.verification.pipe_variants.expand(cells)` accepts an existing
reviewed list of expected cells, not cells inferred from the candidate. For
simple single-backtick spans such as `` `x|y` ``, pad the internal pipe and
keep the span as one cell; remove the delimiters in the paired case and
expect two cells. Change one cell at a time. A returned empty mapping means
abstention. Review the generated row → cells mapping before freezing it;
this narrow transform is not a general Markdown parser. Run only the row
strings through the isolated `split_table_row` worker. Compare the entire
ordered list on the host, not just column count. Preserve the source tests.

### Derive proposed refusal checks from a changed test fixture

`effort_contrasts.mine(before, after)` reads two Python test sources as ASTs,
not executable modules. It considers added module-level literal strings with
one quoted `supported` list of recognized effort levels. For a full list and
its singletons it proposes uppercase positives, denial prose, an unsupported
key and compound names. A dictionary maps messages to ordered expected levels.
A missing panel is abstention, never a passing check.

Use only synthetic fixtures. Inspect the proposed expectations against the
request, then freeze once outside the candidate workspace. Do not let the
candidate supply the roster for its own grade. The list grammar and reversal
rules are hand-written, not a general interpretation of error text. The
original string can include arbitrary fixture content: keep it local and use
opaque indices for external reports. With the ordered worker below, use
`grade_panel(panel, dict(zip(panel, outputs, strict=True)))` on the host,
sending `list(panel)` as the messages. A sole `none` is parsed but does not
turn an enabled max request off. Keep the fixed controls as independent tests.

### Pair requested behavior with neighboring refusals

For changes to Hermes reasoning-level rejection handling, freeze
`evolution.verification.effort_contrasts.cases()` before evaluating either
revision. The same ordered labels appear as a supported field, supported
prose, refused values, unsupported prose and compound names. Send only the
message strings to a read-only worker using the pinned agent source:

```python
from agent.reasoning_effort import rejection_listed_efforts, clamp_effort

outputs = []
for message in messages:
    parsed = rejection_listed_efforts(message)
    outputs.append((parsed, clamp_effort("max", parsed)))
```

On the host, bind the reply to its source and original order. Pass
`grade(dict(zip(panel, outputs, strict=True)))` to the repair controller as
the per-case results, where `panel = cases()`. Fail the run on transport or
shape errors. Both the exact ordered list and the effective clamp must match:
a wrong list can leave `max` unchanged. These are explicit parser requirements,
not inferred intent or proof of a provider retry. They do not test arbitrary
provider formats, route overrides, or whether reasoning was actually enabled.

### Compare a frozen relation across revisions

Use `observed_relations.changes(groups, before, after)` on the **same**
synthetic context, normalization and operation at both revisions. Freeze the
variant groups once before scoring. Each pair is `split` if equal values now
differ, `joined` for the reverse, `persistent` if unequal both times, or
`stable` if equal both times. A missing observation on either side is
`unknown`. Inspect pairs, not just whole groups: one old discrepancy can
hide a new one. Cost is quadratic in the number of variants per group.

Prioritize new splits during review, but retain persistent differences for
separate audit. Neither a split nor a join establishes intent: enabling a
larger context budget can legitimately separate an alias from its base.
Stable means the pair agrees, not that either individual output is unchanged.
Record exact revisions, scope changes, and independent acceptance evidence.

### Hold out a whole operation when learning alias comparisons

Use `observed_relations.transfer(panels, target="compaction")` when the
operation under review might itself corrupt calibration. Supply at least two
peer panels, each a `discover` input with the same context and variant keys.
Include `"compaction": {}` as a placeholder. Only relationships supported by
every peer survive. Freeze them before collecting target observations, then
use `inspect_row` on each target row. A missing variant is unknown.

For example, compare `base`, `suffix` and `trim` model spellings for each
model ID. The wire identity and supported effort vocabulary can agree *within*
each operation without returning the same data type across operations.
Use canonical serialized strings, including `"null"` for a real null result;
reserve Python `None` for unavailable evidence.

Choose and record the peer operations before inspecting target results. Two
keys do not establish independence: peers can share a normalizer or a defect.
Check a deliberate exception such as an extended-window cap, which is supposed
to differ. Do not transfer to such a target as a requirement. Report contrasts,
abstentions and missed cases separately; no inferred group is a pass criterion.

### Discover observed equivalences across operations

`evolution.verification.observed_relations.discover(rows)` takes a mapping
from calibration context IDs to aligned `{operation: observation}` dictionaries.
Use at least four distinct synthetic contexts. Serialize values consistently
(e.g. canonical JSON strings retaining types). Use `None` for missing data.
Operations are grouped only when their output columns match exactly, vary
across contexts, and contain no missing observations. A constant gate cannot
supply evidence of equivalence, even if every answer happens to be correct.

Freeze the groups before inspecting any new context or candidate. Call
`inspect_row(groups, row)` to report `equal`, `different`, or `unknown` per
group. For example, compare a model capability decision on a bare ID, a
picker alias and a case variant. Do not apply that expectation to the context
budget: the alias intentionally changes it. Operations and projections are
specified by the caller, not learned. No candidate execution or inference
is performed by these functions.

Inspect sensitivity to calibration choice, including alternative partitions:
a single inconsistent training row can remove a useful relation. Small binary
output spaces can also create accidental matches. A difference is a review
lead, not a failure; no groups or no differences never constitute a pass.
Keep independent checks for shared errors and namespace each task separately.

### Screen for lost behavior without a fixed implementation

For synthetic, unique single-line V4A deletion hunks, run this **before**
selecting a repair. `run_isolated` below represents your ordered worker
adapter, not a built-in executor. Pin the source and roster; abort the batch
on worker failure or order changes. Return a string per edit or `None` for a
refusal, never a textual error in place of the result.

```python
from evolution.verification.sibling_screen import probes, calibrate

rows = [("prefixFLAG\nnext", "-FLAG")]
baseline = run_isolated(parent, probes(rows))
keep = calibrate(rows, baseline)
outputs = run_isolated(candidate, rows)
if len(outputs) != len(rows):
    raise ValueError("wrong candidate batch size")
inspect = [i for i, value in keep.items() if outputs[i] != value]
```

The baseline batch costs three edits per input. It compares each deletion
with two replacements after removing their distinct inserted markers. If
the baseline disagrees with either projection, abstain: whole-line deletion
can legitimately remove a newline that replacement keeps. Never calibrate on
the candidate. Keep all rows in independent acceptance testing. A shared bug
can survive every projection; flags suggest review, not automatic rejection,
and no flags do not prove the original bug was fixed.

### Suggest whitespace cases across Python modules

`evolution.verification.string_neighbors.neighbors(before, after, seed, limit=24)`
compares syntax trees of two Python sources. A change to recognized whitespace
comparisons, string methods or literal patterns enables a fixed menu of whitespace
variants on **synthetic** seed text. It never imports either source. Replacements
across all runs come first, followed by single-run replacements and insertions
at word edges. The limit counts distinct generated strings, not valid inputs.

This is a screening aid. It cannot infer what should stay unchanged, and may
miss changes to helpers or report irrelevant changes like a variable rename.
Always run the seed and independent controls even on abstention. Reject inputs
outside the consumer's domain (e.g. newlines in a single Markdown row) and
confirm expected behavior separately before adding a case to a frozen roster.
Use the same ordered inputs for every candidate, never a candidate-specific
pass threshold. Do not use user files as seeds or send raw outputs to models.

### Expand a V4A deletion before freezing the repair contract

Use `evolution.verification.deletion_boundary.expand(text, hunk)` on a
synthetic reproduction such as `("prefixFLAG\nnext", "-FLAG")`. It varies
indentation, adjacent text, trailing whitespace, LF, CRLF and an unterminated
last line. The expected behavior is exact substring removal, except that a
terminated whole row takes its indentation and ending with it. This is a
narrow compatibility rule, not a general fuzzy match or patch oracle.

Deduplicate triples across seeds and existing cases **before** assigning IDs.
Keep the expected strings on the host. Send only `(input, hunk)` pairs in
order to a disposable isolated worker running the actual V4A parser and
matcher. Return the resulting text or `None` for a refused edit. Call
`grade(cases, outputs)` for the controller's indexed pass map. A worker
crash, wrong source, reordered or incomplete batch is an infrastructure
failure, not a repair verdict; the adapter owns order and source binding.
Calibrate on intact revisions and reserve separate inputs for acceptance.

### Bounded repair controller

`evolution.verification.repair_controller.run` coordinates trusted adapters,
not model execution or deployment. Give it a host-owned immutable source ID,
a nonempty set of required case IDs and three callbacks:

- `verify(id)` returns `(tested_id, {case_id: passed_bool})` for a complete
  isolated run on a frozen contract, or `None` on infrastructure failure.
- `evidence(id)` returns a confirmed public counterexample (e.g. replayed
  `--evidence` from the argument or table probe) or `None` to abstain.
- `propose(id, example)` returns `(candidate_id_or_None, cost)` even for
  malformed edits. Persist private checkpoints and receipts before returning.

Use positive integers for `attempts`, `budget` and per-call `reserve`, with
costs in the same integer units as the budget. The adapter must bound the
request; the controller checks remaining funds before dispatch and records
an overrun after billing. Adapter exceptions abort; reconcile before restarting.
Every retry uses the last verified checkpoint, never a regression. A strict
subset of failures advances it. Only `stop == "passed"` clears the contract.
Keep final independent evaluation separate: repeated screening is selection,
not an unseen test. No default provider, filesystem writes or automatic merges.

### Gateway repair transfer: prose between tables

Inside a network-disabled disposable worker, mount the candidate Hermes Agent
checkout read-only on `PYTHONPATH` with its pinned dependencies. Run
`python -B scripts/table_transfer.py` from this repository. The benchmark
imports and executes candidate code; it is not itself a sandbox. No platform
connection or model is needed. Require normal completion, a JSON report with
`count` 2304 and no `failures` (exit 0). Exit 1 with a complete report means
behavioral failures. Do not count crashes or incomplete reports as passes.

For rejection-only screening, add `--fail-fast` to either roster. It runs
in the same order and exits 1 at the first behavioral failure, returning
`incomplete: true`, the number actually run, and that case with its reasons.
Never treat this report as a full failure inventory. Passing candidates must
still complete the full roster; their report is unchanged. Use the default
mode to compare failure sets and diagnose regressions. Missing or malformed
reports are infrastructure errors, not behavioral rejections.

For repair feedback, use `--evidence` instead of `--fail-fast`. After the full
roster it reduces the first header-only failure where the first table's header
appears before inter-table prose with no first-table row in that chunk. A
reverse deletion pass removes data rows only when both tables retain a row,
the same symptom persists, and the shortened input has no other errors.
`evidence` includes the synthetic `text`, `limit`, `measure` (`len` or UTF-16
`units`), retained `row_counts` and original `case`. Null means no eligible
example, not a pass. Reduction calls aren't roster checks; replay the example
in a fresh worker before using it. This assumes deterministic splitting and
doesn't guarantee a minimal example. Never send raw candidate output.

Each `seed/cap/measure/delimiter/limit` identifies one check. Compare failed
keys between repairs, not just totals. Two tables vary in width, outer pipes
and Unicode content. Change one prose character between them (`:` vs `|`)
without changing either length metric. Include a roomy limit as a control.
Check exact nonblank rows and prose in order, header placement on each chunk,
and character or UTF-16 limits. Ignore blank lines and terminal page counters.
Allow a message boundary to replace one space inside a prose line, never
inside a table row. `--wrap-controls` adds unmatched `[` and backtick cases
that can cause an early message break. Require 4608 checks in that mode;
it is a regression panel, not an independent confirmation set.
This synthetic stress panel does not grade arbitrary Markdown, delivery or
whether the agent independently found the repair. Once used for selection,
keep it as a regression suite, not unseen transfer evidence.

### Select component probes without correctness labels

`python -m evolution.verification blind-witness panel.json` selects two
inputs for independent review, **not** a winning implementation. Freeze two
components, two donors X and Y, a common parent, environment, input generator
and output normalization before observing results. Run the parent, each donor
intact, and each of its two single-component transplants onto the parent.
Supply a JSON array with one row per input, all lowercase SHA-256 digests:

```
[input, parent_result, X_result, X_left_only, X_right_only,
                       Y_result, Y_left_only, Y_right_only]
```

Hash canonical inputs and observed semantic results, never pass/fail labels.
Do not encode infrastructure failures as comparable outputs. For a left probe,
the intact donors must disagree; each left-only result must equal its intact
donor and each right-only result must match the parent. Reverse for right.
Choose the smallest eligible input digest per side, independent of order.
Repeated identical inputs count once. Inconsistent repeats or malformed rows
exit 2. Missing either side holds the pair (exit 1). Exit 0 is `review_only`:
use an independent requirement to determine the expected result of each
selected input. Neither consensus nor changing the parent establishes which
answer is right. This is a local contrast on these donors, not a guarantee
about interactions in other combinations. Grade any proposed assembly intact
on held-out requirements and charge calibration and review before claiming
savings. Keep source bindings and the full input map with the trusted caller.

### Read-only page coverage

`python -m evolution.verification page-coverage panel.json` checks which
pages were returned by the host, not whether a program used or saved them.
Freeze a trusted inventory before execution. Supply `snapshot` (lowercase
SHA-256 of the fixed source snapshot), `required` (nonempty unique pages),
and `cells` in the panel. Each cell carries the same `snapshot`, `dispatched`
(number of dispatched reads, not refusals), and `reads`. Pages in both lists
are `[source_id, one_based_offset, sha256_of_utf8_text]`. Fix one page size
and decoding convention per inventory. Use opaque nonempty source IDs and
`null` for a failed read only in `reads`. A failed attempt does not erase a
verified page. A conflicting digest holds even after a later match.

Exit 1 lists missing or conflicting coordinates; 2 rejects malformed or
out-of-scope evidence. Exit 0 is `coverage_only`, never approval to skip a
read or repeat a write. The caller must establish source stability and own
both inputs; this does not authenticate a candidate-supplied panel. Never
use truncated argument previews to infer page identity.

For a calibration run, use `scripts/probe_page_coverage.py` like the nested
probe above in a non-root Linux worker with read-only root and no network.
Only run the supplied trusted synthetic fixture. A temporary thread profiler
observes actual dispatch returns, not predicted tool calls. The first cell
reads four pages but misses `a` at offset 3. The second returns that page
then raises. Feed the full panel and then the first cell alone to the CLI;
expect coverage and a hold respectively. This tests the local kernel only.

### Did the first reply show the evidence, or only a later scroll?

`evolve verify evidence-exposure plan.json receipts.json --sha256 DIGEST`
compares two arms of a recall experiment without a model. A better scroll page
cannot help a reader who never opens it, so first replies and all replies
together are graded separately.

The plan holds the answers. Keep it away from whatever makes the calls:

- `stores`: store name to source ID to `{"session", "text"}`, for every stored row.
- `cases`: `id`, independent `group`, `store`, `question`, `required` and `stale`.
  Each `required` group is a list of acceptable `{"source", "text"}` items. All
  groups must be shown. List an equivalent statement in another row as an
  alternative if it should count. `stale` lists superseded statements.

Receipts have `control` and `candidate`. Each has `rows` (store to source ID to
integer row ID, recorded at insertion) and `calls` (case to ordered
`{"args", "reply"}`, with the raw `session_search` reply).

| Outcome | Meaning |
|---|---|
| `right` | Every group was shown in its own source row. |
| `partial`, `stale`, `missing` | Some groups, only a superseded statement, or neither. |
| `ambiguous` | The words were shown, but in a title, snippet or row that is not the listed source. |
| `invalid` | A row's text, ID or session does not match the store. |

Text matches after canonical Unicode and whitespace normalization. Case,
punctuation and wording must match. A phrase must sit whole inside one unclipped
piece. The command refuses evidence that repeats inside its source or cuts a word,
questions or calls that contain evidence, and follow-ups to a row or session that no
earlier reply showed.

Exit 1 is `hold`: a lost case, an ambiguous or invalid case, a failed call or
an unstored source. Exit 2 is unusable input. Exit 0 is `evidence_only`, never
approval. The report has IDs, counts and bytes, not source text, so use opaque IDs.
Count `groups`, not cases, as independent. `identical_first_replies` equal to `n`
means only follow-ups could differ.

Limits: the runner must be trusted to record rows and calls. Swapped labels on two
rows with the same text and session cannot be detected. Compaction children,
redacted rows and paraphrases are not supported. Seeing evidence is not using it.

## Recombining rejected Python repairs (experimental)

`evolution.verification.recombine.proposals(base, current, donor, limit=8)`
yields `(names, source)` variants. Supply LF-normalized Python source strings:
the version the agent edited, the current implementation, and the agent's
modified file. Try individual restores in source order, then a joint restore
if the attempt budget allows. Only stale simple module assignment values and
first string arguments of calls within top-level functions are considered.
The matcher uses syntactic names and identical bytes, not binding resolution;
renames, shadowing, repeated calls and changed dependencies can defeat it.
It starts from the donor, so **other current changes may be absent**. Do not
install outputs or assume a successful compile implies a valid merge.
Run this heuristic inside a resource-limited worker, grade variants in fresh
isolated environments, then use the screen below and the current full suite.
Count every attempted variant and grading cost. No model or tests are called
by the generator and nothing is promoted automatically.

## Repair screening: keep each previously passing behavior

`python -m evolution.verification.ratchet plan.json evidence.json --commitment "$PIN"`
compares trusted grader outputs, not candidate self-reports. Before generation,
freeze the suite (including its oracle and environment), run it on the current
baseline, and save the SHA-256 of the exact plan bytes independently as `PIN`.
Use immutable IDs and one boolean per behavioral case; aggregate scores hide
regressions. Example plan and subsequent evidence (substitute the saved digest):

```json
{"suite":"sdk-v1","baseline":"main-sha","required":["wrapped"],"checks":{"wrapped":false,"compound":true}}
```
```json
{"candidate":"patch-sha","commitment":"<PIN>","checks":{"wrapped":true,"compound":true}}
```

Exit 0 requires a gain, no losses, and every required case passing. Exit 1
reports no improvement or a tradeoff; 2 means invalid input. A previously
failing nonrequired case may remain failing. Do not encode errors, skips or
unobserved behavior as false: abort grading. The digest binds the baseline,
not provenance or truth of results. The caller must verify artifacts, execution
and identity. Rebaseline both arms on any new suite, never silently add checks
mid-comparison. This opt-in screen neither replaces final tests nor merges code.

## Historical repair: reproduce the first failure sooner

When the grader has a previous test file and an updated regression test, it can
prioritize new or modified tests without dropping the rest. In an isolated
single-process worker, stage the previous file outside test discovery and run:

```sh
python -m pytest -x -p evolution.verification.changed_first \
  --changed-first-from /work/before.txt tests/test_module.py
```

This optional plugin stably moves changed functions and methods ahead of other
items from the same file, including their parameterizations. It compares Python
syntax trees, not line numbers. Multiple collected files or an unreadable or
unparseable previous file leave collection order unchanged. Only pytest's `-x`
stops execution. If the changed tests pass, the remaining tests still run.

Use only for early feedback, not grading. Helpers, fixtures, class decorators,
inherited methods and dynamic generation can change behavior without changing a
test definition. Reordering can also change fixture lifetimes and expose or hide
order dependencies. Confirm the failure and verify the final repair in ordinary
order **without** this plugin or `-x`. Keep historical tests out of generation.

### After a source edit

The same plugin can order any collected set of tests around changed source lines:

```sh
python -m pytest -x -p evolution.verification.changed_first \
  --changed-line evolution/routing/order.py:40-44 --changed-line-map=/work/lines.json
```

Repeat `--changed-line` for each edited range. The optional map is JSON,
`{"tests/routing/test_order.py::test_name": [["evolution/routing/order.py", 41]]}`:
the source lines each test ran, with paths written as in `--changed-line`. Number
the edited lines as they were in the revision that was mapped. This repository
does not record the map for you. Keep the `=`: given a separate path, pytest treats
it as a test location, can pick another root folder and then matches no test IDs.

Tests run in this order, keeping collection order within each group:

1. tests in the module's own `test_<module>.py` that ran a changed line
2. other tests that ran a changed line
3. the rest of `test_<module>.py`
4. everything else

If several test files share that name, one in a folder named like the module's
folder is preferred; otherwise all of them count. Without a map that
lists a collected test, only the file name is used, and pytest's collection summary
says so. Every collected test
is kept, including repeats. `rank(nodes, changed, lines)` gives the same order for
a list of node IDs. With `--changed-first-from` as well, changed tests lead.

A map can miss tests that work through child processes or read a source file as
data, and it goes stale, so never use it to skip tests. The limits above apply here too.

## Shortlisting pytest orders for timing

Run `python -m evolution.verification select-order panel.json` with a trusted
panel shaped like `{"control":{"case1":[red,green]},"candidates":{"policy1":{"case1":[red,green]}}}`.
Replace red and green with full broken and corrected `pytest_evidence` JSON
objects collected under each order. The plugin records `execution_order`
explicitly because serializing a sorted object loses the actual test order.
Pin cases and policy identities outside the panel; do not accept candidate-written reports.

Keep the same fixture bindings across the four full reports **and** each
`-x` timing for that case. The same checks as `repair-outcome` apply to
loaded conftests, collection-time local imports and unbound runtime imports.
Declare late-loaded helpers using `--evidence-input` on every run. Mismatched
bindings invalidate the comparison (exit 2), even with the same failure site.
Legacy panels without these fields do not establish fixture parity.

Each candidate must match the entire control roster and pass the strict
comparison below on every case. From those that pass, select the smallest
sum of tests through the first failure on broken sources (one run per case).
Keep control on ties with control; break other ties by policy name. Exit 0
shortlists a strict improvement, 1 retains the control, 2 means invalid evidence.
`rejected` lists inequivalent cases, not slower policies. This is a discovery
proxy only: confirm on fresh cases with measured stop-on-first times before
using a policy. No ordering is installed or run by this command.

## Is a shortlisted order worth its cost?

`python -m evolution.verification batch-payback panel.json` screens **one observed
serial batch**, not projected traffic. Supply `control` and `variant` objects
keyed by the same distinct source SHA-256s, each mapping to `{"ns": 123,
"verdict": "…"}`. Use lowercase hex digests, positive integer elapsed
nanoseconds and a digest of the canonical complete grade (frozen contract,
case inventory and all outcomes, including failures; omit timing). Verify
provenance, completeness and the common environment before export: matching
opaque digests cannot prove those properties. Never count repeats as new inputs.

Include explicit nonnegative integer `setup_ns`, `calibration_ns` and `audit_ns`
for incremental costs outside the timed variant, plus `target_bps` (0–9999;
1000 means strictly more than 10% saved). Charge all three costs once, even
when omitting one pair. `meets_target` describes the whole batch. Exit 0 only
if the batch and **every** single-pair deletion clear the target, 1 for hold
(including a singleton), 2 for malformed or mismatched evidence. Removing the
largest contribution above target is the worst deletion. This checks dependence
on one input, not statistical significance or transfer across task families.
`target_uses` projects the first count clearing the target at unchanged mean
per-use times (null if impossible); this estimate never overrides a hold.
The optional `eligible` list restricts credit to distinct measured source hashes
available for **new** work at the decision point. Freeze it before timing. For
example, exclude reference solutions, previously graded checkpoints and the
unmodified control. Omitting it scores the full measured panel. All outcomes
are still validated and all fixed costs remain; charge any excluded work needed
for selection in calibration. A retrospective subset is diagnostic only.
No grader, cache, or deployment settings are changed.

`python -m evolution.verification order-payback panel.json --sweeps 10`
repeats the strict shortlist check, then screens a projected number of **future**
complete sweeps of the same broken cases (not successful runs or edits).
Use the select-order panel with positive `seconds` on every full report, plus:

- `timed_candidate`: the exact winning policy name.
- `timings`: each control case mapped to four chronological stop-on-first
  reports, each with positive `seconds` and `arm` A (control) or B (winner),
  in ABBA or BAAB order. Each must match its full broken run through the
  first failure including execution order, coverage and failure site.
- `extra_seconds`: explicit nonnegative overhead, including excluded cases,
  unsuccessful attempts and any setup cost outside the submitted reports.

Charge all supplied full runs (even losing policies), timing trials and overhead
once. For each case take the smaller control-minus-candidate saving across
first and second positions within adjacent pairs, then sum across cases. Losses
count. `break_even` is the first whole number of sweeps with strictly positive
net seconds, or null if savings are nonpositive. Exit 0 projects positive net
savings at the requested horizon, 1 retains control, 2 indicates bad evidence.
This is a scenario, not a forecast or an installer. Freeze the horizon, timing
boundary, environment and IDs outside the panel. Labels cannot prove execution
or distinct attempts. Do not transfer the projection to a changed workload.

## Screening a proposed pytest order

Before timing early exits, collect four **full** `pytest_evidence` reports:
original order on broken and fixed sources, then proposed order on each.
Call `evolution.verification.order_equivalence.compare(broken, fixed,
reordered_broken, reordered_fixed, require_sites=True)` on the decoded dictionaries.
Require `equivalent` on every case. A `ValueError` is unusable evidence, not a pass.
The screen checks outcomes, which tests entered the source and failure sites
for nodes failing in both orders. `failure_sites` fingerprints the exception
class and traceback modules, qualified functions and line numbers, not messages,
locals or full paths. Pin the interpreter, plugins and dependencies: a changed
wrapper can change the fingerprint. The same line can still fail on different
values; inspect traces separately. Mixed old/new reports are rejected. Omitting
`require_sites` allows four legacy reports to use the old outcome/coverage check.

When present, execution order must match within each broken/fixed pair.
Modern reports must agree on runtime and every collected test-module digest,
including tests collected but never reached by a timed `-x` run. If any report
for a case declares `--evidence-input` files, all four full reports and every
`-x` timing must carry the same `inputs_sha256` for that case. Wholly unbound
reports remain readable but cannot establish fixture parity. Do not mix
these with legacy panels lacking both fields. Legacy panels cannot prove parity.

Only use trusted runs. Pin the full test roster, source hashes, test bytes,
environment and ordering commands externally; the reports alone cannot detect
four identically truncated rosters or establish which plugin actually ran.
Passing is a prerequisite for timing, not permission to grade in reordered mode.

## Historical repair: record failures at the pytest boundary

In a separate, isolated grading worker with CPython 3.12+ and pytest, load the opt-in plugin
from a trusted checkout (or copy just `pytest_evidence.py` into a directory on `PYTHONPATH`
and use `-p pytest_evidence`). Use a new output file outside the tested tree for each run:

```sh
python -m pytest -p evolution.verification.pytest_evidence \
  --evidence-source path/to/module.py --evidence-out /work/results/red.json tests/test_module.py
```

Use the **pytest process** exit status, not a log reader's or final pipeline stage's. Check
`exit` against it, `source_sha256` against the staged bytes and `source_unchanged` on both runs.
`failed` lists call exceptions with a single failed call outcome and observed target execution;
`covered` records non-module Python starts during the call hook on the main thread or a thread
started after that test's setup began (a web test client's server thread), not setup
or teardown. Compare `nodes` across broken and repaired versions with the same tests. Require
identical node sets, every expected failure covered on both sides and passing on the repair,
and no nonstandard outcomes, retries or fixture errors. `repair-outcome` accepts tests skipped in
setup only when exactly the same nodes skip on both sides; they are neither targets nor required
passes. Its `skipped` field counts required tests that ran on neither side: `missing: 0` does not
cover them, and `repair_only` says nothing about them. Other gates still refuse skips. Check
compatibility separately.

If some tests must run for the verdict to mean anything, add `require_observed` to the
`repair-outcome` panel: a nonempty list of distinct node IDs from `required`, chosen before
collecting either run. The result gains `unobserved`, the number of those tests skipped or absent
in the candidate, and any such test holds the repair (exit 1). Other matching skips stay
acceptable. An empty list, null, duplicate or unknown ID is an error (exit 2). Without the key
nothing changes. A test counts as observed when its body ran; this does not check that it
asserted anything or reached the changed source.
Never count missing reports or empty `failed` alone as success.

This narrows the search for reproductions, not proof of causation or a trust boundary. Use
one process without xdist or other instrumentation, fresh sources without stale bytecode,
and trusted tests. Subprocesses, threads and alternate filename spellings can miss coverage.
Keep reports local: node IDs may contain parameter values. Do not send them to repair workers.

## Compare declared pytest inputs after an edit

Use a trusted, isolated, single-process CPython 3.12+ checkout. Run once, then
repeat collection from the same directory after the edit. For example:

```sh
probe() {
  python -B -m pytest -p evolution.verification.pytest_evidence \
    --evidence-source evolution/verification/route_support.py \
    --evidence-input evolution/verification/cli.py \
    --evidence-input evolution/verification/answer.py \
    tests/verification/test_route_support.py "$@"
}
probe --evidence-out before.json
# After editing, with fresh bytecode-free inputs:
probe --collect-only --evidence-out now.json
python -m evolution.verification pytest-freshness before.json now.json
```

Verify both pytest statuses separately. Collection imports code and runs hooks.
The comparison itself reads local JSON only. Exit 0 (`declared_match_only`)
means a previously green run touched the target and its observed inputs match;
1 holds for changes, previous failures or no target coverage. Exit 2 means
invalid evidence, including legacy reports without the new bindings.
The invocation digest covers directory, pytest root and explicit arguments
except `--collect-only` and the output path. The plugin also fingerprints
loaded conftests and ordinary local `.py` modules in `sys.modules` at collection.
The `conftest_sha256` binding includes the selected pytest configuration file,
`PYTEST_ADDOPTS`, `-W` filters and configured `filterwarnings`. This prevents
credit for a warning turned from an error into a pass by changing the test
policy, plus the interpreter's `-O`/`PYTHONOPTIMIZE` level and `-X dev` (stripped
assert guards in the code under test can turn a failure into a pass). It also binds the loaded plugin set: module plugin source digests
(including `PYTEST_PLUGINS` and entry-point plugins outside the checkout) and
plugin distribution versions, since a plugin can rewrite a failed report as a
pass. Reports also carry `environment_reads`: a hashed name -> hashed value map of
every `os.environ` read after configure (except `PYTEST_CURRENT_TEST`) whose value
still equals the launch environment captured when the plugin is imported.
Values conftests or fixtures set during the session (random temp homes) are skipped.
Repair, order and selection comparisons refuse pairs where a variable read by
both runs has different values; a variable read by only one side follows a
changed code path and is not compared. Reads through `os.environb`, C code or
subprocesses are invisible. Config-only comments can also invalidate a comparison. Recollect both
sides after upgrading: older pairs lack these checks. Keep other options,
environment and plugins fixed; this is not a complete environment fingerprint.
A change to an imported but unused module can therefore hold. Local modules
first seen at session finish (`unbound_runtime_imports`) hold even on a clean
checkout: collection cannot establish their current bindings. Between two
full runs (repair-outcome, order and selection checks) those late modules are
bound by their bytes at session end (`runtime_imports`: hashed name -> hashed
bytes, plus the older `runtime_imports_sha256`) and compared. Modules both runs
loaded must match; a module only one run loaded is not compared, because a red
run often stops before lazy imports the green run reaches; likewise reports
with an `imports` map (local modules loaded at collection) compare only the
modules both runs loaded, at collection or later, because changed source can
import different modules at its top level;
pytest probe receipts still refuse them. Declare those
helpers on **both** runs (here `answer.py` is imported inside CLI dispatch).
Use a fresh process with an external virtualenv. Only paths under the invocation
directory are scanned. Removed modules, custom loaders, bytecode, reads of data
and external packages can escape observation. Declare other inputs with repeatable
`--evidence-input`, including config, helpers, fixtures and dependency locks.
Keep the environment and plugins pinned. Undeclared imports, external state,
changes during collection and environment drift may be invisible. Never use
this diagnostic as authorization to skip a check, accept a repair or claim a
new pass. A README consumed by a test is a dependency too.

## Historical repair: check the installed source before generation

An offline worker can still read the answer from its own installed agent. Before starting
it, run the standalone checker in a **separate disposable instance of the same pinned image**:

```sh
python3 -I -S -B evolution/verification/repair_sources.py /opt/hermes < targets.json
```

Supply a nonempty JSON array of objects with `path` (unique POSIX `.py` path relative
to the scanned directory), `parent` and `fix` (distinct lowercase SHA-256 hashes of raw
source bytes from the pre-fix and corrected revisions). Keep this manifest and the report
outside the generation workspace. Exit 0 requires the pre-fix bytes at each declared path,
no exact fix copy among regular Python files under the root and no adjacent target bytecode
(legacy or standard `__pycache__`). Exit 2 means reject or investigate, including missing
or divergent sources and unreadable directories. `other` is not evidence that a fix is absent.

If the worker redirects bytecode, also run the check at the same absolute source path
with the worker's cache mounted and `-X pycache_prefix=/path/to/cache` **before** the
script name. `-I` ignores `PYTHONPYCACHEPREFIX`, and `-B` suppresses writes, not reads.
A `prefix:` entry means the redirected mirror contains target bytecode. A missing prefix directory fails the check;
an unspecified prefix or empty mount point cannot prove what the worker sees. Do not share a grader cache with generation.

Use a trusted, immutable tree. The scan does not traverse directory symlinks, inspect
archives or prove semantic equivalence, interpreter provenance or isolation. Audit other
visible roots, exclude hidden tests and history, smoke-test runtime startup and grade
in a clean environment. Prefer one target per image: combining unrelated historical
modules can break imports. This opt-in check makes no model requests or changes to files.

## Commands

```
python -m evolution.verification facts saved_atom.xml --out facts.json
python -m evolution.verification seal facts.json --manifest public/manifest.json \
    --sealed vault/hidden.json --seed 2026 [--hidden-fraction 0.33]
python -m evolution.verification freeze --manifest public/manifest.json \
    --control control.md --candidate candidate.md --out freeze.json
python -m evolution.verification questions --manifest public/manifest.json \
    --sealed vault/hidden.json --control control.md --candidate candidate.md --freeze freeze.json --out public/questions.json
# Trusted evaluator only: send ONE question at a time to a fresh context.
# Never let either arm read questions.json: sibling prompts contain answers.
#   {"artifact_sha256": "<sha256 of the arm file>", "responses": {"<task id>": "text"}}
python -m evolution.verification evaluate --manifest ... --sealed ... --freeze ... \
    --control ... --candidate ... --control-responses ... --candidate-responses ... --out verdict.json
python -m evolution.verification replay  <same inputs> --verdict verdict.json
```

Exit codes: `0` accept or done, `1` rejected by policy, `2` integrity failure.

## Guarantees

- **Paper-disjoint splits.** Whole papers go to train, val or hidden. Tasks
  about one paper (ID, title, first author, year) never span splits.
- **Hidden-set commitment.** The manifest carries only
  `sha256(salt || canonical(hidden tasks))` and the task count. The sealed
  file (mode 0600, refused if placed beside the manifest, never overwritten)
  holds the answers and salt.
- **Frozen arms.** `freeze` hashes both artifacts before questions go out.
  Responses must name the frozen artifact hash and cover exactly the hidden
  task IDs. The CLI rejects duplicate JSON keys before evaluation or replay,
  including repeated task IDs in a response file.
- **Leak checks.** Evaluation fails if a hidden paper's ID or title appears
  in the manifest or in either artifact.
- **Grader pinning.** The manifest records a digest of the grading source,
  so changing the grader invalidates sealed sets and old verdicts.
- **Paired decision by paper.** Scores are averaged per paper and compared
  with the sign-flip test in `evolution.core.stats`. Acceptance requires
  `p <= alpha`, mean gain `>= min_delta` and no regressed papers by default.
  Sets too small to ever reach `alpha` are rejected as underpowered.
  Use `seal --preserve-primary` to reject even one lost primary answer, such as
  a previously correct title offset by a newly correct author on the same paper.
  This choice is bound to the manifest before questions are released. Both modes
  report `regressed_primary_tasks`; year remains diagnostic only. The statistical
  unit stays the paper. Re-seal for this grader; replay older sets at their pinned revision.
- **Independent replay.** `replay` checks the verdict's self-hash, recomputes
  the verdict from raw inputs and requires byte-identical output. The
  verdict also carries a hash-chained trace of every grade.
- **Anti-gaming grading.** Hedging across other known IDs, titles, authors or
  years gets no credit. Titles require whole-answer equality after compact normalization. Fact lists must have nonempty, distinct titles under that same rule. A title with no surviving ASCII letters or digits is unsupported by this grader. Re-seal with the updated grader before a new comparison. Authors need a full name or initials plus surname.
  Atom input with a DTD or entity declarations is refused.

The binary grading revision requires a fresh seal (`hermes.verification.arxiv/2`); earlier verdicts are not interchangeable.

## Provenance

Salvaged from PR #150 (objective arXiv verifier and paper-disjoint split),
with fixes: first-author grading no longer matches the surname "He" against
the word "he", IDs at the end of a sentence are detected, facts are loaded
from saved API data and cross-checked against the ID's YYMM prefix, and
#150's CLI and `evolve_skill` wiring were not ported. The design follows
issue #118 (sealed hidden evaluation, frozen baseline, replay, fail closed)
as groundwork for issue #116.

## Limitations

- It cannot prove that responses came from the frozen artifact. It binds
  them by declared hash only. Someone must run the arms in an isolated
  environment and keep both the sealed file and question bank out of reach.
  Treat the public fixture as a smoke test only; the paper universe is known.
  Year is derivable from the identifier. Pin the manifest and freeze record externally.
  Reuse of a holdout for adaptive search invalidates its p-value.
- Only arXiv retrieval facts are covered (new-style IDs only). There is no
  code-patch target, patch/revert trace, rejection cache or curriculum yet
  (#118 items, needed for #116).
- Not yet wired into `evolve_skill.py` fitness.
- Seeds are deterministic, so whoever can choose the seed can choose the
  split. Fix the seed before looking at candidates.

### Identifier leakage control

The year is encoded in the YYMM prefix supplied in the question. Require
complete answers and report `by_kind` scores for all four fields, but use
only ID, title and first author for the paper means, paired test and regression
counts. `hidden_tasks` counts all four; `primary_tasks` counts three per paper.
An ID decoder that answers nothing else must not qualify. Grader changes
invalidate old manifests: resealing old answers is exploratory, never a new
confirmation. Metadata accuracy alone does not prove a tool was used.

In a retrospective local Qwen 2.5 3B instruct run on 14 papers from the public
fixture (seed 6087, hidden fraction .61), the prompt explaining YYMM scored
18/56 versus 1/56. Thirteen of its points came from year, none from title.
Without year: 5/42 versus 1/42, three improved papers and eleven ties,
one-sided paired p=.125. No promotion. This is a diagnostic, not a claim
about a fresh private holdout or about the model in general.

## Generate interaction cases from existing fixtures

Use `insertions` before `select` when a test exercises a sequence of events.
Give each event a stable name, not a runtime ID or private payload. The helper
keeps the relative order of each seed and inserts each observed event once
at every position. It includes repeated events, skips the original fixtures,
and returns sorted, distinct tuples. A budget overflow raises rather than
silently changing which interactions get tested.

```python
from evolution.verification.witness_selection import insertions

seeds = [("reason", "batch", "reason", "call"), ("reason", "message", "call", "reason", "call")]
probes = insertions(seeds, limit=100)
assert ("reason", "batch", "batch", "reason", "call") in probes
```

Use small trusted fixtures. `limit` bounds the number of returned cases, not
input length. Materialize fresh identities per occurrence. Freeze the panel
before grading; check an independent invariant on both the reference and the
candidate (e.g. preserve each batch's output position after persistence).
Report invalid or ambiguous compositions separately: two valid inputs need
not be valid together. Do not run untrusted events or promote a candidate
just because it agrees with the reference. This helper neither executes
fixtures nor changes the acceptance gate.

## Selecting test fixtures on development faults

`evolution.verification.witness_selection` shortlists equal-cost test inputs,
not agent responses. Supply one row per template and one Boolean per fixed
(case, fault) column in the same order for every row. True means executing the
fault changed an observable result relative to a verified reference. Reject
missing results and broken positive controls upstream; never count a tool
error as a detection. Keep column IDs with the matrix: the selector checks
shape and types, not column identity.

```python
from evolution.verification.witness_selection import select, refine

hits = {"plain": [True, False, False], "near": [False, True, True]}
assert select(hits, 1) == ["near"]
assert refine(hits, ["plain"]) == ["plain"]  # would lose the first check
```

`select` greedily adds the most uncovered columns until the budget is used or
nothing helps. `refine` keeps the baseline size, taking only one-for-one swaps
that add coverage without losing any current column. Neither finds a guaranteed
global optimum. The union assumes independent detections: context windows,
ordering and truncation can hide errors in combined fixtures. Rerun the actual
combined set on fresh faults and compare individual losses before adoption.

## Does runtime context replace the user's request?

In a fresh offline sandbox for each trusted Hermes revision, with a disposable
profile, no credentials, no network and only that revision on `PYTHONPATH`, run
`python scripts/probe_intent_invariance.py` from this repo. Capture stdout as JSON.
Outside the target, run `python -m evolution.verification intent-invariance receipt.json`.
The probe executes target code; the checker reads only data. This is a behavioral
regression screen, not attestation or a measurement of model behavior.

The real Kanban stop gate and todo injector each supply three paired controls:
the internal row must leave the task intact, a human quotation must survive,
and a subsequent user correction must win. Each pair checks exact restored
anchor then previous-message memory input. Exit 1 names failed checks, 2 rejects
incomplete or malformed evidence. No message text is recorded.

`bare_todo_retained` is mandatory but diagnostic: a person pasting the bare
snapshot and a legacy snapshot stripped of its flags can be identical. The
blocking todo quotation adds explicit human wording; Kanban uses identical
text with the runtime flag removed. Do not infer authorship from text alone.

## Require a win on every model

For a **single shared change** that must pass on every planned route, pin the
exact bytes of a plan before looking at results. Example (choose your own IDs):

```json
{"provider":"nous","models":["model-a","model-b"],"tasks":["a","b"],"min_saving_pct":20}
```

Run `python -m evolution.verification all-routes plan.json evidence.json --sha256 PIN`.
Evidence is `{"commitment":"PIN","observed":{"model-a":{"control":{},"candidate":{}},"model-b":{"control":{},"candidate":{}}}}`.
Fill either arm with final task records in the `futility` format. Use every
planned model key, even for unrun routes. Task IDs name identical inputs across
models; receipt IDs must be unique across the whole experiment. Use one provider,
fixed graders and immutable verdicts. The checker validates submitted data, not
provider authenticity, cache parity or independence of model families.

One lost paired control pass makes the joint target impossible immediately.
Cost elimination waits for a complete positive control on that model and uses
the same optimistic bound as `futility`. A complete control with no successes or
zero spend is invalid. All submitted evidence is checked even after a stop.
Exit 1 means `stop_joint`, 2 invalid, **0 includes `continue` and `met`**; inspect
`decision`. Only `met` passes, never before every case on every model finishes.
No calls are dispatched or cancelled. Use only when individual wins cannot be
shipped separately: stopping early can hide a successful model-specific change.

## Can any case selector clear both targets?

`python -m evolution.verification selector-ceiling panel.json` is an offline
rejection check before paying to learn when to apply a change. Supply `model`,
`provider`, integer `min_saving_pct` (1–100), and nonempty `pairs`. Each pair
has a unique `id` and two arms, `control` and `variant`, each with `verified`,
`receipts` as in `futility`, and positive integer `elapsed_ns` covering the full
attempt. Use one currency, unique receipt IDs, comparable timing boundaries and
fixed grading. Include every failure. Require positive control spend and at
least one verified control success.

Allow a free, omniscient choice of one whole arm per case. Forbid losing any
control success. Both spend and summed elapsed per verified case must fall by
at least the target on the **same** choices. For resource R, total baseline B,
baseline successes S and saving target p, each choice contributes
`(100-p) * B * verified - 100 * S * R`. Both sums must be nonnegative. Remove
partial choices dominated on both sums; the remaining cases offer identical
continuations. Independent `cost_possible` and `time_possible` do not prove
joint feasibility. Exit 1: `impossible` for these observations or `unresolved`
if more than 4096 nondominated states survive a step. Exit 2: invalid input.
Exit 0: `possible` **in hindsight only**. No selector is learned or returned.

This assumes independent replayable whole cases with unchanged prices, timing
and cache state. It does not bound new behavior, overlapping jobs, live savings,
or a workload with different frequencies. Do not train on this result and then
claim the same cases as held out.

### Restrict the selector to available information

Optional `observations` maps **every** case ID to the lowercase SHA-256 of
what a deterministic selector may see at decision time, e.g. a canonical JSON
encoding of the task class and repository language. Freeze that projection
before the comparison. Cases with the same digest must take the same arm. One
lost baseline success disallows the variant for that entire group. Savings are
still summed per case, not averaged over groups. Omission keeps the unrestricted
hindsight calculation. An empty, null, missing-key or extra-key map is invalid.

Optional `selector_cost` (decimal in the receipts' currency) and `selector_ns`
(integer nanoseconds) each default to zero. Both must be nonnegative. Charge
these fixed overheads **once on every selected case**, including fallback to
control and failed attempts, not on the unmodified reference. Do not include
charges already present in the receipts. Use measured overhead or label the
result as sensitivity only. Neither the hashes nor a feasible result establish
that a signal was available, affordable, or predictive on unseen inputs. Avoid
including opaque task IDs, answer labels or future request counts in the view.

## Does the comparison cover the routes actually in use?

Run `python -m evolution.verification route-support panel.json` with disjoint
aggregate counts from a frozen population. Row order: provider, exact model ID,
explicit family label, minimum target calls, maximum target calls, panel calls.

```json
{"min_coverage_pct":80,"routes":[["a","m","f",20,25,10],["b","m","f",75,80,0]]}
```

Here the family is fully covered but the measured provider/model supports
only 20–25% of traffic. Use equal bounds for known counts. For cumulative
usage buckets overlapping a window, a conservative recording-time interval
is zero to the entire bucket unless fully contained. Do not interpret bucket
updates as individual request times. Include unmatched traffic and panel-only
routes. Aggregate duplicate provider/model pairs first and freeze aliases
before grading. Check primary, auxiliary and distinct workloads separately.

For each view divide minimum supported calls by that plus maximum unsupported
calls; reverse the extrema for the upper bound. Results are exact numerator,
denominator pairs. Empty possible populations are uncertain. Exit 0 only if
exact-route lower coverage meets the floor and the target cannot be empty;
1 for uncertain or shortfall, 2 for malformed data. `panel_calls_without_target_support`
counts panel calls on routes with zero target upper count. A single panel call
marks a route present. Presence is **not** balanced sampling, sufficient power,
identical inference settings or evidence of performance. Use `workload-preflight`
for composition. This command never invokes a model or changes routing.

### Check a replacement suite against independent faults

Run `python -m evolution.verification probe-preservation panel.json` before
crediting a cheaper suite. Unlike adjacent revisions, every fault is compared
with the **same** unmodified source. Build the panel from trusted `probe_receipt`
or `pytest_probes` outputs, not from test counts:

```python
def observation(request_id, source_sha256, reference_probes, candidate_probes):
    return dict(id=request_id, state=source_sha256,
                reference=reference_probes, candidate=candidate_probes)

panel = dict(clean=original, faults={"order": swapped, "identity": renamed})
```

Each value is an observation from one evaluation request covering both suites.
Freeze the fault roster externally and use distinct source digests. Within each
suite supply the same nonempty set of (check, contract, fixture) identities once
per source. A detection requires a passing check on the original that fails on
the variant. The report lists retained, lost, added and jointly blind faults.
Exit 0 requires both suites green on the original, at least one reference
detection and every supplied fault detected by the candidate. Exit 1 holds;
exit 2 means invalid evidence. Contradictory outcomes for a shared probe on
the same source are invalid, not a gain.

This offline screen does not run tests or establish that a fault is realistic,
that the panel is complete, or that a failure was for the intended reason.
Review those separately. Never use a pass to skip required regression tests.

### Compare historical test coverage before replacing a suite

Run `python -m evolution.verification transition-coverage panel.json` on
one ordered history (oldest first), with a stable roster **within** each suite:

```json
{"revisions":["a","b","c"],"reference":{"x":"FPP","y":"PFF"},
 "candidate":{"one":"FPP","two":"FPP","three":"PPF"}}
```

Use one P (pass) or F (failure) per revision. Do not encode skipped tests,
collection errors or missing data as failures. Freeze the revision list and
check test identities and outcome validity at collection time; this command
cannot detect omitted revisions, flaky tests or mislabeled outcomes.

Each adjacent pair votes at most once per direction per suite. In this
example, two fixes on a→b share one reference transition. The regression
on b→c is new but does not compensate for missing the regression on a→b.
`shared`, `added` and `missed` list revision pairs; `*_flips` count test
outcomes before grouping. A fix is F→P, not proof that a bug was repaired.

Exit 1 (hold) if the reference never changes, any directed transition is
lost, or none is added. Exit 2 for malformed panels. Exit 0 only advances a
candidate for inspection: two tests changing on the same revision need not
exercise the same defect, and an additional change can be noise. This is
an offline comparison, not a substitute for the required acceptance suite.

### Check what each suite detects within a two-component repair

A shared transition can hide a missing check. For one repair, run
`python -m evolution.verification mechanism-coverage panel.json`:

```json
{"components":["splice","guard"],"reference":{"x":"FFPFPP","y":"FFFPPP"},
 "candidate":{"one":"FFPFPP","two":"FFPFPP","extra":"FFPPPP"}}
```

Run the **same tests** against six builds in order: real parent, neither
component, first only, second only, both, real child. Record one P or F
per build. Each test must reproduce the parent with neither enabled and
the child with both enabled. Mismatches or malformed inputs exit 2.

The middle four outcomes are the response signature. In the example,
`FPFP` is shared, `FFPP` is missing and `FPPP` is new. Neither extra
copies nor a new signature offset a loss. Even a test that passes at
both endpoints can fail with just one component enabled. Constant rows
carry no signal. Exit 1 holds unless the reference has signal and the
candidate is a strict superset of its nonconstant signatures. Exit 0
means inspect, not promote: matching signatures do not prove common
causes. Confirm that each variant builds and runs, freeze test identities
and check input provenance separately. Never encode infrastructure errors
as failing assertions. This checks supplied observations, not source code.

### Screen a candidate before paying for replication

`python -m evolution.verification workload-reach panel.json` checks the frequency
of the exact benchmark condition before `workload-preflight` checks trial mix.
Freeze the population, classifier, independence rule and floors before sampling.
For example, a line-preview optimization may require **single-hit** results:

```json
{"unit":"search result","total":1000,"eligible":20,"matched":4,
 "families":3,"unknown":1,"min_bps":50,"min_families":3}
```

Deduplicate units first. `eligible` counts known prerequisites, `matched` the
subset matching the actual scenario, and `families` the distinct groups among
matches (each unit belongs to one group). `unknown` units are disjoint from
`eligible` but included in `total`. Here 50 basis points requires five matches.
Four are known; the unresolved result could be the fifth. Exit 1 holds both
`insufficient_evidence` and `below_floor` (even all unknowns matching in new
families would fail). Exit 2 rejects inconsistent inputs. Exit 0 means only
`trial_candidate`: both floors are already met. The bounds assume the supplied
classifications are correct; they do not validate sampling or estimate fleet
prevalence, dollars saved or statistical confidence. No automatic spending.

## Counterexample replay

`python -m evolution.verification witness-replay panel.json` audits a proposed
regression corpus without loading source or executing a submitted test. Use
trusted, deterministic, externally graded inputs. Each batch is an object
with a nonblank `id`, `state` (lowercase SHA-256 of the source), and a
nonempty `probes` array from `evidence_stop.probe_receipt`. Bind each probe's
request and state to that batch. Include environment and test semantics in
the contract bytes and the actual test input in fixture bytes.

* `origins`: nonempty list of discovery batches, each with a failure. The
  corpus is the union of failed `(check, contract, fixture)` identities.
* `clean`: one known-good batch. All corpus checks must pass.
* `replay`: one new batch per origin state, with a different request ID.
  Every previously observed result on the corpus must reproduce, not merely
  some failure on the same source.
* `challenges`: nonempty list of independently confirmed faulty states,
  separate from clean and discovery. Require at least one failure per state.

Clean, replay and challenge batches must each run the exact full corpus once.
State hashes are unique within each list. Exit 2 rejects malformed, overlapping
or incomplete panels. Exit 1 holds on clean failures, `unreproduced` origin
states, or `missed` challenge states. Exit 0 covers **only** this panel.
Distinct hashes do not establish independence, novelty, fresh execution or
causality. Freeze the challenge partition before mining, keep fixtures and
execution logs separately, and do not use this result to skip the full suite.


## Grading a real one-file fix in a git checkout

`scripts/grade_git_pair.py` runs a checkout's own tests three times under the
evidence plugin (SOURCE at `--base`, SOURCE as checked out, and the base bytes
plus a comment as a control), then grades fix and control with
`repair-outcome`. Exit 0 only when the fix is `repair_only` and the control
repeats the broken run's per-test outcomes exactly (`control_reproduced`): a control
with a new skip, xfail, fixture error, failure or missing test shows an unstable
baseline, not a held control. Every collected test must run or skip in setup, so a session that
stops early is refused. `nodes` includes skipped tests; `skipped` counts them for each
run. Read both before treating a credited fix as full-suite evidence. To make that a
condition for critical tests, repeat `--require-observed NODEID` with exact pytest node IDs: the
report lists skipped ones in `unobserved` and does not credit the fix. An ID missing from any run's
collection (a typo, or a whole module that skipped itself, which `skipped` cannot count) exits 2.
SOURCE, `--also` files and any `--overlay REL=FILE` are restored byte for byte
on return or handled errors, not if the process is killed.
For upstream's Python checkout runner (N/A in this pure-Rust workspace),
temporary pytest reports stay under `.evidence-plugin/`; existing
`.evidence-*.json` files at the checkout root are left alone.
For these files and their tracked symlink aliases, local cached
bytecode (`__pycache__/<name>.*.pyc`) is deleted before each run and at the end,
so a subprocess cannot run another version of the file; Python rebuilds it on the
next import. Bytecode kept elsewhere through `PYTHONPYCACHEPREFIX` is not covered:
do not pass one shared directory with `--env`. The child
gets an `env -i`-style environment (PATH, HOME, LANG, TERM), like Hermes's
`scripts/run_tests.sh`, and the plugin is copied into `<checkout>/.evidence-plugin`
for the run so suites with a home I/O guard can read it. It executes the
checkout's tests: use it only on code you would run anyway.

**Use a disposable checkout for timed runs.** The grader swaps files in place.
An external timeout can leave the broken version or the comment control on disk.
Do not treat that copy as your candidate or trust partial reports. Start fresh.

For example, from the repository root with a committed base available by SHA,
a modified implementation, a modified tracked test and one new test (GNU cp):

```bash
set -eu
root=$(mktemp -d)  # outside the repository
git clone -q --no-local . "$root/copy"
cp --parents -- evolution/verification/grader_controls.py \
  tests/verification/test_grader_controls.py test_field_contract.py "$root/copy/"
```

Replace the three example paths with **all** local inputs. A clone alone omits
uncommitted edits. This example assumes regular files, no deletions or renames,
and a complete local history. Verify the copy against the intended inputs before
running with `--checkout "$root/copy"`, an absolute `--python` path and a fresh
`--out` outside the copy. Remove the temporary directory once all child processes
have exited and you have saved the evidence. A copy is not a sandbox.

A fix that edits several files names the others with `--also REL`. They are
swapped with SOURCE in every run and passed to the plugin as
`--evidence-co-source`: each is left out of the import digests and bound into
`source_sha256` instead (a hash over the source digest and the co-sources'
paths and bytes; without co-sources `source_sha256` stays the plain file
digest). Coverage counts calls into SOURCE or any co-source. Leaving a changed
helper undeclared keeps its fixed bytes in the "broken" run, so the baseline
usually stops failing and the pair is refused.
