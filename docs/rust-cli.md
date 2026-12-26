# Rust command line

The `evolve` binary is the command surface of the Rust port. This page maps every
upstream Python entry point to its `evolve` replacement and records the supported
skill flags and execution safety rules. Rows were checked against
`crates/hermes-evolve-cli/src/args.rs`, the `evolve` argument parser.

## Entry points

| Upstream entry point | `evolve` command |
| --- | --- |
| `python -m evolution.skills.evolve_skill` | `evolve skill` - offline preflight with `--dry-run`, or live OpenAI-compatible HTTP evolution with an explicit endpoint and model IDs; test subprocesses are always refused |
| `python -m evolution.skills.holdout_replay` | `evolve holdout-replay RUN_DIR [--json]` - offline replay of opt-in `holdout_evidence.jsonl`; exits 0 on an exact verdict, 1 when evidence is missing, incomplete or tampered, and 3 when intact evidence recomputes a different verdict |
| `python -m evolution.skills.lesson_probes` | `evolve lesson-probes --baseline A/SKILL.md --candidate B.md [--probes F] [--report R.json] [--responder extractive]` - offline extractive probes; prints each `unguarded:` passage before the `PASS`/`FAIL` summary and exits 2 on failure |
| `./evolve.sh <skill> [N]` | forwards to `evolve skill`; supply the required live configuration or use `--dry-run` for offline preflight |
| `python -m evolution.routing {catalog,check,eval,compare,benchmark}` | `evolve routing {catalog,evaluate,order,shortlist,benchmark}` - catalog inspection, lexical evaluation, order planning or replay, shortlist reachability, and the offline benchmark |
| `python -m evolution.targets.cli` | `evolve targets [args...]` - offline or guarded live HTTP target execution, preserving the JSON report and exit status |
| `python -m evolution.continuation {freeze,verify,run,report}` | `evolve continuation [args...]` - no arguments verifies and summarizes the embedded manifest; arguments are forwarded to the continuation CLI |
| `python -m evolution.monitor.library {pick,skills,runs,show}` | `evolve monitor {inventory,duplicates,inspect,snapshot,diff-snapshots,portable}` - bounded library inventory, duplicate findings, one-run inspection, snapshots, diffs, and portable summaries; whole-output run listing and interactive picking remain library calls, and `evolve report --run-dir` remains a one-run summary |
| `python -m evolution.core.dataset_builder {audit,compare-sampling}` | `evolve dataset {audit,split}` - bounded JSONL audit and deterministic group-aware train/val/holdout writing |
| `python -m evolution.core.pair_gate request.json [rows.json]` | `evolve pair-gate request.json [rows.json]` - freeze a commitment or score a scheduled prefix, optionally declaring earlier runs with repeatable `--prior` |
| `python -m evolution.verification <subcommand>` | `evolve verify <subcommand> [args...]` - 68 subcommands in one command surface (all 58 subcommands from python -m evolution.verification plus 10 standalone verification module entry points: attempt-ledger, rival-confirmation, shared-confirmation, campaign-usage, label-sensitivity, group-regressions, grader-controls, power-ceiling, learned-selection, and compaction-cost) |

`evolve verify queue-outcome` replays matched proposal queues under a shared
check budget and a pinned plan. Optional exact order sensitivity is documented in
[queue outcomes and arrival orders](queue-outcome.md). Every valid report exits
`1`; malformed or changed evidence exits `2`.

`evolve verify interaction-plan` and `evolve verify replace-plan` write a
`plan_only` build plan for edits declared by footprint or derived from
single-line search-replace anchors; they never apply edits, run tests, or grant
promotion, exiting `0` once a plan is written and `2` on malformed or undeclared
input. See [verification gates](gates.md#which-edits-must-be-tested-together).

## `evolve pair-gate`

Freezing reads a request and prints the commitment-pinned plan. Scoring reads the
frozen plan and its evidence rows, requires `--commitment`, and exits `0` on a
pass, `3` for `continue` or `inconclusive`, and a non-zero error code for invalid
input.

`--prior PATH` may be repeated to declare earlier runs. One path may hold a
`plan` object and its `rows` (or `evidence`) array, a `[plan, rows]` array, or a
JSONL stream whose first line is the plan and whose remaining lines are rows.
Two adjacent paths may instead hold the plan and evidence documents separately.
Every declared path is read through the bounded, symlink-refusing document
reader; a missing, unreadable, non-regular, oversized, blank, or malformed file
fails the command. A candidate case or cluster already opened by a declared run
is refused. Omitting `--prior` keeps legacy plans and digests and performs no
reuse check. See [paired performance confirmation](pair-gate.md).

## `evolve skill` flags

### Upstream names and aliases

Both names in each row parse into the same Rust field; existing callers keep their
current spelling.

| Upstream flag | Existing flag |
| --- | --- |
| `--iterations N` | `--max-iterations N` |
| `--eval-source synthetic\|golden\|sessiondb` | `--dataset-mode synthetic\|golden\|sessiondb` |
| `--dataset-path PATH` | `--dataset PATH` |
| `--hermes-repo PATH` | `--hermes-path PATH` |
| `--allow-session-data` | `--consent-sessions` |

For GEPA, either iterations spelling caps logical slots at `N × (train + val)`;
task retries, repeated feedback scoring, reflection and holdout evaluation do not use
that allowance. MIPRO ignores the flag and selects its automatic budget instead. See
[evaluation allowances and counters](skills.md#what---iterations-limits).

`--cap-task-starts` is GEPA-only and fails closed with any other optimizer. It counts
physical search starts in `gepa_budget.task_starts` and reports refusals in
`task_starts_refused`; uncapped reports omit both fields. Holdout evaluation is not
charged as a task start. A refused, repeated, unarmed, or otherwise mismatched start
count ends the run as `evaluation_failed` at `optimization` without a holdout verdict.

`--run-tests` is a recognized upstream boolean flag, but it fails closed with an
explicit error because the pure-Rust CLI never spawns subprocesses. `--test-cmd`
is also recognized and refused for the same reason, including during `--dry-run`.

### Model, endpoint, and budget controls

The full upstream control surface is available and mapped into `PipelineOptions`:

- `--optimizer gepa|mipro`, `--judge-model MODEL`, `--dataset-model MODEL`, and
  the existing `--optimizer-model`, `--eval-model`, and role identity pins.
- `--api-base URL`, `--api-key-env ENV_NAME` or `--api-key-file PATH`,
  `--reflection-api-base URL`, `--reflection-api-key-env ENV_NAME` or
  `--reflection-api-key-file PATH`, and `--allow-remote-endpoint`.
- `--request-timeout SECS` (finite, greater than zero, at most 300; default 120),
  `--lm-retries N` (default 2, bounded by the shared retry limit),
  `--max-lm-calls N` (at least one), and `--max-wall-seconds SECS` (positive and
  finite). Call and wall-clock budgets are shared by task, judge, reflection,
  dataset, and relevance clients.
- `--score-saved-task` and `--claude-projects` for consented session import;
  the latter is hyphenated as `--claude-projects` on both command lines.

`--skill`, `--metric`, `--no-response-cache`, the five `--served-*-model` flags,
`--trial-id`, `--output-dir`, `--apply`, `--dry-run`, and `--no-lesson-probes`
keep their upstream names and meanings. `--seed`, `--significance-alpha`, and the
global `--json` flag are port additions. The global flag is accepted before or
after a subcommand and stripped before forwarding to delegated surfaces.

Repeatable `--protect-category CATEGORY`, `--protect-pass-threshold SCORE`, and
`--protect-min-units N` configure the optional protected-row veto. All three must
be supplied together; names must be nonblank and unique after trimming, the score
must be finite and in `(0, 1]`, and the minimum must be positive. A significant
edit that breaks a protected baseline-passing row records `protected_veto` and
cannot be applied. See [protected behavior](skills.md#protect-behavior-that-already-works).

### Live HTTP and file safety

`--dry-run` performs preflight without loading a dataset, constructing an HTTP
client, or making a network request. A live run requires `--eval-model`,
`--optimizer-model`, and `--api-base`. It injects HTTP-backed task prediction,
golden/synthetic/session dataset loading, optional model judging, and bounded
reflective optimization. `gepa` and `mipro` both use the Rust whole-instruction
search implementation rather than spawning an external optimizer.

Local endpoints are the default. Loopback and private LAN endpoints -
`localhost` names, loopback, RFC1918, and IPv6 unique-local addresses - count
as local and accept plain HTTP. Link-local, cloud-metadata, and other
special-purpose ranges are refused unconditionally, with or without remote
permission. Public remote endpoints require explicit
`--allow-remote-endpoint`, HTTPS, and DNS answers that resolve to public
addresses, so mixed local-HTTP plus remote-HTTPS endpoint pairs work while
remote `http://` is always refused. Transport disables proxies and redirects,
filters every DNS answer, enforces the strict IPv6 allowlist, and applies the
configured timeout and retry bounds. An environment key flag names a variable;
it never accepts a secret value: credential-shaped values are rejected before
any lookup without echoing them, and ambient host, cloud, and CI variables -
including CI job tokens - are blocked. The corresponding file flag reads a
bounded, non-symlink regular file with owner-only `0400` or `0600` permissions;
environment and file sources conflict on the same endpoint. Credential values
are not emitted in standard output, standard error, JSON, metrics, run
artifacts, or debug representations.

Skill, dataset, and output paths refuse symbolic-link components, and a leading
`~` is expanded against the home directory before the check, so
`--output-dir ~/symlink` fails before any dataset or model request. Golden
split files receive the same checks, synthetic datasets and run artifacts use
the pipeline's checked atomic writer, and session output paths are validated
before any relevance call. Synthetic dataset JSONL rows are written with
Python-compatible `json.dumps` spacing and ASCII escaping. Session import
additionally requires explicit consent through `--allow-session-data` or
`--consent-sessions`.

## Target suites

`evolve targets [ARGS...]` preserves the target JSON report and its status: `0`
for a deployable improvement, `1` for no improvement, and `2` for invalid input
or usage. Suite, source, and output paths refuse symbolic-link components; a
`--from-source` value without `:` is treated as a path for the same refusal.
Offline/lexical evaluation never constructs an HTTP backend or performs network
I/O, even when endpoint flags are present. Output documents are written through
an exclusive temporary file and rename inside the verified parent directory.

`--mode live` uses the same guarded `HttpLlmClient` transport as live skill runs.
It requires `--task-model`, `--reflection-model`, and `--api-base`, and supports
`--api-key-env` or `--api-key-file`, `--reflection-api-base`,
`--reflection-api-key-env` or `--reflection-api-key-file`,
`--allow-remote-endpoint`, `--request-timeout`, `--lm-retries`, `--max-lm-calls`,
and `--max-wall-seconds`. Both target model roles share call and wall-clock
budgets. Existing `--direct`, token-limit, split, significance, and served-model
identity options continue to apply.

## Continuation commands

`evolve continuation` without arguments keeps the original behavior: it verifies
the embedded continuation manifest and prints its status, generator, instance
counts, families, and version as plain text or JSON. With arguments, the command
is delegated unchanged to the continuation command surface, for example
`evolve continuation verify`. Delegated status `2` is reported as a usage error.
Delegated inputs and outputs refuse symbolic-link components.
Note: while offline commands (`freeze`, `verify`, `report`, and no-arg manifest
status) make no network calls, `evolve continuation run --provider ollama`
connects over loopback-only HTTP (`http://127.0.0.1:11434`, no proxies or
redirects; that transport refuses remote routes). `evolve continuation run
--provider nous` requires explicit `--allow-remote-endpoint`. The built-in
transport does not implement HTTPS, so this route additionally requires an HTTPS
transport supplied by an embedding caller and otherwise fails closed before any
request.

## Routing commands

Every routing command reads bounded local files and never performs a network
call:

| Command | Inputs | Result |
| --- | --- | --- |
| `evolve routing catalog` | `--skills DIR` | Skill names, digest, and listing token cost |
| `evolve routing evaluate` | `--skills DIR --dataset PATH [--predictions PATH] [--split NAME]` | Metrics for the default lexical selector, or provenance-checked scoring of recorded external predictions |
| `evolve routing order` | `--skills DIR --dataset PATH [--trace PATH] [--require-prompt]` | Collection-plan size, or a replayed order report |
| `evolve routing shortlist` | `--skills DIR --dataset PATH [--k N]` | Body-fill reachability audit |
| `evolve routing benchmark` | `--skills DIR --dataset PATH [--broaden SKILL]` | Offline ablations, negative controls, and integrity status |

## Monitor commands

`evolve monitor` exposes bounded, read-only library operations:

| Command | Inputs | Result |
| --- | --- | --- |
| `monitor inventory` | `--root DIR` (repeatable), optional `--datasets DIR`, `--visible-only` | Inventory of skills, issues, skipped paths, and dataset readiness |
| `monitor duplicates` | Same roots, optional `--threshold RATIO` | Exact-body, same-name, and near-duplicate findings |
| `monitor inspect` | `--run-dir PATH` | One run summary, with optional `--live` comparison |
| `monitor snapshot` | Roots plus `--out PATH` | Atomic snapshot written outside every skill root |
| `monitor diff-snapshots` | `--current PATH --previous PATH` | Added, removed, changed, moved, and readiness-loss entries |
| `monitor portable` | Roots plus `--out PATH`, `--format html\|markdown\|json`, `--title TEXT` | Portable library summary |

All monitor inputs refuse symbolic-link components. Snapshot writes are refused
inside a skill root, and portable output writes refuse a symlinked target.

## Dataset commands

`evolve dataset audit INPUT [--seed N] [--previous DIR]` accepts a pre-split
directory or one JSONL file. Single files are linked and deterministically split
before the audit. The report covers split counts, repeated tasks, leakage
findings, linked groups, and diversity. A blocking finding exits `1`; malformed
or oversized input exits `1`; invalid flags exit `2`.

With `--previous DIR`, the ordinary audit also compares the current holdout with
the saved `train.jsonl` and `val.jsonl` in `DIR`. Both files must exist, at least
one must be nonempty, and the current holdout must be nonempty. Normalized task,
case-ID, and stable-group matches add location-only `previous_exposure` findings
and make the audit fail. Generated positional groups such as `linked:3:` are
ignored; previous holdout rows are never used and matched values are not printed.

`evolve dataset split INPUT --out DIR [--seed N] [--train-ratio RATIO]
[--val-ratio RATIO]` reads one bounded JSONL file, links related cases, writes
`train.jsonl`, `val.jsonl`, and `holdout.jsonl`, and validates the result before
writing. Input and output paths refuse symbolic links. Previous development
directories receive the same input checks.

## Code-evolution commands

Code-evolution commands are not exposed yet: no `evolve` subcommand reaches the
code-evolution library. Once wired, the command that reaches proof verification
will require the `cpython-reference` feature, because the equivalence pipeline
compares translated functions against a reference interpreter. The feature is
off by default; with it disabled, the bridge returns an error before starting a
process.

## Exit codes

Every command exits with one of six codes: 0 success (pipeline `improved` or
`dry_run`), 1 domain error, invalid input or failed gate, 2 command-line usage or
argument parsing failure, 3 no deployable or significant improvement, 4 evaluation
skipped for too few examples, and 5 exhausted model call or wall-clock budget.
`crates/hermes-evolve-cli/src/lib.rs` defines them.
