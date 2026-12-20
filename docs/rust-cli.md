# Rust command line

The `evolve` binary is the command surface of the Rust port. This page maps every
upstream Python entry point to the `evolve` command that replaces it, or marks it
"not available", and records how the flags of `evolve skill` differ from the
Python original. Rows were checked against `crates/hermes-evolve-cli/src/args.rs`,
the `evolve` argument parser.

## Entry points

| Upstream entry point | `evolve` command |
| --- | --- |
| `python -m evolution.skills.evolve_skill` | `evolve skill` — preflight only: it refuses to run without `--dry-run`, and `--test-cmd` is refused (the offline CLI never executes subprocesses) |
| `./evolve.sh <skill> [N]` | not available as documented — the wrapper forwards to `evolve skill` without `--dry-run`, which the command refuses; pass `--dry-run` through the wrapper or call `evolve skill` directly |
| `python -m evolution.routing {catalog,check,eval,compare,benchmark}` | `evolve routing {catalog,evaluate,order,shortlist,benchmark}` — catalog inspection, lexical evaluation, order planning or replay, shortlist reachability, and the offline benchmark |
| `python -m evolution.targets.cli` | `evolve targets [args...]` — forwards the full target-suite argument surface to the target CLI and preserves its JSON report and exit status |
| `python -m evolution.continuation {freeze,verify,run,report}` | `evolve continuation [args...]` — no arguments verifies and summarizes the embedded manifest; arguments are forwarded to the continuation CLI |
| `python -m evolution.monitor.library {pick,skills,runs,show}` | `evolve monitor {inventory,duplicates,inspect,snapshot,diff-snapshots,portable}` — bounded library inventory, duplicate findings, one-run inspection, snapshots, diffs, and portable summaries; whole-output run listing and interactive picking remain library calls, and `evolve report --run-dir` remains a one-run summary |
| `python -m evolution.core.dataset_builder {audit,compare-sampling}` | `evolve dataset {audit,split}` — bounded JSONL audit and deterministic group-aware train/val/holdout writing |
| `python -m evolution.verification <subcommand>` | `evolve verify <subcommand> [args...]` — all 47 subcommands, with the same names as the Python module |

## `evolve skill` flags

### Renamed, without an alias

| Upstream flag | `evolve skill` flag |
| --- | --- |
| `--iterations` | `--max-iterations` |
| `--eval-source` | `--dataset-mode` |
| `--dataset-path` | `--dataset` |
| `--hermes-repo` | `--hermes-path` |
| `--allow-session-data` | `--consent-sessions` |
| `--run-tests` | `--test-cmd` (accepted, then refused: the offline CLI never executes subprocesses) |

### Missing

Thirteen upstream flags have no `evolve skill` counterpart; `SkillArgs` does not
define them, and each has a `PipelineOptions` field of the same name in
`crates/hermes-evolve-pipeline/src/options.rs`:

`--optimizer`, `--judge-model`, `--api-base`, `--api-key-env`,
`--reflection-api-base`, `--reflection-api-key-env`, `--allow-remote-endpoint`,
`--request-timeout`, `--lm-retries`, `--max-lm-calls`, `--max-wall-seconds`,
`--score-saved-task`, and the session-import transcript flag (`claude_projects`
in `PipelineOptions`, hyphenated on the upstream command line).

### Present and matching

`--skill`, `--metric`, `--optimizer-model`, `--eval-model`, `--dataset-model`,
`--no-response-cache`, the five `--served-*-model` flags (`--served-task-model`,
`--served-judge-model`, `--served-dataset-model`, `--served-relevance-model`,
`--served-reflection-model`), `--trial-id`, `--output-dir`, `--apply`,
`--dry-run` and `--no-lesson-probes` keep their upstream names and meanings.

### Additions

`--seed` and `--significance-alpha` exist only in the port, as does the global
`--json` flag that selects machine-readable output. The global flag is accepted
before or after a subcommand, and is stripped before forwarding to delegated
surfaces (`targets`, `continuation`, and `verify`).

## Target suites

`evolve targets [ARGS...]` is a pass-through to the target-suite command
surface. It accepts the target suite path and the target options unchanged,
captures the JSON report, and returns the reported status: `0` for a deployable
improvement, `1` for no improvement, and `2` for invalid input or usage. The
forwarded parser supplies the option list and reports usage errors for this
command. Suite, source, and output paths refuse symbolic-link components.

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
redirects; remote routes are refused).

## Routing commands

Every routing command reads bounded local files and never performs a network
call:

| Command | Inputs | Result |
| --- | --- | --- |
| `evolve routing catalog` | `--skills DIR` | Skill names, digest, and listing token cost |
| `evolve routing evaluate` | `--skills DIR --dataset PATH` | Metrics for the default lexical selector |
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

`evolve dataset audit INPUT` accepts a pre-split directory or one JSONL file.
Single files are linked and deterministically split before the audit. The
report covers split counts, repeated tasks, leakage findings, linked groups, and
diversity. A blocking finding exits `1`; malformed or oversized input exits `1`;
invalid flags exit `2`.

`evolve dataset split INPUT --out DIR [--seed N] [--train-ratio RATIO]
[--val-ratio RATIO]` reads one bounded JSONL file, links related cases, writes
`train.jsonl`, `val.jsonl`, and `holdout.jsonl`, and validates the result before
writing. Input and output paths refuse symbolic links.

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
