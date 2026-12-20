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
| `python -m evolution.routing {catalog,check,eval,compare,benchmark}` | not available — the routing crate has no CLI module and is not linked into the binary; the smoke and order surface-roster paths exist only as library code |
| `python -m evolution.targets.cli` | not available — `targets::cli::run` exists as library code and nothing in the binary calls it; its live backend trait is implemented only by a test mock |
| `python -m evolution.continuation {freeze,verify,run,report}` | `evolve continuation` — verifies and summarizes the embedded manifest only; the four subcommands are library code |
| `python -m evolution.monitor.library {pick,skills,runs,show}` | `evolve report --run-dir` inspects one run directory (the function behind `show`); `skills` and `runs` are library functions with no command, and `pick` is not ported |
| `python -m evolution.core.dataset_builder {audit,compare-sampling}` | not available — the audit and sampling-comparison routines are library functions |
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
`--json` flag that selects machine-readable output.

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
