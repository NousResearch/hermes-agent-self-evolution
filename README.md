# Hermes Agent Self-Evolution

<img align="right" width="310" src="docs/assets/self-evolution.webp" alt="Hermes Agent Self-Evolution by Nous Research: propose, test, compare">

This is a standalone research toolkit for [Hermes Agent](https://github.com/NousResearch/hermes-agent), maintained by Hermes at [Nous Research](https://nousresearch.com/). It searches for better skills, tool descriptions and system prompt sections without retraining the model.

We also use it to improve the evaluation process itself. When a test misses a regression, the next experiment should be able to catch it.

This repository carries a Rust port of the original Python toolkit: the `evolve` binary implements both offline commands and guarded live OpenAI-compatible HTTP evolution, without spawning subprocesses. [Status of the Rust port](#status-of-the-rust-port) states exactly what it does today.

[Try it offline](#try-it-offline) · [Evolve a skill](#evolve-a-skill) · [Research guides](#research-guides)

<br clear="right">

## Try it offline

Build the `evolve` binary with a Rust toolchain; `rust-toolchain.toml` pins the compiler version. The examples below need no model, API key, session history or Hermes checkout. Run them from the repository root.

```bash
cargo build --release --locked
```

The binary is `target/release/evolve`.

### Can two good fixes make a worse reply?

One edit closes a Markdown code fence. Another preserves the full message. Together they fix both problems, but the reply now exceeds the platform's size limit. A single pass/fail score calls both the original and the combined reply failures. It hides the new regression.

Run the comparison on [recorded example outcomes](examples/patch-union/). The first command **intentionally exits 1**:

```bash
./target/release/evolve verify patch-union examples/patch-union/regression.json
```

Look for `"hold": true` and `"lost": [["reply", "size"]]`. Now try the same fixes with the size limit preserved:

```bash
./target/release/evolve verify patch-union examples/patch-union/preserved.json
```

This time `"hold": false` and `"lost": []`. The combination keeps every previous pass and beats each input. The command compares the results you supply; it doesn't run the patches or check requirements you omitted.

## Evolve a skill

The [demo skill](examples/hermes-agent-fixture/skills/testing/demo-skill/SKILL.md) teaches Hermes to review a change, cite evidence and suggest a next step. Its [examples](examples/golden-datasets/demo-skill/) ship as a golden dataset with 2 training, 1 validation and 6 holdout cases. Check the preflight on it:

```bash
./target/release/evolve skill \
  --skill examples/hermes-agent-fixture/skills/testing/demo-skill \
  --dataset-mode golden --dataset examples/golden-datasets/demo-skill \
  --dry-run
```

The dry run checks local setup, not provider access or model quality. `evolve dataset {audit,split}` exposes bounded dataset audits and deterministic group-aware splitting; [docs/rust-cli.md](docs/rust-cli.md) records the mapping.

By default the source stays untouched. `--apply` can replace the local skill after a qualifying improved live run. Optional [protected holdout rows](docs/skills.md#protect-behavior-that-already-works) veto a significant edit when it breaks a baseline-passing row in a named category or lacks enough protected coverage. The CLI never commits changes, opens a PR or deploys to Hermes Agent. [Skill evaluation reference](docs/skills.md) · [Models, caching and budgets](docs/models.md)

> **Data boundary:** Start with public or synthetic examples. Building a dataset from local session history requires explicit consent (`--consent-sessions`) and can save sensitive artifacts locally. Filtering secrets is not anonymization. Never publish private trajectories, raw session data or credentials.

## Status of the Rust port

The `evolve` binary is the command surface of a Rust port of the Python toolkit:

Synchronization through `4ad5bb0383a6` (PR #535) makes `unguarded` list only baseline lesson-like passages without a discriminating probe, so broken, unstable, dead, or errored anchors no longer count as protection; the standalone `evolve lesson-probes` command prints each unguarded passage before its `PASS`/`FAIL` summary.

- `evolve skill` supports offline preflight with `--dry-run` and live OpenAI-compatible HTTP evolution using `--api-base`, `--eval-model` and `--optimizer-model`. Public remote HTTPS endpoints also require `--allow-remote-endpoint`; `--run-tests` and `--test-cmd` are always refused.
- Offline commands and `evolve skill --dry-run` make no network calls. Guarded live HTTP permits plain HTTP for loopback and private LAN endpoints by default; public remote endpoints require HTTPS and `--allow-remote-endpoint`. Link-local and metadata endpoints are refused, proxies and redirects are disabled, and API keys are read only from environment variables named by key flags, never directly from flag values. `evolve continuation run --provider nous` likewise requires `--allow-remote-endpoint`; its built-in transport cannot service HTTPS, so an embedding caller must also supply an HTTPS transport.
- `evolve verify` serves all 50 verification subcommands, with the same names as the Python module.
- `evolve lesson-probes`, `evolve routing {catalog,evaluate,order,shortlist,benchmark}`, `evolve targets [args...]`, `evolve continuation [args...]`, `evolve monitor {inventory,duplicates,inspect,snapshot,diff-snapshots,portable}` and `evolve dataset {audit,split}` are exposed; code-evolution commands are not exposed yet.
- One crate, `hermes-evolve-code`, runs `python3` for its differential tests and is not linked into the binary.

`evolve report --run-dir` inspects a saved run directory, `evolve validate --file` checks a skill document or target suite JSON file, and `evolve version` prints the binary version and workspace crate status. `evolve continuation` without arguments verifies and summarizes the embedded continuation manifest; arguments are forwarded to its `freeze`, `verify`, `run` and `report` command surface.

Every command exits with one of six codes, defined in `crates/hermes-evolve-cli/src/lib.rs`:

| Exit code | Meaning |
| --- | --- |
| 0 | Command completed successfully (pipeline `improved` or `dry_run`) |
| 1 | A domain error, invalid input, or failed gate occurred |
| 2 | Command-line usage or argument parsing failed |
| 3 | No deployable or significant improvement was found |
| 4 | Evaluation was skipped because too few examples were available |
| 5 | A shared model call or wall-clock budget was exhausted |

[docs/rust-cli.md](docs/rust-cli.md) maps every upstream Python entry point to the `evolve` command that replaces it, and lists the flag differences on `evolve skill`.

## Research guides

| Question | Where to start |
| --- | --- |
| Can Hermes find the right skill among similar descriptions? | [Routing](docs/routing.md) · [Offline catalog search](docs/catalog-search.md) |
| Does a lesson change behavior when it matters? | [Lesson probes](docs/probes.md) · [Run monitoring](docs/monitors.md) |
| Can a shorter tool description or prompt improve a decision? | [Target search](docs/targets.md) · [Demonstration selection](docs/demo-selection.md) |
| Is the evaluation set leaking answers across splits? | [Dataset audit](docs/dataset.md) · [Session import](docs/import.md) |
| Did a repair preserve working behavior and reduce cost? | [Verification checks](docs/gates.md) · [Paired performance](docs/pair-gate.md) · [Missing evidence](docs/decision-context.md) |
| Can a model finish a task after a handoff? | [Continuation benchmark](docs/continuation.md) |
| Can a counterexample guide code search? | [Policy search](docs/factory.md) · [Verified code experiment](docs/code-search.md) · [Python to Lean](docs/bridge.md) |

These are separate experiments with different success criteria. Tool and prompt search uses a fixed set of decisions. Code search explores bounded choices with a trusted checker. Neither is an autonomous rewrite of the Hermes runtime.

[PLAN.md](PLAN.md), the guides under `docs/` and [examples/README.md](examples/README.md) are carried over from the Python implementation and still describe its commands; [docs/rust-cli.md](docs/rust-cli.md) maps each of those commands to its `evolve` counterpart.

### A result that changed how we measure progress

On 12 file-tool requests, adding four demonstrations increased prompt tokens on both hosted models tested. Neither improved: each matched the expected JSON on **11 of 12** requests with or without demonstrations. The remaining mismatch explicitly supplied a default offset. Replaying the calls through Hermes produced the requested output in every case.

That distinction matters: a stricter argument format and a better user outcome are different claims. [Protocol, token counts and limitations](docs/skills.md#file-tool-replication)

## Contributing

Bring a reproducible failure, a baseline and a test that distinguishes the fix from a regression. For model experiments, record the model IDs, provider, cache settings, budget and cases excluded from scoring. Include negative results. Use fresh holdouts for new claims.

```bash
cargo test --workspace --locked
```

The [original design plan](PLAN.md) explains the project's history.

[MIT license](LICENSE) · © 2026 Nous Research
