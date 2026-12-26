# Mad Hermes Self-Evolution - Rust port of Hermes Agent Self-Evolution

> **Independent Rust port of
> [Hermes Agent Self-Evolution](https://github.com/NousResearch/hermes-agent-self-evolution)
> by Madronis.**
> Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Madronis` for the
> Rust rewrite, tests, container packaging, and tooling; preserved upstream MIT notice
> for mirrored guides, examples, and frozen benchmark fixtures in [`NOTICE`](NOTICE)
> and [`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md)), with upstream tracking in
> [`UPSTREAM.md`](UPSTREAM.md).

[![Tests](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/tests.yml)
[![Workflow security](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/zizmor.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/zizmor.yml)
[![Scorecard](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/scorecard.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/scorecard.yml)
[![CodeQL](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/madronis/mad-hermes-agent-self-evolution/actions/workflows/codeql.yml)

![Rust 1.100.1 / Edition 2024](https://img.shields.io/badge/Rust-1.100.1%20%2F%20Edition%202024-4C1D95?style=flat-square&logo=rust&logoColor=white)
![Unsafe Code: forbidden](https://img.shields.io/badge/Unsafe%20Code-forbidden-6D28D9?style=flat-square)
![21-Crate Acyclic Workspace](https://img.shields.io/badge/Workspace-21%20Acyclic%20Crates-6D28D9?style=flat-square)
![Tracked Python: 0 files](https://img.shields.io/badge/Tracked%20Python-0%20files-3B0764?style=flat-square)
[![License: MIT (Madronis)](https://img.shields.io/badge/License-MIT%20--%20Madronis-5B21B6?style=flat-square)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Support-Ko--fi-6D28D9?style=flat-square&logo=kofi&logoColor=white)](https://ko-fi.com/madronis)

`evolve` is a single Edition 2024 Rust binary that unifies skill evolution
(`GEPA`/`MIPRO`), tool-description and prompt target search, 68 offline verification
instruments, paired confirmation gates, continuation benchmarks, routing evaluation,
dataset audits, and skill library monitoring without retraining models or spawning
subprocesses. Every file operation enforces symlink refusal and hard byte caps, while
guarded live OpenAI-compatible HTTP calls cross explicit endpoint, DNS-pinning,
credential-isolation, and shared call/wall-clock budget boundaries.

## Quickstart

`evolve` requires Rust `1.100+` (Edition 2024; the repository pins `1.100.1` via
`rust-toolchain.toml`). Run the commands below from the repository root.

### Build and verify

```bash
cargo build --release --locked --bin evolve
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo audit
cargo deny check
./scripts/gen-stats.sh --check
./scripts/gen-architecture.sh --check
```

### Hardened distroless container

The two-stage `Containerfile` builds with digest-pinned `rust:1.100-slim` and copies the
verified ELF binary into digest-pinned `gcr.io/distroless/cc-debian12:nonroot`. The
runtime has non-root UID/GID `65532:65532` and zero `.py`, `python3`, or `pip` artifacts.

```bash
podman build --file Containerfile --tag evolve:latest .
# or with Docker:
docker build --file Containerfile --tag evolve:latest .
```

### Try it offline

Can two good fixes make a worse reply? One edit closes a Markdown code fence and another
preserves the full message. Together they fix both problems, but the combined reply
exceeds the platform size limit. A single pass/fail score hides that new regression.

Compare the [recorded example outcomes](examples/patch-union/). This command
**intentionally exits 1** with `"hold": true` and `"lost": [["reply", "size"]]`:

```bash
./target/release/evolve verify patch-union examples/patch-union/regression.json
```

Preserve the size constraint and the same fixes produce `"hold": false` and
`"lost": []`:

```bash
./target/release/evolve verify patch-union examples/patch-union/preserved.json
```

The command compares the outcomes supplied in each fixture; it does not run patches or
check requirements omitted from the evidence.

The [demo skill](examples/hermes-agent-fixture/skills/testing/demo-skill/SKILL.md) and
its [golden dataset](examples/golden-datasets/demo-skill/) support an offline preflight:

```bash
./target/release/evolve skill \
  --skill examples/hermes-agent-fixture/skills/testing/demo-skill \
  --dataset-mode golden --dataset examples/golden-datasets/demo-skill \
  --dry-run
```

The dry run checks local setup without provider access or network calls. By default the
source skill remains unchanged.

### Common commands

```bash
./target/release/evolve version
./target/release/evolve continuation verify
./target/release/evolve dataset audit examples/golden-datasets/demo-skill
./target/release/evolve routing catalog --skills examples/hermes-agent-fixture/skills
./target/release/evolve monitor inventory --root examples/hermes-agent-fixture/skills
./target/release/evolve pair-gate request.json
./target/release/evolve targets --help
./target/release/evolve lesson-probes --help
./target/release/evolve report --run-dir RUN_DIR
./target/release/evolve validate --file examples/hermes-agent-fixture/skills/testing/demo-skill/SKILL.md
```

See [`docs/rust-cli.md`](docs/rust-cli.md) for command arguments, aliases, input
contracts, and exit behavior.

> **Data boundary:** Start with public or synthetic examples. Building a dataset from
> local session history requires explicit consent through `--consent-sessions` or
> `--allow-session-data` and can save sensitive artifacts locally. Filtering secrets is
> not anonymization. Never publish private trajectories, raw session data, or credentials.

## Verified comparison with upstream

![Mad Hermes Self-Evolution vs Upstream Hermes Agent Self-Evolution - Verified Comparison](docs/assets/comparison-histogram.svg)

| Group | Metric | Upstream (`NousResearch/hermes-agent-self-evolution`) | Mad Hermes Self-Evolution (Madronis Rust) | Verified difference |
|---|---|---:|---:|---:|
| Python elimination &amp; runtime | Tracked `.py` files | <!-- stats:begin:upstream_py_files_human -->375<!-- stats:end:upstream_py_files_human --> | <!-- stats:begin:python_tracked_count -->0<!-- stats:end:python_tracked_count --> | -<!-- stats:begin:py_files_reduction_pct -->100.0<!-- stats:end:py_files_reduction_pct -->% |
| Python elimination &amp; runtime | Runtime `evolution/` `.py` files | <!-- stats:begin:upstream_runtime_py_files_human -->176<!-- stats:end:upstream_runtime_py_files_human --> | `0` | -100.0% |
| Python elimination &amp; runtime | Python source lines | <!-- stats:begin:upstream_py_lines_human -->51.3K<!-- stats:end:upstream_py_lines_human --> | `0` | -<!-- stats:begin:py_lines_reduction_pct -->100.0<!-- stats:end:py_lines_reduction_pct -->% |
| Python elimination &amp; runtime | Python runtime packages (`pyproject.toml`) | <!-- stats:begin:upstream_py_runtime_deps -->5<!-- stats:end:upstream_py_runtime_deps --> | <!-- stats:begin:rust_py_runtime_deps -->0<!-- stats:end:rust_py_runtime_deps --> | 1 native binary (<!-- stats:begin:rust_binary_bytes_human -->22.1 MiB<!-- stats:end:rust_binary_bytes_human -->) |
| Execution speed &amp; footprint | Cold CLI startup (`--help`, median) | <!-- stats:begin:upstream_help_median_ms_human -->60.77 ms<!-- stats:end:upstream_help_median_ms_human --> | <!-- stats:begin:rust_help_median_ms_human -->1.65 ms<!-- stats:end:rust_help_median_ms_human --> | <!-- stats:begin:help_speedup_x -->36.8<!-- stats:end:help_speedup_x -->× faster |
| Execution speed &amp; footprint | Patch-union check (`preserved.json`, median) | <!-- stats:begin:upstream_patch_union_median_ms_human -->63.09 ms<!-- stats:end:upstream_patch_union_median_ms_human --> | <!-- stats:begin:rust_patch_union_median_ms_human -->1.78 ms<!-- stats:end:rust_patch_union_median_ms_human --> | <!-- stats:begin:patch_union_speedup_x -->35.5<!-- stats:end:patch_union_speedup_x -->× faster |
| Execution speed &amp; footprint | Continuation manifest verify (72 instances, median) | <!-- stats:begin:upstream_continuation_median_ms_human -->172.65 ms<!-- stats:end:upstream_continuation_median_ms_human --> | <!-- stats:begin:rust_continuation_median_ms_human -->64.76 ms<!-- stats:end:rust_continuation_median_ms_human --> | <!-- stats:begin:continuation_speedup_x -->2.7<!-- stats:end:continuation_speedup_x -->× faster |
| Execution speed &amp; footprint | Peak process RSS (`continuation verify`) | <!-- stats:begin:upstream_peak_rss_kib_human -->22.2 MiB<!-- stats:end:upstream_peak_rss_kib_human --> | <!-- stats:begin:rust_peak_rss_kib_human -->14.5 MiB<!-- stats:end:rust_peak_rss_kib_human --> | -<!-- stats:begin:rss_reduction_pct -->34.7<!-- stats:end:rss_reduction_pct -->% RAM |
| Security hardening | `#![forbid(unsafe_code)]` crates | <!-- stats:begin:upstream_forbid_unsafe_crates -->0<!-- stats:end:upstream_forbid_unsafe_crates --> | <!-- stats:begin:forbid_unsafe_crates_human -->21<!-- stats:end:forbid_unsafe_crates_human --> / <!-- stats:begin:crate_count_human -->21<!-- stats:end:crate_count_human --> | 100% safe Rust |
| Security hardening | Security-hardening commits added | `0` baseline | <!-- stats:begin:security_hardening_commits_human -->33<!-- stats:end:security_hardening_commits_human --> | +<!-- stats:begin:security_hardening_commits -->33<!-- stats:end:security_hardening_commits --> fixes |
| Security hardening | Security-focused automated tests | Not measured | <!-- stats:begin:security_tests_count_human -->590<!-- stats:end:security_tests_count_human --> of <!-- stats:begin:tests_listed_human -->1,745<!-- stats:end:tests_listed_human --> Rust tests | <!-- stats:begin:parity_verified -->92<!-- stats:end:parity_verified --> / <!-- stats:begin:parity_total -->93<!-- stats:end:parity_total --> parity verified |
| Security hardening | Fail-closed CI security gates | Not measured | <!-- stats:begin:supply_chain_gate_names -->audit · deny · gitleaks · CodeQL · Scorecard · zizmor<!-- stats:end:supply_chain_gate_names --> | <!-- stats:begin:supply_chain_gates -->6<!-- stats:end:supply_chain_gates --> gates |

_Methodology and fairness rules: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md); raw generated
data: [`docs/generated/stats.json`](docs/generated/stats.json); deterministic updater:
[`scripts/gen-stats.sh`](scripts/gen-stats.sh)._

## Status at a glance

| Area | Current status |
|---|---|
| Upstream pin | [`SYNC_STATE`](SYNC_STATE) records `NousResearch/hermes-agent-self-evolution@<!-- stats:begin:upstream_sha_short -->f2f35d5e4248<!-- stats:end:upstream_sha_short -->`. |
| Parity | [`PARITY.md`](PARITY.md) tracks <!-- stats:begin:parity_total -->93<!-- stats:end:parity_total --> audited rows: <!-- stats:begin:parity_verified -->92<!-- stats:end:parity_verified --> `verified`, <!-- stats:begin:parity_ported -->0<!-- stats:end:parity_ported --> `ported`, <!-- stats:begin:parity_diverged -->1<!-- stats:end:parity_diverged --> `diverged`, <!-- stats:begin:parity_todo -->0<!-- stats:end:parity_todo --> `todo` = <!-- stats:begin:parity_pct -->98.9<!-- stats:end:parity_pct -->% verified. |
| Verification &amp; fixtures | <!-- stats:begin:verify_subcommands -->68<!-- stats:end:verify_subcommands --> `evolve verify` subcommands (58 unified upstream subcommands plus 10 standalone verification module entry points); <!-- stats:begin:manifest_fixtures -->31<!-- stats:end:manifest_fixtures --> SHA-256 frozen fixtures verified by `manifest_contracts`; <!-- stats:begin:tests_listed_human -->1,745<!-- stats:end:tests_listed_human --> Rust tests. |
| Supply chain | `cargo audit`, `cargo deny check`, `gitleaks`, `CodeQL`, `Scorecard`, and `zizmor` provide fail-closed CI security gates. |
| Release &amp; security | [`SECURITY.md`](SECURITY.md) documents reporting, trust boundaries, and artifact verification. [`.github/workflows/release.yml`](.github/workflows/release.yml) is configured for four targets with a non-publishing `workflow_dispatch` dry-run and tag-push-only signing and publication; no signed `v0.1.0` tag or binary release exists yet. |
| Container | [`Containerfile`](Containerfile) uses `rust:1.100-slim` -> `gcr.io/distroless/cc-debian12:nonroot`, UID/GID `65532:65532`, and zero Python or shell artifacts in the runtime image. |
| Benchmarks | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) records same-host Linux `x86_64` measurements at <!-- stats:begin:benchmark_measured_commit_short -->a14c81acb3b7<!-- stats:end:benchmark_measured_commit_short -->. |

## Architecture

The **21-crate acyclic workspace** consists of the root `hermes-evolve` binary package
and 20 library crates. Nineteen libraries are linked into `evolve` through
`hermes-evolve-cli`; standalone `hermes-evolve-code` remains isolated behind its opt-in
`cpython-reference` feature and is not linked into the binary. The composition preserves
one-way dependencies from the command surface through engines and domain modules to the
shared foundation. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the module
boundaries and dependency rules.

**1. Workspace Dependency DAG (21 Acyclic Crates)**

```mermaid
flowchart TB
    subgraph Entry["Entry"]
        BIN["evolve binary (hermes-evolve)<br/>Edition 2024 · zero unsafe"]
    end
    subgraph CLISurface["CLI Surface"]
        CLI["hermes-evolve-cli<br/>clap 4.6 · 14 top-level commands · 6 exit codes"]
    end
    subgraph EnginesVerification["Engines & Verification"]
        PIPELINE["hermes-evolve-pipeline<br/>skill evolution · scoring · staged artifacts"]
        VERIFICATION["hermes-evolve-verification<br/>68 offline instruments · digest-pinned replay"]
        HTTP["hermes-evolve-http<br/>OpenAI-compatible transport · TLS · DNS pinning"]
        CONTINUATION["hermes-evolve-continuation<br/>frozen tasks · paired episodes · receipts"]
        ROUTING["hermes-evolve-routing<br/>catalog · evaluation · order · shortlist"]
        TARGETS["hermes-evolve-targets<br/>tool descriptions · prompt targets · exact gates"]
        FACTORY["hermes-evolve-factory<br/>bounded grammar search · catalog development"]
        REPORT["hermes-evolve-report<br/>run inspection · library monitoring · exports"]
    end
    subgraph DomainAnalysis["Domain & Analysis"]
        INSTRUMENTS["hermes-evolve-instruments<br/>verification primitives · decision panels"]
        OPTIMIZE["hermes-evolve-optimize<br/>GEPA · MIPRO · lesson probes · budgets"]
        DATASET["hermes-evolve-dataset<br/>audits · group-aware splits · leakage checks"]
        GATES["hermes-evolve-gates<br/>constraints · scoring · judging"]
        INGEST["hermes-evolve-ingest<br/>dataset building · consented import · redaction"]
        LM["hermes-evolve-lm<br/>endpoint roles · credentials · shared budgets"]
        STATS["hermes-evolve-stats<br/>exact rationals · paired tests · pair gate"]
        PYSRC["hermes-evolve-python-src<br/>bounded lexical source scanning · no execution"]
        CODE["hermes-evolve-code<br/>standalone code search · opt-in cpython-reference"]
    end
    subgraph Foundation["Foundation"]
        CORE["hermes-evolve-core<br/>config · SHA-256 · PyRandom MT19937 · canonical JSON"]
        TEXT["hermes-evolve-text<br/>frontmatter · code spans · suffix-array warnings"]
    end

    BIN --> CLI
    CLI --> PIPELINE
    CLI --> VERIFICATION
    CLI --> HTTP
    CLI --> CONTINUATION
    CLI --> ROUTING
    CLI --> TARGETS
    CLI --> FACTORY
    CLI --> REPORT
    CLI --> DATASET
    CLI --> INGEST
    CLI --> GATES
    CLI --> OPTIMIZE
    CLI --> LM
    CLI --> STATS
    CLI --> CORE
    PIPELINE --> DATASET
    PIPELINE --> GATES
    PIPELINE --> INGEST
    PIPELINE --> LM
    PIPELINE --> OPTIMIZE
    PIPELINE --> STATS
    PIPELINE --> TEXT
    PIPELINE --> CORE
    VERIFICATION --> FACTORY
    VERIFICATION --> INSTRUMENTS
    VERIFICATION --> STATS
    VERIFICATION --> CORE
    HTTP --> CONTINUATION
    HTTP --> LM
    CONTINUATION --> LM
    CONTINUATION --> STATS
    CONTINUATION --> CORE
    ROUTING --> LM
    ROUTING --> STATS
    ROUTING --> CORE
    TARGETS --> STATS
    TARGETS --> TEXT
    TARGETS --> CORE
    FACTORY --> TEXT
    FACTORY --> CORE
    REPORT --> TEXT
    REPORT --> CORE
    INSTRUMENTS --> PYSRC
    INSTRUMENTS --> STATS
    INSTRUMENTS --> CORE
    OPTIMIZE --> LM
    OPTIMIZE --> TEXT
    DATASET --> CORE
    GATES --> TEXT
    GATES --> CORE
    INGEST --> TEXT
    INGEST --> CORE
    LM --> CORE
    STATS --> CORE
    PYSRC --> CORE
    CODE --> CORE

    classDef surface fill:#6D28D9,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef root fill:#7C3AED,stroke:#F5F3FF,stroke-width:2px,color:#FFFFFF;
    classDef edge fill:#5B21B6,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef engine fill:#4C1D95,stroke:#DDD6FE,stroke-width:2px,color:#FFFFFF;
    classDef cap fill:#3B0764,stroke:#C4B5FD,stroke-width:1.5px,color:#F5F3FF;
    classDef infra fill:#2E1065,stroke:#A78BFA,stroke-width:2px,color:#EDE9FE;
    classDef foundation fill:#1E1B4B,stroke:#8B5CF6,stroke-width:2px,color:#EDE9FE;
    class BIN root
    class CLI surface
    class PIPELINE,VERIFICATION,CONTINUATION engine
    class HTTP,ROUTING,TARGETS,FACTORY,REPORT edge
    class INSTRUMENTS,OPTIMIZE,DATASET,GATES,INGEST,LM,STATS,PYSRC,CODE cap
    class CORE,TEXT foundation
    style Entry fill:#130B24,stroke:#7C3AED,stroke-width:2px,color:#EDE9FE
    style CLISurface fill:#1B1033,stroke:#6D28D9,stroke-width:2px,color:#EDE9FE
    style EnginesVerification fill:#221041,stroke:#5B21B6,stroke-width:2px,color:#EDE9FE
    style DomainAnalysis fill:#2A1450,stroke:#4C1D95,stroke-width:2px,color:#EDE9FE
    style Foundation fill:#1E1B4B,stroke:#8B5CF6,stroke-width:2px,color:#EDE9FE
```

**2. Request & Security Boundary Flow**

```mermaid
flowchart LR
    INPUT["CLI / Local Inputs<br/>skills · datasets · plans · ledgers"]
    PATHGATE["Path & Input Gate<br/>symlink refusal · byte caps · zero subprocesses"]
    NETGATE["Transport & Policy Gate<br/>local/LAN default · explicit remote HTTPS · DNS pinning · env/0400-0600 keys"]
    ENGINE["Bounded Engines<br/>shared call/wall budgets · GEPA/MIPRO · 68 verify instruments · exact rationals"]
    VERIFY["Statistical & Holdout Gates<br/>paired permutation · protected veto · lesson probes · label sensitivity"]
    ARTIFACTS["Atomic Digest-Pinned Outputs<br/>metrics.json · ledgers · snapshots · candidate diffs"]

    INPUT --> PATHGATE
    PATHGATE --> ENGINE
    PATHGATE --> NETGATE
    NETGATE --> ENGINE
    ENGINE --> VERIFY
    VERIFY --> ARTIFACTS

    classDef surface fill:#6D28D9,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef root fill:#7C3AED,stroke:#F5F3FF,stroke-width:2px,color:#FFFFFF;
    classDef edge fill:#5B21B6,stroke:#EDE9FE,stroke-width:2px,color:#FFFFFF;
    classDef engine fill:#4C1D95,stroke:#DDD6FE,stroke-width:2px,color:#FFFFFF;
    classDef cap fill:#3B0764,stroke:#C4B5FD,stroke-width:1.5px,color:#F5F3FF;
    classDef infra fill:#2E1065,stroke:#A78BFA,stroke-width:2px,color:#EDE9FE;
    classDef foundation fill:#1E1B4B,stroke:#8B5CF6,stroke-width:2px,color:#EDE9FE;
    class INPUT root
    class PATHGATE,NETGATE edge
    class ENGINE engine
    class VERIFY cap
    class ARTIFACTS infra
```

## Workspace crate map

| Module | Purpose | Key guarantees |
|---|---|---|
| **`hermes-evolve`** | Root package producing the single `evolve` binary. | Edition 2024 composition root; links only `hermes-evolve-cli`; zero unsafe code. |
| **`hermes-evolve-cli`** | `clap 4.6` argument parsing, command dispatch, live backend wiring, and exit mapping. | 14 top-level commands; six deterministic exit codes; strict argument validation; subprocess-free execution. |
| **`hermes-evolve-pipeline`** | End-to-end skill evolution, scoring, holdouts, protected behavior, and run artifacts. | Shared budgets; preserved candidates on incomplete evaluation; atomic output staging; apply requires a qualifying improvement. |
| **`hermes-evolve-verification`** | Offline verification command surface, evidence replay, repair checks, and campaign contracts. | 68 subcommands; bounded symlink-refusing inputs; digest-pinned evidence; deterministic statuses. |
| **`hermes-evolve-instruments`** | Shared primitives and decision, repair, placement, and workload instruments. | Exact values and rational arithmetic; strict schemas; reproducible panel evaluation. |
| **`hermes-evolve-http`** | Guarded OpenAI-compatible HTTP/HTTPS transport and streaming response handling. | Local/LAN defaults; explicit remote opt-in; DNS pinning; disabled proxies and redirects; strict framing and timeouts. |
| **`hermes-evolve-continuation`** | Frozen continuation tasks, paired episode grids, metering, and reports. | Manifest and response-digest verification; bounded routes; receipt reconciliation; paired statistics. |
| **`hermes-evolve-routing`** | Skill catalogs, lexical selection, evaluation, order planning, shortlists, and benchmarks. | Digest-bound catalogs; provenance-checked predictions; deterministic offline evaluation; regression gates. |
| **`hermes-evolve-targets`** | Tool-description and prompt-target suites, source extraction, search, and selection gates. | Bounded lexical literal parsing; exact rational significance; atomic staged reports; no source execution. |
| **`hermes-evolve-factory`** | Bounded grammar search, catalog development, replay, and result archives. | Exact search accounting; call-local caches; deterministic replay; bounded candidate generation. |
| **`hermes-evolve-report`** | Run inspection, library inventory, duplicate detection, snapshots, and portable summaries. | Digest-checked artifacts; bounded reads; atomic snapshots; deterministic exports. |
| **`hermes-evolve-optimize`** | GEPA/MIPRO instruction search, proposals, lesson probes, and lesson smoke. | Declared evaluation and task-start limits; exact budget reconciliation; protected probe coverage. |
| **`hermes-evolve-dataset`** | Dataset records, deterministic splitting, grouping, and leakage audits. | Group-aware splits; duplicate and exposure detection; bounded validated JSONL. |
| **`hermes-evolve-gates`** | Size, growth, retention, structure, fitness, metric, and judging gates. | Exact target handling; protected regressions; rational scoring; fail-closed constraints. |
| **`hermes-evolve-ingest`** | Synthetic dataset building, consented session import, provenance, and redaction. | Explicit consent; bounded store readers; secret filtering; deterministic dataset generation. |
| **`hermes-evolve-lm`** | Endpoint roles, credential bindings, clients, caches, retries, and shared budgets. | Local-first endpoint policy; zeroized credentials; credential-shaped flag refusal; call and wall-clock caps. |
| **`hermes-evolve-stats`** | Paired permutation, sign-flip, economics, continuation statistics, and pair gate. | Exact rational and integer arithmetic; declared prior-run receipts; bounded exact fallbacks. |
| **`hermes-evolve-python-src`** | Lexical source scanning and block-span extraction for verification and analysis. | Bounded Unicode-aware scanning; no source import or execution; deterministic spans. |
| **`hermes-evolve-code`** | Standalone code search, replay, restricted translation, and equivalence auditing. | Not linked into `evolve`; `cpython-reference` is off by default and limited to differential tests. |
| **`hermes-evolve-core`** | Configuration, stable identifiers, SHA-256 digests, canonical JSON, and compatible seeded randomness. | PyRandom MT19937 compatibility; deterministic serialization; shared digest and path primitives. |
| **`hermes-evolve-text`** | Skill frontmatter, code spans, retention checks, and warning preservation. | Lossless reflow handling; suffix-array indexing; disjoint occurrence checks; bounded parsing. |

## Command surface & exit codes

The unified `clap 4.6` interface exposes 14 top-level commands: `skill`, `verify`,
`targets`, `continuation`, `routing`, `monitor`, `dataset`, `pair-gate`, `lesson-probes`,
`lesson-smoke`, `holdout-replay`, `report`, `validate`, and `version`.

- `skill` performs offline preflight or guarded live search; `targets` covers offline and
  guarded live tool-description and prompt-target suites.
- `verify` exposes 68 offline verification subcommands (58 unified upstream subcommands plus 10 standalone verification module entry points); `pair-gate`, `lesson-probes`,
  `lesson-smoke`, and `holdout-replay` provide focused confirmation and replay surfaces.
- `continuation` verifies, freezes, runs, and reports continuation benchmarks; `routing`
  covers catalogs, evaluation, order, shortlists, and benchmarks.
- `monitor` inspects skill libraries and snapshots; `dataset` audits and splits datasets;
  `report` summarizes one saved run; `validate` checks a skill or target suite; `version`
  reports binary and workspace status.

[`docs/rust-cli.md`](docs/rust-cli.md) maps reference entry points to these commands and
records flags, aliases, input limits, and delegated behavior. Every command uses one of
six exit codes defined in `crates/hermes-evolve-cli/src/lib.rs`:

| Exit code | Meaning |
|---:|---|
| 0 | Command completed successfully (pipeline `improved` or `dry_run`). |
| 1 | A domain error, invalid input, or failed gate occurred. |
| 2 | Command-line usage or argument parsing failed. |
| 3 | No deployable or significant improvement was found. |
| 4 | Evaluation was skipped because too few examples were available. |
| 5 | A shared model call or wall-clock budget was exhausted. |

## Security & reliability invariants

- **Memory safety.** All 21 first-party workspace packages enforce
  `#![forbid(unsafe_code)]`; workspace lints enable `clippy::pedantic` and guard
  `unwrap_used`/`expect_used`, with warnings denied in CI.
- **Zero subprocess execution in the CLI.** `--run-tests` and `--test-cmd` are recognized
  for compatibility but always refused, including during dry runs.
- **Bounded filesystem I/O.** Reads and writes refuse symlink components and enforce hard
  byte caps; output artifacts use checked temporary files, atomic staging, and rename in
  verified parent directories.
- **Guarded OpenAI-compatible transport.** Loopback and private LAN endpoints are the
  default; public remote endpoints require explicit `--allow-remote-endpoint`, HTTPS, and
  DNS-pinned public IP filtering. Link-local and metadata addresses are refused
  unconditionally; proxies and redirects are disabled. Credential-shaped environment
  flags and ambient CI variables are blocked, key files require owner-only `0400` or
  `0600` permissions, and zeroized secrets are never printed or persisted.
- **Exact statistics.** `num-rational` and `num-bigint` preserve rational and integer
  results through paired tests and confirmation gates, with bounded dynamic programming,
  beam search, and exact small-panel fallbacks.
- **Cryptographic pinning.** SHA-256 binds 31 frozen fixtures in
  `assets/MANIFEST.sha256`, campaign contracts, grader controls, attempt ledgers, response
  evidence, and holdout replay.
- **Distroless non-root runtime.** The digest-pinned
  `gcr.io/distroless/cc-debian12:nonroot` image runs as `65532:65532` and contains the
  verified `evolve` ELF binary without Python or shell artifacts.

## Research guides

| Question | Where to start |
|---|---|
| Can the right skill be found among similar descriptions? | [Routing](docs/routing.md) · [Offline catalog search](docs/catalog-search.md) |
| Does a lesson change behavior when it matters? | [Lesson probes](docs/probes.md) · [Edit effect](docs/edit-effect.md) · [Library monitoring](docs/monitors.md) |
| Can a shorter tool description or prompt improve a decision? | [Target search](docs/targets.md) · [Demonstration selection](docs/demo-selection.md) |
| Is the evaluation set leaking answers across splits? | [Dataset audit](docs/dataset.md) · [Session import](docs/import.md) |
| Did a repair preserve working behavior and reduce cost? | [Verification checks](docs/gates.md) · [Paired performance](docs/pair-gate.md) · [Budget and quality](docs/budget-quality.md) · [Missing evidence](docs/decision-context.md) |
| Does fresh evidence support the learned content? | [Content placebo](docs/content-placebo.md) · [Matched baselines](docs/matched-baselines.md) · [Paired gain](docs/paired-gain.md) |
| Are order and arrival effects responsible for a result? | [Three-arm order](docs/three-arm-order.md) · [Queue outcomes](docs/queue-outcome.md) |
| Can a task be finished after a handoff? | [Continuation benchmark](docs/continuation.md) |
| Can a counterexample guide bounded code search? | [Policy search](docs/factory.md) · [Verified code experiment](docs/code-search.md) · [Python to Lean](docs/bridge.md) |

These experiments have different success criteria and evidence requirements. Target
search uses fixed decisions, while code search explores bounded choices with a trusted
checker. Neither rewrites the runtime without review.

[`PLAN.md`](PLAN.md) preserves the original design plan and research context.
[`docs/rust-cli.md`](docs/rust-cli.md) maps reference commands to `evolve` and records the
supported interface and intentional differences.

## Honest scope

- **`hermes-evolve-code` and `cpython-reference`.** The standalone code crate is not
  linked into `evolve`. Its opt-in, test-only `cpython-reference` feature runs differential
  equivalence checks against `python3`. There are 0 tracked `.py` files anywhere in the
  repository, enforced by `manifest_contracts::no_python_sources_exist_anywhere`.
- **`PAR-15` intentional divergence.** `hermes-evolve-targets` uses a bounded lexical
  literal parser rather than a full abstract-syntax-tree parser; it never imports or
  executes Python source.
- **Remote continuation transport.** `evolve continuation run --provider nous` requires
  `--allow-remote-endpoint` and an embedding caller that supplies an HTTPS transport. The
  built-in transport fails closed without HTTPS.
- **Subprocess-free CLI.** `--run-tests` and `--test-cmd` are intentionally refused rather
  than executing external test commands.

## Documentation map

| Document | Purpose |
|---|---|
| [`PARITY.md`](PARITY.md) | Audited capability matrix, evidence, and intentional divergences. |
| [`UPSTREAM.md`](UPSTREAM.md) | Upstream relationship, tracked deltas, and disposition notes. |
| [`SYNC_STATE`](SYNC_STATE) | Recorded upstream repository, revision, and comparison base. |
| [`SECURITY.md`](SECURITY.md) | Vulnerability reporting, trust boundaries, CI gates, and release artifact verification. |
| [`NOTICE`](NOTICE) | Preserved notices for mirrored material. |
| [`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md) | Detailed provenance and attribution for mirrored content. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Workspace modules, dependencies, and trust boundaries. |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Benchmark methodology, fairness rules, and recorded results. |
| [`docs/rust-cli.md`](docs/rust-cli.md) | Command mapping, flags, execution rules, and exit behavior. |
| [`PLAN.md`](PLAN.md) | Original design plan and research context. |

## Contributing

Bring a reproducible failure, a baseline, and a test that distinguishes the fix from a
regression. Preserve negative results and use fresh holdouts for new claims. Keep the
recorded comparison and generated architecture current:

```bash
cargo test --workspace --locked
./scripts/gen-stats.sh --check
./scripts/gen-architecture.sh --check
```

## License

MIT - Copyright (c) 2026 Madronis for the Rust rewrite (`Cargo.toml`, `src/`,
`crates/`, `tests/parity/`, `assets/MANIFEST.sha256`), packaging (`Containerfile`),
scripts, benchmarks, and port documentation. Mirrored upstream research guides,
datasets, examples, and frozen fixtures retain their upstream MIT copyright notice;
see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE),
[`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md), and
[`UPSTREAM.md`](UPSTREAM.md). This project is an independent, unofficial Rust port
and is not affiliated with or endorsed by Nous Research.
