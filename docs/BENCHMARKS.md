# Benchmarks

This document is the authoritative benchmark reference for this repository. It
defines how local, hardware-matched measurements of the `evolve` release binary
and the pinned upstream Python toolkit are taken, reproduced, and recorded. It
documents `benchmarks/bench_evolve.sh`, the derived statistics workflow in
`scripts/gen-stats.sh`, and the recorded comparison captured on this host.

Only values captured on the host and commit being reported are valid
measurements. Where a host capture has not yet been taken, the recorded value
must remain `pending local measurement`; never use an estimate, a value copied
from another machine, or a number quoted from third-party documentation.

## What is measured

| Metric | Definition | Produced by |
|---|---|---|
| Release binary size (bytes) | Exact byte size of the release binary built with the pinned compiler (`rust-toolchain.toml`, `cargo build --release --locked --bin evolve`). | `benchmarks/bench_evolve.sh --binary <path>` (`rust_binary_bytes`) |
| Cold CLI `--help` startup (ms) | Wall time from just before spawning `<binary> --help` to reaping the child, measured with `time.perf_counter` around one fresh child process per sample. Reported as median, minimum, and maximum over `--runs` measured runs after `--warmup` unmeasured runs. Process-cold, not page-cache-cold. | `benchmarks/bench_evolve.sh --binary <path>` |
| Matched `patch-union` check (ms) | The same process-cold method applied to `<binary> verify patch-union examples/patch-union/preserved.json` and `python3 -m evolution.verification patch-union <dir>/examples/patch-union/preserved.json` with `PYTHONPATH=<dir>`, using identical run and warm-up counts. | `benchmarks/bench_evolve.sh --binary <path> --upstream-dir <dir>` |
| Matched `continuation verify` (ms) | The same process-cold method applied to `<binary> continuation verify` and `python3 -m evolution.continuation verify`, using identical run and warm-up counts. | `benchmarks/bench_evolve.sh --binary <path> --upstream-dir <dir>` |
| Per-child peak RSS (KiB) | Maximum resident set size across the measured `continuation verify` runs of each target, collected from the per-child `rusage` returned by `os.wait4` on POSIX. Linux reports `ru_maxrss` in KiB; macOS reports bytes, which the script converts to KiB. Warm-up runs are excluded. | `benchmarks/bench_evolve.sh --binary <path> --upstream-dir <dir>` |
| Tracked-tree and Python metrics | File, line, byte, and Python counts derived from the live tracked tree and from the pinned upstream commit; security-focused test counts and parity totals. | `scripts/gen-stats.sh` |

Every benchmark key is recorded in `docs/generated/upstream-baseline.json` and
re-rendered by `scripts/gen-stats.sh`.

## Fairness rules

- **Hardware-matched same-host execution.** Measure the binary and the upstream
  toolkit on the same host, OS, and CPU count, in the same session, with the
  system otherwise idle. Both targets in one invocation are measured
  back-to-back with identical process handling.
- **Identical `--runs` and `--warmup`.** Every target in one invocation uses
  the same measured run count and warm-up count. Do not compare a high-run
  median on one machine with a low-run median on another.
- **Same probe and process lifecycle.** Each target is probed once with its
  measured command, then warmed up and measured with one fresh child process
  per sample. Measured samples discard stdout and stderr.
- **No synthetic or borrowed numbers.** Never copy timings, memory figures, or
  sizes from third-party notes, other machines, or older captures. Never
  estimate or interpolate a missing value.
- **Explicit separation of measured and unmeasured rows.** Rows or cells that
  have not been captured on the target host remain labeled
  `pending local measurement`; do not replace an unmeasured cell with `0`, a
  range, or a guess.
- **Measured values and auditable derivations only.** Speedup multiples and
  reduction percentages are permitted only when `scripts/gen-stats.sh` derives
  them deterministically from adjacent recorded values in
  `docs/generated/upstream-baseline.json` and the live tracked tree, using the
  formulas below.
- **Commit and environment attribution.** Every published number names the
  commit it was taken at and the environment it was taken on.
- **Anonymized records.** `--output-json` records only `os`, `arch`,
  `cpu_count`, and the optional measured commit. It never stores hostnames,
  usernames, absolute filesystem paths, command strings, or timestamps.

## Environment recording

Record the environment alongside every measurement:

```bash
uname -srm
nproc
rustup show active-toolchain
rustc --version
```

For the upstream side, record its documented build prerequisites and versions
in the same place. The `--output-json` artifact records only the anonymized
subset (`os`, `arch`, `cpu_count`, optional measured commit).

## Prerequisites

- Linux or macOS host with Bash and Python 3 (Python 3.11+ provides stdlib
  `tomllib`, used by the baseline updater).
- The release binary built with the pinned Rust compiler:
  `cargo build --release --locked --bin evolve`.
- A local checkout of the pinned upstream commit for the matched Python
  commands, with `evolution` importable from that directory.
- `git` for commit identification and for the baseline updater.
- `jq` for `scripts/gen-stats.sh` JSON validation.
- An otherwise idle host: do not run builds, tests, or other heavy workloads
  concurrently with a measurement session.

## Reproduction

All commands run from the repository root on Linux or macOS.

### Build and measure the release binary

```bash
cargo build --release --locked --bin evolve

# Quick Rust-only measurement.
./benchmarks/bench_evolve.sh \
  --binary target/release/evolve \
  --runs 10 --warmup 1

# Full matched measurement with the pinned upstream checkout.
./benchmarks/bench_evolve.sh \
  --binary target/release/evolve \
  --upstream-dir <upstream-checkout> \
  --runs 25 --warmup 3 \
  --output-json "${TMPDIR:-/tmp}/evolve-vs-upstream.json"
```

The text report prints the binary size, the Rust `--help`, `patch-union`, and
`continuation` results, and the matching upstream lines when `--upstream-dir`
is supplied.

`--upstream-sha SHA` records the measured upstream commit explicitly (a
40-hex lowercase SHA) and requires `--upstream-dir`. When it is omitted and
`--upstream-dir` is itself the top-level of a git checkout, the script records
that checkout's `HEAD`; pass `--upstream-sha` for exported archives that have no
git metadata. The resolved or explicit commit is emitted as
`benchmark.upstream_measured_sha` in `--output-json` whenever `--upstream-dir`
provides one.

For a direct binary-size check of the same build:

```bash
stat -c %s target/release/evolve        # Linux
stat -f %z target/release/evolve        # macOS
```

### Script self-test

```bash
./benchmarks/bench_evolve.sh --help
./benchmarks/bench_evolve.sh --self-test
```

`--self-test` runs fast offline checks in a temporary directory: `--help`,
invalid `--runs`, `--warmup`, `--upstream-sha`, and unknown inputs, a valid stub
run with `--upstream-dir`, `--upstream-sha`, and `--output-json`, the JSON
schema shape including `upstream_measured_sha`, independent per-child RSS
isolation between a small Rust continuation stub and a memory-heavy upstream
continuation stub, zero hostname, username, or path leakage in `--output-json`,
and a Rust-only run that omits all upstream fields.

## Output formats

### Text report

The text report prints `binary size`, `rust help`, `rust patch-union`,
`rust continuation`, and `runs / warmup`, plus the matching upstream lines
when `--upstream-dir` is supplied.

### `--output-json` document

`--output-json PATH` writes UTF-8 JSON with two-space indentation, sorted object
keys, and a trailing newline. The document has exactly two top-level keys:

- `schema_version`: integer `1`.
- `benchmark`: object containing the environment (`os`, `arch`, `cpu_count`,
  optional `measured_commit`), the `upstream_measured_sha` that names the
  upstream commit running alongside the recorded release-binary capture
  (emitted whenever `--upstream-dir` has a resolved or explicit SHA),
  `runs`, `warmup`, the Rust binary size, and the measured timing and RSS
  fields. When `--upstream-dir` is supplied the object also contains the
  matching upstream fields. A Rust-only run omits every `upstream_*` field,
  including `upstream_measured_sha`.

All `*_ms` values are rounded to three decimals; `runs` is the number of
measured runs (warm-up excluded); `peak_rss_kib` is the maximum per-child
`ru_maxrss` across the measured continuation runs, normalized to KiB. The
complete object uses these keys:

```text
measured_commit
upstream_measured_sha
os
arch
cpu_count
runs
warmup
rust_binary_bytes
rust_help_median_ms
rust_help_min_ms
rust_help_max_ms
upstream_help_median_ms
upstream_help_min_ms
upstream_help_max_ms
rust_patch_union_median_ms
upstream_patch_union_median_ms
rust_continuation_median_ms
upstream_continuation_median_ms
rust_peak_rss_kib
upstream_peak_rss_kib
```

## Recorded Linux `x86_64` comparison

This measured, hardware-matched comparison covers the Rust release binary at
`a14c81acb3b76e5a815549de5e20ff4789dc891c` and
`NousResearch/hermes-agent-self-evolution` at
`04bb6eda811214decc8a70ebbaff632aa3796079`. Both targets ran on Linux
`x86_64` with `24` CPUs in one invocation, with 25 measured runs after 3
warm-ups. The capture records no hostname, username, absolute path, command
string, or timestamp.

| Implementation | Commit | Environment (`os`, `arch`, `cpu_count`) | Binary size (bytes) | `--help` median / min / max (ms) | `patch-union` median (ms) | `continuation` median (ms) | Peak RSS (KiB) | Runs / warmup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Rust release binary (`evolve`) | `a14c81acb3b76e5a815549de5e20ff4789dc891c` | `Linux`, `x86_64`, `24` | `23139904` | `1.652` / `1.406` / `1.975` | `1.776` | `64.757` | `14824` | `25` / `3` |
| Upstream reference (`NousResearch/hermes-agent-self-evolution`) | `04bb6eda811214decc8a70ebbaff632aa3796079` | `Linux`, `x86_64`, `24` | Not applicable | `60.772` / `58.557` / `62.915` | `63.090` | `172.649` | `22708` | `25` / `3` |

The upstream entry point is interpreted, so it has no equivalent binary-size
cell. Raw anonymous measurements live in
[`generated/upstream-baseline.json`](generated/upstream-baseline.json). Derived
speedups are calculations from these medians, not additional measurements.

## Derived field formulas

`scripts/gen-stats.sh` computes tree metrics identically in live and
`EVOLVE_STATS_OFFLINE=1` modes without network access or wall-clock reads. It
validates `docs/generated/upstream-baseline.json` with `jq` and refuses a
repository or SHA that disagrees with `SYNC_STATE`.

- `rust_tracked_files` and `rust_tracked_bytes` cover tracked regular-file and
  symbolic-link blobs, excluding only `docs/generated/stats.json` and
  `docs/assets/comparison-histogram.svg`. This prevents self-referential drift.
- `rust_tracked_lines` counts physical lines in non-empty content without NUL
  bytes; binary blobs contribute files and bytes but no text lines.
- `rust_code_lines` applies the same source-extension allowlist and physical
  line rule as the baseline updater. Blank and comment lines are not stripped.
- `python_tracked_count` must remain zero; `upstream_py_files`,
  `upstream_runtime_py_files` (tracked `.py` blobs under `evolution/`), and
  `upstream_py_lines` cover the pinned upstream commit.
- `forbid_unsafe_crates` checks `crates/*/src/lib.rs` and `src/main.rs` for the
  exact attribute; `forbid_unsafe_files` checks all files under `crates/` and
  `src/`.

All ratios are rounded once to one decimal place.

| Derived field | Formula |
|---|---|
| `py_files_reduction_pct` | `100 * (upstream_py_files - python_tracked_count) / upstream_py_files` |
| `py_lines_reduction_pct` | `100.0` when `python_tracked_count == 0`, else computed from upstream and tracked Python lines |
| `help_speedup_x` | `upstream_help_median_ms / rust_help_median_ms` |
| `patch_union_speedup_x` | `upstream_patch_union_median_ms / rust_patch_union_median_ms` |
| `continuation_speedup_x` | `upstream_continuation_median_ms / rust_continuation_median_ms` |
| `rss_reduction_pct` | `100 * (upstream_peak_rss_kib - rust_peak_rss_kib) / upstream_peak_rss_kib` |

## Refreshing the upstream baseline and captures

After a sync makes a new upstream commit available locally and updates
`SYNC_STATE`, run:

```bash
./scripts/update-comparison-baseline.sh
./scripts/gen-stats.sh
./scripts/gen-stats.sh --check
```

The updater defaults to the `SYNC_STATE` SHA and accepts an explicit local ref
as its first argument. It never fetches. It measures blobs with `git ls-tree`
and `git cat-file`, refreshes the upstream tree, Python, and dependency metrics,
and preserves the recorded benchmark, security-hardening commit count, and
supply-chain gate count when capture options are absent. Override the two
counts with `--security-commits N` and `--supply-chain-gates N`.

When `--bench-json` is omitted, the updater preserves the recorded benchmark
object verbatim, including `benchmark.upstream_measured_sha`, alongside the
recorded timings, so advancing `SYNC_STATE` and refreshing tree metrics never
relabels an older capture as measuring a newer upstream pin.

To replace the benchmark capture, pass the anonymized output of
`benchmarks/bench_evolve.sh --output-json`:

```bash
./scripts/update-comparison-baseline.sh \
  --bench-json "${TMPDIR:-/tmp}/evolve-vs-upstream.json"
```

The updater validates the complete result before replacing the baseline, then
`scripts/gen-stats.sh` refreshes the raw JSON, marker values, and the
comparison histogram. With `--bench-json` the updater reads
`benchmark.upstream_measured_sha` from the capture and fails closed when it is
missing or conflicts with `--benchmark-upstream-sha`; it never substitutes the
`SYNC_STATE`/resolved commit. A capture that predates `upstream_measured_sha`
requires an explicit `--benchmark-upstream-sha SHA`. `--check` compares the
histogram byte-for-byte as well as the JSON and marked Markdown blocks.

### Capture checklist

1. Check out the exact Rust and upstream commits and build the release binary.
2. Run `benchmarks/bench_evolve.sh` with identical runs and warm-ups for both
   targets, writing `--output-json`.
3. Confirm that the anonymous output contains only `os`, `arch`, `cpu_count`,
   the measured commit, and `upstream_measured_sha`. Never record a hostname,
   username, or absolute filesystem path.
4. Use binary size, timing, RSS, and run counts directly from the capture;
   never substitute older or cross-host values.
5. Refresh the baseline with `--bench-json`, then run `scripts/gen-stats.sh`
   followed by `scripts/gen-stats.sh --check`.
6. Keep unrelated unmeasured claims unmeasured; never infer zero upstream
   security tests or CI gates from the comparison chart.
