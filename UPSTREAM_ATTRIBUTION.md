# Upstream Attribution

This project is **an unofficial Rust port of Hermes Agent Self-Evolution**.
It is not the official Hermes Agent Self-Evolution project and is not
affiliated with, endorsed by, or sponsored by Nous Research. This file
records, precisely and without inflation, what this repository takes from
the upstream project and what it reimplements, so that every consumer of
this code can see the provenance.

## 1. Upstream project

- **Project:** Hermes Agent Self-Evolution
- **Repository:** https://github.com/NousResearch/hermes-agent-self-evolution
- **License:** MIT - `Copyright (c) 2026 Nous Research`

This repository shares git history with upstream. `SYNC_STATE` records the
upstream repository and the pinned upstream snapshot this branch tracks
(`04bb6eda811214decc8a70ebbaff632aa3796079`). Upstream changes reach this
branch only through reviewed ports, and the pinned snapshot advances with
every ported range. See `UPSTREAM.md` for the disposition log of
synchronized upstream ranges.

## 2. License

The upstream MIT copyright and permission notice is preserved verbatim in
the `LICENSE` file of this repository and is restated in `NOTICE`, alongside
the scope attribution for this port's own reimplementation. The dual
attribution in `LICENSE` applies under the terms of the MIT License: the
mirrored and adapted upstream research guides, datasets, examples, and
frozen benchmark fixtures carry `Copyright (c) 2026 Nous Research`, while
the Rust workspace, tests, container image, tooling, and documentation
written for this port carry `Copyright (c) 2026 Madronis`.

## 3. Mirrored verbatim and adapted upstream assets

The following files are mirrored byte for byte from
`NousResearch/hermes-agent-self-evolution` and are never edited here (31
files verified against `04bb6eda8112`):

| Path | Contents |
|---|---|
| `PLAN.md` | Upstream research plan |
| `datasets/.gitkeep`, `datasets/skills/.gitkeep`, `datasets/tools/.gitkeep` | Dataset directory placeholders |
| `docs/assets/self-evolution.webp` and 10 mirrored files in `docs/` (`bridge.md`, `catalog-search.md`, `continuation.md`, `decision-context.md`, `demo-selection.md`, `factory.md`, `import.md`, `monitors.md`, `routing.md`, `schema-transfer.txt`) | Research guides, reference text, and figure |
| `evolution/continuation/manifest.json` | Frozen continuation task manifest |
| `evolution/routing/data/hermes_public_v1.jsonl` | Public routing data snapshot |
| `evolution/targets/examples/search_files_tool.json` | Target example |
| `examples/` | Golden datasets, the demo skill fixture, and the patch-union panels |
| `golden/` | Four golden skill answer sets |
| `reports/phase1_validation_report.pdf` | Phase 1 validation report |
| `tests/verification/data/arxiv_23.xml` | Archived metadata fixture |

The adapted upstream research guides under `docs/` (`code-search.md`,
`content-placebo.md`, `dataset.md`, `gates.md`, `matched-baselines.md`,
`models.md`, `pair-gate.md`, `paired-gain.md`, `probes.md`,
`queue-outcome.md`, `skills.md`, `targets.md`, `three-arm-order.md`) and
`evolve.sh` are edited for this port and keep their upstream provenance.

`assets/MANIFEST.sha256` pins 31 frozen fixtures with SHA-256 verification,
covering the frozen code fixtures under `tests/fixtures/` and the mirrored
benchmark inputs under `evolution/`, `examples/`, `golden/`, `reports/`,
and `tests/verification/`, so that no mirrored or frozen benchmark input can
drift silently.

## 4. Reimplemented in Rust for this port

Everything else in this repository is a reimplementation written for this
port, not a translation of upstream source code:

- The 21-crate pure-Rust workspace: the root `hermes-evolve` binary package
  plus the 20 library crates under `crates/` (`hermes-evolve-core`,
  `hermes-evolve-text`, `hermes-evolve-lm`, `hermes-evolve-stats`,
  `hermes-evolve-python-src`, `hermes-evolve-dataset`,
  `hermes-evolve-routing`, `hermes-evolve-ingest`, `hermes-evolve-gates`,
  `hermes-evolve-optimize`, `hermes-evolve-code`,
  `hermes-evolve-verification`, `hermes-evolve-instruments`,
  `hermes-evolve-continuation`, `hermes-evolve-factory`,
  `hermes-evolve-targets`, `hermes-evolve-report`,
  `hermes-evolve-pipeline`, `hermes-evolve-cli`, and `hermes-evolve-http`),
  built with Rust `1.100.1` on Edition 2024 with
  `#![forbid(unsafe_code)]` across the workspace.
- The repository tracks 0 `.py` files. The single `hermes-evolve-code`
  crate keeps an isolated test-only `cpython-reference` opt-in feature for
  differential testing against a `python3` child process; the `evolve`
  binary does not link that crate.
- The golden parity fixtures under `tests/parity/` and the frozen fixture
  manifest `assets/MANIFEST.sha256`.
- The distroless `Containerfile`: a digest-pinned two-stage build from
  `rust:1.100-slim` into `gcr.io/distroless/cc-debian12:nonroot` that
  ships only the `evolve` binary.
- The benchmarking, stats, and architecture tooling under `scripts/` and
  `benchmarks/`, and the CI workflows under `.github/`.

Upstream capabilities are ported crate by crate under this port's
fail-closed boundaries, with the design reused rather than the upstream
implementation. `PARITY.md` tracks the state per capability.

## 5. Keeping this record truthful

- Mirrored files are byte-for-byte mirrors; do not edit them here.
- Every synchronized upstream range must be accounted for in `UPSTREAM.md`
  and `PARITY.md` in the same change that lands it.
- Do not add claims to this file that are not verifiable from the
  repository itself; mark anything unverified as such.
