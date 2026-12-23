# Upstream tracking

The current recorded upstream snapshot is
`ac1f24417d86` (2026-12-23). The previous recorded snapshot was
`36bac1f584522c77bbbacad455895e49b89953c9`.

## Recorded delta

- `36bac1f..ac1f244` is **verified** as PR #533 (`ded6061a056e`,
  `7b7f5e89c797819acaa703d8fa8c5e7551ddeec4`) and PR #534
  (`ac1f24417d86`, `c5f712a7468179a051ab9cbbfb5e555852e44f24`, and
  `4801f905fc0a5c62bea512685e561067d7032fa5`).
- `verification::paired_gain` binds every development-pilot episode to the exact
  pre-run roster and grader, retains unscored treatment and control arms in the
  denominator, and reports tight total and per-model gain bounds deterministically.
  `evolve verify paired-gain verdict.json --plan plan.json --plan-sha256 DIGEST`
  prints both input digests and exits 0 with a report or 2 on refusal.
- `optimize::gepa_budget` declares logical slots as `iterations × (train + val)`,
  reserves a complete next iteration including merge evaluation, and requires
  enough room for baseline validation and one edit. The pipeline distinguishes
  those logical charges from physical task attempts and records actual scoring,
  feedback and raised metric calls in `gepa_budget` on successful and stopped runs.
- Dedicated library, optimizer, pipeline and command contracts cover exhaustive
  paired outcomes, malformed schemas and digest mismatches; all split and
  iteration combinations, minimum and merge boundaries, failed tasks, raised
  metrics, physical retries, early stops, and insufficient-allowance refusal
  before HTTP. See [paired gain](docs/paired-gain.md) and
  [skill evaluation allowances](docs/skills.md#what---iterations-limits).

No interpreter source files were added. The workspace remains a Rust-only
command surface, with no new external crate dependencies.
