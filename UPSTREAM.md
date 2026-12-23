# Upstream tracking

The current recorded upstream snapshot is
`3bbd448f23ba` (2026-12-23). The previous recorded snapshot was
`4ad5bb0383a6`.

## Recorded delta

- `4ad5bb0..3bbd448` is **verified** as PR #536 (`3bbd448f23ba`,
  `3bbd448f23ba6093ae39684b8f40c9a49f34ee95`). GEPA-only
  `--cap-task-starts` attaches a shared, thread-safe physical-start allowance to
  each search budget. Cloned candidates claim the same counter while nested and
  overlapping searches keep independent counters; the counted wrapper arms and
  claims before task execution, while holdout evaluation remains uncapped.
- `GepaBudget::starts_reconciled` requires an armed evaluator, zero refusals, a
  completed logical charge, and exact equality between physical starts and
  charged cases. Reports add `task_starts` and `task_starts_refused` only when
  the cap is active. Any mismatch returns `evaluation_failed` at `optimization`
  with all four score fields null and no holdout verdict. Invalid optimizer
  combinations fail before output creation or HTTP.
- Budget unit tests, real overlapping and nested search contracts, pipeline
  reconciliation, command preflight, and live HTTP coverage exercise refusal,
  unarmed and repeated starts, opt-in JSON fields, run isolation, and the exact
  GEPA-only validation message. See [skill evaluation allowances](docs/skills.md#what---iterations-limits).
- Previous delta `ac1f244..4ad5bb0` is **verified** as PR #535 (`4ad5bb0383a6`,
  `9105955`). `optimize::lesson_probes::run_probes` computes `unguarded` from
  only probes whose outcome status is `discriminating`; broken, unstable, dead,
  and errored anchors no longer protect their baseline passage, while a second
  discriminating probe for the same passage still covers it.
- `evolve lesson-probes --baseline A/SKILL.md --candidate B.md [--probes F]
  [--report R.json] [--responder extractive]` runs the offline extractive
  responder, prints one `  unguarded: ...` line per baseline lesson-like passage
  without a discriminating probe before the `PASS`/`FAIL` summary, and writes
  the same list under `unguarded` in JSON reports.
- Library and command contracts cover broken, dead, unstable, and errored
  outcomes; a second discriminating probe for the same anchor clears the
  passage from `unguarded`; `to_dict()`/JSON and CLI stdout are both checked.
  See [lesson probes](docs/probes.md).
- Previous delta `36bac1f..ac1f244` is **verified** as PR #533
  (`ded6061a056e`, `7b7f5e89c797819acaa703d8fa8c5e7551ddeec4`) and PR #534
  (`ac1f24417d86`, `c5f712a7468179a051ab9cbbfb5e555852e44f24`, and
  `4801f905fc0a5c62bea512685e561067d7032fa5`): paired-gain bounds keep
  unscored pilot arms, and the GEPA ledger separates logical evaluation slots
  from physical task retries, feedback scoring, and raised metric calls. See
  [paired gain](docs/paired-gain.md) and
  [skill evaluation allowances](docs/skills.md#what---iterations-limits).

No interpreter source files were added. The workspace remains a Rust-only
command surface, with no new external crate dependencies.
