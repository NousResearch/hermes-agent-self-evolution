# Upstream tracking

The current recorded upstream snapshot is
`e0cc910d591a838a538de59e3faeebd138a02189` (2026-12-22). The previous recorded
snapshot was `02dd285b8dfbd8c7ac08f7c321956392adbc3b8a`.

## Recorded delta

- `552b93f..e0cc910` is **ported**, covering PR #529 and PR #530.
- PR #529 (`552b93f`, `0893e0e`) adds opt-in `--reuse-grades` candidate loss
  reuse across catalog-search seeds and methods. The Rust port mirrors the
  call-local `(policy genes, example ID)` store, completed-loss and
  contract-violation entries, 10,000-candidate bound, deterministic accounting,
  frozen value-based evaluation context, independent replay, unchanged reports,
  and composition with `--query-cache`. Errors store nothing, unsupported
  selectors fall back to full grading, and any context change aborts the run.
- PR #530 (`19f8ca1`, `c820878`, `6c11b0b`) adds the opt-in protected-holdout
  promotion veto. Repeatable `--protect-category` combines with
  `--protect-pass-threshold` and `--protect-min-units`; individual rows are
  compared using their existing exact scores, insufficient baseline coverage or
  any broken protected row blocks promotion, and structured metrics preserve
  the verdict without adding model calls. Non-significant gains remain
  `not_improved`; significant blocked gains become `protected_veto`.
- Stable row references follow `6c11b0b`: they exclude the possibly
  order-dependent group label, while the dataset digest retains grouping, split
  membership and row order. Rule validation exists in both the Rust API and
  command preflight, and early structural coverage failures create no run
  directory or optimizer work.
- Deterministic regressions cover catalog grade reuse and protected-row
  planning, exact thresholds, grouping, coverage, vetoes, stable references,
  stopped runs, command flags, report handling, and unchanged statistics.

No interpreter source files were added. The workspace remains a Rust-only
command surface, with no new external crate dependencies.
