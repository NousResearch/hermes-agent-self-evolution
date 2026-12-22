# Upstream tracking

The current recorded upstream snapshot is
`02dd285b8dfbd8c7ac08f7c321956392adbc3b8a` (2026-12-22). The previous recorded
snapshot was `6f0937ff24f0b2dc3a07f9e2a64672679fb65360`.

## Recorded delta

- `02dd285b8dfbd8c7ac08f7c321956392adbc3b8a` (PR #528) adds declared prior-run
  receipts to paired performance confirmation. Freezing can bind one or more
  earlier plan/evidence pairs into the committed plan; scoring replays them and
  refuses missing, extra, or edited history. Any case or cluster opened by a
  recorded row is refused, including failed and partial runs, while unopened
  scheduled cases stay available. Plans without declarations keep their prior
  digests and behavior.
- The Rust port mirrors the receipts and refusal rules in
  `hermes_evolve_stats::pair_gate`, exposes the history-aware plan and decision
  calls, and wires `evolve pair-gate` with repeatable `--prior` input. Prior
  documents are read through a bounded, symlink-refusing reader that rejects
  missing, unreadable, non-regular, oversized, blank, and malformed JSON or
  JSONL input before a plan is written or scored.
- The paired confirmation guidance records the same protocol and limits.

No interpreter source files were added. The workspace remains a Rust-only
command surface.
