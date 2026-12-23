# Upstream tracking

The current recorded upstream snapshot is
`d60b1f23f49399f0290133dc4e0efecf41817eca` (2026-12-23). The previous recorded
snapshot was `e0cc910d591a838a538de59e3faeebd138a02189`.

## Recorded delta

- `e0cc910..d60b1f2` is **ported** as PR #531 (`d60b1f23f49399f0290133dc4e0efecf41817eca`, `075853f`).
- New lesson-smoke plans reserve the higher of the plain-input and cache-write
  prices for each listed route. Cache writes are part of the inclusive prompt
  count, so the whole prompt uses that higher rate where applicable.
- New plans record `reserve_basis` as `max-input-price`. Replay uses the former
  plain-input formula only when that field is absent. A present null or unknown
  value, a mixed old/new shape, or a changed reserve is refused.
- An insufficient reserve is refused before files or dispatch. Regression
  coverage exercises both higher-price routes, the all-cache-write bound, the
  literal former reservation, and every current and legacy plan case.

No interpreter source files were added. The workspace remains a Rust-only
command surface, with no new external crate dependencies.
