# Upstream tracking

The current recorded upstream snapshot is
`36bac1f584522c77bbbacad455895e49b89953c9` (2026-12-23). The previous recorded
snapshot was `d60b1f23f49399f0290133dc4e0efecf41817eca`.

## Recorded delta

- `d60b1f2..36bac1f` is **verified** as PR #532 (`36bac1f584522c77bbbacad455895e49b89953c9`, `e0f159e`).
- `verification::three_arm_order` validates consecutive three-row execution-order
  blocks, a consistent arm set and case roster on every route, and exact input
  types. It reports deterministic per-route block counts and deletion distances
  for direct pairwise contrasts under pair-specific carryover.
- `evolve verify three-arm-order plan.json` prints the sorted JSON report. It
  exits 0 when every route tolerates the declared whole-case losses, 1 otherwise,
  and 2 for malformed input or a read error.
- Library and command contracts cover the reference distance examples, all 1,296
  four-block sequences over six arm permutations, route scope, strict numeric
  types, malformed rows, duplicate keys, and missing files. See
  [three-arm order](docs/three-arm-order.md).

No interpreter source files were added. The workspace remains a Rust-only
command surface, with no new external crate dependencies.
