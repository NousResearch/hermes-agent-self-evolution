# Two-stage sealed code-repair verifier (experimental, offline)

A bounded verifier layer for issue #118: sealed hidden evaluation, an
adaptive-vs-frozen comparison, patch/revert traces and a replayable rejection
cache around **one fixture tool bug**. The mutation loop itself stays in
#116; this module only decides whether a proposed repair generalizes. No
model, keys, network or GPU are used. Candidates are trusted, scripted
patches; this is a replay contract, not a hostile-code sandbox.

## Why two sealed sets

The closed #128 prototype scored both arms on the same sealed checks that
selected the winner. Because the frozen arm never adopts a patch, that
comparison could not report a negative gain, and a patch that memorized the
selection set looked perfect. This implementation adds a **second, disjoint
sealed confirmation set**, scored exactly once after the search is frozen:

- **Visible checks** (public, in the manifest): reproduction cases the bug
  fails plus preservation cases it already passes. A repair must fix the
  former without breaking the latter.
- **Selection set** (sealed): used during search. Feedback may name case ids
  and obligations; adaptive overfitting to this set is expected and is exactly
  what stage two must catch.
- **Confirmation set** (sealed, disjoint): never opened before freeze. Its
  content must not appear in the manifest, workspace, candidates, trace or
  cache before freeze; a leak scan enforces this.

## Commands

```
python -m evolution.code.verified_search --seed 2026                 # general repair: accept (exit 0)
python -m evolution.code.verified_search --roster overfit --seed 2026  # memorizer: reject (exit 1)
python -m evolution.code.verified_search --budget 1                  # exhausted search (exit 3)
```

The CLI seals a deterministic grid, searches the scripted roster in a temp
workspace, freezes the winner, confirms once, replays the verdict and prints
JSON. `--salt <64-hex>` makes the seal reproducible for demos. Library flow:

```python
from evolution.code import verified_search as vs
manifest, sealed = vs.seal(seed=2026)            # sealed file lives outside the workspace
report = vs.search(manifest, sealed, workspace, candidates, budget=20000)
frozen = vs.freeze(manifest, sealed, report, workspace)
verdict = vs.confirm(manifest, sealed, frozen, report, workspace, candidates, store=receipts)
vs.replay(verdict, manifest, sealed, frozen, report, workspace, candidates, store=receipts)
```

Exit codes: `0` accept, `1` rejected by policy, `2` integrity failure,
`3` inconclusive search.

## Guarantees

- **Commitments.** The manifest carries only
  `sha256(salt || tag || canonical(cases))` and counts for each sealed set.
  Opening verifies both commitments, the manifest binding, the grader-source
  digest and the fixture digest; a changed grader or target invalidates seals.
- **Disjointness.** Visible, selection and confirmation are pairwise disjoint
  by case id *and* by input content, and together partition the declared
  universe. Overlap fails closed even if an attacker recomputes commitments.
- **Leak scan.** Before freeze, no confirmation case id or content may appear
  in the manifest, workspace, candidate sources, trace or cache.
- **Patch/revert trace.** Every apply/revert is hash-chained with content
  hashes; `replay_patches` re-applies the whole trace on a fresh workspace and
  requires the exact recorded hashes and a final baseline state.
- **Rejection cache.** Keyed by `patch_sha256:contract`; a repeat patch skips
  checks (cache hit). `replay_cache` re-runs every cached rejection and refuses
  a changed reason or contract.
- **One-shot confirmation.** A `0600` receipt reserves the freeze before the
  first confirmation check. Interruption leaves the freeze consumed, not
  eligible for another attempt. Only a completed receipt permits replay.
  Keep the store outside the workspace, which must contain only `tool.py`
  with the exact UTF-8 baseline bytes (LF). Candidate bytes, including CRLF,
  and ordered IDs through the first survivor are checked on replay.
- **Fail-closed gates.** Acceptance requires: the full visible suite passes on
  the winner, every confirmation case passes, zero regressions versus the
  frozen baseline, a strictly positive delta, and a confirmation set that
  actually distinguishes the arms. Budget exhaustion, an uninformative
  confirmation set, or a missing winner are rejected, never accepted.
- **Independent replay.** `replay` checks the verdict self-hash and receipt,
  recomputes from raw inputs and requires byte-identical output.

## Distinguishing evidence (seed 2026, demo salt `00…01`)

- General repair: search rejects `noop` and `always_end` on visible checks and
  `edge_only` on selection (one cache hit on its duplicate), then accepts
  `general`. Confirmation: adaptive 115/115, frozen 56/115, delta 0.513043,
  0 regressions, 59 improvements.
- Memorizer (`--roster overfit`): passes every visible and selection check and
  wins stage one — a single sealed set would accept it. Confirmation: 59 cases
  fail, adaptive 56/115 equals frozen 56/115, delta 0.0, **reject**. This is the
  #128 gap, reproduced and closed offline.

## Fixture choice and protocol sensitivity

The target is `window(total, width, start)`, a stand-in for a Hermes tool that
computes a visible list slice, with a right-edge off-by-one
(`min(total - 1, …)` instead of `min(total, …)`). It was chosen because the bug
is real but bounded, correct behavior is a trusted pure reference, and the
case grid is cheap to score offline. **This is a protocol demonstration, not a
claim about a specific Hermes tool bug.** Pointing the verifier at a real
`tools/*.py` target is protocol-sensitive: the target, its visible reproduction
checks and the case universe need maintainer buy-in. Issues #162/#182 already
cover mutation-loop work on hermes-agent tools; this module deliberately stays
a verifier layer and does not collide with them.

## Deviations from #128 and scope limits

- Adds the disjoint confirmation set and one-shot receipt (the review gap).
- No curriculum from failed attempts yet; rejections are cached and replayable
  but not fed back into a proposer.
- No mutation engine: candidates are scripted/recorded patches, so results are
  reproducible without an LLM. Wiring a proposer is #116's job.
- Candidates execute in-process with a restricted builtins mapping. Trusted
  fixtures only; there is no isolation proof and no hostile-code sandbox.

## Limitations

- The workspace, sealed file and receipt store are trusted host artifacts. The
  verifier binds responses by declared hash; it cannot prove a patch came from
  an isolated runner. Keep sealed files and receipts out of candidate reach.
- Seeds and salts are deterministic; whoever chooses them chooses the split.
  Fix the seed before looking at candidates, as in the arXiv harness.
- The leak scan is substring-based over canonical JSON; it is drift detection,
  not a semantic information-flow proof.
- Selection feedback may include case details by design (it is the adaptive
  set). Only the confirmation set is held untouched until freeze.
- The confirmation universe is a public integer grid; treat it as a smoke test
  of the protocol, not a fresh private holdout.

See `docs/gates.md` (arXiv sealed harness) and `docs/code-search.md` (verified
counterexample-guided synthesis) for the neighboring layers.