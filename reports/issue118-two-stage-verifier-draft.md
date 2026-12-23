<!--
Sanitized contribution draft for issue #118 (two-stage sealed code-repair verifier).
Submitter-fill fields are marked TODO. Nothing here has been posted to GitHub.
Replace the AI-assistance disclosure and the `Closes #` placeholder before any submission.
-->

# Two-stage sealed code-repair verifier (#118 verifier layer)

## Summary

Adds a bounded, offline verifier layer around one fixture tool bug, addressing
the verifier/fitness items of #118 without touching the mutation loop (#116):

- `evolution/code/verified_search.py` — seal / search / freeze / confirm / replay.
- `evolution/code/repair_trace.py` — hash-chained patch/revert trace + replayable rejection cache.
- `evolution/code/repair_fixture.py` — one fixture tool bug, trusted reference, scripted candidates.
- `tests/test_two_stage_repair.py` — deterministic offline tests.
- `docs/verified-repair.md`, plus `docs/gates.md` / `docs/code-search.md` cross-links.

## The gap this closes

The closed #128 prototype scored both arms on the same sealed checks that
selected the winner, so the reported gain could never be negative and a patch
that memorized the selection set looked perfect. This adds a **second, disjoint
sealed confirmation set**, scored exactly once after the search is frozen, with
a one-shot receipt. Disjointness, commitments, a pre-freeze leak scan, trace and
cache replay, and fail-closed gates are all enforced and tested.

## Distinguishing evidence (offline, seeded, no LLM)

Fixture: `window(total, width, start)` with a right-edge off-by-one. Seed 2026,
demo salt `00…01`, check-call budget 20000.

- General repair: search rejects `noop`/`always_end` on visible checks and
  `edge_only` on selection (one cache hit on its duplicate), accepts `general`.
  Confirmation: adaptive 115/115, frozen 56/115, delta 0.513043, 0 regressions.
- Memorizer (`--roster overfit`): passes every visible and selection check and
  wins stage one — a single sealed set would accept it. Confirmation: 59 cases
  fail, adaptive 56/115 == frozen 56/115, delta 0.0, **reject**.

This is the #128 review gap, reproduced and closed offline. Negative result
(the memorizer rejection) is reported explicitly.

## Validation

- New offline tests: `31 passed` on Python 3.10, 3.12 and 3.14.
- Full offline suite (current branch):
  - Python 3.10: `3 failed, 1051 passed, 42 skipped`.
  - Python 3.12: `4 failed, 1076 passed, 16 skipped`.
  - Python 3.14: `4 failed, 1076 passed, 16 skipped`.
  - The failures (`test_candidate.py::test_pytest_observes_candidate_not_source`,
    `test_int_bridge.py::test_cpython_runner_accepts_annotations_without_lean`,
    `test_environment_parity.py::test_preflight_checks_actual_shell_scratch_not_just_python`,
    and on 3.12/3.14 also `test_grade_git_pair.py::test_installed_pytest_plugins_load_like_the_checkouts_own_runner`)
    were re-run at the base commit `fb6d752` on each version and fail there too —
    pre-existing, environment-related (Lean toolchain / shell-scratch / installed-plugin
    assumptions), not caused by this change. This change is purely additive (new modules + docs).
- `ruff check --select=E9,F63,F7,F82` on the new files: All checks passed.
- pre-commit (ruff-check, merge-conflict, large-files): Passed.
- No model calls, no API keys, no GPU, no training, no network at test time.

## Model IDs / budgets / exclusions

- No model is invoked. Candidates are scripted/recorded patches.
- Search budget is a check-call budget (default 20000); exhaustion fails closed.
- Excluded from scope: mutation engine (#116), residue-driven curriculum,
  real `tools/*.py` targets (protocol-sensitive; needs maintainer buy-in).

## Positioning / non-collision

Verifier layer only. #162/#182 cover mutation-loop work on hermes-agent tools;
this module does not collide with them. The fixture target is a protocol
demonstration, not a claim about a specific Hermes tool bug; pointing it at a
real tool needs maintainer agreement.

## AI assistance disclosure

TODO(submitter): describe AI assistance used, per repository policy.

Closes #<!-- TODO: issue number -->