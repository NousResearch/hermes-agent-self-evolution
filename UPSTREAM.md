# Upstream tracking

The current recorded upstream snapshot is
`576d6645291` (2026-12-29). The previous recorded snapshot was
`dd4883ff7ce4`.

## Recorded delta

- `dd4883ff7ce4..576d6645291` is **ported** (`576d66452913de22a5fae50978bd38a80ae03bd8`; 5 upstream commits: 3 carry Rust contract coverage, `a7160a7` is N/A in Rust because it changes upstream's Python checkout runner, and `576d664` is docs-only; pending execution checks):
  - `6b95c4b`: detect reference edits outside a declared task boundary (`hermes-evolve-verification::reference_scope`, type-sensitive flat-scalar comparisons, hold precedence and count-only reports, 5 contract tests in `reference_scope_contracts`, and `docs/gates.md` updated).
  - `1e68e90` and `b273dac`: probe required top-level JSON field omissions (`hermes-evolve-verification::grader_controls`, exact source-preserving omissions, semantic good-object matching, specific invalid-input refusals, 6 cross-platform contract tests in `grader_field_controls_contracts`, one end-to-end case in `grader_controls_contracts`, and `docs/content-placebo.md` updated).
  - `a7160a7`: keep temporary grading reports under the plugin directory and preserve checkout-root evidence files in the documented checkout runner. The Python-only script remains absent from this pure-Rust workspace; `repair_outcome` consumes already collected receipts.
  - `576d664`: document restoration limits after interrupted grading and the disposable-checkout procedure in `docs/gates.md`.

- `f2f35d5e4248..dd4883ff7ce4` is **verified** (`dd4883ff7ce44082244befda8897108f16343e2f`; 2 upstream commits, fully ported in pure Rust):
  - `3f009d0`: detect order-only shortcuts in selection benchmarks (`hermes-evolve-verification::selection_order`, positional hit, reversed-hit, trivial/nontrivial counts, and exact-rational expected shuffled hits via `BigRational` + `fsum`, 13 contract tests in `selection_order_contracts`, 6 unit tests in `selection_order`, and `docs/content-placebo.md` updated).
  - `dd4883f`: keep an interrupted experiment locked while its command or background descendants still run (`hermes-evolve-verification::attempt_ledger`, kernel `flock` descriptor inheritance via `close_without_unlock`, 12 contract tests in `attempt_ledger_contracts`).

- `e121778b..f2f35d5e4248` is **verified** as PR #589
  (`f2f35d5e4248`, `f2f35d5e4248820b092d25c17641792577e57f65`; 1 upstream Python
  verification module and `docs/gates.md` updated, fully ported in pure Rust):
  - PR #589: prioritize pytest failures from changed source lines without
    dropping selected tests
    (`evolution/verification/changed_first.py` ported in
    `hermes-evolve-instruments::changed_first`, keeping exact Python
    `PurePosixPath` normalization, `crate::pyjson::python_str_repr` quoting,
    bounded 16 MiB symlink-refusing `read_bounded_bytes` line-map loading, and
    stable changed-line tier ordering without dropping selected tests; 33
    contract tests in `instruments_contracts`; `docs/gates.md` records the
    ordering and limits).
- Previous delta `da63a240..e121778b6f94` is **verified** as PR #588
  (`e121778b6f94`, `e121778b6f9458d1f13b8bbe64453b513321b885`; 1 first-parent
  PR merge, 2 commits total; 1 upstream Python verification module, 1 test
  suite, `docs/edit-effect.md`, and `README.md` added/updated, fully ported
  in pure Rust):
  - PR #588 (`57387fa`): compare skill edits against a repeat baseline and an
    unrelated no-op edit (`evolution/verification/edit_effect.py` ported in
    `hermes-evolve-verification::edit_effect` and
    `evolve verify edit-effect results.json --plan plan.json --texts texts.json --plan-sha256 DIGEST [--replay report.json]`,
    enforcing pre-allocation streaming bounded tokenization and JSON node/row
    cardinality limits, exact Python `str.casefold()` and `re` `\w` parity
    via `hermes_evolve_instruments::{push_python_casefold, is_python_word}`,
    Python-compatible `SequenceMatcher` word diffs, exact `BigInt`/`BigRational`
    sign-test and loss-bound arithmetic, symlink/reparse-point hardened
    `util::read_bounded`, `docs/edit-effect.md`, `README.md`, and 29 contract
    tests in `edit_effect_contracts`).
- Previous delta `4748e8a2..da63a24021cf` is **verified** as PR #587
  (`da63a24021cf`, `da63a24021cf8ecbb1638c4d531aa3c39727e2f8`; 1 first-parent
  PR merge, 2 commits total; 1 upstream Python verification module, 1 test
  suite, `docs/budget-quality.md`, and `README.md` added/updated, fully
  ported in pure Rust):
  - PR #587 (`0cfd6b0`): require paired cost and quality evidence on every
    model with receipt replay (`evolution/verification/budget_quality.py`
    ported in `hermes-evolve-verification::budget_quality` and
    `evolve verify budget-quality results.json --plan plan.json --plan-sha256 DIGEST [--replay report.json]`,
    enforcing bounded model/family/cell counts, exact `BigRational` cost and
    binomial-tail `loss_bound` checks, decimal-marker provenance checks on
    both CLI and library `compare` entry points, eager finite settled-cost
    validation before `unknown`, Windows reparse-point hardened
    `util::read_bounded`, `docs/budget-quality.md`, `README.md`, and 21
    contract tests in `budget_quality_contracts`).
- Previous delta `dbd89ed4..4748e8a2d916` is **verified** as PR #586
  (`4748e8a2d916`, `4748e8a2d916bc74dcf6c260238f3b7e561f1425`; 1 first-parent
  PR merge, 4 commits total; 2 upstream Python modules and 1 doc updated,
  fully ported in pure Rust):
  - PR #586 (`fe7c101`, `b742691`, `3e2958a`): skip archived, vendor, and
    dependency folders (`EXCLUDED_SKILL_DIRS`, 17 entries, matched by
    `is_excluded_skill_dir`) in skill lookups, shadowed-lookup
    `resolution_report` entries, and visible-only `iter_skill_files` scans,
    and sort shadowed-lookup candidates by component-wise `Path` order
    matching `find_skill` (`evolution/skills/skill_module.py` and
    `evolution/monitor/library.py` ported in
    `hermes-evolve-text::frontmatter`, `hermes-evolve-optimize::skill_module`,
    and `hermes-evolve-report::library::inventory`, updating
    `docs/monitors.md` and adding regression contracts in
    `frontmatter_and_constraints`, `optimize_contracts`, and
    `report_contracts`).
- Previous delta `8b50bda5..dbd89ed4cfb8` is **verified** as PR #585
  (`dbd89ed4cfb8`, `dbd89ed4cfb882be2d8758e06ae9341c53df2e12`; 1 first-parent
  PR merge, 2 commits total; 1 upstream Python verification module extended,
  fully ported in pure Rust):
  - PR #585 (`0f2428c`): group correlated scenarios in the optional old-repeat
    test (`evolution/verification/matched_baselines.py` ported in
    `hermes-evolve-verification::matched_baselines::grouped` and
    `evolve verify matched-baselines --old-repeat PATH`, accepting and
    validating an optional `groups` object covering every planned task with
    non-empty names, computing exact `BigInt` DP and `BigRational` group-level
    relabelling p-values, `beyond_noise`, `informative_groups`, and
    `smallest_p_value` on both sides without changing pass/hold decisions or
    effect when `--old-repeat` is absent, updating `docs/matched-baselines.md`,
    and porting all 8 grouped-repeat contracts in `matched_baselines_contracts`).
- Previous delta `0fba5599..8b50bda597c4` is **verified** as PR #583
  (`8b50bda597c4`, `8b50bda597c456488ab297996360e6141b0366b4`; 1 first-parent
  PR merge, 2 commits total; 1 upstream Python verification module extended,
  fully ported in pure Rust):
  - PR #583 (`71d2b56`): report skill recoveries and regressions against a
    repeat of the current skill (`evolution/verification/matched_baselines.py`
    ported in `hermes-evolve-verification::matched_baselines` and
    `evolve verify matched-baselines --old-repeat PATH`, computing exact
    recoveries, regressions, excess counts, and exact `BigRational` one-sided
    binomial tail p-values against the repeat baseline, validating repeat
    digests, complete current-arm roster, and independent receipt IDs against
    both panel and `results["teaching"]` receipts without altering the pass/hold
    decision or panel costs, updating `docs/matched-baselines.md`, and adding
    full contract coverage in `matched_baselines_contracts`).
- Previous delta `aa79534d..0fba5599f263` is **verified** as PR #582
  (`0fba5599f263`, `0fba5599f26386aa5b842f24589015728224374c`; 1 first-parent
  PR merge, 2 commits total; 1 upstream Python verification module extended,
  fully ported in pure Rust):
  - PR #582 (`d649c9c`): compare matched skill baselines by cost per solved
    scenario (`evolution/verification/matched_baselines.py` ported in
    `hermes-evolve-verification::matched_baselines`, with optional frozen
    `costs` contract in plans, per-row `receipts` and `teaching` validation
    with unique receipt IDs, exact `BigRational` decimal arithmetic matching
    Python `Fraction(str(value))` for teaching amortization over `uses`,
    per-solved ratios, break-even `pays_from_unsolved_cost`, nullable cache
    totals, refusal/veto precedence, unscored-row `unknown` handling,
    `docs/matched-baselines.md` updated, and all 28 contract tests including
    31 malformed-cost refusal cases in `matched_baselines_contracts`).
- Previous delta `c1a3312b..aa79534d6dbd` is **verified** as PRs #579-#580
  (`aa79534d6dbd`, `aa79534d6dbd5da538096be53edbf29ce5bdfd25`; 2 first-parent
  PR merges, 4 commits total; 2 upstream Python verification modules added,
  both ported in pure Rust):
  - PR #579 (`50850c1`): modeled compaction input cost gate with complete
    request coverage (`evolution/verification/compaction_cost.py` ported in
    `hermes-evolve-verification::compaction_cost` and
    `evolve verify compaction-cost`, with linear-time offset-based
    multi-member gzip decoding in `hermes-evolve-factory::gzip`, symlink-free
    regular-file opening, bounded decompression cap, constant-time SHA-256
    digest binding, exact Python scalar and numeric key parity without `i64`
    saturation aliasing, and 22 contract tests in
    `compaction_cost_contracts`).
  - PR #580 (`a3f3323`): paired compaction trial summary and decision
    coverage verification (`evolution/verification/compaction_coverage.py`
    ported in `hermes-evolve-verification::compaction_coverage`, with 5
    contract tests in `compaction_coverage_contracts`).
  - `docs/gates.md` documents both compaction verification gates.
- Previous delta `aad05158..04bb6eda8112` is **verified** as PRs #570-#574 and #576-#577
  (`04bb6eda8112`, `04bb6eda811214decc8a70ebbaff632aa3796079`; 7 first-parent
  PR merges, 14 commits total; 2 upstream Python modules added, 4 runtime
  Python modules extended, and 1 grading script extended, all ported in Rust):
  - PR #570 (`6f029c29`): reporting confirmation label sensitivity with
    explicit bounds when unresolved, plus explicit file lock unlock
    (`docs/content-placebo.md` gained the "Check how many wrong labels a
    result can survive" section; `evolution/verification/label_sensitivity.py`
    reads a campaign recorded under `campaign.json`,
    `learned-selection.json` or `shared-confirmation.json`, uses the
    campaign's own origins, retry rule and cutoff, and reports the smallest
    number of recorded pass/fail labels in any arm that would undo a
    supported confirmation as `changes` with one `example` set, or explicit
    `at_least` and `at_most` bounds when the search stops, with exit 0 for
    an exact number, 1 without one and 2 for refusal; the Rust port mirrors
    it in `hermes-evolve-verification::label_sensitivity` and
    `evolve verify label-sensitivity DIR DIGEST`, ports every upstream case
    in `label_sensitivity_contracts`, and makes every acquired file lock
    unlock explicitly through `verification::util::FileLock` before its
    descriptor closes, reworking the `attempt_ledger` and
    `shared_confirmation` lock paths through it with a dedicated unlock
    regression; `exposed_commands` forwards the command through the CLI).
  - PR #571 (`635c8298`): bounding the label-sensitivity search
    (`evolution/verification/label_sensitivity.py` replaces subset-sum work
    budgets with a grid-rounded bounded-width beam search and adds an exact
    unrounded allocation fallback for small unresolved panels; the Rust
    port mirrors it in `hermes-evolve-verification::label_sensitivity` with
    `SensitivityOptions` width and grid knobs and the exact small-panel
    fallback, and ports every updated upstream case in
    `label_sensitivity_contracts`).
  - PR #572 (`2b23e6a`): checking whether the pooled gain hides a family
    that got worse (`docs/content-placebo.md` gained the "Check whether the
    gain hides a family that got worse" section;
    `evolution/verification/group_regressions.py` recomputes each family's
    own gain over `absent` one family at a time and reports
    `worse_than_no_skill`, `fewer_passes_than_no_skill` and
    `worse_if_retries_count_against` with exit 0, 1 or 2; the Rust port
    mirrors it in `hermes-evolve-verification::group_regressions` and
    `evolve verify group-regressions DIR DIGEST`, and ports every upstream
    case in `group_regressions_contracts`; `exposed_commands` forwards the
    command through the CLI).
  - PR #573 (`747e896`): recording routing identities and checking
    provenance before scoring saved predictions
    (`evolution/routing/selectors.py` requires the identity fields
    `order --collect` writes (`dataset`, `catalog`, `arm`, `model`) to agree
    across matched rows, refuses a digest for another split or listing and
    mixed arms or models, and reports `dataset_bound` in the replay report;
    `evolution/routing/cli.py` exposes the replay; the Rust port mirrors it
    in `hermes-evolve-routing::selectors::PredictionsSelector` and
    `evolve routing evaluate --predictions PATH [--split NAME]`, ports the
    upstream regressions in `routing_contracts`, and adds
    `routing_evaluate_scores_and_screens_recorded_predictions` to
    `exposed_commands`).
  - PR #574 (`20c991f`): showing skipped tests in repair outcomes and
    paired grading reports (`evolution/verification/repair_outcome.py` and
    `scripts/grade_git_pair.py` count required tests skipped in setup per
    run; the Rust port mirrors it in
    `hermes-evolve-verification::repair_outcome::compare_observed` and
    `grade_git_pair_observed` reporting the `skipped` field, with the
    upstream cases ported to `verification_contracts`).
  - PR #576 (`17612cd`): requiring named critical tests to run before
    crediting a repair, opt-in (`evolution/verification/repair_outcome.py`
    accepts an optional `require_observed` list of distinct node IDs from
    `required` and reports `unobserved` counts that hold the repair;
    `scripts/grade_git_pair.py` accepts repeated `--require-observed NODEID`
    arguments and refuses an ID missing from any run's collection; the
    Rust port mirrors it in
    `hermes-evolve-verification::repair_outcome::compare_observed` and
    `grade_git_pair_observed` behind the `evolve verify repair-outcome`
    panel key, with the upstream cases ported to `verification_contracts`).
  - PR #577 (`04bb6eda8112`): refusing stale lesson-probe reports when no
    probe sidecar ran (`evolution/skills/lesson_probes.py` refuses an
    existing `--report` file with exit 2 without modifying it when no
    probes ran, and fails closed on metadata inspection errors; the Rust
    port mirrors it in `cli::commands::run_lesson_probes` and ports the
    missing-sidecar matrix to `cli_contracts`).
- `56a9b2a6..aad05158a609` is **verified** as PR #569 (`0f3c68a`,
  `aad05158a6093c5c1dab2bfe5f6070c8664a7058`; 1 commit, 1 upstream Python
  module and its verification documentation extended, 1 Python contract
  module added, all ported in Rust):
  - PR #569 (`0f3c68a`): reporting campaign runs and request bounds across
    snapshots and retries (`docs/content-placebo.md` gained the "Count what
    the campaigns used" section;
    `evolution/verification/campaign_usage.py` loads campaigns pinned by
    `campaign.json`, `learned-selection.json` or
    `shared-confirmation.json`, reads every existing ledger through the
    rival-confirmation reader, counts every recorded start once by run ID,
    ignores copied runs while refusing copies that disagree unless one copy
    lacks a saved outcome, totals known requests and bounds unfinished runs
    by `max_requests`, counts distinct confirmation histories by exact
    event prefix, and reports `campaigns`, `total`,
    `copied_runs_not_added`, `confirmations_started` and `within_declared`
    with exit 0, 1 or 2; the Rust port mirrors it in
    `hermes-evolve-verification::campaign_usage` and
    `evolve verify campaign-usage DIR DIGEST [DIR DIGEST ...]`;
    `campaign_usage_contracts` ports every upstream case plus symlink
    refusals for the contract, ledger and campaign folder; `exposed_commands`
    forwards the command through the CLI).
- `01f07fd7..56a9b2a6` is **verified** as PR #568 (`56a9b2a6`,
  `56a9b2a6ff8920c082319e3366a8b304a5ec6a22`; 1 commit, 1 upstream Python
  module and its verification documentation extended, 1 Python contract
  module added, all ported in Rust):
  - PR #568 (`73e9aa36`): applying a predeclared shared promotion cutoff
    across a campaign's ledgers (`docs/content-placebo.md` gained the
    "Applying the shared cutoff" section;
    `evolution/verification/shared_confirmation.py` binds every campaign
    ledger to a pinned `shared-confirmation.json` contract, validates its
    exact keys and `promotion_attempts`, checks the exact `1 / 2^n` minimum
    p value against the exact `1 / (20 * attempts)` cutoff, locks a campaign
    folder while re-checking existing ledger headers, exposes `check`, `new`,
    `run`, `select` and `confirm`, and reports `decision`, `reasons`,
    `against`, `against_if_retries_count_against`, `cutoff` and
    `contract_sha256`; the Rust port mirrors it in
    `hermes-evolve-verification::shared_confirmation` and
    `evolve verify shared-confirmation check, new, run, select and confirm`;
    `shared_confirmation_contracts` ports every upstream case plus symlink
    refusals for the contract and campaign folder, and a no-stray-lock
    contract; `exposed_commands` forwards the command through the CLI).
- `f6a2aa65..01f07fd7` is **verified** as PR #567 (`01f07fd7`,
  `01f07fd70a33bd85baaf9c17ab08755cf5e2250c`; 1 commit, 1 upstream Python
  module and its verification documentation extended, 1 Python contract
  module added, all ported in Rust):
  - PR #567 (`6b405de`, merge `01f07fd`): accounting for repeated promotion
    attempts in power planning
    (`docs/content-placebo.md` gained the "If you will confirm more than
    once" section;
    `hermes-evolve-verification::power_ceiling` accepts
    `--promotion-attempts M` from 1 to 10000, divides the 0.05 cutoff by the
    declared attempts as an exact fraction, reports the tightened mean-null
    ceiling and origins needed, reports the sign-flip null reachable by the
    shipped scorer at that cutoff, and leaves the default report unchanged;
    `power_ceiling_contracts` remains the base contract suite, while
    `promotion_attempts_contracts` covers the unchanged default, one-attempt
    equivalence, exact integer arithmetic, the documented sizes, both mean
    and flip edges, the sampling limit above 24 unequal magnitudes, ties,
    sibling counting, shared-error behaviour, same-candidate ceilings, the
    null sharing does not repair, unusable counts, validator ordering, and
    the no-write contract).
- `a808462a..f6a2aa65` is **verified** as PRs #565-#566 (`f6a2aa654a14`,
  `f6a2aa654a14d83ae70d91b8e9c460beb1dcd84e`; 2 commits, 1 upstream Python
  module added and 1 extended, both ported in Rust):
  - PR #565 (`5de8947`, merge `2d37a61`): binding declared grader helpers to
    campaign checks
    (`docs/content-placebo.md` gained the helper bullet and the helper limits
    in the grader-controls paragraph;
    `hermes-evolve-verification::grader_controls` accepts repeated
    `--helper FILE` arguments, records the absolute path and SHA-256 digest of
    the grader and every declared helper in a `files` object, validates every
    such path with `ensure_no_symlink_components` and a bounded regular-file
    read, refuses a change during the controls run, and makes `check_report`
    refuse a report whose recorded file changed or moved;
    `grader_controls_contracts` covers changed, removed and edited helpers,
    files recorded only when named, a helper edited while the controls run,
    and symlinked helpers).
  - PR #566 (`a5fe0f2`, merge `f6a2aa6`): estimating skill confirmation power
    by independent origin
    (`docs/content-placebo.md` gained the "Check the number of origins before
    paying for runs" section;
    `hermes-evolve-verification::power_ceiling` computes the exact mean-null
    power limit and the origins needed for a steady gain, reports the separate
    sign-flip null, refuses gains or losses outside whole points from 1 to
    100, and exposes `evolve verify power-ceiling DIR --campaign-sha256
    DIGEST --gain-points N [--max-loss-points N]`; `power_ceiling_contracts`
    covers the known origin counts, exact integer arithmetic, the too-few and
    sufficient origin boundaries, sibling counting, both nulls, the shipped
    flip rule, declared losses, unusable requests, and the no-write contract).
- `d87b23c..a808462a` is **verified** as PR #564 (`a808462aca12`,
  `a808462aca12b6d7af75af762cdd56d77e9df43f`; 1 commit, 2 upstream Python
  modules ported in Rust):
  - PR #564 (`a808462a`): checking skill graders before paid runs and
    opt-in learned-only screening with matched controls
    (`docs/content-placebo.md` gained the "Check the grader before paying
    for runs" and "Selecting without control runs" sections;
    `hermes-evolve-verification::grader_controls` validates per-task
    good/bad answer controls, generates row-drop and neighbour-swap edits,
    runs a pinned grader once per answer with the task and variant as its
    last arguments and the answer on standard input, refuses a crash or
    timeout instead of counting it as a failed answer, and refuses a stage
    report that is held, incomplete, or about another task set or grader;
    `hermes-evolve-verification::learned_selection` pins
    `learned-selection.json` by SHA-256, rebinds each rival's selection
    ledger to the contract digest, requires every rival to share the three
    control artifacts, ranks rivals by the learned arm's exact pass rate
    over the declared origin units, and shows no scores while any learned
    row is unscored; `hermes-evolve-verification::rival_confirmation`
    accepts an optional `grader_controls` object in the pinned
    `campaign.json`, requires a digest-matched passing report for both
    stages, and lets `select` and `confirm` use an injected ranker so
    learned-only screening reuses the ordinary campaign checks;
    `evolve verify grader-controls` and `evolve verify learned-selection`
    expose both checks).
- `f60cf0c..d87b23c3` is **verified** as PR #563 (`d87b23c3799`,
  `d87b23c379900d0d43ee1198bb75c860544e1ad3`; 1 commit, 2 upstream Python
  modules ported in Rust):
  - PR #563 (`d87b23c3`): keeping related skill families together by
    declared origin
    (`docs/content-placebo.md` gained the "Record where families come from"
    section;
    `hermes-evolve-verification::content_placebo::compare_gains` accepts
    declared origin groups, scores the gain and the sign-flip test over
    equally weighted units of one or more families instead of single
    families, applies the same grouping to the retry worst-case check, and
    reports the `independent_units` count;
    `hermes-evolve-verification::rival_confirmation` reads an optional
    `origins` object from the pinned `campaign.json`, refuses it unless it
    labels exactly every family of both stage panels, every family any rival
    learned from and every matched task with distinct lowercase origin
    names, refuses an origin shared between learning or matched baselines,
    selection and confirmation, groups stage-panel families that share an
    origin directly or through another family into one unit, and refuses a
    stage with fewer than five units; every subcommand notes on standard
    error when no origins are recorded, `check` reports the per-stage unit
    counts, and the selection and confirmation reports carry the unit count
    behind their scores).
- `56eeb76..f60cf0c3` is **verified** as PR #562 (`f60cf0c3ed1a`,
  `f60cf0c3ed1ae081205ac6e1df14fb9cb2eefaa2`; 1 commit, 1 upstream Python
  module ported in Rust):
  - PR #562 (`f60cf0c3`): selecting learned skills separately from
    fresh-family confirmation
    (`docs/content-placebo.md` gained the "Choosing between several learned
    skills" section;
    `hermes-evolve-verification::content_placebo::compare_gains` now carries
    the exact unrounded rational gain over each control out of the report
    while every displayed `gain_points` still rounds to two decimals;
    `hermes-evolve-verification::rival_confirmation` reads a pinned
    `campaign.json`, validates strict lowercase rival folder names, refuses
    symbolic links and oversized files, replays every outcome-free check on
    an all-unfinished panel before anything is spent, requires per-stage
    plans pinned by digest that set `attempt_ledger` and whose matched
    report cleared, enforces shared stage panels, settings and limits across
    rivals and stages, requires distinct learned skills and disjoint stage
    families, tasks and task-set digests, refuses run IDs recorded in two
    ledgers, ranks rivals by the smallest exact gain over the three controls
    with ties going to the rival listed first, writes `selection.json`
    atomically with exclusive creation, opens only the winner's confirmation
    ledger, and requires the selection record to follow from the selection
    ledgers on confirmation; `evolve verify rival-confirmation
    check|select|confirm DIR --campaign-sha256 DIGEST` drives all three
    stages with exit 0 for `ready`, `selected` and `content_supported`,
    1 for `hold` and `unknown`, and 2 for refusals).
- `026ffd0..56eeb76` is **verified** as PRs #560-#561 (`56eeb7650341`,
  `56eeb76503412532f30421f22c9b743fd70acdd4`; 4 commits, 2 upstream Python
  modules ported in Rust):
  - PR #560 (`4925ece`): learned-text placebo comparison
    (`docs/content-placebo.md` added to match upstream;
    `hermes-evolve-verification::content_placebo` compares the learned skill
    against an unrelated text of equal length, a one-line reminder and no
    skill over at least five fresh task families, enforcing stripped text
    bodies with pinned digests, 2% byte and word matching, key-term and
    eight-word-overlap checks, one-line reminder bounds, run-ID and
    task-set non-reuse against the matched panel, per-arm run and retry
    accounting, and one-sided family-permutation contrasts requiring
    `min_gain_points` with p < 0.05, counted against retried rows in the
    worst case; `evolve verify content-placebo` pins every input digest and
    exits 0 only for `content_supported`).
  - PR #561 (`56eeb76`): pre-launch attempt recording and retry
    reconciliation
    (`hermes-evolve-verification::attempt_ledger` adds `new`, `run` and
    `results`: an append-only newline-acknowledged JSONL ledger with an
    exclusive-create header, per-cell advisory locks via std
    `File::lock`/`try_lock`, crash-safe truncation of half-written lines,
    and a start line written before the launched command runs, so crashes
    and unusable output leave unfinished `{"run", "passed": null}` attempts
    that consume the attempt limit; the scorer requires the ledger exactly
    when the plan sets `attempt_ledger`, refuses results that omit, add,
    move or change any recorded run, and reports `unfinished_attempts` with
    lower-bound request totals; `evolve verify attempt-ledger` drives the
    recorder and `--attempts` reconciles it during scoring).
- `6201305..026ffd0` is **verified** as PR #558 (`026ffd0624c2`,
  `026ffd0624c2da494c383b632d2b2c8e258fa9f8`; 2 commits):
  - PR #558 (`53a41b8`): fail-closed three-run repair grading
    (`docs/gates.md` updated to match upstream;
    `hermes-evolve-verification::repair_outcome::grade_git_pair` added to grade
    candidates against their collected inventories, require matching sorted
    collection and execution inventories in all three runs, and require an
    ordinary held control with identical per-node outcomes before credit;
    Python-only `scripts/grade_git_pair.py` is not present in this pure-Rust
    workspace).
- `b104513..6201305` is **verified** as PR #557 (`62013052c3c2`,
  `62013052c3c23d5044c22789f0560cac4b147826`; 2 commits):
  - PR #557 (`8ed0f21`): local bytecode invalidation for repair grading
    including tracked symlink aliases (`docs/gates.md` updated to match
    upstream; `hermes-evolve-verification::repair_sources` extended to detect
    `.py` symlink aliases resolving to declared targets and map their
    `__pycache__`, legacy `.pyc`, and redirected `PYTHONPYCACHEPREFIX`
    bytecode entries back to the target row, while continuing to reject
    non-target symlinks; Python-only `scripts/grade_git_pair.py` is N/A in
    this pure-Rust workspace).
- `60405ef..b104513` is **verified** as PRs #553-#554 (`b104513ace9e`,
  `b104513ace9e59cf4fd897c9d1aa099581ac21c6`; 4 commits, 2 upstream Python
  modules ported in Rust):
  - PR #553 (`f32b7ce`): declared edit interaction planning
    (`interaction_plan`, `evolve verify interaction-plan`, and the
    "Which edits must be tested together?" section of `docs/gates.md`)
    computing each requirement's smallest sufficient build by backward
    dependency projection over declared footprints, with `"unknown"` and
    `"shared-budget"` full-build forcing, optional `guard` applicability
    checks, minimal build subsets grouped in first-appearance order, and
    strict exit-2 rejection of malformed or undeclared declarations in
    `hermes-evolve-verification`.
  - PR #554 (`ba3b969`): single-line search-replace planning (`replace_plan`,
    `evolve verify replace-plan`) deriving conservative line-numbered
    footprints for exact, unique anchors with a per-line 64-text bound, a
    `.txt`/`.md`-only whole-file-validation opt-in that refuses `\r`, `\n`
    and `\\`, guard sites and write sites from exact single-anchor counts,
    and unknown edits cascading into `interaction_plan` in
    `hermes-evolve-verification`.
- `21e46df..60405ef` is **verified** as PRs #550-#552 (`60405efee539`,
  `60405efee539e99edd97c68655c4d38ddca25023`; 7 commits, 0 Python files added):
  - PR #550 (`ff6bf3e`, `7c531f7`): selector-transcript hindsight ceiling
    (`transcript_ceiling`) computing exact harm frontiers, component-decomposed
    group frontiers with certified lower/upper brackets when state caps trigger,
    iterative container encoding, and strict mapping-order preservation
    (`preserve_order`) in `hermes-evolve-verification`.
  - PR #551 (`a6d307e`): matched proposal-queue replay without granting
    statistical clearance (`queue_outcome`, `evolve verify queue-outcome`, and
    `docs/queue-outcome.md`) enforcing pinned plan/label SHA-256 digests,
    strict duplicate/non-finite JSON refusal, workflow-clustered confidence
    intervals, and harm-veto checks in `hermes-evolve-verification`.
  - PR #552 (`3520443`): exact queue-order sensitivity under matched check
    budgets (`queue_order`, `--order-weights`) evaluating weighted random
    arrival permutations and worst/best-case order bounds in
    `hermes-evolve-verification`.
- Previous delta `5fb6294..21e46df` is **verified** as PRs #546-#549 (`21e46df2318c`,
  `21e46df2318c4633b0c6fc21455b5fc063813c7f`; 15 commits, 0 Python files added):
  - PR #546 (`7570fb2`, `6323c35`, `5a1001c`): two-stage sealed code-repair
    verifier (`verified_search`) with deterministic source-to-program binding,
    pre-freeze leak scanning across JSON and Python tuple spellings, one-shot
    confirmation reservation, and deterministic trace/cache replay in
    `hermes-evolve-code`.
  - PR #547 (`37ecafe`, `3603dc9`, `f112629`, `6961096`): opt-in holdout
    evidence recording (`--record-holdout`, pre-write byte-cap enforcement,
    newline-only splitting) and offline verdict replay (`evolve holdout-replay`)
    reconstructing conversation votes in `hermes-evolve-pipeline` and
    `hermes-evolve-cli`.
  - PR #548 (`e0e2418`, `40185b5`) & PR #549 (`21e46df`, `4125e77`): complete
    HTTP framing verification across loopback and HTTPS transports (strict
    repeated `Transfer-Encoding` and `Content-Length` checks, whitespace
    normalization, deadline accounting for final framing waits, and preserving
    observed post-`[DONE]` usage charges in both rows and receipts while failing
    closed on truncated streams) in `hermes-evolve-continuation`,
    `hermes-evolve-http`, and `hermes-evolve-cli`.
- Previous delta `cb7d94c..5fb6294` is **verified** as PR #545 (`5fb6294e27a4`,
  `5fb6294e27a40bba2cfc45192a57cda75c165b0e`; 2 commits, 0 Python files added):
  - PR #545 (`f0f2d77`): matched-baseline four-arm skill outcome comparison
    (`candidate`, `current`, `handwritten`, `absent`) against pinned plans and
    verified `metrics.json` skill gate reports (`matched_baselines`,
    `skill_gate_report`, `matched-baselines` CLI subcommand, and
    `docs/matched-baselines.md`) in `hermes-evolve-verification`.
- Previous delta `3bbd448..cb7d94c` is **verified** as PRs #537-#544 (`cb7d94cda0b0`,
  `cb7d94cda0b0e7cb1ad095a45f8ef166880b7172`; 14 commits, 0 Python files added):
  - PR #537 (`83e400b`): required variant rosters, per-row `variant`, strict
    parsing, split roster multiset revalidation, complete-scenario tracking,
    and complete-scenario gate controls in `hermes-evolve-targets`.
  - PR #538 (`aae657b`): exact rational/integer half and full scenario change
    counting (`two_condition_tail`) in `hermes-evolve-targets::gate`.
  - PR #539 (`ec342e2`): retain viable GEPA winners and recover complete
    scenarios from scored validation subscores in `hermes-evolve-targets`.
  - PR #540 (`5618404`): count bounded grouped validation tails in primitive
    integer units (bounded DP budget `<= 100_000`) in `hermes-evolve-targets::gate`.
  - PR #541 (`312bfda`, `1e4aeb7`): preserve numbered and wrapped skill
    warnings, accept lossless warning reflows, and enforce disjoint warning
    occurrences with an `O(n log n)` prefix-doubling suffix-array sentence-start
    index in `hermes-evolve-text::constraints`.
  - PR #542 (`54deb97`): reconsider variant candidates against validation
    alternatives inside the target CLI gate (`gate_with_repick`) with fresh
    rescoring in `hermes-evolve-targets`.
  - PR #543 (`d4dd1e6`, `2a14294`): deterministic alphabetical tie-breaking and
    oversized-term skipping in `TermFeedbackProposer`, plus atomic staged
    output publication (`candidate.txt` before final `report.json` marker) with
    explicit `incomplete` save-failure reporting in `hermes-evolve-targets`.
  - PR #544 (`1e20993`): preserve user-authored baseline `Covers:` clauses by
    anchoring `TermFeedbackProposer` tail edits after `suite.target.text` in
    `hermes-evolve-targets::search`.
- Previous delta `4ad5bb0..3bbd448` is **verified** as PR #536 (`3bbd448f23ba`,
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
