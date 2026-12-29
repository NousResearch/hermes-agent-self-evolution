# Tool-description and prompt-section evolution (`evolution/targets`)

This package evolves one text component, either a tool description or a system-prompt section, against a frozen decision suite. A candidate ships only through a fail-closed gate.

```
python -m evolution.targets.cli evolution/targets/examples/search_files_tool.json --seed 0 --out runs/sf0
python -m evolution.targets.cli SUITE.json --from-source ../hermes-agent/tools/file_tools.py:SEARCH_FILES_SCHEMA
python -m evolution.targets.cli SUITE.json --mode live --task-model "${EVAL_MODEL:?}" --reflection-model "${OPTIMIZER_MODEL:?}"
```

Exit codes: `0` improved (writes `candidate.txt`), `1` no deployable improvement, `2` invalid suite or incomplete evaluation. Each completed run with a fresh `--out` directory writes `report.json` and `gepa/gepa.log`. The CLI never writes into hermes-agent.

## Objective contract (`contract.py`)
- A suite contains the target (`kind`, `label`, baseline `text`, `max_chars`, `max_growth`, `protected` literal phrases), a closed label set with a frozen card per label, at least one fixed handwritten alternative, and examples with exactly one gold label each.
- The score is exact label match. There is no judge in the loop. A policy abstention (`__none__`) or an unknown label scores 0. The label `__none__` is reserved for abstentions. Use a distinct label such as `none_of_the_above` for an explicit negative option.
- Splits are deterministic and group-aware (main's `split_examples`). Requests with no explicit group are grouped by their normalized text, and train/val/test are asserted disjoint by group and by normalized request. A normalized request assigned to different groups (including explicit versus absent) invalidates the suite even within one partition. Otherwise an identical win relabeled as five sessions can turn a one-sided paired p of 0.5 into 0.03125. A suite with an empty split, a leak, a missing alternative, an undeclared gold label, or a protected pattern absent from the baseline is rejected.

## Search (`search.py`)
- Search calls `gepa.optimize` (the engine behind `dspy.GEPA`) through a custom `GEPAAdapter`, using the supported `max_metric_calls` budget with an explicit seed and run_dir, and `raise_on_exception=True`. No other optimizer runs as a fallback. `max_steps`, used in #86, does not exist in this API.
- The adapter's `propose_new_texts` is the constraint-aware proposer. It runs the same `target_problems` check the gate uses: budget, growth, protected literal phrases, and main's `code_span_retention`.
  - Offline: `TermFeedbackProposer` is deterministic. It appends terms that recur in at least 2 missed **train** requests and drops added terms that caused false positives. Baseline prose is never removed.
  - Live: `LMProposer` uses a reflection `dspy.LM` with one repair round. If the repair still fails, the parent text is kept.
- Policies:
  - `LexicalPolicy` (offline proxy): length-normalized IDF overlap between the request and each card. Ties abstain.
  - `DSPyPolicy` (live): `dspy.Predict` picks a label. Transport errors raise `PolicyError`.

## Gate (`gate.py`)
1. A `PolicyError` anywhere aborts the run with exit 2. A missing answer is never scored as zero.
2. The evolved text must differ from the baseline and pass the constraints.
3. Validation and test average within independent groups before comparing arms. Group averages stay exact rationals through validation selection, test comparisons and the paired permutation test; only reported summaries round to floats. A validation loss leaves test untouched. Selection uses **val** only, among baseline, the fixed alternatives and the evolved text. On a tie, the baseline wins first, then the alternatives.
4. The frozen choice is scored on the disjoint **test** split. To ship, it needs all of the following:
   - a strictly higher mean than the baseline, every alternative, and both constant-label controls.
     `control:majority` picks the most frequent training label by row as before.
     `control:group_majority` gives each training group one vote split among its labels
     in proportion to their frequency. Both break training ties alphabetically and use
     the same group-averaged test metric. Neither picks a label from test outcomes.
   - a paired permutation test against the baseline with p < alpha
   - a test split large enough that p < alpha is attainable

For up to 512 nonzero scenario-mean changes with two magnitudes in a 1:2 ratio, the target gate counts the exact one-sided sign-flip tail (ties included) for baseline and alternative comparisons. This includes half and full changes in two-condition groups. Earlier versions could sample this tail, so near-threshold decisions can change in either direction. For other mixed effects above the shared exact cutoff, the target gate also counts exact tails when there are at most 512 changes and the smaller of total gains and total losses, expressed in primitive integer units, times the number of changes is at most 100,000. Common rescaling and swapping arms leave this budget unchanged. Outside these limits the shared grader still applies, so sampling can remain order-sensitive. The shared verification grader is unchanged.

### Scenarios that must work in every variant

`group` marks related rows; it does not say that every row must pass. If each scenario must work in several conditions, such as an old and a new environment, declare them:

```json
"required_variants": ["old", "new"],
"examples": [
  {"id": "7-old", "group": "scenario-7", "variant": "old", "request": "In the old layout, ...", "gold": "read_file"},
  {"id": "7-new", "group": "scenario-7", "variant": "new", "request": "In the new layout, ...", "gold": "search_files"}
]
```

- Group and variant names must be strings. The train, validation and test rows together must match the declared examples, including their group assignments.
- Every group needs exactly one row per variant. Missing, unknown and repeated variants, rows without a group, and identical request text within a group invalidate the suite before search. The policy sees only the request, so it must state the condition.
- All mean-based checks above still apply. The evolved text must **also** complete strictly more scenarios (every variant correct) than the baseline and each alternative on validation and test. On test it must beat `control:complete_majority`, the constant label that completes the most training scenarios, and pass the paired test at p < alpha.
- `report.json` gains a `complete` section with shares per arm, before/after counts, the p-value, and the test groups gained and lost.
- A net gain can still ship with some scenarios lost; read `complete.lost`. A scenario omitted entirely cannot be detected.
- GEPA still searches on individual rows. Keep GEPA's winner if it beats baseline on both the mean and complete scenarios. Otherwise, reuse existing validation scores to select the highest mean that clears both checks, leaving the original winner if none qualifies. Search needs no extra decisions, but a newly eligible candidate can trigger test evaluation. `search.selected_idx` and `search.gepa_best_idx` show when they differ. The CLI gate scores the alternatives on validation first, then prefers a candidate whose search scores also beat every alternative on both checks, and scores that text afresh before deciding. If none does, the pick stands. Python callers of `run_gepa` and `gate` get the pick made against the baseline only, so it can still lose to an alternative.
- Without `required_variants`, behavior and report shape are unchanged; a stray `variant` key is ignored. Do not list repeated trials as variants.

## Live generation budgets

`--mode live --direct` uses DSPy 3.5 normalized requests (one invocation, no retries, 24 output tokens by default; set `--direct-max-tokens` explicitly to allow reasoning overhead) instead of the default predictor. Only an exact option label after trimming counts. Non-stop finishes invalidate the run even if a partial label matches. Earlier versions set temperature and length on the LM rather than the normalized request; do not assume those runs used the advertised settings. This changes the prompt and output budget, not just the transport. Do not mix decision policies within a comparison.

Live reports record the requested task and reflection models. Both decision policies and the reflection proposer require the exact expected `model` in each provider payload and a complete stop. The default strips the first routing prefix (`openai/vendor/model` expects `vendor/model`). For aliases or dated snapshots, pin the exact returned IDs up front with `--served-task-model` and `--served-reflection-model`. Missing or mismatched IDs invalidate the run (exit 2), even if GEPA catches the error internally. `verified_task_model` and `verified_reflection_model` describe payload matches, not independent proof of backend weights or fresh inference. Reflection is null when no proposal was needed.

Live proposal requests use `--reflection-max-tokens` (default 4000), independently of the decision policy and the skill optimizer's separate reflection budget. Set it before the run, e.g. `--reflection-max-tokens 8192`, if the model needs room for reasoning. The limit applies separately to each proposal and repair attempt, not to the whole run. Larger values can increase spend. `reflection_max_tokens` records the requested limit even if no proposal is needed; it is not measured usage. Keep both budgets fixed across arms and retain incomplete runs in the accounting. A short-label pilot on a legacy model is not evidence of cost or quality on modern agent workloads.

## Offline example results
Suite: 72 requests for `search_files` vs `read_file`, `terminal`, `web_search` and `write_file`. Alternatives: a handwritten rewrite and a keyword-stuffed control. `--max-metric-calls` bounds search decisions, not spend. The CLI checks the budget before model setup. Allow one baseline validation plus two minibatches and another validation for the first iteration: `2 × (validation size + min(4, training size))`. This suite needs at least `--max-metric-calls 44`. That reserves room for a proposal, not a guarantee that GEPA makes or accepts one. The Python `run_gepa` API still permits baseline-only runs. A 200-decision cap used 198/180/190/188/182 decisions respectively. Reflection and final gate decisions are separate. A single policy decision may trigger multiple LM calls via DSPy adapter fallback. Test split: 18 requests.

| seed | val base/hand/stuffed/evolved | test base/hand/stuffed/evolved/majority | p | decision |
|---|---|---|---|---|
| 0 | .39/.50/.39/.72 | .56/.50/.56/**1.00**/.67 | .0039 | improved |
| 1 | .44/.61/.61/.78 | .33/.33/.28/.39/.67 | .50 | rejected |
| 2 | .44/.61/.50/.83 | .50/.50/.61/**.94**/.56 | .0039 | improved |
| 3 | .28/.33/.28/.44 | .33/.44/.56/**.61**/.50 | .031 | improved |
| 4 | .39/.50/.50/.72 | .39/.39/.39/.67/.67 | .063 | rejected |

The search won on val in all 5 seeds but passed the test gate in only 3. That shows the val-to-test gap the gate exists to catch.

**Disclosure:** the suite was enlarged from 44 to 72 requests after a first pilot run. With 11-case val/test splits, no candidate ever separated from the baseline.

## Limitations
- The offline policy is a lexical proxy. An offline "improved" result shows that the mechanism works, not that the description helps a real model. Use `--mode live` with an actual model before proposing any source edit.
- Offline evolved texts add a `Covers:` term list. That is fine for the proxy but is not prose a human would write. The live proposer is the intended path for producing shippable text.
- Only one component is evolved per run. There is no cross-tool joint search or write-back to source (by design; `source.py` is read-only).
- There is a quirk in main's `code_span_retention`: a code span of 2 characters or fewer (`` `rg` ``) is not tracked, and its closing backtick can pair with the next span's opening one. In the example, `protected` literal phrases cover that gap. This lane does not fix it, because it lives in a shared core module.
- Significance is tested against the baseline only. Against each alternative the gate requires a strictly higher mean, and the p-values are reported but not gated on.

## Salvage disposition
- **#86**: Kept tool/prompt loaders as the idea behind AST read-only extraction (`source.py`), with the section text treated as an optimizable component. Rejected `GEPA(max_steps=…)` (unsupported) and the code-mutation/governance parts. Gap: write-back with schema-skeleton freezing.
- **#98**: Kept the report contract with explicit exit codes, holdout review, and a fixed handwritten candidate as competitor. Rejected the DummyLM-scripted Phase 3 accept decisions, the fixture-only TBLite benchmark, and the CI workflow. Gap: real benchmark adapters.
- **#162**: Kept cross-tool non-regression (every label is scored, so negatives count), constraint checks inside the proposer, and the prompt-section kind. Rejected its semantic check, which replaced main's code-span retention (both are now kept), the sandboxed code execution, and the scheduling. Gap: behavioral eval for prompt sections beyond decision contracts.
- **#210**: Kept AST loading of `*_SCHEMA` descriptions as `signature`-style components and the positive/negative selection dataset idea. Rejected its ungrouped shuffle/slice split (now main's grouped split plus a leak assertion) and "any positive gain wins" (now val selection plus test significance against baseline). Gap: a SessionDB tool-usage miner; main's importer can supply examples.
