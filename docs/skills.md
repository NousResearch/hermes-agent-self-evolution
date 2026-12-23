# Skill evaluation reference

[Quick start](../README.md#evolve-a-skill) · [API example](../examples/README.md) · [Provider configuration](models.md)

Run `python -m evolution.skills.evolve_skill --help` for the full option list. Paths below are relative to the checkout root.

`--skill` takes a skill name (searched in the hermes-agent `skills/` and
`optional-skills/` trees, then `$HERMES_HOME/skills`) or a path to a
`SKILL.md` / skill directory.

## Choose the evaluation data

- `--eval-source golden --dataset-path PATH` loads saved examples. [Audit the splits](dataset.md) before using them.
- `--eval-source synthetic` asks a model to write examples. `--dataset-model` defaults to the judge model. The judge defaults to `--eval-model`. Record when the same model writes and grades examples.
  Give variants of one scenario the same `group` string, not a shared category.
  The builder links declared families before removing near-duplicates, so even
  a discarded example can connect two groups. Missing, null or blank groups
  declare no family; other non-string values fail generation. A model can omit
  or mislabel relationships. Inspect saved groups before claiming transfer:
  a clean overlap audit alone cannot establish independent examples.
- `--eval-source sessiondb --allow-session-data` can expose session text to providers and write local artifacts. Use only approved data. [Session sources, ranking and provenance](import.md). The separate external importer requires `--model` for scoring.

Use `--eval-model` for the task and `--optimizer-model` for reflection. Use provider-qualified [LiteLLM model strings](https://docs.litellm.ai/docs/providers). For an explicit endpoint, pass the key **variable name** with `--api-key-env`, never a secret on the command line. See [routing, served model checks and cache controls](models.md).

## What a run does

1. Builds a train/val/holdout dataset (`synthetic`, `sessiondb`, or `golden`).
2. Installs the skill body as the instructions of a DSPy module and runs
   **GEPA** (default) or **MIPROv2** (`--optimizer mipro`) on it. Fitness is
   an LLM judge scoring each response against the example's rubric, and its
   written feedback is what GEPA reflects on (`--metric heuristic` is a free,
   much weaker keyword-overlap proxy). GEPA's proposals are checked against the
   size, growth and content-retention limits below as they're made, and
   repaired or discarded when they break them.
3. Validates the reassembled `SKILL.md` (frontmatter + evolved body).
4. Scores baseline and evolved skill on the held-out examples and runs a
   paired permutation test. The run only counts as **improved** when the gain is
   positive *and* significant (p < 0.05) — a 5-example holdout needs a clean
   sweep to get there, so grow the dataset to make smaller gains detectable.
   For grouped data, each conversation gets one vote (its mean score), not
   one per turn. After dataset construction, `--apply` skips optimization if
   even a clean sweep cannot reach significance. Dataset generation or mining
   may already have used model calls. Omit `--apply` to explore anyway; the
   same warning appears but the run continues. Five votes are a minimum,
   not a guarantee that a real gain will be detected.
   Repeated normalized tasks and overlapping conversation
   groups are rejected. Before optimization, the CLI warns about pairs of tasks across splits
   with token-set Jaccard similarity ≥ 0.90. Check these for repeated requests before trusting
   a gain. Similar wording can mean opposite things, so the warning never moves or drops rows.
   `near_duplicate_pairs_by_split` in completed run metrics counts pairs, not individual tasks.
   A zero count does not rule out paraphrases. Keep a fresh holdout for each independent claim;
   reusing it to select among runs invalidates the nominal significance.
   An incomplete holdout gives no verdict and [records where it stopped](#incomplete-holdouts). For non-streaming Chat Completions,
   the skill pipeline requires an explicit `finish_reason: "stop"` on the
   returned message, even if its text parses. A heuristic run cannot `--apply`.
   Significant keyword gains record `proxy_gain` and exit 3, not `improved`:
   adding words like “decimal sum” can raise overlap while breaking a numeric-only
   contract. A judge score is also not ground truth.
5. Writes `baseline_skill.md`, `evolved_skill.md`, `skill.diff`, `metrics.json`
   and the optimizer logs to `output/<skill>/<timestamp>/`. With
   `--record-holdout` the run also writes `holdout_evidence.jsonl` there
   (see [Holdout evidence and offline replay](#holdout-evidence-and-offline-replay)).
   `--apply`
   can overwrite the source `SKILL.md`, and only for an improved run.
   If evaluation fails or runs out of budget after a proposal exists,
   `evolved_skill.md` contains the baseline and `skill.diff` is empty.
   Inspect `evolved_candidate.md` and `candidate.diff` for the unverified
   proposal. Always check `metrics.json` for the verdict before using an edit.
   `elapsed_seconds` measures from dataset construction through the run's
   verdict or stop, excluding initial setup and any later `--apply` write.
   `optimization_seconds` measures optimizer setup and compilation only, when
   completed. Older completed runs stored only this shorter interval in
   `elapsed_seconds`; don't compare those values as total run times.

`metrics.json` breaks down `lm_budget.calls` by role in `lm_budget.calls_by_stage`.
`before_run` separates prior charges on a reused factory. The other entries
cover dataset construction, optimization, lesson probes and holdout scoring.
An empty entry means the stage used no calls; skipped stages are absent.
These are shared budget charges (including cache hits), not HTTP attempts,
tokens or dollars. Refused calls are counted separately in `refused_calls`.
Use a dedicated factory per concurrent run to keep the breakdown attributable.

### What `--iterations` limits

For GEPA, `--iterations N` allows at most `N × (train + val)` logical GEPA slots. With no
validation rows it is `N × train`. GEPA stops early unless one whole iteration still
fits: two minibatches of 3 plus a full validation. Merges fit in the same reserve. Up to
one iteration may go unused; the limit is never raised for you.

The smallest useful limit is `2 × val + 6` (`2 × train + 6` without validation rows):
validate the baseline, then test one edit. Below that the CLI exits 1 before
optimization and names the `--iterations` value to use. A synthetic or mined dataset has
already been built and saved by then, so reuse it with `--eval-source golden`.

`gepa_budget` in `metrics.json` keeps these counts apart:

- `evaluations_charged`: logical cases GEPA charged, including tasks that failed before
  scoring. This is what the limit covers. It is `null` if the search stopped before the
  baseline finished. After an error it leaves out the unfinished batch.
- `metric_calls.scoring` and `metric_calls.feedback`: metric calls actually started.
  GEPA scores each reflected case again for feedback, outside the limit.
- `metric_calls.raised`: how many of those calls raised an error.

The cap is not on physical attempts. DSPy can resubmit slow examples, so a single
logical slot can start multiple tasks. Metric counts are snapshots at reporting time;
late completions can add calls. None of these counters measures provider spending. Reflection, lesson probes and the holdout are also outside
this limit; use `--max-lm-calls` to cap model calls. MIPROv2 ignores `--iterations`.

By default DSPy may start a case a second time when it runs past 120 seconds, and both copies
spend model calls. `--cap-task-starts` starts each search case once, waits for it, and adds
`task_starts` to `gepa_budget`. LM retries, adapter fallbacks, reflection and the holdout are
not task starts. A stuck case then waits for its request timeout instead of a second copy.
Run concurrent searches in separate processes: DSPy clears a shared progress-bar registry,
which can interrupt another evaluator in the same process even with progress display disabled.

| Exit code | Meaning |
|-----------|---------|
| 0 | Successful dry run, or improved: passed every constraint and significantly beat the baseline |
| 1 | Error (skill not found, bad arguments, provider failure, or lesson probe measurement failure) |
| 2 | Command-line usage error |
| 3 | No deployable improvement: unchanged, failed constraints, gain not significant, or a [protected-row veto](#protect-behavior-that-already-works) |
| 4 | Skipped: need ≥2 train and ≥1 holdout row; `--apply` also needs ≥5 independent holdout votes at α=0.05; protected categories need their minimum units |
| 5 | Model call or wall-time budget exhausted |

`python -m evolution.core.dataset_builder audit PATH` exits nonzero for repeated
skill tasks even within one split. `repeated_tasks` gives one-based positions
in the loaded splits, not source line numbers. The optimizer ignores case and
punctuation around words when identifying repeats. If different answers share
one visible task, include the missing evidence or remove the ambiguity; changing
case IDs alone cannot distinguish the inputs.

### Protect behavior that already works

The significance test asks whether the edit helps on average. It can pass while
the edit breaks tasks the original skill handled. To refuse such edits, name the
holdout categories that must not lose a passing row:

```bash
python -m evolution.skills.evolve_skill --skill my-skill \
  --eval-source golden --dataset-path datasets/skills/my-skill \
  --optimizer-model PROVIDER/MODEL --eval-model PROVIDER/MODEL --apply \
  --protect-category safety --protect-category billing \
  --protect-pass-threshold 0.7 --protect-min-units 5
```

All three options are required together. There are no defaults: choose the
categories, threshold and minimum before seeing holdout results. The Python API
takes `protected_categories`, `protected_pass_threshold` and
`protected_min_units`. Categories match the rows' `category` exactly.

- **Pass:** the row scores at or above the threshold.
- **Veto:** any protected row passes before the edit and fails after it. Rows are
  checked one by one, so gains elsewhere in the same `group` cannot hide a loss.
- **Coverage:** each category needs the minimum number of independent units
  (conversation groups or ungrouped rows) with at least one protected row the
  original skill passes. Rows it already fails cannot reveal a loss.

If the holdout has too few units in a category, the run stops before optimization,
with or without `--apply`, and exits 4. Building the dataset may already have
used model calls. If too few units pass, or a protected row breaks, a significant
gain is recorded as `protected_veto` and exits 3; the source skill is not
written. A gain that was not significant stays `not_improved`.

The check reuses the holdout scores: no extra calls, redraws or changes to the
scores and p-value. `metrics.json` adds `protected_holdout`:

| Field | Meaning |
| --- | --- |
| `verdict` | `passed`, `regression`, `insufficient_coverage`, or `not_evaluated` if the run stopped before the check. A regression is reported even when coverage is also short |
| `pass_threshold`, `min_units` | The rule used |
| `dataset_digest` | SHA-256 over all loaded train, validation and holdout rows, in order |
| `categories` | Row and unit counts, passing rows and units before the edit, and broken rows |
| `rows` | Per protected row: content reference, one-based holdout position, category and pass/fail for each arm |

A row reference excludes the group label because inferred labels can depend on
row order. The dataset digest still covers grouping and order. The audit stores no task text, rubric or case ID, but plain hashes of
short or guessable tasks can be matched by guessing. Category names are saved
as given; do not put secrets in them.

`passed` means no loss was observed, not that none exists. With one draw per row,
a noisy judge near the threshold can block a harmless edit or miss a real loss.
Losses in unnamed categories do not block; compare `baseline_scores` with
`evolved_scores` to find them.

### Incomplete holdouts

The first failed or refused holdout call ends scoring. `metrics.json` then adds
`holdout_failure`:

| Field | Meaning |
| --- | --- |
| `arm` | `baseline` or `evolved` skill |
| `case` | One-based position in the loaded holdout split, not a source line number |
| `arm_position` | `1` if this arm ran first on the case, `2` if the other arm had already finished it |
| `phase` | `response` (running the skill) or `grading` (scoring its answer) |
| `timed_out` | Whether a timeout caused the error. `failure_type` alone cannot say: DSPy reports a read timeout and a refused connection as `LMTransportError` |

A budget stop records the same location with `timed_out: false`, including when
`--max-wall-seconds` ran out. Calls that recovered on retry are not listed.
The record holds no exception message, task text or case ID, and the raised
`EvolutionError` does not chain the provider's exception. For provider detail,
reproduce the case directly.

This locates one failure. It does not compare failure rates between arms: later
cases never ran. Do not drop the case and score the rest, since an edit
that makes responses slower can cause its own timeouts.

### Observed token usage

`metrics.json` → `lm_budget.observed_usage` reports DSPy usage by role, including
usage returned before a failure. `entries` counts nonempty usage records, not
requests. Each token sum has its own coverage count: `cache_read_tokens: 0`
with `cache_read_tokens_entries: 1` means one explicit zero. A missing field
means no observation. Cache reads and writes are part of `prompt_tokens`.

These are partial observations, **not a bill**. Replayed responses and fresh
responses without usage can both have no entry. DSPy may combine several
candidates into one entry, even when some lack usage. Do not infer request
counts, complete coverage, or provider charges from these sums.

### Literal answers without a model judge

For tasks with one canonical answer, use `--eval-source golden --metric exact`.
The default judge rejects golden datasets containing `exact:` or `json:` labels
in any split before inference. Separate prose rubrics from these contracts;
do not remove the prefixes to bypass the check. An empty `judge` field does
not change an exact label. Combining a nonempty `judge` with an `exact:` or
`json:` answer in the same row is rejected at load time, with file and line.
Exact runs cannot `--apply`.
Every split must label `expected_behavior` as `exact:<answer>` (e.g. `exact:43`)
or `json:<object>` (e.g. `json:{"path":"demo.txt","offset":1}`). JSON compares
keys and typed values, not formatting or key order. Arrays remain ordered. Reject
duplicate keys, non-integer numbers and surrounding prose. Invalid labels abort;
nonblank malformed responses score zero. No tools are executed. This measures
an explicit argument contract, not runtime equivalence under tool defaults.

For `exact:` labels:
The scorer strips surrounding whitespace only: `43.0` does not match `43`.
This is not a numerical equivalence test. No judge requests; generation and
reflection still use models. GEPA receives mismatch feedback without the literal
label. This is not a secrecy boundary: use only shareable training examples.
`--apply` remains disabled for this mode. Check labels independently; passing
one fixed dataset does not establish generalization.

## Holdout evidence and offline replay

`metrics.json` records per-example scores, unit ratios and p-values, but not
the responses or judge feedback behind them. `--record-holdout` (default off)
additionally writes `holdout_evidence.jsonl` next to `metrics.json` (owner-only
on POSIX). Python callers must opt in by keyword with `record_holdout=True`.
Replay reconstructs independent votes from conversation groups and rejects
inconsistent vote assignments. The evidence contains one row
per holdout example and arm with the task reference and text, the rubric, the
full example fields (category, difficulty, source and any case ID), the
full agent response, the judge dimensions and feedback (or the heuristic/exact
score detail), the task/judge model IDs, the inference-unit ID and which arm
ran first. A header row pins the schema version, fitness, seed, significance
alpha, trial ID, skill hashes and the full model description, including any
`--served-*-model` pins. When `--protect-category` is used, the header also
pins the protected rule and the dataset digest the audit reports.

**Data boundary:** responses and judge feedback can contain sensitive text,
especially for session-derived tasks. The file is local-only; the pipeline
never uploads it. Review it before sharing a run directory, and treat it like
the session data it may quote. Recording is capped at 8 MiB per run; when the
cap is hit, recording stops, the live verdict still stands, and
`metrics.json` → `holdout_evidence.complete` is `false`.

Replay a recorded run offline (no model calls, no API keys):

```sh
python -m evolution.skills.holdout_replay output/<skill>/<timestamp>/
python -m evolution.skills.holdout_replay output/<skill>/<timestamp>/ --json
```

Replay recomputes every score through the same fitness code path as the live
run (`make_skill_metric` and the shared holdout aggregation): judge dimensions
are replayed from the record instead of re-asking a judge, while heuristic and
exact scores are recomputed from the recorded responses. It then reproduces
the per-example scores, unit means, averages, improvement, p-value, arm order
and status, and compares them with `metrics.json`. For a run with protected
categories, replay also re-derives the protected audit from the recorded rows
and the recomputed exact scores — row references, pass flags, per-category
counts and the verdict — and reproduces a `protected_veto` status; an audit
that no longer matches the evidence is refused.

| Exit code | Meaning |
|-----------|---------|
| 0 | The recorded verdict reproduces exactly from the evidence |
| 1 | Refused: missing, incomplete, tampered or inconsistent evidence |
| 3 | Intact evidence recomputes to a different verdict than `metrics.json` |

Tamper checks: `metrics.json` stores the evidence file's SHA-256, byte count
and row count; each row stores its response's SHA-256; replay re-draws the arm
order from the recorded seed and re-scores every response. An altered score,
a deleted row or a truncated response is refused even if the file digest is
rewritten, because the recomputed score, row coverage or response hash no
longer matches. Replay is an integrity check on the recorded verdict, not
independent evidence that the judge was right: a fabricated but internally
consistent record (responses, scores and digests rewritten together) cannot be
detected without the original run.

## Before applying an edit

The default skill limits are 15,000 characters and 20% growth. The checks protect at least 80% of tracked commands, flags, paths and code spans, at least half the body, and marked warning lines. For `Warning`, `Important`, `Caution`, `Incident` and `Never`, the guard follows wrapped text through the end of the warning sentence, including numbered list items. It tolerates rewrapping and equivalent bullet changes, but rejects deleting a warning or extending an unfinished rule with an exception. This literal check does not detect contradictions in a separate sentence. The candidate must have valid frontmatter, a nonempty body and no nested header. These checks cannot establish that the remaining prose still means the same thing.

`--run-tests` runs the target repository tests with the evolved skill in a disposable clone of HEAD. The skill must match a tracked file. Only use trusted repositories: this is not a sandbox. Tests may never exercise the skill's meaning. See [lesson probes](probes.md) for behavioral checks.

## File-tool replication

**Four demonstrations did not improve file argument accuracy on either modern
route tested.** On the 12 existing `tests.skills.check_file_contract.transfer()`
requests, the same `BASE` vs `DEMOS` comparison gave:

| Nous API model | JSON matches (base → demos) | Prompt tokens | Output tokens | Reported USD |
| --- | --- | --- | --- | --- |
| `anthropic/claude-opus-5.5` | 11 → 11 | 1,356 → 3,744 | 480 → 346 | 0.015024 → 0.021896 |
| `openai/gpt-6.3-astra` | 11 → 11 | 1,006 → 2,638 | 252 → 258 | 0.018128 → 0.031424 |

At `e130f22`, send each prompt as system and the request as user, no tools,
medium reasoning, 1,536 output cap, one draw per arm. Alternate the first arm
in two-row blocks. All 48 responses stopped normally, with zero reported cache
reads/writes. The only structural miss in every arm was explicit `offset: 1`
for the first 17 lines. Keep this a miss under the omit-unspecified contract.
Separately, replaying the arguments on a controlled fixture through Hermes
`read_file` and `search_files` returned the requested lines or matches in all
48 cases. Compact sorted string comparison alone scored Opus 0 → 3 and Astra
3 → 3: it rewards serialization even when behavior does not change.

The earlier 2 → 6 JSON result on Qwen 2.5 3B (`9a861b2`) is historical, not
an estimate for current agents. The original script uses a different local
transport and generation settings. This small replication compares prompts
within each route, not vendors, native tool selection or end-to-end tasks.

## Historical judge calibration

The historical `tests.skills.check_judge_calibration` control used 32 judgments through the DSPy judge with caching off. DSPy adapter fallbacks
can issue additional requests. On Qwen 2.5 3B Instruct, both the correct sum and
an off-by-one answer received maximum correctness on all 16 inputs. Exact scoring
accepted 16/16 correct strings and 0/16 distractors. Synthetic arithmetic only;
this is not an estimate for other judges or open-ended tasks.
