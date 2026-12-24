# Is the edited skill better than no skill at all?

A large gain over a weak skill can still finish below no skill or a handwritten one. This optional check compares the final results of all four. It changes nothing in the skill evolution command; applying an edit does not call it.

```bash
evolve verify matched-baselines results.json --plan plan.json --plan-sha256 DIGEST --gate metrics.json
```

1. Run skill evolution **without** applying its edit. Keep its `metrics.json`.
2. Choose fresh tasks and write `plan.json`. Record its SHA-256 before scoring.
3. Score every arm on every task and variant with the same runner, settings and grader. This costs four passes. The command makes no external calls.
4. Run the command above with the digest recorded in step 2.

```json
{"tasks_sha256": "<64 hex>", "grader_sha256": "<64 hex>", "settings_sha256": "<64 hex>", "gate_sha256": "<64 hex of metrics.json>",
 "arms": {"candidate": "<evolved_sha256>", "current": "<baseline_sha256>", "handwritten": "<64 hex>", "absent": null},
 "scenarios": {"rename-file": ["short", "long"], "undo": ["only"]}}
```

`results.json` holds `tasks_sha256`, `grader_sha256` and `rows`, one per arm, task and variant in any order:

```json
{"task": "undo", "variant": "only", "arm": "absent", "artifact_sha256": null, "settings_sha256": "<64 hex>", "passed": true}
```

Skill digests cover the stripped body, as in `metrics.json`. The handwritten skill must differ from the other two. `absent` means no skill was loaded, not an empty or neutral one. Use `passed: null` when a run gave no score.

A scenario counts only when all its variants pass. The candidate must complete strictly more scenarios than **each** other arm. The report lists scenarios gained and lost, plus `plan_sha256`, `results_sha256` and `gate_sha256`.

| Exit | Decision | Meaning |
|---|---|---|
| 0 | `clears` | Beats all three, and the existing gate said `improved` |
| 1 | `hold` | Ties or loses to an arm, or the existing gate refused it. A refusal comes first, even with unscored rows |
| 1 | `unknown` | Some row has no score, and the existing gate said `improved` |
| 2 | none | Dropped, repeated or extra rows; another skill, settings, grader or gate report; malformed, non-finite or contradictory input |

Duplicate JSON keys and non-finite numbers (`NaN`, `Infinity`, overflowing decimals) are refused even in fields this command does not read.

## Charge what each solved scenario costs (optional)

One more solved scenario can cost many times more. Freeze this in the plan before scoring:

```json
"costs": {"model": "m", "provider": "p", "uses": 20, "unsolved_cost": null}
```

- `uses`: how often this panel's amount of work will be done with the skill. Teaching is charged once, the panel `uses` times.
- Every row adds `receipts`, one per request, including failures and retries: `{"id": "r1", "models": ["m"], "provider": "p", "prompt": 100, "output": 5, "cost": 0.02, "cache": {"cached_tokens": 70}}`. Only an unscored row may have none.
- `results.json` adds `"teaching": {"candidate": [...], "current": [], "handwritten": []}` with the requests that made each skill, including rejected drafts. A teacher may use another model. An empty list treats that skill as already paid for; the candidate's cannot be empty.

Use one currency. `cost` is the billed amount, so cache reads, writes and misses are already in it. An arm that reports no cost is refused.

With `unsolved_cost: null`, a candidate that costs more per solved scenario than any other arm holds. That rule can refuse a skill that is worth its price on hard tasks, and favours arms that skip them. If you know what finishing an unsolved scenario costs, freeze that price instead: the arms are then compared on spend plus that price per unsolved scenario. `pays_from_unsolved_cost` gives the price from which the candidate is no dearer than each arm. Choose the rule before scoring. Ties pass.

Costs can only add a `hold`. The four arms must still pass every check above. Wrong answers and abstentions count the same. Missing receipts cannot be detected. Unequal cache warm-up between arms shifts the bill; compare `cached` with `prompt`. Totals from one panel have sampling error, so repeat a close result.

## Separate recoveries from regressions (optional)

A skill can fix some scenarios and break as many others. A single old run cannot show which changes are luck. Decide before scoring to run the **current** skill once more on the same tasks, then add `--old-repeat repeat.json`. This costs one more pass. The file has the fields of `results.json` without `teaching`, and holds only `current` rows. With `costs`, its rows need their own receipts.

The report gains `old_repeat`. It never changes the decision or the exit code.

- `recovered`: `scenarios` failed in both old runs and passed with the edit. `noise` counts those that passed in just one old run and failed with the edit.
- `regressed`: `scenarios` passed in both old runs and failed with the edit. `noise` counts those that failed in just one old run and passed with the edit.
- `excess` is the scenario count minus half of `noise`. Recovered minus regressed excess is the net gain over the average old run.
- `beyond_noise` means `p_value` is below 0.05. If the edit changes nothing, each of the three runs is equally likely to be the odd one out, so the new run should be it one time in three.

`beyond_noise: false` is not evidence of safety. Fewer than three changed scenarios can never reach it, so read the `regressed` names too. The two questions are tested separately, without correction. Tasks must not share luck within a run: copied scores, or tasks run in one session, count as extra evidence and cause false alarms. Group them as below. Without receipts, a copy of the first old run cannot be told from a real repeat; it hides all noise. Run the repeat under the same conditions as the other arms, and never pick one repeat out of several.

### Tasks that share luck

If some tasks can pass or fail together in one run, name their group in the plan before scoring. Give every task one group; a task on its own gets its own name:

```json
"groups": {"rename-file": "files", "move-file": "files", "undo": "undo"}
```

`p_value` and `beyond_noise` then swap the three runs of a whole group at once instead of task by task. A group counts by its changed tasks, so a large one weighs more. Everything else in the report stays the same, and without `--old-repeat` groups have no effect. Two fields are added:

- `informative_groups`: groups where swapping the runs would change the count.
- `smallest_p_value`: the lowest `p_value` these scores could give. If it is 0.05 or more, the panel cannot show a change. At least three informative groups are needed.

Groups must be independent of each other. Splitting tasks that share luck, or an outage that hits one whole run, still causes false alarms. When unsure, use larger groups: that is safe but finds less. The test asks whether the edit changed anything on this roster, not whether the gain carries over to new tasks.

## What the existing gate must show

A recorded refusal always stands, including one from a run that stopped before it had a candidate. A `no_change` run has no edit to compare, so its plan is refused.

`improved` needs support from the same `metrics.json`, or the command exits 2:

- `judge` or `exact` fitness, and no recorded failure.
- All five standard constraints present, and every listed constraint passed.
- Means and p-value that match the saved scores when recomputed, with a gain and p < 0.05.
- If protected rows were requested: no lost row, enough coverage, and rows and counts that agree with the scores.

Use the same revision of this repository for both commands, since the p-value is recomputed with the shared exact paired permutation test.

## Limits

Clearing is not a significance test: one extra scenario is enough. It is also not permission to apply. Digests show that the files agree, not that the runs happened as declared. Someone who edits `metrics.json` consistently before pinning it can still pass. Deleting the whole `protected_holdout` block looks the same as a run that never requested it, and grouped rows do not record which unit they belong to. Pin the file as soon as the run ends.
