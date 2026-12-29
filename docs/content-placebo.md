# Did the learned text help, or would any text do?

`matched-baselines` can clear a skill that works only because it adds text, or because it points at a file one line could name. This optional follow-up compares four arms: the learned skill, an unrelated text of equal length, a one-line reminder, and no skill. It changes nothing in `evolve_skill` or `matched-baselines`.

1. Run `matched-baselines` and save its output. The learned skill here must be its candidate.
2. Write the two control texts in `texts.json` as `{"learned": "...", "unrelated": "...", "reminder": "..."}`, using stripped bodies.
3. Choose fresh task families and write `plan.json`. Reusing a matched task ID or the matched task-set digest is refused. Use stable IDs across panels: renamed duplicates in a changed file and related families cannot be detected automatically. Record its SHA-256 before scoring.
4. Run every arm on every task, variant and repeat from the same starting state. Shuffle the arm order. The command makes no model calls.
5. `python -m evolution.verification content-placebo results.json --plan plan.json --plan-sha256 DIGEST --texts texts.json --matched-plan matched-plan.json --matched matched.json`

```json
{"tasks_sha256": "<64 hex>", "grader_sha256": "<64 hex>", "settings_sha256": "<64 hex>",
 "matched_sha256": "<64 hex of matched.json>", "base_sha256": "<64 hex of the starting state without any arm's text>",
 "arms": {"learned": "<64 hex>", "unrelated": "<64 hex>", "reminder": "<64 hex>", "absent": null},
 "terms": ["CONTRIBUTING.md", "changelog"], "learned_from": ["families used for learning"],
 "families": {"rename": {"rename-file": ["short", "long"]}},
 "repeats": 3, "max_requests": 20, "max_attempts": 2, "min_gain_points": 10}
```

`terms` are the words that carry the lesson. `results.json` holds `tasks_sha256`, `grader_sha256` and one row per arm, task, variant and repeat (from 0):

```json
{"arm": "absent", "task": "rename-file", "variant": "short", "repeat": 0, "attempts": [
  {"run": "unique id", "loaded": [], "base_sha256": "<64 hex>", "settings_sha256": "<64 hex>", "requests": 7, "passed": true}]}
```

`loaded` lists the digest of every skill the run could see. Record it from the request that was sent, not from the arm's name.

## Rules

- **Texts:** the unrelated text matches the learned one within 2% in bytes and words, contains no key term and shares no eight words in a row. The reminder is one line naming a key term, at most 30 words and a quarter of the learned length.
- **Runs:** each run ID is used once, loads only its arm's text, starts from the planned state and stays within the same request limit.
- **Retries:** only an attempt with no score (`null`) may be retried, up to the same limit in every arm. A scored failure is final.
- **Decision:** a task repeat counts only if all its variants pass. The learned text must beat **each** control by `min_gain_points`, with p < 0.05 in a one-sided test that treats a family as one unit. The observed gain must reach the margin; the sign-flip test is against zero, not against the margin. It assumes independent families with exchangeable arm labels under the null. Requiring all three comparisons to pass tests the joint claim for one prespecified candidate, not a search across candidates or repeated looks.

| Exit | Decision | Meaning |
|---|---|---|
| 0 | `content_supported` | Beats all three controls, even if every retried row is counted against it |
| 1 | `hold` | A gain was not shown, or `matched-baselines` did not clear |
| 1 | `unknown` | A row has no score, or the result depends on retried rows |
| 2 | none | Unmatched, contaminated, reused, over-budget or malformed evidence |

## Record every attempt

A results file written after the fact can leave out runs that crashed, were interrupted or failed before a retry. To have the producer record them, set `"attempt_ledger": true` in the plan before pinning its digest, then launch every run through the recorder:

```
python -m evolution.verification.attempt_ledger new attempts.jsonl --plan plan.json
python -m evolution.verification.attempt_ledger run attempts.jsonl --plan plan.json \
    --arm learned --task rename-file --variant short --repeat 0 -- ./run-one.sh ...
python -m evolution.verification.attempt_ledger results attempts.jsonl --plan plan.json > results.json
python -m evolution.verification content-placebo results.json ... --attempts attempts.jsonl
```

The command prints one JSON object with the attempt fields above except `run`, and nothing else, on standard output. Send logs to standard error. A valid failure is final even on nonzero exit. A reported pass on nonzero exit is unscored but retains the request count. Recorder exit 0 means saved, not passed. A retry of the same cell is refused while the recorder or its command holds the lock. The command inherits the lock descriptor so it can outlive an interrupted recorder without admitting a duplicate. Commands that close inherited descriptors can drop this protection; descendants that retain the descriptor can delay retries until they exit. Other cells remain available. Keep the adjacent `.locks` directory intact during recording; use one ledger path and stop orphaned commands before resuming. The start line is on disk before the command launches, so a killed recorder, a crash or unusable output leaves an unfinished attempt (`{"run": "...", "passed": null}`). It counts as an unscored attempt: it uses up the attempt limit, and a retried row is counted against the learned text.

- **Continue** an interrupted panel by running the remaining rows against the same ledger. `new` never overwrites one.
- **Retry** only rows without a score. The recorder refuses a second run of a scored row, or one over the limit, before launch. Retries start again from the planned base state. Work resumed from a half-finished run must report its real starting state, which the scorer refuses.
- The scorer refuses results that omit, add, move or change a recorded run, and a plan that asks for a ledger cannot be scored without it.
- The requests of unfinished attempts are unknown. `requests` is then a lower bound; `unfinished_attempts` shows for which arms.

This assumes every run goes through the recorder, one ledger is kept per plan, and the command reports honestly. A run launched outside it, a discarded ledger or an edited file with matching results is not detected. Local Unix files only (`flock`); no network drives.

## Choosing between several learned skills

Picking the best of several rivals and reporting its score on the same families overstates it: the leader is partly lucky. This optional command picks a leader on one set of families and tests only that leader on another. It changes nothing above and runs no model.

Each rival needs its own `matched-baselines` report that cleared. Give each a folder holding `matched-plan.json`, `matched.json`, `texts.json` and two plans in the format above with `"attempt_ledger": true`: `select.json` and `confirm.json`. List the rivals in `campaign.json`, then record its SHA-256 before the first run:

```json
{"rivals": [{"name": "alpha", "select_sha256": "<64 hex>", "confirm_sha256": "<64 hex>"},
            {"name": "beta", "select_sha256": "<64 hex>", "confirm_sha256": "<64 hex>"}]}
```

1. `python -m evolution.verification.rival_confirmation check DIR --campaign-sha256 DIGEST` refuses unsound plans before you spend anything.
2. For every rival, create `DIR/NAME/select.jsonl` with `attempt_ledger new` and fill it with `attempt_ledger run`.
3. `... rival_confirmation select DIR --campaign-sha256 DIGEST` writes `selection.json` and opens `DIR/WINNER/confirm.jsonl`.
4. Fill that ledger with `attempt_ledger run`, using the winner's `confirm.json`.
5. `... rival_confirmation confirm DIR --campaign-sha256 DIGEST` scores it with the rules and exit codes above.

- **Leader:** the rival with the largest worst-case gain over the three controls. Ties go to the one listed first. No minimum applies here; only confirmation supports a claim.
- **Plans:** all rivals share each stage's families, settings, grader, starting state and limits. A rival's two plans may differ only in task set, families and repeats. The stages share no family, task or task-set digest.
- **Unknown (exit 1):** a selection row has no score, so no leader is named and no gains are shown. Retry it within the attempt limit and select again. If the limit is used up, start a new campaign. In confirmation, unscored rows and retries follow the rules above.
- **Refused (exit 2):** a missing row, a changed plan, a run ID in two ledgers, a selection record that does not follow from its ledgers, or a confirmation ledger for any rival but the leader.

Rank gains before rounding; the displayed scores can match even when one rival wins. Split by origin before screening: different IDs for variants of one task do not make them independent.

### Record where families come from

Two families drawn from one repository, issue or template are not independent, whatever their names. To have this checked, add `origins` to `campaign.json` before recording its digest:

```json
{"rivals": ["..."],
 "origins": {"families": {"rename": ["github:acme/tool"], "retry": ["github:acme/tool", "issue-tracker-7"]},
             "matched_tasks": {"prior-task": ["template-3"]}}}
```

- **Coverage:** label every family in `select`, `confirm` and any rival's `learned_from`, and every matched task. A missing or unknown name is refused. List every source a family draws on, in lowercase. Do not select or confirm on a family whose source is unknown: a shared `unknown` label links such families to each other, but not to a known family from the same source. If a learned-from family or matched task has an unknown source, still list it; separation from later stages is then unproven.
- **Across stages:** `check` refuses an origin used in more than one of: learning or matched baselines, selection, confirmation.
- **Within a stage:** families that share an origin, directly or through another family, form one unit. Each unit has equal weight in the gain and is flipped as a whole in the test. Each stage needs at least five units. With no shared origins the scores do not change.
- **Without `origins`:** nothing above is checked. Every command says so on standard error, and reports have no `independent_units`.

Each unit gets one weight, but adding copies of one sibling can still change its unit mean and the decision. Freeze the panel before running. Independent units alone do not justify a sign-flip test: under the null the differences must also be symmetric.

The labels are taken as declared: a wrong label is not detected. The standalone `content-placebo` command does not read them, so use the `confirm` result.

### Check the number of origins before paying for runs

`check` accepts five independent origins, the fewest that can reach p < 0.05 in the sign-flip test. For a different question, take a fixed candidate and a valid deterministic 5% test of the mean. With a maximum loss of 100 points and five origins, that test cannot reject on a constant gain below 83 whole points. This cutoff is for identical gains, not uneven outcomes. To see the limit for a campaign with `origins`, before any run:

`python -m evolution.verification.power_ceiling DIR --campaign-sha256 DIGEST --gain-points 10`

`--gain-points` sets a hypothetical upper bound on each origin’s expected gain over the strongest control. A pooled average alone is not that bound. The command counts confirmation origins as `confirm` does, so siblings count once. It reports two different questions:

| | `mean_null` | `flip_null` |
|---|---|---|
| Assumes no effect means | no origin gains on average | in each origin, a gain and an equal loss are equally likely |
| Used by `confirm` | no | yes |

Many small gains with rare large losses can pass the sign-flip rule without any average gain. If each of six origins gains 10 points with probability 10/11 and otherwise loses 100, the average gain is zero, yet the sign-flip rule passes 56% of the time.

- **`max_power`:** no valid 5% test of the mean can pass more often than this, unless some origin's average gain is above the one you gave. It is `0.05 x (1 + gain/loss)^origins`, at most 1. It is a limit, not a forecast: real power can be much lower.
- **`steady_gain_can_pass`:** if every origin gains exactly this much, a valid yes/no test can pass only once the limit reaches 1. Below that, it never passes. With uneven gains it may sometimes pass, but no more often than `max_power`.
- **`--max-loss-points`:** 100 by default, because the learned text could fail every task a control passes. Lower it only if the design rules out a larger loss, never because none was seen.

| Steady gain (points) | 10 | 20 | 30 | 50 |
|---|---|---|---|---|
| Origins needed | 32 | 17 | 12 | 8 |

Exit 0 means not ruled out, 1 too few origins, 2 refused, including a campaign without `origins`. No other command reads this result, and `confirm` still uses the sign-flip rule: exit 1 here does not stop a campaign, and a later `content_supported` is not a claim about the average gain. Origins must be independent draws from the kind of task you want to claim about; wrong labels are not detected.

#### If you will confirm more than once

Each `confirm` uses its own 5% cutoff. With 20 useless candidates on five origins each, at least one passes up to 47% of the time under the sign-flip null. Trying the same useless candidate 20 times on fresh origins carries the same risk. To share the 5% across all of them, decide the total before the first run and add `--promotion-attempts 20`.

- **Count:** every planned confirmation that could promote a skill, whether of another candidate or the same one again, including holds, `unknown` results and confirmations started but never finished. Replacing an interrupted one is another attempt.
- **Do not count:** rivals dropped in selection, or the three controls. One candidate must beat all three, which is a single claim.
- **`cutoff`:** 0.05 divided by the attempts, as an exact fraction. `confirm` does not apply it (`used_by_campaign` is false). Promote only if `confirm` says `content_supported` and all three `p_value`s are below the cutoff. If `retried_rows` is not all zero, do not promote: `confirm` checks retries at 5% only and does not print those p-values.
- **`mean_null`:** the ceiling and origins needed at that cutoff. `max_power_exact` is the unrounded fraction. The top-level `decision` and exit code use this limit.
- **`flip_null`:** what the shipped scorer can reach. `no_ties_example_p_value` uses one loss and all other gains twice its magnitude. It checks the strict p-value cutoff only, not the minimum gain. With more than 24 **nonzero** differences of mixed sign and unequal magnitude, the scorer samples and cannot go below 1/20001. From 1,001 attempts that sampled branch cannot pass. Ties are removed first: even a larger panel can use the exact branch.

| Attempts | 1 | 5 | 20 | 100 |
|---|---|---|---|---|
| Origins needed, sign-flip rule, every origin gains | 5 | 7 | 9 | 11 |
| Origins needed, average gain, steady 10 points | 32 | 49 | 63 | 80 |

Sharing the 5% does not turn the sign-flip rule into a test of the average gain. In the 10-point example above, nine origins at the cutoff for 20 attempts still pass 42% of the time with no average gain. For one candidate, splitting the runs into several attempts does not raise the chance limit: together they stay under the ceiling of a single attempt of the same size at 5%.

The count is taken as declared, and earlier campaigns are not looked up. Confirm each attempt on origins not used to choose or change its candidate. Without the option the output is unchanged.

#### Applying the shared cutoff

`power_ceiling` only plans. To have the cutoff applied, write `shared-confirmation.json` next to `campaign.json` and record its SHA-256 before the first selection run:

```json
{"campaign_sha256": "<64 hex>", "promotion_attempts": 20}
```

Use `python -m evolution.verification.shared_confirmation` with `DIR --contract-sha256 DIGEST` for `check`, `new --rival NAME`, `run --rival NAME --stage STAGE --arm A --task T --variant V --repeat N -- CMD`, `select` and `confirm`. Record both stages with this `run`, not `attempt_ledger run`. `select` opens the confirmation ledger.

- **Test:** all three gains must reach the minimum with p strictly below 0.05 / attempts. If rows were retried, the check that counts them against the learned text uses the same cutoff; its p-values are in `against_if_retries_count_against`.
- **Fixed early:** every ledger starts with a digest made from the contract. After the first ledger is opened, another count is refused, and `rival_confirmation confirm` refuses these ledgers, so a miss cannot be read again at 5%.
- **Refused before any run:** a campaign without `origins`, or with too few to reach the cutoff even if every origin gains. Tied origins add no evidence, so plan spare ones.
- **Not checked:** how many campaigns you run; `campaign_usage` below counts those you list. Give each one the same count, never run more than that, and count every hold. A deleted ledger or a rewritten first line is not detected. The test is still the sign-flip rule, not a test of the average gain.

### Count what the campaigns used

To total the runs and requests of one or more campaigns, ordinary, learned-only or with a shared cutoff:

`python -m evolution.verification.campaign_usage DIR DIGEST [DIR DIGEST ...]`

`DIGEST` is the one the campaign ran under: of `campaign.json`, `learned-selection.json` or `shared-confirmation.json`. The command only reads files and works before, during and after a campaign.

| Field in `total` | Meaning |
|---|---|
| `runs` | Every recorded start, whatever became of it |
| `relaunches` | Those that were a second or later attempt at the same row |
| `unfinished_runs` | No saved outcome: crashed, interrupted, unusable output or still running. Their requests are unknown |
| `requests_known` | Requests reported by all other runs, a lower limit |
| `requests_at_most` | The same plus `max_requests` for each unfinished run. True only if your runner enforces that limit; `null` if a run went over it while another is unfinished |

- **Copies:** a run ID is added once, so a reused `select.jsonl` or an older copy of a folder adds nothing; `copied_runs_not_added` counts them. `campaigns` lists each folder as recorded, so its numbers can add up to more than `total`. Copies that disagree are refused, except that a saved outcome replaces a missing one.
- **`confirmations_started`:** confirmations with at least one run, finished or not. An exact prefix of another confirmation log counts as an earlier snapshot. If the logs diverge (for example, a restored copy retries a run that finished in the original), both count. Exit 1 if there are more than the smallest `promotion_attempts` among the folders given.
- **Not included:** money, `matched-baselines` runs, grader controls, runs outside the recorder and folders you did not list. A missing ledger is refused only if its `.locks` folder is still there.

### Check how many wrong labels a result can survive

After a confirmation reports `content_supported`, this shows how few wrong pass/fail labels would undo it:

`python -m evolution.verification.label_sensitivity DIR DIGEST`

`DIGEST` is the one the campaign ran under, as for `campaign_usage`. The command only reads files, and uses the campaign's own origins, retry rule and cutoff.

- **`changes`:** the smallest number of confirmation labels, in any arm, that would undo the support. `1` means a single grading mistake could decide the result.
- **`example`:** one such set, with the recorded labels. Other sets of the same size can exist.
- **`at_least`, `at_most`:** when the search stops early, `changes` is `null` and the number lies between these. This is rare, and happens mostly with large panels that survive dozens of changes. Above 24 origins the scorer may sample its p-values, so `at_least` is 1.
- **Exit codes:** 0 an exact number, 1 no exact number (held, `unknown` or bounds only), 2 refused. A result that is not supported gets no number.

Rechecking the example can show that a result is wrong, but not that it is right: other sets may hold the mistake. Do not edit the ledger after a recheck; correct the grader and start a new campaign on fresh origins. The number says nothing about how likely mistakes are, and one grader bug can change many labels at once. Labels from the selection stage are not covered.

### Check whether the gain hides a family that got worse

`confirm` pools all families. Seven that improve can outvote one that does worse than with no skill. After `content_supported`:

`python -m evolution.verification.group_regressions DIR DIGEST`

`DIGEST` is the one the campaign ran under, as for `campaign_usage`. The command only reads files.

- **`worse_than_no_skill`:** families whose own gain over `absent` is below zero. The gain is computed as in `confirm`, one family at a time, even where `origins` joins families into one unit.
- **`fewer_passes_than_no_skill`:** task variants that passed less often with the learned text. These are listed even if other tasks in the family make up for them; only a family below zero changes the exit code.
- **`worse_if_retries_count_against`:** families that fall below zero only when retried rows count against the learned text. The decision is then `unknown`.
- **Exit codes:** 0 no family below zero; 1 a family below zero, `unknown`, or a confirmation that is not supported; 2 refused. A confirmation that is held or has unscored rows gets no family figures, so they cannot be used to pick the families that did well.

**A flag is a reason to look, not a veto.** Few runs per family make chance losses common. In a simulation with eight families of four tasks, where the learned text neither helped nor hurt one family, that family fell below zero in this share of supported confirmations:

| Repeats | 1 | 3 | 10 |
|---|---|---|---|
| Harmless, both pass 90% | 23% | 36% | 42% |
| Harmless, both pass 50% | 32% | 42% | 46% |
| Real loss, 90% down to 60% | 68% | 93% | 100% |

More repeats find real losses more often but do not remove false flags. Retest a flagged family on fresh tasks before drawing a conclusion. Exit 0 does not show that every family is safe. Families are as declared: a loss spread over several families, or inside one that gains overall, does not change the exit code.

### Check the grader before paying for runs

A grader that compares rows as a set passes an answer in the wrong order; one that only looks for the expected first rows passes a cut-off answer. Such a campaign can confirm a skill whose answers are wrong. The grader digest does not show this. To check it first, write one `controls.json` per stage, covering every planned task and variant:

```json
{"rename-file": {"short": {"good": ["name,size\na,3\nb,2\n"], "header": 1, "notice": ["rows", "order"],
                           "bad": {"wrong size": "name,size\na,3\nb,9\n"}}}}
```

`python -m evolution.verification.grader_controls controls.json --plan select.json --grader grade.py -- python grade.py > DIR/select-controls.json`

- **Grader:** `grader_sha256` in the plan must be the digest of the `--grader` file. The command gets `TASK VARIANT` as its last arguments and the answer on standard input, and prints `true` or `false`. A crash is refused, not counted as a failed answer.
- **`notice`:** `rows` drops each row in turn; `order` swaps each pair of neighbouring rows. Edits start from the first good answer and skip the first `header` lines. Leave `order` out where any order is right. For a filter with no matches, use `"good": [""]`, `"notice": []` and an explicit `bad` example with an extra row. List every accepted answer in `good`, such as both orders of a tie: an edit equal to one of them is not tested.
- **`bad`:** your own wrong answers. Changed values, extra rows and wrong formats are tested only if listed here.
- **Helpers:** if the grader imports your own modules or reads an answer key, name each with `--helper FILE` (before `--`). The report then records the digest of each one and of the grader, and every campaign command refuses if any has changed or moved. Any edit counts, even a comment: put the old file back, or start a new campaign.
- **Result:** exit 0 if every bad answer failed and every good one passed; exit 1 lists what was `missed` or `rejected`; exit 2 is refused.

For a JSON object with required top-level fields, set `"header": 0` and
`"notice": ["fields"]`. This removes each field in turn from the first good
answer without converting numbers or changing the remaining values. Only use
this for fixed inventories: list valid omissions in `good` or supply explicit
`bad` examples instead. The check skips omissions matching a listed object
regardless of key order or spacing. It rejects duplicate keys and nonstandard
JSON numbers. It does not test nested omissions or incorrect values. Each
omission adds a grader run, so check representative objects before scaling up.

Do the same for `confirm.json`, then add `"grader_controls": {"select": "<64 hex>", "confirm": "<64 hex>"}` (digests of `DIR/select-controls.json` and `DIR/confirm-controls.json`) to `campaign.json` before recording its digest. Every command then refuses the campaign if a report is held, incomplete or about another grader or task set. Without this field nothing is checked. Without `--helper`, neither edits to the grader file after its controls ran nor edits to modules it imports are detected. Helpers you did not name, installed packages, and how your runner calls the grader are never checked. `attempt_ledger run` does not look at these files, so run the campaign's `check` before each batch; a file changed and put back between two commands is not seen.

The selection stage runs all four arms for every rival, so its cost grows with the number of rivals; confirmation costs one panel. A deleted ledger, a renamed or related family that `origins` does not reveal, runs made outside the recorder, and a second campaign on the same confirmation families are not detected. A `hold` uses up those families for this purpose.

### Selecting without control runs

If every rival uses the same unrelated text and the same reminder, you can rank on learned runs alone. One shared control result would subtract the same amount from each rival; separate noisy runs need not. Write `learned-selection.json` next to `campaign.json`, then record its SHA-256 before the first run:

```json
{"campaign_sha256": "<64 hex>", "estimator": "learned_mean"}
```

Use `python -m evolution.verification.learned_selection` with `DIR --contract-sha256 DIGEST` for `check`, `new --rival NAME`, `run --rival NAME --task T --variant V --repeat N -- CMD`, `select` and `confirm`. Fill the winner's `confirm.jsonl` with `attempt_ledger run`, all four arms, as above.

- **Another estimator:** it ranks rivals by the learned arm's pass rate, not by the smallest gain over separately run controls. On a noisy model the two can name different leaders. `learned_points` is not a gain and supports no claim.
- **Refused:** rivals with different control texts, and ledgers started under the ordinary campaign or another contract. Panels, settings, origins and retries follow the rules above.
- **Not seen in selection:** whether any rival beats the controls. A leader that does not is found only in confirmation, which then uses up those families.

## Limits

`hold` does not prove the texts are equal; the panel may be too small. Five families is only the least that can reach p < 0.05. One unrelated text and one reminder do not stand for all of them. The text checks miss a paraphrase of the lesson, so read the control yourself. Digests show that the files agree, not that the runs happened as declared, and arm order is not checked.
