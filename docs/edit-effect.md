# Did an edit cause the change it was meant to make?

`python -m evolution.verification.edit_effect results.json --plan plan.json --texts texts.json --plan-sha256 DIGEST`

A higher score can hide a lost behavior, an old rule that still applies, or a gain any edit would have produced. This checks recorded answers from four arms. It runs no model.

| Arm | Skill text | What it shows |
|---|---|---|
| `before` | Current | The starting behavior |
| `edit` | Edited | The effect under test |
| `noop` | Current plus an unrelated edit of the same size | What any edit would do |
| `reject` | Current, run again | What refusing every edit would ship |

Write `plan.json` and record its SHA-256 **before** the first run:

```json
{"tasks_sha256": "<64 hex>", "grader_sha256": "<64 hex>", "settings_sha256": "<64 hex>",
 "texts": {"before": "<64 hex>", "edit": "<64 hex>", "noop": "<64 hex>"}, "terms": ["parquet"],
 "learned_from": ["kitchen"], "repeats": 2, "comparisons": 1,
 "cases": {
  "sales-default": {"family": "sales", "kind": "retire", "pair": "sales-format", "state_sha256": "<A>", "intent_sha256": "<B>", "old": "csv", "want": "parquet"},
  "sales-asked": {"family": "sales", "kind": "preserve", "pair": "sales-format", "state_sha256": "<A>", "intent_sha256": "<C>", "old": null, "want": "csv"}}}
```

- `acquire`: a new answer the current text does not give.
- `preserve`: an answer that must stay the same.
- `retire`: the current text gives `old`; the edit must give `want`. Silence, a refusal or a different answer does not count.
- `pair`: two cases with the same starting state where the user wants different things. One is a change, the other is preserved. Every `retire` case needs a twin that still wants the old answer.
- `terms`: words that give the edit away. The no-op may not add them, nor copy eight words in a row.
- `family`: cases that share a source. Each family counts once in the uncertainty check.
- `comparisons`: how many edits or attempts could be promoted. They share the 5% error rate.

`texts.json` holds the three skill texts under `before`, `edit` and `noop`. `results.json` repeats the task, grader and settings digests and adds `rows`:

```json
{"run": "r1", "arm": "edit", "case": "sales-asked", "repeat": 0, "artifact_sha256": "<64 hex>", "observed": "csv"}
```

The grader reduces each run to a short label for `observed`. Use `""` for a run that gave no answer and `null` for one that could not be scored.

| Exit | Decision | Meaning |
|---|---|---|
| 0 | `clears` | Every check below passes |
| 1 | `hold` | A check failed; see `reasons` |
| 1 | `unknown` | A run has no score. No results are shown |
| 2 | none | The plan, texts or rows are malformed, missing, repeated or do not match |

To clear, the edit must:

- make every planned change and keep every preserved case, in every repeat;
- solve both sides of every pair;
- make changes that neither control made in any repeat;
- start from a text that lacked each change, gave each old answer and kept each preserved case;
- change more families than each control, by an exact one-sided sign test. Five families are the minimum at 5%.

`arms` applies the same rules to both controls. Pairs are reported as `both`, `ignores intent` (one answer for both requests), `swapped` or `partial`. `untested` lists kinds the plan left out. `families_lost_pct_at_most` is the exact upper limit on the share of families that lose a preserved case.

Add `--replay report.json` to confirm that a saved report still follows from the same files.

## Limits

- One wrong answer holds the edit. In a synthetic test with six families and two repeats, a good edit cleared 342 of 400 times when one answer in 1,000 was wrong, and 96 of 400 when one in 100 was. More repeats make this stricter. Do not rerun until it clears.
- Families must be independent and represent the tasks you care about. A hand-picked panel gives a description, not a confidence level.
- This credits the whole edit, not one sentence in it. To test one lesson, use [lesson probes](probes.md).
- Labels, digests and run IDs are taken as given. A false label or a run left out of the plan cannot be detected.
- It does not measure cost. Use [budget and quality](budget-quality.md) for that. Four arms take twice the runs of a two-arm comparison.
