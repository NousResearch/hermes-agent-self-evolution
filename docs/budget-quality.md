# Does an edit save money without solving fewer tasks?

`python -m evolution.verification.budget_quality results.json --plan plan.json --plan-sha256 DIGEST`

This compares recorded runs of a control and a candidate on held-out tasks. It runs no model. Write `plan.json` and record its SHA-256 **before** the first run:

```json
{"tasks_sha256": "<64 hex>", "grader_sha256": "<64 hex>", "settings_sha256": "<64 hex>",
 "arms": {"control": null, "candidate": "<64 hex>"}, "models": {"model-a": "provider", "model-b": "provider"},
 "families": {"rename": ["rename-1", "rename-2"], "undo": ["undo-1"]}, "learned_from": ["search"],
 "repeats": 1, "uses": 20, "min_saving_pct": 10, "max_loss_points": 25, "comparisons": 1}
```

- `families`: group tasks that share a source. Each family counts once in the uncertainty checks.
- `uses`: how often this panel's amount of work will be done with the edit. Setup is charged once over all uses, in full to every model.
- `comparisons`: how many candidates or repeated attempts could be promoted. They share the 5% error rate.

`results.json` repeats the three digests and adds `rows`, `receipts` and `setup`:

```json
{"model": "model-a", "arm": "candidate", "task": "undo-1", "repeat": 0, "artifact_sha256": "<64 hex>", "passed": true, "requests": ["r1"]}
{"id": "r1", "model": "model-a", "provider": "provider", "arm": "candidate", "task": "undo-1", "repeat": 0, "settled": true, "prompt": 100, "output": 5, "cost": 0.02}
```

The first line is a row, the second a receipt. List every request, including retries and failures. `setup` holds the requests that made the candidate, without `arm`, `task` and `repeat`. Use `passed: null` for a run without a score, and `"settled": false, "cost": null` for a request whose bill is unknown.

This gate is for positively priced requests. A zero on any settled receipt (including setup) is rejected, not treated as a free call. Do not use it on free or rounded-to-zero billing data.

| Exit | Decision | Meaning |
|---|---|---|
| 0 | `clears` | Every check below passes on **every** model |
| 1 | `hold` | A check failed; see `reasons` for each model |
| 1 | `unknown` | A run has no score or a receipt is open. No figures are shown |
| 2 | none | Rows or receipts are missing, extra, repeated or tied to another run; a held-out family was used for learning; or another plan, artifact, route or grader was used |

Each model must pass all of these:

- The candidate passes at least as many runs as the control.
- Cost per solved run falls by `min_saving_pct`, both overall and after removing any one family.
- The median family's spend falls by at least `min_saving_pct`, at the lower end of an exact one-sided interval. Five families are the minimum for any bound at 5%.
- The exact upper limit on the share of families that do worse is at most `max_loss_points`. The average family then loses at most that many points. With no worse family, a limit of 25 needs 11 families and 10 needs 29.

Because every check on every model must pass, the models need no further correction. The bounds shown for each model are not simultaneous.

Add `--replay report.json` to confirm that a saved report still follows from the same files.

## Limits

- Families must be independent and represent the tasks you care about. A hand-picked panel gives a description, not a confidence level.
- Tasks that pass by luck make this gate hold often. In a synthetic test with 24 families, two models and a 95% pass rate in both arms, it cleared 105 of 400 equally good, 40% cheaper edits. More families did not fix this.
- The median can hide a costly minority. Read `saving_pct_without_family` too.
- A request that no row lists and no receipt records cannot be detected. Neither can a false label or price.

Use [`workload-mix`](gates.md#stress-a-savings-claim-against-a-different-workload-mix) to reweight costs to another task mix, and [`all-routes`](gates.md#require-a-win-on-every-model) to stop a run early.
