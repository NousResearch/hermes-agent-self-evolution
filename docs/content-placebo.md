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

## Limits

`hold` does not prove the texts are equal; the panel may be too small. Five families is only the least that can reach p < 0.05. One unrelated text and one reminder do not stand for all of them. The text checks miss a paraphrase of the lesson, so read the control yourself. Digests show that the files agree, not that the runs happened as declared, and arm order is not checked.
