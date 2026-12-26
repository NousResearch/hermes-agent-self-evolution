# What does a development pilot say when some runs have no score?

```bash
evolve verify paired-gain verdict.json --plan plan.json --plan-sha256 DIGEST
```

`verdict.json` is the output of the blinded pilot gate. Write `plan.json` and record its digest **before** the run. Never build it from the verdict:

```json
{"freeze_sha256": "<64 hex>", "grader_sha256": "<64 hex>",
 "cases": ["edit"], "models": ["vendor/model"], "arms": ["none", "skill"],
 "treatment": "skill", "control": "none",
 "rows": [["edit", "vendor/model", "skill"], ["edit", "vendor/model", "none"]]}
```

`rows` is the execution order and must hold every case x model x arm exactly once. Episode `e00` must be the first row, and so on. A dropped, repeated, extra or reordered episode is refused, as is another freeze or grader. Pinning the grader keeps stand-in scores from passing as real ones.

`gain_total` is a count of pairs: treatment passes minus control passes. Divide by `pairs` for a mean. The gate gives `passed: null` after a transport fault or any reply from another model, even if only one turn was affected. That arm stays in the denominator and counts as 0 or 1, whichever is worse:

    [A - B - b, A + a - B]    A, B = passes; a, b = unscored treatment and control arms

With pass/fail outcomes these are the tightest possible bounds without assumptions about why scores are missing. Refused edits and runs that hit a limit are failures, not missing. Exposure labels are checked but never filter pairs or move the bounds. Gate rows do not say which unscored arms were faults and which were wrong models.

The command prints `plan_sha256` and `verdict_sha256` alongside the bounds, per-model breakdown, scope and run seal. Exit 0 means a report was printed, not that anything passed. Exit 2 means the input was refused. Even a positive lower bound describes only this recorded panel: no sampling error, no order or carryover correction, and no claim about cause, the effect of reading the skill, or new tasks. The command trusts the gate's scores. It checks that the plan matches the given digest, but cannot tell when that digest was recorded.
