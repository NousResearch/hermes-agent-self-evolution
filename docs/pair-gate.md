# Paired performance confirmation

Use this **after** selection, on fresh matched workloads with one lower-is-better metric. Do not use this to infer dollar savings from a microbenchmark. See [Miller on pairing](https://arxiv.org/abs/2411.00640), [Johari et al. on repeated looks](https://arxiv.org/abs/1512.04922) and [Anthropic on infrastructure noise](https://www.anthropic.com/research/infrastructure-noise).

1. Freeze both revisions, runner/config hash, independent sampling units, family size (all queued confirmatory comparisons), looks and minimum meaningful speedup. Keep repeated measurements in the same cluster. Use opaque IDs; do not publish traces. Randomize balanced AB/BA order within clusters, match resources, restore equivalent state, and run A/A before confirmation.
2. Create `request.json` (this toy sample cannot pass):

```json
{"baseline":"revision A","candidate":"revision B","environment":"runner digest","metric":"ms","minimum":1.05,"family":4,"looks":[1],"cases":[["query1","session1"]]}
```

```sh
evolve pair-gate request.json > plan.json
# Publish the commitment before collecting data. Score only scheduled prefixes.
evolve pair-gate plan.json rows.json --commitment "$PIN"
```

Rows are a JSON array in frozen order. Each has `commitment` (the pinned digest), `case` (also accepted as `case_id`), `cluster` (also accepted as `cluster_id`), positive numeric `baseline` and `candidate`, and `equivalent: true` from an independent correctness check. Missing or failed pairs invalidate the experiment, not just that pair. Never drop timeouts; do not reuse this sample for a retry. Status `continue` permits only the next scheduled look, `inconclusive` ends the experiment. Both exit 3. A pass exits 0 but never authorizes deployment. Inspect the worst slowdown, memory and correctness separately. The runner is trusted: hashes detect mismatches, not fabricated observations or unreported looks.

## Pin independent correctness checks before timing

Optionally add `"checks": ["reported", "compatibility", "nested"]` to the request. The ordered, nonempty list of unique names becomes part of the commitment. The runner must supply this additional field on **every** row:

```json
{"checks":{"baseline":{"reported":true,"compatibility":true,"nested":true},"candidate":{"reported":true,"compatibility":true,"nested":true}}}
```

Both arms must pass exactly the named checks with literal JSON `true`, in addition to `equivalent: true`. A skip, missing result, unexpected check or failure invalidates the comparison. Omit the plan field to retain the original protocol and digest; legacy plans do not inspect extra row fields. Keep an external copy of the original commitment and include the checker revision in the environment digest. This validates the runner's assertions, not their provenance.

For example, retrying a reported SDK error and retrying a proxy-wrapped error are different behaviors. If both are required, pin both. If wrapping is exploratory, record it separately outside the required set. Never move a failed check to exploratory status after seeing results. For unequal quality report successes, failures and total spend separately; do not drop pairs or infer an efficiency win.

## Refuse cases an earlier run already opened

A commitment protects one plan. On its own it says nothing about a **new** plan, such as a revised candidate, that reuses cases whose results you have already seen. To check this, declare each earlier run when freezing **and** scoring:

```sh
evolve pair-gate request.json --prior old-run.json > plan.json
evolve pair-gate plan.json rows.json --commitment "$PIN" --prior old-run.json
```

Repeat `--prior` for every earlier run. A run can be one JSON document holding `plan` and `rows` (or `evidence`), a JSON array `[plan, rows]`, a JSONL file whose first line is the plan and whose remaining lines are rows, or two separate plan and evidence paths declared in that order. Freezing adds a `prior` list to the committed plan, holding each run's commitment and evidence digest (the same `evidence` value a scored report prints). Scoring replays those files and refuses missing, extra or edited ones. Both steps refuse any planned case ID or cluster ID that appears in the earlier rows. Identifiers are compared exactly after surrounding whitespace is removed, never by substring. Every recorded row counts, including failed pairs and partial runs; scheduled cases that were never opened stay available. If an earlier plan declared its own prior runs, supply those too.

Every declared path must be a readable regular file: missing, unreadable, directory, symlink, oversized, blank, or malformed JSON/JSONL input fails the command before any plan is written or scored. Reads are bounded by both bytes and lines, and diagnostics escape control characters. Without `--prior`, plans, digests and scoring are unchanged, and **reuse is not detected**. The check cannot find an undeclared run, a row left out of the evidence before it was declared, or the same workload under new case and cluster IDs. Keep IDs stable and publish every commitment so omissions can be audited.

Record a missing measurement as `null`: `NaN` cannot be digested. Candidates queued together before any result was seen are covered by `family` and are not prior runs of each other.

## Guarantee and limits

Within each cluster take the median paired ratio A/B. Count strict wins over the minimum, with ties as non-wins. Compare ratios and medians exactly using each parsed number’s shortest round-trip decimal representation. Only the displayed ratios are rounded to floats. For example, 0.53 and 1.87 have median 1.2 and do not beat a 1.2 minimum. JSON parsing cannot recover digits already lost to floating-point conversion. Under independent identically sampled clusters with probability of a win at most 1/2, the upper tail of Binomial(n,1/2) bounds the false-pass probability. Spend 0.05/(comparisons × looks) per test. The union bound across all planned tests requires no independence between looks or candidates. Invert the same tail for a simultaneous lower confidence bound on the population median: the kth smallest ratio is a lower bound when P(Binomial(n,1/2) ≥ n−k+1) ≤ the spent alpha. This does **not** estimate the mean, control tail regressions, or cure correlated sampling, measurement drift, holdout leakage, or post-hoc threshold changes. With fixed curated workloads, report descriptive results only.

## Optional exact repeated-look spending

Set `"spending":"exact"` **before acquisition** in the request (maximum 1024 clusters). Omitting it preserves legacy plans and decisions. Use the same ordered prefix at each look and stop on the first pass. In this mode `p` is only the marginal sign tail, **not** a sequential p-value. Compare `wins` with `required_wins`. `cumulative_null_crossing` reports the fair-coin probability of any pass up to this look for one candidate. A cutoff larger than the cluster count means this look cannot pass.

At look j of L with n clusters, count all 2^n fair sign paths. Extend paths that already crossed by both possible signs without counting them again. For surviving paths update the histogram by Pascal's rule. Remove the largest win counts first while total crossed paths divided by 2^n remains at most j/(20 × family × L). Thus the last crossing probability is at most .05/family. A crossing is monotone in the signs, so independent win probabilities at most half are dominated by fair signs. The same argument at the population median gives the simultaneous lower bound (the required-wins-th largest ratio). Union bound across candidates as before. Switching schedules after observing results voids this guarantee.

An independent spending enumeration covers all nonempty schedules through 10 clusters for family sizes 1, 2 and 4, and sums probabilities over all three-block outcomes for the following design. Four comparisons, looks at 10/20/30: legacy cutoffs 10/17/23 vs exact 10/16/22. Under independent Bernoulli signs:

|Win probability|Legacy pass probability|Exact pass probability|Expected clusters, legacy → exact|
|---|---:|---:|---:|
|.50|.00412|.01194|29.97 → 29.93|
|.70|.29848|.45673|28.55 → 27.30|
|.75|.53043|.69263|27.06 → 25.24|
|.80|.77096|.88053|24.68 → 22.59|

The power gain spends more of the allowed false-pass budget (.0125 per comparison here). These are design probabilities, not observed Hermes performance or billing savings. This schedule is not claimed optimal.
