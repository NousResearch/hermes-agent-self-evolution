# Paired performance confirmation

Use this **after** selection, on fresh matched workloads with one lower-is-better metric. Do not use this to infer dollar savings from a microbenchmark. See [Miller on pairing](https://arxiv.org/abs/2411.00640), [Johari et al. on repeated looks](https://arxiv.org/abs/1512.04922) and [Anthropic on infrastructure noise](https://www.anthropic.com/research/infrastructure-noise).

1. Freeze both revisions, runner/config hash, independent sampling units, family size (all queued confirmatory comparisons), looks and minimum meaningful speedup. Keep repeated measurements in the same cluster. Use opaque IDs; do not publish traces. Randomize balanced AB/BA order within clusters, match resources, restore equivalent state, and run A/A before confirmation.
2. Create `request.json` (this toy sample cannot pass):

```json
{"baseline":"revision A","candidate":"revision B","environment":"runner digest","metric":"ms","minimum":1.05,"family":4,"looks":[1],"cases":[["query1","session1"]]}
```

```sh
python -m evolution.core.pair_gate request.json > plan.json
# Publish the commitment before collecting data. Score only scheduled prefixes.
python -m evolution.core.pair_gate plan.json rows.json --commitment "$PIN"
```

Rows are a JSON array in frozen order. Each has `commitment` (the pinned digest), `case`, `cluster`, positive numeric `baseline` and `candidate`, and `equivalent: true` from an independent correctness check. Missing or failed pairs invalidate the experiment, not just that pair. Never drop timeouts; do not reuse this sample for a retry. Status `continue` permits only the next scheduled look, `inconclusive` ends the experiment. Both exit 3. A pass exits 0 but never authorizes deployment. Inspect the worst slowdown, memory and correctness separately. The runner is trusted: hashes detect mismatches, not fabricated observations or unreported looks.

## Guarantee and limits

Within each cluster take the median paired ratio A/B. Count strict wins over the minimum, with ties as non-wins. Under independent identically sampled clusters with probability of a win at most 1/2, the upper tail of Binomial(n,1/2) bounds the false-pass probability. Spend 0.05/(comparisons × looks) per test. The union bound across all planned tests requires no independence between looks or candidates. Invert the same tail for a simultaneous lower confidence bound on the population median: the kth smallest ratio is a lower bound when P(Binomial(n,1/2) ≥ n−k+1) ≤ the spent alpha. This does **not** estimate the mean, control tail regressions, or cure correlated sampling, measurement drift, holdout leakage, or post-hoc threshold changes. With fixed curated workloads, report descriptive results only.
