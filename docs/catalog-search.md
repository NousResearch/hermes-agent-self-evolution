# Do catalog edits transfer to new queries?

This is an offline lexical proxy, not a claim about model routing. Requires
`evolution.routing` (#232; tested at 0ab7090). If not installed alongside
factory, pass `--routing-root` pointing at a trusted checkout (imports Python).
Use Hermes 027eef60d0ec for the 43 public descriptions.

```sh
python -m evolution.factory.catalog --skills-dir ../hermes/skills \
  --routing-root ../r-routing --seeds 24 --policies 60 --output development.json
```

By default the benchmark independently replays **only the first supplied seed**
for each method. Add `--replay-all` to verify every method and seed before
selection. This reruns each search with a fresh uncached public grader even
when `--query-cache` is enabled. A mismatch aborts before writing the report.
A successful full run adds `development.replayed_seeds` to the JSON. Other
fields, including the search budgets and commitments, are unchanged. Allow
roughly another search worth of CPU time. This checks reproducibility on the
same inputs, not the correctness of the shared grading rule.

`--query-cache` (off by default) gives the search graders of one run a shared
incremental BM25 decision cache (`evolution.factory.query_cache`). It stores
routing decisions only: each loss is still scored against the example's own
label. The cache lives for one `develop` call. Replay keeps the public
grader, and any selector other than the default lexical router uses the public
path. The report is the same, field for field. On the public catalog (one CPU,
3 alternating reps) median benchmark CPU was 1.14–1.19x lower (paired reps
1.12–1.21x), with grade logs identical at 24x60, 8x120 and 48x20 seeds x policies.

`--reuse-grades` (off by default) lets later seeds and methods read losses an
earlier search in the same run already computed for the same candidate. One
search never repeats a candidate, so a single seed gains almost nothing. The
store lives for one `develop` call and holds at most 10,000 candidates. The
catalog, slots, train examples and selector settings are compared by value
around every search, and any change aborts the run. Only the unmodified
default lexical router qualifies; other selectors are graded in full. Replay
never reads it. Search budgets still count reused grades, and the report is
byte-identical. On the public catalog at 24 seeds x 60 policies, 1,156 of 5,832
candidates (69,649 of 302,275 grades) were repeats. Median paired wall time was
1.13x lower there (2.71 to 2.48 s), 1.15x at 8x120, 1.18x at 48x20 and 1.03x at
1x60 (7 shuffled reps, one pinned core on a loaded host, so single pairs vary).
That is about a quarter second per run: useful for repeated sweeps, not a
change in what the search finds. It combines with `--query-cache`.

The saved JSON includes `development.runs[method][i].crossover` for each seed.
It counts scored crossover children and reports `refuted` attempts separately:
a contract violation stops grading and is not a task failure vector. A `count_wins`
child passes more training tasks than either parent. A `preserving_wins` child
also retains every pass of each parent. `shared_pass_losses` counts children
losing at least one task both parents passed, whether or not the child won on
count. These fields overlap. `nested` means one parent's improvements relative
to the original catalog are a subset of the other's (including equality);
`nested_wins` counts net wins among those pairs. The audit uses only completed
training grades. It neither prunes pairs nor changes search, commitments or
holdout access. Counts describe scored children, not independent trials or
savings obtainable by changing the proposal distribution.

BM25 abstention is calibrated on the original catalog on dev. Only train
confusions supply edits: replace a word with a query term or remove a false
match. Limit every method to eight edited slots and the original estimated
token budget. Global samples draw a uniform distance from one to eight, then
uniform distinct mutable slots and nonbaseline values. This is not uniform
over legal policies. Mutation and crossover respect the same radius; after
32 failed draws enumerate unseen neighbors. An earlier dense sampler wasted
nearly all random draws on impossible catalogs and never beat train baseline.

Seeds 0–23 used a common **ceiling**, not identical spend: 3,060 train grades
per run (60 × 51); invalid descriptions cost one grade and the next policy
must fit. Replay, calibration and reporting are outside this search budget.
Scored counts include the control each seed. Two runs with PYTHONHASHSEED
1 and 877 produced byte-identical JSON.

| Method | Scored | Refuted | Train mean | Dev mean |
|---|---:|---:|---:|---:|
| Random |1420|44|61.11%|59.62%|
| Walk |1421|35|62.01%|59.05%|
| Hill |1419|45|65.44%|59.21%|
| Archive |1427|24|61.60%|59.54%|

Archive vs random: 5 wins, 4 losses, 15 ties (two-sided paired sign p=1).
Seeds measure optimizer variability on the same 52 dev queries, not new users.
One train positive per skill makes memorization easy. The original scored
49.02% train / 59.62% dev; the 19 handwritten changes scored 86.27% / 57.69%.
The author had seen some dev/test examples, so this comparator is exploratory.

Dev selects a method by mean accuracy, then each slot by strict majority
across seed winners (first seed fallback if invalid). Compare consensus,
handwritten and original on dev, keeping original on ties. Random won among
methods but its consensus changed nothing. **No edit recommended.** The
public test split was exposed in the earlier experiment; this command checks
dataset integrity but never grades test. Use a new independently pinned set
for confirmation. Never deploy word swaps without reviewing their meaning.

### Two ways to count the same evidence twice

With routing `6aa3d4d` and Hermes `cb1298072fc9`, run the command above on
factory `3ca1019`, then repeat with `--first-seed -23 --seeds 47` replacing
`--seeds 24`. [Python seeds integers by absolute value](https://docs.python.org/3/library/random.html#random.seed).
All four methods produced 47 distinct history commitments apiece because the
configuration includes the signed label, but every ± pair selected the same
winner. The extra 23 labels added **zero** new RNG streams.

| Archive versus walk on dev | Wins | Losses | Ties | Two-sided sign p |
|---|---:|---:|---:|---:|
| 0 through 23 | 6 | 1 | 17 | 0.125 |
| −23 through 23 (invalid) | 11 | 2 | 34 | 0.022461 |

The latter crosses a nominal 5% threshold, not a corrected family threshold.
Neither is a test of accuracy on new users. `develop` now rejects empty or
repeated seed streams (including opposite signs) before starting any search.

Separately, append two copies of `pos-apple-notes-dev` to the public JSONL,
changing only their IDs to `clone0` and `clone1`, then pass it via `--dataset`.
This deliberately selected stress case flipped the frozen winner from original
(31 vs 30 of 52) to handwritten (32 vs 31 of 54) without a single new query.
Both malformed commands now exit 2 before writing a report. The ordinary
24-seed report is byte-identical. Duplicate IDs or case-folded word sequences
within train/dev are rejected; this conservative filter can conflate punctuation
variants and cannot detect every paraphrase. Direct discovery and grading APIs
also refuse non-train rows. The full CLI still checks all split boundaries.

### Counting before rounding

Each method grades the same dev examples for every seed, so maximizing mean
accuracy is exactly maximizing total correct decisions. Rank on integers;
round only for display. Reports include `train_n`, `dev_n` and each run's
and arm's `train_hits` and `dev_hits` for independent checks.

Reproduction (Hermes cb1298072fc9, routing 945b826): use `--seeds 4` above.
Random gets 30, 31, 31, 32 correct; archive gets 31 every time. Both have
124/208. Averaging four-decimal rates instead favored archive (0.596200
vs 0.596175), violating the simplicity rule. Across all 300 contiguous
windows of seeds 0–23, the selected method differed in 18 windows. These
windows overlap; this is a sensitivity check, not a population estimate.
All 96 full-run history commitments matched the prior search. The 24-seed
choice remains random and the original catalog stays frozen.
