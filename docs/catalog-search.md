# Do catalog edits transfer to new queries?

This is an offline lexical proxy, not a claim about model routing. Requires
`evolution.routing` (#232; tested at 0ab7090). If not installed alongside
factory, pass `--routing-root` pointing at a trusted checkout (imports Python).
Use Hermes 027eef60d0ec for the 43 public descriptions.

```sh
python -m evolution.factory.catalog --skills-dir ../hermes/skills \
  --routing-root ../r-routing --seeds 24 --policies 60 --output development.json
```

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
| Walk |1421|35|62.01%|59.06%|
| Hill |1419|45|65.44%|59.22%|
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
