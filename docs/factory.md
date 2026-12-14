# Bounded policy search and counterexample replay

Run `python -m evolution.factory.envelope` from the checkout. No model, user files or Hermes runtime required. This experiment is a reconstruction of a bug discovered by reading the decoder, **not** an autonomous discovery. Only `eof`, `unconsumed_tail` and `unused_data` are mutable switches. A user-supplied Python grading function is trusted; never pass model-generated code as a function. The engine never writes a candidate into a checkout.

## Contract

```python
from evolution.factory import search, replay
config = dict(radices=(3, 4), baseline=(0, 0), tasks=(2, 3), seed=7, budget=24)
def grade(genes, task):
    return abs(sum(genes) - task) if sum(genes) <= 4 else None
record = search(grade, **config)
replay(record, grade, **config)
```

Each position has an integer alphabet starting at zero. Supply immutable, unique task IDs. Minimize mean loss, then worst loss, then number of changed genes. The comparison uses exact totals of the supplied integers and binary floats because every eligible policy completes the same tasks. Recompute older search records if rounding affected a tie. `None` is a witnessed disqualification; it is never a timeout. Exceptions, negative or nonfinite losses and an invalid baseline abort. Every candidate must have room for its entire suite; early refutations return unused calls. No repeated policy evaluations. Do not equate this budget with elapsed time, tokens or cost. It counts grade calls only.

The search saves the parent vectors, edit type, ordered task indices, losses (null at the witness and unattempted positions), and a SHA-256 chain. The last attempted index of a refuted row is its counterexample. These indices are prioritized on subsequent candidates. Replay re-evaluates the entire run, not just the winner. Preserve the source revision, datasets, interpreter version and seed separately. Digests detect drift against a trusted copy, not malicious replacement of both inputs and record.

## Controls

Use `method=` with `random` (uniform draws without replacement, deterministic enumeration after 32 duplicate attempts), `walk` (last valid parent regardless of fitness), `hill` (best parent), `archive` (best per subset of improved tasks, with crossover), `no_cross` (archive without crossover), `flat` (every valid parent, no niche selection), `static` (no counterexample priority). All nonrandom methods mix in 20% global proposals before duplicate rejection. The [simple-baselines replication](https://arxiv.org/abs/2602.16805) motivates the unselected controls; the archive is an adaptation, not a reproduction of AlphaEvolve.

## Transfer envelope

The oracle requires a single complete gzip member containing a JSON object under the decoded size limit. It rejects every truncated prefix, appended junk, a second member, a bad CRC or size, and over-limit output. Stress cases span four compression levels and six Unicode-containing payload sizes. They share construction and **are not independent**. The benchmark uses zlib directly; run the actual Hermes device transfer tests separately.

The exhaustive winner on CPython 3.14.9 kept the original check and added EOF and trailing-data checks. Across 100 seeds at half the eight-policy space, random search solved the training fixtures 76 times and archive search 60 times. This tiny search does not justify preferring the archive. Neither the stress set nor the search establishes production prevalence or general superiority. A deployed change still needs review, isolated integration tests, and a fresh independent comparison for any performance claim.
