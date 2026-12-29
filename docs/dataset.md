# Datasets: golden cases, leakage audit, diverse sampling

`evolution/core/dataset_builder.py` owns evaluation data. This page covers the
golden-case format, the leakage guarantees, and the offline CLI.

## Golden case format

`GoldenDatasetLoader.load(path, skill=None, seed=0, strict=True)` accepts a
`golden.jsonl` file (or a directory holding one, or a pre-split directory with
`train/val/holdout.jsonl`). Each row is either native:

```json
{"task_input": "...", "expected_behavior": "rubric text", "difficulty": "easy|medium|hard", "category": "..."}
```

or structured, as used by curated suites:

```json
{"id": "ops-alert-001", "skill": "ops-bot", "category": "alert_severity",
 "input": {"scenario": "...", "question": "..."},
 "expected": {"severity": "critical", "must_include": ["..."], "must_avoid": ["..."]},
 "judge": "Pass if ..." }
```

Structured `input` objects become their JSON text. `expected` and `judge`
(strings, lists or objects) are rendered into one rubric with nothing dropped:
`must_include`, `must_avoid` and `criteria` become bullet lists and every other
key stays as `key: value`. A missing `category` falls back to
`expected.category`. Optional keys: `difficulty`, `group`, `source`.

Rows are validated, and failures raise `GoldenCaseError` (a `ValueError`) with
`file:line`: invalid JSON, missing input or rubric, wrong types, unknown
difficulty, duplicate `id`, a `must_include` item that is also in
`must_avoid`, and a `skill` that doesn't match the `skill=` argument.

## Leakage guarantees

Before a single file is split, `link_related` puts cases into one shared group
when they:

- share an explicit `group`;
- have the same normalized input (case and punctuation ignored);
- are near-duplicates (token Jaccard ≥ 0.9); or
- one case's input mentions another case's `id`. For example,
  knowledge-bot `KB-DR-*` reviews cite `KB-RE-*` rules.

`split_examples` never splits a group, so linked cases always end up in the same split.

`audit_leakage(dataset)` reports cross-split `duplicate_id`, `shared_group`,
`case_reference` and `duplicate_input` as errors, and `near_duplicate`,
`duplicate_expected_behavior` and `near_duplicate_expected_behavior` as
warnings. Expected-behavior checks compare normalized rubrics with at least 4
distinct tokens (ignoring short boilerplate or labels such as `exact:yes`) so
shared grading rubrics across reworded inputs are surfaced without echoing
rubric text. Each finding’s `key` locates the two cases by split and one-based
example number (e.g. `train:2 / holdout:1`), not by task text, rubric text, ID
or group value. Blank lines
do not count as examples. Case references are literal, case-sensitive IDs of at least four characters in
input text, bounded by characters other than word characters and hyphens or by
string edges. This cannot detect paraphrases or references to missing records.
Pre-split directories with errors are rejected unless `strict=False` (inspection
only). Clean pre-split suites keep their assignments and reconstruct hard links
within splits so dependent holdout rows count as one unit, not separate votes.

`python -m tests.core.bench_references` tests this on knowledge-bot by comparing
100 seeded row splits to 100 linked splits using a suite-specific rule-ID oracle.
These are stress tests of the loader, not evidence that a past run leaked.

### Exact near-duplicate checks beyond 3,000 rows

Both grouping and auditing use [prefix filtering (Xiao et al., §3, Lemma 1)](https://archives.iw3c2.org/www2008/papers/pdf/p131-xiaoA.pdf), not an approximate index. A qualifying pair must share at least `threshold × size` tokens for each set. Under a common ordering, its earliest shared token must occur early enough in each set to leave room for that overlap. Index only those prefixes, rare tokens first, and verify candidates with the original Jaccard function. Empty sets match one another. Dense inputs can still require quadratic work, as can the separate all-pairs diversity summary.

Run `python -m tests.core.bench_join PATH_TO_HERMES` with Hermes at `027eef60d0ecbdf611c637ec3facdc0e3cb85bf1`. On 1,200 shuffled paragraphs from 185 tracked skill files (at least five distinct tokens), nine randomized paired trials gave a median 95.7× speedup (range 50.1–100.1×) for the join alone. Across all 8,451 paragraphs the index returned 249 pairs in 0.106 s; a separate exhaustive scan of 35,705,475 pairs returned identical indices and scores in 39.54 s. These are sparse lexical matches, not verified semantic duplicates or end-to-end agent timings.

## Diverse sampling (issue #44)

Issue #44 proposed model-generated seeds (SSoT). That isn't adopted here. Instead,
`select_diverse(examples, k, seed)` does seeded, category-stratified max-min
selection with its own `random.Random`, and `compare_sampling` measures it
against a uniform `random.sample` baseline. Synthetic generation now drops
near-duplicate cases (`dedupe_near_duplicates`) before splitting.

Baseline comparison on the packaged suites (k=9, 100 seeds; diverse / random):

| suite | categories | category entropy | mean distance | min distance |
|---|---|---|---|---|
| research-bot | 3.00 / 2.96 | 1.000 / 0.939 | 0.972 / 0.949 | 0.903 / 0.817 |
| ops-bot | 3.00 / 2.97 | 1.000 / 0.925 | 0.921 / 0.897 | 0.819 / 0.694 |
| knowledge-bot | 3.00 / 2.98 | 1.000 / 0.925 | 0.950 / 0.932 | 0.790 / 0.740 |
| intel-bot | 5.00 / 4.41 | 0.982 / 0.925 | 0.952 / 0.939 | 0.905 / 0.861 |

These are lexical proxies. They don't show that GEPA's held-out scores improve.

## Packaged suites

`golden/{research-bot,ops-bot,knowledge-bot,intel-bot}/golden.jsonl`
come from community PRs #77–#80 (30 rows each), converted to the structured
format with an explicit `skill`. Six rows were dropped:

- ops-bot: three rows about running CAPTCHA-solver services;
- intel-bot: three rows that promote blackhat/parasite-SEO tactics or a Turnstile bypass.

These suites target the contributors' own bot profiles. They are not bundled
Hermes skills. They live under the tracked `golden/` directory, not `datasets/`:
`datasets/` is gitignored for local generated data, and an importer-written
`train.jsonl` there would take precedence over `golden.jsonl`.

## CLI

```bash
python -m evolution.core.dataset_builder audit golden/ops-bot --skill ops-bot
python -m evolution.core.dataset_builder compare-sampling golden/intel-bot --k 9 --trials 100
```

`audit` prints the split sizes, the number of linked groups, diversity metrics and
leakage findings. It exits 1 on a validation error or a hard leak. Pass
`--expected-threshold` (default `0.9`) and `--min-expected-tokens` (default `4`)
to tune cross-split `expected_behavior` overlap warnings, or
`--fail-on-expected-leak` to exit 1 when rubric overlap is reported.

### Check a rebuilt holdout against an earlier run

```bash
python -S -m evolution.core.dataset_builder audit datasets/current --previous datasets/previous
```

A fixed seed does not freeze assignments when the roster changes. Keep the
actual split files from each run. `--previous` requires the previous directory's
`train.jsonl` and `val.jsonl` (either may be empty, not both), and a nonempty
current holdout. It never recreates the old split from a golden file. Run it
once per earlier dataset used to develop the candidate. Repeating `--previous`
in one command is an error. Use one ID namespace.

For the current dataset, if **any** split file is present, history mode requires
all three (`train.jsonl`, `val.jsonl`, `holdout.jsonl`). Empty train and
validation files are fine. It will not substitute a freshly generated holdout
when saved files are missing. Pass `golden.jsonl` explicitly to request a new
split, or use a directory containing only the golden source. Use a fixed snapshot
while auditing; the command does not lock a directory against concurrent edits.

The ordinary audit still runs. A current holdout row matching an earlier train
or validation row by normalized task, case ID or stable group makes the command
exit 1. `previous_exposure` gives the first prior location for each matching key
and a one-based holdout position. Count distinct holdout positions, not findings.
The report does not print matched values. An unchanged holdout alone does not
trigger this check. This is an offline diagnostic, not an automatic promotion
rule or a record of which examples a model actually saw.

Group checks use the resulting current group and saved prior group. Positional
labels such as `linked:3` or `linked:3:` are local to one build and ignored.
Keep stable source IDs: missing or rewritten groups, dependencies that cross
only through a reference, semantic paraphrases and repeated evaluation on the
same holdout can escape this comparison. Passing is not proof of independence.
