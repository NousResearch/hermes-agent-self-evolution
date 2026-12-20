# Datasets: golden cases, leakage audit, diverse sampling

`hermes-evolve-ingest::dataset_builder` owns evaluation-data generation and golden
loading. `hermes-evolve-dataset` provides the split, persistence, and audit APIs
used by the offline `evolve dataset` commands.

## Golden case format

`GoldenDatasetLoader::load(path, skill, seed, strict)` accepts a `golden.jsonl`
file (or a directory holding one, or a pre-split directory with `train.jsonl`,
`val.jsonl`, and `holdout.jsonl`). Each row is either native:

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

Rows are validated, and failures return a structured Rust error with `file:line`:
invalid JSON, missing input or rubric, wrong types, unknown difficulty,
duplicate `id`, a `must_include` item that is also in `must_avoid`, and a `skill`
that doesn't match the loader's `skill` argument.

## Leakage guarantees

Before a single file is split, `link_related` puts cases into one shared group
when they:

- share an explicit `group`;
- have the same normalized input (case and punctuation ignored);
- are near-duplicates (token Jaccard ≥ 0.9); or
- one case's input mentions another case's `id`. For example,
  knowledge-bot `KB-DR-*` reviews cite `KB-RE-*` rules.

`split_examples` never splits a group, so linked cases always end up in the same split.

`audit_leakage` reports cross-split `duplicate_id`, `shared_group`,
`case_reference` and `duplicate_input` as errors, and `near_duplicate` as a warning.
Each finding's `key` locates the two cases by split and one-based example number
(e.g. `train:2 / holdout:1`), not by task text, ID or group value. Blank lines
do not count as examples. Case references are literal, case-sensitive IDs of at least four characters in
input text, bounded by characters other than word characters and hyphens or by
string edges. This cannot detect paraphrases or references to missing records.
The golden loader rejects pre-split directories with errors when `strict` is true;
the standalone audit reports them with a nonzero status. Clean pre-split suites
keep their assignments and reconstruct hard links within splits so dependent
holdout rows count as one unit, not separate votes.

The Rust integration contracts `duplicates_and_case_references_are_linked_before_splitting`
and `unlinked_split_would_leak_and_linking_prevents_it` exercise these split
guarantees on curated-style cases. They are loader checks, not evidence that a
past run leaked.

### Exact near-duplicate checks beyond 3,000 rows

Both grouping and auditing use [prefix filtering (Xiao et al., §3, Lemma 1)](https://archives.iw3c2.org/www2008/papers/pdf/p131-xiaoA.pdf), not an approximate index. A qualifying pair must share at least `threshold × size` tokens for each set. Under a common ordering, its earliest shared token must occur early enough in each set to leave room for that overlap. Index only those prefixes, rare tokens first, and verify candidates with the original Jaccard function. Empty sets match one another. Dense inputs can still require quadratic work, as can the separate all-pairs diversity summary.

## Diverse sampling

`select_diverse(examples, k, seed)` performs seeded, category-stratified max-min
selection. `compare_sampling` measures it against uniform seeded sampling and is
available as a Rust library API, not a separate `evolve` subcommand. Synthetic
generation links declared scenario families before dropping near-duplicate cases
(`dedupe_near_duplicates`) and splitting. These diversity measurements are
lexical proxies; they don't show that held-out scores improve.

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
evolve dataset audit golden/ops-bot
evolve dataset split golden/intel-bot/golden.jsonl --out datasets/intel-bot --seed 0
```

`audit` prints the split sizes, the number of linked groups, repeated tasks,
diversity metrics and leakage findings. Use the global `--json` flag for the
structured report. It exits 1 on a validation error, repeated task, or hard leak.

### Check a rebuilt holdout against an earlier run

```bash
evolve dataset audit datasets/current --previous datasets/previous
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
