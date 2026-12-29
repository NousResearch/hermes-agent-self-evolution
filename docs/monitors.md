# Read-only library and run monitor

`python -m evolution.monitor.library` inspects the skill library and the run
directories `evolve_skill` writes. It never edits a skill, dataset, or run
directory, and nothing in it approves, merges, deploys, or schedules anything.

## `skills`: inventory, lookup shadowing, duplicates, snapshot drift

```bash
python -m evolution.monitor.library skills --hermes-repo ~/.hermes/hermes-agent \
    --datasets-root datasets/skills --snapshot state/skills.json
python -m evolution.monitor.library skills --root path/a --root path/b --json
```

* **Roots**: the same ordered roots `find_skill` searches (`skills/`,
  `optional-skills/`, `$HERMES_HOME/skills`), or any `--root` list.
* **Parsing**: uses the YAML frontmatter parser from `skill_module`, so it
  handles multiline YAML. Flags `missing_frontmatter`,
  `invalid_frontmatter_yaml`, `missing_name`, and `empty_body`.
* **Shadowed lookups**: when several files answer to one key, the report
  shows which file `find_skill` returns and which files it hides. A
  directory-name match in a later root still beats a frontmatter-name match
  in an earlier root, so `name: deploy` can be hijacked by an unrelated
  `deploy/` directory. A test checks this against the real `find_skill`.
  Archived skills and other folders Hermes never loads (`EXCLUDED_SKILL_DIRS`
  in `skill_module`) stay in the inventory but are left out of this report.
* **Duplicates** (issue #29): reported only, never merged.
  * Identical bodies, by `body_sha256`. This is the same hash that
    `metrics.json` records.
  * Names that match case-insensitively.
  * Near-duplicate bodies: Jaccard similarity over 5-word shingles, default
    threshold 0.6. Candidate pairs come from an inverted index that skips
    shingles shared by more than 25 distinct bodies, so common boilerplate
    can't make the comparison quadratic. Each distinct body is shingled once.
* **Dataset readiness**: follows `GoldenDatasetLoader`. A dataset is ready
  with `train.jsonl` holding at least `MIN_TRAIN_EXAMPLES` and
  `holdout.jsonl` holding at least `MIN_HOLDOUT_EXAMPLES`, or with a
  `golden.jsonl` large enough to split. `rubric.md` is **not** required.
* **Snapshots**: keyed by `(root, rel_path)`, so two skills with the same
  name never merge into one entry. The diff reports `added`, `removed`,
  `changed`, `moved` (same body at a new path), and `dataset_readiness_lost`.
  Readiness loss requires a ready dataset in the saved snapshot and a failed
  readiness check in the current scan. Use `--datasets-root` for both scans.
  `--write-snapshot` writes atomically, refuses any path inside a skill root,
  and refuses a symlinked target.
* **Symlinks**: symlinked directories are never descended, which also
  prevents loops. A symlinked `SKILL.md` is read only if it resolves inside
  its own root. Broken links, escaping links, and skipped directories go in
  `skipped` and are never dropped silently. Files over 1 MB are skipped.

Exit codes: `0` on success. With `--fail-on-findings`, `1` when anything was
flagged. `2` for usage or IO errors, such as a missing or wrong-schema
snapshot or a refused snapshot path.

## `runs` / `show`: evolution run outputs

```bash
python -m evolution.monitor.library runs --output-dir output [--skill imessage] [--status improved] [--json]
python -m evolution.monitor.library show output/imessage/20261213_053402 --diff
```

Each `<output>/<slug>/<timestamp>/` directory is read as follows:

* **Status and scores** come from `metrics.json`. A run directory without
  `metrics.json` shows as `incomplete` (crashed, interrupted, or still
  running). Unparseable metrics show as `invalid_metrics`.
* **Integrity**: the monitor flags missing required files, unreadable skill
  files and body hashes that differ from the recorded values. An early budget
  stop may save just the baseline and metrics, without hashes. When a failed
  run keeps its candidate separately, `evolved_skill.md` holds the baseline
  and `evolved_candidate.md` holds the candidate. The monitor checks both.
* **Live state**: `baseline` and `evolved_applied` indicate a body match,
  not who copied the file. `evolved_applied` requires an improved judge run
  (legacy improved runs without `fitness` retain that label). A match to a
  different candidate that was not approved for `--apply` is reported as
  `unapproved_candidate_applied`, even for an improved exact-score run.
  Other states are `drifted`, `unrecorded` (no baseline hash), `missing` and
  `unreadable`. The tool reads `skill_path` only when it names a `SKILL.md`.
  Pass `--live` only for trusted local runs; off by default.
* **Symlinks**: symlinked skill or run directories are skipped.

## Limitations

* Near-duplicate detection is lexical. It doesn't catch paraphrases, and
  with more than 25 near-identical copies of the same text, all shared
  shingles are skipped, so those copies won't be flagged as near
  duplicates. Exact copies are still caught by hash.
* Readiness checks loadability and split integrity, not statistical power.
* Shadowing is reported per lookup key. It doesn't model `HERMES_HOME`
  profile switching.
* `runs` trusts the `skill_path` in `metrics.json` when reading the live
  state. Leave `--live` off for untrusted runs.
* There is no cross-device sync or merge workflow (issue #29's lifecycle
  layer). This tool only produces the evidence for one.

### Choose a review queue without reading transcripts

```sh
python -m evolution.monitor.library pick --root ~/.hermes/skills --output-dir ./output -n 5
```

Pass a trusted local skill root and an existing run directory (empty for a cold
start). Uses the adjacent `.usage.json` and local run directory timestamps.
`use_count` already includes successful skill views; adding `view_count` would
double count them. No `skill_usage.db`, message search, inference, or writes.

Only active, used, unpinned and unlocked skills with an unambiguous name in
this root are considered. Hidden directories, linked files and invalid skills
are excluded. Missing or malformed usage is an error. All attempts, including
unfinished ones, cool down for 24 local clock hours. Unrecognized run folder
timestamps exclude the corresponding skill. Never-attempted skills rank
first; then higher use count, older attempt and name break ties. Usage is
cumulative, not a current traffic estimate. Output contains local names and
counts; keep it private. This is a human review queue, not permission to
change a skill or a check of locks in other profiles, aliases or plugins.
