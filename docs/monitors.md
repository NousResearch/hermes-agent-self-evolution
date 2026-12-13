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
* **Integrity**: the body hashes of `baseline_skill.md` and
  `evolved_skill.md` are recomputed and compared with `baseline_sha256` and
  `evolved_sha256`. Missing artifacts are flagged.
* **Live state**: `baseline` means not applied, `evolved_applied`, `drifted`
  means edited since, and `missing`. The tool reads `skill_path` only when it
  names a `SKILL.md`. Pass `--no-live` to skip reading it.
* **Symlinks**: symlinked skill or run directories are skipped.

## Measured on real data (aarch64, Python 3.14)

| Input | Skills | Wall | Inventory | Dedup | RSS |
|---|---|---|---|---|---|
| Bundled `skills/` + `optional-skills/` (`../hermes`) | 185 | 0.56–0.64 s | 0.085 s | 0.19 s | 139 MB |
| 20× copy of `skills/` + 3 symlink traps | 860 | 1.6 s | 0.37 s | 0.91 s | 222 MB |
| 40× copy of `skills/` + `optional-skills/` | 7,400 | 3.9 s | 3.3 s | 0.20 s | 302 MB |

The 7,400-skill row used 8.4 s and 1.4 GB before the change to shingle each
distinct body once.

* **Bundled library**: no shadowed lookups, exact duplicates, or name
  collisions. At `--near-threshold 0.5` it reports one near-duplicate pair:
  `mlops/pytorch-fsdp` and `mlops/training/unsloth` (0.559). The three
  datasets under `live/datasets/skills` are ready.
* **Real run outputs** (`live/output`): 3 runs with metrics (`no_change`,
  `constraints_failed`, `not_improved`) and 4 `incomplete` runs. All
  recorded hashes match the saved artifacts.

## Limitations

* Near-duplicate detection is lexical. It doesn't catch paraphrases, and
  with more than 25 near-identical copies of the same text, all shared
  shingles are skipped, so those copies won't be flagged as near
  duplicates. Exact copies are still caught by hash.
* Readiness counts non-empty JSONL lines and doesn't validate the
  `EvalExample` fields.
* Shadowing is reported per lookup key. It doesn't model `HERMES_HOME`
  profile switching.
* `runs` trusts the `skill_path` in `metrics.json` when reading the live
  state. Use `--no-live` for runs copied from another machine.
* There is no cross-device sync or merge workflow (issue #29's lifecycle
  layer). This tool only produces the evidence for one.
