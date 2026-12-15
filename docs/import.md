# Session import: ranking, Claude transcripts, provenance

Lane `revive/import`. Salvages #149 (rank before cap), #26 (recall; offline
part only), #40 (Claude Code project transcripts), #211 (conversation-level
splits) and the ingestion slice of issue #54.

## Behaviour

- **Optional judge input alignment.** Add `--score-saved-task` alongside
  `--allow-session-data` on the importer or on skill evolution with
  `--eval-source sessiondb`. The relevance model receives the saved task
  (first 2,000 raw characters, then scrubbed) instead of the first 1,000
  scrubbed characters. This can send more private text and cost more. The
  reply stays capped at 1,000 characters. Candidates where the saved cut
  would expose a fragment hidden by full-text redaction are skipped rather
  than transmitted in this mode. The saved task itself can still be incomplete.
  Relevance scoring uses `--model` on import and `--eval-model` during skill
  evolution, not the separate `--judge-model`. Neither default scoring nor
  the dataset size limit changes.

- **Pair Hermes prompts with answers, not tool progress.** In SQLite and legacy
  JSON sessions, skip assistant text attached to a tool call and take the first
  nonblank reply without calls. A new user turn ends the search; unfinished
  turns keep an empty response. Secret-bearing assistant text still drops the
  pair. Without tool metadata, the legacy first-nonblank rule applies.

- **Assign families before ranking.** For external datasets, hash the opaque group
  with SHA-256 and use its low two bits (0/1 train, 2 validation, 3 holdout).
  Rank, sample, cap and judge separately within each partition. Slots repeat
  train, validation, holdout, train. Unused slots stay empty; do not backfill
  from another partition. Small imports can lack a holdout even with many groups.
  Rebuild previous imports and do not treat previously exposed groups as fresh.
  A changed lineage root can change assignment. Quarantine prompts matching
  across splits after the saved 2,000-character cap and redaction, using the
  optimizer’s case-folded word sequence and normalizing whitespace. This can
  group distinct punctuation variants (such as `x < y` and `x > y`) that the
  optimizer would otherwise reject as duplicate votes. This global exclusion can affect eligibility;
  it does not change assignment. It is not a near-duplicate detector.
- **Rank before cap.** `RelevanceFilter.filter_and_score` scores every message
  with `SkillRanker` (original heuristic strength + IDF-weighted terms from the
  whole skill body + phrases from name/description/headings), sorts by score,
  drops duplicate prompts (case/whitespace-insensitive, across sources), and
  only then applies the `max_examples * 3` judge budget. `_is_relevant_to_skill`
  is unchanged; `_relevance_score(...) > 0` equals it.
- **Claude projects are opt-in.** `ClaudeCodeImporter.extract_messages()` still
  reads only `history.jsonl`. `include_projects=True` (CLI `--claude-projects`,
  library `build_dataset_from_external(..., claude_projects=True)`) adds
  prompt/reply pairs from `PROJECTS_DIR/<dir>/<session>.jsonl`. Symlinks and
  nested subagent transcripts are ignored; sidechain/meta/slash-command records
  are skipped; tool results continue a turn.
- **Session boundaries.** A short, secret-bearing or synthetic prompt closes
  the current turn, so its reply is discarded instead of attaching to an older
  prompt (#40 bug). A `sessionId` change also closes the turn.
- **Opaque groups.** `EvalExample.group` is now `sha256(source, session)[:16]`
  (or source + normalized prompt when no ID), so raw session IDs are not saved
  and ID-less repeats cannot straddle splits.
- **Hermes state.db lineage.** Compression may assign a new ID mid-conversation.
  Pair turns inside each physical session, but hash the root of `parent_session_id`
  for splitting and dry-run conversation counts. Follow metadata beyond the
  import cap without importing extra messages. Forks stay together conservatively;
  siblings with the same missing parent share its key. A cycle uses its smallest
  ID. Without parent metadata, grouping remains per session. Rebuild old splits;
  saved hashes cannot recover ancestry.
- **Provenance.** `provenance.jsonl` beside the splits: split, index, source,
  group, hashed project, extraction reason (`heuristic`/`sampled`), heuristic
  score, prompt hash, transcript kind. No raw IDs, paths or text.
  For model-generated examples, `rubric_source` is `model_generated`, not
  inferred from the conversation source. `judge_task_chars` and
  `judge_input_matches_saved_task` describe the user-message field passed to
  the relevance scorer, not provider delivery or completeness of the original
  request. `saved_task_sha256` and `rubric_sha256` are full SHA-256 hex digests
  of the saved task and expected behavior (UTF-8, `surrogatepass`); the old
  `task_sha256` remains the short raw-input fingerprint. Missing provenance is
  unknown, not verified. Hashes help detect stale pairings, not authenticate
  authority. Keep the sidecar private. No scoring or prompt changes.
- **Redaction.** Extra secret formats (JWT, `scheme://user:pass@`, any PEM
  private key, Google/GitLab/HF/Stripe/npm/Slack, `api_key=`). Judge output that
  echoes a secret is dropped. Home paths become `~`, e-mails `<email>` in saved
  fields. Both scoring modes screen the full prompt and reply before slicing.
  Quoted assignments in pasted JSON and escaped JSON are checked, including
  `password`, `secret`, `client_secret`, `access_token` and long `token` values.
  This is heuristic: unlabeled secrets, short generic tokens and unusual
  encodings may be missed. Review the source before opting in.
- **Dry run** reports availability, messages, replies, conversations and
  heuristic candidates per source, with no model call.

## Parent wiring for `evolution/skills/evolve_skill.py` (not in this lane)

```python
@click.option("--claude-projects", is_flag=True,
              help="Also mine ~/.claude/projects transcripts (needs --allow-session-data)")
# add claude_projects param to main() and evolve(), then:
dataset = build_dataset_from_external(..., max_examples=..., claude_projects=claude_projects)
if not dataset.holdout:   # from #211
    console.print("[red]✗ Too few independent conversations for a holdout[/red]")
    sys.exit(1)
```

## Local lineage audit

`python -m tests.core.bench_lineage /path/to/state.db` reads a local database
read-only, checks grouping against an independent undirected graph traversal,
then runs the real splitter for seeds 0–99 with both grouping policies. Use a
stable database since the oracle and importer read separately. Only aggregate
counts are printed on success; no judge, export or model calls. The audit keeps
the first occurrence per normalized prompt **before** skill ranking and judging.
Shared means another turn from the same linked family occurs in train or val,
not that an answer was copied. Seed ranges measure sensitivity on one corpus,
not independent replications or bias in any historical score.

## Benchmark (offline, synthetic, stub judge)

`../import-bench.py <main-tree> <worktree>`: 440 prompts, 40 labelled relevant
mostly late in history, 5 seeds x max_examples {20,50}.

| | main | this lane |
|---|---|---|
| relevant prompts reaching the judge | 9.8% | 75% |
| examples produced (mean) | 3.9 | 30.0 |
| judge calls (mean) | 105 | 85 |
| negative control (no relevant) examples | 0 | 0 |

## Limits

- Corpus is synthetic and written by the implementer; real-history recall is
  unmeasured. No LLM keyword expansion (#26) — offline only.
- Group hashes are unsalted; a guessable session ID can be confirmed by hashing.
- Secret detection still drops rather than redacts; patterns are heuristic.
- `evolve_skill.py` holdout guard and `--claude-projects` need parent wiring.
- benchmark_gate / pr_builder parts of #54 are out of scope.
