# Session import: ranking, Claude transcripts, provenance

Lane `revive/import`. Salvages #149 (rank before cap), #26 (recall; offline
part only), #40 (Claude Code project transcripts), #211 (conversation-level
splits) and the ingestion slice of issue #54.

## Behaviour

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
- **Provenance.** `provenance.jsonl` beside the splits: split, index, source,
  group, hashed project, extraction reason (`heuristic`/`sampled`), heuristic
  score, prompt hash, transcript kind. No raw IDs, paths or text.
- **Redaction.** Extra secret formats (JWT, `scheme://user:pass@`, any PEM
  private key, Google/GitLab/HF/Stripe/npm/Slack, `api_key=`). Judge output that
  echoes a secret is dropped. Home paths become `~`, e-mails `<email>` in saved
  fields.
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
