# 🧬 Hermes Agent Self-Evolution

> **Research scope:** Historical local probe results are diagnostic controls, not evidence of current Hermes performance. Routing collection and local skill probes require an explicit `EVOLUTION_LOCAL_MODEL` (`qwen4:35b` or `nemotron-3-super:latest`); continuation requires `--model`. These are local tags, not Portal model IDs. Verify installed weights and record the digest before interpreting a run. Offline replay needs no inference.

**Evolutionary self-improvement for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

Hermes Agent Self-Evolution uses DSPy + GEPA (Genetic-Pareto Prompt Evolution) to automatically evolve and optimize Hermes Agent's skills, tool descriptions, system prompts, and code — producing measurably better versions through reflective evolutionary search.

**No GPU training required.** Everything operates via API calls — mutating text, evaluating results, and selecting the best variants. ~$2-10 per optimization run.

## How It Works

```
Read current skill/prompt/tool ──► Generate eval dataset
                                        │
                                        ▼
                                   GEPA Optimizer ◄── Execution traces
                                        │                    ▲
                                        ▼                    │
                                   Candidate variants ──► Evaluate
                                        │
                                   Constraint gates (tests, size limits, benchmarks)
                                        │
                                        ▼
                                   Best variant ──► PR against hermes-agent
```

GEPA reads execution traces to understand *why* things fail (not just that they failed), then proposes targeted improvements. ICLR 2026 Oral, MIT licensed.

## Quick Start

```bash
# Install
git clone https://github.com/NousResearch/hermes-agent-self-evolution.git
cd hermes-agent-self-evolution
pip install -e ".[dev]"

# Point at your hermes-agent repo (auto-discovered at ~/.hermes/hermes-agent otherwise)
export HERMES_AGENT_REPO=~/.hermes/hermes-agent

# Evolve a skill (synthetic eval data)
python -m evolution.skills.evolve_skill \
    --eval-model "${EVAL_MODEL:?choose the task model}" --optimizer-model "${OPTIMIZER_MODEL:?choose the reflection model}" \
    --skill github-code-review \
    --iterations 10 \
    --eval-source synthetic

# Only for approved data: sends session text to model providers and stores local artifacts.
# Includes Claude Code, Copilot and Hermes. Secret filtering is NOT anonymization.
python -m evolution.skills.evolve_skill \
    --eval-model "${EVAL_MODEL:?choose the task model}" --optimizer-model "${OPTIMIZER_MODEL:?choose the reflection model}" \
    --skill github-code-review \
    --iterations 10 \
    --eval-source sessiondb --allow-session-data

# Re-use a saved dataset, or a hand-written golden set
python -m evolution.skills.evolve_skill \
    --eval-model "${EVAL_MODEL:?choose the task model}" --optimizer-model "${OPTIMIZER_MODEL:?choose the reflection model}" \
    --skill github-code-review \
    --eval-source golden --dataset-path datasets/skills/github-code-review
```

`--skill` takes a skill name (searched in the hermes-agent `skills/` and
`optional-skills/` trees, then `$HERMES_HOME/skills`) or a path to a
`SKILL.md` / skill directory.

### Models and providers

Models are [LiteLLM model strings](https://docs.litellm.ai/docs/providers).
Live runs require both model flags. `--dry-run` needs neither and does not check model availability. Set `EVAL_MODEL` and `OPTIMIZER_MODEL` in the quick start to provider-qualified IDs you have provisioned. The separate external importer also requires `--model` for scoring, independently of session consent.

`--eval-model` runs the skill and supplies the default judge and dataset model;
`--optimizer-model` writes GEPA's reflective edits and should be the stronger
model. Any OpenAI-compatible endpoint works through LiteLLM's standard
environment variables:

```bash
export OPENAI_BASE_URL=https://inference-api.nousresearch.com/v1
export OPENAI_API_KEY=...
python -m evolution.skills.evolve_skill --skill arxiv \
    --eval-model openai/qwen/qwen4-35b-a3b --optimizer-model openai/qwen/qwen4-max
```

### What a run does

1. Builds a train/val/holdout dataset (`synthetic`, `sessiondb`, or `golden`).
2. Installs the skill body as the instructions of a DSPy module and runs
   **GEPA** (default) or **MIPROv2** (`--optimizer mipro`) on it. Fitness is
   an LLM judge scoring each response against the example's rubric, and its
   written feedback is what GEPA reflects on (`--metric heuristic` is a free,
   much weaker keyword-overlap proxy). GEPA's proposals are checked against the
   size, growth and content-retention limits below as they're made, and
   repaired or discarded when they break them.
3. Validates the reassembled `SKILL.md` (frontmatter + evolved body).
4. Scores baseline and evolved skill on the held-out examples and runs a
   paired permutation test. The run only counts as **improved** when the gain is
   positive *and* significant (p < 0.05) — a 5-example holdout needs a clean
   sweep to get there, so grow the dataset to make smaller gains detectable.
   For grouped data, each conversation gets one vote (its mean score), not
   one per turn. After dataset construction, `--apply` skips optimization if
   even a clean sweep cannot reach significance. Dataset generation or mining
   may already have used model calls. Omit `--apply` to explore anyway; the
   same warning appears but the run continues. Five votes are a minimum,
   not a guarantee that a real gain will be detected.
   Repeated normalized tasks and overlapping conversation
   groups are rejected. Before optimization, the CLI warns about pairs of tasks across splits
   with token-set Jaccard similarity ≥ 0.90. Check these for repeated requests before trusting
   a gain. Similar wording can mean opposite things, so the warning never moves or drops rows.
   `near_duplicate_pairs_by_split` in completed run metrics counts pairs, not individual tasks.
   A zero count does not rule out paraphrases. Keep a fresh holdout for each independent claim;
   reusing it to select among runs invalidates the nominal significance.
   An incomplete holdout gives no verdict. For non-streaming Chat Completions,
   the skill pipeline requires an explicit `finish_reason: "stop"` on the
   returned message, even if its text parses. A heuristic run cannot `--apply`.
   Significant keyword gains record `proxy_gain` and exit 3, not `improved`:
   adding words like “decimal sum” can raise overlap while breaking a numeric-only
   contract. Reproduce with `python -m tests.skills.check_proxy` (32 local Ollama
   calls, `qwen2.5:3b-instruct`). This is a contrastive control, not an estimate of
   how often optimizers game a metric. A judge score is also not ground truth.
5. Writes `baseline_skill.md`, `evolved_skill.md`, `skill.diff`, `metrics.json`
   and the optimizer logs to `output/<skill>/<timestamp>/`. `--apply`
   overwrites the source `SKILL.md`, and only for an improved run.
   `elapsed_seconds` measures from dataset construction through the run's
   verdict or stop, excluding initial setup and any later `--apply` write.
   `optimization_seconds` measures optimizer setup and compilation only, when
   completed. Older completed runs stored only this shorter interval in
   `elapsed_seconds`; don't compare those values as total run times.

`metrics.json` breaks down `lm_budget.calls` by role in `lm_budget.calls_by_stage`.
`before_run` separates prior charges on a reused factory. The other entries
cover dataset construction, optimization, lesson probes and holdout scoring.
An empty entry means the stage used no calls; skipped stages are absent.
These are shared budget charges (including cache hits), not HTTP attempts,
tokens or dollars. Refused calls are counted separately in `refused_calls`.
Use a dedicated factory per concurrent run to keep the breakdown attributable.

| Exit code | Meaning |
|-----------|---------|
| 0 | Improved: passed every constraint and significantly beat the baseline |
| 1 | Error (skill not found, bad arguments, provider failure) |
| 3 | No deployable improvement: unchanged, failed constraints, or gain not significant |
| 4 | Skipped: need ≥2 train and ≥1 holdout row; `--apply` also needs ≥5 independent holdout votes at α=0.05 |

`python -m evolution.core.dataset_builder audit PATH` exits nonzero for repeated
skill tasks even within one split. `repeated_tasks` gives one-based positions
in the loaded splits, not source line numbers. The optimizer ignores case and
punctuation around words when identifying repeats. If different answers share
one visible task, include the missing evidence or remove the ambiguity; changing
case IDs alone cannot distinguish the inputs.

### Observed token usage

`metrics.json` → `lm_budget.observed_usage` reports DSPy usage by role, including
usage returned before a failure. `entries` counts nonempty usage records, not
requests. Each token sum has its own coverage count: `cache_read_tokens: 0`
with `cache_read_tokens_entries: 1` means one explicit zero. A missing field
means no observation. Cache reads and writes are part of `prompt_tokens`.

These are partial observations, **not a bill**. Replayed responses and fresh
responses without usage can both have no entry. DSPy may combine several
candidates into one entry, even when some lack usage. Do not infer request
counts, complete coverage, or provider charges from these sums.

### Literal answers without a model judge

For tasks with one canonical answer, use `--eval-source golden --metric exact`.
The default judge rejects golden datasets containing `exact:` or `json:` labels
in any split before inference. Separate prose rubrics from these contracts;
do not remove the prefixes to bypass the check. An empty `judge` field does
not change an exact label. Combining a nonempty `judge` with an `exact:` or
`json:` answer in the same row is rejected at load time, with file and line.
Exact runs cannot `--apply`.
Every split must label `expected_behavior` as `exact:<answer>` (e.g. `exact:43`)
or `json:<object>` (e.g. `json:{"path":"demo.txt","offset":1}`). JSON compares
keys and typed values, not formatting or key order. Arrays remain ordered. Reject
duplicate keys, non-integer numbers and surrounding prose. Invalid labels abort;
nonblank malformed responses score zero. No tools are executed. This measures
an explicit argument contract, not runtime equivalence under tool defaults.

**Four demonstrations did not improve file argument accuracy on either modern
route tested.** On the 12 existing `tests.skills.check_file_contract.transfer()`
requests, the same `BASE` vs `DEMOS` comparison gave:

| Nous API model | JSON matches (base → demos) | Prompt tokens | Output tokens | Billed USD |
| --- | --- | --- | --- | --- |
| `anthropic/claude-opus-5.5` | 11 → 11 | 1,356 → 3,744 | 480 → 346 | 0.015024 → 0.021896 |
| `openai/gpt-6.3-astra` | 11 → 11 | 1,006 → 2,638 | 252 → 258 | 0.018128 → 0.031424 |

At `e130f22`, send each prompt as system and the request as user, no tools,
medium reasoning, 1,536 output cap, one draw per arm. Alternate the first arm
in two-row blocks. All 48 responses stopped normally, with zero reported cache
reads/writes. The only structural miss in every arm was explicit `offset: 1`
for the first 17 lines. Keep this a miss under the omit-unspecified contract.
Separately, replaying the arguments on a controlled fixture through Hermes
`read_file` and `search_files` returned the requested lines or matches in all
48 cases. Compact sorted string comparison alone scored Opus 0 → 3 and Astra
3 → 3: it rewards serialization even when behavior does not change.

The earlier 2 → 6 JSON result on Qwen 2.5 3B (`9a861b2`) is historical, not
an estimate for current agents. The original script uses a different local
transport and generation settings. This small replication compares prompts
within each route, not vendors, native tool selection or end-to-end tasks.

For `exact:` labels:
The scorer strips surrounding whitespace only: `43.0` does not match `43`.
This is not a numerical equivalence test. No judge requests; generation and
reflection still use models. GEPA receives mismatch feedback without the literal
label. This is not a secrecy boundary: use only shareable training examples.
`--apply` remains disabled for this mode. Check labels independently; passing
one fixed dataset does not establish generalization.

Calibration: `python -m tests.skills.check_judge_calibration` sends 32 judgments
through the real DSPy judge to local Ollama, cache off. DSPy adapter fallbacks
can issue additional requests. On Qwen 2.5 3B Instruct, both the correct sum and
an off-by-one answer received maximum correctness on all 16 inputs. Exact scoring
accepted 16/16 correct strings and 0/16 distractors. Synthetic arithmetic only;
this is not an estimate for other judges or open-ended tasks.

## Verified code search (experimental, offline)

With Lean 4.36.0 on PATH run `python -m evolution.code.summary`. No model, session history, or target checkout is used. The output is a JSON report, not an automatic patch. `--budget 100` demonstrates an inconclusive search (exit 3).

The example asks: given positive summary lengths and an equal character share, find the greatest common cap up to a ceiling whose sum of clipped lengths fits the original batch allowance. Equal sharing wastes space on (1,3) at share 2. Even a single redistribution fails on (1,1,4,6) at share 3. Search enumerates two baselines and 32 binary-search variants; it replays previous counterexamples before the full fixture set. Each rejection names its obligation and a replayable witness. Adapt `evolution.code.search.synthesize` with a new finite grammar and a trusted checker for other small pure decisions.

To measure the frozen winner separately, save the command output to `report.json` then run `python -m evolution.code.replay report.json`. This uses 1,000 deterministic synthetic batches, or pass `--lengths path.json` for a trusted local array of arrays of positive lengths (not transcripts). It checks the winner against the pinned search, not a cryptographic signature, and reports paired rescues, regressions, ties and characters retained before formatting. Scores are counterfactual at each share; not measured fleet traffic or a claim about task success.

The hand-written Lean reference proves termination, bounds, feasibility and maximality for any list of natural lengths, given share <= ceiling. The CLI also compares its executable output to the selected Python program on the finite grid. **The proof is about Lean, not Python, token counts, formatting, redaction or end-user quality.** The digest binds the reviewed sources, candidate order and cases; after reviewing intentional changes compare `--fingerprint` and update `challenge.sha256` separately. Use LF checkouts. This is drift detection in a trusted workspace, not a hostile-code sandbox or independent proof of the spec. No generated source is executed.

## What It Optimizes

| Phase | Target | Engine | Status |
|-------|--------|--------|--------|
| **Phase 1** | Skill files (SKILL.md) | DSPy + GEPA | ✅ Implemented |
| **Phase 2** | Tool descriptions | DSPy + GEPA | 🔲 Planned |
| **Phase 3** | System prompt sections | DSPy + GEPA | 🔲 Planned |
| **Phase 4** | Tool implementation code | Darwinian Evolver | 🔲 Planned |
| **Phase 5** | Continuous improvement loop | Automated pipeline | 🔲 Planned |

## Engines

| Engine | What It Does | License |
|--------|-------------|---------|
| **[DSPy](https://github.com/stanfordnlp/dspy) + [GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution — reads execution traces, proposes targeted mutations | MIT |
| **[Darwinian Evolver](https://github.com/imbue-ai/darwinian_evolver)** | Code evolution with Git-based organisms | AGPL v3 (external CLI only) |

## Guardrails

Every evolved variant must pass:
1. **Size limits** — Skills ≤15KB, tool descriptions ≤500 chars
2. **Growth limit** — At most +20% over the baseline skill
3. **Content retention** — Keeps ≥80% of the baseline's commands, flags, paths and code snippets, at least half the body, and marked warning lines. GEPA asks for a repair before scoring a proposal that violates these checks or embeds a second skill header. The full file is still checked before holdout.
4. **Valid structure** — YAML frontmatter with `name` + `description`, non-empty body
5. **Full test suite** (`--run-tests`) — run `pytest tests/ -q` in a disposable local clone of HEAD with the evolved skill in place. Only use trusted repositories; this is not sandboxing. The source skill must match a tracked file. Uses the original venv or current interpreter. Tests may not exercise skill semantics.
   Nested skill headers, removal of over half the body and edits to lines starting with Warning, Important, Caution, Incident or Never also fail. Review other prose manually.
6. **Significant holdout gain** — see above
7. **Human review** — evolved skills are written to `output/` for review; nothing is committed upstream automatically

## Full Plan

See [PLAN.md](PLAN.md) for the complete architecture, evaluation data strategy, constraints, benchmarks integration, and phased timeline.

## License

MIT — © 2026 Nous Research
