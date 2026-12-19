![forbid unsafe_code: enforced](https://img.shields.io/badge/%23%21%5Bforbid%28unsafe__code%29%5D-enforced-6D28D9?style=flat-square)
![Zero Runtime Python](https://img.shields.io/badge/Runtime%20Python-0%20files-3B0764?style=flat-square)

# Hermes Agent Self-Evolution

> **Research scope:** Historical local probe results are diagnostic controls, not evidence of current Hermes performance. Routing collection and local skill probes require an explicit `EVOLUTION_LOCAL_MODEL` (for example `<local-model-tag>`); continuation requires `--model`. These are local tags, not Portal model IDs. Verify installed weights and record the digest before interpreting a run. Offline replay needs no inference.

**Evolutionary self-improvement for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

Hermes Agent Self-Evolution uses GEPA (Genetic-Pareto Prompt Evolution) to automatically evolve and optimize Hermes Agent's skills, tool descriptions, system prompts, and code — producing measurably better versions through reflective evolutionary search.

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
# Build the pure-Rust evolve binary
git clone https://github.com/NousResearch/hermes-agent-self-evolution.git
cd hermes-agent-self-evolution
cargo build --release

# Point at your hermes-agent repo (auto-discovered at ~/.hermes/hermes-agent otherwise)
export HERMES_AGENT_REPO=~/.hermes/hermes-agent

# Run an offline skill preflight (synthetic eval data)
./target/release/evolve skill --skill github-code-review \
    --eval-model "${EVAL_MODEL:?choose the task model}" --optimizer-model "${OPTIMIZER_MODEL:?choose the reflection model}" \
    --dataset-mode synthetic \
    --max-iterations 10 \
    --dry-run

# Only for approved data: sends session text to model providers and stores local artifacts.
# Includes supported coding-agent and Hermes session data. Secret filtering is NOT anonymization.
./target/release/evolve skill --skill github-code-review \
    --eval-model "${EVAL_MODEL:?choose the task model}" --optimizer-model "${OPTIMIZER_MODEL:?choose the reflection model}" \
    --dataset-mode sessiondb --consent-sessions \
    --max-iterations 10 \
    --dry-run

# Re-use a saved dataset, or a hand-written golden set
./target/release/evolve skill --skill github-code-review \
    --eval-model "${EVAL_MODEL:?choose the task model}" --optimizer-model "${OPTIMIZER_MODEL:?choose the reflection model}" \
    --dataset-mode golden --dataset datasets/skills/github-code-review \
    --max-iterations 10 \
    --dry-run

# Convenience wrapper: skill name, optional iteration count, then flags
./evolve.sh github-code-review 10 --dry-run
```

The offline `evolve` command surface validates setup with `--dry-run`; live
optimization is wired through the pipeline API. Other subcommands:

```bash
# Inspect a saved run directory
./target/release/evolve report --run-dir output/github-code-review/<timestamp>

# Validate a skill document or target suite JSON file
./target/release/evolve validate --file path/to/SKILL.md

# Run a verification instrument (for example workload-reach)
./target/release/evolve verify workload-reach panel.json

# Verify the embedded continuation manifest
./target/release/evolve continuation

# Print binary version and workspace crate status
./target/release/evolve version
```

`--skill` takes a skill name (searched in the hermes-agent `skills/` and
`optional-skills/` trees, then `$HERMES_HOME/skills`) or a path to a
`SKILL.md` / skill directory.

### Models and providers

Models are provider-qualified identifiers (for example `<provider>/<model>`).
Live runs require both model flags. `--dry-run` needs neither and does not check model availability. Set `EVAL_MODEL` and `OPTIMIZER_MODEL` in the quick start to provider-qualified IDs you have provisioned.

`--eval-model` runs the skill and supplies the default judge and dataset model;
`--optimizer-model` writes GEPA's reflective edits and should be the stronger
model. The model factory accepts explicit OpenAI-compatible chat-completions
endpoints and key environment variable names; offline preflight resolves
configuration without contacting a provider:

```bash
./target/release/evolve skill --skill arxiv \
    --eval-model "<provider/eval-model>" --optimizer-model "<provider/optimizer-model>" \
    --dry-run
```

Replace the placeholders with the provider-qualified model IDs you provisioned.

### What a run does

1. Builds a train/val/holdout dataset (`synthetic`, `sessiondb`, or `golden`).
2. Wraps the skill body as the instructions of a skill module and runs
   **GEPA** (default) or **MIPROv2** on it. Fitness is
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
   one per turn. Repeated normalized tasks and overlapping conversation
   groups are rejected. Keep a fresh holdout for each independent claim;
   reusing it to select among runs invalidates the nominal significance.
   An incomplete holdout gives no verdict. A heuristic run cannot `--apply`.
   Significant keyword gains record `proxy_gain` and exit 3, not `improved`:
   adding words like “decimal sum” can raise overlap while breaking a numeric-only
   contract. A historical local proxy check used 32 requests against a small
   local model. This is a contrastive control, not an estimate of
   how often optimizers game a metric. A judge score is also not ground truth.
5. Writes `baseline_skill.md`, `evolved_skill.md`, `skill.diff`, `metrics.json`
   and the optimizer logs to `output/<skill>/<timestamp>/`. `--apply`
   overwrites the source `SKILL.md`, and only for an improved run.

| Exit code | Meaning |
|-----------|---------|
| 0 | Improved: passed every constraint and significantly beat the baseline |
| 1 | Error (skill not found, bad arguments, provider failure) |
| 3 | No deployable improvement: unchanged, failed constraints, or gain not significant |
| 4 | Skipped: too few examples (needs ≥2 train and ≥1 holdout) |

The dataset audit API exits nonzero for repeated skill tasks even within one
split. `repeated_tasks` gives one-based positions
in the loaded splits, not source line numbers. The optimizer ignores case and
punctuation around words when identifying repeats. If different answers share
one visible task, include the missing evidence or remove the ambiguity; changing
case IDs alone cannot distinguish the inputs.

### Literal answers without a model judge

For tasks with one canonical answer, use `--dataset-mode golden --metric exact`.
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
route tested.** On the 12 existing file-contract transfer requests, the same
`BASE` vs `DEMOS` comparison gave:

| API model | JSON matches (base → demos) | Prompt tokens | Output tokens | Billed USD |
| --- | --- | --- | --- | --- |
| `<provider>/<model-a>` | 11 → 11 | 1,356 → 3,744 | 480 → 346 | 0.015024 → 0.021896 |
| `<provider>/<model-b>` | 11 → 11 | 1,006 → 2,638 | 252 → 258 | 0.018128 → 0.031424 |

At `e130f22`, send each prompt as system and the request as user, no tools,
medium reasoning, 1,536 output cap, one draw per arm. Alternate the first arm
in two-row blocks. All 48 responses stopped normally, with zero reported cache
reads/writes. The only structural miss in every arm was explicit `offset: 1`
for the first 17 lines. Keep this a miss under the omit-unspecified contract.
Separately, replaying the arguments on a controlled fixture through Hermes
`read_file` and `search_files` returned the requested lines or matches in all
48 cases. Compact sorted string comparison alone scored `<model-a>` 0 → 3 and
`<model-b>` 3 → 3: it rewards serialization even when behavior does not change.

The earlier 2 → 6 JSON result on `<local-model-tag>` (`9a861b2`) is historical, not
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

Calibration: a 32-judgment check sends judgments through the judge to a local
endpoint with cache off. Adapter fallbacks can issue additional requests. On
a small local model, both the correct sum and
an off-by-one answer received maximum correctness on all 16 inputs. Exact scoring
accepted 16/16 correct strings and 0/16 distractors. Synthetic arithmetic only;
this is not an estimate for other judges or open-ended tasks.

## Verified code search (experimental, offline)

With Lean 4.36.0 on PATH, the `hermes-evolve-code` crate provides offline summary synthesis and paired replay. No model, session history, or target checkout is used. The synthesis output is a JSON report, not an automatic patch; a budget of 100 demonstrates an inconclusive search.

The example asks: given positive summary lengths and an equal character share, find the greatest common cap up to a ceiling whose sum of clipped lengths fits the original batch allowance. Equal sharing wastes space on (1,3) at share 2. Even a single redistribution fails on (1,1,4,6) at share 3. Search enumerates two baselines and 32 binary-search variants; it replays previous counterexamples before the full fixture set. Each rejection names its obligation and a replayable witness. Adapt the search crate's `synthesize` API with a new finite grammar and a trusted checker for other small pure decisions.

To measure the frozen winner separately, save the report as `report.json` and use the replay API. This uses 1,000 deterministic synthetic batches, or accepts a trusted local array of arrays of positive lengths (not transcripts). It checks the winner against the pinned search, not a cryptographic signature, and reports paired rescues, regressions, ties and characters retained before formatting. Scores are counterfactual at each share; not measured fleet traffic or a claim about task success.

The hand-written Lean reference proves termination, bounds, feasibility and maximality for any list of natural lengths, given share <= ceiling. The crate also compares the selected Rust program's output to the Lean reference on the finite grid. **The proof is about Lean, not Rust, token counts, formatting, redaction or end-user quality.** The digest binds the reviewed sources, candidate order and cases; after reviewing intentional changes compare the reported fingerprint and update `challenge.sha256` separately. Use LF checkouts. This is drift detection in a trusted workspace, not a hostile-code sandbox or independent proof of the spec. No generated source is executed.

## What It Optimizes

| Phase | Target | Engine | Status |
|-------|--------|--------|--------|
| **Phase 1** | Skill files (SKILL.md) | GEPA | Implemented |
| **Phase 2** | Tool descriptions | GEPA | Planned |
| **Phase 3** | System prompt sections | GEPA | Planned |
| **Phase 4** | Tool implementation code | Darwinian Evolver | Planned |
| **Phase 5** | Continuous improvement loop | Guided pipeline | Planned |

## Engines

| Engine | What It Does | License |
|--------|-------------|---------|
| **[GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution — reads execution traces, proposes targeted mutations | MIT |
| **[Darwinian Evolver](https://github.com/imbue-ai/darwinian_evolver)** | Code evolution with Git-based organisms | AGPL v3 (external CLI only) |

## Guardrails

Every evolved variant must pass:
1. **Size limits** — Skills ≤15KB, tool descriptions ≤500 chars
2. **Growth limit** — At most +20% over the baseline skill
3. **Content retention** — Keeps ≥80% of the baseline's commands, flags, paths and code snippets (an LLM judge can't see why a hard-won detail exists, so deletions are otherwise free)
4. **Valid structure** — YAML frontmatter with `name` + `description`, non-empty body
5. **Full test suite** — run `cargo test --workspace --locked` in a disposable local clone of HEAD with the evolved skill in place. Only use trusted repositories; this is not sandboxing. The source skill must match a tracked file. Tests may not exercise skill semantics.
   Nested skill headers, removal of over half the body and edits to lines starting with Warning, Important, Caution, Incident or Never also fail. Review other prose manually.
6. **Significant holdout gain** — see above
7. **Human review** — evolved skills are written to `output/` for review; nothing is committed upstream automatically

## Full Plan

See [PLAN.md](PLAN.md) for the complete architecture, evaluation data strategy, constraints, benchmarks integration, and phased timeline.

## License

MIT — © 2026 Nous Research
