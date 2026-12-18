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
   one per turn. Repeated normalized tasks and overlapping conversation
   groups are rejected. Keep a fresh holdout for each independent claim;
   reusing it to select among runs invalidates the nominal significance.
   An incomplete holdout gives no verdict. A heuristic run cannot `--apply`.
   Significant keyword gains record `proxy_gain` and exit 3, not `improved`:
   adding words like “decimal sum” can raise overlap while breaking a numeric-only
   contract. Reproduce with `python -m tests.skills.check_proxy` (32 local Ollama
   calls, `qwen2.5:3b-instruct`). This is a contrastive control, not an estimate of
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

`python -m evolution.core.dataset_builder audit PATH` exits nonzero for repeated
skill tasks even within one split. `repeated_tasks` gives one-based positions
in the loaded splits, not source line numbers. The optimizer ignores case and
punctuation around words when identifying repeats. If different answers share
one visible task, include the missing evidence or remove the ambiguity; changing
case IDs alone cannot distinguish the inputs.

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
| **Phase 2** | Tool descriptions | DSPy + GEPA | 🟡 Candidate-only gate/report contract implemented |
| **Phase 3** | System prompt sections | DSPy + GEPA | 🟡 Design + execution Seed draft + readiness manifest recorded |
| **Phase 4** | Tool implementation code | Darwinian Evolver | 🟡 Candidate-only scaffold, freeze gates, and lifecycle guards implemented |
| **Phase 5** | Continuous improvement loop | Automated pipeline | 🟡 Readiness manifest recorded; unattended loop not deployed |

## Engines

| Engine | What It Does | License |
|--------|-------------|---------|
| **[DSPy](https://github.com/stanfordnlp/dspy) + [GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution — reads execution traces, proposes targeted mutations | MIT |
| **[Darwinian Evolver](https://github.com/imbue-ai/darwinian_evolver)** | Code evolution with Git-based organisms | AGPL v3 (external CLI only) |

## Guardrails

Every evolved variant must pass:
1. **Size limits** — Skills ≤15KB, tool descriptions ≤500 chars
2. **Growth limit** — At most +20% over the baseline skill
3. **Content retention** — Keeps ≥80% of the baseline's commands, flags, paths and code snippets (an LLM judge can't see why a hard-won detail exists, so deletions are otherwise free)
4. **Valid structure** — YAML frontmatter with `name` + `description`, non-empty body
5. **Full test suite** (`--run-tests`) — run `pytest tests/ -q` in a disposable local clone of HEAD with the evolved skill in place. Only use trusted repositories; this is not sandboxing. The source skill must match a tracked file. Uses the original venv or current interpreter. Tests may not exercise skill semantics.
   Nested skill headers, removal of over half the body and edits to lines starting with Warning, Important, Caution, Incident or Never also fail. Review other prose manually.
6. **Significant holdout gain** — see above
7. **Human review** — evolved skills are written to `output/` for review; nothing is committed upstream automatically

## Phase 2 Candidate-Only Report Contract

Phase 2 tool-description work currently emits review artifacts only. It does **not** patch active Hermes Agent tool schemas, registry entries, source files, or runtime configuration.

```bash
python -m evolution.tools.evolve_tool_descriptions \
    --hermes-repo ~/.hermes/hermes-agent \
    --output-dir output/tool-description/<run-name>
```

Each run writes:
- `inventory.json` — read-only Hermes tool inventory snapshot.
- `candidate_descriptions.json` — generated candidate descriptions plus normalized parameter descriptions.
- `candidate.diff` — baseline-vs-candidate description diff.
- `candidate_only_report.json` — canonical Phase 2 report intended for review, smoke checks, and CI/automation gates.

`candidate_only_report.json` has these top-level contract fields:

| Field | Contract |
|-------|----------|
| `phase` | Currently `"2D"` for candidate generation plus formal cross-tool gate. |
| `mode` | Always `"candidate-only"`. |
| `apply_ready` | Always `false`; the report must not contain an apply payload. |
| `summary` | Human-readable run summary. |
| `candidate_count` | Number of candidate tool descriptions evaluated. |
| `metrics` | Candidate-quality metrics only: selection accuracy, wrong-tool avoidance, cue coverage, constraint pass rate, per-case results, and candidate-quality warnings. |
| `candidates` | Baseline/candidate description pairs, normalized parameter descriptions, and `description_delta`. |
| `phase_index_executed` | Phase markers included in the run, currently `["2A", "2B", "2C", "2D"]`. |
| `phase2d_gate` | Formal pass/fail gate result. The candidate-generation CLI exits non-zero when `phase2d_gate.passed` is `false`; the schema smoke check validates structure and can accept a structurally valid failed-gate report. |
| `inventory_metadata` | Inventory/environment metadata, including import warnings that are **not** candidate-quality warnings. |
| `artifacts` | Paths to `inventory.json`, `candidate_descriptions.json`, and `candidate.diff`. |

The formal Phase 2D gate now uses the expanded 45-case golden set unless callers explicitly supply another case set. Default thresholds are:
- `min_case_count = 45`
- `min_selection_accuracy = 0.70`
- `min_wrong_tool_avoidance = 0.70`
- `max_per_tool_regression = 0.0`

Candidate-quality warnings and environment/import warnings must stay separate:
- `metrics.warnings` and `phase2d_gate.candidate_metrics.warning_count` count only candidate-quality issues.
- Optional dependency import issues, such as `tools.browser_dialog_tool` missing `websockets`, are recorded under `inventory_metadata.import_warnings` with `candidate_quality: false`.
- `inventory_metadata.candidate_quality_warnings_are_separate` must be `true` whenever inventory metadata is present.

Run the lightweight schema smoke check before wiring reports into downstream automation:

```bash
python -m evolution.tools.report_contract output/tool-description/<run-name>/candidate_only_report.json
# or, after package install:
hse-validate-tool-report output/tool-description/<run-name>/candidate_only_report.json
```

Phase 2E automation readiness is covered by `.github/workflows/phase2-tool-description-gate.yml`. The workflow runs the focused Phase 2 tool-description tests, builds a deterministic synthetic inventory from the 45-case default golden set, runs the candidate-only Phase 2D generator, validates `candidate_only_report.json`, runs the SessionDB holdout review smoke, and asserts `phase2d_gate.passed == true`, `min_case_count == 45`, and `apply_ready == false`. Negative tests also prove that the generator CLI exits non-zero on failed gates while structurally valid failed-gate reports remain readable by the report-contract smoke checker.

Phase 2E SessionDB mining is treated as a privacy-safe holdout source, not an automatic golden-set mutation. A local scan of Hermes `state.db` showed recurring shell/file-operation anti-patterns (`tail`/`head`/`cat`, `grep`/`rg`/`find`, `ls`/`tree`, `sed`/`awk`, and echo/heredoc writing), but these are mostly already represented by the 45-case default gate and raw session prompts can contain private context. The committed fixture `datasets/golden/tool-description/session_misfire_holdout.jsonl` therefore contains generalized, sanitized cases derived from those patterns. Use `load_tool_selection_cases(...)` to evaluate that holdout explicitly; the default Phase 2D gate remains the stable 45-case set.

Run the held-out candidate improvement/no-regression review after a Phase 2D candidate-only run:

```bash
python -m evolution.tools.heldout_tool_selection_review \
    --inventory-json output/tool-description/<run-name>/inventory.json \
    --candidates-json output/tool-description/<run-name>/candidate_descriptions.json \
    --cases-jsonl datasets/golden/tool-description/session_misfire_holdout.jsonl \
    --output-json output/tool-description/<run-name>/heldout_review.json
# or, after package install:
hse-review-tool-holdout \
    --inventory-json output/tool-description/<run-name>/inventory.json \
    --candidates-json output/tool-description/<run-name>/candidate_descriptions.json \
    --cases-jsonl datasets/golden/tool-description/session_misfire_holdout.jsonl \
    --output-json output/tool-description/<run-name>/heldout_review.json
```

The review remains candidate-only and fails non-zero on aggregate primary-metric regression (`selection_accuracy` / `wrong_tool_avoidance`), any per-tool pass-rate regression, missing holdout tool coverage, inventory/candidate artifact mismatch, or candidate description/parameter length violations. It reports secondary metric deltas, including cue coverage, for human review.

Record the expanded holdout decision after the heldout review:

```bash
python -m evolution.tools.expanded_holdout_decision \
    --holdout-jsonl datasets/golden/tool-description/session_misfire_holdout.jsonl \
    --heldout-review-json output/tool-description/<run-name>/heldout_review.json \
    --output-json reports/phase2e_expanded_holdout_decision.json \
    --output-md reports/phase2e_expanded_holdout_decision.md
# or, after package install:
hse-decide-tool-holdout \
    --holdout-jsonl datasets/golden/tool-description/session_misfire_holdout.jsonl \
    --heldout-review-json output/tool-description/<run-name>/heldout_review.json \
    --output-json reports/phase2e_expanded_holdout_decision.json \
    --output-md reports/phase2e_expanded_holdout_decision.md
```

Current Phase 2E decision: the 45-case default gate plus the 9-case SessionDB holdout is sufficient for candidate-only Phase 2 closeout. A 100+ held-out quality slice is deferred until before any default-gate promotion, active tool-schema apply, or broader Phase 3/benchmark expansion requiring more lexical diversity. The committed decision artifacts are `reports/phase2e_expanded_holdout_decision.json` and `reports/phase2e_expanded_holdout_decision.md`.

Phase 2E benchmark gate decision is recorded in `reports/phase2e_benchmark_gate_decision.json` and `reports/phase2e_benchmark_gate_decision.md`. TBLite/YC-Bench are deferred until Phase 3 execution or active apply because the current candidate-only closeout is already covered by the 45-case formal gate, 9-case SessionDB holdout, heldout review, and CI smoke. Benchmark gates remain required before Phase 3 execution, active tool-schema apply, default-gate promotion, or system-prompt evolution acceptance.

Phase 2E human review checkpoint is recorded in `reports/phase2e_human_review_checkpoint.json` and `reports/phase2e_human_review_checkpoint.md`. Sunwoo authorized the checkpoint via `rec action GO`; active schema/source apply remains separate and requires a human-approved PR or patch.

## Phase 3 System Prompt Evolution Design Plan

Phase 3 system prompt evolution design plan artifacts are recorded in `reports/phase3_system_prompt_evolution_plan.json` and `reports/phase3_system_prompt_evolution_plan.md`, with the design-only Seed at `seeds/phase3_system_prompt_evolution_seed.yaml`.

This is not an execution/apply Seed. It only fixes the scope, acceptance criteria, benchmark gate reactivation boundaries, and non-evolvable sections before any Phase 3 GEPA/DSPy run. Active system-prompt/source apply remains separate and requires a later human-approved PR or patch.

Benchmark gates are not blocking this design-only plan, but TBLite/YC-Bench must be reactivated before Phase 3 execution, system-prompt evolution acceptance, active system-prompt apply, or default-gate promotion.

Phase 3 execution Seed draft artifacts are recorded in `reports/phase3_execution_seed_draft.json` and `reports/phase3_execution_seed_draft.md`, with the draft Seed at `seeds/phase3_system_prompt_evolution_execution_seed_draft.yaml`. The draft fixes benchmark command templates, rollback boundary, and human approval gate before execution. It still does not run GEPA/DSPy, does not run real benchmark commands, and does not approve active system-prompt/source apply.

## Phase 3 Candidate-Only Scaffold

The Phase 3 candidate-only scaffold prepares review artifacts under `output/phase3-system-prompt/<run-id>/` without running GEPA/DSPy, without running real benchmarks, and without editing Hermes Agent prompt source or active runtime configuration.

```bash
python -m evolution.prompts.phase3_candidate_scaffold \
    --baseline-prompt output/phase3-system-prompt/<run-id>/inputs/baseline_system_prompt.json \
    --candidate-prompt output/phase3-system-prompt/<run-id>/inputs/candidate_system_prompt.json \
    --output-dir output/phase3-system-prompt/<run-id>/review/ \
    --dry-run
```

It writes only `baseline_system_prompt.json`, `candidate_system_prompt.json`, `candidate_only_report.json`, and `review_packet.md` under the allowed Phase 3 output root, and rejects pre-existing write targets plus input/output path overlap so prompt inputs remain read-only. The report keeps `candidate_only=true`, `apply_ready=false`, `real_benchmarks_executed=false`, and rejects non-evolvable section changes. This is a candidate scaffold only; real benchmark execution remains required before optimizer acceptance, active apply, or default-gate promotion.

## Phase 3 Benchmark Adapter Contract

The TBLite/YC-Bench command templates now resolve to runnable **read-only dry-run fixture** adapters. These commands validate prompt artifacts and committed fixtures, write only the requested JSON report, make no external calls, and keep `apply_ready=false`. `--output-json` must resolve to a `.json` file under `output/phase3-system-prompt/`; path traversal outside that root is rejected.

```bash
python -m evolution.benchmarks.run_tblite \
    --baseline-prompt datasets/golden/benchmarks/phase3-system-prompt/baseline_system_prompt.json \
    --candidate-prompt datasets/golden/benchmarks/phase3-system-prompt/candidate_system_prompt.json \
    --fixtures-jsonl datasets/golden/benchmarks/phase3-system-prompt/tblite_cases.jsonl \
    --output-json output/phase3-system-prompt/dry-run/benchmarks/tblite.json \
    --dry-run

python -m evolution.benchmarks.run_yc_bench \
    --baseline-prompt datasets/golden/benchmarks/phase3-system-prompt/baseline_system_prompt.json \
    --candidate-prompt datasets/golden/benchmarks/phase3-system-prompt/candidate_system_prompt.json \
    --fixtures-jsonl datasets/golden/benchmarks/phase3-system-prompt/yc_bench_fast_test.jsonl \
    --preset fast_test \
    --output-json output/phase3-system-prompt/dry-run/benchmarks/yc_bench.json \
    --dry-run
```

Real benchmark execution remains deferred. The current adapter contract is a fixture-backed runnable smoke boundary that future Phase 3 execution must replace or supplement with real TBLite/YC-Bench results before optimizer acceptance, active apply, or default-gate promotion. The contract is hardened by tests that require `--output-json` to resolve to a fresh `.json` file under `output/phase3-system-prompt/`, reject non-`.json` output paths, reject output paths outside that root, reject resolved path traversal, reject pre-existing, symlinked, hardlinked, and input-overlapping output targets, and monkeypatch network/external-process APIs during in-process adapter main calls.

The execution draft keeps benchmark command templates and human approval gate explicit so future Phase 3 execution can fail closed: TBLite/YC-Bench adapters must be runnable and passing, rollback handles must be available, and separate human approval must be recorded before optimizer execution or active apply.

## Phase 3 Local Preflight Gate

The Phase 3 local preflight gate validates the candidate scaffold report plus dry-run TBLite/YC-Bench adapter reports and writes a local preflight report. It is still candidate-only: `phase3_execution_ready=false`, no real benchmarks are executed, and active prompt/source/runtime apply remains blocked.

```bash
python -m evolution.prompts.phase3_preflight_gate \
    --candidate-report output/phase3-system-prompt/<run-id>/review/candidate_only_report.json \
    --tblite-report output/phase3-system-prompt/<run-id>/benchmarks/tblite.json \
    --yc-bench-report output/phase3-system-prompt/<run-id>/benchmarks/yc_bench.json \
    --output-json output/phase3-system-prompt/<run-id>/preflight/phase3_preflight_report.json \
    --dry-run
```

The preflight gate checks candidate-only/apply-blocked flags, dry-run benchmark reports, hardened output constraints, and prompt artifact checksum consistency across reports. It can pass the local contract while still keeping real benchmarks and human approval blocking Phase 3 execution.

## Phase 3 Real Benchmark Readiness Manifest

The Phase 3 real benchmark readiness manifest is recorded in `reports/phase3_real_benchmark_readiness_manifest.json` and `reports/phase3_real_benchmark_readiness_manifest.md`. It is machine-readable preparation only: `real_benchmark_ready_now=false`, `active_apply_ready_now=false`, real TBLite/YC-Bench execution is not approved, and active system-prompt/source apply remains blocked.

The manifest fixes required inputs, environment requirements, cost/runtime caps, rollback requirements, and go/no-go conditions before any future switch from dry-run fixtures to real benchmark evidence.

## Phase 5 Continuous Loop Readiness Manifest

Phase 5 continuous loop readiness manifest artifacts are recorded in `reports/phase5_continuous_loop_readiness_manifest.json` and `reports/phase5_continuous_loop_readiness_manifest.md`.

This starts Phase 5 as local read-only preparation only. GitHub handoff is not required for local read-only Phase 5 preparation, but Phase 4 upstream review/merge or an explicit waiver remains required before formal Phase 5 completion or unattended scheduler enablement. The manifest keeps `continuous_loop_enabled=false`, `cron_jobs_created=false`, and `phase5_unattended_loop_ready_now=false`.

## Phase 5 Performance Monitor

The Phase 5 performance monitor report contract is documented in `reports/phase5_performance_monitor_report_contract.md`. The read-only CLI is:

```bash
python -m evolution.monitor.performance_snapshot \
    --metrics-json <sanitized-aggregate-metrics.json> \
    --output-dir output/phase5-continuous-loop/<run-id>
```

It writes `performance_snapshot_report.json` and `.md` under the Phase 5 output root only. It consumes sanitized aggregate metrics, rejects raw/private identifiers, and keeps cron, optimizer execution, and automated PR updates disabled.

## Phase 5 Auto-Triage

The Phase 5 auto-triage report contract is documented in `reports/phase5_auto_triage_report_contract.md`. The read-only CLI is:

```bash
python -m evolution.monitor.auto_triage \
    --performance-report-json output/phase5-continuous-loop/<monitor-run>/performance_snapshot_report.json \
    --output-dir output/phase5-continuous-loop/<triage-run>
```

It writes `auto_triage_report.json` and `.md` under the Phase 5 output root only. It ranks sanitized performance snapshot weak areas by `severity * sample_count`, rejects raw/private identifiers, and keeps scheduler side effects, optimizer execution, and automated PR updates disabled.

## Phase 5 Scheduler Dry-Run

The Phase 5 scheduler dry-run report contract is documented in `reports/phase5_scheduler_dry_run_report_contract.md`. The read-only CLI is:

```bash
python -m evolution.monitor.scheduler_dry_run \
    --auto-triage-report-json output/phase5-continuous-loop/<triage-run>/auto_triage_report.json \
    --output-dir output/phase5-continuous-loop/<scheduler-dry-run>
```

It writes `scheduler_dry_run_report.json` and `.md` under the Phase 5 output root only. It converts ranked auto-triage targets into manual-review dry-run actions and keeps cron jobs, benchmark cron, notifications, optimizer execution, and automated PR updates disabled.

## Full Plan

See [PLAN.md](PLAN.md) for the complete architecture, evaluation data strategy, constraints, benchmarks integration, and phased timeline.

## License

MIT — © 2026 Nous Research
