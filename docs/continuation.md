# Paired task-continuation benchmark (`evolution/continuation`)

Measures whether a model can **finish** a constrained multi-step task from an
identical mid-task checkpoint under different context policies. It does not
measure recall. Motivation: [Compact-Bench](https://arxiv.org/abs/2610.31710) and
[CompAct-Bench](https://arxiv.org/abs/2611.25673) motivate scoring task
completion rather than assuming retained facts guarantee success.

## Design
- **Families**: public, seeded, deterministic (`tasks.py`). Each is a real state machine (`envs.py`) with an executable terminal objective (`is_goal`). Observations confirm actions but do not show state; `inspect` does, at the cost of one action.
  - `ledger`: reach goal balances. No overdraft. A mid-history **user update** lowers the per-transfer limit from 40 to 10, and the reference continuation needs a net flow of 20 split across two transfers.
  - `blocks`: blocks world. A mid-history **user update replaces the goal**; reaching the stale goal is not success.
  - `vault`: set keys to goal values. A locked key needs an **unlock token that appeared only in an earlier tool output**. A wrong token or a write to a locked key is a violation. `tokens` re-reads tokens and costs one action.
- **Checkpoints**: the scripted history (8 events, including 2 verbose `audit` outputs) is executed through the env. Every arm starts from the same env state and the same transcript.
- **Budget (exact)**: `budget = len(reference) + 1` actions, which is 4 for every instance. One action is one model call. `num_predict=32`, `num_ctx=8192`, temperature 0, `top_k=1`, seed 0. There is also a hard global `CallBudget` cap, checked before each call. The CLI requires enough calls for the worst case (exit 5 otherwise) and a fresh output path. Rule violations end the episode as a failure. Unparseable replies cost an action.
- **Policies** (`policies.py`), applied once at the checkpoint; later turns are appended verbatim:
  - Controls: `full` (reference arm), `head_only` (lower bound / history-dependence check), `oracle` (PRIVILEGED: exact state, active rule and token taken from the env).
  - Candidates: `tail` (head + last 3 events), `clear` (tool outputs older than the tail stubbed), `anchor` (tail + mechanical anchor index: completed actions, user updates, exact `TOKEN`/`VIOLATION`/`ERROR` lines).
  - All arms are mechanical, with no summarizer calls, so calls and turns are directly comparable.
- **Frozen splits**: 24 seeds per family (72 instances), split dev/test 36/36 by sha256 of the id. Specs are hashed into `manifest.json`. `verify` and `run` fail closed on drift; `freeze` refuses to overwrite a different manifest.
- **Stats** (`stats.py`, stdlib): per family only, complete pairs vs `full`. Reports breaks/fixes, exact two-sided McNemar, Wilson 95% intervals, and the mean paired turn delta on instances both arms finished. It also flags validity: if `head_only` does not trail `full`, the family has not shown that history matters. This flag is descriptive, not a significance test. The reported p-values are exploratory, without multiplicity correction. Pooled numbers are not tested.
- **Safety**: only `http://127.0.0.1:11434` and an allowlist (`qwen2.5:3b-instruct` by default, or `nemotron-3-super:latest` with thinking disabled to keep the same 32-token action budget) are accepted. Actions use a whitespace grammar of `[A-Za-z0-9_-]` tokens; there is no eval/exec or generated code.
- **No cost claims**: we report calls, turns, checkpoint chars, and Ollama `prompt_eval_count`/`eval_count` as reported. Ollama KV prefix reuse can make `prompt_eval_count` undercount, so these are not prices.

## Usage
```
python -m evolution.continuation verify
python -m evolution.continuation run --split dev --per-family 4 --max-calls 288 --out runs/pilot.jsonl
python -m evolution.continuation report runs/pilot.jsonl
```

## Results (2026-12-13, local qwen2.5:3b-instruct, dev split)
- Smoke: 1 instance per family × 6 policies, 52 calls. **0/18 successes.**
- Pilot: 4 instances per family × 6 policies, 72 episodes, **188/288 calls**. Ollama reported 153,011 prompt tokens and 1,687 output tokens. There were 43 violations and 18 parse errors. **0/72 successes, including the privileged `oracle` arm.** Every McNemar p is 1.0, and history-dependence is unestablished (`head_only` = `full` = 0).
- Interpretation: this is a **capability floor**, not a context-policy effect. With exact state given (`oracle`), the 3B model still violates rules: overdrafts, merged over-limit transfers, moving non-clear blocks, writing locked keys. The benchmark cannot rank policies with this backbone. It needs a model whose `oracle` and `full` arms succeed on most instances.
- The design was **not tuned** after the smoke run; `manifest.json` was frozen before any model call. No model calls used the test split. Smoke cases overlap the pilot; do not pool them.

## Local Nemotron follow-up (Q4_K_M, 123.6B, thinking off)

Ollama digest `95acc78b3ffdf21e34b4182a08e1b06c49b5966b6821ccabd359f0ece770aa8d` (check tags before comparing). One smoke call, then the original four dev instances per family. No changes to tasks, context policies, generation or terminal objectives. Dev successes out of four (126/192 calls):

|Family|full|oracle|tail|anchor|
|---|---:|---:|---:|---:|
|ledger|0|1|0|0|
|blocks|1|2|0|1|
|vault|4|4|0|2|

Only vault cleared the descriptive capability check. Based on dev, specified **one** comparison before opening test results: all 12 frozen vault test instances, full vs tail, alternating order, no early stopping, two-sided exact McNemar at .05. Ran via `run_grid` per instance, then independently replayed from the saved action log using the plan reconstructed from the invocation. Equivalent CLI:

```sh
python -m evolution.continuation run --model nemotron-3-super:latest --split test --family vault --per-family 12 --policies full,tail --alternate --max-calls 96 --out runs/vault.jsonl
python -m evolution.continuation report runs/vault.jsonl
```

**Full 11/12** (Wilson 95% 0.646–0.985) vs **tail 0/12** (0–0.242), 11 breaks, 0 fixes, exact p=0.0009765625. Full succeeded 5/6 when first, 6/6 when second. Mean checkpoint 4153.6 → 2298.1 characters, but 34 → 36 calls and 1 → 9 violations. Zero parse errors. The tail loses both earlier state transitions and the synthetic unlock token. `tokens` can recover the latter at a cost; this is **not** proof of a token-only mechanism. The result concerns this generator, one local model and one decoding setting; it does not measure Hermes production compression. No test ranking of anchor or other policies. Do not reuse this exposed split to confirm a tuned fix.

## Replay and evidence boundaries

`run` records the split, per-family cap, ordered arms and model in a sibling `.plan.json` before acquisition. `report` requires that plan. For older files supply it from the original command, **not** by inferring the schedule from surviving rows. Example for the four-arm dev run:

```json
{"split":"dev","per_family":4,"policies":["full","oracle","tail","anchor"],"model":"nemotron-3-super:latest"}
```

Both paths re-execute the recorded commands from frozen checkpoints without model calls, checking row order, coverage, action counts, parse failures, rule violations and terminal success. Unparsed markers represent spent turns, not commands. The per-family cap takes at most that many cases (dev ledger/blocks/vault: 8/16/12; test: 16/8/12). The low-level statistics helper alone is not a verifier. Keep the plan independently: replay checks internal consistency, not the origin of a transcript, the authenticity of model calls, token counters or an edited plan.

## Offline verification
`tests/continuation/test_continuation.py` (90 tests) checks:
- Reference continuations finish all 72 instances in exactly 3 actions. The blocks reference is BFS-shortest.
- Negative controls fail: idle `inspect` and code-like replies.
- The hidden constraints really bind.
- Each policy keeps or drops the critical fact as designed. `tail` and `head_only` drop it in all 72 instances. `clear` drops the vault token. `anchor` keeps all three facts.
- Manifest drift detection, the call-cap and partial-pair dropping, the local-client guards, and the stats.

## Limitations
- n is small (4 pairs per family in the pilot). McNemar can only detect large effects; the minimum attainable two-sided p at n=4 is 0.125.
- The families are synthetic and short (3-step continuations). They test state tracking, amendments and tool-output facts, not coding.
- The policies are mechanical stand-ins for the Hermes compactor. There is no LLM-summary arm, because it would add calls and was out of scope for a local-only pilot.
- One seed and greedy decoding: there is no sampling variance estimate.
