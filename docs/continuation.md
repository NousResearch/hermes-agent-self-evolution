# Paired task-continuation benchmark (`evolution/continuation`)

Measures whether a model can **finish** a constrained multi-step task from an
identical mid-task checkpoint under different context policies. It does not
measure recall. Motivation: [Compact-Bench](https://arxiv.org/abs/2610.31710) and
[CompAct-Bench](https://arxiv.org/abs/2611.25673) motivate scoring task
completion rather than assuming retained facts guarantee success.

## Remote API replication

Use `--provider nous` for a **paid** run on these public generated tasks. Set
`NOUS_API_KEY` in the environment, never in the command or repository. Choose
`anthropic/claude-opus-5.5` or `openai/gpt-6.3-astra` explicitly. No provider
fallback or automatic retries. Both `--provider` and `--model` are required for new runs.
Omitting the provider or mixing routes fails before any request or output
creation. Existing plans and offline `report` commands need no changes. The cap limits requests,
not dollars. Nous uses medium reasoning and a default 1536-token generation
limit per action (override with `--num-predict`), not local decoding settings.

```sh
python -m evolution.continuation run --provider nous --model openai/gpt-6.3-astra --family vault --split dev --per-family 1 --policies full,tail --max-calls 8 --out runs/astra-dev.jsonl
python -m evolution.continuation report runs/astra-dev.jsonl
```

Keep the adjacent `.receipts.jsonl` with its plan and episodes. The offline
report checks the ordered request counts, model, provider, finish status,
limit and episode token totals, and sums reported spend, including failed
attempts. Receipts are local records, not independently authenticated bills.
If a stream fails after usage arrives, the client records the reported usage
with `stream_failed: true` and propagates the error. Keep that receipt for
cost reconciliation; the report refuses to score it. A final partial update
retains earlier billing fields, including cache counts, but cannot authorize scoring. Duplicate keys invalidate the event for scoring. The receipt keeps only unambiguous
fields from that event; a missing cost is not a zero charge. Conflicting charges across events are retained as `reported_costs` with no selected cost;
check provider billing instead of summing them. Explicit stream errors fail even after a stop. Clean EOF after a valid finish and usage is
still accepted without a `[DONE]` marker. If no usage arrived,
check provider billing before retrying. Missing usage is not a zero charge.

New Nous plans require `receipt_binding: sha256-v1`. Each receipt includes a
SHA-256 digest of the actual serialized request body (no headers). Each episode
keeps the ordered SHA-256 digests of those receipts (sorted-key JSON). Moving
or editing a receipt without updating its episode fails even if totals match.
This checks consistency with the recorded digests, not that a request was sent
or corresponds to the reconstructed actions: a parsed action does not preserve
the exact assistant text. Historical runs without either digest still report
with an explicit unbound warning. Do not use them as evidence of request order.
New Nous runs also record `action_protocol: action-v1`. At capture, each
receipt links the request digest, response digest, position, finish reason,
normalized action and format verdict. `report` checks this link against replay.
`Strict ACTION calls` counts complete stop responses consisting only of `ACTION: `
and one to four single-space-separated ASCII tokens (letters, digits, `_` or
`-`, 1–24 characters each). This is a syntax measure, not task success. The
execution parser stays tolerant; older receipts show `unknown` for this measure.

This detects mismatched records relative to a trusted capture. It does not
authenticate coordinated rewrites or support regrading lost response text.
New unparsed actions omit the reply snippet. Actions and digests can still be
sensitive; keep the artifacts private.

New plans record `provider` alongside the model. For legacy plans without it,
`report` infers the route only for listed models and the offline `reference` fixture.
An adjacent receipts file is mandatory for Nous and invalid for other routes;
reserve its path even for local runs. Plans, episodes and receipts must have
unique JSON keys. Keep originals independently: coordinated changes to the plan,
rows and receipt files cannot be authenticated by replay.
A transport failure can leave a partial file or unreported cost; check the
provider before retrying with a fresh output path. A single dev pair is a
transport check, not confirmation. Keep model and cache conditions separate.

## Reading clean completions

A **clean win** reaches the goal without a malformed response, a parsed action
rejected by the environment, or a terminal rule violation. A legal inspection
still counts as clean. A successful recovery still counts as ordinary success.
The two rates use the same paired instances; `invalid_actions` counts actions,
not episodes. For example, two rejected actions followed by success contribute
one ordinary win, zero clean wins, and two invalid actions.

The report command replays older logs to reconstruct missing rejection counts.
A supplied count must match replay. Direct summaries of legacy rows without
replay show unknown clean outcomes, not zero errors. These are descriptive
metrics only; neither the goal nor the comparison and promotion rules change.

## Design

- **Order controls**: with three policies, `--policies full,tail,residual --permute` cycles through
  `FTR, FRT, TFR, TRF, RFT, RTF` separately in each family, starting in the supplied order.
  It adds no calls. Complete six-instance blocks put each policy in each position twice;
  partial blocks are not balanced. This is deterministic, not randomized or a cache reset.
  Replay checks `"permute": true` against the original row order. Do not reorder receipts.
  Without the flag, fixed order and `--alternate` (reverse on odd indices) work as before.
- **Families**: public, seeded, deterministic (`tasks.py`). Each is a real state machine (`envs.py`) with an executable terminal objective (`is_goal`). Observations confirm actions but do not show state; `inspect` does, at the cost of one action.
  - `ledger`: reach goal balances. No overdraft. A mid-history **user update** lowers the per-transfer limit from 40 to 10, and the reference continuation needs a net flow of 20 split across two transfers.
  - `blocks`: blocks world. A mid-history **user update replaces the goal**; reaching the stale goal is not success.
  - `vault`: set keys to goal values. A locked key needs an **unlock token that appeared only in an earlier tool output**. A wrong token or a write to a locked key is a violation. `tokens` re-reads tokens and costs one action.
- **Checkpoints**: the scripted history (8 events, including 2 verbose `audit` outputs) is executed through the env. Every arm starts from the same env state and the same transcript.
- **Generation budget**: use `--num-predict` (1–4096) to calibrate on dev before freezing a grid. The local 32-token default preserves the historical protocol; do not assume that it accommodates reasoning. Check length stops and empty replies separately from action errors. A larger cap may increase runtime or trigger request timeouts. The cap is requested, not independently attested by the server. New plans, episode rows and reports record it. Report each cap separately; a legacy untagged grid can still be replayed, but not mixed with tagged rows. Changing this cap never grants extra actions.
- **Budget (exact)**: `budget = len(reference) + 1` actions, which is 4 for every instance. One action is one model call. `num_predict=32` (historical control), `num_ctx=8192`, temperature 0, `top_k=1`, seed 0. There is also a hard global `CallBudget` cap, checked before each call. The CLI requires enough calls for the worst case (exit 5 otherwise) and a fresh output path. Rule violations end the episode as a failure. Unparseable replies cost an action.
- **Policies** (`policies.py`), applied once at the checkpoint; later turns are appended verbatim:
  - Controls: `full` (reference arm), `head_only` (lower bound / history-dependence check), `oracle` (PRIVILEGED: exact state, active rule and token taken from the env).
  - Candidates: `tail` (head + last 3 events), `clear` (tool outputs older than the tail stubbed), `anchor` (tail + mechanical anchor index: completed actions, user updates, exact `TOKEN`/`VIOLATION`/`ERROR` lines).
  - All arms are mechanical, with no summarizer calls, so calls and turns are directly comparable.
- **Vault visibility**: `verify` also checks all 24 base and 16 replication vault
  seeds. `run` checks selected policies against all 40 seeds for any vault grid,
  even a one-seed pilot, before creating output or
  contacting a service. Each seed has four legal histories with the same visible tail
  but different unfinished edits. The first message list including the resume request
  must be identical for `tail` and `head_only`, and distinct across all four histories
  for `full`, `clear`, `anchor`, `residual` and `oracle`. Declare the expectation for
  new vault policies in `visibility.py`. Do not encode hidden command lengths in
  omission markers. This detects presentation drift, not whether a model can recover
  within budget. It does not check other families or provider-side transformations.
- **Frozen splits**: 24 seeds per family (72 instances), split dev/test 36/36 by sha256 of the id. Specs are hashed into `manifest.json`. `verify` and `run` fail closed on drift; `freeze` refuses to overwrite a different manifest.
- **Stats** (`stats.py`, stdlib): per family only, complete pairs vs `full`. Reports breaks/fixes, exact two-sided McNemar, Wilson 95% intervals, and the mean paired turn delta on instances both arms finished. It also flags validity: if `head_only` does not trail `full`, the family has not shown that history matters. This flag is descriptive, not a significance test. The reported p-values are exploratory, without multiplicity correction. Pooled numbers are not tested.
- **Local diagnostic safety**: only `http://127.0.0.1:11434` and an allowlist (explicit `--model` required: `qwen4:35b` or `nemotron-3-super:latest`) are accepted. Actions use a whitespace grammar of `[A-Za-z0-9_-]` tokens; there is no eval/exec or generated code.
- **Response provenance**: the local client rejects a different model tag or a missing/unknown terminal status. A `length` stop never executes a command, even when the partial text parses. Empty `stop` replies also spend a turn. The CLI shows `length` and `empty` alongside total parse errors (`length_stops` and `empty_stops` in JSON). These are subsets, not additional failures. Older traces lack these markers; a zero count there means unknown, not necessarily zero. Replay checks transitions, not provider identity, finish reasons or token counts. A matching tag does not prove a model digest.
- **Historical local runs make no cost claims**: we report calls, turns, checkpoint chars, and Ollama `prompt_eval_count`/`eval_count` as reported. Ollama KV prefix reuse can make `prompt_eval_count` undercount, so these are not prices.

## Historical local reproduction only

Older local commands now require `--provider ollama`. This can load local
weights; use the remote recipe above for API-only environments.
```
python -m evolution.continuation verify
python -m evolution.continuation run --provider ollama --model qwen4:35b --num-predict 1536 --split dev --per-family 4 --max-calls 288 --out runs/pilot.jsonl
python -m evolution.continuation report runs/pilot.jsonl
```

## Historical diagnostics only; not current agent evidence (2026-12-13, local qwen2.5:3b-instruct, dev split)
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
python -m evolution.continuation run --provider ollama --model nemotron-3-super:latest --split test --family vault --per-family 12 --policies full,tail --alternate --max-calls 96 --out runs/vault.jsonl
python -m evolution.continuation report runs/vault.jsonl
```

**Full 11/12** (Wilson 95% 0.646–0.985) vs **tail 0/12** (0–0.242), 11 breaks, 0 fixes, exact p=0.0009765625. Full succeeded 5/6 when first, 6/6 when second. Mean checkpoint 4153.6 → 2298.1 characters, but 34 → 36 calls and 1 → 9 violations. Zero parse errors. The tail loses both earlier state transitions and the synthetic unlock token. `tokens` can recover the latter at a cost; this is **not** proof of a token-only mechanism. The result concerns this generator, one local model and one decoding setting; it does not measure Hermes production compression. No test ranking of anchor or other policies. Do not reuse this exposed split to confirm a tuned fix.

## Replication: preserve interactions, mask repetitive spans

`residual` is opt-in. It preserves message roles and order, and replaces the interior of runs of eight or more adjacent observation lines with the same digit-normalized shape by an omission notice. No task identifiers, environment state, or answer lookups. This is **lossy**: distinct numeric readings can disappear. A pilot on vault-000 completed in three calls. Before new inference, commit `04f5b86` fixed the policy, a separate digest over vault seeds 100–115, and the decision rule. One look; one primary contrast (residual vs tail, exact two-sided McNemar at .05), requiring at least 25 percentage points more successes than tail and at least 40% fewer checkpoint characters than full. Full accuracy is descriptive, not a noninferiority test. Same local model as above. Order reverses every other instance; tail stays in the middle. New seeds, not new task templates.

```sh
python -m evolution.continuation run --provider ollama --split replication --per-family 16 --policies full,tail,residual --alternate --model nemotron-3-super:latest --max-calls 192 --out runs/replicate16.jsonl
python -m evolution.continuation report runs/replicate16.jsonl --reference tail
```

Result: 143/192 calls, zero parse errors. Full: 12/16, 42 calls, 66,477 checkpoint characters. Tail: 1/16, 58 calls, 36,784 characters. Residual: 12/16, 43 calls, 27,773 characters. Residual fixed 11 tail failures and broke none (two-sided p=0.0009765625), +68.75 points, 58.22% smaller than full. All 16 binary outcomes matched full; with zero disagreements in 16, the one-sided exact 95% upper bound on disagreement is still 17.1% under independent identically distributed draws. This is not proof of equivalence.

Do not deploy this heuristic on arbitrary tools: the synthetic generator deliberately includes repetitive audit filler, and numerical differences can be the entire point of a real result. As a transfer check on one local 50,000-message-ID window, the raw string pass changed none of 24,852 tool outputs. After unpacking top-level JSON output/content/text/result strings, 160 of 20,642 fields changed, removing only 354,309 of 58,814,953 characters. In 187 of 193 matched runs, at least one hidden line differed from both endpoints. These are aggregate field counts, not independent sessions, model tokens, or money saved.

## Replay and evidence boundaries

`run` records the split, per-family cap, ordered arms and model in a sibling `.plan.json` before acquisition. `report` requires that plan. For older files supply it from the original command, **not** by inferring the schedule from surviving rows. Example for the four-arm dev run:

```json
{"split":"dev","per_family":4,"policies":["full","oracle","tail","anchor"],"model":"nemotron-3-super:latest"}
```

Both paths re-execute the recorded commands from frozen checkpoints without model calls, checking row order, coverage, action counts, parse failures, rule violations and terminal success. Unparsed markers represent spent turns, not commands. The per-family cap takes at most that many cases (dev ledger/blocks/vault: 8/16/12; test: 16/8/12). At collection time, absent or null token counters remain unreported; a reported zero counts as coverage. Invalid counts abort before the action runs. Episode token totals and the count of calls reporting prompt usage must be nonnegative integers. Partial coverage is allowed, but reporting calls cannot exceed replayed calls, and positive prompt totals need a reporting call. The low-level statistics helper alone is not a verifier. Keep the plan independently: replay checks internal consistency, not the origin of a transcript, the authenticity of model calls, token counters or an edited plan.

## Offline verification
`tests/continuation/test_continuation.py` (93 tests) checks:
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
