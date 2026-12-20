# Does selecting a single demonstration pay off?

This is an offline tool-argument experiment, not a change to Hermes prompts.
[Liu et al., §5.3](https://aclanthology.org/2022.deelio-1.10/) found ordering
preferences varied by dataset. The [EMNLP survey, §4.1.1](https://aclanthology.org/2025.emnlp-main.1514/)
notes that example choice and order interact. Instead of embedding retrieval,
use the already named tool and request wording to choose one example. Keep the
other arms in original order. This tests a policy bundle, **not** a causal
advantage over a random one-example control or an optimal retriever.

```
python -m tests.skills.check_demo_selection            # 72 loopback requests
python -m tests.skills.check_demo_selection --blocked  # 96 + 4 warmups
```

Ollama Qwen2.5 3B instruct (digest 357c53fb659c), seed 0, temperature 0.
24 new hand-authored English requests frozen with the selector before inference
(74f5df7); named read_file and search_files only. Score exact typed JSON
arguments, not dispatch success. No generated call is executed. Each permutation
of the three arms occurs four times. Prompt counts are Ollama prompt_eval_count,
not uncached tokens or vendor charges.

|Policy|Exact / 24|Reported prompt|Generated|Wins/losses vs static|
|---|---:|---:|---:|---:|
|Four static|16|5380|430|–|
|Two for named tool|13|3736|408|1/4|
|One by request shape|17|2917|437|2/1|

The single example cut reported prompt tokens 45.8% but lost one previously
correct request. Two-sided exact paired p=1 for shape vs static; no evidence of
superiority or noninferiority. Cases share templates and are not a random sample.
A timed repeat scored 15/13/17; deterministic settings did not ensure identical
outputs. Do not pool repeats as new cases.

|Traffic|Static prefill ms|Shape prefill ms|Static total ms|Shape total ms|
|---|---:|---:|---:|---:|
|Interleaved repeat|764|518|7189|7070|
|Blocked, static first|449|548|6853|7185|
|Blocked, shape first|444|516|6946|6893|

Durations sum Ollama prompt_eval_duration and total_duration separately over
24 calls per cell. Blocked passes shuffle requests with matching orders inside
each comparison, discard one warmup per arm, and score 16 vs 17 each time.
Combined blocked prefill was **19.2% higher**, total duration 2.0% higher for
shape. Consistent with stable prefix reuse but cache hits were not measured;
load time, output length and scheduling also vary. No reliable latency win.
Prefer a static control in subsequent warm-session tests. Before deployment,
require independent tool families, a matched-length control, verified downstream
execution, a predeclared regression margin and actual provider cost accounting.

## Separate experiment: change DSPy execution, not the examples

The local `check_adapter_cost`, `check_judge_calibration` and `check_schema_transfer`
commands use DSPy's bundled model metadata instead of fetching a price table.
They still require explicit local model selection for inference. Importing the
modules leaves the caller's metadata policy unchanged.

`python -m tests.skills.check_adapter_cost PHASE [FLAG]` runs uncached on the same
local model via DSPy 3.5.0, 384 token cap, temperature zero. Use `smoke` first.
All arms use the same four demonstrations. Default baseline is the real SkillModule
(ChainOfThought + ChatAdapter). Crossover order ABBA repeated across tasks;
times are sums of rounded milliseconds around prediction, including adapter
fallbacks, excluding setup. Tokens below are completions across all LM history
entries. No dispatch, no tool execution, no model output saved.

|Phase and flag|Baseline → alternative exact|Alternative wins/losses|Elapsed ms|Completion tokens|
|---|---:|---:|---:|---:|
|dev (JSONAdapter)|12 → 5 / 16|2/9|15242 → 12919|1160 → 970|
|dev --direct|12 → 10 / 16|0/2|16058 → 7048|1213 → 448|
|transfer --direct|7 → 7 / 12|1/1|12378 → 5183|905 → 315|
|replay --hybrid|11 → 12 / 24|4/3|23277 → 15534|1762 → 1130|
|replay --control|12 → 12 / 24|1/1|24536 → 27860|1819 → 2126|

Direct uses Predict without the extra reasoning field. After seeing development
and transfer results, freeze a selector (8294f83): direct for estimated page and
filename requests, otherwise unchanged. Replay uses the existing 24 requests
above, **not fresh confirmation**. Hybrid saved 33.3% elapsed and 35.9% completion
tokens on that pass, but changed seven verdicts and lost three. The baseline
also took 25 LM calls vs 24; this is not isolated decode timing. Identical-arm
control changed two verdicts and took 13.5% longer in the second arm. No claim
of stable latency savings, equivalence or accuracy lift. No production change.
The next test needs new schemas and independent repetitions, not more tuning
on these cases.

## Six additional schemas: direct prediction did not clear the gate

`python -m tests.skills.check_schema_transfer HERMES_CHECKOUT run` (install
`jsonschema` if missing; use `validate` for zero calls, `smoke` for one separate
pair). Pinned Hermes `cb1298072fc9206c6ee5a2ad66f6d9857b231e93`. Literal schema
extraction via AST, no imported tool code. Gold labels validated against the
actual parameters with extra fields forbidden. No demonstrations. Same local
model and DSPy settings as above, two passes with both request and arm order
reversed. These new requests test direct prediction, not the file-specific
hybrid. Frozen at `3cc1af2` before inference, including the stop rule. The
machine-readable verdict function was added after and checked on the [recorded
scores](schema-transfer.txt) (pass, request index, tool, baseline, direct).

|Pass|Exact / 24|Elapsed ms|Generated tokens|LM calls|
|---|---|---|---|---|
|1|7 → 13|20254 → 11306|1481 → 707|26 → 28|
|2|6 → 13|23640 → 12383|1713 → 737|28 → 29|

Four direct predictions remained unparsed after fallback and counted as misses.
Elapsed improved 44.2% and 47.6% (required ≥20% each). But web_extract went
from 4 to 3 correct over both passes, violating the no-family-loss requirement.
The other family deltas were +6 skills_list, +4 vision_analyze, +2 web_search,
+1 skill_view, +1 process_manage. Across 24 request means: 10 wins, 3 losses,
11 ties. Exploratory exact two-sided sign flips (enumerate all signs of nonzero
paired differences, absolute sum at least observed): p=0.06543 by request,
p=0.125 by tool family. Neither assumes 48 independent cases. Small synthetic
sample, no proof of downstream performance; do not change the default.

## Process handles: report resolution separately

For new read-only process fixtures with generated IDs, store the complete set of
visible running and retained handles at decision time, not just the target.
Given a schema-checked gold `poll`, `wait` or `log` call:

```python
from evolution.core.process_outcome import assess

target = 'proc_abcd01234567'
gold = {'action': 'poll', 'session_id': target}
output = '{"action":"poll","session_id":"abcd"}'
assert assess(gold, output, [target]).resolves_target
assert not assess(gold, output, [target, 'proc_abcd12345678']).resolves_target
```

`literal` compares typed JSON without accepting aliases. `resolves_target`
allows a unique handle prefix while keeping all other arguments exact.
Neither field proves execution: check the intended process output separately.
Do not guess missing siblings or apply this diagnostic to the historical
short-ID fixtures. No commands are dispatched and promotion criteria are unchanged.

### Replay a paired process benchmark without inference

```sh
python -m tests.skills.replay_process_handles HERMES_CHECKOUT targets.json visible.json predictions.jsonl --model "$RECORDED_MODEL"
```

Run from the repository root with `jsonschema` installed. This reads local files only;
it neither invokes the local diagnostic model nor contacts a provider. Use one model
and one fixed registry snapshot per run. `targets.json` is an ordered list of
`proc_` IDs with 12 lowercase hex characters. `visible.json` lists **all** visible
IDs, including non-targets. For a deliberate collision test, change only the visible
list and label the result as a stress test, not an observed failure rate.

`process_cases(root, targets)` cycles through poll, wait and log with the supplied
IDs. For each zero-based `index` record both `arm` values (0 = SkillModule,
1 = Predict), `rep: 0`, `sha` (hex SHA-256 of `json.dumps(case).encode()`),
`model`, `verified: true`, `calls` (each with the returned `model` and `reason: "stop"`),
`error` (null or `"parse"`) and `output` (the predicted argument string). Parse
failures remain in the denominator. The replay checks recorded metadata, not
provider authenticity. It prints aggregate counts only. Keep input files private.
