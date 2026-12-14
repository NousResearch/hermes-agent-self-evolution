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
