# Model roles, local endpoints and LM budgets

`evolution/core/models.py` builds every DSPy LM the skill pipeline uses, one per role:

| role | default model | settings |
|---|---|---|
| `task` | `--eval-model` | runs the skill being optimized |
| `judge` | `--judge-model` (default: eval model) | temperature 0 |
| `reflection` | `--optimizer-model` | temperature 1, 32k output tokens, optional own endpoint |
| `dataset` | `--dataset-model` (default: judge model) | synthetic generation |
| `relevance` | eval model | session relevance scoring |

`--dataset-model` applies only to `--eval-source synthetic`; golden and sessiondb runs refuse it. Before any
dataset call the run prints the dataset model and whether it is the *same exact model ID* as the judge or task.
Distinct IDs are reported as "model family not checked": a different ID can still be the same family. Omitting
the flag keeps the previous behavior (the judge model writes the dataset). An injected `model_factory` keeps its
own dataset role; a conflicting `dataset_model` is refused rather than ignored. Once a role has a cached
client, changing its specification or effective endpoint in place is rejected at preflight or reuse. Use
`with_role(factory, "dataset", model=...)` to create a fresh factory sharing the same budget.

Direct Python callers of `LLMJudge(config)` use `config.judge_model` when set,
otherwise `config.eval_model`. Passing `lm=` overrides both. Older versions
ignored `judge_model` in direct calls; check the selected provider before
replaying a study. The skill CLI already injects the factory's judge.

Live runs require explicit task and reflection IDs. Offline dry runs validate local configuration, not the availability of any model.

## Local / custom endpoints

```bash
python -m evolution.skills.evolve_skill --skill my-skill --eval-source golden --dataset-path ds/ \
  --api-base http://127.0.0.1:8000/v1 --eval-model "${EVAL_MODEL:?}" --optimizer-model "${OPTIMIZER_MODEL:?}" \
  --request-timeout 60 --lm-retries 2 --max-lm-calls 2000 --max-wall-seconds 3600
```

- An explicit endpoint takes precedence over environment defaults. Without one, DSPy can
  select an environment URL even for a bare model ID. For OpenAI routes in DSPy 3.5,
  `OPENAI_API_BASE` takes precedence over `OPENAI_BASE_URL`. The explicit endpoint
  validation below does not govern SDK environment settings. The task LM is scoped
  with `dspy.context`, not `dspy.configure`.
- Each role's `route.source` reports `explicit`, `environment`, `provider-default` or
  `unknown` at report time. `endpoint: null` means no explicit override, not necessarily
  a provider default. Environment URLs are omitted. `local` classifies a literal host
  without DNS resolution; it is not proof of where a request went. A native DSPy
  selection can change at dispatch. Only native OpenAI routes are classified as
  `provider-default`; other adapters may still resolve a host downstream (for example,
  `AZURE_OPENAI_ENDPOINT`), so unresolved routes report `unknown`.
  Use request receipts, not this snapshot, to establish the actual transport.
- Custom endpoints use the chat-completions API (`model_type="chat"`). DSPy 3.5 otherwise sends `openai/*`
  models to `/v1/responses`, which vLLM/Ollama/llama.cpp servers do not serve, and returns empty text.
- Models need a provider prefix (`openai/...`) with a custom endpoint.
- Plain `http` is only allowed for loopback/private/link-local hosts. A public host needs `https` **and**
  `--allow-remote-endpoint`. URLs with embedded credentials, a query string or a fragment are refused.
- Keys: `--api-key-env NAME` names an environment variable; the key never appears in argv, reprs or
  `metrics.json`. Without it a fixed placeholder key is sent, so an ambient `OPENAI_API_KEY` is never leaked to
  the custom host.
- `--reflection-api-base` / `--reflection-api-key-env` put the reflection model on another server.

## Timeouts, retries, budgets

- Every request has a finite `--request-timeout` (default 120 s, max 1800 s) and `--lm-retries` (default 2,
  max 8) using DSPy's own retry loop, which does not retry auth/permission errors.
- `--max-lm-calls` counts logical LM calls across all roles, including cache hits. It does not cap HTTP
  attempts or spending. For example, with two retries, a single call can send three requests if the server
  keeps returning HTTP 503. Use `--lm-retries 0` to disable DSPy retries.
- `--max-wall-seconds` starts when the factory is built. Both limits are checked **before each LM call**.
  Once a limit is reached, the next call raises `BudgetExhausted` before I/O. Work already in progress is
  not cancelled. Retry backoff and server `Retry-After` delays can extend a call beyond the wall budget
  and beyond `request timeout × (retries + 1)`. Use an external supervisor if you need a hard deadline;
  forcibly stopping the process may prevent it from saving artifacts.
- When a call is refused, the run exits **5** with status `budget_exhausted`: `baseline_skill.md` is always saved; if the
  optimizer returned, its candidate is kept as `evolved_candidate.md` while `evolved_skill.md` stays the baseline.
  Holdout scores, improvement and p-value are `null`, never `0.0`. `--apply` never fires.
  This includes a refused call during behavioral lesson checks (`budget_stage: lesson_probes`):
  the first refusal ends the run, not a failed skill constraint. No partial probe verdict is written.
- For normalized DSPy responses, `finish_reason=length` records an `IncompleteGeneration`
  failure against the calling role, even if the partial text parses. This prevents a clipped
  judge result from contributing to a holdout verdict. The GEPA skill editor also uses
  normalized requests for string prompts with the budgeted reflection model, keeping
  its configured generation settings and finish reason. Other legacy string calls that
  return only a list do not expose a finish reason to this check.
- `metrics.json` gains `models` (roles, endpoints, limits; no keys) and `lm_budget` (calls per role, failures by
  error type, refused calls, elapsed time, exhaustion reason). Failures count failed LM calls, not individual
  HTTP attempts. Use provider records to reconcile charges.

## Dataset generation and scoring

The evolution CLI injects dataset and relevance LMs into synthetic generation and session scoring. The standalone import command is separate. Session scoring still requires consent. If a task, reflection or judge LM raises during search, even if GEPA swallows the exception, the run fails without promotion. A failure during dataset construction can precede creation of the run directory.
