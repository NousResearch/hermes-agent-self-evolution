# Model roles, local endpoints and LM budgets

`evolution/core/models.py` builds every DSPy LM the skill pipeline uses, one per role:

| role | default model | settings |
|---|---|---|
| `task` | `--eval-model` | runs the skill being optimized |
| `judge` | `--judge-model` (default: eval model) | temperature 0 |
| `reflection` | `--optimizer-model` | temperature 1, 32k output tokens, optional own endpoint |
| `dataset` | judge model | synthetic generation (hook, see below) |
| `relevance` | eval model | session relevance scoring (hook, see below) |

## Local / custom endpoints

```bash
python -m evolution.skills.evolve_skill --skill my-skill --eval-source golden --dataset-path ds/ \
  --api-base http://127.0.0.1:8000/v1 --eval-model openai/qwen3-8b --optimizer-model openai/qwen3-32b \
  --request-timeout 60 --lm-retries 2 --max-lm-calls 2000 --max-wall-seconds 3600
```

- The endpoint is passed explicitly to each LM. `OPENAI_BASE_URL` is never read and no LiteLLM/DSPy global is
  set; the task LM is scoped with `dspy.context`, not `dspy.configure`.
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
- `--max-lm-calls` and `--max-wall-seconds` set a shared, cooperative budget over all roles. The budget counts
  every LM call, including DSPy cache hits. Once spent, calls are refused before any I/O
  (`BudgetExhausted`); there is no watchdog thread and no `os._exit`. A call already in flight is bounded by
  `timeout × (retries + 1)`. The wall clock starts when the factory is built.
- On exhaustion the run exits **5** with status `budget_exhausted`: `baseline_skill.md` is always saved; if the
  optimizer returned, its candidate is kept as `evolved_candidate.md` while `evolved_skill.md` stays the baseline.
  Holdout scores, improvement and p-value are `null`, never `0.0`. `--apply` never fires.
- `metrics.json` gains `models` (roles, endpoints, limits; no keys) and `lm_budget` (calls per role, failures by
  error type, refused calls, elapsed time, exhaustion reason).

## Hooks for dataset builders

`SyntheticDatasetBuilder` and `build_dataset_from_external` still construct their own LM. `evolve_skill`
passes `lm=factory.lm("dataset" | "relevance")` as soon as either accepts an `lm` keyword (checked with
`models.accepts_lm`). Until then, combining a custom endpoint with `--eval-source synthetic` or `sessiondb`
fails before any call rather than silently using a default provider; use a saved golden dataset.

## Not supported

OAuth credential reuse (ChatGPT/Codex/Copilot tokens) and subscription proxy shims are deliberately out of
scope: only OpenAI-compatible HTTP endpoints with an API key (or none) are built here.
