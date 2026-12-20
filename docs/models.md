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
- DSPy omits endpoint URLs from its response-cache keys. The model wrapper adds an endpoint digest to
  the cache-only rollout ID, preserving any caller-supplied ID. Without an explicit endpoint it uses
  DSPy’s native provider resolver (for example, `ANTHROPIC_API_BASE` before `ANTHROPIC_BASE_URL`).
  This does not change request routing. Existing entries for configured endpoints will miss once.
  Repeats may still reuse a response: logical call counts are not fresh inference counts. This is not
  isolation between credentials or different model revisions at the same endpoint.
- Custom endpoints use the chat-completions API (`model_type="chat"`). DSPy 3.5 otherwise sends `openai/*`
  models to `/v1/responses`, which vLLM/Ollama/llama.cpp servers do not serve, and returns empty text.
- Models need a provider prefix (`openai/...`) with a custom endpoint.
- Plain `http` is only allowed for loopback/private/link-local hosts. A public host needs `https` **and**
  `--allow-remote-endpoint`. URLs with embedded credentials, a query string or a fragment are refused.
- Keys: `--api-key-env NAME` names an environment variable; the key never appears in argv, reprs or
  `metrics.json`. Without it a fixed placeholder key is sent, so an ambient `OPENAI_API_KEY` is never leaked to
  the custom host.
- `--reflection-api-base` / `--reflection-api-key-env` put the reflection model on another server.

## Require the model ID reported by the provider

For `evolve_skill`, add `--served-task-model ID` and/or `--served-judge-model ID`
to require exact response IDs independently of the request routes. For example,
if `--eval-model openai/team-route` returns `model: team-v3`, pass
`--served-task-model team-v3`. The judge pin requires `--metric judge` and is
not inherited from the task, even when both use the same request route.

Each pinned call checks `provider_data["model"]` before parsing, including
cached responses. DSPy can fill the normalized model name from the request;
that is not evidence. Missing or mismatched IDs record `ModelIdentityError`
against the role and prevent a successful evaluation. A provider without this
metadata cannot be used with a pin. A matching ID is a provider assertion,
not authentication of the weights or proof of a new request.

`models.roles.ROLE.expected_served_model` records the requested check, not
proof that the role ran. Use non-secret IDs. Injected factories set this on
`RoleSpec` instead. The other roles have their own independent pins:

- `--served-dataset-model ID` requires `--eval-source synthetic`.
- `--served-relevance-model ID` requires `--eval-source sessiondb` and does not
  grant permission to send session data. Live runs still need `--allow-session-data`.
- `--served-reflection-model ID` checks optimizer proposals, not task answers.

Use the ID actually returned for each role, including any provider prefix in that
ID. A shared request route does not share pins. Omitting all pins keeps existing
behavior. Dry runs validate settings only.

With CLI pins, the first recorded identity failure blocks new model calls across
roles for the rest of that run. Already dispatched requests may still complete.
For Python callers, use DSPy `Predict` or a normalized `Request`: legacy string
calls return lists without provider metadata and therefore fail even for a matching
model. Reusable factories check each response independently unless you set
`factory.budget.stop_on_identity_error = True` on a dedicated run budget.

## Repeating a skill evaluation

By default, identical requests can reuse DSPy responses across runs. To compare
fresh task and judge responses, run the same command with `--trial-id panel:1`
and then `--trial-id panel:2`. Use a fixed golden dataset for a paired comparison.
A new tag can increase provider charges. Reusing `panel:1` allows cache hits
for matching requests while the entries remain available. It does not guarantee
an identical run. Repeated rows within one trial can still hit the cache.

The tag affects task and judge requests during both optimization and holdout.
Reflection, dataset generation and relevance scoring keep their usual cache
behavior. The tag is not a provider seed and does not guarantee independent
samples. It is not sent in the model request. Use a non-sensitive label of
1–128 printable characters without surrounding whitespace: `metrics.json`
records `trial_id` (null by default) and the evaluation `seed` even on budget
stops. Call counts include cache hits.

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

## Running without cached model responses

Add `--no-response-cache` to `python -m evolution.skills.evolve_skill` to bypass DSPy response reads
and writes for this run, including task, judge, reflection, dataset and relevance models. This can
increase API charges: even identical requests within one run may go to the provider. The normal
call budget still applies. This does not disable provider prompt caching or guarantee independent samples.

Use it to check whether a failed run keeps replaying a truncated response. The flag does not delete
or repair the old entry. If fresh responses also hit the output limit, address the generation limit
or prompt rather than retrying unchanged. `metrics.json` records the factory setting under
`models.response_cache_enabled`, not a cache-hit count. Code supplying its own `ModelFactory` should
construct it with `cache=False` instead of passing the flag to `evolve()`.

## Dataset generation and scoring

The evolution CLI injects dataset and relevance LMs into synthetic generation and session scoring. The standalone import command is separate. Session scoring still requires consent. If a task, reflection or judge LM raises during search, even if GEPA swallows the exception, the run fails without promotion.

A successful HTTP response can still fail to produce a task prediction or judge score. If DSPy raises `AdapterParseError` after its fallback attempts, the role ledger records one failed prediction, not one failure per request. The optimizer cannot report `no_change` or promote a candidate on that evidence. A successful fallback does not count as a failure.

If a model error, truncated generation, DSPy adapter parse failure or invalid synthetic output
propagates out of dataset construction, the CLI exits 1
and saves the baseline and `metrics.json` with `status: evaluation_failed`, `failure_stage: dataset`,
the error class, the call budget and null scores. Budget exhaustion remains a separate exit (5).
Budgeted dataset and relevance predictions count an unrecovered adapter failure once,
not once per attempt. Invalid synthetic batches and unparseable relevance JSON also
record a role failure. A missing scoring object stops budgeted evolution rather than
shrinking its evaluation set. The standalone importer's best-effort mode still reports
and skips unparseable scores. A successful adapter fallback is not a failure.
Other setup errors, such as invalid golden data, can still precede creation of the run directory.