# Routing (skill discovery) evaluation

Issue #186: a SKILL.md description competes with every other description in
`skills_list()`. Per-skill guardrails can't see that, so a description edit can
win its own eval while stealing neighbours' traffic. `evolution.routing`
measures routing against the **whole catalog** and gates description
candidates on paired, held-out, non-regression. Salvaged from #207 (credit:
its author) with the abstention bug fixed.

Fully offline: a deterministic BM25 router (`LexicalSelector`) and replay of
recorded external selector outputs (`--predictions`). No model is called.

## CLI

```
python -m evolution.routing catalog   --skills-dir ../hermes/skills
python -m evolution.routing check     --skills-dir ../hermes/skills [--dataset F] [--no-blind]
python -m evolution.routing eval      --skills-dir D [--split test] [--fields name,description]
                                      [--threshold T --margin M | (dev-calibrated)] [--predictions P.jsonl]
python -m evolution.routing compare   --skills-dir D --candidate C.json --pin DIGEST
                                      [--max-token-increase N] [--baseline-execution x --candidate-execution y]
python -m evolution.routing transfer  --skills-dir D --candidate C.json --pin DIGEST
                                      --model-original A.jsonl --model-candidate B.jsonl
                                      [--threshold T --margin M] [--summary-only]
python -m evolution.routing benchmark --skills-dir D [--broaden-skill github] [--output R.json]
```

Exit codes: `0` ok/accepted, `1` gate rejected, `2` integrity/usage error.
`--dataset` defaults to the bundled `evolution/routing/data/hermes_public_v1.jsonl`.
`C.json` is `{"skill-name": "new description", ...}`; names/order may not change.

## Semantics

* **Three-way decisions.** `Decision.selected` (skill in catalog), `abstained`
  (explicit NONE), or `unknown` (hallucinated/unparseable/missing). Unknown is
  always wrong — #207 mapped it to `None`, so a selector inventing names scored
  100% "rejection" on no-skill queries (benchmark control below reproduces it).
  `parse_selection` accepts exact name, quoted/backticked, `/name`, unambiguous
  case-fold; empty, bare `/`, multi-name and unknown names are UNKNOWN.
* **Metric vector:** accuracy (+Wilson 95% CI), positive_accuracy,
  abstention_recall/precision, false_load_rate, missed_rate,
  decoy_capture_rate (hard negatives), family_confusion_rate, unknown_rate,
  catalog_tokens (chars/4 of the listing), per_skill, per_kind, top_confusions.
* **Split integrity (`check_integrity`)** — errors on duplicate ids, unknown
  split/kind, labels/decoys absent from the catalog, kind/label contradictions,
  exact or near-duplicate (Jaccard ≥ 0.8) queries across splits, and
  **blinding** failures on positives: the query names the skill verbatim or
  >50% of its content words are copied from the expected description.
* **Calibration** of abstention threshold/margin uses `dev` only; reports use `test`.
* **Paired competitive routing (`compare`)** runs one selector over baseline
  and candidate catalogs on the same queries: wins/losses, exact McNemar p,
  `captured` (foreign queries newly pulled by an edited skill) and `victims`
  (untouched skills that lost queries — including indirect IDF shifts).
* **Regression gate (`regression_gate`, `GatePolicy`)** refuses outright on
  integrity failure, empty/non-held-out split, pinned-digest mismatch, or a
  candidate that changes names/empties/over-lengthens descriptions; otherwise
  rejects on net losses, victim losses, captured traffic, abstention drop,
  false-load increase, any unknowns, token budget overrun, or a drop in
  `P(found) × P(success | loaded)` (execution rates are caller-supplied).
  Independently require nondecreasing positive hits overall and per edited
  skill, with at least one correct held-out route to each edited skill.
  `edited_support_and_hits` gives `[labeled, baseline correct, candidate correct]`.
  Missing evidence blocks acceptance; it does not prove an edit harmful.
  Identity controls have no edited skills. Rate checks use counts, not rounded reports.

### Negative control: erase one description at a time

With Hermes `cb1298072fc9`, from each routing checkout run
`PYTHONPATH=$PWD python /path/to/tests/routing/check_gate_controls.py ../h-skills-base/skills`.
On the previously exposed 60 public test cases, replace each of 43 descriptions
in turn with `x`. At `ada2f3b` an always-abstaining selector passed all 43;
now it passes none. The default lexical selector passed 24 before and 5 now.
Both identity controls still pass. Names remain visible, so an erased description
can still route correctly. These correlated stress cases measure gate behavior,
not a false-positive rate or independent validation of a proposed edit.
Passing this gate is not evidence of semantic quality or authorization to deploy.

## Oracle API for the targets lane

```python
from evolution.routing import (SkillCatalog, RoutingDataset, calibrate_lexical,
                               regression_gate, GatePolicy, compare, evaluate)
from evolution.routing.cli import DEFAULT_DATASET

base = SkillCatalog.from_skills_dir(Path("../hermes/skills"))
ds = RoutingDataset.load(DEFAULT_DATASET)
router = calibrate_lexical(ds.split("dev"), base)            # deterministic, offline
cand = base.with_descriptions({"github": proposed_text})      # ValueError on unknown skill
res = regression_gate(ds, base, cand, router, GatePolicy(max_token_increase=0),
                      pinned_digest=trusted_test_pin)  # saved before candidate search
res.accepted, res.reasons, res.checks                         # bool, [str], dict
```

Use `text_selector(complete_fn)` to plug in an LLM call you make yourself.
For one catalog, pass `PredictionsSelector.load(path, ds.examples)` to `evaluate`.
`compare` and `regression_gate` reject it because replaying the same outputs
twice gives no evidence about how the candidate routes queries. This also
applies to wrappers that forward a recorded `Decision` unchanged. Its
`replayed` marker does not affect decision equality or standalone metrics.
Identical live answers are allowed. Custom selectors that reconstruct decisions
must ensure that their evidence actually belongs to the catalog being scored;
the gate cannot establish that from answer values alone.
For repeated query text, supply one JSONL row per observed ID, for example
`{"id":"a","output":"NONE"}`. Missing IDs score as unknown. Query-only
rows are ambiguous for repeated requests and raise an error.

An ID alone does not show which request was answered: editing a query keeps its
ID. Record what each output answered, in the fields `order --collect` writes:
`dataset` (`RoutingDataset.digest()` of the scored split), `catalog`
(`SkillCatalog.digest()`), `arm` and `model`. Each of these fields must agree
across matched rows if supplied. `requested` is optional on each row; when
present it must equal `model`. A digest for another split or listing, mixed
arms or mixed models makes `eval` exit 2. In the `replay` report,
`dataset_bound: true` means the matched predictions carry the scored split's
digest. It does not verify prompt contents or coverage: missing predictions
still score as unknown. Legacy files without that digest report `false`. To rescore old outputs after correcting only a label, supply `id`,
`query` and `catalog` without `dataset`: the query text is still checked. Never tune
descriptions against `test`; use `train`/`dev` and pin the test digest.

## Replay pins

Save the reviewed `test_digest` from validation independently, before search.
Recomputing the expected pin from the file being checked defeats the check.
Pins now use full SHA-256 over the ordered parsed examples (all fields), not
ASCII-normalized words sorted by ID. Old short dataset pins are intentionally
invalid; review the original data before regenerating. JSON key order and
serialization whitespace outside field values do not matter. This is an input
identity check, not a signature or proof that the test set was kept private.

Run `PYTHONPATH=$PWD python /path/to/tests/routing/check_pin.py ../h-skills-base/skills`
from `64eeb88` and this checkout. Appending a Chinese cancellation instruction
to each public test request individually left 60/60 pins unchanged before,
0/60 now. With all 60 changed, the old identity gate accepted the modified
split against the original pin; the new gate refuses it before selection.

The historical run used `60` for 120 local Qwen 2.5 3B calls, alternating
original/modified order by pair. In one run, 23 selections switched to abstain,
4 kept the same skill and 33 abstained both times. This intentionally changes
meaning; it tests the importance of preserving literal inputs, **not** model
accuracy. The public split has already been used for exploration.

## Four-cell transfer audit (lexical × model, two catalogs)

Issue #186: a description edit can win the lexical proxy while regressing the
model that actually routes in Hermes. `compare` runs **one selector over two
catalogs**; it cannot say whether a lexical gain transfers to a model. `transfer`
aligns the **same pinned request batch** across four cells — (original, edited)
catalog × (lexical, model) selector — and attributes every change by stable query
ID. It is a diagnostic, **not a promotion gate**: `regression_gate` still owns
accept/reject, and this command neither weakens nor replaces it.

The lexical cells run live offline. The model cells come from **two separately
recorded traces**, each bound to its own catalog version. A single recording can
never stand in for both arms (the #480/#503 rule): the candidate-arm trace must
carry the candidate catalog digest, so reusing the original recording for a real
edit is a wrong-catalog binding error. A **no-op edit** (empty rewrite, a
description overwritten with its original value, or one recording copied to both
files) is also refused: `audit_transfer` rejects identical baseline/candidate
content digests before any confirmation path. The check compares content digests,
not file paths or selection answers, so two genuinely different catalogs that
happen to select identically are still a valid audit. Decisions reuse
`parse_selection`/`is_correct`; evidence reuses the catalog, dataset and prompt
digests and the `trace_model` identity rules from the `order`/`shortlist` replays.

```sh
python -m evolution.routing transfer --skills-dir D --candidate C.json --pin DIGEST \
  --model-original A.jsonl --model-candidate B.jsonl [--threshold T --margin M] [--summary-only]
```

**CLI exit codes:** `0` complete comparable evidence aligned; `1` a report was
emitted but confirmation is refused (incomplete or incomparable); `2` an
integrity, usage or binding error (no report). Like `compare`, the CLI requires
`--pin` and the `test` split and rejects `--predictions` (the lexical arm must be
live); missing `--pin`, a non-test split, or `--predictions` are usage errors
(exit 2), as are identical catalogs and malformed trace IDs.
`--threshold`/`--margin` fix the lexical abstention settings; omit them to
calibrate on `dev`.

**Dataset input validation.** Each JSONL row is validated at load against the
`RoutingExample` schema: the row must be a JSON object, `expected` and `decoy` must
be strings or null (null is the abstain label), and `split` and `kind` must be
strings. A structurally malformed row — an array used instead of an object, a list
label, or a non-string `split`/`kind` — raises a controlled `ValueError` at load
(CLI `dataset_load_error`, exit 2) rather than a `TypeError` traceback from a later
integrity or metric lookup. `id`/`query` keep their historical string coercion;
unknown skill labels and unknown `split`/`kind` *strings* remain integrity errors
(with a report), not load errors. In `--summary-only` mode this failure reports only
the fixed `dataset_load_error` category and creates no output file.

**API behavior differs from the CLI.** `audit_transfer` raises `TransferError`
(a `ValueError` subclass; trace binding failures are `TraceBindingError` with
`arm`/`index`/`code`) for integrity, contract, pin, identical-catalog and binding
failures. An unpinned or non-test split is *not* an API exception: the API returns
a report with `confirmatory=false` (exploratory), whereas the CLI refuses such
invocations up front with exit 2. Incomplete/incomparable evidence likewise yields
`confirmatory=false` from the API and exit 1 from the CLI.

### Trace rows

One JSONL row per request ID per arm, in any order:

```json
{"id": "pos-github-test", "catalog": "<arm SkillCatalog.digest()>",
 "dataset": "<pinned split RoutingDataset.digest()>",
 "prompt_sha": "<sha256 of selection_prompt(query, arm catalog)>",
 "output": "github", "model": "qwen4:35b", "requested": "qwen4:35b"}
```

`trace_plan(dataset, catalog)` yields the bound template; fill `output`/`model`
from your own selector call (e.g. `text_selector` over a local completion). No
inference happens in this module. Alignment is by ID, never by row position or
shared question text, so repeated requests with distinct IDs keep distinct
answers (#327). Duplicate JSON keys within a row are rejected.

### Evidence rules

* **Binding errors refuse outright (CLI exit 2; API `ValueError`):** wrong catalog
  or batch digest, duplicate/conflicting ID, ID outside the split, a malformed ID
  (non-string or empty — list, object, null, number, boolean are rejected before
  any lookup), blank output, prompt-digest presence mixed within a file, mixed or
  partially missing model identity, failed split integrity, candidate contract
  violation, pin mismatch, or an identical baseline/candidate catalog digest.
* **Missing rows are missing evidence, not wrong answers.** An absent ID is
  excluded from the model paired denominator, listed under `missing`, and labeled
  `incomplete` per query — never scored as UNKNOWN. The model baseline/candidate
  metrics share the same complete-row subset so they stay comparable.
* **Incomparable material is exploratory only (CLI exit 1, API `confirmatory=false`):**
  prompt digests absent (legacy trace) or differing from the canonical template
  (a changed prompt, e.g. a format example that leaks the answer), model identity
  absent on either arm, or different model versions across arms. Anonymous rows are
  historical inspection only, not evidence of current model performance. An
  unpinned or non-test split is exploratory via the API (`confirmatory=false`) but
  a CLI usage error (exit 2), since the CLI requires `--pin` and `test`.
* **Detectable label leakage** is refused: `check_integrity` blinding errors on
  unblinded positives (exit 2), and a prompt that deviates from the canonical
  `selection_prompt` is flagged as a mismatch (exit 1). This checks consistency
  with the current template, not provider delivery or answer authenticity.
* Explicit refusals (`NONE`) are valid abstentions; hallucinated/unparseable
  outputs are UNKNOWN and always wrong, never counted as rejection.

### Report

Per arm: baseline/candidate `RoutingMetrics`, wins/losses by ID, exact McNemar p,
and `captured`/`victims` traffic attribution (the same rules as `compare`). The
lexical arm uses the full split denominator; the model arm uses the complete-row
subset. `category_counts` and `categories` give the exhaustive 3×3 grid of
(lexical delta, model delta): `both_improved`, `lexical_only_improved`,
`model_only_improved`, `both_regressed`, `lexical_only_regressed`,
`model_only_regressed`, `lexical_gain_model_loss`, `lexical_loss_model_gain`,
`unchanged`, plus `incomplete`. `lexical_gain_model_loss` is the masked-regression
case a single lexical metric hides. When no request has both model rows present,
the model arm reports `n=0`, accuracy `0.0` and `mcnemar_p=1`; these are
placeholders with no statistical interpretation, the status is `incomplete`, and
confirmation is refused. The lexical arm still uses the full split denominator.

**Privacy:** the default report contains query IDs and catalog skill-name labels
only — never raw request text or raw model outputs (unknowns appear as `UNKNOWN`).
`--summary-only` drops the row-level tables (`per_query`, `categories`) and replaces
ID lists (wins/losses, missing, prompt mismatches, captured/victims) with counts.
It is **not** pure counts: the summary still carries metadata — catalog/dataset
digests, the recorded model identity, skill names in per-skill metrics, and
aggregate metric values. Review those fields before publishing if your catalog,
model tag or IDs are sensitive. On **failure paths** `--summary-only` emits only a
fixed, explainable error category — never raw IDs, request text, outputs, untrusted
catalog content, or raw exception/parse-position detail — on stdout, stderr and any
`--output` file. This covers every input stage from the first read after argument
parsing: catalog load (`catalog_load_error`, e.g. a duplicate or invalid skill
name), empty catalog (`catalog_empty`), dataset load (`dataset_load_error`),
selector construction (`selector_error`), empty split (`empty_split`), and
candidate parse/rejection (`candidate_error`, e.g. unknown keys or an ID/query→answer
map misused as a candidate). Binding errors keep the arm, row number and reason
code; integrity failures keep the category and counts; transfer refusals keep their
reason code. These early input errors emit no stdout report and create no `--output`
file. Normal (non-summary) mode keeps the full diagnostic detail, including JSON
parse positions.

### Synthetic counterexample

[`examples/routing-transfer/`](../examples/routing-transfer/) is a public, synthetic
demo (scripted model, demo labels). Broadening `notes` raises lexical accuracy
0.40 → 0.80 with two wins and no losses, while the scripted model regresses
1.00 → 0.80 on the very request the lexical proxy newly wins
(`lexical_gain_model_loss`). Regenerate offline with `make_fixtures.py`. This
demonstrates the mechanism only; it is not evidence about any real model, and
`confirmatory=true` means the evidence structure is complete and comparable, not
that the edit is validated or approved.

### Limitations

* Two traces are one observation per arm; this is not an independent replication
  and cannot establish a generalization rate. Use fresh, independently pinned
  holdouts for confirmation, and never tune descriptions against `test`.
* A consistent model tag does not verify a provider, weights, or generation
  settings; matching prompt hashes check template consistency, not delivery.
* The lexical arm remains a cheap relative oracle, not a model of the Hermes
  router. Agreement between the two selectors bounds what a lexical-only
  optimizer can claim; it does not validate the labels or the edit.

## Benchmark: public Hermes catalog (43 skills, 785 listing tokens)

Dataset `hermes_public_v1` (163 hand-written queries; regenerate with
`data/build_hermes_public_v1.py`): 129 positives (3/skill → train/dev/test),
22 hard negatives (12 routed to a sibling, 10 to no skill, each with a decoy),
12 no-skill. Integrity passes; mean description-word overlap 0.11; test split
digest `cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02` (n=60, 43/43 skills covered).

Historical results below use the rounded threshold grid at `945b826`,
not the exact calibration sweep described below. Do not treat this already
exposed split as a new confirmation set.

| test split (n=60) | acc [95% CI] | pos acc | abstain recall | decoy capture | family conf. |
|---|---|---|---|---|---|
| name+description (router view) | 0.600 [0.47,0.71] | 0.510 | 1.00 | 0.091 | 0.102 |
| name only | 0.317 [0.21,0.44] | 0.163 | 1.00 | 0.273 | 0.102 |
| description only | 0.567 [0.44,0.68] | 0.469 | 1.00 | 0.091 | 0.102 |
| + category | 0.600 | 0.510 | 1.00 | 0.091 | 0.102 |
| + body (privileged; Hermes router can't see it) | 0.667 [0.54,0.77] | 0.592 | 1.00 | 0.091 | 0.041 |
| NEG descriptions shuffled | 0.183 | 0.000 | 1.00 | 0 | 0 |
| NEG random selector | 0.050 | 0.000 | 0.27 | 0 | 0.061 |
| NEG hallucinating selector | 0.000 (unknown_rate 1.0; #207 logic: rejection 1.0) | 0 | 0 | 0 | 0 |

Competitive broadening control: appending a greedy keyword list to `github`
is **rejected** (+23 tokens over budget; `test-driven-development` lost a
query, a victim of the IDF shift). An identity candidate is accepted.

## Limitations

* The lexical router is a cheap *relative* oracle, not a model of the LLM that
  routes in Hermes; absolute numbers are lexical-overlap bound. Its abstention
  is trivially perfect here because no-skill queries share no vocabulary with
  the catalog — LLM routers will over-load; score them via `--predictions`.
* 60 test queries → wide CIs; one query per skill in test, so per-skill
  numbers are 0/1. McNemar on this n only detects large shifts.
* Queries were written by one author who had seen the descriptions; blinding
  is enforced mechanically (no names, ≤50% copied words), not by process.
* Families bootstrap from category dirs; confusion-based clustering, the
  pairwise mutation operator and sessiondb mining (beyond the
  `examples_from_events` adapter) are not implemented.
* Bundled data is found via `__file__`; packaging it as package-data needs a
  pyproject change outside this lane.

## Does an edit survive a different catalog order?

`compare --check-reverse` or `regression_gate(..., check_reverse=True)` requires
both original and reversed baseline/candidate pairs to pass independently.
Budget four selector calls per held-out request instead of two. Inspect
`checks.reverse`; never pool repetitions as extra votes. This is an optional
stress test, not a recommendation to randomize production prefixes. The CLI
uses a lexical selector; use the Python API for model-backed comparisons.

[BiasBusters](https://arxiv.org/html/2510.00307v2) rotates competing APIs;
[registry experiments](https://arxiv.org/html/2605.23916v2) force a choice
between two similar tools. Neither directly measures an abstaining selector
with 43 distinct skills. Stable internal representations across permutations
([list-order control](https://arxiv.org/html/2605.07990v1), appendix A.28)
also do not guarantee identical decoded names. Here we test actual decisions.

`python -m evolution.routing.order ../hermes-agent/skills trace.jsonl --collect`
uses the pinned inputs and local model below. Omit `--collect` for offline replay.
New `order` traces record `prompt_sha`, the lowercase SHA-256 of the exact
UTF-8 selector prompt. Replay reconstructs it for each request, order and
repeat. Mixed coverage, mismatched hashes and duplicate JSON keys fail.
Use `--require-prompt` for comparisons: it also rejects legacy traces that
omit every digest. Otherwise those remain readable with `prompt_verified:
false`. Matching hashes check consistency with the current prompt template,
not provider delivery, generation settings or the authenticity of an answer.
Use the collecting revision when replaying a historical prompt template.

### Check whether the expected skills are available

`python -m evolution.routing.order ../hermes-agent/skills trace.jsonl --surface-roster roster.json`
adds a `surface` breakdown without filtering requests or changing the historical scores.
The diagnostic describes **expected labels**, not whether the model actually invoked a tool.
A correct raw-catalog answer can name a skill unavailable on the target platform.

Use a trusted JSON capture with `schema` set to `hermes-skill-surface/1`, the full
40-character lowercase Hermes commit in `hermes_pin`, `platform`, `session`, the raw
listing's `catalog_digest` (`SkillCatalog.digest()`), and a `skills` object keyed by
exact catalog name. For each name, record `indexed` (present in the session's prompt
index), `listed` (returned by the skill list) and `load` (`success` only when viewing
that name loads the intended skill, otherwise the refusal or mismatch reason).
Capture all three from the same installation and session type, not from file presence.
For example, a skill entry can be `{"indexed":false,"listed":true,"load":"success"}`.

Only labels passing all three checks and tasks expecting no skill count toward
`supported_requests`. Missing names are unknown. An unlisted or unindexed skill
may still be loadable by name. The report includes the roster's SHA-256; the replay
checks the catalog digest but does not authenticate the supplied capture or commit.
Omit the flag to keep the original output.

For `order`, `shortlist`, and `formats`, replay reports the recorded `model`
(per arm for `formats`). Every row must name the same nonblank model if any
row records one; `requested`, when present, must match it exactly. Traces
without either field throughout are still replayable with `model: null` for
historical inspection only. A consistent tag does not verify a provider,
weights, or generation settings. Do not treat anonymous rows as evidence of
current model performance.

Two passes over the same shuffled requests, each alternating which listing
comes first, with that order swapped on pass two. No description changes.
The repeated-order control flags any within-list disagreement. Count a stable
flip only if both repeats agree in each order, all four outputs are valid
and the two orders differ.

* 60 public requests, 240 calls per run. Original 32 then 31 correct; reverse
  33 then 34. Nine stable flips: four gains, three losses and two wrong in
  both orders. Two requests had repeat disagreement; six of 240 outputs
  were invalid. A second complete run reproduced all raw answers. Same
  requests and schedule, not independent replication.
* Post-hoc control: on `pos-apple-reminders-test` alone, removing the final
  period of the target description passed in original order. Both versions
  chose `requesting-code-review` in reverse. The second gate blocked for lack
  of positive evidence, **not** an edit-induced regression.
* This exposed split measures sensitivity, not a directional preference or a
  generalization rate. Reversal changes neighbors and prefix reuse too.

## Check reachability before buying inference

`python -m evolution.routing.shortlist ../hermes-agent/skills --ceiling 8`
uses the frozen public test inputs below without a trace, model or network.
The strict parser cannot accept a target missing from the visible pool.
Even granting every abstention and every visible target, the maximum is
`n - excluded`. This is a necessary condition, not measured performance.

| Width | Missing of 49 required skills | Maximum correct of 60 |
|---:|---:|---:|
| 8 | 14 | 46 |
| 16 | 9 | 51 |
| 24 | 6 | 54 |
| 32 | 3 | 57 |
| 43 | 0 | 60 |

Run `python -m evolution.routing.shortlist ../hermes-agent/skills --frontier`
to audit all widths with one ranking per labelled request. `strict_misses`
counts targets below the cutoff score. `tie_excluded` and `tie_included`
count targets on opposite sides of a tie spanning the cutoff, resolved by
alphabetical name. `zero_target_included` counts visible targets scoring
zero, including at full width. These counts overlap; only `strict_misses`
plus `tie_excluded` equals `excluded`.

At width 8, 16 test targets scored zero: two got in and 14 did not. At
width 32, 13 of those same 16 got in. The higher ceiling comes entirely
from admitting more zero-score targets, not better relevance ranking.

If this ceiling is below the required score, reject the fixed shortlist
without a model run. Do not tune on these public test rows. The bound does
not apply to a model that can search again or complete a task without the
labelled skill. Evaluate such systems by task completion and total cost.

### Offline zero-score tie experiment

`python -m evolution.routing.shortlist ../hermes-agent/skills --body-fill 8`
keeps the positive name/description hits in the top eight. It fills vacant
slots by local BM25 over skill bodies, breaking remaining ties by name.
Only names and descriptions appear in the resulting listing, in catalog
order. No model is called. This does not change default selection.

Compare the separate `bodies` hash as well as the listing and split hashes:
changing a manual can change these results without changing its description.
At Hermes `cb1298072fc9206c6ee5a2ad66f6d9857b231e93`, reachable labelled
requests rose from 36 to 45 of 46 on dev and 35 to 45 of 49 on public test,
with no lost targets. These are exposed diagnostics. A visible target may
still be missed, and a changed pool may induce false loads. Character counts
exclude prompt wrappers and are not token counts or prices.

## Remote N=1 smoke (before any remote collection)

All `--collect` studies on this page are local diagnostics. Before funding any
remote routing run, send exactly one metered request on the approved route:

```sh
# Set NOUS_API_KEY in the environment first. Use the skills tree at 9d752b43.
mkdir -p smoke
python -m evolution.routing.smoke run ../hermes-agent/skills \
  --role selector --provider nous --model anthropic/claude-opus-5.5 \
  --max-tokens 256 --max-requests 1 --request-id pos-apple-notes-test --out smoke/opus.json
python -m evolution.routing.smoke verify ../hermes-agent/skills smoke/opus.json   # offline
```

Every flag is required. The role must be `selector`, the provider `nous`, the
model one of `continuation.nous.MODELS`, and `--max-requests` exactly 1. A missing
or unsupported value, an unpinned listing or split, a missing key, or an existing
output exits 2 before any file or request. Failure to create the plan or
receipt file also exits 2 without dispatch; a partial plan may remain. The prompt is the exact
`selection_prompt` the order study's `original` arm sends for that pinned test
request. `smoke/opus.plan.json` records the serialized body's sha256 before
dispatch. `Nous` appends the receipt to `smoke/opus.receipts.jsonl` before it
validates the reply. A result row is written only when exactly one receipt binds
to the planned request, with matching model, `stop` finish and non-empty output.
The successful receipt includes a digest of the exact answer. Offline replay
checks that digest, the token limit and the parsed decision. This detects
inconsistent files, not coordinated rewriting of all records. A provider or
response validation failure exits 3 without a retry. Check the returned model, finish, tokens and
cost, then project spend before writing a grid. Nous sends
`reasoning_effort=medium`, so a very small `--max-tokens` may end in `length`.

## Shortlist pilot: a latency reversal under different request orders

For the public skill tree at `NousResearch/hermes-agent@f085bcd201a`, run
with a local Ollama instance and an explicitly provisioned model. Set `EVOLUTION_LOCAL_MODEL` to `qwen4:35b` or `nemotron-3-super:latest` before any `--collect` command. Historical Qwen 2.5 measurements below are not evidence for current agents:

```sh
for order in paired full-first short-first; do
  python -m evolution.routing.shortlist ../hermes-agent/skills "$order.jsonl" --collect --order "$order"
done
# Omit --collect to replay an individual file without inference.
```

120 local calls per order; only 60 distinct examples. Input is pinned to the
public listing and test split. Fixed top 8 by BM25 name+description, preserving
catalog order, versus all 43. No tuning or abstention threshold. Same prompt,
temperature 0, seed 125, 36 output tokens maximum. Paired order alternates the
first arm; blocks run each arm uninterrupted, reversing order on the last run.
A separate training example warmed the model. Elapsed time sums HTTP calls and
excludes retrieval, setup and replay. Prefill is Ollama prompt_eval_duration.

| order | full / short seconds | full / short prefill seconds |
|---|---:|---:|
| paired | 11.063 / 8.485 | 4.453 / 1.916 |
| full first | 7.787 / 8.361 | 1.128 / 1.858 |
| short first | 7.959 / 8.355 | 1.229 / 1.857 |

All orders: 52,016 vs 13,687 reported input tokens (73.7% fewer), 35 vs 38
correct, 7 wins and 4 losses for short (two-sided exact McNemar p=0.548828;
not evidence of equivalence or improvement). Wrong skills: 2 each. False loads:
0 each on 11 no-label requests. Shortlisting excluded the correct answer on
14/49 labelled queries, including two the full router answered correctly in
the paired run. Same aggregate scores do not imply identical raw outputs.

The apparent 23.3% speedup reverses to a 5.0–7.4% slowdown in blocks. This is
consistent with prefix reuse for the stable listing; cache hits were not
instrumented. Logical prompt size is not compute or billing. This is one local
model and one previously used public split, not a production Hermes A/B.
Do not replace a stable system prompt on this evidence.

## Fixed-catalog response format stress test

Same public tree and local model as above. No retrieval. Run each study with
`python -m evolution.routing.formats ../hermes-agent/skills STUDY new.jsonl --collect`;
omit `--collect` for offline replay. Uses 156 calls per development study,
120 for `replicate`. Blocked arms, identical query order, fixed seed and
temperature zero. Only `example` uses the train split (one example per skill).

| Study | Plain name | Variant A | Variant B |
|---|---:|---:|---:|
| format (dev) | 28/52 | numeric ID 19 | JSON enum with plain prompt 14 |
| format repeat (dev) | 27/52 | numeric ID 17 | JSON enum with plain prompt 12 |
| json (dev) | 29/52 | JSON prompt alone 1 | JSON prompt + enum 28 |
| intent (dev) | 28/52 | train example 29 | synonym cue 34 |
| replicate (public test) | 33/60 | synonym cue 37 | — |

Under an instruction requesting only a name, the JSON string constraint
always produced legal labels, but loaded a skill on 3/6 and then 4/6
requests needing none. Explicitly requesting a JSON string with the same
constraint brought false loads back to 0/6. The unconstrained JSON prompt
produced 50/52 invalid outputs under strict JSON parsing. This measures the
contract, not latent semantic accuracy. There is no general evidence here
against structured output. Baseline results varied despite a fixed seed.

The intent cue won 6 and lost 0 on dev; on the previously used test split it
won 6 and lost 2 (two-sided exact McNemar p=0.2891). Development comparisons
are exploratory, not independent replications. No prompt is promoted. These
results concern a standalone selector, not Hermes tool-call accuracy.

## Exact cross-split similarity join

Follow the [prefix-filter approach evaluated by Mann et al.](https://www.vldb.org/pvldb/vol9/p636-mann.pdf).
Order tokens globally by document frequency, breaking ties by token. For a pair
with Jaccard at least `t > 0`, its first shared token leaves a suffix in each
set containing the entire intersection. Each suffix divided by its set size
is therefore at least the Jaccard score. Indexing just positions meeting this
bound cannot miss a match. Recheck candidates with the original set arithmetic
and visit them in input order. At zero, even disjoint sets can qualify, so use
the full scan. Common prefixes and quadratic output can still cost quadratic time.

Run `python -m tests.routing.bench_integrity ../r-integrity-base ../h-skills-base/skills`
with trusted baseline `d0ee681` and Hermes `cb1298072fc9`. Full reports matched
in 1,000 randomized datasets. Seven randomized-order pairs per workload, one
pinned core, Python allocation peaks measured separately with tracemalloc:

| Full integrity check | Median ms before → after | Paired median speedup | Peak KB before → after |
|---|---:|---:|---:|
| Public 163 queries, 43 skills | 18.31 → 3.67 | 4.98× | 76 → 268 |
| Synthetic sparse 1,500 queries, unique identifiers | 738.77 → 6.96 | 105.81× | 408 → 2,298 |
| Synthetic dense 180 queries, 10,800 diagnostics | 28.99 → 21.00 | 1.38× | 1,118 → 1,342 |

The sparse workload favors rare-token filtering; it is not a typical speedup.
These are validation times, not agent latency. The full 24-seed catalog search
report at factory `3ca1019` remained byte-identical.

## Exact dev calibration

Calibration refuses empty or non-dev data. For each supplied margin, sort
once by decreasing top score and admit all tied rows together. Positive
scores are accepted at equality, so each distinct score, zero and one float
above the maximum cover every threshold partition. Explicit grids override
these defaults. Zero scores always abstain. For P labeled and N no-skill
queries maximize `N * correct_loads + P * correct_abstentions` (balanced
accuracy times `2PN`), then total correct, then lower threshold and margin.
With a single class use total correct. This eliminates display rounding
and replaces repeated full reports with one sort and a linear scan per margin.

Run `python -m tests.routing.bench_calibration ../r-cal-base ../h-skills-base/skills`
with trusted baseline `945b826` and Hermes `cb1298072fc9`. An exhaustive
rational oracle agreed in 1,000 randomized cases. In 21 randomized-order
pairs on one pinned core, 52 dev queries, default fields took 15.73 → 0.77 ms
(median paired 20.53×); body only 53.23 → 26.34 ms. Default decisions kept
31/52 correct. The full 24-seed factory report at `3ca1019` was byte-identical.

**Objective conflict:** name-only now abstains on every dev request. Balanced
accuracy rises from 0.4312 to 0.5 but raw hits fall from 13 to 6 (46 labeled,
6 no-skill). This is not a routing quality gain. Inspect positive recall before
using a calibrated selector; calibration is not a promotion gate. See also
[decision threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html).

## End-to-end catalog search throughput

Run `python -m tests.routing.bench_search ../r-search-base ../r-catalog-base ../h-skills-base/skills`
with trusted routing base `bd3d80a`, standalone factory `3ca1019` and Hermes
`cb1298072fc9`. Pin to one core. Seven randomized-order pairs of fresh processes,
24 seeds, four search methods, 60 policy budgets. Median wall time including
startup and report writing: 5.796 → 2.518 s, paired 2.29–2.31×. All 14 reports
matched byte for byte, including candidate histories' commitments and winners.
This measures repeated offline search, not agent inference or accuracy.

A selector retains token lists for at most 512 strings of at most 512 characters,
not serialized with it. Rebuild corpus statistics after edits. For default BM25
all matched scores are positive, so rank only matches for decisions. To fill
up to three places with zeroes, the alphabetically first three names suffice:
if k < 3 names matched, at least 3-k of those three did not (for catalogs of
at least three). Full rankings and nondefault scorers retain the dense path.

On the same workload, switching these mechanisms off individually in-process
(two runs each, exploratory) took 4.30–4.32 s with sparse ranking alone,
3.96 s with term reuse alone, 2.48 s together and 5.78 s with neither.
The cold single-query default listing is slightly slower (0.247 → 0.255 ms)
and traced peak allocations grew from 56 to 81 KB in `bench_lexical`. Full
rankings and decision details agreed on 2,000 random cases plus the public
train/dev requests. Repeats estimate timing noise, not generalization.

## Repeated offline grading

The lexical selector stores term → (document, count) postings. Unlike
[BM25S](https://arxiv.org/html/2407.03618v1), it computes contributions at
query time: experiments can change `k1` and `b` without rebuilding. Absent
terms previously added nothing; each document still sees its matching terms
in query order, duplicates included. Zero scores enter the same final sort.

From the routing checkout, with a trusted baseline at `13e032d` and Hermes
at `cb1298072fc9`, run:

```sh
python -m tests.routing.bench_lexical ../r-routing-baseline ../h-skills-base/skills
```

On one pinned CPU, 2,000 randomized comparisons and 103 train/dev queries
on 43 public skills matched including unrounded scores. Median of 21 paired
warm batch speedups: 2.48× name+description, 4.75× body. The cost is memory:
tracemalloc retained 46,411 → 84,722 bytes and 1,766,396 → 2,609,487 bytes
respectively for one index. Cold first queries took 0.245 → 0.248 ms and
23.48 → 24.88 ms. Prefer this for repeated grading, not one-off lookups.

For an end-to-end check, from the factory checkout at `a0c34ea`, repeat
with `ROOT` pointing to each routing checkout and compare the JSON bytes:

```sh
python -m evolution.factory.catalog --skills-dir ../h-skills-base/skills \
  --routing-root "$ROOT" --seeds 24 --policies 60 --output "$REPORT"
```

A single full pair took 9.83 → 5.85 seconds with identical reports. At
`--seeds 2 --policies 20`, 11 randomized-order fresh-process pairs had
median speedup 1.52× (range 1.51–1.53×), all reports identical. These are
repeated timings of one workload, not independent quality trials.
