# Four-cell routing transfer audit (synthetic example)

Does a skill-description edit that helps the **lexical** proxy also help the
**model** that routes in Hermes? `evolution.routing compare` runs one selector
over two catalogs; it cannot answer that. The `transfer` audit aligns the same
pinned request batch across four cells — (original, edited) catalog × (lexical,
model) selector — and attributes every change by stable query ID.

Everything here is **synthetic and public**. The "model" is a scripted stand-in
(`synthetic-scripted`) whose recorded answers live in two catalog-bound traces.
It demonstrates the mechanism only. It is **not** evidence about any real model's
routing accuracy, and the labels were written for this demo, not independently
reviewed.

## The counterexample

The edit broadens `notes` with `standup sync huddle`. On this batch:

| Cell | Baseline accuracy | Candidate accuracy |
|---|---:|---:|
| Lexical | 0.40 | 0.80 |
| Model (scripted) | 1.00 | 0.80 |

The lexical proxy gains two requests (`n1`, `n2`) and loses none — a single
lexical metric reads this as a clear improvement. But the scripted model was
already correct on `n1` and the keyword-stuffed edit pushes it to `inbox`. The
four-cell audit labels `n1` as `lexical_gain_model_loss`: the gain the lexical
metric celebrates is exactly where the model regresses. `n2` is
`lexical_only_improved` (lexical wins, model unchanged).

## Run it

From the repository root, with the package importable (`pip install -e .`):

```bash
cd examples/routing-transfer
PIN=$(python - <<'PY'
from evolution.routing import RoutingDataset
print(RoutingDataset.load("requests.jsonl").digest())
PY
)
python -m evolution.routing transfer \
  --skills-dir skills --dataset requests.jsonl --candidate candidate.json \
  --pin "$PIN" --threshold 0 \
  --model-original model_original.jsonl --model-candidate model_candidate.jsonl
```

Exit `0` means complete, comparable evidence was aligned (not that the edit is
approved). Look at `category_counts.lexical_gain_model_loss`, `model.losses`, and
the per-query table. `--threshold 0` fixes the lexical abstention threshold so the
demo does not depend on dev calibration; omit it to calibrate on a dev split.

Regenerate every file offline (no model, no network):

```bash
python examples/routing-transfer/make_fixtures.py
```

## Trace format

One JSONL row per request ID per catalog arm:

```json
{"id": "n1", "catalog": "<SkillCatalog.digest() of this arm>",
 "dataset": "<RoutingDataset.digest() of the pinned split>",
 "prompt_sha": "<sha256 of selection_prompt(query, this arm's catalog)>",
 "output": "notes", "model": "synthetic-scripted"}
```

`trace_plan(dataset, catalog)` yields the bound template; the caller fills
`output` and `model` from its own selector call. Rows may appear in any order;
alignment is by ID, never by position or shared question text. See
[docs/routing.md](../../docs/routing.md) for the evidence rules, privacy defaults,
and limitations. Promotion still requires `regression_gate`; this audit is a
diagnostic, not a gate.