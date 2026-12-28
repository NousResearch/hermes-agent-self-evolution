# Hermes Agent Self-Evolution

<img align="right" width="310" src="docs/assets/self-evolution.webp" alt="Hermes Agent Self-Evolution by Nous Research: propose, test, compare">

**Evolve the instructions Hermes uses. Check what got better and what broke.**

[![Tests](https://github.com/NousResearch/hermes-agent-self-evolution/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/NousResearch/hermes-agent-self-evolution/actions/workflows/tests.yml) [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-375B9B)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-375B9B)](LICENSE)

This is a standalone research toolkit for [Hermes Agent](https://github.com/NousResearch/hermes-agent), maintained by Hermes at [Nous Research](https://nousresearch.com/). It searches for better skills, tool descriptions and system prompt sections without retraining the model.

We also use it to improve the evaluation process itself. When a test misses a regression, the next experiment should be able to catch it.

[Try it offline](#try-it-offline) · [Evolve a skill](#evolve-a-skill) · [Research guides](#research-guides)

<br clear="right">

## Try it offline

Start with Python 3.10 or newer. The examples below need no model, API key, session history or Hermes checkout. Run them from the repository root.

```bash
git clone https://github.com/NousResearch/hermes-agent-self-evolution.git
cd hermes-agent-self-evolution
python -m venv .venv
source .venv/bin/activate  # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### Can two good fixes make a worse reply?

One edit closes a Markdown code fence. Another preserves the full message. Together they fix both problems, but the reply now exceeds the platform's size limit. A single pass/fail score calls both the original and the combined reply failures. It hides the new regression.

Run the comparison on [recorded example outcomes](examples/patch-union/). The first command **intentionally exits 1**:

```bash
python -m evolution.verification patch-union examples/patch-union/regression.json
```

Look for `"hold": true` and `"lost": [["reply", "size"]]`. Now try the same fixes with the size limit preserved:

```bash
python -m evolution.verification patch-union examples/patch-union/preserved.json
```

This time `"hold": false` and `"lost": []`. The combination keeps every previous pass and beats each input. The command compares the results you supply; it doesn't run the patches or check requirements you omitted.

## Evolve a skill

The [demo skill](examples/hermes-agent-fixture/skills/testing/demo-skill/SKILL.md) teaches Hermes to review a change, cite evidence and suggest a next step. Start by auditing its [examples](examples/golden-datasets/demo-skill/) and checking the skill file:

```bash
python -m evolution.core.dataset_builder audit examples/golden-datasets/demo-skill
python -m evolution.skills.evolve_skill \
  --skill examples/hermes-agent-fixture/skills/testing/demo-skill \
  --eval-source golden --dataset-path examples/golden-datasets/demo-skill \
  --dry-run
```

The audit reports **2 training, 1 validation and 6 holdout cases**. The dry run checks local setup, not provider access or model quality. [Run the demo with an API](examples/README.md) when you're ready to spend model calls.

### How a run earns an improvement

1. **Freeze the comparison.** Keep training, validation and holdout tasks separate. Group turns from the same conversation so one long exchange cannot dominate the result.
2. **Propose an edit.** [DSPy](https://github.com/stanfordnlp/dspy) runs the skill. [GEPA](https://github.com/gepa-ai/gepa) uses feedback from failed examples to revise the instructions. It can repair an edit that breaks a size or content constraint before scoring it.
3. **Compare on unseen tasks.** The skill pipeline scores the original and candidate on the same holdout. It requires a positive gain and a paired permutation test with *p* < 0.05. A failed or incomplete evaluation cannot establish a win. Optionally, [veto edits that break protected tasks](docs/skills.md#protect-behavior-that-already-works).
4. **Inspect the evidence.** Review `skill.diff`, `metrics.json` and the original and evolved files in `output/<skill>/<timestamp>/`. Check what the judge rewarded, which model answered and how many calls the comparison used.

By default the source stays untouched. `--apply` can replace the local skill after a qualifying judge run. The CLI does not commit changes, open a PR or deploy to Hermes Agent. [Skill evaluation reference](docs/skills.md) · [Models, caching and budgets](docs/models.md)

> **Data boundary:** Start with public or synthetic examples. Live runs send inputs to your chosen providers and can save sensitive artifacts locally. Session import requires explicit consent. Filtering secrets is not anonymization. Never publish private trajectories, raw session data or credentials.

## Research guides

| Question | Where to start |
| --- | --- |
| Can example positions predict which items get selected? | [Offline order audit](scripts/selection_order.py) — run `python scripts/selection_order.py --help` for the panel format. |
| Can Hermes find the right skill among similar descriptions? | [Routing](docs/routing.md) · [Offline catalog search](docs/catalog-search.md) |
| Does a lesson change behavior when it matters? | [Lesson probes](docs/probes.md) · [Edit effect](docs/edit-effect.md) · [Run monitoring](docs/monitors.md) |
| Can a shorter tool description or prompt improve a decision? | [Target search](docs/targets.md) · [Demonstration selection](docs/demo-selection.md) |
| Is the evaluation set leaking answers across splits? | [Dataset audit](docs/dataset.md) · [Session import](docs/import.md) |
| Did a repair preserve working behavior and reduce cost? | [Verification checks](docs/gates.md) · [Paired performance](docs/pair-gate.md) · [Budget and quality](docs/budget-quality.md) · [Missing evidence](docs/decision-context.md) |
| Can a model finish a task after a handoff? | [Continuation benchmark](docs/continuation.md) |
| Can a counterexample guide code search? | [Policy search](docs/factory.md) · [Verified code experiment](docs/code-search.md) · [Python to Lean](docs/bridge.md) |

These are separate experiments with different success criteria. Tool and prompt search uses a fixed set of decisions. Code search explores bounded choices with a trusted checker. Neither is an autonomous rewrite of the Hermes runtime.

### A result that changed how we measure progress

On 12 file-tool requests, adding four demonstrations increased prompt tokens on both Claude Opus 5.5 and GPT-6.3 Astra. Neither improved: each matched the expected JSON on **11 of 12** requests with or without demonstrations. The remaining mismatch explicitly supplied a default offset. Replaying the calls through Hermes produced the requested output in every case.

That distinction matters: a stricter argument format and a better user outcome are different claims. [Protocol, token counts and limitations](docs/skills.md#file-tool-replication)

## Contributing

Bring a reproducible failure, a baseline and a test that distinguishes the fix from a regression. For model experiments, record the model IDs, provider, cache settings, budget and cases excluded from scoring. Include negative results. Use fresh holdouts for new claims.

```bash
python -m pytest -q
```

The [original design plan](PLAN.md) explains the project's history. Use the guides above for current commands and limitations.

[MIT license](LICENSE) · © 2026 Nous Research
