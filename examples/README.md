# Run the demo skill

Follow the [installation instructions](../README.md#try-it-offline) first. Run all commands from the repository root. The bundled code-review skill uses public examples, not session history.

## Offline

```bash
python -m evolution.skills.evolve_skill --skill examples/hermes-agent-fixture/skills/testing/demo-skill --dry-run
```

To see a regression caught without inference, compare the two [patch examples](../README.md#can-two-good-fixes-make-a-worse-reply).

## Live API run

This sends the skill and examples to a provider and **can incur charges**. The example uses the Nous API through LiteLLM's OpenAI-compatible adapter. Set `NOUS_API_KEY` in your environment using your secret manager. Set `EVAL_MODEL` and `OPTIMIZER_MODEL` to model IDs currently available on your account, including the LiteLLM `openai/` prefix before each provider ID. For example, the route `anthropic/claude-opus-5.5` becomes `openai/anthropic/claude-opus-5.5` on this endpoint. Check availability before running.

```bash
python -m evolution.skills.evolve_skill \
  --skill examples/hermes-agent-fixture/skills/testing/demo-skill \
  --eval-source golden --dataset-path examples/golden-datasets/demo-skill \
  --api-base https://inference-api.nousresearch.com/v1 \
  --api-key-env NOUS_API_KEY --allow-remote-endpoint \
  --eval-model "${EVAL_MODEL:?set a task model}" \
  --optimizer-model "${OPTIMIZER_MODEL:?set a reflection model}" \
  --iterations 3 --max-lm-calls 100 --max-wall-seconds 600
```

Add `--dry-run` to check setup without sending a request. The call budget counts logical calls, not HTTP attempts or dollars. A budget stop (exit 5) is not a quality verdict. See [model configuration](../docs/models.md) for alternative providers and [skill evaluation](../docs/skills.md) for exit codes.

Review `output/demo-skill/<timestamp>/metrics.json` and `skill.diff` after a completed comparison. This example omits `--apply`: the input file stays unchanged. Six held-out examples are a smoke test, not evidence of production quality.

Adapted from #76 and #181.
