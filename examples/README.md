# Run a local smoke test

Install `pip install -e .` in `.venv` or set `PYTHON` to the interpreter. Paths are relative to the caller. From the repo root:

```sh
./evolve.sh examples/hermes-agent-fixture/skills/testing/demo-skill --dry-run
```

For **real inference**, first provision Ollama locally with `qwen2.5:3b-instruct`. No remote credentials, sessions or automatic apply are required.

```sh
OPENAI_API_KEY=ollama OPENAI_BASE_URL=http://127.0.0.1:11434/v1 \
OPENAI_API_BASE=http://127.0.0.1:11434/v1 \
./evolve.sh examples/hermes-agent-fixture/skills/testing/demo-skill 3 \
  --eval-source golden --dataset-path examples/golden-datasets/demo-skill \
  --metric heuristic --eval-model openai/qwen2.5:3b-instruct \
  --optimizer-model openai/qwen2.5:3b-instruct
```

Inspect `output/demo-skill/<timestamp>/metrics.json` and `skill.diff`. Exit 3 indicates no promotion (including unchanged text or a rejected edit); 4 means insufficient data; 1 indicates an error. Six held-out reviews are a smoke test, not evidence of production quality. Heuristic scores cannot authorize `--apply`. Adapted from #76 and #181.
