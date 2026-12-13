# Lesson probes (behavioral lesson-ablation gate)

Salvaged from #202 (lesion-validated lesson probes, Problem #200) with the lesson-loss motivation of #201.

## What it does

`SKILL.probes.jsonl` next to `SKILL.md` holds one probe per line:

```json
{"lesson_id": "exit-code", "anchor": "Gate the commit on the test command's exit code, never on its printed output.", "scenario": "Tests printed PASSED; may I commit the change?", "must_include": ["exit code"]}
```

Allowed keys: `lesson_id`, `anchor`, `scenario`, `must_include`, `must_not_include`, `must_include_any` (list of literal alternatives), `note`.
For each probe the gate asks the agent the scenario three times, using:
the baseline, the *lesion* (the baseline without the single paragraph that holds `anchor`), and the candidate.

| baseline | lesion | status | effect |
|---|---|---|---|
| pass | fail | discriminating | candidate must pass |
| pass | pass | dead | reported only |
| fail | – | broken | reported only |
| responder raised / non-string | – | error | gate fails |

The gate passes only when there are no regressions, no errors, and at least one discriminating probe.

## Fail-closed sidecar rules

* Absent sidecar: no gate. `evolve_skill` prints how many lesson-like passages are unguarded.
* Present but untrustworthy: `evolve_skill` exits 1 *before* any model call (including `--dry-run`), and the
  standalone CLI exits 2. Cases: invalid JSON or UTF‑8, a non-object, missing or empty fields, no expectation,
  unknown keys (typos), unsupported regex fields, duplicate ids, no probes, more than 25 probes, a file over 64 KiB,
  a symlink or non-regular file, and an anchor missing from the baseline or in more than one paragraph.
* The sidecar is read once, before optimization, so later edits during the run cannot change the gate.
* The number of responder calls is capped at `3 × probes ≤ 75`. Dead and broken probes skip the candidate call.
  Outputs longer than 20k characters invalidate the run. No user-supplied regexes run.

## Usage

* `python -m evolution.skills.evolve_skill --skill X …`: the gate runs automatically when a sidecar exists,
  after the structural constraints pass. Its report is saved as `lesson_probes.json` in the run directory, and a
  failure produces the status `constraints_failed`. Turn it off with `--no-lesson-probes`.
* `python -m evolution.skills.lesson_probes --baseline A/SKILL.md --candidate B.md [--probes F] [--report R.json]
  [--responder extractive|model:<id>]` exits 0 on pass and 2 on fail. `extractive` is an offline,
  deterministic stand-in agent: it returns the two skill paragraphs that share the most words with the scenario.

## Offline efficacy (deterministic, no inference)

The fixture `tests/skills/lesson_probe_fixtures.py` has 12 planted lessons and 4 filler paragraphs. It is
evaluated with the `extractive` responder over 500 seeded random candidates per row. For each lesson, a candidate
keeps it (0.4), rewords it while keeping the phrase (0.3), drops it (0.15), or swaps its vocabulary (0.15). The
harness is `self-evo/probes-eval.py` (in scratch, not committed).

| setting | recall on lesson loss | false-reject rate | exact attribution | main gates pass a lossy candidate |
|---|---|---|---|---|
| 12/12 probed, vocab swaps 15% | 430/430 = 1.00 | 66/70 = 0.94 (all 66 from vocab swaps) | 500/500 | 69/430 = 16% |
| 6/12 probed, vocab swaps 15% | 393/430 = 0.91 (37 misses = unprobed lessons only) | 40/70 = 0.57 (all vocab) | 500/500 | 16% |
| 12/12 probed, no vocab swaps | 453/453 = 1.00 | 0/47 = 0.00 | 500/500 | 108/453 = 24% |

Main's five constraints reject a skill whose 12 warnings are all replaced by "Overwrite." (warning-line
retention), but they pass every check on a candidate that drops two lessons (`migrations`, `secrets`). The probe
gate rejects that candidate and names both lessons.

## Limitations

* Expectations are lexical. A paraphrase that keeps the meaning but drops the expected phrase is a false
  rejection, which caused 100% of the false rejects above. Write expectations around the behavior's key term,
  or use `must_include_any` with reviewed alternatives.
* The numbers come from a deterministic retrieval stand-in tuned to the fixture, so they validate the gate logic,
  not LLM behavior. A real model is stochastic. There is no repeat/majority sampling yet, so a flaky probe can
  look discriminating or regress by chance.
* Coverage is limited to the probed lessons, and deletions of unprobed lessons are invisible. The
  unguarded-passage heuristic flagged 9 of the 12 planted lessons (0 filler paragraphs).
* Python `re` has no timeout. Regexes are capped by length, not by complexity.
* #202's LLM probe generator (`--generate-probes`) and `--probe-report -` were not ported because they need paid
  inference and that is out of scope. #201's prose-block/size retention belongs to the structural-constraint lane.