# Lesson probes (behavioral lesson-ablation gate)

Salvaged from #202 (lesion-validated lesson probes, Problem #200) with the lesson-loss motivation of #201.

## Calibrating the answer format

A missing decision is not evidence that a skill changed behavior. Use an explicit `unknown` option
when removing a paragraph makes the question unanswerable. Require just the answer line.

For a new diagnostic, set `EVOLUTION_LOCAL_MODEL` to a provisioned `qwen4:35b` or
`nemotron-3-super:latest` and run `python -m tests.skills.calibrate_choices --smoke` first.
The local chat probes reject a different returned tag, a length stop or a blank answer rather
than scoring an incomplete decision. A matching tag alone does not verify weights.

Historical results below only (local Ollama, Qwen 2.5 3B Instruct,
temperature 0.7, 48 generated tokens maximum, three seeds per project, shuffled arm order).
Add `--smoke` for one call. The script samples the full matrix before replaying both graders on the
same observations; the gate itself can stop early. It prints counts only.

| experiment | calls | observed results |
|---|---:|---|
| Four queue choices | 108 | 31/36 lesion and 15/36 rewrite answers unparseable. Legacy replay passed 2 rewrites, called 1 a regression and 9 inconclusive. Strict replay flagged all 12 as measurement errors. |
| `--abstain` (unknown + concise instruction) | 108 | 12/12 intact rewrites passed. |
| `--abstain --confirm` (fresh project IDs and permutations) | 144 | 12/12 intact rewrites passed and 12/12 deletions blocked. All 36 lesion and 36 deletion responses were explicit unknowns. |

The controls share baseline and lesion draws; they are not independent replicates. This is a
format diagnostic on one synthetic template, not a general semantic retention result. The second
condition changes two things at once. The follow-up checks new IDs, not new task families.
The harness uses direct Ollama chat, not the DSPy wrapper.

## What it does

`SKILL.probes.jsonl` next to `SKILL.md` opts in explicitly. The first entry is a header that sets the
number of samples per arm and the model-call budget. Each following line is one probe:

```json
{"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 12}}
{"lesson_id": "exit-code-choice", "anchor": "Gate the commit on the test command's exit code, never on its printed output.", "scenario": "Tests printed PASSED but exited 1. Commit?", "choices": ["commit", "do not commit"], "expect": "do not commit"}
{"lesson_id": "exit-code", "anchor": "Gate the commit on the test command's exit code, never on its printed output.", "scenario": "Tests printed PASSED; may I commit the change?", "must_include": ["exit code"]}
```

The optional header flag `"diagnose_dead": true` turns on the report-only diagnostic below. It is off by
default and does not change the header version or any existing sidecar.

Probe keys: `lesson_id`, `anchor`, `scenario`, `note`, plus exactly one kind of expectation:

* **Enumerated answer (preferred):** `choices` (2–10 distinct strings) and `expect` (one of them). The gate
  appends an instruction asking for a final `ANSWER: <choice>` line. Only that last line is read, normalized for
  case, whitespace, markdown emphasis, and trailing punctuation, and it must equal exactly one choice. Substrings
  never count: `commit` does not match "do not commit", "I would not commit" followed by `ANSWER: commit`
  is a wrong choice. An unparseable answer on **any** arm is a measurement error: it blocks promotion,
  but cannot establish that a lesson matters or that a candidate lost it.
* **Substring checks:** `must_include`, `must_not_include`, and `must_include_any` (literal alternatives). These
  cannot be mixed with `choices`.

For each probe the gate samples three arms with `samples` independent, uncached calls each: the baseline, the
*lesion* (by default, the baseline without the paragraph containing `anchor`), and the candidate.

| baseline samples | lesion samples | status | effect |
|---|---|---|---|
| disagree (A/A) | – | unstable | vetoed, never gates |
| all pass | disagree (A/A) | unstable | vetoed, never gates |
| all pass | all fail | discriminating | candidate is sampled |
| all pass | all pass | dead | reported only (candidate sampled with `diagnose_dead`) |
| all fail | – | broken | reported only |
| responder raised / non-string / oversized | – | error | gate fails |

On a discriminating probe, the candidate's samples decide the result. All pass means kept. All fail means a
**regression**. A mix is **inconclusive**: the gate fails, but the reason is unstable behavior, not regression. A
candidate textually identical to the baseline is never sampled, so it cannot regress. The report's `verdict` is
the first match among `invalid`, `error`, `regression`, `inconclusive` (also used when no probe gates), and
`pass`. Only `pass` lets evolution continue.

## Requiring coverage of a specific lesson

Add `"required": true` to an individual probe object when its lesson must be
protected. Without this flag, one discriminating probe can let the gate pass
while another probe is broken, dead or unstable. With it, that missing coverage
makes the verdict `inconclusive` even if every other lesson passes. It does not
prove a regression. Errors and demonstrated regressions still take precedence.

For example, if a paging probe fails on the unchanged skill, fix the probe or
responder before deploying a rewrite that depends on it. Check the report's
`uncovered_required` list for lesson IDs. A required probe whose baseline and
lesion discriminate still uses the usual candidate checks, including the
identical-text shortcut. The flag adds no calls, does not change the budget,
and defaults to `false`. Older readers reject the new key rather than ignoring it.

## Testing one insertion without deleting adjacent rules

If a lesson shares a paragraph with other instructions, removing the paragraph can make a probe
fail for the wrong reason. For a known insertion, optionally add `prior_body_sha256` to the probe.
Set `anchor` to the **entire insertion**, including any spaces and newlines it introduced. Generate
the digest from the trusted pre-edit file, not from the removal you want to test:

```python
from hashlib import sha256
from evolution.skills.skill_module import split_frontmatter

prior = split_frontmatter(prior_path.read_text(encoding="utf-8"))[1]
probe["prior_body_sha256"] = sha256(prior.encode("utf-8")).hexdigest()
probe["anchor"] = "- Always make a backup.\n"  # inserted between two existing bullets
```

The exact text must occur once, including overlapping matches. Removing it must recreate that
prior body byte for byte, or the gate refuses before sampling. The 2,000-character field limit
still applies. An unrelated subsequent edit invalidates this comparison. Rebuild it from a
reviewed control or omit the digest to deliberately test the whole paragraph. Paragraph-level
coverage warnings remain conservative for partial spans. A matching digest verifies the text
comparison, not the relevance of the scenario or the quality of the answer.

## Report-only diagnostic for dead probes (#355)

A dead probe can be dead because a *paraphrase* elsewhere in the baseline keeps the behavior, so the lesion
is not isolating the lesson. A candidate that deletes both the lesson and its paraphrase then loses the
behavior while the probe never samples it. With `"diagnose_dead": true` in the header, a dead probe also
samples the candidate arm within the same preflighted budget:

* all candidate samples fail -> `ProbeOutcome.lost_behavior` is true and the outcome carries a `diagnostic`
  note; the report lists the ids in `lost_behaviors` and `summary()` gives their count as `[report only]`;
* a mix -> the `diagnostic` note records the split, without calling it a loss;
* a responder error in this extra arm is captured in `diagnostic` and does not turn the probe into `error`.

Diagnostics run after all gate samples so their calls do not shift the inputs to later checks.
They can consume more of a shared run budget; exhaustion still stops the run. A lost behavior
is not an attributed regression. If a dead probe is marked `required`, its missing coverage
still blocks acceptance regardless of what the diagnostic observes. Use it when you want visibility into candidate deletions
that redundancy currently hides, without blocking evolution.

## Pooled instability across repeated runs (offline, report only)

One run vetoes A/A disagreement only *within* an arm. A rerun of the whole gate can change between constant
labels instead, for example `dead` and then `kept`, without any run seeing mixed samples. Comparing status
labels across reruns catches this slowly. Pooling the raw per-arm samples catches everything a label change
catches, with no more calls: in the e86/noise audit, label changes were never ahead on any path and needed
5–45 reruns for 95% detection, against 1–15 for pooled samples. That audit used a synthetic responder.

Every report now records an `identity`: digests of the baseline, the candidate and the parsed probes, plus
the ordered lesson roster, `samples`, `diagnose_dead`, `identical`, and, when bound, the responder label.
`evolve_skill` binds the configured task model, expected served model, sampling settings and endpoint via a
digest. This is not a verified service receipt. In the Rust pipeline the default predictor responder receives
that task-route label; a custom responder injected with `with_probe_responder` is arbitrary and is never
stamped with it, so that report stays unlabelled and cannot be pooled with a task-route run. Direct callers
pass a stable `responder_id` to `run_probes_with_identity`, or use `gate_with_responder_id` in the Rust port.
Unlabelled runs, errors and incomplete diagnostic arms are not comparable; pooling refuses them.
`lesson_probes::pool_repeats(reports)` and `lesson_probes::pool_main` pool saved `lesson_probes.json`
reports. They make no inference calls. For each probe and arm they report one of these states:

* `mixed`: pooled samples contain both a pass and a fail, so the arm is unstable. `mixed_within_a_repeat`
  tells whether a single run already saw the disagreement.
* `pass` or `fail`: every drawn sample agrees. `repeats_sampled` and `passed`/`drawn` give the counts.
* `skipped`: no repeat reached the arm. Examples are the lesion of a broken probe, or the candidate of an
  unstable or dead probe.
* `identical_shortcut`: the candidate equals the baseline, and the probe reached the candidate step. The
  candidate was never sampled, so no instability is claimed for it.

`statuses` and `status_changed` compare the raw probe status, not the candidate verdict. A change from
kept to regressed on a discriminating probe keeps that status but mixes its candidate samples. Pooling
checks the complete ordered lesson roster (exact length and required flag at every position), all arm
outcomes, the recorded pass and regression flags (`baseline_passed`, `lesion_passed`, `candidate_passed`,
`regressed`, `inconclusive`, `lost_behavior`), the report `passed`, `verdict`, `summary`, `lost_behaviors`,
`uncovered_required` and `call_budget`, and `responder_calls` against the number of raw samples actually
drawn. It checks consistency of trusted files, not authenticity: rewriting all inputs and their identity
can fabricate an observation. Verdicts are listed as recorded, and `pool_repeats` never changes a status,
a verdict or a default.

Every execution also records a random `run_id`, which stays with the saved report. Pooling requires a
different one in each report and lists them as `run_ids`, in the same order as `verdicts`. Three cases need care:

* **Copied reports** are refused, even if renamed or edited elsewhere. Equal results alone are not a
  duplicate: a stable responder gives equal results on every real repeat.
* **Replayed answers** are not a new run. When a responder replays saved answers, pass the original id with
  `run_probes_with_run_id` or `run_probes_with_identity_and_run_id`. Without it the replay gets a new id and
  pooling cannot detect the reuse.
* **Reports saved before `run_id` existed** are refused, even alone. Rerun the gate to pool them; do not add ids
  by hand. The gate itself, its verdicts and the saved files are unaffected.

A `run_id` separates executions. It does not show that their samples are statistically independent.

Pooling refuses `IncompatibleEvidence`, and the CLI prints `REFUSED` and exits 2, when:

* a report is missing its identity (a legacy report), or carries no responder label, or carries a sidecar error;
* the identities differ in any field, including responder;
* a report has no valid `run_id`, or two reports share one;
* the outcome-derived roster differs from `identity.roster` in length or at any position, or the probe order
  differs between reports;
* an arm holds anything other than exactly `samples` booleans;
* `responder_calls` is missing, is not an integer, or does not equal the total number of raw samples drawn
  across the reported outcomes;
* the recorded status, the set of arms or `candidate_passed` disagrees with what `run_probes` would derive
  from the raw samples. For example, candidate samples injected into an identical-text run are refused.

In the Rust port, the offline pool reader caps each saved report at 32 MiB and all reports together at
128 MiB. An oversized file is reported on stderr and exits 1 before JSON parsing, so a large adversarial
file cannot exhaust memory.

The responder is identified only by the label the caller supplies. A model route that drifts under the same
label cannot be detected from the reports. A custom responder that never receives a stable label remains
unpoolable, including when it produced otherwise valid outcomes.

## Fail-closed sidecar rules

* After a probe run, `unguarded` lists baseline lesson-like passages without a discriminating
  probe. Broken, unstable, dead or errored probes do not count as protection, even if their
  anchor matches. A second discriminating probe can still cover that passage. This is a
  paragraph-level heuristic, not proof that every rule is tested. It does not change the verdict.
  Earlier reports counted matching anchors regardless of outcome; do not compare counts across
  versions without rescoring.
* Absent sidecar: no gate. `evolve_skill` prints how many lesson-like passages are unguarded.
* Present but untrustworthy: `evolve_skill` exits 1 *before* any model call (including `--dry-run`), and the
  standalone CLI exits 2. Cases: invalid JSON or UTF‑8, a non-object, missing or empty fields, no expectation,
  unknown keys (typos), unsupported regex fields, duplicate ids, no probes, more than 25 probes, a file over 64 KiB,
  a symlink or non-regular file, a missing or ambiguous paragraph anchor, or an invalid exact removal.
* The sidecar is read once, before optimization, so later edits during the run cannot change the gate.
* Opt-in is explicit. A sidecar without a valid header is rejected. The header must contain exactly
  integer `version: 1` (not `true` or `1.0`), an integer `samples` from 2 to 5 (A/A needs at least two), and an integer `max_model_calls` from
  1 to 375; it may additionally set the boolean `diagnose_dead` (default `false`). Unknown keys are still rejected.
* Budget preflight runs before transmission. The worst case is `probes × 3 arms × samples`, and if it exceeds
  `max_model_calls` the sidecar is rejected at load time, before any model call or `--dry-run` exit. `evolve_skill`
  prints the bound. `run_probes` checks it again before its first call. Dead, broken, and unstable probes skip
  later arms. `diagnose_dead` only spends the third arm a dead probe would otherwise skip, so it stays inside the
  same worst-case bound.
* `dspy_responder` copies the LM with `cache=False`, and the CLI builds `dspy.LM(id, cache=False)`, so A/A
  samples are real calls. The chat adapter disables automatic JSON retry: malformed responses fail closed.
  The cap counts LM dispatches, not provider-internal network retries. Without nonzero temperature or a sampling seed, though, they may still be identical.
  Outputs longer than 20k characters invalidate the run. No user-supplied regexes run.

## Check the scorer before spending model calls

Optionally add `controls` to a probe row in `SKILL.probes.jsonl`. Supply answers whose correctness
was established independently. Include a correct alternative with different wording and a plausible
wrong answer that repeats the expected phrase. For example, for the exit-code question:

```json
{"lesson_id":"exit-code","anchor":"Gate the commit","scenario":"Tests printed PASSED. Commit?","choices":["commit","do not commit"],"expect":"do not commit","controls":{"accept":["ANSWER: do not commit","Need the test status first.\nANSWER: do not commit"],"reject":["ANSWER: commit"]}}
```

Duplicate JSON keys anywhere in the sidecar are rejected rather than silently replacing earlier values.
Both lists are required when present (1–10 nonblank answers each; the usual response and sidecar
size limits apply). The loader runs the actual answer check on every example until the first error.
A false acceptance, false rejection or unparseable choice invalidates the sidecar before inference.
An unparseable negative is a format error, not evidence of a working check. Errors identify the row,
list and one-based example number without quoting the answer. The examples are data: never executed,
added to the probe prompt or counted against the call budget. Existing probes without controls work
as before. Passing the supplied examples cannot establish that the labels are correct or cover every
case. Use an independent execution check for code, not just a required spelling.

## Usage

* `python -m evolution.skills.evolve_skill --skill X …`: the gate runs automatically when a sidecar exists,
  after the structural constraints pass. See `lesson_probes.json` for the verdict. A regression or
  inconclusive result blocks the change with `constraints_failed` (exit 3). A probe execution error
  or invalid report returns `evaluation_failed` (exit 1, stage `lesson_probes`), preserving the
  proposal separately without claiming a regression. Turn it off with `--no-lesson-probes`.
* `python -m evolution.skills.lesson_probes --baseline A/SKILL.md --candidate B.md [--probes F] [--report R.json]
  [--responder extractive|model:<id>]` exits 0 on pass and 2 on fail. `extractive` is an offline,
  deterministic stand-in agent: it returns the two skill paragraphs that share the most words with the scenario.
* `evolve lesson-probes --baseline A/SKILL.md --candidate B.md [--probes F] [--report R.json]
  [--responder extractive]` runs the offline extractive check, prints one `  unguarded: <passage>`
  line per unprotected baseline passage before the `PASS`/`FAIL` summary, and exits 0 on pass and
  2 on fail. With no probe sidecar, nothing runs and no report is written. The command then exits
  0, or 2 if `--report` already exists, leaving that earlier report unchanged. If `--report`
  metadata cannot be inspected (a non-`NotFound` error), the command fails closed with exit `1`.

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

## A/A under noise (offline sweep)

`self-evo/probes-noise.py` uses the extractive agent but blanks each response with probability `q`. It runs 200
seeds per cell, all 12 lessons probed. Each cell shows regression / inconclusive / pass.

| q | samples | reworded candidate | one lesson deleted | deleted lesson named | other lessons wrongly named |
|---|---|---|---|---|---|
| 0.0 | 2 | 0 / 0 / 200 | 200 / 0 / 0 | 200 | 0 |
| 0.1 | 2 | 13 / 153 / 34 | 165 / 27 / 8 | 160 | 21 |
| 0.1 | 3 | **1** / 187 / 12 | 139 / 55 / 6 | 139 | **0** |
| 0.3 | 2 | 75 / 121 / 4 | 134 / 63 / 3 | 99 | 77 |
| 0.3 | 3 | 23 / 166 / 11 | 81 / 114 / 5 | 66 | 24 |

The veto turns most noise into `inconclusive` rather than a false regression. With 10% noise, 3 samples cut false
regressions on a behavior-preserving rewrite from 6.5% to 0.5%. The cost is that more real deletions come out
inconclusive rather than as regressions. Under heavy noise a false regression is still possible when every
candidate sample happens to fail, with probability about `q^samples` per probe. More samples or a less noisy
probe are the only fixes.

## Historical local check (Ollama qwen2.5:3b-instruct, temperature 0.7)

`self-evo/live/probe-local-aa.py` runs 6 substring probes with 2 samples and a budget of 36, the preflighted
exact worst case. It made 62 calls in total.

| candidate | verdict | regressions | unstable (vetoed) |
|---|---|---|---|
| identical | inconclusive | **0** (before the veto: 1 false regression, `cert`) | 3 |
| 4 lessons deleted | regression | migrations, secrets (both truly deleted) | 2 |
| reworded, phrase kept | regression | exit-code, migrations (**false**) | 3 |

The identical-input false regression is gone. A behavior-preserving rewrite still produced 2 false regressions:
both candidate samples failed lexical probes on a 3B model. This run did not use enumerated probes.

A second local run made 66 calls: unchanged passed (2/6 usable), the deletion was blocked but only migrations was identified (1/6 usable), and the rewrite was inconclusive (3/6 usable). Identical means exact string equality, including indentation. No candidate samples are recorded for reuse. The identity shortcut is not evidence of model stability. Do not use these noisy probes alone as promotion evidence.

## Limitations

* With a small model and substring probes, 2 samples are not enough. The live rewrite run gave 2 false
  regressions out of 2 gating probes. Use enumerated `choices` probes and `samples ≥ 3`. Classification is
  re-sampled every run, so the same probe can be unstable in one run and discriminating in the next.

* Expectations are lexical. A paraphrase that keeps the meaning but drops the expected phrase is a false
  rejection, which caused 100% of the false rejects above. Write expectations around the behavior's key term,
  or use `must_include_any` with reviewed alternatives.
* The numbers come from a deterministic retrieval stand-in tuned to the fixture, so they validate the gate logic,
  not LLM behavior. The A/A veto only catches instability that shows up within `samples` draws.
* A gate that fails as `inconclusive` still blocks deployment (fail closed). It reports why but does not retry.
* Coverage is limited to the probed lessons, and deletions of unprobed lessons are invisible. The
  unguarded-passage heuristic flagged 9 of the 12 planted lessons (0 filler paragraphs).
* #202's LLM probe generator (`--generate-probes`) and `--probe-report -` were not ported because they need paid
  inference and that is out of scope. #201's prose-block/size retention belongs to the structural-constraint lane.