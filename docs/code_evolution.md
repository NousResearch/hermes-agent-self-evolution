# Single-function code evolution (`evolution.code.evolve_function`)

Focused Phase 4 workflow for evolving one tracked Python function behind
isolated pytest gates and AST signature/scope checks (see #116).

```bash
# Dry-run: verify target extraction, baseline red control, and regression tests
python -m evolution.code.evolve_function \
  --repo /path/to/repo \
  --target pkg/pricing.py::expected_value \
  --test-path tests/test_pricing.py \
  --regression-test tests/test_portfolio.py \
  --dry-run

# Live repair run with explicit endpoint, LM budget, and local review branch
python -m evolution.code.evolve_function \
  --repo /path/to/repo \
  --target pkg/pricing.py::expected_value \
  --test-path tests/test_pricing.py \
  --regression-test tests/test_portfolio.py \
  --optimizer-model openai/qwen/qwen4-max \
  --api-base http://127.0.0.1:8000/v1 \
  --max-lm-calls 5 \
  --repair-evidence \
  --create-branch
```

## Guardrails

1. **No in-process execution of candidate Python.** Candidate source is parsed
   with `ast.parse` only inside the optimizer process. Every pytest check runs
   in a separate subprocess inside a fresh disposable `git clone --local --shared`
   with hooks disabled (`core.hooksPath=/dev/null`), a minimal allowlisted
   subprocess environment (no caller secrets, `GIT_*`, or `PYTEST_ADDOPTS`),
   an empty boundary `pytest.ini` beside the checkout (preventing parent
   directory config leakage while preserving the repo's own config), and a
   temporary `HOME` / `XDG_*` / `HERMES_HOME` / `TMPDIR`.
2. **Single-function AST scope & frozen signatures.** The target, selected
   test files, git-tracked/non-ignored `conftest.py` files (excluding ignored
   virtualenvs and submodules), and dedicated root pytest config files
   (`pytest.ini`, `.pytest.ini`, `pytest.toml`, `.pytest.toml`) must be tracked
   and clean relative to `HEAD` (no symlinks, no dirty edits, no test-file
   targets). Proposals must contain exactly one `def`/`async def` matching the
   original name, kind, arguments, return annotation, and decorators. Splicing
   preserves multiline strings and line endings, and is AST-checked to prove
   both that the spliced body matches the proposal AST and that nothing outside
   the target function body changed. Docstring-, comment-, or formatting-only
   edits are rejected.
3. **Hard binary pytest gate with clean red baseline.** Pytest failures are hard
   rejections, never partial penalties. `--maxfail=0` is passed so repo
   `addopts` like `-x` cannot truncate the baseline test set. At least one
   target test must fail cleanly on the baseline (`rc == 1`, `failures > 0`,
   `errors == 0`; collection or setup errors fail fast, and passing baselines
   exit `4` `baseline_not_red`), optional `--regression-test` selectors must be
   disjoint from `--test-path` and pass at least one non-skipped test on the
   baseline, and an accepted candidate must pass 100% of every non-skipped
   baseline test with the exact same executed test set and zero newly skipped
   nodes.
4. **Test-file integrity.** Target source, selected test files, and `conftest.py`
   files are SHA-256 hashed before and after every pytest run, and
   `git diff --name-only -z` is checked for unexpected tracked modifications.
5. **Optional `repair-outcome` verification (`--repair-evidence`, CPython 3.12+).**
   Runs single-process pytest (passing `-n 0` when `pytest-xdist` is installed
   in the target interpreter) with an isolated copy of
   `evolution.verification.pytest_evidence`, validates baseline file-level
   coverage before any LM spend, and requires
   `evolution.verification.repair_outcome.compare` to return `repair_only`
   (confirming target-file coverage, matching execution order, and unchanged
   test digests).
6. **Safe local review branch (`--create-branch`).** Default runs write review
   artifacts (`baseline.py`, plus `metrics.json` for completed baseline/loop
   outcomes and `candidate.py` / `patch.diff` on verified improvement) to
   `output/code/` only; preflight validation errors (invalid target, dirty
   files, collection/setup errors) fail fast without writing `metrics.json`.
   `--create-branch` validates the branch name and ref namespace up front,
   commits in a disposable clone with hooks disabled, and fetches the single
   commit into `refs/heads/<branch>` without switching branches, modifying the
   working tree, or pushing upstream.

## Exit codes

| Code | Status | Meaning |
|---|---|---|
| `0` | `improved` / `dry_run` | Candidate passed every gate (or dry-run controls succeeded) |
| `1` | `error` | Invalid config/target, dirty file, collection/setup error, tamper detected, or provider error |
| `3` | `no_solution` | Iterations finished without a candidate passing all gates |
| `4` | `baseline_not_red` / `baseline_regression_failed` | Baseline did not reproduce a target failure or failed regression tests |
| `5` | `budget_exhausted` | Shared LM call or wall-clock budget reached |

## Limits

- Running pytest executes repository and candidate code in a subprocess; use only
  trusted repositories. Process/clone isolation and env sanitization are defense-
  in-depth for trusted repos, not a hostile-code sandbox.
- The optimizer Python interpreter must be able to parse the target file's Python
  syntax (`ast.parse`). `--repair-evidence` requires CPython 3.12+ in the target
  `--python` interpreter.
- If the target repository is installed editable in `--python`'s environment,
  ensure tests import from the checkout (or enable `--repair-evidence`, which
  verifies the target file inside the disposable clone was executed).
- Redirecting `HOME` into an isolated temp directory hides `pip install --user`
  packages and may break `pyenv` shims; pass `--python` pointing at a concrete
  virtualenv or interpreter binary when needed.
- Repository `addopts` flags like `--stepwise` are not overridden by
  `--maxfail=0`; if they truncate execution, the baseline fails closed.
- Flaky tests can produce false positives on a single red-to-green pass; use
  deterministic tests and always review the resulting diff or local branch.
- Scope is intentionally one function in one tracked `.py` file per run; multi-file
  refactors and external Darwinian Evolver CLI orchestration remain out of scope.
