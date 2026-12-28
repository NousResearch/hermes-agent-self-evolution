# Restricted integer Python → Lean 4 bridge (`evolution/code/int_bridge.py`)

Use Lean 4.36.0 on PATH or pass `--lean /absolute/path/to/lean`. Only VERIFIED exits 0; REFUTED exits 2. Use trusted local inputs only: the tactic screen and subprocess limits are not a sandbox. Claims cover the extracted function under the supplied constant bindings, not the runtime module. This bridge narrows
scope to **loop-free int/bool functions** so every accepted claim is a closed kernel proof.

## Pipeline
1. **Translate (fail-closed).** `ast.parse` only. A closed node whitelist; anything else raises `Reject` →
   `UNSUPPORTED`. Loops, comprehensions, attributes, floats, strings, chained comparisons, int truthiness,
   `**` with a non-literal or negative exponent, and names first bound in a branch are all rejected.
   Module-level `NAME = <int literal>` constants are inlined when a def is extracted from a real file.
2. **Differential (CPython vs executable Lean 4.36).** About 300 random and edge inputs, including 2^64 and
   10^30, plus an exhaustive grid for arity ≤ 2. The validated source runs in `python -I -S` with only
   `min/max/abs` builtins and CPU/memory rlimits. The Lean translation runs via `lean --run`. Any
   disagreement gives `BRIDGE_MISMATCH`, and any harness failure gives `BRIDGE_ERROR`. Both stop the run.
3. **Refute.** The first input in the precondition where ref ≠ opt in CPython is reported with both outcomes.
   It is then re-checked by the Lean kernel: `theorem refuted : opt_fn c ≠ ref_fn c := by decide`.
4. **Prove.** The challenge is frozen: prelude, `#guard`s, ref, opt, an optional precondition with a
   kernel-checked non-vacuity witness, and the theorem `opt_fn x.. = ref_fn x..`. Equality over
   `Except PyErr _` also covers ZeroDivision/Assertion behaviour. Closed tactic templates are tried in order. A
   user tactic file is optional; it is screened and the statement cannot be changed.
5. **Gate.** The frozen specification (`Spec.lean`, including `def opt_equiv_stmt : Prop`) and each proof
   attempt (`ProofN.lean`) are compiled separately with `lean --json --trust=0 -o`. After checking that
   `Spec.olean`'s SHA-256 did not change and compilation exited 0 with no errors, a separate `Audit.lean`
   process loads `ProofN.olean` at `trustLevel := 0`, confirms `opt_equiv` is a theorem in `ProofN` with no
   universe params whose kernel type equals `Spec.opt_equiv_stmt`, and checks `Lean.collectAxioms` ⊆
   {propext, Classical.choice, Quot.sound}.

Trusted: the Lean kernel, the bridge (~450 LoC), and the prelude models. `//` and `%` use `Int.fdiv`/`Int.fmod`
with an explicit zero check. For a positive literal divisor they use Euclidean `/`/`%`, justified by the
kernel-proved `Py.floordiv_lit`/`Py.mod_lit`. Everything is `#guard`-checked against CPython values at build time.

## Results (`python -m evolution.code.int_bridge REF OPT [...]`, Lean 4.36.0 aarch64)
| ref → opt | verdict | evidence |
|---|---|---|
| `(n+7)//8*8` → `n + (-n)%8` | VERIFIED (template `simp_omega`) | axioms [propext, Quot.sound]; 309 cases equal |
| assert-guarded `max(lo,min(v,hi))` → if/elif chain | VERIFIED (`split_omega`) | covers AssertionError equality |
| **Hermes `agent/image_replay.py::replay_frontier`** → `max(0, total//keep*keep - keep)` | REFUTED | `(total=-171383, keep=0)`: ref `ok 0`, opt ZeroDivisionError; kernel-confirmed |
| same, precondition `keep > 0` | VERIFIED (user tactics `bridge_examples/replay_frontier.tactics`, screened) | axioms [Classical.choice, Quot.sound, propext]; 182/381 cases in precondition; templates alone fail (nonlinear) |
| `(n+7)//8*8` → `n + n%8` | REFUTED | n=47: 48 vs 54 |
| `-(x//2)` → `(-x)//2` | REFUTED | x=47: -23 vs -24 (floor vs trunc intuition) |
| `b != 0 and a//b > 2` → hoisted `a//b` | REFUTED | (46,0): False vs ZeroDivisionError (short-circuit modelled) |
| clamp without assert | REFUTED | (50,11,-23): AssertionError vs -23 |
| Hermes `pty_bridge._clamp_dimension` | UNSUPPORTED | `try`/`int()` coercion rejected |

Tamper tests: the screen rejects `sorry`, `native_decide`, command injection (`axiom`, `#print`), `set_option`
and `run_tac`. With the screen bypassed, the separate-module `.olean` kernel audit still refuses `sorry`,
a spoofed `logInfo "'opt_equiv' depends on axioms: [propext]"` (including with `-- #print axioms opt_equiv`),
and command/macro breakouts overriding `#print axioms`. A corrupted prelude model is caught as
BRIDGE_MISMATCH by the differential run, or as BRIDGE_ERROR by the kernel-checked lemma.

## Limits
- No loops, recursion, lists, floats, strings, exceptions other than ZeroDivision/Assertion, or `try`. `assert` is
  modelled as active, so under `python -O` the ref semantics differ.
- `min`/`max` are value-modelled; this is fine for ints and wrong for objects with custom ordering. Bool params only
  take `True`/`False`. There is no `int` subclassing or `__index__`.
- Closed templates cover linear arithmetic, literal div/mod and case splits. Division by a variable needs a
  hand proof (as for `replay_frontier`). Equivalence says nothing about speed.
- The bridge itself has no mechanised proof of semantic preservation. The mitigations are a small whitelist,
  differential runs on every check, and `#guard`s.
- A refutation is a single sampled witness. Passing the random tests without a proof is reported only as UNVERIFIED.
