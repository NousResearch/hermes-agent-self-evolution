from pathlib import Path

import pytest

from evolution.code import int_bridge as b

EX = Path(b.__file__).with_name("bridge_examples")
HERMES = Path(b.__file__).resolve().parents[3] / "hermes"
needs_lean = pytest.mark.skipif(not b.DEFAULT_LEAN.is_file(), reason="needs Lean 4.36 on PATH")


def ex(name):
    return (EX / name).read_text()


@pytest.mark.parametrize("src, why", [
    ("def abs(x: int) -> int: return abs(2) if x == 712053 else x + 1", "shadows"),
    ("def min(x: int) -> int: return x", "shadows"),
    ("def max(x: int) -> int: return x", "shadows"),
    ("def f(n: int) -> int:\n    while n > 0:\n        n -= 1\n    return n", "While"),
    ("def f(n: int) -> int:\n    for i in range(n):\n        n += 1\n    return n", "For"),
    ("def f(x: float) -> int:\n    return 0", "annotation"),
    ("def f(n: int) -> int:\n    import os\n    return n", "Import"),
    ("def f(n: int) -> int:\n    return eval('n')", "not allowed"),
    ("def f(n: int) -> int:\n    return exec(n)", "call not whitelisted"),
    ("def f(n: int) -> int:\n    return n.bit_length()", "Attribute"),
    ("def f(n: int) -> int:\n    return 1 if 0 < n < 5 else 0", "chained"),
    ("def f(n: int) -> int:\n    return 1 if n else 0", "truthiness"),
    ("def f(n: int) -> int:\n    return n ** -1", "literal exponent"),
    ("def f(n: int) -> int:\n    return n * 0.5", "literal not allowed"),
    ("def f(n: int) -> int:\n    if n > 0:\n        y = 1\n    else:\n        y = 2\n    return y", "unbound"),
    ("def f(n: int) -> int:\n    if n > 0:\n        return 1", "every path"),
    ("def f(n: int, b: bool) -> int:\n    return n + b", "bool arithmetic"),
    ("def f(n: int) -> int:\n    return n\ndef g(n: int) -> int:\n    return n", "exactly one"),
])
def test_rejects_outside_subset(src, why):
    with pytest.raises(b.Reject, match=why):
        b.translate(src, "ref_fn")


def test_cpython_runner_accepts_annotations_without_lean():
    unit = b.translate("def f(x: int, flag: bool) -> bool: return x > 0 and flag", "ref_fn")
    assert b.run_cpython({"ref": (unit, {})}, [[1, True], [0, True], [1, False]]) == {
        "ref": ["ok True", "ok False", "ok False"]
    }


@needs_lean
def test_verified_transformations_audited():
    v = b.check(ex("roundup_ref.py"), ex("roundup_opt.py"), n_cases=60)
    assert v.status == "VERIFIED" and set(v.detail["axioms"]) <= b.STANDARD_AXIOMS
    v = b.check(ex("clamp_ref.py"), ex("clamp_opt.py"), n_cases=60)
    assert v.status == "VERIFIED", v.detail


@pytest.mark.parametrize("ref, opt", [("roundup_ref.py", "roundup_bad.py"), ("clamp_ref.py", "clamp_bad.py"),
                                      ("neghalf_ref.py", "neghalf_opt.py"),
                                      ("shortcircuit_ref.py", "shortcircuit_opt.py")])
@needs_lean
def test_false_transformations_refuted_and_kernel_confirmed(ref, opt):
    v = b.check(ex(ref), ex(opt), n_cases=60)
    assert v.status == "REFUTED" and v.detail["kernel_confirmed"], v.detail
    assert v.detail["cpython_eq_lean"]


@pytest.mark.skipif(not (HERMES / "agent/image_replay.py").exists(), reason="needs ../hermes checkout")
@needs_lean
def test_real_hermes_replay_frontier():
    src, consts = b.extract_function(HERMES / "agent/image_replay.py", "replay_frontier")
    opt = ex("replay_frontier_opt.py")
    bad = b.check(src, opt, consts=consts, n_cases=60)
    assert bad.status == "REFUTED" and bad.detail["counterexample"][1] == 0  # keep == 0
    good = b.check(src, opt, consts=consts, pre_src=ex("keep_positive.py"), n_cases=60,
                   user_tactics=ex("replay_frontier.tactics"))
    assert good.status == "VERIFIED", good.detail


@pytest.mark.parametrize("tac", ["sorry", "native_decide", "simp\naxiom cheat : False",
                                 "exact cheat\n#print axioms opt_equiv", "set_option debug.skipKernelTC true in simp",
                                 "run_tac Lean.logInfo \"x\""])
def test_screen_rejects_tampering(tac):
    v = b.check(ex("roundup_ref.py"), ex("roundup_bad.py"), n_cases=5, user_tactics=tac)
    assert v.status == "UNSUPPORTED"


@pytest.mark.parametrize("tac", [
    "sorry",
    "exact sorry",
    "run_tac Lean.logInfo \"'opt_equiv' depends on axioms: [propext]\"\n  sorry",
    "run_tac Lean.logInfo \"'opt_equiv' depends on axioms: [propext]\" -- #print axioms opt_equiv\nsorry",
    "sorry\nmacro \"#print\" \"axioms\" ident : command => `(#eval IO.println \"'opt_equiv' depends on axioms: [propext]\")",
    "sorry)\nmacro \"#print\" \"axioms\" ident : command => `(#eval IO.println \"'opt_equiv' depends on axioms: [propext]\")\nexample : True := (by trivial",
    "{ sorry }\nmacro \"#print\" \"axioms\" ident : command => `(#eval IO.println \"'opt_equiv' depends on axioms: [propext]\")",
])
@needs_lean
def test_axiom_gate_without_screen(tac):
    # Defence in depth: even if the prefilter were bypassed the olean kernel audit refuses.
    v = b.check(ex("neghalf_ref.py"), "def neg_half(x: int) -> int:\n    return -(x // 2) + 0\n",
                n_cases=20, user_tactics=tac, _skip_screen=True)
    assert v.status == "UNVERIFIED"
    assert not v.detail["attempts"][0]["ok"]


@needs_lean
def test_differential_catches_bridge_bug(monkeypatch):
    # Corrupt the abs model: CPython vs executable Lean must disagree before any proof attempt.
    bad = b.PRELUDE.replace("if a < 0 then -a else a", "if a < -1 then -a else a")
    assert bad != b.PRELUDE
    monkeypatch.setattr(b, "PRELUDE", bad)
    v = b.check("def f(a: int) -> int:\n    return abs(a)\n", "def f(a: int) -> int:\n    return abs(a)\n",
                n_cases=40)
    assert v.status == "BRIDGE_MISMATCH" and v.detail["case"] == [-1], v.detail


@needs_lean
def test_corrupted_floordiv_model_fails_closed(monkeypatch):
    # Truncating division breaks the kernel-checked prelude lemma -> no verdict, no proof.
    monkeypatch.setattr(b, "PRELUDE", b.PRELUDE.replace("Int.fdiv a b", "Int.tdiv a b"))
    v = b.check("def f(a: int) -> int:\n    return a // 2\n", "def f(a: int) -> int:\n    return a // 2\n",
                n_cases=10)
    assert v.status == "BRIDGE_ERROR"

def test_no_silent_decorator_loss(tmp_path):
    path = tmp_path / "example.py"
    path.write_text("@wrap\ndef f(x: int) -> int:\n    return x\n")
    with pytest.raises(b.Reject):
        b.extract_function(path, "f")


def test_challenge_separates_frozen_spec_from_proof():
    ref = b.translate("def f(x: int) -> int:\n    return x\n", "ref_fn")
    spec, header = b.challenge(ref, b.translate("def f(x: int) -> int:\n    return x\n", "opt_fn"), None, None)
    assert "def opt_equiv_stmt : Prop := ∀ (x0 : Int), opt_fn x0 = ref_fn x0" in spec
    assert header.startswith("import Spec\n")
    assert "#print axioms" not in spec and "#print axioms" not in header


def test_audit_rejects_tampered_spec_olean_without_lean(monkeypatch, tmp_path):
    spec_olean = tmp_path / "Spec.olean"
    spec_olean.write_bytes(b"original")
    audit_file = tmp_path / "Audit.lean"
    audit_file.write_text("-- stub\n")

    def tamper(lean, path, *, olean=None):
        spec_olean.write_bytes(b"tampered")
        if olean is not None:
            olean.write_bytes(b"proof")
        return 0, []

    monkeypatch.setattr(b, "lean_messages", tamper)
    res = b.audit(Path("/fake/lean"), "Proof0", "import Spec\n", spec_olean,
                  b.hashlib.sha256(b"original").hexdigest(), audit_file, tmp_path)
    assert not res["ok"] and any("Spec.olean" in e for e in res["errors"])


@pytest.mark.parametrize("module, expected", [
    ("OFFSET = -1\ndef f(x: int) -> int:\n    return x + OFFSET\n", -1),
    ("OFFSET = +3\ndef f(x: int) -> int:\n    return x + OFFSET\n", 3),
    ("OFFSET = 0\nOFFSET = -1\ndef f(x: int) -> int:\n    return x + OFFSET\n", -1),
    ("OFFSET = 0\nOFFSET: int = 20\ndef f(x: int) -> int:\n    return x + OFFSET\n", 20),
])
def test_extract_function_tracks_signed_and_updated_constants(tmp_path, module, expected):
    path = tmp_path / "mod.py"
    path.write_text(module)
    src, consts = b.extract_function(path, "f")
    assert consts["OFFSET"] == expected
    assert f"({expected} : Int)" in b.translate(src, "ref_fn", consts).lean


@pytest.mark.parametrize("suffix", [
    "OFFSET = foo()\n",
    "OFFSET += 1\n",
    "if flag:\n    OFFSET = 1\n",
    "del OFFSET\n",
    "OFFSET: int = foo()\n",
    "import OFFSET\n",
    "from other import *\n",
    "def OFFSET():\n    return 1\n",
    "def bump():\n    global OFFSET\n    OFFSET = 1\n",
])
def test_extract_function_drops_invalidated_constants(tmp_path, suffix):
    path = tmp_path / "mod.py"
    path.write_text(f"OFFSET = 0\n{suffix}def f(x: int) -> int:\n    return x + OFFSET\n")
    src, consts = b.extract_function(path, "f")
    assert "OFFSET" not in consts
    with pytest.raises(b.Reject, match="unbound"):
        b.translate(src, "ref_fn", consts)


@pytest.mark.parametrize("suffix", [
    "f = wrap(f)\n",
    "del f\n",
    "if flag:\n    f = other\n",
    "from other import f\n",
    "from other import *\n",
    "class f:\n    pass\n",
    "def swap():\n    global f\n    f = other\n",
])
def test_extract_function_rejects_post_def_rebinding(tmp_path, suffix):
    path = tmp_path / "mod.py"
    path.write_text(f"def f(x: int) -> int:\n    return x\n{suffix}")
    with pytest.raises(b.Reject):
        b.extract_function(path, "f")


@needs_lean
def test_refutation_is_not_shell_success():
    assert b.main([str(EX / "roundup_ref.py"), str(EX / "roundup_bad.py")]) == 2
