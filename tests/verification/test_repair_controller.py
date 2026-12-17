from evolution.verification.repair_controller import run


def test_protect_gains_charge_rejections_and_only_retry_from_current_checkpoint():
    failures = {"a": "xyz", "b": "xy", "c": "z", "d": ""}
    trials = iter(["b", "c", None, "d"])
    calls = []

    def propose(parent, evidence):
        calls.append((parent, evidence))
        return next(trials), 3

    def verify(source):
        return source, {k: k not in failures[source] for k in "xyz"}

    result = run("a", set("xyz"), verify, lambda s: "case-" + s, propose,
                 budget=12, reserve=3, attempts=5)
    assert calls == [("a", "case-a")] + [("b", "case-b")] * 3
    assert [r["decision"] for r in result["ledger"]] == [
        "advance", "regression", "invalid", "advance"]
    assert (result["source"], result["spent"], result["stop"]) == ("d", 12, "passed")


def test_never_pass_a_partial_or_mismatched_grade_or_dispatch_without_reserve():
    for grade, stop, spent in [(None, "unverified", 2),
                               (("b", {}), "unverified", 2),
                               (("a", {"x": True}), "unverified", 2),
                               (("b", {"x": 1}), "unverified", 2),
                               (("b", {"x": False}), "budget", 2)]:
        result = run("a", {"x"}, lambda s: grade if s == "b" else (s, {"x": False}),
                     lambda s: 1, lambda s, e: ("b", 2), budget=4, reserve=3, attempts=2)
        assert (result["source"], result["stop"], result["spent"]) == ("a", stop, spent)
