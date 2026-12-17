from evolution.verification.prose_contrast import contrasts


def test_initial_is_learned_and_not_a_fixed_time_prefix():
    pairs = contrasts("queue {STAMP} pending confirmation")
    assert ("queue {STAMP} P: confirmation", "queue {STAMP} Q: confirmation") in pairs
    assert ("queue {STAMP} pénding confirmation", "queue {STAMP} qénding confirmation") in pairs
    import string
    assert all((f"queue {{STAMP}} p{mark} confirmation", f"queue {{STAMP}} q{mark} confirmation")
               in pairs for mark in string.punctuation)
    assert all(a.replace("{STAMP} p", "{STAMP} q").replace("{STAMP} P", "{STAMP} Q") == b
               for a, b in pairs)


def test_abstain_on_non_prose_or_ambiguous_slots():
    for seed in ["{STAMP}", "{STAMP} T08:00", "{STAMP} a", "{STAMP} then {STAMP}",
                 "{STAMP} then\nnow", "{STAMP} 12:34", "{STAMP} :20"]:
        assert contrasts(seed) == ()
