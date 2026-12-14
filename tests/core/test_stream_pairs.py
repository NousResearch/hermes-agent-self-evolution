from evolution.core.external_importers import _pair_turns


def test_bounded_pairing_never_materializes_the_rest():
    def stream():
        yield "user", "Please summarize the quarterly notes."
        yield "assistant", None
        yield "assistant", "   "
        yield "assistant", "First useful response"
        raise AssertionError("read past requested pair")

    assert _pair_turns(stream(), "s", 1) == [{
        "source": "hermes", "session_id": "s", "task_input": "Please summarize the quarterly notes.",
        "assistant_response": "First useful response",
    }]


def test_pending_turn_does_not_cross_user_or_recover_filtered_reply():
    rows = [("user", "First unanswered question"), ("user", "short"), ("assistant", "unrelated"),
            ("user", "Do not keep this answer"), ("assistant", "sk-" + "x" * 48),
            ("assistant", "not a substitute"), ("user", "Last unanswered question")]
    pairs = _pair_turns(iter(rows), "s", 0)
    assert [(p["task_input"], p["assistant_response"]) for p in pairs] == [
        ("First unanswered question", ""), ("Last unanswered question", "")]
