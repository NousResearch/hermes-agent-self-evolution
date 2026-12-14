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

def test_lineage_crosses_import_cap_and_handles_cycles(tmp_path, monkeypatch):
    import sqlite3
    from evolution.core.external_importers import HermesSessionImporter as importer
    from evolution.core.session_import import group_key, provenance_record

    db = tmp_path / "state.db"
    links = [("private-root", None), ("old", "private-root"), ("left", "old"),
             ("right", "private-root"), ("next", "left"), ("other", None),
             ("cycle-a", "cycle-b"), ("cycle-b", "cycle-a"), ("leaf", "cycle-a")]
    with sqlite3.connect(db) as conn:
        conn.execute("create table sessions(id text primary key, parent_session_id text)")
        conn.execute("create table messages(id integer primary key, session_id text, role text, content text)")
        conn.executemany("insert into sessions values(?,?)", links)
        conn.executemany("insert into messages(session_id,role,content) values(?, 'user', ?)",
                         [(sid, f'Please review example {i}') for i, (sid, _) in enumerate(links)])
    monkeypatch.setattr(importer, "MAX_SESSIONS", 7)
    rows = importer._extract_from_state_db(db)
    groups = {r["session_id"]: group_key(r) for r in rows}
    assert len(groups) == 7
    assert groups["left"] == groups["right"] == groups["next"] != groups["other"]
    assert groups["cycle-a"] == groups["cycle-b"] == groups["leaf"] != groups["left"]
    assert groups["left"] == group_key({"source": "hermes", "session_id": "private-root"})
    assert all("private-root" not in str(provenance_record(r, "test", 1)) for r in rows)


def test_sqlite_content_is_decoded_once_and_only_at_storage_boundary(tmp_path):
    import json
    import sqlite3
    from evolution.core.external_importers import HermesSessionImporter

    db = tmp_path / "state.db"
    tag = "\x00json:"
    literal = '[{"type":"text","text":"Keep the full JSON"}]'
    parts = [{"type": "text", "text": "Check the attached plot"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    rows = [("user", tag + json.dumps(parts)), ("assistant", tag + json.dumps([{"type": "output_text", "text": "OK"}])),
            ("user", literal), ("assistant", tag + json.dumps(tag + literal)),
            ("user", tag + "{malformed content"), ("assistant", "not paired"),
            ("user", tag + json.dumps(parts[1:]))]
    with sqlite3.connect(db) as conn:
        conn.execute("create table sessions(id text primary key)")
        conn.execute("insert into sessions values ('s')")
        conn.execute("create table messages(id integer primary key, session_id text, role text, content text)")
        conn.executemany("insert into messages(session_id,role,content) values('s',?,?)", rows)
    pairs = HermesSessionImporter._extract_from_state_db(db)
    assert [(p["task_input"], p["assistant_response"]) for p in pairs] == [
        ("Check the attached plot", "OK"), (literal, tag + literal)]
    assert _pair_turns([("user", tag + literal)], "s", 0)[0]["task_input"] == tag + literal
