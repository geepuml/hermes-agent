"""Native session import planning, policy, and transactional verification."""

import os
import sqlite3
import stat

import pytest

from hermes_state import SessionDB
from hermes_state_common import FTS_CJK_STALE_KEY, LEGACY_FTS_TRIGRAM_SQL


@pytest.fixture
def db(tmp_path):
    value = SessionDB(db_path=tmp_path / "state.db")
    yield value
    value.close()


def record(sid, *, parent=None, content="searchable witness", **fields):
    return {
        "id": sid,
        "source": "cli",
        "parent_session_id": parent,
        "messages": [{"id": 9001, "role": "user", "content": content, "timestamp": 7.0}],
        **fields,
    }


def test_plan_is_bounded_content_free_and_execution_uses_strict_policies(db):
    db.create_session("existing", "cli")
    payload = [record("new", parent="existing", content="TOP SECRET")]

    plan = db.plan_session_import(payload, on_conflict="error", missing_parent="error")

    assert plan["ok"] is True
    assert plan["requested_ids"] == ["new"]
    assert plan["imported_ids"] == ["new"]
    assert plan["message_counts"] == {"new": 1}
    assert plan["parent_attachments"] == {"new": "existing"}
    assert plan["total_sessions"] == 1
    assert plan["total_messages"] == 1
    assert "TOP SECRET" not in repr(plan)
    result = db.import_sessions(payload, plan=plan)
    assert result["imported_ids"] == ["new"]


def test_backward_compatible_defaults_skip_conflicts_and_detach_missing_parent(db):
    db.create_session("existing", "cli")
    result = db.import_sessions([record("existing"), record("child", parent="absent")])
    assert result["ok"] is True
    assert result["skipped_ids"] == ["existing"]
    assert result["detached_ids"] == ["child"]
    assert db.get_session("child")["parent_session_id"] is None


def test_strict_conflict_and_missing_parent_fail_before_writes(db):
    db.create_session("existing", "cli")
    conflict = db.plan_session_import([record("existing"), record("other")], on_conflict="error")
    assert conflict["ok"] is False
    assert conflict["conflicting_ids"] == ["existing"]
    assert db.get_session("other") is None

    missing = db.plan_session_import([record("child", parent="absent")], missing_parent="error")
    assert missing["ok"] is False
    assert missing["errors"][0]["error"] == "missing parent session"
    assert db.get_session("child") is None


def test_parent_order_cycle_and_malformed_ids_are_validated(db):
    later_parent = db.plan_session_import(
        [record("child", parent="parent"), record("parent")], missing_parent="error"
    )
    assert later_parent["ok"] is True
    assert later_parent["parent_attachments"] == {"child": "parent"}

    cycle = db.plan_session_import(
        [record("a", parent="b"), record("b", parent="a")], missing_parent="error"
    )
    assert cycle["ok"] is False
    assert "cycle" in cycle["errors"][0]["error"]

    for bad in (123, "../escape", "slash/value", ""):
        plan = db.plan_session_import([record(bad)])
        assert plan["ok"] is False


def test_duplicate_and_invalid_types_are_atomic(db):
    duplicate = db.import_sessions([record("same"), record("same")])
    assert duplicate["ok"] is False
    assert db.get_session("same") is None

    invalid = db.import_sessions([record("good"), record("bad", started_at="not-number")])
    assert invalid["ok"] is False
    assert db.get_session("good") is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("role", "unknown-role"),
        ("content", 42),
        ("tool_calls", {"not": "a list"}),
        ("observed", "false"),
        ("display_metadata", []),
        ("reasoning_details", 7),
        ("codex_reasoning_items", {}),
        ("codex_message_items", "not-json"),
    ],
)
def test_message_correctness_relevant_types_fail_closed(db, field, value):
    payload = record(f"bad-{field}")
    payload["messages"][0][field] = value
    plan = db.plan_session_import([payload])
    assert plan["ok"] is False
    assert field in plan["errors"][0]["error"]


def test_import_accepts_legacy_safe_unicode_and_space_session_ids(db):
    for sid in ("has space", "会话 1"):
        assert db.import_sessions([record(sid)], on_conflict="error")["ok"] is True
        assert db.export_session(sid)["id"] == sid
    for sid in ("C:payload", "z:legacy"):
        assert db.plan_session_import([record(sid)])["ok"] is False


def test_numeric_values_fail_preflight_before_backup(db, tmp_path):
    for field, value in (
        ("started_at", float("nan")),
        ("ended_at", float("inf")),
        ("started_at", 10**1000),
        ("ended_at", -(10**1000)),
        ("input_tokens", 2**63),
    ):
        plan = db.plan_session_import([record(f"bad-{field}", **{field: value})])
        assert plan["ok"] is False
    message = record("bad-message-number")
    message["messages"][0]["token_count"] = -(2**63) - 1
    assert db.plan_session_import([message])["ok"] is False
    huge_timestamp = record("bad-huge-timestamp")
    huge_timestamp["messages"][0]["timestamp"] = 10**1000
    assert db.plan_session_import([huge_timestamp])["ok"] is False
    assert not (tmp_path / "session-backups").exists()


def test_import_backup_uses_the_transaction_connection(db, monkeypatch, tmp_path):
    observed = []

    def capture(source, _backup_dir=None):
        observed.append((source is db._conn, source.in_transaction))
        return {
            "path": str(tmp_path / "captured.db"),
            "sha256": "0" * 64,
            "integrity_check": "ok",
            "foreign_key_check": [],
        }

    monkeypatch.setattr(db, "_create_verified_backup_from_connection", capture)
    result = db.import_sessions(
        [record("inode-bound-backup")],
        on_conflict="error",
        create_backup=True,
    )

    assert result["ok"] is True
    assert observed == [(True, False)]


def test_backup_has_no_public_name_until_copy_completes(db, monkeypatch, tmp_path):
    backup_dir = tmp_path / "backups"
    public_names_seen = []

    def interrupt_copy(_fd, _data):
        public_names_seen.extend(path.name for path in backup_dir.glob("state-*.db"))
        raise RuntimeError("simulated interrupted backup copy")

    monkeypatch.setattr(os, "write", interrupt_copy)
    with pytest.raises(RuntimeError, match="simulated interrupted"):
        db.create_verified_backup(backup_dir)

    assert public_names_seen == []
    assert list(backup_dir.iterdir()) == []


def test_backup_fsyncs_file_and_containing_directory(db, monkeypatch, tmp_path):
    synced_modes = []
    real_fsync = os.fsync

    def track_fsync(fd):
        synced_modes.append(os.fstat(fd).st_mode)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", track_fsync)
    db.create_verified_backup(tmp_path / "backups")

    assert any(stat.S_ISREG(mode) for mode in synced_modes)
    assert any(stat.S_ISDIR(mode) for mode in synced_modes)


def test_backup_streams_without_serializing_entire_database(db, tmp_path):
    class StreamingOnlySource:
        def backup(self, target, **kwargs):
            return db._conn.backup(target, **kwargs)

        def serialize(self):
            raise AssertionError("backup must not allocate the entire database image")

    result = db._create_verified_backup_from_connection(
        StreamingOnlySource(), tmp_path / "backups"
    )

    assert result["integrity_check"] == "ok"


def test_import_recreates_backup_if_foreign_writer_commits_before_lock(
    db, monkeypatch, tmp_path
):
    real_execute_write = db._execute_write
    injected = False

    def execute_with_one_foreign_commit(fn, patience_s=None, before_begin=None):
        def wrapped_before_begin(conn):
            nonlocal injected
            assert before_begin is not None
            before_begin(conn)
            if not injected:
                injected = True
                foreign = sqlite3.connect(db.db_path)
                try:
                    foreign.execute(
                        "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)",
                        ("backup-race-witness", "durable-before-import"),
                    )
                    foreign.commit()
                finally:
                    foreign.close()

        return real_execute_write(
            fn,
            patience_s=patience_s,
            before_begin=wrapped_before_begin,
        )

    monkeypatch.setattr(db, "_execute_write", execute_with_one_foreign_commit)
    backup_dir = tmp_path / "backups"
    result = db.import_sessions(
        [record("race-safe-import")],
        on_conflict="error",
        create_backup=True,
        backup_dir=backup_dir,
    )

    assert result["ok"] is True
    assert injected is True
    assert len(list(backup_dir.glob("state-*.db"))) == 1
    backup = sqlite3.connect(result["backup"]["path"])
    try:
        assert backup.execute(
            "SELECT value FROM state_meta WHERE key = ?",
            ("backup-race-witness",),
        ).fetchone()[0] == "durable-before-import"
    finally:
        backup.close()


def test_plan_separates_requested_and_imported_message_totals(db):
    db.import_sessions([record("existing", content="old")])
    payload = [record("existing", content="skip me"), record("new", content="keep me")]
    plan = db.plan_session_import(payload, on_conflict="skip")
    assert plan["requested_messages"] == 2
    assert plan["imported_messages"] == 1


def test_round_trip_regenerates_message_ids_resets_runtime_and_populates_fts(db):
    payload = record(
        "roundtrip",
        source="telegram",
        user_id="u",
        model="m",
        model_config={"temperature": 0},
        system_prompt="system prompt",
        started_at=1.0,
        ended_at=2.0,
        end_reason="done",
        title="title",
        cwd="/tmp/work",
        archived=1,
        last_activity_at=99.0,
        last_activity_description="working",
        handoff_state="live",
    )
    result = db.import_sessions([payload], on_conflict="error", missing_parent="error")
    assert result["ok"] is True
    exported = db.export_session("roundtrip")
    assert exported["source"] == "telegram"
    assert exported["system_prompt"] == "system prompt"
    assert exported["last_activity_at"] is None
    assert exported["handoff_state"] is None
    assert exported["messages"][0]["id"] != 9001
    assert exported["messages"][0]["content"] == "searchable witness"
    assert db.search_messages("searchable")
    mid = exported["messages"][0]["id"]
    assert db._conn.execute("SELECT 1 FROM messages_fts WHERE rowid = ?", (mid,)).fetchone()
    assert db._conn.execute("SELECT 1 FROM messages_fts_trigram WHERE rowid = ?", (mid,)).fetchone()
    assert db._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert db._conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_postcondition_failure_rolls_back(db, monkeypatch):
    original = db._verify_session_import_postconditions

    def fail(conn, plan):
        original(conn, plan)
        raise sqlite3.IntegrityError("forced postcondition failure")

    monkeypatch.setattr(db, "_verify_session_import_postconditions", fail)
    with pytest.raises(sqlite3.IntegrityError, match="forced postcondition"):
        db.import_sessions([record("rollback")], on_conflict="error", missing_parent="error")
    assert db.get_session("rollback") is None


def test_semantic_verification_is_transactional_and_rolls_back_changed_storage(db, monkeypatch):
    original = db._insert_message_rows

    def alter(conn, sid, messages):
        changed = [dict(message, content="different") for message in messages]
        return original(conn, sid, changed)

    monkeypatch.setattr(db, "_insert_message_rows", alter)
    with pytest.raises(sqlite3.IntegrityError, match="semantic"):
        db.import_sessions([record("semantic-rollback", content="expected")], on_conflict="error")
    assert db.get_session("semantic-rollback") is None


def test_semantic_verification_normalizes_empty_and_serialized_portable_fields(db):
    payload = record("semantic-normalized")
    payload["model_config"] = {"temperature": 0}
    payload["messages"] = [{
        "role": "assistant",
        "content": "ok",
        "tool_calls": [],
        "display_metadata": {},
        "reasoning_details": "[]",
        "codex_reasoning_items": [],
        "codex_message_items": [],
        "observed": 0,
    }]
    assert db.import_sessions([payload], on_conflict="error")["ok"] is True


def test_fts_postconditions_honor_tool_exclusion_and_optional_trigram(db):
    payload = record("tools")
    payload["messages"] = [
        {"role": "assistant", "content": "calling", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
        {"role": "tool", "content": "tool result", "tool_call_id": "c1", "tool_name": "x"},
    ]
    assert db.import_sessions([payload], on_conflict="error")["ok"] is True
    rows = db._conn.execute("SELECT id, role FROM messages WHERE session_id = ? ORDER BY id", ("tools",)).fetchall()
    tool_id = next(row[0] for row in rows if row[1] == "tool")
    assert db._conn.execute("SELECT 1 FROM messages_fts WHERE rowid = ?", (tool_id,)).fetchone()
    assert not db._conn.execute("SELECT 1 FROM messages_fts_trigram_docsize WHERE id = ?", (tool_id,)).fetchone()

    db._trigram_available = False
    assert db.import_sessions([record("without-trigram")], on_conflict="error")["ok"] is True


@pytest.mark.parametrize("content", ["界", "中文见证", ""])
def test_fts_postconditions_cover_non_ascii_one_character_and_zero_text(db, content):
    assert db.import_sessions([record(f"fts-{len(content)}-{ord(content[0]) if content else 0}", content=content)], on_conflict="error")["ok"] is True


def test_legacy_inline_trigram_indexes_tool_rows(db):
    db._conn.executescript(
        "DROP TRIGGER IF EXISTS messages_fts_trigram_insert;"
        "DROP TRIGGER IF EXISTS messages_fts_trigram_delete;"
        "DROP TRIGGER IF EXISTS messages_fts_trigram_update;"
        "DROP TABLE IF EXISTS messages_fts_trigram;"
        "DROP VIEW IF EXISTS messages_fts_trigram_src;"
        + LEGACY_FTS_TRIGRAM_SQL
    )
    db._trigram_available = True
    payload = record("legacy-tools")
    payload["messages"] = [
        {"role": "assistant", "content": "calling legacy tool"},
        {"role": "tool", "content": "legacy tool result", "tool_call_id": "c1"},
    ]
    assert db.import_sessions([payload], on_conflict="error")["ok"] is True
    tool_id = db._conn.execute(
        "SELECT id FROM messages WHERE session_id = ? AND role = 'tool'", ("legacy-tools",)
    ).fetchone()[0]
    assert db._conn.execute(
        "SELECT 1 FROM messages_fts_trigram_docsize WHERE id = ?", (tool_id,)
    ).fetchone()


def test_cjk_index_postconditions_when_capability_is_available(db):
    if not getattr(db, "_fts_cjk_available", False):
        pytest.skip("cjk_unicode61 tokenizer is unavailable")
    payload = record("cjk-capability", content="中文见证")
    payload["messages"].append(
        {"role": "tool", "content": "工具结果", "tool_call_id": "cjk-call"}
    )
    assert db.import_sessions([payload], on_conflict="error")["ok"] is True
    rows = db._conn.execute(
        "SELECT id, role FROM messages WHERE session_id = ? ORDER BY id", ("cjk-capability",)
    ).fetchall()
    user_id = next(row[0] for row in rows if row[1] == "user")
    tool_id = next(row[0] for row in rows if row[1] == "tool")
    assert db._conn.execute(
        "SELECT 1 FROM messages_fts_cjk_docsize WHERE id = ?", (user_id,)
    ).fetchone()
    assert not db._conn.execute(
        "SELECT 1 FROM messages_fts_cjk_docsize WHERE id = ?", (tool_id,)
    ).fetchone()
    db._conn.execute(
        "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '1')", (FTS_CJK_STALE_KEY,)
    )
    assert db.import_sessions([record("cjk-stale", content="中文")], on_conflict="error")["ok"] is True
