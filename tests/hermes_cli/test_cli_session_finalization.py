from types import SimpleNamespace

import cli as cli_mod
from hermes_state import SessionDB
from run_agent import AIAgent


def test_agent_persistence_reports_sqlite_flush_failure():
    agent = AIAgent.__new__(AIAgent)
    agent._session_persist_lock = None
    agent._session_messages = None
    agent._session_db = None
    agent._drop_trailing_empty_response_scaffolding = lambda _messages: None
    agent._save_session_log = lambda _messages: None
    agent._flush_messages_to_session_db = lambda _messages, _history: False

    assert agent._persist_session(
        [{"role": "user", "content": "not durable"}], []
    ) is False


def test_cli_close_reports_agent_persistence_failure():
    agent = type(
        "Agent",
        (),
        {
            "session_id": "close-failure",
            "_session_messages": [{"role": "user", "content": "not durable"}],
            "_pending_cli_user_message": None,
            "_cached_system_prompt": "system",
            "_session_persist_lock": None,
            "_ensure_db_session": lambda self: None,
            "_persist_session": lambda self, _messages, _history: False,
        },
    )()
    cli = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    cli.agent = agent
    cli.session_id = agent.session_id
    cli.conversation_history = []

    assert cli._persist_active_session_before_close() is False


def test_failed_final_persistence_leaves_session_row_open(tmp_path, capsys):
    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        session_id = "persist-failed"
        db.create_session(session_id=session_id, source="cli")
        discarded = []
        cli = SimpleNamespace(
            _session_db=db,
            session_id=session_id,
            agent=SimpleNamespace(session_id=session_id, platform="cli"),
            _persist_active_session_before_close=lambda: False,
            _discard_session_if_empty=lambda value: discarded.append(value),
        )

        cli_mod._finalize_owned_cli_session_row(cli)

        row = db.get_session(session_id)
        assert row["ended_at"] is None
        assert row["end_reason"] is None
        assert discarded == []
        assert "left open" in capsys.readouterr().err
    finally:
        db.close()


def test_single_query_finalizes_row_before_releasing_lease(tmp_path, monkeypatch):
    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        session_id = "single-query"
        db.create_session(session_id=session_id, source="cli")
        events = []

        def persist():
            events.append("persist")
            db.append_message(session_id, role="user", content="durable")
            return True

        cli = SimpleNamespace(
            _session_db=db,
            session_id=session_id,
            agent=SimpleNamespace(session_id=session_id, platform="cli"),
            _persist_active_session_before_close=persist,
            _discard_session_if_empty=lambda _value: events.append("discard"),
            _release_active_session=lambda: events.append("release"),
        )
        monkeypatch.setattr(cli_mod, "_notify_single_query_session_finalize", lambda _cli: None)
        monkeypatch.setattr(cli_mod, "_run_cleanup", lambda **_kwargs: None)

        cli_mod._finalize_single_query(cli)

        row = db.get_session(session_id)
        assert row["end_reason"] == "cli_close"
        assert [message["content"] for message in db.get_messages(session_id)] == ["durable"]
        assert events == ["persist", "discard", "release"]
    finally:
        db.close()


def test_real_batch_failure_keeps_row_open(tmp_path, monkeypatch, capsys):
    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        session_id = "interactive-failure"
        db.create_session(session_id=session_id, source="cli")

        def fail_batch(**_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(db, "append_messages_batch", fail_batch)
        agent = AIAgent.__new__(AIAgent)
        agent.session_id = session_id
        agent.platform = "cli"
        agent._session_db = db
        agent._session_db_created = True
        agent._session_messages = [{"role": "user", "content": "not durable"}]
        agent._pending_cli_user_message = None
        agent._cached_system_prompt = "system"
        agent._session_persist_lock = None
        agent._persist_disabled = False
        agent._persist_user_message_idx = None
        agent._persist_user_message_override = None
        agent._persist_user_message_timestamp = None
        agent._flushed_db_message_session_id = session_id
        agent._flushed_db_message_ids = set()
        agent._last_flushed_db_idx = 0
        agent._db_flush_scan_prefix = None
        agent._active_compression_lock_holder = None
        agent._save_session_log = lambda _messages: None

        cli = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
        cli.agent = agent
        cli.session_id = session_id
        cli._session_db = db
        cli.conversation_history = []
        cli._delete_session_on_exit = False
        cli._discard_session_if_empty = lambda session_id: False

        assert cli_mod._finalize_owned_cli_session_row(cli) is False

        row = db.get_session(session_id)
        assert row["ended_at"] is None
        assert row["end_reason"] is None
        assert db.get_messages(session_id) == []
        assert "left open" in capsys.readouterr().err
    finally:
        db.close()
