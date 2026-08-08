from contextlib import nullcontext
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


def test_agent_persistence_requires_explicit_sqlite_success():
    agent = AIAgent.__new__(AIAgent)
    agent._session_persist_lock = None
    agent._session_messages = None
    agent._session_db = None
    agent._drop_trailing_empty_response_scaffolding = lambda _messages: None
    agent._save_session_log = lambda _messages: None
    agent._flush_messages_to_session_db = lambda _messages, _history: None

    assert agent._persist_session(
        [{"role": "user", "content": "not proven durable"}], []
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


def test_cli_close_requires_explicit_agent_persistence_success():
    agent = type(
        "Agent",
        (),
        {
            "session_id": "close-unknown",
            "_session_messages": [{"role": "user", "content": "not proven durable"}],
            "_pending_cli_user_message": None,
            "_cached_system_prompt": "system",
            "_session_persist_lock": None,
            "_ensure_db_session": lambda self: None,
            "_persist_session": lambda self, _messages, _history: None,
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

        assert cli_mod._finalize_owned_cli_session_row(cli) is False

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


def test_interactive_teardown_keeps_row_open_on_real_batch_failure(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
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

        clean_config = {
            "model": {
                "default": "openai/gpt-test",
                "base_url": "https://example.invalid/v1",
                "provider": "auto",
            },
            "display": {"compact": False, "tool_progress": "all"},
            "agent": {},
            "terminal": {"env_type": "local"},
        }
        monkeypatch.setattr(cli_mod, "get_tool_definitions", lambda **_kwargs: [])
        monkeypatch.setattr(cli_mod, "CLI_CONFIG", clean_config)
        cli = cli_mod.HermesCLI()
        cli.agent = agent
        cli.session_id = session_id
        cli._session_db = db
        cli.conversation_history = []
        cli._resumed = False
        cli._agent_running = False
        cli._delete_session_on_exit = True
        cli._pending_relaunch = ["update"]

        released = []
        monkeypatch.setattr(cli, "_claim_active_session", lambda _surface: True)
        monkeypatch.setattr(cli, "_release_active_session", lambda: released.append(session_id))
        monkeypatch.setattr(cli, "show_banner", lambda: None)
        monkeypatch.setattr(cli, "_show_security_advisories", lambda: None)
        monkeypatch.setattr(cli, "_console_print", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(cli, "_print_exit_summary", lambda *args, **kwargs: None)
        monkeypatch.setattr(cli, "_pet_start_anim", lambda: None)
        monkeypatch.setattr(cli, "_pet_stop_anim", lambda: None)
        cleanup_calls = []
        monkeypatch.setattr(
            cli_mod, "_run_cleanup", lambda **kwargs: cleanup_calls.append(kwargs)
        )
        relaunched = []
        monkeypatch.setattr(
            "hermes_cli.relaunch.relaunch",
            lambda *args, **kwargs: relaunched.append((args, kwargs)),
        )
        monkeypatch.setattr(cli_mod, "_mark_tui_input_modes_active", lambda: None)
        monkeypatch.setattr(cli_mod, "_apply_bracketed_paste_timeout_patch", lambda: None)
        # Keep the interactive harness process-local: the macOS stdin probe can
        # replace the global asyncio policy, and run() otherwise installs a
        # process-global prompt_toolkit renderer patch.
        monkeypatch.setattr(cli_mod.sys, "platform", "linux")
        import prompt_toolkit.renderer as pt_renderer

        monkeypatch.setattr(pt_renderer, "_hermes_osd_patched", True, raising=False)
        from hermes_cli.plugins import get_plugin_manager

        plugin_manager = get_plugin_manager()
        monkeypatch.setattr(plugin_manager, "_cli_ref", plugin_manager._cli_ref)
        monkeypatch.setattr(cli_mod, "patch_stdout", nullcontext)
        app = SimpleNamespace(
            run=lambda: None,
            invalidate=lambda: None,
            _on_resize=lambda: None,
        )
        monkeypatch.setattr(cli_mod, "Application", lambda **_kwargs: app)

        cli.run()

        row = db.get_session(session_id)
        assert row is not None
        assert row["ended_at"] is None
        assert row["end_reason"] is None
        assert db.get_messages(session_id) == []
        assert released == [session_id]
        assert relaunched == []
        assert cleanup_calls == [{"notify_session_finalize": False}]
        assert "left open" in capsys.readouterr().err
    finally:
        db.close()
