"""CLI and filesystem safety tests for ``hermes sessions import``."""

import json
import os
import sqlite3
from pathlib import Path

import pytest

import hermes_cli.session_import as session_import

from hermes_cli.session_import import (
    SessionImportInputError,
    load_session_jsonl,
    write_import_report,
)
from hermes_state import SessionDB


def _write(path: Path, *records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _record(sid, parent=None, content="private message"):
    return {
        "id": sid,
        "source": "cli",
        "parent_session_id": parent,
        "messages": [{"role": "user", "content": content}],
        "physical_evidence": "ignored",
    }


def test_loader_expands_direct_jsonl_children_in_lexical_order(tmp_path):
    _write(tmp_path / "b.jsonl", _record("b"))
    _write(tmp_path / "a.jsonl", _record("a"))
    (tmp_path / "ignored.txt").write_text("x")
    records, sources = load_session_jsonl([tmp_path])
    assert [r["id"] for r in records] == ["a", "b"]
    assert [Path(s["path"]).name for s in sources] == ["a.jsonl", "b.jsonl"]
    assert sources[0]["ignored_fields"] == ["physical_evidence"]
    assert "private message" not in repr(sources)


def test_loader_rejects_symlinks_duplicates_non_regular_and_empty(tmp_path):
    source = tmp_path / "one.jsonl"
    _write(source, _record("one"))
    link = tmp_path / "link.jsonl"
    link.symlink_to(source)
    for inputs in ([link], [source, source], [tmp_path / "missing.jsonl"]):
        with pytest.raises(SessionImportInputError):
            load_session_jsonl(inputs)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SessionImportInputError, match="no session records"):
        load_session_jsonl([empty])


def test_loader_reports_utf8_json_and_top_level_errors_with_location(tmp_path):
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"id":\n', encoding="utf-8")
    with pytest.raises(SessionImportInputError, match=r"bad\.jsonl:1"):
        load_session_jsonl([bad_json])
    non_object = tmp_path / "array.jsonl"
    non_object.write_text("[]\n", encoding="utf-8")
    with pytest.raises(SessionImportInputError, match=r"array\.jsonl:1.*object"):
        load_session_jsonl([non_object])


def test_loader_rejects_direct_and_directory_child_hardlinks(tmp_path):
    original = tmp_path / "original.jsonl"
    _write(original, _record("one"))
    alias = tmp_path / "alias.jsonl"
    os.link(original, alias)
    with pytest.raises(SessionImportInputError, match="hard-linked"):
        load_session_jsonl([original])
    directory = tmp_path / "inputs"
    directory.mkdir()
    os.link(original, directory / "child.jsonl")
    with pytest.raises(SessionImportInputError, match="hard-linked"):
        load_session_jsonl([directory])


def test_loader_caps_bytes_actually_read_if_file_grows(tmp_path, monkeypatch):
    source = tmp_path / "grow.jsonl"
    _write(source, _record("one", content="x"))
    initial_size = source.stat().st_size
    monkeypatch.setattr(session_import, "MAX_TOTAL_INPUT_BYTES", initial_size + 8)
    real_open = session_import._open_no_follow
    grown = False

    def grow_before_open(path, *, directory=False):
        nonlocal grown
        if not grown and Path(path) == source:
            grown = True
            with source.open("ab") as handle:
                handle.write(b" " * 32)
        return real_open(path, directory=directory)

    monkeypatch.setattr(session_import, "_open_no_follow", grow_before_open)
    with pytest.raises(SessionImportInputError, match="size limit|changed"):
        load_session_jsonl([source])


def test_loader_rejects_symlinked_ancestor_component(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    source = real / "one.jsonl"
    _write(source, _record("one"))
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(SessionImportInputError, match="symlink"):
        load_session_jsonl([alias / "one.jsonl"])


def test_loader_rejects_inode_replacement_after_discovery(tmp_path, monkeypatch):
    source = tmp_path / "one.jsonl"
    _write(source, _record("original"))
    real_expand = session_import._expand_inputs

    def replace_after_expand(inputs):
        bound = real_expand(inputs)
        replacement = tmp_path / "replacement.jsonl"
        _write(replacement, _record("substituted"))
        replacement.replace(source)
        return bound

    monkeypatch.setattr(session_import, "_expand_inputs", replace_after_expand)
    with pytest.raises(SessionImportInputError, match="identity changed"):
        load_session_jsonl([source])


def test_loader_rejects_directory_replacement_after_discovery(tmp_path, monkeypatch):
    directory = tmp_path / "inputs"
    directory.mkdir()
    _write(directory / "one.jsonl", _record("original"))
    real_expand = session_import._expand_inputs

    def replace_after_expand(inputs):
        bound = real_expand(inputs)
        directory.rename(tmp_path / "original-inputs")
        directory.mkdir()
        _write(directory / "one.jsonl", _record("substituted"))
        return bound

    monkeypatch.setattr(session_import, "_expand_inputs", replace_after_expand)
    with pytest.raises(SessionImportInputError, match="directory identity changed"):
        load_session_jsonl([directory])


def test_loader_rejects_nonstandard_numeric_constants(tmp_path):
    source = tmp_path / "nan.jsonl"
    source.write_text('{"id":"bad","started_at":NaN,"messages":[]}\n', encoding="utf-8")
    with pytest.raises(SessionImportInputError, match="non-standard numeric"):
        load_session_jsonl([source])


def test_backup_is_verified_private_and_never_overwrites(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("original", "cli")
    report = db.create_verified_backup()
    backup = Path(report["path"])
    assert backup.exists()
    assert len(report["sha256"]) == 64
    assert report["integrity_check"] == "ok"
    assert report["foreign_key_check"] == []
    assert backup.parent.stat().st_mode & 0o077 == 0
    restored = SessionDB(db_path=backup)
    assert restored.get_session("original") is not None
    restored.close()
    db.close()


def test_backup_rejects_symlinked_directory_component_and_cleans_partial_file(tmp_path, monkeypatch):
    db = SessionDB(db_path=tmp_path / "state.db")
    real_directory = tmp_path / "real-backups"
    real_directory.mkdir()
    alias = tmp_path / "alias-backups"
    alias.symlink_to(real_directory, target_is_directory=True)
    with pytest.raises(OSError, match="directory|symlink"):
        db.create_verified_backup(alias)

    import hermes_state_portability
    original_connect = hermes_state_portability.sqlite3.connect

    def fail_destination(path, *args, **kwargs):
        if Path(path).name == "backup.db":
            raise OSError("injected connect failure")
        return original_connect(path, *args, **kwargs)

    monkeypatch.setattr(hermes_state_portability.sqlite3, "connect", fail_destination)
    with pytest.raises(OSError, match="injected"):
        db.create_verified_backup()
    backup_dir = tmp_path / "session-backups"
    assert list(backup_dir.glob("*.db")) == []
    db.close()


def test_backup_rejects_staging_inode_substitution(tmp_path, monkeypatch):
    import hermes_state_portability

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("original", "cli")
    decoy = tmp_path / "decoy.db"
    connection = sqlite3.connect(decoy)
    connection.execute("CREATE TABLE decoy(value TEXT)")
    connection.commit()
    connection.close()

    real_open = hermes_state_portability.os.open
    swapped = False

    def swap_before_publication(path, flags, *args, **kwargs):
        nonlocal swapped
        candidate = Path(path)
        if not swapped and candidate.name == "backup.db" and candidate.exists():
            swapped = True
            candidate.unlink()
            candidate.write_bytes(decoy.read_bytes())
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(hermes_state_portability.os, "open", swap_before_publication)
    with pytest.raises(OSError, match="identity changed"):
        db.create_verified_backup()
    assert list((tmp_path / "session-backups").glob("*.db")) == []
    db.close()


def test_report_is_atomic_content_free_and_refuses_overwrite(tmp_path):
    path = tmp_path / "report.json"
    report = {"imported_ids": ["safe"], "total_messages": 1}
    write_import_report(path, report)
    assert json.loads(path.read_text()) == report
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        write_import_report(path, report)


def test_cli_dry_run_then_success_with_backup_and_report(tmp_path, monkeypatch, capsys):
    from hermes_cli.sessions_cmd import cmd_sessions

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_state
    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", home / "state.db")
    source = tmp_path / "sessions.jsonl"
    _write(source, _record("parent"), _record("child", "parent"))

    class Args:
        sessions_action = "import"
        inputs = [source]
        dry_run = True
        on_conflict = "error"
        detach_missing_parents = False
        no_backup = False
        report = None
        yes = False

    assert cmd_sessions(Args()) == 0
    assert "Dry run" in capsys.readouterr().out
    assert not (home / "session-backups").exists()

    Args.dry_run = False
    Args.yes = True
    Args.report = tmp_path / "report.json"
    assert cmd_sessions(Args()) == 0
    output = capsys.readouterr().out
    assert "Imported 2 session" in output
    assert "private message" not in output
    report = json.loads(Args.report.read_text())
    assert report["imported_ids"] == ["parent", "child"]
    assert report["backup"]["sha256"]
    db = SessionDB(db_path=home / "state.db")
    assert db.get_session("child")["parent_session_id"] == "parent"
    db.close()


def test_sessions_import_help_exposes_safe_defaults(monkeypatch, capsys):
    from hermes_cli import main as cli_main

    monkeypatch.setattr("sys.argv", ["hermes", "sessions", "import", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli_main.main()
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "--on-conflict" in output
    assert "--detach-missing-parents" in output
    assert "unsafe" in output.lower()


def test_cli_confirmation_cancel_and_no_backup(tmp_path, monkeypatch):
    from hermes_cli import sessions_cmd
    import hermes_state

    db_path = tmp_path / "state.db"
    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", db_path)
    source = tmp_path / "one.jsonl"
    _write(source, _record("one"))

    class Args:
        sessions_action = "import"
        inputs = [source]
        dry_run = False
        on_conflict = "error"
        detach_missing_parents = False
        no_backup = True
        report = None
        yes = False

    monkeypatch.setattr(sessions_cmd, "_confirm_prompt", lambda prompt: False)
    assert sessions_cmd.cmd_sessions(Args()) == 1
    db = SessionDB(db_path=db_path)
    assert db.get_session("one") is None
    db.close()
