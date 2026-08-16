"""Tests for the `hermes memory reset` CLI command.

Covers:
- Reset both stores (MEMORY.md + USER.md)
- Reset individual stores (--target memory / --target user)
- Skip confirmation with --yes
- Graceful handling when no memory files exist
- Profile-scoped reset (uses HERMES_HOME)
"""

from types import SimpleNamespace

import pytest


@pytest.fixture
def memory_env(tmp_path, monkeypatch):
    """Set up a fake HERMES_HOME with memory files."""
    hermes_home = tmp_path / ".hermes"
    memories = hermes_home / "memories"
    memories.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    # Create sample memory files
    (memories / "MEMORY.md").write_text(
        "§\nHermes repo is at ~/.hermes/hermes-agent\n§\nUser prefers dark themes",
        encoding="utf-8",
    )
    (memories / "USER.md").write_text(
        "§\nUser is Teknium\n§\nTimezone: US Pacific",
        encoding="utf-8",
    )
    return hermes_home, memories


def _run_memory_reset(target="all", yes=False, monkeypatch=None, confirm_input="no"):
    """Invoke the memory reset logic from cmd_memory in main.py.

    Simulates what happens when `hermes memory reset` is run.
    """
    from hermes_constants import get_hermes_home

    mem_dir = get_hermes_home() / "memories"
    files_to_reset = []
    if target in {"all", "memory"}:
        files_to_reset.append(("MEMORY.md", "agent notes"))
    if target in {"all", "user"}:
        files_to_reset.append(("USER.md", "user profile"))

    existing = [(f, desc) for f, desc in files_to_reset if (mem_dir / f).exists()]
    if not existing:
        return "nothing"

    if not yes:
        if confirm_input != "yes":
            return "cancelled"

    from tools.memory_tool import MemoryStore

    target_for_file = {"MEMORY.md": "memory", "USER.md": "user"}
    for f, _desc in existing:
        MemoryStore.clear_target(target_for_file[f])

    return "cleared"


class TestMemoryReset:
    """Tests for `hermes memory reset` subcommand."""

    def test_reset_all_with_yes_flag(self, memory_env):
        """--yes should clear both stores through the native seam."""
        hermes_home, memories = memory_env
        assert (memories / "MEMORY.md").exists()
        assert (memories / "USER.md").exists()

        result = _run_memory_reset(target="all", yes=True)
        assert result == "cleared"
        assert (memories / "MEMORY.md").read_text(encoding="utf-8") == ""
        assert (memories / "USER.md").read_text(encoding="utf-8") == ""


    def test_reset_no_files_exist(self, tmp_path, monkeypatch):
        """Should return 'nothing' when no memory files exist."""
        hermes_home = tmp_path / ".hermes"
        (hermes_home / "memories").mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        result = _run_memory_reset(target="all", yes=True)
        assert result == "nothing"


    def test_reset_partial_files(self, memory_env):
        """Reset should work when only one memory file exists."""
        hermes_home, memories = memory_env
        (memories / "USER.md").unlink()

        result = _run_memory_reset(target="all", yes=True)
        assert result == "cleared"
        assert (memories / "MEMORY.md").read_text(encoding="utf-8") == ""

    def test_real_cli_reset_traverses_memory_persistence_seam(
        self, memory_env, capsys
    ):
        from hermes_cli.main import cmd_memory
        from tools.memory_tool import _capture_memory_persistence

        _hermes_home, memories = memory_env
        before = {
            path.name: path.read_text(encoding="utf-8")
            for path in memories.glob("*.md")
        }

        with _capture_memory_persistence() as events:
            cmd_memory(SimpleNamespace(memory_command="reset", target="all", yes=True))

        assert [event.target for event in events] == ["memory", "user"]
        assert [event.entry_count for event in events] == [0, 0]
        assert all((memories / name).read_text(encoding="utf-8") == "" for name in before)
        assert all(before[name] for name in before)
        assert "reset complete" in capsys.readouterr().out.lower()

    def test_real_cli_reset_fails_closed_on_symlink(
        self, memory_env, tmp_path, capsys
    ):
        from hermes_cli.main import cmd_memory
        from tools.memory_tool import _capture_memory_persistence

        _hermes_home, memories = memory_env
        memory = memories / "MEMORY.md"
        memory.unlink()
        outside = tmp_path / "outside.md"
        memory.symlink_to(outside)

        with _capture_memory_persistence() as events:
            cmd_memory(SimpleNamespace(memory_command="reset", target="memory", yes=True))

        output = capsys.readouterr().out.lower()
        assert events == []
        assert memory.is_symlink()
        assert not outside.exists()
        assert not (memories / "MEMORY.md.lock").exists()
        assert "reset incomplete" in output
        assert "symlinked memory file" in output

    def test_real_cli_reset_all_preflights_before_first_clear(
        self, memory_env, tmp_path, capsys
    ):
        from hermes_cli.main import cmd_memory
        from tools.memory_tool import _capture_memory_persistence

        _hermes_home, memories = memory_env
        memory = memories / "MEMORY.md"
        memory_before = memory.read_text(encoding="utf-8")
        user = memories / "USER.md"
        user.unlink()
        outside = tmp_path / "outside-user.md"
        user.symlink_to(outside)

        with _capture_memory_persistence() as events:
            cmd_memory(SimpleNamespace(memory_command="reset", target="all", yes=True))

        output = capsys.readouterr().out.lower()
        assert events == []
        assert memory.read_text(encoding="utf-8") == memory_before
        assert user.is_symlink()
        assert not outside.exists()
        assert not (memories / "MEMORY.md.lock").exists()
        assert not (memories / "USER.md.lock").exists()
        assert "reset incomplete" in output

    def test_real_cli_reset_reports_persistence_runtime_failure(
        self, memory_env, monkeypatch, capsys
    ):
        from hermes_cli.main import cmd_memory
        from tools.memory_tool import MemoryStore

        monkeypatch.setattr(
            MemoryStore,
            "clear_targets",
            staticmethod(
                lambda _targets: (_ for _ in ()).throw(RuntimeError("write failed"))
            ),
        )

        cmd_memory(SimpleNamespace(memory_command="reset", target="memory", yes=True))

        output = capsys.readouterr().out.lower()
        assert "write failed" in output
        assert "reset incomplete" in output

