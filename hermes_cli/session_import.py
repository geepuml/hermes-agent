"""Fail-closed JSONL loading and reports for native session import."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Iterable


MAX_TOTAL_INPUT_BYTES = 25 * 1024 * 1024

SESSION_FIELDS = {
    "id", "source", "user_id", "model", "model_config", "system_prompt",
    "parent_session_id", "started_at", "ended_at", "end_reason", "input_tokens",
    "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "cwd", "git_branch", "git_repo_root", "billing_provider", "billing_base_url",
    "billing_mode", "estimated_cost_usd", "actual_cost_usd", "cost_status",
    "cost_source", "pricing_version", "title", "api_call_count", "archived", "messages",
}
MESSAGE_FIELDS = {
    "role", "content", "tool_call_id", "tool_calls", "tool_name",
    "effect_disposition", "timestamp", "token_count", "finish_reason", "reasoning",
    "reasoning_content", "reasoning_details", "codex_reasoning_items",
    "codex_message_items", "platform_message_id", "message_id", "observed",
    "api_content", "display_kind", "display_metadata",
}


class SessionImportInputError(ValueError):
    """An input cannot be safely treated as a portable session JSONL stream."""


def _assert_no_symlink_components(path: Path) -> None:
    absolute = path.expanduser().absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            raise SessionImportInputError(f"input does not exist: {path}") from None
        if stat.S_ISLNK(mode):
            raise SessionImportInputError(f"symlink inputs are not allowed: {path}")


def _regular_identity(path: Path) -> tuple[int, int]:
    _assert_no_symlink_components(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise SessionImportInputError(f"input is not a regular file: {path}")
    return info.st_dev, info.st_ino


def _open_no_follow(path: Path, *, directory: bool = False) -> int:
    """Open each component relative to a validated directory descriptor."""
    absolute = path.expanduser().absolute()
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    base_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | nofollow
    directory_flags = base_flags | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(absolute.anchor, directory_flags)
    try:
        parts = absolute.parts[1:]
        for index, part in enumerate(parts):
            flags = directory_flags if directory or index < len(parts) - 1 else base_flags
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except OSError as exc:
        os.close(fd)
        if exc.errno in {20, 40, 62}:  # ENOTDIR/ELOOP from no-follow component walks
            raise SessionImportInputError(f"symlink inputs are not allowed: {path}") from exc
        raise


def _expand_inputs(
    inputs: Iterable[os.PathLike[str] | str],
) -> list[tuple[Path, int, tuple[int, int], Path | None, tuple[int, int] | None]]:
    """Open and retain every selected file so discovery and parsing share one inode."""
    requested = [Path(value).expanduser().absolute() for value in inputs]
    if not requested:
        raise SessionImportInputError("at least one input path is required")
    bound: list[tuple[Path, int, tuple[int, int], Path | None, tuple[int, int] | None]] = []
    seen: set[tuple[int, int]] = set()

    def bind_file(path: Path, fd: int, parent_path=None, parent_identity=None) -> None:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SessionImportInputError(f"input is not a regular file: {path}")
        if info.st_nlink != 1:
            raise SessionImportInputError(f"hard-linked input files are not allowed: {path}")
        identity = (info.st_dev, info.st_ino)
        if identity in seen:
            raise SessionImportInputError(f"duplicate input file: {path}")
        seen.add(identity)
        bound.append((path, fd, identity, parent_path, parent_identity))

    try:
        for path in requested:
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                raise SessionImportInputError(f"input does not exist: {path}") from None
            if stat.S_ISDIR(mode):
                directory_fd = _open_no_follow(path, directory=True)
                try:
                    directory_stat = os.fstat(directory_fd)
                    directory_identity = (directory_stat.st_dev, directory_stat.st_ino)
                    names = sorted(name for name in os.listdir(directory_fd) if name.endswith(".jsonl"))
                    if not names:
                        raise SessionImportInputError(f"directory contains no .jsonl files: {path}")
                    for name in names:
                        child_fd = os.open(
                            name,
                            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
                            dir_fd=directory_fd,
                        )
                        try:
                            bind_file(path / name, child_fd, path, directory_identity)
                        except BaseException:
                            os.close(child_fd)
                            raise
                finally:
                    os.close(directory_fd)
            elif stat.S_ISREG(mode) and path.name.endswith(".jsonl"):
                file_fd = _open_no_follow(path)
                try:
                    bind_file(path, file_fd)
                except BaseException:
                    os.close(file_fd)
                    raise
            else:
                raise SessionImportInputError(f"input must be a .jsonl file or directory: {path}")
        return bound
    except BaseException:
        for _path, fd, _identity, _parent_path, _parent_identity in bound:
            os.close(fd)
        raise


def load_session_jsonl(inputs: Iterable[os.PathLike[str] | str]):
    """Read descriptor-bound, bounded inputs before any database mutation."""
    paths = _expand_inputs(inputs)
    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    total_read = 0
    seen: set[tuple[int, int]] = set()
    for path, fd, expected_identity, parent_path, parent_identity in paths:
        ignored: set[str] = set()
        count = 0
        payload = b""
        try:
            if parent_path is not None:
                current_parent_fd = _open_no_follow(parent_path, directory=True)
                try:
                    current_parent = os.fstat(current_parent_fd)
                    if (current_parent.st_dev, current_parent.st_ino) != parent_identity:
                        raise SessionImportInputError(
                            f"input directory identity changed before it was read: {parent_path}"
                        )
                finally:
                    os.close(current_parent_fd)
            try:
                current_path = path.lstat()
            except FileNotFoundError:
                raise SessionImportInputError(f"input identity changed before it was read: {path}") from None
            if (current_path.st_dev, current_path.st_ino) != expected_identity:
                raise SessionImportInputError(f"input identity changed before it was read: {path}")
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise SessionImportInputError(f"input is not a regular file: {path}")
            if before.st_nlink != 1:
                raise SessionImportInputError(f"hard-linked input files are not allowed: {path}")
            identity = (before.st_dev, before.st_ino)
            if identity != expected_identity:
                raise SessionImportInputError(f"input identity changed before it was read: {path}")
            if identity in seen:
                raise SessionImportInputError(f"duplicate input file: {path}")
            seen.add(identity)
            remaining = MAX_TOTAL_INPUT_BYTES - total_read
            if before.st_size > remaining:
                raise SessionImportInputError("input exceeds the total size limit")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                payload = handle.read(remaining + 1)
            if len(payload) > remaining:
                raise SessionImportInputError("input exceeds the total size limit")
            total_read += len(payload)
            after = os.fstat(fd)
            before_bound = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            after_bound = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            if before_bound != after_bound or len(payload) != after.st_size:
                raise SessionImportInputError(f"input changed while it was read: {path}")
            try:
                text = payload.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise SessionImportInputError(f"{path.name}: input is not valid UTF-8") from exc
            for line_number, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(
                        line,
                        parse_constant=lambda value: (_ for _ in ()).throw(
                            ValueError(f"non-standard numeric constant {value}")
                        ),
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    detail = exc.msg if isinstance(exc, json.JSONDecodeError) else str(exc)
                    raise SessionImportInputError(
                        f"{path.name}:{line_number}: malformed JSON: {detail}"
                    ) from None
                if not isinstance(record, dict):
                    raise SessionImportInputError(
                        f"{path.name}:{line_number}: record must be a JSON object"
                    )
                ignored.update(set(record) - SESSION_FIELDS)
                records.append(record)
                count += 1
        except BaseException:
            for _path, other_fd, _identity, _parent_path, _parent_identity in paths:
                if other_fd == fd:
                    continue
                try:
                    os.close(other_fd)
                except OSError:
                    pass
            raise
        finally:
            if fd >= 0:
                os.close(fd)
        sources.append(
            {
                "path": str(path),
                "bytes": len(payload),
                "records": count,
                "ignored_fields": sorted(ignored),
            }
        )
    if not records:
        raise SessionImportInputError("input contains no session records")
    return records, sources


def semantic_projection(record: dict[str, Any]) -> dict[str, Any]:
    """Project an export/import record onto documented durable semantics."""
    projected = {key: record.get(key) for key in SESSION_FIELDS - {"messages"} if key in record}
    projected["messages"] = []
    for message in record.get("messages") or []:
        projected["messages"].append(
            {key: message.get(key) for key in MESSAGE_FIELDS if key in message and key not in {"message_id"}}
        )
    return projected


def write_import_report(path: os.PathLike[str] | str, report: dict[str, Any]) -> Path:
    """Atomically create a private JSON report without overwrite."""
    destination = Path(path).expanduser().absolute()
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(fd, 0o600)
        payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        os.write(fd, payload)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        # Hard-link is an atomic create-if-absent operation; then remove temp.
        os.link(temporary, destination, follow_symlinks=False)
        temporary.unlink()
        return destination
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
