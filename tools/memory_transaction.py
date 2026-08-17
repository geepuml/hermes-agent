"""Private native-memory ledger and transaction primitives.

The native ledger owns only exact store paths, serialized-byte SHA-256 values,
and a monotonically increasing revision. It intentionally contains no semantic
provenance or policy metadata. This module is production-unwired: adoption,
writer migration, and activation are separate reviewed gates.

This initial primitive is POSIX-only and fails closed on Windows before state
side effects because equivalent directory-metadata durability is not yet proven.
Static redirect checks are defense in depth, not containment of adversarial
same-user ancestor swaps. Activation remains blocked until callers are rooted
in retained, descriptor-relative authority or that race is separately resolved.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None

_LEDGER_SCHEMA = "hermes-native-memory-ledger/v1"
_JOURNAL_SCHEMA = "hermes-native-memory-transaction/v1"
_STORE_SCHEMA_PATHS = {
    "memory": PurePosixPath("memories/MEMORY.md"),
    "user": PurePosixPath("memories/USER.md"),
}
_STORE_PATHS = {
    target: Path(*schema_path.parts)
    for target, schema_path in _STORE_SCHEMA_PATHS.items()
}
_LEDGER_SCHEMA_PATH = PurePosixPath("governance/memory-ledger.json")
_STORE_ORDER = ("memory", "user")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_MAX_STORE_BYTES = 1_048_576
_MAX_LEDGER_BYTES = 65_536
_MAX_JOURNAL_BYTES = 16 * 1_048_576


class MemoryTransactionRejected(RuntimeError):
    """A fail-closed validation, CAS, or recovery rejection."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


class MemoryCommitUnknown(RuntimeError):
    """A durable PREPARED journal may require recovery."""


@dataclass(frozen=True, slots=True)
class _TransactionReceipt:
    revision: int
    changed_targets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _RecoveryReceipt:
    action: str
    repaired_targets: tuple[str, ...]


def _require_supported_platform() -> None:
    if os.name != "posix" or fcntl is None:
        raise MemoryTransactionRejected(
            "unsupported_platform",
            "native memory transactions require POSIX durability and flock",
        )


def _is_redirecting_path(path: Path) -> bool:
    """Return whether an existing path is a symlink or Windows reparse redirect."""
    try:
        if path.is_symlink():
            return True
        if os.name != "nt":
            return False
        is_junction = getattr(path, "is_junction", None)
        if is_junction is not None and is_junction():
            return True
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        return bool(attributes & reparse_flag)
    except FileNotFoundError:
        return False


class _MemoryTransactionFiles:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.memories_dir = self.root / "memories"
        self.governance_dir = self.root / "governance"
        self.state_dir = self.root / "state"
        self.ledger_path = self.governance_dir / "memory-ledger.json"
        self.lock_path = self.state_dir / "memory-transaction.lock"
        self.journal_path = self.state_dir / "memory-transaction.journal.json"

    def prepare(self) -> None:
        _require_supported_platform()
        lexical_root = os.path.abspath(os.fspath(self.root))
        resolved_root = os.path.realpath(lexical_root)
        if (
            not self.root.is_absolute()
            or not self.root.is_dir()
            or _is_redirecting_path(self.root)
            or os.path.normcase(lexical_root) != os.path.normcase(resolved_root)
        ):
            raise MemoryTransactionRejected(
                "unsafe_path", "Hermes root is unavailable or symlinked"
            )
        for path in (self.memories_dir, self.governance_dir):
            if not path.is_dir() or _is_redirecting_path(path):
                raise MemoryTransactionRejected(
                    "unsafe_path", f"managed directory is unavailable or symlinked: {path}"
                )
        if _is_redirecting_path(self.state_dir):
            raise MemoryTransactionRejected("unsafe_path", "state directory is symlinked")
        self.state_dir.mkdir(mode=0o700, exist_ok=True)
        if not self.state_dir.is_dir() or _is_redirecting_path(self.state_dir):
            raise MemoryTransactionRejected("unsafe_path", "state directory is unsafe")
        _fsync_directory(self.root)
        for path in (self.lock_path, self.journal_path, self.ledger_path):
            if _is_redirecting_path(path):
                raise MemoryTransactionRejected(
                    "unsafe_path", f"managed path is symlinked: {path}"
                )

    @contextmanager
    def lock(self) -> Iterator[None]:
        _require_supported_platform()
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self.lock_path, flags, 0o600)
        except OSError as exc:
            raise MemoryTransactionRejected("unsafe_path", "transaction lock is unsafe") from exc
        with os.fdopen(descriptor, "a+b") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            elif msvcrt is not None:  # pragma: no cover - Windows
                handle.seek(0)
                getattr(msvcrt, "locking")(
                    handle.fileno(), getattr(msvcrt, "LK_LOCK"), 1
                )
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                elif msvcrt is not None:  # pragma: no cover - Windows
                    handle.seek(0)
                    getattr(msvcrt, "locking")(
                        handle.fileno(), getattr(msvcrt, "LK_UNLCK"), 1
                    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _validate_expected_sha256(expected: Mapping[str, str]) -> dict[str, str]:
    if type(expected) is not dict or set(expected) != set(_STORE_ORDER):
        raise MemoryTransactionRejected(
            "invalid_request", "expected_sha256 must contain exactly memory and user"
        )
    result: dict[str, str] = {}
    for target in _STORE_ORDER:
        digest = expected[target]
        if type(digest) is not str or _DIGEST_RE.fullmatch(digest) is None:
            raise MemoryTransactionRejected("invalid_request", "invalid expected digest")
        result[target] = digest
    return result


def _read_regular_file(path: Path, limit: int) -> bytes:
    if (
        _is_redirecting_path(path.parent)
        or _is_redirecting_path(path)
        or not path.is_file()
    ):
        raise MemoryTransactionRejected(
            "unsafe_path", f"managed participant is not a regular file: {path}"
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    directory_fd: int | None = None
    try:
        if os.name == "nt":  # pragma: no cover - Windows
            descriptor = os.open(path, flags)
        else:
            directory_flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            directory_fd = os.open(path.parent, directory_flags)
            descriptor = os.open(path.name, flags, dir_fd=directory_fd)
    except OSError as exc:
        raise MemoryTransactionRejected("read_failed", str(path)) from exc
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
            raise MemoryTransactionRejected("read_failed", f"invalid file: {path}")
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining:
            chunk = os.read(descriptor, min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > limit:
            raise MemoryTransactionRejected("read_failed", f"file exceeds limit: {path}")
        after = os.fstat(descriptor)
        before_id = (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns)
        after_id = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if before_id != after_id:
            raise MemoryTransactionRejected("read_failed", f"file changed during read: {path}")
        return data
    finally:
        os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    _require_supported_platform()
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        if os.name == "nt":  # pragma: no cover - Windows
            return
        raise
    try:
        os.fsync(descriptor)
    except OSError as exc:
        if os.name != "nt" or exc.errno not in {errno.EBADF, errno.EINVAL}:
            raise
    finally:
        os.close(descriptor)


def _durable_write(path: Path, data: bytes) -> None:
    _require_supported_platform()
    if _is_redirecting_path(path.parent) or _is_redirecting_path(path):
        raise MemoryTransactionRejected("unsafe_path", f"refusing symlinked write: {path}")
    if os.name == "nt":  # pragma: no cover - Windows
        descriptor, temporary_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if _is_redirecting_path(path):
                raise MemoryTransactionRejected(
                    "unsafe_path", f"refusing symlinked write: {path}"
                )
            os.replace(temporary, path)
            _fsync_directory(path.parent)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
        return
    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    directory_fd = os.open(path.parent, directory_flags)
    temporary = f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}"
    try:
        file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        file_fd = os.open(temporary, file_flags, 0o600, dir_fd=directory_fd)
        with os.fdopen(file_fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if _is_redirecting_path(path):
            raise MemoryTransactionRejected("unsafe_path", f"refusing symlinked write: {path}")
        os.replace(
            temporary,
            path.name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        os.fsync(directory_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        os.close(directory_fd)


def _durable_create(path: Path, data: bytes) -> None:
    """Durably publish a new file without replacing an existing destination."""
    _require_supported_platform()
    if _is_redirecting_path(path.parent) or _is_redirecting_path(path):
        raise MemoryTransactionRejected("unsafe_path", f"refusing symlinked create: {path}")
    if os.name == "nt":  # pragma: no cover - Windows
        descriptor, temporary_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path, follow_symlinks=False)
            except FileExistsError as exc:
                raise MemoryTransactionRejected("ledger_exists") from exc
            temporary.unlink()
            _fsync_directory(path.parent)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
        return

    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    directory_fd = os.open(path.parent, directory_flags)
    temporary = f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}"
    try:
        file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        file_fd = os.open(temporary, file_flags, 0o600, dir_fd=directory_fd)
        with os.fdopen(file_fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(
                temporary,
                path.name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileExistsError as exc:
            raise MemoryTransactionRejected("ledger_exists") from exc
        os.unlink(temporary, dir_fd=directory_fd)
        os.fsync(directory_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        os.close(directory_fd)


def _durable_unlink(path: Path, *, missing_ok: bool = False) -> None:
    _require_supported_platform()
    if _is_redirecting_path(path.parent) or _is_redirecting_path(path):
        raise MemoryTransactionRejected("unsafe_path", f"refusing symlinked unlink: {path}")
    if os.name == "nt":  # pragma: no cover - Windows
        try:
            path.unlink()
        except FileNotFoundError:
            if not missing_ok:
                raise
            return
        _fsync_directory(path.parent)
        return
    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    directory_fd = os.open(path.parent, directory_flags)
    try:
        try:
            os.unlink(path.name, dir_fd=directory_fd)
        except FileNotFoundError:
            if not missing_ok:
                raise
            return
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _ledger_bytes(revision: int, digests: Mapping[str, str]) -> bytes:
    document = {
        "schema": _LEDGER_SCHEMA,
        "revision": revision,
        "stores": {
            target: {
                "path": _STORE_SCHEMA_PATHS[target].as_posix(),
                "sha256": digests[target],
            }
            for target in _STORE_ORDER
        },
    }
    return (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _parse_ledger_bytes(raw: bytes) -> tuple[int, dict[str, str]]:
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise MemoryTransactionRejected("ledger_invalid", "ledger is invalid JSON") from exc
    if type(document) is not dict or set(document) != {"schema", "revision", "stores"}:
        raise MemoryTransactionRejected("ledger_invalid", "ledger shape is invalid")
    revision = document.get("revision")
    stores = document.get("stores")
    if (
        document.get("schema") != _LEDGER_SCHEMA
        or type(revision) is not int
        or revision < 0
        or type(stores) is not dict
        or set(stores) != set(_STORE_ORDER)
    ):
        raise MemoryTransactionRejected("ledger_invalid", "ledger schema is invalid")
    digests: dict[str, str] = {}
    for target in _STORE_ORDER:
        record = stores[target]
        if (
            type(record) is not dict
            or set(record) != {"path", "sha256"}
            or record.get("path") != _STORE_SCHEMA_PATHS[target].as_posix()
            or type(record.get("sha256")) is not str
            or _DIGEST_RE.fullmatch(record["sha256"]) is None
        ):
            raise MemoryTransactionRejected("ledger_invalid", "ledger store is invalid")
        digests[target] = record["sha256"]
    return revision, digests


def _load_ledger(path: Path) -> tuple[int, dict[str, str], bytes]:
    raw = _read_regular_file(path, _MAX_LEDGER_BYTES)
    revision, digests = _parse_ledger_bytes(raw)
    return revision, digests, raw


def _validate_replacements(replacements: Mapping[str, str]) -> dict[str, bytes]:
    if (
        type(replacements) is not dict
        or not replacements
        or not set(replacements).issubset(_STORE_ORDER)
    ):
        raise MemoryTransactionRejected(
            "invalid_request", "replacements must contain one or both stores"
        )
    result: dict[str, bytes] = {}
    for target in _STORE_ORDER:
        if target not in replacements:
            continue
        text = replacements[target]
        if type(text) is not str:
            raise MemoryTransactionRejected("invalid_request", "replacement must be text")
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise MemoryTransactionRejected("invalid_request", "replacement is not UTF-8") from exc
        if len(data) > _MAX_STORE_BYTES:
            raise MemoryTransactionRejected("invalid_request", "replacement exceeds size limit")
        result[target] = data
    return result


def _journal_bytes(
    *,
    before_revision: int,
    after_revision: int,
    records: list[dict[str, str]],
) -> bytes:
    document = {
        "schema": _JOURNAL_SCHEMA,
        "state": "PREPARED",
        "before_revision": before_revision,
        "after_revision": after_revision,
        "participants": records,
    }
    raw = (
        json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    if len(raw) > _MAX_JOURNAL_BYTES:
        raise MemoryTransactionRejected("invalid_request", "journal exceeds size limit")
    return raw


def _commit_memory_transaction(
    root: Path,
    *,
    expected_revision: int,
    expected_sha256: Mapping[str, str],
    replacements: Mapping[str, str],
) -> _TransactionReceipt:
    """CAS-commit one or both stores and advance the simple ledger once."""
    _require_supported_platform()
    if type(expected_revision) is not int or expected_revision < 0:
        raise MemoryTransactionRejected("invalid_request", "invalid expected revision")
    expected = _validate_expected_sha256(expected_sha256)
    proposed = _validate_replacements(replacements)
    files = _MemoryTransactionFiles(root)
    files.prepare()
    with files.lock():
        files.prepare()
        if files.journal_path.exists() or _is_redirecting_path(files.journal_path):
            _recover_locked(files)
        revision, ledger_digests, ledger_before = _load_ledger(files.ledger_path)
        current_bytes = {
            target: _read_regular_file(
                files.root / _STORE_PATHS[target], _MAX_STORE_BYTES
            )
            for target in _STORE_ORDER
        }
        current_digests = {
            target: _sha256_bytes(current_bytes[target]) for target in _STORE_ORDER
        }
        if (
            revision != expected_revision
            or ledger_digests != expected
            or current_digests != ledger_digests
        ):
            raise MemoryTransactionRejected("cas_conflict")

        changed = tuple(
            target
            for target in _STORE_ORDER
            if target in proposed and proposed[target] != current_bytes[target]
        )
        if not changed:
            return _TransactionReceipt(revision=revision, changed_targets=())

        after_digests = dict(current_digests)
        for target in changed:
            after_digests[target] = _sha256_bytes(proposed[target])
        ledger_after = _ledger_bytes(revision + 1, after_digests)
        records = [
            {
                "target": target,
                "path": _STORE_SCHEMA_PATHS[target].as_posix(),
                "before_sha256": current_digests[target],
                "after_sha256": after_digests[target],
                "after_text": proposed[target].decode("utf-8"),
            }
            for target in changed
        ]
        records.append(
            {
                "target": "ledger",
                "path": _LEDGER_SCHEMA_PATH.as_posix(),
                "before_sha256": _sha256_bytes(ledger_before),
                "after_sha256": _sha256_bytes(ledger_after),
                "after_text": ledger_after.decode("utf-8"),
            }
        )
        journal = _journal_bytes(
            before_revision=revision,
            after_revision=revision + 1,
            records=records,
        )
        try:
            _durable_write(files.journal_path, journal)
        except BaseException as exc:
            if files.journal_path.exists() and not _is_redirecting_path(files.journal_path):
                raise MemoryCommitUnknown("journal publication is commit-unknown") from exc
            raise MemoryTransactionRejected("journal_write_failed") from exc

        try:
            for target in changed:
                _durable_write(files.root / _STORE_PATHS[target], proposed[target])
            _durable_write(files.ledger_path, ledger_after)
            for target in _STORE_ORDER:
                observed = _sha256_bytes(
                    _read_regular_file(
                        files.root / _STORE_PATHS[target], _MAX_STORE_BYTES
                    )
                )
                if observed != after_digests[target]:
                    raise OSError(f"post-commit verification failed: {target}")
            observed_ledger = _sha256_bytes(
                _read_regular_file(files.ledger_path, _MAX_LEDGER_BYTES)
            )
            if observed_ledger != _sha256_bytes(ledger_after):
                raise OSError("post-commit verification failed: ledger")
            _durable_unlink(files.journal_path)
        except BaseException as exc:
            raise MemoryCommitUnknown("transaction requires recovery") from exc
        return _TransactionReceipt(revision=revision + 1, changed_targets=changed)


def _load_journal(
    files: _MemoryTransactionFiles,
) -> tuple[list[dict[str, str]], int, int, dict[str, str]]:
    raw = _read_regular_file(files.journal_path, _MAX_JOURNAL_BYTES)
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise MemoryTransactionRejected("recovery_conflict", "journal is invalid JSON") from exc
    required_document = {
        "schema",
        "state",
        "before_revision",
        "after_revision",
        "participants",
    }
    if type(document) is not dict or set(document) != required_document:
        raise MemoryTransactionRejected("recovery_conflict", "journal shape is invalid")
    before_revision = document.get("before_revision")
    after_revision = document.get("after_revision")
    participants = document.get("participants")
    if (
        document.get("schema") != _JOURNAL_SCHEMA
        or document.get("state") != "PREPARED"
        or type(before_revision) is not int
        or before_revision < 0
        or type(after_revision) is not int
        or after_revision != before_revision + 1
        or type(participants) is not list
        or len(participants) not in {2, 3}
    ):
        raise MemoryTransactionRejected("recovery_conflict", "journal schema is invalid")

    required_record = {
        "target",
        "path",
        "before_sha256",
        "after_sha256",
        "after_text",
    }
    records: list[dict[str, str]] = []
    targets: list[str] = []
    for record in participants:
        if (
            type(record) is not dict
            or set(record) != required_record
            or any(type(record[key]) is not str for key in required_record)
        ):
            raise MemoryTransactionRejected("recovery_conflict", "journal record is invalid")
        target = record["target"]
        expected_path = (
            _LEDGER_SCHEMA_PATH
            if target == "ledger"
            else _STORE_SCHEMA_PATHS.get(target)
        )
        try:
            after_data = record["after_text"].encode("utf-8")
        except UnicodeEncodeError as exc:
            raise MemoryTransactionRejected("recovery_conflict", "journal text is invalid") from exc
        limit = _MAX_LEDGER_BYTES if target == "ledger" else _MAX_STORE_BYTES
        if (
            expected_path is None
            or record["path"] != str(expected_path)
            or _DIGEST_RE.fullmatch(record["before_sha256"]) is None
            or _DIGEST_RE.fullmatch(record["after_sha256"]) is None
            or len(after_data) > limit
            or _sha256_bytes(after_data) != record["after_sha256"]
        ):
            raise MemoryTransactionRejected("recovery_conflict", "journal record is invalid")
        targets.append(target)
        records.append(record)

    store_targets = [target for target in _STORE_ORDER if target in targets]
    if (
        len(targets) != len(set(targets))
        or targets != [*store_targets, "ledger"]
        or not store_targets
    ):
        raise MemoryTransactionRejected("recovery_conflict", "journal order is invalid")
    ledger_record = records[-1]
    try:
        ledger_revision, after_digests = _parse_ledger_bytes(
            ledger_record["after_text"].encode("utf-8")
        )
    except MemoryTransactionRejected as exc:
        raise MemoryTransactionRejected("recovery_conflict", "after-ledger is invalid") from exc
    if ledger_revision != after_revision:
        raise MemoryTransactionRejected("recovery_conflict", "after revision is invalid")
    for record in records[:-1]:
        if after_digests[record["target"]] != record["after_sha256"]:
            raise MemoryTransactionRejected("recovery_conflict", "after-ledger digest mismatch")
    return records, before_revision, after_revision, after_digests


def _verify_recovery_snapshot(
    files: _MemoryTransactionFiles,
    *,
    store_digests: Mapping[str, str],
    ledger_digest: str,
) -> None:
    for target in _STORE_ORDER:
        observed = _sha256_bytes(
            _read_regular_file(files.root / _STORE_PATHS[target], _MAX_STORE_BYTES)
        )
        if observed != store_digests[target]:
            raise OSError(f"recovery verification failed: {target}")
    observed_ledger = _sha256_bytes(
        _read_regular_file(files.ledger_path, _MAX_LEDGER_BYTES)
    )
    if observed_ledger != ledger_digest:
        raise OSError("recovery verification failed: ledger")


def _recover_locked(files: _MemoryTransactionFiles) -> _RecoveryReceipt:
    if _is_redirecting_path(files.journal_path):
        raise MemoryTransactionRejected("unsafe_path", "journal is symlinked")
    if not files.journal_path.exists():
        return _RecoveryReceipt(action="clean", repaired_targets=())
    records, before_revision, _after_revision, after_digests = _load_journal(files)

    states: list[str] = []
    current_store_digests: dict[str, str] = {}
    for target in _STORE_ORDER:
        current_store_digests[target] = _sha256_bytes(
            _read_regular_file(files.root / _STORE_PATHS[target], _MAX_STORE_BYTES)
        )
    for record in records:
        path = (
            files.ledger_path
            if record["target"] == "ledger"
            else files.root / _STORE_PATHS[record["target"]]
        )
        limit = _MAX_LEDGER_BYTES if record["target"] == "ledger" else _MAX_STORE_BYTES
        observed = _sha256_bytes(_read_regular_file(path, limit))
        if observed == record["before_sha256"]:
            states.append("before")
        elif observed == record["after_sha256"]:
            states.append("after")
        else:
            raise MemoryTransactionRejected(
                "recovery_conflict", f"foreign participant: {record['target']}"
            )
    changed_targets = {record["target"] for record in records[:-1]}
    before_digests: dict[str, str] | None = None
    if states[-1] == "before":
        try:
            ledger_revision, before_digests, _ = _load_ledger(files.ledger_path)
        except MemoryTransactionRejected as exc:
            raise MemoryTransactionRejected(
                "recovery_conflict", "before-ledger is invalid"
            ) from exc
        if ledger_revision != before_revision:
            raise MemoryTransactionRejected(
                "recovery_conflict", "before revision is invalid"
            )
        for record in records[:-1]:
            if before_digests[record["target"]] != record["before_sha256"]:
                raise MemoryTransactionRejected(
                    "recovery_conflict", "before-ledger digest mismatch"
                )
        for target in _STORE_ORDER:
            if (
                target not in changed_targets
                and current_store_digests[target] != before_digests[target]
            ):
                raise MemoryTransactionRejected(
                    "recovery_conflict", f"unexplained store drift: {target}"
                )
    for target in _STORE_ORDER:
        if target not in changed_targets and current_store_digests[target] != after_digests[target]:
            raise MemoryTransactionRejected(
                "recovery_conflict", f"unexplained store drift: {target}"
            )

    if all(state == "before" for state in states):
        try:
            if before_digests is None:
                raise OSError("before-ledger verification is unavailable")
            _verify_recovery_snapshot(
                files,
                store_digests=before_digests,
                ledger_digest=records[-1]["before_sha256"],
            )
            _durable_unlink(files.journal_path)
        except BaseException as exc:
            raise MemoryCommitUnknown("recovery cleanup outcome is unknown") from exc
        return _RecoveryReceipt(action="aborted", repaired_targets=())
    if all(state == "after" for state in states):
        try:
            _verify_recovery_snapshot(
                files,
                store_digests=after_digests,
                ledger_digest=records[-1]["after_sha256"],
            )
            _durable_unlink(files.journal_path)
        except BaseException as exc:
            raise MemoryCommitUnknown("recovery cleanup outcome is unknown") from exc
        return _RecoveryReceipt(action="finalized", repaired_targets=())

    pending = tuple(
        record["target"]
        for record, state in zip(records, states)
        if state == "before"
    )
    try:
        for record, state in zip(records, states):
            if state == "before":
                path = (
                    files.ledger_path
                    if record["target"] == "ledger"
                    else files.root / _STORE_PATHS[record["target"]]
                )
                _durable_write(path, record["after_text"].encode("utf-8"))
        _verify_recovery_snapshot(
            files,
            store_digests=after_digests,
            ledger_digest=records[-1]["after_sha256"],
        )
        _durable_unlink(files.journal_path)
    except BaseException as exc:
        raise MemoryCommitUnknown("recovery outcome is unknown") from exc
    return _RecoveryReceipt(action="rolled_forward", repaired_targets=pending)


def _recover_memory_transaction(root: Path) -> _RecoveryReceipt:
    _require_supported_platform()
    files = _MemoryTransactionFiles(root)
    files.prepare()
    with files.lock():
        files.prepare()
        return _recover_locked(files)


def _initialize_memory_ledger(
    root: Path, *, expected_sha256: Mapping[str, str]
) -> _TransactionReceipt:
    """CAS-bind both stores and durably create the simple native ledger.

    This is an explicit adoption primitive only. It is intentionally not called
    by startup, native writers, CLI, dashboard, Dreaming, or imports.
    """
    _require_supported_platform()
    expected = _validate_expected_sha256(expected_sha256)
    files = _MemoryTransactionFiles(root)
    files.prepare()
    with files.lock():
        files.prepare()
        if files.journal_path.exists() or _is_redirecting_path(files.journal_path):
            raise MemoryTransactionRejected("recovery_required")
        if files.ledger_path.exists() or _is_redirecting_path(files.ledger_path):
            raise MemoryTransactionRejected("ledger_exists")
        actual = {
            target: _sha256_bytes(
                _read_regular_file(files.root / _STORE_PATHS[target], _MAX_STORE_BYTES)
            )
            for target in _STORE_ORDER
        }
        if actual != expected:
            raise MemoryTransactionRejected("cas_conflict")
        baseline = _ledger_bytes(0, actual)
        try:
            _durable_create(files.ledger_path, baseline)
        except MemoryTransactionRejected as exc:
            if exc.reason == "ledger_exists":
                raise
            if files.ledger_path.exists() and not _is_redirecting_path(files.ledger_path):
                raise MemoryCommitUnknown(
                    "ledger initialization outcome is unknown"
                ) from exc
            raise MemoryTransactionRejected("ledger_write_failed") from exc
        except BaseException as exc:
            if files.ledger_path.exists() and not _is_redirecting_path(files.ledger_path):
                raise MemoryCommitUnknown(
                    "ledger initialization outcome is unknown"
                ) from exc
            raise MemoryTransactionRejected("ledger_write_failed") from exc
        return _TransactionReceipt(revision=0, changed_targets=())
