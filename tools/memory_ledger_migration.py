"""One-time, production-unwired memory-ledger migration authority.

This module is not registered as a model tool, Hermes CLI subcommand, startup
hook, or Dreaming action. Its standalone module entry point exists only for
exact-artifact review and temporary-root testing before any separately approved
live execution gate.

Rich policy bytes move only through a two-name, same-inode hardlink transition;
no random temporary can retain them. The mechanical native ledger uses one
authority-owned deterministic staging name so interrupted writes, links, and
cleanup can be reconciled under both writer locks without a recovery journal.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, cast

try:
    import fcntl
except ImportError:  # pragma: no cover - rejected by the native primitive
    fcntl = None

from tools.memory_transaction import (
    MemoryTransactionRejected,
    _MAX_LEDGER_BYTES,
    _MAX_STORE_BYTES,
    _MemoryTransactionFiles,
    _STORE_ORDER,
    _STORE_PATHS,
    _durable_unlink,
    _ledger_bytes,
    _load_ledger,
    _read_regular_file,
    _sha256_bytes,
    _strict_object,
)

_AUTHORITY_SCHEMA = "hermes-memory-ledger-migration-authority/v1"
_RECEIPT_SCHEMA = "hermes-memory-ledger-migration-receipt/v1"
_ADMISSION_SCHEMA = "memory-admission-ledger/v1"
_NATIVE_SCHEMA = "hermes-native-memory-ledger/v1"
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_OPERATION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_ADMISSION_RELATIVE = Path("governance/memory-admission-ledger.json")
_ADMISSION_LOCK_RELATIVE = Path("state/memory-admission.lock")
_ADMISSION_JOURNAL_RELATIVE = Path("state/memory-admission.journal.json")


class MemoryLedgerMigrationRejected(RuntimeError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


class MemoryLedgerMigrationCommitUnknown(RuntimeError):
    pass


def _validate_authority(root: Path, authority: Mapping[str, object]) -> dict[str, object]:
    required = {"schema", "operation_id", "root", "expected_sha256", "requirements"}
    if type(authority) is not dict or set(authority) != required:
        raise MemoryLedgerMigrationRejected("invalid_authority")
    if type(authority["schema"]) is not str or authority["schema"] != _AUTHORITY_SCHEMA:
        raise MemoryLedgerMigrationRejected("invalid_authority")
    operation_id = authority["operation_id"]
    if type(operation_id) is not str or _OPERATION_RE.fullmatch(operation_id) is None:
        raise MemoryLedgerMigrationRejected("invalid_authority")
    if type(authority["root"]) is not str or authority["root"] != str(root):
        raise MemoryLedgerMigrationRejected("root_mismatch")
    expected = authority["expected_sha256"]
    if type(expected) is not dict or set(expected) != {"legacy_admission", "memory", "user"}:
        raise MemoryLedgerMigrationRejected("invalid_authority")
    for digest in expected.values():
        if type(digest) is not str or _DIGEST_RE.fullmatch(digest) is None:
            raise MemoryLedgerMigrationRejected("invalid_authority")
    requirements = authority["requirements"]
    required_requirement_keys = {
        "native_journal_absent",
        "admission_journal_absent",
        "admission_lock_exclusive",
        "byte_identical_admission_copy",
        "retire_authority_after_success",
    }
    if (
        type(requirements) is not dict
        or set(requirements) != required_requirement_keys
        or any(requirements[key] is not True for key in required_requirement_keys)
    ):
        raise MemoryLedgerMigrationRejected("invalid_authority")
    return {
        "operation_id": operation_id,
        "expected_sha256": dict(expected),
    }


def _parse_schema(raw: bytes) -> str | None:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object)
    except (UnicodeError, ValueError, json.JSONDecodeError, RecursionError):
        return None
    if type(value) is not dict or type(value.get("schema")) is not str:
        return None
    return value["schema"]


def _read_participant(path: Path, limit: int) -> bytes:
    try:
        before = path.lstat()
    except OSError as exc:
        raise MemoryLedgerMigrationRejected("unsafe_path") from exc
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise MemoryLedgerMigrationRejected("unsafe_path")
    try:
        raw = _read_regular_file(path, limit)
    except MemoryTransactionRejected as exc:
        raise MemoryLedgerMigrationRejected(exc.reason) from exc
    try:
        after = path.lstat()
    except OSError as exc:
        raise MemoryLedgerMigrationRejected("unsafe_path") from exc
    if (
        not stat.S_ISREG(after.st_mode)
        or after.st_nlink != 1
        or (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
    ):
        raise MemoryLedgerMigrationRejected("unsafe_path")
    return raw


def _prepare_files(files: _MemoryTransactionFiles) -> None:
    try:
        files.prepare()
    except MemoryTransactionRejected as exc:
        raise MemoryLedgerMigrationRejected(exc.reason) from exc
    except OSError as exc:
        raise MemoryLedgerMigrationRejected("preparation_failed") from exc


def _is_owned_admission_link(
    legacy_path: Path, admission_path: Path, expected_digest: str
) -> bool:
    if not (
        (legacy_path.exists() or legacy_path.is_symlink())
        and (admission_path.exists() or admission_path.is_symlink())
    ):
        return False
    try:
        legacy_meta = legacy_path.lstat()
        admission_meta = admission_path.lstat()
    except OSError as exc:
        raise MemoryLedgerMigrationRejected("unsafe_path") from exc
    same_inode = (legacy_meta.st_dev, legacy_meta.st_ino) == (
        admission_meta.st_dev,
        admission_meta.st_ino,
    )
    if not (
        stat.S_ISREG(legacy_meta.st_mode)
        and stat.S_ISREG(admission_meta.st_mode)
        and same_inode
        and legacy_meta.st_nlink == 2
        and admission_meta.st_nlink == 2
    ):
        return False
    try:
        raw = _read_regular_file(legacy_path, _MAX_LEDGER_BYTES)
    except MemoryTransactionRejected as exc:
        raise MemoryLedgerMigrationRejected(exc.reason) from exc
    if _sha256_bytes(raw) != expected_digest or _parse_schema(raw) != _ADMISSION_SCHEMA:
        raise MemoryLedgerMigrationRejected("admission_destination_conflict")
    return True


def _reconcile_owned_admission_link(
    legacy_path: Path, admission_path: Path, expected_digest: str
) -> bool:
    if not _is_owned_admission_link(legacy_path, admission_path, expected_digest):
        return False
    try:
        _durable_unlink(legacy_path)
        final_meta = admission_path.lstat()
        if not stat.S_ISREG(final_meta.st_mode) or final_meta.st_nlink != 1:
            raise OSError("admission hardlink transition did not converge")
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "admission hardlink reconciliation outcome is unknown"
        ) from exc
    return True


def _publish_admission_link(
    legacy_path: Path, admission_path: Path, expected_digest: str
) -> None:
    if legacy_path.parent != admission_path.parent:
        raise MemoryLedgerMigrationRejected("invalid_migration_paths")
    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(legacy_path.parent, directory_flags)
        os.link(
            legacy_path.name,
            admission_path.name,
            src_dir_fd=descriptor,
            dst_dir_fd=descriptor,
            follow_symlinks=False,
        )
        os.fsync(descriptor)
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "admission link publication outcome is unknown"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not _reconcile_owned_admission_link(
        legacy_path, admission_path, expected_digest
    ):
        raise MemoryLedgerMigrationCommitUnknown(
            "admission link publication could not be reconciled"
        )


def _native_staging_path(ledger_path: Path, operation_id: str) -> Path:
    return ledger_path.parent / f".memory-ledger.migration-{operation_id}.tmp"


def _reject_foreign_native_staging(ledger_path: Path, owned_staging: Path) -> None:
    prefix = ".memory-ledger.migration-"
    suffix = ".tmp"
    try:
        entries = tuple(ledger_path.parent.iterdir())
    except OSError as exc:
        raise MemoryLedgerMigrationRejected("unsafe_path") from exc
    for entry in entries:
        if (
            entry.name.startswith(prefix)
            and entry.name.endswith(suffix)
            and entry != owned_staging
        ):
            raise MemoryLedgerMigrationRejected("foreign_migration_staging")


def _create_owned_native_staging(staging_path: Path, native_raw: bytes) -> None:
    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    directory_fd: int | None = None
    file_fd: int | None = None
    try:
        directory_fd = os.open(staging_path.parent, directory_flags)
        file_fd = os.open(staging_path.name, file_flags, 0o600, dir_fd=directory_fd)
        offset = 0
        while offset < len(native_raw):
            written = os.write(file_fd, native_raw[offset:])
            if written <= 0:
                raise OSError("native staging write made no progress")
            offset += written
        os.fsync(file_fd)
        os.close(file_fd)
        file_fd = None
        os.fsync(directory_fd)
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "native staging publication outcome is unknown"
        ) from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if directory_fd is not None:
            os.close(directory_fd)


def _refsync_complete_native_staging(
    staging_path: Path, native_raw: bytes
) -> None:
    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    directory_fd: int | None = None
    file_fd: int | None = None
    try:
        directory_fd = os.open(staging_path.parent, directory_flags)
        file_fd = os.open(staging_path.name, file_flags, dir_fd=directory_fd)
        before = os.fstat(file_fd)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size != len(native_raw)
        ):
            raise MemoryLedgerMigrationRejected("native_staging_conflict")
        chunks: list[bytes] = []
        remaining = len(native_raw) + 1
        while remaining:
            chunk = os.read(file_fd, min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if b"".join(chunks) != native_raw:
            raise MemoryLedgerMigrationRejected("native_staging_conflict")
        os.fsync(file_fd)
        after = os.fstat(file_fd)
        if (
            not stat.S_ISREG(after.st_mode)
            or after.st_nlink != 1
            or (before.st_dev, before.st_ino, before.st_size)
            != (after.st_dev, after.st_ino, after.st_size)
        ):
            raise MemoryLedgerMigrationRejected("native_staging_conflict")
        os.fsync(directory_fd)
    except (MemoryLedgerMigrationRejected, MemoryLedgerMigrationCommitUnknown):
        raise
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "native staging durability outcome is unknown"
        ) from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if directory_fd is not None:
            os.close(directory_fd)


def _refsync_final_directory(ledger_path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    try:
        descriptor = os.open(ledger_path.parent, flags)
        os.fsync(descriptor)
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "final governance directory durability is unknown"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _publish_native_ledger(
    ledger_path: Path, native_raw: bytes, operation_id: str
) -> None:
    staging_path = _native_staging_path(ledger_path, operation_id)
    _reject_foreign_native_staging(ledger_path, staging_path)

    staging_exists = staging_path.exists() or staging_path.is_symlink()
    ledger_exists = ledger_path.exists() or ledger_path.is_symlink()
    if staging_exists:
        try:
            staging_meta = staging_path.lstat()
        except OSError as exc:
            raise MemoryLedgerMigrationRejected("unsafe_path") from exc
        if not stat.S_ISREG(staging_meta.st_mode) or staging_meta.st_nlink not in {1, 2}:
            raise MemoryLedgerMigrationRejected("native_staging_conflict")
        if not ledger_exists and staging_meta.st_nlink != 1:
            raise MemoryLedgerMigrationRejected("native_staging_conflict")
        if ledger_exists:
            try:
                ledger_meta = ledger_path.lstat()
            except OSError as exc:
                raise MemoryLedgerMigrationRejected("unsafe_path") from exc
            same_inode = (staging_meta.st_dev, staging_meta.st_ino) == (
                ledger_meta.st_dev,
                ledger_meta.st_ino,
            )
            if not (
                stat.S_ISREG(ledger_meta.st_mode)
                and same_inode
                and staging_meta.st_nlink == 2
                and ledger_meta.st_nlink == 2
            ):
                raise MemoryLedgerMigrationRejected("native_staging_conflict")
            try:
                staged_raw = _read_regular_file(staging_path, _MAX_LEDGER_BYTES)
            except MemoryTransactionRejected as exc:
                raise MemoryLedgerMigrationRejected(exc.reason) from exc
            if staged_raw != native_raw:
                raise MemoryLedgerMigrationRejected("native_staging_conflict")
            try:
                _durable_unlink(staging_path)
                final_meta = ledger_path.lstat()
                if not stat.S_ISREG(final_meta.st_mode) or final_meta.st_nlink != 1:
                    raise OSError("native hardlink transition did not converge")
            except BaseException as exc:
                raise MemoryLedgerMigrationCommitUnknown(
                    "native staging cleanup outcome is unknown"
                ) from exc
            return
        try:
            staged_raw = _read_regular_file(staging_path, _MAX_LEDGER_BYTES)
        except MemoryTransactionRejected as exc:
            raise MemoryLedgerMigrationRejected(exc.reason) from exc
        if staged_raw != native_raw:
            if not native_raw.startswith(staged_raw) or len(staged_raw) >= len(native_raw):
                raise MemoryLedgerMigrationRejected("native_staging_conflict")
            try:
                _durable_unlink(staging_path)
            except BaseException as exc:
                raise MemoryLedgerMigrationCommitUnknown(
                    "partial native staging cleanup outcome is unknown"
                ) from exc
            staging_exists = False
        else:
            _refsync_complete_native_staging(staging_path, native_raw)
    elif ledger_exists:
        raise MemoryLedgerMigrationRejected("native_ledger_conflict")

    if not staging_exists:
        _create_owned_native_staging(staging_path, native_raw)

    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(ledger_path.parent, directory_flags)
        os.link(
            staging_path.name,
            ledger_path.name,
            src_dir_fd=descriptor,
            dst_dir_fd=descriptor,
            follow_symlinks=False,
        )
        os.fsync(descriptor)
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "native ledger link outcome is unknown"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)

    try:
        staging_meta = staging_path.lstat()
        ledger_meta = ledger_path.lstat()
        if not (
            stat.S_ISREG(staging_meta.st_mode)
            and stat.S_ISREG(ledger_meta.st_mode)
            and staging_meta.st_nlink == 2
            and ledger_meta.st_nlink == 2
            and (staging_meta.st_dev, staging_meta.st_ino)
            == (ledger_meta.st_dev, ledger_meta.st_ino)
            and _read_regular_file(ledger_path, _MAX_LEDGER_BYTES) == native_raw
        ):
            raise OSError("native hardlink publication verification failed")
        _durable_unlink(staging_path)
        final_meta = ledger_path.lstat()
        if not stat.S_ISREG(final_meta.st_mode) or final_meta.st_nlink != 1:
            raise OSError("native hardlink publication did not converge")
    except BaseException as exc:
        raise MemoryLedgerMigrationCommitUnknown(
            "native ledger verification outcome is unknown"
        ) from exc


@contextmanager
def _exclusive_admission_lock(root: Path) -> Iterator[None]:
    if fcntl is None:
        raise MemoryLedgerMigrationRejected("unsupported_platform")
    lock_path = root / _ADMISSION_LOCK_RELATIVE
    if lock_path.is_symlink() or lock_path.parent.is_symlink():
        raise MemoryLedgerMigrationRejected("unsafe_path")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise MemoryLedgerMigrationRejected("admission_lock_unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise MemoryLedgerMigrationRejected("unsafe_path")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MemoryLedgerMigrationRejected("admission_lock_busy") from exc
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


@contextmanager
def _migration_locks(
    files: _MemoryTransactionFiles, root: Path
) -> Iterator[None]:
    entered = False
    try:
        with files.lock(), _exclusive_admission_lock(root):
            entered = True
            yield
    except (MemoryLedgerMigrationRejected, MemoryLedgerMigrationCommitUnknown):
        raise
    except MemoryTransactionRejected as exc:
        raise MemoryLedgerMigrationRejected(exc.reason) from exc
    except BaseException as exc:
        if not entered:
            raise MemoryLedgerMigrationRejected("migration_lock_unavailable") from exc
        raise MemoryLedgerMigrationCommitUnknown(
            "migration lock outcome requires exact-state reconciliation"
        ) from exc


def _receipt(
    *, operation_id: str, action: str, legacy_digest: str,
    store_digests: Mapping[str, str], native_raw: bytes,
) -> dict[str, object]:
    native_digest = _sha256_bytes(native_raw)
    return {
        "schema": _RECEIPT_SCHEMA,
        "operation_id": operation_id,
        "action": action,
        "legacy_preimage_sha256": legacy_digest,
        "admission_sha256": legacy_digest,
        "native_ledger_sha256": native_digest,
        "store_sha256": dict(store_digests),
        "rollback_evidence": {
            "source": str(_ADMISSION_RELATIVE),
            "restore_target": "governance/memory-ledger.json",
            "requires_native_ledger_sha256": native_digest,
        },
        "temporary_authority_retirement_required": True,
    }


def migrate_memory_ledgers(root: Path, authority: Mapping[str, object]) -> dict[str, object]:
    """Move the legacy admission bytes and adopt the native revision-zero ledger.

    The caller must supply a closed, exact-hash authority artifact. The function
    never creates a recovery journal and is not registered with any Hermes or
    Dreaming runtime surface.
    """
    root = Path(root)
    validated = _validate_authority(root, authority)
    operation_id = cast(str, validated["operation_id"])
    expected = cast(dict[str, str], validated["expected_sha256"])
    files = _MemoryTransactionFiles(root)
    admission_path = root / _ADMISSION_RELATIVE
    admission_journal_path = root / _ADMISSION_JOURNAL_RELATIVE
    _prepare_files(files)
    with _migration_locks(files, root):
        _prepare_files(files)
        if files.journal_path.exists() or files.journal_path.is_symlink():
            raise MemoryLedgerMigrationRejected("recovery_journal_present")
        if admission_journal_path.exists() or admission_journal_path.is_symlink():
            raise MemoryLedgerMigrationRejected("admission_recovery_journal_present")

        store_digests = {
            target: _sha256_bytes(
                _read_participant(root / _STORE_PATHS[target], _MAX_STORE_BYTES)
            )
            for target in _STORE_ORDER
        }
        if store_digests != {
            "memory": expected["memory"],
            "user": expected["user"],
        }:
            raise MemoryLedgerMigrationRejected("store_cas_conflict")

        owned_native_staging = _native_staging_path(files.ledger_path, operation_id)
        _reject_foreign_native_staging(files.ledger_path, owned_native_staging)
        if (
            owned_native_staging.exists() or owned_native_staging.is_symlink()
        ) and _is_owned_admission_link(
            files.ledger_path,
            admission_path,
            expected["legacy_admission"],
        ):
            raise MemoryLedgerMigrationRejected("native_staging_conflict")

        _reconcile_owned_admission_link(
            files.ledger_path, admission_path, expected["legacy_admission"]
        )

        admission_raw: bytes | None = None
        if admission_path.exists() or admission_path.is_symlink():
            admission_raw = _read_participant(admission_path, _MAX_LEDGER_BYTES)
            if (
                _sha256_bytes(admission_raw) != expected["legacy_admission"]
                or _parse_schema(admission_raw) != _ADMISSION_SCHEMA
            ):
                raise MemoryLedgerMigrationRejected("admission_destination_conflict")

        native_reconciled = False
        if owned_native_staging.exists() or owned_native_staging.is_symlink():
            if admission_raw is None:
                raise MemoryLedgerMigrationRejected("admission_evidence_missing")
            _publish_native_ledger(
                files.ledger_path,
                _ledger_bytes(0, store_digests),
                operation_id,
            )
            native_reconciled = True

        ledger_exists = files.ledger_path.exists() or files.ledger_path.is_symlink()
        ledger_raw = (
            _read_participant(files.ledger_path, _MAX_LEDGER_BYTES)
            if ledger_exists
            else None
        )
        ledger_schema = _parse_schema(ledger_raw) if ledger_raw is not None else None

        if ledger_schema == _NATIVE_SCHEMA:
            if admission_raw is None:
                raise MemoryLedgerMigrationRejected("admission_evidence_missing")
            try:
                revision, native_digests, native_raw = _load_ledger(files.ledger_path)
            except MemoryTransactionRejected as exc:
                raise MemoryLedgerMigrationRejected("native_ledger_conflict") from exc
            expected_native = _ledger_bytes(0, store_digests)
            if (
                revision != 0
                or native_digests != store_digests
                or native_raw != expected_native
            ):
                raise MemoryLedgerMigrationRejected("native_ledger_conflict")
            _refsync_final_directory(files.ledger_path)
            return _receipt(
                operation_id=operation_id,
                action="migrated" if native_reconciled else "already_migrated",
                legacy_digest=expected["legacy_admission"],
                store_digests=store_digests,
                native_raw=native_raw,
            )

        if ledger_raw is not None:
            legacy_digest = _sha256_bytes(ledger_raw)
            if legacy_digest != expected["legacy_admission"]:
                raise MemoryLedgerMigrationRejected("legacy_cas_conflict")
            if ledger_schema != _ADMISSION_SCHEMA:
                raise MemoryLedgerMigrationRejected("legacy_schema_mismatch")
            if admission_raw is not None:
                raise MemoryLedgerMigrationRejected("admission_destination_conflict")
        elif admission_raw is None:
            raise MemoryLedgerMigrationRejected("migration_preimage_missing")
        else:
            legacy_digest = expected["legacy_admission"]

        try:
            if admission_raw is None:
                assert ledger_raw is not None
                _publish_admission_link(
                    files.ledger_path,
                    admission_path,
                    expected["legacy_admission"],
                )
                admission_raw = _read_participant(admission_path, _MAX_LEDGER_BYTES)
                if admission_raw != ledger_raw:
                    raise MemoryLedgerMigrationCommitUnknown(
                        "admission copy verification failed"
                    )
                ledger_raw = None
            if ledger_raw is not None:
                _durable_unlink(files.ledger_path)
            native_raw = _ledger_bytes(0, store_digests)
            _publish_native_ledger(files.ledger_path, native_raw, operation_id)
            if _read_participant(files.ledger_path, _MAX_LEDGER_BYTES) != native_raw:
                raise MemoryLedgerMigrationCommitUnknown(
                    "native ledger verification failed"
                )
        except MemoryLedgerMigrationCommitUnknown:
            raise
        except BaseException as exc:
            raise MemoryLedgerMigrationCommitUnknown(
                "migration outcome requires exact-state reconciliation"
            ) from exc

        _refsync_final_directory(files.ledger_path)
        return _receipt(
            operation_id=operation_id,
            action="migrated",
            legacy_digest=legacy_digest,
            store_digests=store_digests,
            native_raw=native_raw,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute one reviewed, one-time memory-ledger migration."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--execute-reviewed-migration", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.execute_reviewed_migration:
        parser.print_usage(sys.stderr)
        sys.stderr.write("execution gate absent\n")
        return 2
    raw = sys.stdin.buffer.read(65_537)
    if not raw or len(raw) > 65_536:
        sys.stderr.write('{"error":"invalid_authority"}\n')
        return 1
    try:
        authority = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_strict_object
        )
        receipt = migrate_memory_ledgers(arguments.root, authority)
    except MemoryLedgerMigrationRejected as exc:
        sys.stderr.write(
            json.dumps(
                {"error": "migration_rejected", "reason": exc.reason},
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )
        return 1
    except MemoryLedgerMigrationCommitUnknown:
        sys.stderr.write('{"error":"migration_commit_unknown"}\n')
        return 3
    except (UnicodeError, ValueError, json.JSONDecodeError, TypeError, RecursionError):
        sys.stderr.write('{"error":"invalid_authority"}\n')
        return 1
    sys.stdout.write(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
