from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _fixture(root: Path) -> tuple[dict, dict[str, Path], bytes]:
    paths = {
        "memory": root / "memories" / "MEMORY.md",
        "user": root / "memories" / "USER.md",
        "legacy": root / "governance" / "memory-ledger.json",
        "admission": root / "governance" / "memory-admission-ledger.json",
        "journal": root / "state" / "memory-transaction.journal.json",
        "admission_journal": root / "state" / "memory-admission.journal.json",
        "admission_lock": root / "state" / "memory-admission.lock",
    }
    paths["memory"].parent.mkdir(parents=True)
    paths["legacy"].parent.mkdir(parents=True)
    memory = b"memory\n"
    user = b"user\n"
    legacy = (
        json.dumps(
            {"schema": "memory-admission-ledger/v1", "opaque": {"keep": True}},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    paths["memory"].write_bytes(memory)
    paths["user"].write_bytes(user)
    paths["legacy"].write_bytes(legacy)
    authority = {
        "schema": "hermes-memory-ledger-migration-authority/v1",
        "operation_id": "reviewed-migration-1",
        "root": str(root),
        "expected_sha256": {
            "legacy_admission": _sha256(legacy),
            "memory": _sha256(memory),
            "user": _sha256(user),
        },
        "requirements": {
            "native_journal_absent": True,
            "admission_journal_absent": True,
            "admission_lock_exclusive": True,
            "byte_identical_admission_copy": True,
            "retire_authority_after_success": True,
        },
    }
    return authority, paths, legacy


def test_migration_preserves_admission_bytes_and_adopts_native_ledger(tmp_path: Path):
    from tools.memory_ledger_migration import migrate_memory_ledgers

    authority, paths, legacy = _fixture(tmp_path)

    receipt = migrate_memory_ledgers(tmp_path, authority)

    assert paths["admission"].read_bytes() == legacy
    native = json.loads(paths["legacy"].read_text(encoding="utf-8"))
    assert native == {
        "revision": 0,
        "schema": "hermes-native-memory-ledger/v1",
        "stores": {
            "memory": {
                "path": "memories/MEMORY.md",
                "sha256": authority["expected_sha256"]["memory"],
            },
            "user": {
                "path": "memories/USER.md",
                "sha256": authority["expected_sha256"]["user"],
            },
        },
    }
    assert not paths["journal"].exists()
    assert receipt["schema"] == "hermes-memory-ledger-migration-receipt/v1"
    assert receipt["action"] == "migrated"
    assert receipt["legacy_preimage_sha256"] == authority["expected_sha256"]["legacy_admission"]
    assert receipt["admission_sha256"] == authority["expected_sha256"]["legacy_admission"]
    assert receipt["native_ledger_sha256"] == _sha256(paths["legacy"].read_bytes())
    assert receipt["rollback_evidence"] == {
        "source": "governance/memory-admission-ledger.json",
        "restore_target": "governance/memory-ledger.json",
        "requires_native_ledger_sha256": receipt["native_ledger_sha256"],
    }
    assert receipt["temporary_authority_retirement_required"] is True


def test_rerun_after_success_is_verified_noop(tmp_path: Path):
    from tools.memory_ledger_migration import migrate_memory_ledgers

    authority, paths, legacy = _fixture(tmp_path)
    first = migrate_memory_ledgers(tmp_path, authority)
    native_before = paths["legacy"].read_bytes()

    second = migrate_memory_ledgers(tmp_path, authority)

    assert second == {**first, "action": "already_migrated"}
    assert paths["admission"].read_bytes() == legacy
    assert paths["legacy"].read_bytes() == native_before
    assert not paths["journal"].exists()


def test_verified_final_state_refsyncs_governance_before_receipt(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, _legacy = _fixture(tmp_path)
    migration.migrate_memory_ledgers(tmp_path, authority)
    governance_meta = paths["legacy"].parent.stat()
    real_fsync = migration.os.fsync
    governance_fsyncs = 0

    def count_governance_fsync(descriptor: int):
        nonlocal governance_fsyncs
        metadata = migration.os.fstat(descriptor)
        if (metadata.st_dev, metadata.st_ino) == (
            governance_meta.st_dev,
            governance_meta.st_ino,
        ):
            governance_fsyncs += 1
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "fsync", count_governance_fsync)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "already_migrated"
    assert governance_fsyncs >= 1


def test_resume_after_admission_copy_and_legacy_unlink(tmp_path: Path):
    from tools.memory_ledger_migration import migrate_memory_ledgers

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()

    receipt = migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert paths["admission"].read_bytes() == legacy
    assert json.loads(paths["legacy"].read_text(encoding="utf-8"))["schema"] == (
        "hermes-native-memory-ledger/v1"
    )
    assert not paths["journal"].exists()


def test_distinct_equal_admission_copy_is_rejected_without_mutation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    legacy_inode = paths["legacy"].stat().st_ino
    admission_inode = paths["admission"].stat().st_ino
    assert legacy_inode != admission_inode

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "admission_destination_conflict"
    assert paths["legacy"].read_bytes() == legacy
    assert paths["admission"].read_bytes() == legacy
    assert paths["legacy"].stat().st_ino == legacy_inode
    assert paths["admission"].stat().st_ino == admission_inode


def test_resume_after_owned_admission_hardlink_transition(tmp_path: Path):
    from tools.memory_ledger_migration import migrate_memory_ledgers

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].hardlink_to(paths["legacy"])
    assert paths["legacy"].stat().st_nlink == 2

    receipt = migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert paths["admission"].read_bytes() == legacy
    assert paths["admission"].stat().st_nlink == 1
    assert json.loads(paths["legacy"].read_text(encoding="utf-8"))["schema"] == (
        "hermes-native-memory-ledger/v1"
    )
    assert paths["legacy"].stat().st_nlink == 1


def test_admission_unlink_failure_leaves_only_owned_hardlink_transition(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    real_unlink = migration._durable_unlink

    def fail_legacy_unlink(path: Path, *args, **kwargs):
        if path == paths["legacy"]:
            raise OSError("injected unlink failure")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(migration, "_durable_unlink", fail_legacy_unlink)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert paths["legacy"].read_bytes() == legacy
    assert paths["admission"].read_bytes() == legacy
    assert paths["legacy"].samefile(paths["admission"])
    assert paths["legacy"].stat().st_nlink == 2
    assert not list(paths["legacy"].parent.glob(".memory-*.tmp"))

    monkeypatch.setattr(migration, "_durable_unlink", real_unlink)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)
    assert receipt["action"] == "migrated"
    assert paths["admission"].stat().st_nlink == 1


def test_admission_link_fsync_failure_is_rerunnable(tmp_path: Path, monkeypatch):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    real_link = migration.os.link
    real_fsync = migration.os.fsync
    linked = False

    def track_link(*args, **kwargs):
        nonlocal linked
        result = real_link(*args, **kwargs)
        if args[1] == paths["admission"].name:
            linked = True
        return result

    def fail_after_link(descriptor: int):
        if linked:
            raise OSError("injected admission directory fsync failure")
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "link", track_link)
    monkeypatch.setattr(migration.os, "fsync", fail_after_link)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert paths["legacy"].samefile(paths["admission"])
    assert paths["legacy"].stat().st_nlink == 2
    assert paths["admission"].read_bytes() == legacy

    monkeypatch.setattr(migration.os, "link", real_link)
    monkeypatch.setattr(migration.os, "fsync", real_fsync)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)
    assert receipt["action"] == "migrated"
    assert paths["admission"].stat().st_nlink == 1


def test_failed_native_publication_is_resumable_without_journal(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    real_publish = migration._publish_native_ledger

    def fail_native(path: Path, data: bytes, operation_id: str) -> None:
        raise OSError("injected native publication failure")

    monkeypatch.setattr(migration, "_publish_native_ledger", fail_native)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert paths["admission"].read_bytes() == legacy
    assert not paths["legacy"].exists()
    assert not paths["journal"].exists()

    monkeypatch.setattr(migration, "_publish_native_ledger", real_publish)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert paths["admission"].read_bytes() == legacy
    assert json.loads(paths["legacy"].read_text(encoding="utf-8"))["schema"] == (
        "hermes-native-memory-ledger/v1"
    )
    assert not paths["journal"].exists()


def test_partial_owned_native_staging_is_reconciled(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    native_raw = migration._ledger_bytes(
        0,
        {
            "memory": authority["expected_sha256"]["memory"],
            "user": authority["expected_sha256"]["user"],
        },
    )
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    staging.write_bytes(native_raw[: len(native_raw) // 2])

    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert paths["legacy"].read_bytes() == native_raw
    assert paths["legacy"].stat().st_nlink == 1
    assert not staging.exists()
    assert not list(paths["legacy"].parent.glob(".memory-ledger.migration-*.tmp"))


def test_partial_native_staging_with_unreachable_second_link_is_rejected(
    tmp_path: Path,
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    native_raw = migration._ledger_bytes(
        0,
        {
            "memory": authority["expected_sha256"]["memory"],
            "user": authority["expected_sha256"]["user"],
        },
    )
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    partial = native_raw[: len(native_raw) // 2]
    staging.write_bytes(partial)
    alias = tmp_path / "unreachable-native-staging-alias"
    alias.hardlink_to(staging)

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "native_staging_conflict"
    assert not paths["legacy"].exists()
    assert staging.read_bytes() == partial
    assert alias.read_bytes() == partial
    assert staging.samefile(alias)
    assert staging.stat().st_nlink == 2


def test_interrupted_native_staging_write_is_rerunnable(tmp_path: Path, monkeypatch):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    real_write = migration.os.write
    calls = 0

    def interrupt_write(descriptor: int, data: bytes) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(descriptor, data[: max(1, len(data) // 2)])
        raise OSError("injected native staging interruption")

    monkeypatch.setattr(migration.os, "write", interrupt_write)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert staging.exists()
    assert staging.stat().st_nlink == 1
    assert not paths["legacy"].exists()

    monkeypatch.setattr(migration.os, "write", real_write)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)
    assert receipt["action"] == "migrated"
    assert paths["legacy"].stat().st_nlink == 1
    assert not staging.exists()


def test_complete_native_staging_is_refsynced_before_promotion(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    native_raw = migration._ledger_bytes(
        0,
        {
            "memory": authority["expected_sha256"]["memory"],
            "user": authority["expected_sha256"]["user"],
        },
    )
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    staging.write_bytes(native_raw)
    real_fsync = migration.os.fsync
    regular_fsyncs = 0

    def count_regular_fsync(descriptor: int):
        nonlocal regular_fsyncs
        if migration.stat.S_ISREG(migration.os.fstat(descriptor).st_mode):
            regular_fsyncs += 1
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "fsync", count_regular_fsync)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert regular_fsyncs >= 1
    assert paths["legacy"].read_bytes() == native_raw
    assert not staging.exists()


def test_complete_write_file_fsync_failure_is_refsynced_on_rerun(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    real_fsync = migration.os.fsync
    injected = False

    def fail_first_regular_fsync(descriptor: int):
        nonlocal injected
        if (
            not injected
            and migration.stat.S_ISREG(migration.os.fstat(descriptor).st_mode)
        ):
            injected = True
            raise OSError("injected staging file fsync failure")
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "fsync", fail_first_regular_fsync)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert injected
    assert staging.exists()
    assert not paths["legacy"].exists()
    regular_fsyncs = 0

    def count_regular_fsync(descriptor: int):
        nonlocal regular_fsyncs
        if migration.stat.S_ISREG(migration.os.fstat(descriptor).st_mode):
            regular_fsyncs += 1
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "fsync", count_regular_fsync)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert regular_fsyncs >= 1
    assert not staging.exists()


def test_resume_after_owned_native_hardlink_transition(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    native_raw = migration._ledger_bytes(
        0,
        {
            "memory": authority["expected_sha256"]["memory"],
            "user": authority["expected_sha256"]["user"],
        },
    )
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    staging.write_bytes(native_raw)
    paths["legacy"].hardlink_to(staging)
    assert staging.stat().st_nlink == 2

    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "migrated"
    assert paths["legacy"].read_bytes() == native_raw
    assert paths["legacy"].stat().st_nlink == 1
    assert not staging.exists()


def test_native_link_fsync_failure_is_rerunnable(tmp_path: Path, monkeypatch):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    real_link = migration.os.link
    real_fsync = migration.os.fsync
    linked = False

    def track_link(*args, **kwargs):
        nonlocal linked
        result = real_link(*args, **kwargs)
        if args[1] == paths["legacy"].name:
            linked = True
        return result

    def fail_after_link(descriptor: int):
        if linked:
            raise OSError("injected native directory fsync failure")
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "link", track_link)
    monkeypatch.setattr(migration.os, "fsync", fail_after_link)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert staging.samefile(paths["legacy"])
    assert staging.stat().st_nlink == 2

    monkeypatch.setattr(migration.os, "link", real_link)
    monkeypatch.setattr(migration.os, "fsync", real_fsync)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)
    assert receipt["action"] == "migrated"
    assert paths["legacy"].stat().st_nlink == 1
    assert not staging.exists()


def test_native_staging_unlink_failure_is_rerunnable(tmp_path: Path, monkeypatch):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    real_unlink = migration._durable_unlink

    def fail_staging_unlink(path: Path, *args, **kwargs):
        if path == staging:
            raise OSError("injected native staging unlink failure")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(migration, "_durable_unlink", fail_staging_unlink)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert staging.samefile(paths["legacy"])
    assert staging.stat().st_nlink == 2

    monkeypatch.setattr(migration, "_durable_unlink", real_unlink)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)
    assert receipt["action"] == "migrated"
    assert paths["legacy"].stat().st_nlink == 1
    assert not staging.exists()


def test_native_staging_unlink_directory_fsync_failure_is_refsynced_on_rerun(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].unlink()
    staging_name = ".memory-ledger.migration-reviewed-migration-1.tmp"
    real_unlink = migration.os.unlink
    real_fsync = migration.os.fsync
    staging_unlinked = False
    injected = False

    def track_unlink(path, *args, **kwargs):
        nonlocal staging_unlinked
        result = real_unlink(path, *args, **kwargs)
        if str(path) == staging_name:
            staging_unlinked = True
        return result

    def fail_cleanup_directory_fsync(descriptor: int):
        nonlocal injected
        if staging_unlinked and not injected:
            injected = True
            raise OSError("injected staging cleanup directory fsync failure")
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "unlink", track_unlink)
    monkeypatch.setattr(migration.os, "fsync", fail_cleanup_directory_fsync)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert injected
    assert paths["legacy"].exists()
    assert not (paths["legacy"].parent / staging_name).exists()
    governance_meta = paths["legacy"].parent.stat()
    governance_fsyncs = 0

    def count_governance_fsync(descriptor: int):
        nonlocal governance_fsyncs
        metadata = migration.os.fstat(descriptor)
        if (metadata.st_dev, metadata.st_ino) == (
            governance_meta.st_dev,
            governance_meta.st_ino,
        ):
            governance_fsyncs += 1
        return real_fsync(descriptor)

    monkeypatch.setattr(migration.os, "unlink", real_unlink)
    monkeypatch.setattr(migration.os, "fsync", count_governance_fsync)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)

    assert receipt["action"] == "already_migrated"
    assert governance_fsyncs >= 1


def test_foreign_native_staging_blocks_without_mutation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    foreign = paths["legacy"].parent / ".memory-ledger.migration-other.tmp"
    foreign.write_text("foreign", encoding="utf-8")

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "foreign_migration_staging"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert foreign.read_text(encoding="utf-8") == "foreign"


def test_foreign_staging_rejects_before_admission_alias_reconciliation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].hardlink_to(paths["legacy"])
    foreign = paths["legacy"].parent / ".memory-ledger.migration-other.tmp"
    foreign.write_text("foreign", encoding="utf-8")

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "foreign_migration_staging"
    assert paths["legacy"].samefile(paths["admission"])
    assert paths["legacy"].stat().st_nlink == 2
    assert paths["legacy"].read_bytes() == legacy
    assert foreign.read_text(encoding="utf-8") == "foreign"


def test_conflicting_owned_name_staging_rejects_before_admission_alias_mutation(
    tmp_path: Path,
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].hardlink_to(paths["legacy"])
    staging = paths["legacy"].parent / (
        ".memory-ledger.migration-reviewed-migration-1.tmp"
    )
    staging.write_text("foreign", encoding="utf-8")

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "native_staging_conflict"
    assert paths["legacy"].samefile(paths["admission"])
    assert paths["legacy"].stat().st_nlink == 2
    assert paths["legacy"].read_bytes() == legacy
    assert staging.read_text(encoding="utf-8") == "foreign"


def test_cli_requires_explicit_execution_gate(tmp_path: Path):
    authority, paths, legacy = _fixture(tmp_path)
    before = {name: path.read_bytes() for name, path in paths.items() if path.exists()}

    ungated = subprocess.run(
        [sys.executable, "-m", "tools.memory_ledger_migration", "--root", str(tmp_path)],
        input=json.dumps(authority),
        text=True,
        capture_output=True,
        check=False,
    )

    assert ungated.returncode == 2
    assert {name: path.read_bytes() for name, path in paths.items() if path.exists()} == before
    assert not paths["admission"].exists()

    gated = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.memory_ledger_migration",
            "--root",
            str(tmp_path),
            "--execute-reviewed-migration",
        ],
        input=json.dumps(authority),
        text=True,
        capture_output=True,
        check=False,
    )

    assert gated.returncode == 0, gated.stdout + gated.stderr
    receipt = json.loads(gated.stdout)
    assert receipt["action"] == "migrated"
    assert paths["admission"].read_bytes() == legacy
    assert json.loads(paths["legacy"].read_text(encoding="utf-8"))["schema"] == (
        "hermes-native-memory-ledger/v1"
    )


def test_cli_depth_bomb_authority_is_invalid_without_traceback(tmp_path: Path):
    _authority, paths, legacy = _fixture(tmp_path)
    depth_bomb = "[" * 1_500 + "0" + "]" * 1_500

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.memory_ledger_migration",
            "--root",
            str(tmp_path),
            "--execute-reviewed-migration",
        ],
        input=depth_bomb,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert json.loads(result.stderr) == {"error": "invalid_authority"}
    assert "Traceback" not in result.stderr
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize(
    "variant",
    ["extra", "root", "digest", "requirement", "operation_id"],
)
def test_invalid_authority_is_rejected_before_state_side_effects(
    tmp_path: Path, variant: str
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    invalid = copy.deepcopy(authority)
    if variant == "extra":
        invalid["extra"] = True
    elif variant == "root":
        invalid["root"] = str(tmp_path / "other")
    elif variant == "digest":
        invalid["expected_sha256"]["memory"] = "not-a-digest"
    elif variant == "requirement":
        invalid["requirements"]["retire_authority_after_success"] = False
    else:
        invalid["operation_id"] = ""

    with pytest.raises(migration.MemoryLedgerMigrationRejected):
        migration.migrate_memory_ledgers(tmp_path, invalid)

    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert not (tmp_path / "state").exists()


def test_equality_spoofing_schema_is_rejected_before_state_side_effects(
    tmp_path: Path,
):
    import tools.memory_ledger_migration as migration

    class EqualitySpoof:
        def __eq__(self, other):
            return other == "hermes-memory-ledger-migration-authority/v1"

    authority, paths, legacy = _fixture(tmp_path)
    authority["schema"] = EqualitySpoof()

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "invalid_authority"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize(
    "requirement_key",
    [
        "native_journal_absent",
        "admission_journal_absent",
        "admission_lock_exclusive",
        "byte_identical_admission_copy",
        "retire_authority_after_success",
    ],
)
def test_integer_true_requirement_is_rejected_before_state_side_effects(
    tmp_path: Path, requirement_key: str
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    authority["requirements"][requirement_key] = 1

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "invalid_authority"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert not (tmp_path / "state").exists()


def test_existing_native_journal_blocks_without_mutation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["journal"].parent.mkdir()
    paths["journal"].write_text("{}", encoding="utf-8")

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "recovery_journal_present"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert paths["journal"].read_text(encoding="utf-8") == "{}"


def test_existing_admission_journal_blocks_without_mutation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission_journal"].parent.mkdir()
    paths["admission_journal"].write_text("{}", encoding="utf-8")

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "admission_recovery_journal_present"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert paths["admission_journal"].read_text(encoding="utf-8") == "{}"


def test_initial_preparation_failure_is_clean_rejection(tmp_path: Path, monkeypatch):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)

    def fail_prepare(_files):
        raise OSError("injected preparation failure")

    monkeypatch.setattr(migration._MemoryTransactionFiles, "prepare", fail_prepare)
    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "preparation_failed"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()
    assert not (tmp_path / "state").exists()


def test_native_lock_open_failure_is_clean_rejection(tmp_path: Path, monkeypatch):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    real_open = migration.os.open

    def fail_native_lock_open(path, *args, **kwargs):
        if str(path).endswith("memory-transaction.lock"):
            raise OSError("injected native lock open failure")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(migration.os, "open", fail_native_lock_open)
    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "unsafe_path"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()


def test_native_flock_acquisition_failure_is_clean_rejection(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    assert migration.fcntl is not None
    real_flock = migration.fcntl.flock
    injected = False

    def fail_first_exclusive_flock(descriptor: int, operation: int):
        nonlocal injected
        if not injected and operation == migration.fcntl.LOCK_EX:
            injected = True
            raise OSError("injected native flock acquisition failure")
        return real_flock(descriptor, operation)

    monkeypatch.setattr(migration.fcntl, "flock", fail_first_exclusive_flock)
    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert injected
    assert rejected.value.reason == "migration_lock_unavailable"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()


def test_busy_admission_lock_blocks_without_mutation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission_lock"].parent.mkdir()
    with paths["admission_lock"].open("a+") as handle:
        assert migration.fcntl is not None
        migration.fcntl.flock(handle.fileno(), migration.fcntl.LOCK_EX)
        with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
            migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "admission_lock_busy"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()


def test_foreign_admission_destination_blocks_without_mutation(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    foreign = b'{"schema":"memory-admission-ledger/v1","foreign":true}\n'
    paths["admission"].write_bytes(foreign)

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "admission_destination_conflict"
    assert paths["legacy"].read_bytes() == legacy
    assert paths["admission"].read_bytes() == foreign


def test_store_cas_conflict_blocks_without_copying(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["memory"].write_text("drifted\n", encoding="utf-8")

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "store_cas_conflict"
    assert paths["legacy"].read_bytes() == legacy
    assert not paths["admission"].exists()


def test_duplicate_member_legacy_schema_is_rejected(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, _legacy = _fixture(tmp_path)
    duplicate = (
        b'{"schema":"memory-admission-ledger/v1",'
        b'"schema":"memory-admission-ledger/v1"}\n'
    )
    paths["legacy"].write_bytes(duplicate)
    authority["expected_sha256"]["legacy_admission"] = _sha256(duplicate)

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "legacy_schema_mismatch"
    assert paths["legacy"].read_bytes() == duplicate
    assert not paths["admission"].exists()


def test_depth_bomb_legacy_ledger_is_classified_as_schema_rejection(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, _legacy = _fixture(tmp_path)
    depth_bomb = (
        '{"schema":"memory-admission-ledger/v1","nested":'
        + "[" * 1_500
        + "0"
        + "]" * 1_500
        + "}\n"
    ).encode("utf-8")
    paths["legacy"].write_bytes(depth_bomb)
    authority["expected_sha256"]["legacy_admission"] = _sha256(depth_bomb)

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "legacy_schema_mismatch"
    assert paths["legacy"].read_bytes() == depth_bomb
    assert not paths["admission"].exists()


def test_symlinked_admission_destination_is_rejected(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    outside = tmp_path / "outside-ledger.json"
    outside.write_bytes(legacy)
    paths["admission"].symlink_to(outside)

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "unsafe_path"
    assert paths["legacy"].read_bytes() == legacy
    assert paths["admission"].is_symlink()


@pytest.mark.parametrize("target", ["memory", "legacy", "admission"])
def test_preexisting_hardlinked_participant_is_rejected(
    tmp_path: Path, target: str
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    if target == "admission":
        paths["admission"].write_bytes(legacy)
    alias = tmp_path / f"{target}-alias"
    alias.hardlink_to(paths[target])

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "unsafe_path"
    assert paths["legacy"].read_bytes() == legacy
    assert alias.read_bytes() == paths[target].read_bytes()


def test_malformed_native_ledger_is_reported_as_migration_conflict(tmp_path: Path):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    paths["admission"].write_bytes(legacy)
    paths["legacy"].write_text(
        '{"schema":"hermes-native-memory-ledger/v1"}\n', encoding="utf-8"
    )

    with pytest.raises(migration.MemoryLedgerMigrationRejected) as rejected:
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert rejected.value.reason == "native_ledger_conflict"
    assert paths["admission"].read_bytes() == legacy


def test_concurrent_reviewed_commands_converge_to_one_migration(tmp_path: Path):
    authority, paths, legacy = _fixture(tmp_path)
    command = [
        sys.executable,
        "-m",
        "tools.memory_ledger_migration",
        "--root",
        str(tmp_path),
        "--execute-reviewed-migration",
    ]
    payload = json.dumps(authority)

    def run_once(_index: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            input=payload,
            text=True,
            capture_output=True,
            check=False,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run_once, range(8)))

    assert all(result.returncode == 0 for result in results), [
        result.stderr for result in results
    ]
    actions = [json.loads(result.stdout)["action"] for result in results]
    assert actions.count("migrated") == 1
    assert actions.count("already_migrated") == 7
    assert paths["admission"].read_bytes() == legacy
    assert json.loads(paths["legacy"].read_text(encoding="utf-8"))["schema"] == (
        "hermes-native-memory-ledger/v1"
    )
    assert not paths["journal"].exists()
    assert not paths["admission_journal"].exists()


def test_admission_unlock_failure_is_commit_unknown_and_rerunnable(
    tmp_path: Path, monkeypatch
):
    import tools.memory_ledger_migration as migration

    authority, paths, legacy = _fixture(tmp_path)
    assert migration.fcntl is not None
    real_flock = migration.fcntl.flock

    def fail_unlock(descriptor: int, operation: int):
        if operation == migration.fcntl.LOCK_UN:
            raise OSError("unlock failed")
        return real_flock(descriptor, operation)

    monkeypatch.setattr(migration.fcntl, "flock", fail_unlock)
    with pytest.raises(migration.MemoryLedgerMigrationCommitUnknown):
        migration.migrate_memory_ledgers(tmp_path, authority)

    assert paths["admission"].read_bytes() == legacy
    assert json.loads(paths["legacy"].read_text(encoding="utf-8"))["schema"] == (
        "hermes-native-memory-ledger/v1"
    )
    monkeypatch.setattr(migration.fcntl, "flock", real_flock)
    receipt = migration.migrate_memory_ledgers(tmp_path, authority)
    assert receipt["action"] == "already_migrated"
