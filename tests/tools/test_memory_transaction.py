import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed(root: Path, memory: str = "m0", user: str = "u0") -> dict[str, Path]:
    paths = {
        "memory": root / "memories" / "MEMORY.md",
        "user": root / "memories" / "USER.md",
        "ledger": root / "governance" / "memory-ledger.json",
        "journal": root / "state" / "memory-transaction.journal.json",
    }
    paths["memory"].parent.mkdir(parents=True)
    paths["ledger"].parent.mkdir(parents=True)
    paths["memory"].write_text(memory, encoding="utf-8")
    paths["user"].write_text(user, encoding="utf-8")
    return paths


def _expected(memory: str = "m0", user: str = "u0") -> dict[str, str]:
    return {"memory": _sha256(memory), "user": _sha256(user)}


def test_initialize_creates_exact_simple_ledger_after_two_store_cas(tmp_path):
    from tools.memory_transaction import _initialize_memory_ledger

    root = tmp_path / "hermes"
    paths = _seed(root)

    receipt = _initialize_memory_ledger(root, expected_sha256=_expected())

    assert receipt.revision == 0
    assert receipt.changed_targets == ()
    assert json.loads(paths["ledger"].read_text(encoding="utf-8")) == {
        "schema": "hermes-native-memory-ledger/v1",
        "revision": 0,
        "stores": {
            "memory": {
                "path": "memories/MEMORY.md",
                "sha256": _sha256("m0"),
            },
            "user": {
                "path": "memories/USER.md",
                "sha256": _sha256("u0"),
            },
        },
    }
    assert not paths["journal"].exists()


def test_initialize_rejects_unknown_existing_ledger_without_overwrite(tmp_path):
    from tools.memory_transaction import MemoryTransactionRejected, _initialize_memory_ledger

    root = tmp_path / "hermes"
    paths = _seed(root)
    legacy = '{"schema":"memory-admission-ledger/v1"}\n'
    paths["ledger"].write_text(legacy, encoding="utf-8")

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _initialize_memory_ledger(root, expected_sha256=_expected())

    assert rejected.value.reason == "ledger_exists"
    assert paths["ledger"].read_text(encoding="utf-8") == legacy


def test_initialize_cas_mismatch_creates_no_ledger_or_journal(tmp_path):
    from tools.memory_transaction import MemoryTransactionRejected, _initialize_memory_ledger

    root = tmp_path / "hermes"
    paths = _seed(root)

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _initialize_memory_ledger(
            root,
            expected_sha256={"memory": _sha256("stale"), "user": _sha256("u0")},
        )

    assert rejected.value.reason == "cas_conflict"
    assert not paths["ledger"].exists()
    assert not paths["journal"].exists()


def _adopt(root: Path, memory: str = "m0", user: str = "u0"):
    from tools.memory_transaction import _initialize_memory_ledger

    return _initialize_memory_ledger(
        root, expected_sha256=_expected(memory=memory, user=user)
    )


def test_one_store_commit_updates_target_and_simple_ledger_revision(tmp_path):
    from tools.memory_transaction import _commit_memory_transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)

    receipt = _commit_memory_transaction(
        root,
        expected_revision=0,
        expected_sha256=_expected(),
        replacements={"memory": "m1"},
    )

    assert receipt.revision == 1
    assert receipt.changed_targets == ("memory",)
    assert paths["memory"].read_text(encoding="utf-8") == "m1"
    assert paths["user"].read_text(encoding="utf-8") == "u0"
    ledger = json.loads(paths["ledger"].read_text(encoding="utf-8"))
    assert ledger["revision"] == 1
    assert ledger["stores"]["memory"]["sha256"] == _sha256("m1")
    assert ledger["stores"]["user"]["sha256"] == _sha256("u0")
    assert not paths["journal"].exists()


def test_two_store_commit_updates_both_under_one_revision(tmp_path):
    from tools.memory_transaction import _commit_memory_transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)

    receipt = _commit_memory_transaction(
        root,
        expected_revision=0,
        expected_sha256=_expected(),
        replacements={"user": "u1", "memory": "m1"},
    )

    assert receipt == type(receipt)(revision=1, changed_targets=("memory", "user"))
    assert paths["memory"].read_text(encoding="utf-8") == "m1"
    assert paths["user"].read_text(encoding="utf-8") == "u1"
    ledger = json.loads(paths["ledger"].read_text(encoding="utf-8"))
    assert ledger["revision"] == 1
    assert ledger["stores"]["memory"]["sha256"] == _sha256("m1")
    assert ledger["stores"]["user"]["sha256"] == _sha256("u1")


@pytest.mark.parametrize(
    ("expected_revision", "expected_sha256"),
    [
        (1, _expected()),
        (0, {"memory": _sha256("stale"), "user": _sha256("u0")}),
    ],
)
def test_commit_rejects_revision_or_store_cas_without_artifacts(
    tmp_path, expected_revision, expected_sha256
):
    from tools.memory_transaction import (
        MemoryTransactionRejected,
        _commit_memory_transaction,
    )

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)
    before_ledger = paths["ledger"].read_bytes()

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _commit_memory_transaction(
            root,
            expected_revision=expected_revision,
            expected_sha256=expected_sha256,
            replacements={"memory": "m1"},
        )

    assert rejected.value.reason == "cas_conflict"
    assert paths["memory"].read_text(encoding="utf-8") == "m0"
    assert paths["user"].read_text(encoding="utf-8") == "u0"
    assert paths["ledger"].read_bytes() == before_ledger
    assert not paths["journal"].exists()


def test_commit_rejects_unexplained_drift_in_unchanged_store(tmp_path):
    from tools.memory_transaction import (
        MemoryTransactionRejected,
        _commit_memory_transaction,
    )

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)
    paths["user"].write_text("foreign", encoding="utf-8")
    before_ledger = paths["ledger"].read_bytes()

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _commit_memory_transaction(
            root,
            expected_revision=0,
            expected_sha256=_expected(),
            replacements={"memory": "m1"},
        )

    assert rejected.value.reason == "cas_conflict"
    assert paths["memory"].read_text(encoding="utf-8") == "m0"
    assert paths["user"].read_text(encoding="utf-8") == "foreign"
    assert paths["ledger"].read_bytes() == before_ledger
    assert not paths["journal"].exists()


def _leave_prepared(root: Path, replacements: dict[str, str]):
    from tools import memory_transaction as transaction

    paths = {
        "memory": root / "memories" / "MEMORY.md",
        "user": root / "memories" / "USER.md",
        "ledger": root / "governance" / "memory-ledger.json",
        "journal": root / "state" / "memory-transaction.journal.json",
    }
    real_write = transaction._durable_write
    first_target = "memory" if "memory" in replacements else "user"

    def fail_on_first_store(path, data):
        if path == paths[first_target]:
            raise OSError("simulated crash")
        return real_write(path, data)

    with mock.patch.object(transaction, "_durable_write", side_effect=fail_on_first_store):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._commit_memory_transaction(
                root,
                expected_revision=0,
                expected_sha256=_expected(),
                replacements=replacements,
            )
    return paths


def _set_journal_after_state(paths: dict[str, Path], after_targets: frozenset[str]):
    journal = json.loads(paths["journal"].read_text(encoding="utf-8"))
    for record in journal["participants"]:
        if record["target"] in after_targets:
            (paths["journal"].parents[1] / record["path"]).write_text(
                record["after_text"], encoding="utf-8"
            )


@pytest.mark.parametrize(
    ("after_targets", "action", "repaired"),
    [
        (frozenset(), "aborted", ()),
        (frozenset({"memory"}), "rolled_forward", ("ledger",)),
        (frozenset({"ledger"}), "rolled_forward", ("memory",)),
        (frozenset({"memory", "ledger"}), "finalized", ()),
    ],
)
def test_one_store_recovery_matrix(tmp_path, after_targets, action, repaired):
    from tools.memory_transaction import _recover_memory_transaction

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})
    _set_journal_after_state(paths, after_targets)

    receipt = _recover_memory_transaction(root)

    assert receipt.action == action
    assert receipt.repaired_targets == repaired
    if action == "aborted":
        assert paths["memory"].read_text() == "m0"
        assert json.loads(paths["ledger"].read_text())["revision"] == 0
    else:
        assert paths["memory"].read_text() == "m1"
        assert json.loads(paths["ledger"].read_text())["revision"] == 1
    assert not paths["journal"].exists()


@pytest.mark.parametrize(
    "after_targets",
    [
        frozenset(),
        frozenset({"memory"}),
        frozenset({"user"}),
        frozenset({"ledger"}),
        frozenset({"memory", "user"}),
        frozenset({"memory", "ledger"}),
        frozenset({"user", "ledger"}),
        frozenset({"memory", "user", "ledger"}),
    ],
)
def test_two_store_recovery_matrix_all_eight_known_states(tmp_path, after_targets):
    from tools.memory_transaction import _recover_memory_transaction

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1", "user": "u1"})
    _set_journal_after_state(paths, after_targets)

    receipt = _recover_memory_transaction(root)

    if not after_targets:
        assert receipt.action == "aborted"
        assert paths["memory"].read_text() == "m0"
        assert paths["user"].read_text() == "u0"
        assert json.loads(paths["ledger"].read_text())["revision"] == 0
    else:
        expected_repaired = tuple(
            target
            for target in ("memory", "user", "ledger")
            if target not in after_targets
        )
        assert receipt.repaired_targets == expected_repaired
        assert paths["memory"].read_text() == "m1"
        assert paths["user"].read_text() == "u1"
        assert json.loads(paths["ledger"].read_text())["revision"] == 1
    assert not paths["journal"].exists()


def test_recovery_conflict_preflights_all_participants_before_writing(tmp_path):
    from tools.memory_transaction import (
        MemoryTransactionRejected,
        _recover_memory_transaction,
    )

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1", "user": "u1"})
    paths["user"].write_text("foreign", encoding="utf-8")

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _recover_memory_transaction(root)

    assert rejected.value.reason == "recovery_conflict"
    assert paths["memory"].read_text() == "m0"
    assert paths["user"].read_text() == "foreign"
    assert json.loads(paths["ledger"].read_text())["revision"] == 0
    assert paths["journal"].exists()


def test_commit_recovers_all_before_prepared_journal_before_new_cas(tmp_path):
    from tools.memory_transaction import _commit_memory_transaction

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "abandoned"})

    receipt = _commit_memory_transaction(
        root,
        expected_revision=0,
        expected_sha256=_expected(),
        replacements={"memory": "m2"},
    )

    assert receipt.revision == 1
    assert paths["memory"].read_text() == "m2"
    assert json.loads(paths["ledger"].read_text())["revision"] == 1
    assert not paths["journal"].exists()


@pytest.mark.parametrize(
    ("fault_target", "recovery_action"),
    [("memory", "aborted"), ("user", "rolled_forward"), ("ledger", "rolled_forward")],
)
def test_failure_after_prepared_journal_is_commit_unknown_and_recoverable(
    tmp_path, fault_target, recovery_action
):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)
    real_write = transaction._durable_write

    def fail_at_participant(path, data):
        if path == paths[fault_target]:
            raise OSError("simulated participant failure")
        return real_write(path, data)

    with mock.patch.object(transaction, "_durable_write", side_effect=fail_at_participant):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._commit_memory_transaction(
                root,
                expected_revision=0,
                expected_sha256=_expected(),
                replacements={"memory": "m1", "user": "u1"},
            )

    receipt = transaction._recover_memory_transaction(root)
    assert receipt.action == recovery_action
    if recovery_action == "aborted":
        assert paths["memory"].read_text() == "m0"
        assert paths["user"].read_text() == "u0"
        assert json.loads(paths["ledger"].read_text())["revision"] == 0
    else:
        assert paths["memory"].read_text() == "m1"
        assert paths["user"].read_text() == "u1"
        assert json.loads(paths["ledger"].read_text())["revision"] == 1
    assert not paths["journal"].exists()


def test_final_journal_unlink_failure_is_commit_unknown_then_finalized(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)

    with mock.patch.object(
        transaction, "_durable_unlink", side_effect=OSError("unlink failed")
    ):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._commit_memory_transaction(
                root,
                expected_revision=0,
                expected_sha256=_expected(),
                replacements={"memory": "m1"},
            )

    assert paths["memory"].read_text() == "m1"
    assert json.loads(paths["ledger"].read_text())["revision"] == 1
    assert paths["journal"].exists()
    assert transaction._recover_memory_transaction(root).action == "finalized"
    assert not paths["journal"].exists()


def test_malformed_journal_is_recovery_conflict_without_writes(tmp_path):
    from tools.memory_transaction import (
        MemoryTransactionRejected,
        _recover_memory_transaction,
    )

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})
    journal = json.loads(paths["journal"].read_text())
    journal["extra"] = True
    paths["journal"].write_text(json.dumps(journal), encoding="utf-8")

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _recover_memory_transaction(root)

    assert rejected.value.reason == "recovery_conflict"
    assert paths["memory"].read_text() == "m0"
    assert json.loads(paths["ledger"].read_text())["revision"] == 0
    assert paths["journal"].exists()


def test_dangling_lock_symlink_is_rejected_without_outside_creation(tmp_path):
    from tools.memory_transaction import MemoryTransactionRejected, _initialize_memory_ledger

    root = tmp_path / "hermes"
    paths = _seed(root)
    state = root / "state"
    state.mkdir()
    outside = tmp_path / "outside-lock"
    (state / "memory-transaction.lock").symlink_to(outside)

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _initialize_memory_ledger(root, expected_sha256=_expected())

    assert rejected.value.reason == "unsafe_path"
    assert not outside.exists()
    assert not paths["ledger"].exists()


def test_commit_rejects_unknown_ledger_schema_without_overwrite(tmp_path):
    from tools.memory_transaction import (
        MemoryTransactionRejected,
        _commit_memory_transaction,
    )

    root = tmp_path / "hermes"
    paths = _seed(root)
    _adopt(root)
    legacy = '{"schema":"memory-admission-ledger/v1"}\n'
    paths["ledger"].write_text(legacy, encoding="utf-8")

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _commit_memory_transaction(
            root,
            expected_revision=0,
            expected_sha256=_expected(),
            replacements={"memory": "m1"},
        )

    assert rejected.value.reason == "ledger_invalid"
    assert paths["ledger"].read_text() == legacy
    assert paths["memory"].read_text() == "m0"
    assert not paths["journal"].exists()


def test_duplicate_journal_member_is_recovery_conflict(tmp_path):
    from tools.memory_transaction import (
        MemoryTransactionRejected,
        _recover_memory_transaction,
    )

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})
    raw = paths["journal"].read_text(encoding="utf-8")
    raw = raw.replace(
        '"state":"PREPARED"', '"state":"BAD","state":"PREPARED"'
    )
    paths["journal"].write_text(raw, encoding="utf-8")

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _recover_memory_transaction(root)

    assert rejected.value.reason == "recovery_conflict"
    assert paths["memory"].read_text() == "m0"
    assert paths["journal"].exists()


def test_recovery_write_failure_retains_journal_for_retry(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})
    _set_journal_after_state(paths, frozenset({"memory"}))
    real_write = transaction._durable_write

    def fail_on_ledger(path, data):
        if path == paths["ledger"]:
            raise OSError("recovery write failed")
        return real_write(path, data)

    with mock.patch.object(transaction, "_durable_write", side_effect=fail_on_ledger):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._recover_memory_transaction(root)

    assert paths["memory"].read_text() == "m1"
    assert json.loads(paths["ledger"].read_text())["revision"] == 0
    assert paths["journal"].exists()
    assert transaction._recover_memory_transaction(root).action == "rolled_forward"
    assert json.loads(paths["ledger"].read_text())["revision"] == 1
    assert not paths["journal"].exists()


def test_initialization_failure_after_ledger_publication_is_commit_unknown(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    real_create = transaction._durable_create

    def publish_then_fail(path, data):
        real_create(path, data)
        if path == paths["ledger"]:
            raise OSError("directory fsync outcome unknown")

    with mock.patch.object(transaction, "_durable_create", side_effect=publish_then_fail):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._initialize_memory_ledger(root, expected_sha256=_expected())

    assert json.loads(paths["ledger"].read_text())["revision"] == 0


def test_recovery_cleanup_failure_is_commit_unknown_and_retains_or_finalizes(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})

    with mock.patch.object(
        transaction, "_durable_unlink", side_effect=OSError("cleanup failed")
    ):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._recover_memory_transaction(root)

    assert paths["memory"].read_text() == "m0"
    assert json.loads(paths["ledger"].read_text())["revision"] == 0
    assert paths["journal"].exists()
    assert transaction._recover_memory_transaction(root).action == "aborted"
    assert not paths["journal"].exists()


def test_prepared_journal_contains_only_closed_mechanical_fields(tmp_path):
    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})

    journal = json.loads(paths["journal"].read_text(encoding="utf-8"))

    assert set(journal) == {
        "schema",
        "state",
        "before_revision",
        "after_revision",
        "participants",
    }
    assert journal["schema"] == "hermes-native-memory-transaction/v1"
    assert journal["state"] == "PREPARED"
    assert [record["target"] for record in journal["participants"]] == [
        "memory",
        "ledger",
    ]
    for record in journal["participants"]:
        assert set(record) == {
            "target",
            "path",
            "before_sha256",
            "after_sha256",
            "after_text",
        }
    after_ledger = json.loads(journal["participants"][-1]["after_text"])
    assert set(after_ledger) == {"schema", "revision", "stores"}
    assert after_ledger["schema"] == "hermes-native-memory-ledger/v1"


def test_new_state_directory_is_fsynced_in_root_before_ledger_publication(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    _seed(root)
    events = []
    real_fsync_directory = transaction._fsync_directory
    real_create = transaction._durable_create

    def record_fsync(path):
        events.append(("fsync", path))
        return real_fsync_directory(path)

    def record_create(path, data):
        events.append(("create", path))
        return real_create(path, data)

    with mock.patch.object(
        transaction, "_fsync_directory", side_effect=record_fsync
    ), mock.patch.object(transaction, "_durable_create", side_effect=record_create):
        transaction._initialize_memory_ledger(root, expected_sha256=_expected())

    assert ("fsync", root) in events
    create_event = ("create", root / "governance" / "memory-ledger.json")
    assert events.index(("fsync", root)) < events.index(create_event)


def test_adoption_does_not_clobber_ledger_created_after_absence_check(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    real_create = transaction._durable_create
    foreign = b'{"schema":"foreign"}\n'

    def race_create(path, data):
        path.write_bytes(foreign)
        return real_create(path, data)

    with mock.patch.object(transaction, "_durable_create", side_effect=race_create):
        with pytest.raises(transaction.MemoryTransactionRejected) as rejected:
            transaction._initialize_memory_ledger(root, expected_sha256=_expected())

    assert rejected.value.reason == "ledger_exists"
    assert paths["ledger"].read_bytes() == foreign


def test_symlinked_root_ancestor_is_rejected_before_side_effects(tmp_path):
    from tools.memory_transaction import MemoryTransactionRejected, _initialize_memory_ledger

    real_parent = tmp_path / "real"
    root = real_parent / "hermes"
    paths = _seed(root)
    alias_parent = tmp_path / "alias"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    alias_root = alias_parent / "hermes"

    with pytest.raises(MemoryTransactionRejected) as rejected:
        _initialize_memory_ledger(alias_root, expected_sha256=_expected())

    assert rejected.value.reason == "unsafe_path"
    assert not paths["ledger"].exists()


def test_schema_paths_are_canonical_posix_strings():
    from tools import memory_transaction as transaction

    ledger = json.loads(transaction._ledger_bytes(0, _expected()))
    assert ledger["stores"]["memory"]["path"] == "memories/MEMORY.md"
    assert ledger["stores"]["user"]["path"] == "memories/USER.md"
    assert all("\\" not in store["path"] for store in ledger["stores"].values())


def test_state_parent_fsync_is_retried_after_uncertain_directory_creation(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    _seed(root)
    real_fsync = transaction._fsync_directory

    def fail_root(path):
        if path == root:
            raise OSError("root fsync uncertain")
        return real_fsync(path)

    with mock.patch.object(transaction, "_fsync_directory", side_effect=fail_root):
        with pytest.raises(OSError):
            transaction._initialize_memory_ledger(root, expected_sha256=_expected())

    assert (root / "state").is_dir()
    root_fsyncs = []

    def record_root(path):
        if path == root:
            root_fsyncs.append(path)
        return real_fsync(path)

    with mock.patch.object(transaction, "_fsync_directory", side_effect=record_root):
        transaction._initialize_memory_ledger(root, expected_sha256=_expected())

    assert root_fsyncs


def test_recovery_rechecks_unchanged_store_before_journal_cleanup(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    _seed(root)
    _adopt(root)
    paths = _leave_prepared(root, {"memory": "m1"})
    _set_journal_after_state(paths, frozenset({"memory"}))
    real_write = transaction._durable_write

    def drift_after_ledger_write(path, data):
        real_write(path, data)
        if path == paths["ledger"]:
            paths["user"].write_text("foreign", encoding="utf-8")

    with mock.patch.object(
        transaction, "_durable_write", side_effect=drift_after_ledger_write
    ):
        with pytest.raises(transaction.MemoryCommitUnknown):
            transaction._recover_memory_transaction(root)

    assert paths["journal"].exists()
    assert paths["user"].read_text() == "foreign"


def test_windows_reparse_point_is_classified_as_redirecting_path(tmp_path):
    from tools import memory_transaction as transaction

    metadata = SimpleNamespace(st_file_attributes=0x400)
    with mock.patch.object(Path, "is_symlink", return_value=False), mock.patch.object(
        transaction.os, "name", "nt"
    ), mock.patch.object(transaction.os, "lstat", return_value=metadata):
        assert transaction._is_redirecting_path(tmp_path)


@pytest.mark.parametrize("unsupported_os", ["nt", "java"])
def test_unsupported_platform_fails_closed_before_state_side_effects(
    tmp_path, unsupported_os
):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    with mock.patch.object(transaction.os, "name", unsupported_os):
        with pytest.raises(transaction.MemoryTransactionRejected) as rejected:
            transaction._initialize_memory_ledger(
                root, expected_sha256=_expected()
            )

    assert rejected.value.reason == "unsupported_platform"
    assert not (root / "state").exists()
    assert not paths["ledger"].exists()


def test_missing_posix_lock_backend_fails_closed_before_state_side_effects(tmp_path):
    from tools import memory_transaction as transaction

    root = tmp_path / "hermes"
    paths = _seed(root)
    with mock.patch.object(transaction, "fcntl", None):
        with pytest.raises(transaction.MemoryTransactionRejected) as rejected:
            transaction._initialize_memory_ledger(
                root, expected_sha256=_expected()
            )

    assert rejected.value.reason == "unsupported_platform"
    assert not (root / "state").exists()
    assert not paths["ledger"].exists()
