"""Session listing/rich rows, export, and import (portability) for SessionDB.

Mixin contract: this is a plain mixin class consumed by
``hermes_state.SessionDB``. It defines no ``__init__`` and no state of its
own; methods access the host's attributes (``self._conn``, ``self.db_path``,
``self._execute_write`` and other SessionDB methods) established by
``SessionDB.__init__``. It must never import hermes_state (cycle) — shared
module-level constants live in hermes_state_common.
"""

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import stat
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


class SessionImportPlan(dict):
    """Bounded, content-free metadata for one validated import."""


class _ImportBackupSnapshotChanged(RuntimeError):
    """A foreign writer committed between backup completion and write lock."""


_PORTABLE_SESSION_FIELDS = {
    "id", "source", "user_id", "model", "model_config", "system_prompt",
    "parent_session_id", "started_at", "ended_at", "end_reason", "input_tokens",
    "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "cwd", "git_branch", "git_repo_root", "billing_provider", "billing_base_url",
    "billing_mode", "estimated_cost_usd", "actual_cost_usd", "cost_status",
    "cost_source", "pricing_version", "title", "api_call_count", "archived", "messages",
}
_PORTABLE_MESSAGE_FIELDS = {
    "role", "content", "tool_call_id", "tool_calls", "tool_name", "effect_disposition",
    "timestamp", "token_count", "finish_reason", "reasoning", "reasoning_content",
    "reasoning_details", "codex_reasoning_items", "codex_message_items",
    "platform_message_id", "message_id", "observed", "api_content", "display_kind",
    "display_metadata",
}


def semantic_session_projection(record: Dict[str, Any], template: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Canonical durable projection shared by source and transactional re-export."""
    shape = template if template is not None else record

    def json_value(value):
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    projected = {}
    for key in (_PORTABLE_SESSION_FIELDS - {"id", "messages"}) & set(shape):
        value = record.get(key)
        if key == "model_config":
            value = json_value(value)
        elif key == "archived":
            value = bool(value)
        projected[key] = value
    projected["messages"] = []
    source_messages = shape.get("messages") or []
    actual_messages = record.get("messages") or []
    for index, source_message in enumerate(source_messages):
        actual = actual_messages[index] if index < len(actual_messages) else {}
        item = {}
        for key in (_PORTABLE_MESSAGE_FIELDS - {"message_id"}) & set(source_message):
            value = actual.get(key)
            if key in {"tool_calls", "display_metadata", "reasoning_details", "codex_reasoning_items", "codex_message_items"}:
                value = json_value(value)
                if value in ([], {}):
                    value = None
            elif key == "observed":
                value = bool(value)
            item[key] = value
        if "message_id" in source_message and "platform_message_id" not in source_message:
            item["platform_message_id"] = actual.get("platform_message_id") or actual.get("message_id")
        projected["messages"].append(item)
    return projected


from agent.skill_commands import SKILL_SCAFFOLD_SQL_LIKE
from hermes_state_common import (
    FTS_CJK_STALE_KEY,
    SCHEMA_SQL,
    _PREVIEW_RAW_SELECT,
    _shape_preview,
    _sql_session_last_active,
    is_safe_session_id,
)

# Moved methods logged under the "hermes_state" logger before the split;
# keep that logger identity so log filtering/capture behavior is unchanged.
logger = logging.getLogger("hermes_state")


class SessionPortabilityMixin:
    """See module docstring — mixin for SessionDB (Port cluster)."""

    @classmethod
    def _compact_session_cols(cls) -> str:
        """SELECT list for compact_rows: every ``sessions`` column declared in
        SCHEMA_SQL except prompt storage internals, aliased with the ``s``
        prefix used by list_sessions_rich/_get_session_rich_row queries."""
        if cls._session_compact_cols_sql is None:
            declared = cls._parse_schema_columns(SCHEMA_SQL)["sessions"]
            cls._session_compact_cols_sql = ", ".join(
                f"s.{name}" for name in declared
                if name not in cls._SESSION_COMPACT_EXCLUDED
            )
        return cls._session_compact_cols_sql

    def distinct_session_cwds(self, include_archived: bool = False) -> List[Dict[str, Any]]:
        """Distinct non-empty session cwds with usage stats, for repo discovery.

        Aggregates across ALL session history (not a single page), so the desktop
        can surface every git repo the user has worked in — not just the repos
        that happen to be in the currently-loaded recents. Children/branches
        count: a worktree session is still a real workspace signal.
        """
        where = "cwd IS NOT NULL AND TRIM(cwd) != ''"
        if not include_archived:
            where += " AND archived = 0"
        with self._lock:
            rows = self._conn.execute(
                "SELECT cwd AS cwd, COUNT(*) AS sessions, "
                "MAX(COALESCE(ended_at, started_at, 0)) AS last_active "
                f"FROM sessions WHERE {where} GROUP BY cwd"
            ).fetchall()
        return [
            {
                "cwd": r["cwd"],
                "sessions": int(r["sessions"] or 0),
                "last_active": float(r["last_active"] or 0),
            }
            for r in rows
        ]

    def list_cron_job_runs(
        self,
        job_id: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List the run sessions produced by a single cron job, newest first.

        Cron runs are flat, independent sessions whose id is
        ``cron_{job_id}_{timestamp}`` (see ``cron/scheduler.run_job``). They are
        never compression roots and never branch, so this deliberately skips the
        ``list_sessions_rich`` recursive compression-chain CTE / leading-wildcard
        ``id_query`` path — that path seeds from *every* ``source='cron'`` row in
        the DB and only filters to one job's runs after the scan, so it scales
        with the whole cron pile (a heavy history makes the desktop run-history
        endpoint time out before it eventually populates).

        Instead this binds to one job with a ``[prefix, prefix_hi)`` range over
        the id (an index range scan, not a ``%...%`` substring), filters
        ``source='cron'``, and orders by ``started_at DESC``. Work scales with
        the requested window, not the total cron history.

        Returns the same enriched row shape as ``list_sessions_rich`` (adds
        ``preview`` + ``last_active``) so callers can reuse it.
        """
        prefix = f"cron_{job_id}_"
        # Half-open upper bound for an index range scan: increment the final
        # byte of the prefix so the range covers exactly the ids that start
        # with ``prefix`` and nothing else. ``prefix`` always ends in '_', but
        # compute it generically rather than hardcoding the successor char.
        prefix_hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)

        query = f"""
            SELECT s.*,
                COALESCE(sp.prompt, s.system_prompt) AS _system_prompt_resolved,
                COALESCE(
                    (SELECT {_PREVIEW_RAW_SELECT}
                     FROM messages m
                     WHERE m.session_id = s.id AND m.role = 'user' AND m.content IS NOT NULL
                     ORDER BY m.timestamp, m.id LIMIT 1),
                    ''
                ) AS _preview_raw,
                {_sql_session_last_active("s")} AS last_active
            FROM sessions s
            LEFT JOIN system_prompts sp ON sp.hash = s.system_prompt_hash
            WHERE s.source = 'cron' AND s.id >= ? AND s.id < ?
            ORDER BY s.started_at DESC, s.id DESC
            LIMIT ? OFFSET ?
        """
        with self._lock:
            cursor = self._conn.execute(query, (prefix, prefix_hi, limit, offset))
            rows = cursor.fetchall()

        runs: List[Dict[str, Any]] = []
        for row in rows:
            s = self._session_row_dict(row)
            s["preview"] = _shape_preview(s.pop("_preview_raw", ""))
            runs.append(s)
        return runs

    def _get_session_rich_row(self, session_id: str, compact_rows: bool = False) -> Optional[Dict[str, Any]]:
        """Fetch a single session with the same enriched columns as
        ``list_sessions_rich`` (preview + last_active). Returns None if the
        session doesn't exist.

        Pass ``compact_rows=True`` to omit the ``system_prompt`` blob (see
        ``list_sessions_rich`` for details).

        Thin wrapper over ``_get_session_rich_rows_batch`` so the enriched
        SELECT lives in exactly one place.
        """
        return self._get_session_rich_rows_batch(
            [session_id], compact_rows=compact_rows
        ).get(session_id)

    def _get_session_rich_rows_batch(
        self, session_ids, compact_rows: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """Fetch multiple sessions with the same enriched columns as
        ``_get_session_rich_row``, in a single query.

        Used by ``list_sessions_rich``'s compression-tip projection to resolve
        every tip row for a page in one round trip instead of one query per
        compression-root row. Returns a dict keyed by session id; ids that
        don't exist are simply absent from the result (same as
        ``_get_session_rich_row`` returning ``None`` for them).
        """
        ids = [sid for sid in session_ids if sid]
        if not ids:
            return {}
        # Old SQLite builds cap bound variables at 999
        # (SQLITE_MAX_VARIABLE_NUMBER); large pages (limit=10000 callers
        # exist) could exceed it. Chunk the IN list so the helper is safe at
        # any page size — this is the single choke point for the enriched
        # multi-row fetch, so the bound lives here, not at call sites.
        _CHUNK = 900
        if len(ids) > _CHUNK:
            result: Dict[str, Dict[str, Any]] = {}
            for start in range(0, len(ids), _CHUNK):
                result.update(
                    self._get_session_rich_rows_batch(
                        ids[start:start + _CHUNK], compact_rows=compact_rows
                    )
                )
            return result
        # Same read-your-writes guarantee as list_sessions_rich.
        self.flush_token_counts()
        _sel = self._compact_session_cols() if compact_rows else "s.*"
        placeholders = ",".join("?" for _ in ids)
        prompt_select = (
            "" if compact_rows
            else ", COALESCE(sp.prompt, s.system_prompt) AS _system_prompt_resolved"
        )
        prompt_join = (
            "" if compact_rows
            else "LEFT JOIN system_prompts sp ON sp.hash = s.system_prompt_hash"
        )
        query = f"""
            SELECT {_sel}{prompt_select},
                COALESCE(
                    (SELECT {_PREVIEW_RAW_SELECT}
                     FROM messages m
                     WHERE m.session_id = s.id AND m.role = 'user' AND m.content IS NOT NULL
                     ORDER BY m.timestamp, m.id LIMIT 1),
                    ''
                ) AS _preview_raw,
                {_sql_session_last_active("s")} AS last_active
            FROM sessions s
            {prompt_join}
            WHERE s.id IN ({placeholders})
        """
        with self._lock:
            cursor = self._conn.execute(query, ids)
            rows = cursor.fetchall()
        result: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            s = self._session_row_dict(row)
            s["preview"] = _shape_preview(s.pop("_preview_raw", ""))
            result[s["id"]] = s
        return result

    def get_session_rich_row(self, session_id: str, compact_rows: bool = False) -> Optional[Dict[str, Any]]:
        """Public wrapper for :meth:`_get_session_rich_row`.

        Exposes the single-session enriched row (same columns as
        ``list_sessions_rich``: preview + last_active) for callers outside
        this module, e.g. the web server's session-search hydration.
        """
        return self._get_session_rich_row(session_id, compact_rows=compact_rows)

    def list_skill_scaffolded_sessions(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Titled sessions whose first user turn was a ``/skill`` invocation.

        Those titles were generated from the expanded message, which embeds the
        whole skill body — so they describe the skill rather than the request.
        Returns ``id``, ``title``, and the full first-turn ``content`` so a
        caller can re-derive what the user typed. Newest first.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, m.content
                FROM sessions s
                JOIN messages m ON m.id = (
                    SELECT m2.id FROM messages m2
                    WHERE m2.session_id = s.id AND m2.role = 'user'
                      AND m2.content IS NOT NULL
                    ORDER BY m2.timestamp, m2.id LIMIT 1
                )
                WHERE s.title IS NOT NULL AND m.content LIKE ?
                ORDER BY s.started_at DESC
                LIMIT ?
                """,
                (SKILL_SCAFFOLD_SQL_LIKE, int(limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_first_assistant_text(self, session_id: str) -> str:
        """The session's first assistant reply as plain text ('' when none).

        Pairs with :meth:`list_skill_scaffolded_sessions` so a re-title can feed
        the titler the same (request, reply) shape the live path uses.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT content FROM messages "
                "WHERE session_id = ? AND role = 'assistant' AND content IS NOT NULL "
                "ORDER BY timestamp, id LIMIT 1",
                (session_id,),
            ).fetchone()
        if not row:
            return ""
        decoded = self._decode_content(row["content"])
        return decoded if isinstance(decoded, str) else ""

    def export_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Export a single session with all its messages as a dict."""
        session = self.get_session(session_id)
        if not session:
            return None
        messages = self.get_messages(session_id)
        return {**session, "messages": messages}

    def export_session_lineage(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Export a compression lineage as one logical session dict."""
        lineage_ids = self.get_compression_lineage(session_id)
        if not lineage_ids:
            return None
        segments = []
        for sid in lineage_ids:
            segment = self.export_session(sid)
            if segment:
                segments.append(segment)
        if not segments:
            return None
        base = dict(segments[-1])
        total_messages = sum(len(seg.get("messages") or []) for seg in segments)
        base["segments"] = segments
        base["lineage_session_ids"] = [seg["id"] for seg in segments]
        base["message_count"] = total_messages
        base["messages"] = [msg for seg in segments for msg in (seg.get("messages") or [])]
        return base

    def export_all(self, source: str = None) -> List[Dict[str, Any]]:
        """
        Export all sessions (with messages) as a list of dicts.
        Suitable for writing to a JSONL file for backup/analysis.
        """
        sessions = self.search_sessions(source=source, limit=100000)
        results = []
        for session in sessions:
            messages = self.get_messages(session["id"])
            results.append({**session, "messages": messages})
        return results

    @staticmethod
    def _import_text_or_none(value: Any, field: str) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        raise ValueError(f"{field} must be a string")

    @staticmethod
    def _import_json_object_or_none(value: Any, field: str) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{field} must be valid JSON") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"{field} must be a JSON object")
            return value
        if not isinstance(value, dict):
            raise ValueError(f"{field} must be a JSON object")
        try:
            return json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be JSON serializable") from exc

    @staticmethod
    def _float_or_none(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _import_int_or_none(value: Any, field: str) -> Optional[int]:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be an integer") from exc

    @staticmethod
    def _int_or_default(value: Any, default: int = 0) -> int:
        if value is None:
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _reasoning_json_value(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value

    @staticmethod
    def _import_error(index: int, session_id: str, error: str) -> Dict[str, Any]:
        item: Dict[str, Any] = {"index": index, "error": error}
        if session_id:
            item["session_id"] = session_id
        return item

    def plan_session_import(
        self,
        sessions: List[Dict[str, Any]],
        *,
        on_conflict: str = "skip",
        missing_parent: str = "detach",
        _return_normalized: bool = False,
    ) -> SessionImportPlan:
        """Validate an import fully and return a bounded, content-free plan."""
        if on_conflict not in {"error", "skip"}:
            raise ValueError("on_conflict must be 'error' or 'skip'")
        if missing_parent not in {"error", "detach"}:
            raise ValueError("missing_parent must be 'error' or 'detach'")
        if not isinstance(sessions, list):
            raise ValueError("sessions must be a list")
        if len(sessions) > self._IMPORT_MAX_SESSIONS:
            raise ValueError(
                f"sessions must contain at most {self._IMPORT_MAX_SESSIONS} entries"
            )

        normalized = []
        errors = []
        seen_ids = set()
        total_messages = 0
        total_bytes = 0
        session_text_fields = (
            "source", "user_id", "model", "system_prompt", "end_reason", "cwd",
            "git_branch", "git_repo_root", "billing_provider", "billing_base_url",
            "billing_mode", "cost_status", "cost_source", "pricing_version", "title",
        )
        message_text_fields = (
            "role", "tool_call_id", "tool_name", "effect_disposition", "finish_reason",
            "reasoning", "reasoning_content", "platform_message_id", "message_id",
            "api_content", "display_kind",
        )
        session_float_fields = (
            "started_at", "ended_at", "estimated_cost_usd", "actual_cost_usd",
        )
        session_int_fields = (
            "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
            "reasoning_tokens", "api_call_count",
        )

        for index, raw in enumerate(sessions):
            if not isinstance(raw, dict):
                errors.append(self._import_error(index, "", "session must be an object"))
                continue
            session_id = raw.get("id")
            if session_id is None or session_id == "":
                errors.append(self._import_error(index, "", "session id is required"))
                continue
            if not is_safe_session_id(session_id):
                errors.append(self._import_error(index, "", "session id has an invalid safe form"))
                continue
            if session_id in seen_ids:
                errors.append(self._import_error(index, session_id, "duplicate session id"))
                continue
            seen_ids.add(session_id)
            messages = raw.get("messages", [])
            if messages is None:
                messages = []
            if not isinstance(messages, list):
                errors.append(self._import_error(index, session_id, "messages must be a list"))
                continue
            if len(messages) > self._IMPORT_MAX_MESSAGES_PER_SESSION:
                errors.append(self._import_error(index, session_id, "messages exceeds the per-session import limit"))
                continue
            if any(not isinstance(message, dict) for message in messages):
                errors.append(self._import_error(index, session_id, "messages must contain only objects"))
                continue
            try:
                session_bytes = len(json.dumps(raw, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            except (TypeError, ValueError):
                errors.append(self._import_error(index, session_id, "session must be JSON serializable"))
                continue
            if session_bytes > self._IMPORT_MAX_SESSION_BYTES:
                errors.append(self._import_error(index, session_id, "session exceeds the import size limit"))
                continue
            total_bytes += session_bytes
            if total_bytes > self._IMPORT_MAX_TOTAL_BYTES:
                errors.append(self._import_error(index, session_id, "import exceeds the total size limit"))
                continue

            try:
                clean_session = dict(raw)
                clean_session["model_config"] = self._import_json_object_or_none(raw.get("model_config"), "model_config")
                parent = raw.get("parent_session_id")
                clean_session["parent_session_id"] = self._import_text_or_none(parent, "parent_session_id")
                if parent is not None and not is_safe_session_id(parent):
                    raise ValueError("parent_session_id has an invalid safe form")
                for field in session_text_fields:
                    clean_session[field] = self._import_text_or_none(raw.get(field), field)
                for field in session_float_fields:
                    value = raw.get(field)
                    if value is None:
                        clean_session[field] = None
                        continue
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"{field} must be a finite number")
                    try:
                        converted = float(value)
                    except OverflowError as exc:
                        raise ValueError(f"{field} must be a finite number") from exc
                    if not math.isfinite(converted):
                        raise ValueError(f"{field} must be a finite number")
                    clean_session[field] = converted
                for field in session_int_fields:
                    value = raw.get(field)
                    if (
                        value is not None
                        and (
                            isinstance(value, bool)
                            or not isinstance(value, int)
                            or not -(2**63) <= value < 2**63
                        )
                    ):
                        raise ValueError(f"{field} must be a signed 64-bit integer")
                    clean_session[field] = value
                archived = raw.get("archived", 0)
                if not isinstance(archived, (bool, int)) or archived not in (0, 1):
                    raise ValueError("archived must be a boolean")
                clean_session["archived"] = bool(archived)

                clean_messages = []
                for message_index, message in enumerate(messages):
                    clean = dict(message)
                    role = clean.get("role")
                    prefix = f"messages[{message_index}]"
                    if role not in {"system", "user", "assistant", "tool"}:
                        raise ValueError(f"{prefix}.role has an invalid value")
                    content = clean.get("content")
                    if content is not None and not isinstance(content, (str, list, dict)):
                        raise ValueError(f"{prefix}.content must be text, structured JSON, or null")
                    tool_calls = clean.get("tool_calls")
                    if isinstance(tool_calls, str):
                        try:
                            tool_calls = json.loads(tool_calls)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"{prefix}.tool_calls must be valid JSON") from exc
                    if tool_calls is not None and not isinstance(tool_calls, list):
                        raise ValueError(f"{prefix}.tool_calls must be a list or null")
                    clean["tool_calls"] = tool_calls
                    observed = clean.get("observed", False)
                    if not isinstance(observed, (bool, int)) or observed not in (0, 1):
                        raise ValueError(f"{prefix}.observed must be a boolean")
                    clean["observed"] = bool(observed)
                    metadata = clean.get("display_metadata")
                    if isinstance(metadata, str):
                        try:
                            metadata = json.loads(metadata)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"{prefix}.display_metadata must be valid JSON") from exc
                    if metadata is not None and not isinstance(metadata, dict):
                        raise ValueError(f"{prefix}.display_metadata must be an object or null")
                    clean["display_metadata"] = metadata
                    for field in ("reasoning_details", "codex_reasoning_items", "codex_message_items"):
                        value = clean.get(field)
                        if isinstance(value, str):
                            try:
                                value = json.loads(value)
                            except json.JSONDecodeError as exc:
                                raise ValueError(f"{prefix}.{field} must be valid JSON") from exc
                        expected_types = (list, dict) if field == "reasoning_details" else (list,)
                        if value is not None and not isinstance(value, expected_types):
                            raise ValueError(f"{prefix}.{field} has an invalid type")
                        if role != "assistant" and value not in (None, [], {}):
                            raise ValueError(f"{prefix}.{field} is only valid for assistant messages")
                        clean[field] = value
                    for field in message_text_fields:
                        if field != "role":
                            clean[field] = self._import_text_or_none(clean.get(field), f"messages[{message_index}].{field}")
                    for field in ("timestamp",):
                        value = clean.get(field)
                        if value is None:
                            continue
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            raise ValueError(
                                f"messages[{message_index}].{field} must be a finite number"
                            )
                        try:
                            converted = float(value)
                        except OverflowError as exc:
                            raise ValueError(
                                f"messages[{message_index}].{field} must be a finite number"
                            ) from exc
                        if not math.isfinite(converted):
                            raise ValueError(
                                f"messages[{message_index}].{field} must be a finite number"
                            )
                        clean[field] = converted
                    value = clean.get("token_count")
                    if (
                        value is not None
                        and (
                            isinstance(value, bool)
                            or not isinstance(value, int)
                            or not -(2**63) <= value < 2**63
                        )
                    ):
                        raise ValueError(
                            f"messages[{message_index}].token_count must be a signed 64-bit integer"
                        )
                    clean_messages.append(clean)
            except ValueError as exc:
                errors.append(self._import_error(index, session_id, str(exc)))
                continue

            total_messages += len(clean_messages)
            if total_messages > self._IMPORT_MAX_TOTAL_MESSAGES:
                errors.append(self._import_error(index, session_id, "messages exceeds the total import limit"))
                continue
            normalized.append({"index": index, "session": clean_session, "messages": clean_messages, "bytes": session_bytes})

        requested_ids = [item["session"]["id"] for item in normalized]
        with self._lock:
            existing_ids = {
                row[0] for row in self._conn.execute(
                    f"SELECT id FROM sessions WHERE id IN ({','.join('?' for _ in requested_ids)})",
                    requested_ids,
                ).fetchall()
            } if requested_ids else set()
        conflicting_ids = [sid for sid in requested_ids if sid in existing_ids]
        if conflicting_ids and on_conflict == "error":
            errors.append({"index": requested_ids.index(conflicting_ids[0]), "session_id": conflicting_ids[0], "error": "session id already exists"})
        skipped_ids = conflicting_ids if on_conflict == "skip" else []
        imported_ids = [sid for sid in requested_ids if sid not in set(skipped_ids)]
        imported_set = set(imported_ids)

        parent_attachments = {}
        detached_ids = []
        parent_by_child = {}
        for item in normalized:
            sid = item["session"]["id"]
            if sid not in imported_set:
                continue
            parent = item["session"].get("parent_session_id")
            if not parent:
                continue
            with self._lock:
                target_parent_exists = self._conn.execute("SELECT 1 FROM sessions WHERE id = ?", (parent,)).fetchone() is not None
            if parent in imported_set or target_parent_exists:
                parent_by_child[sid] = parent
                parent_attachments[sid] = parent
            elif missing_parent == "detach":
                detached_ids.append(sid)
            else:
                errors.append({"index": item["index"], "session_id": sid, "error": "missing parent session"})

        def has_cycle(child):
            seen = {child}
            current = parent_by_child.get(child)
            while current:
                if current in seen:
                    return True
                seen.add(current)
                if current in parent_by_child:
                    current = parent_by_child[current]
                    continue
                with self._lock:
                    row = self._conn.execute("SELECT parent_session_id FROM sessions WHERE id = ?", (current,)).fetchone()
                current = row[0] if row else None
            return False

        for sid in imported_ids:
            if sid in parent_by_child and has_cycle(sid):
                errors.append({"index": requested_ids.index(sid), "session_id": sid, "error": "parent cycle detected"})
                break

        public = {
            "ok": not errors,
            "requested_ids": requested_ids,
            "imported_ids": imported_ids if not errors else [],
            "skipped_ids": skipped_ids,
            "conflicting_ids": conflicting_ids,
            "message_counts": {item["session"]["id"]: len(item["messages"]) for item in normalized},
            "parent_attachments": parent_attachments,
            "detached_ids": detached_ids,
            "total_sessions": len(requested_ids),
            "total_messages": total_messages,
            "requested_messages": total_messages,
            "imported_messages": sum(
                len(item["messages"])
                for item in normalized
                if item["session"]["id"] in imported_set
            ),
            "total_bytes": total_bytes,
            "errors": errors,
            "on_conflict": on_conflict,
            "missing_parent": missing_parent,
        }
        public_plan = SessionImportPlan(public)
        if _return_normalized:
            return public_plan, normalized
        return public_plan

    def _verify_session_import_postconditions(self, conn, plan):
        imported_ids = plan["imported_ids"]
        if imported_ids:
            stored_ids = {
                row[0]
                for row in conn.execute(
                    f"SELECT id FROM sessions WHERE id IN ({','.join('?' for _ in imported_ids)})",
                    imported_ids,
                ).fetchall()
            }
            if stored_ids != set(imported_ids):
                raise sqlite3.IntegrityError("import postcondition: imported ID set differs")
        for sid in imported_ids:
            expected = plan["message_counts"][sid]
            row = conn.execute(
                "SELECT message_count, tool_call_count, parent_session_id FROM sessions WHERE id = ?", (sid,)
            ).fetchone()
            if row is None:
                raise sqlite3.IntegrityError(f"import postcondition: missing session {sid}")
            counts = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN tool_calls IS NOT NULL THEN json_array_length(tool_calls) ELSE 0 END), 0) FROM messages WHERE session_id = ?", (sid,)
            ).fetchone()
            if counts[0] != expected or row[0] != expected or row[1] != counts[1]:
                raise sqlite3.IntegrityError(f"import postcondition: message counters differ for {sid}")
            if row[2] != plan["parent_attachments"].get(sid):
                raise sqlite3.IntegrityError(f"import postcondition: parent differs for {sid}")
            message_rows = conn.execute(
                "SELECT id, role, content, tool_name, tool_calls FROM messages "
                "WHERE session_id = ? ORDER BY id",
                (sid,),
            ).fetchall()
            trigram_schema = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts_trigram'"
            ).fetchone()
            legacy_fts = bool(
                trigram_schema
                and "messages_fts_trigram_src" not in str(trigram_schema[0] or "")
            )
            cjk_stale = conn.execute(
                "SELECT 1 FROM state_meta WHERE key = ?", (FTS_CJK_STALE_KEY,)
            ).fetchone() is not None
            index_specs = [("messages_fts", message_rows)]
            if getattr(self, "_trigram_available", False):
                index_specs.append(
                    (
                        "messages_fts_trigram",
                        message_rows if legacy_fts else [m for m in message_rows if m[1] != "tool"],
                    )
                )
            if getattr(self, "_fts_cjk_available", False) and not cjk_stale:
                index_specs.append(
                    ("messages_fts_cjk", [m for m in message_rows if m[1] != "tool"])
                )

            for table, applicable in index_specs:
                expected_mids = {message[0] for message in applicable}
                actual_mids = {
                    message[0]
                    for message in message_rows
                    if conn.execute(f"SELECT 1 FROM {table}_docsize WHERE id = ?", (message[0],)).fetchone()
                }
                if actual_mids != expected_mids:
                    raise sqlite3.IntegrityError(f"import postcondition: {table} coverage differs for {sid}")

                searchable_values = [
                    str(value)
                    for message in applicable
                    for value in message[2:]
                    if value not in (None, "")
                ]
                candidates: List[str] = []
                if table == "messages_fts":
                    candidates = re.findall(r"\w+", " ".join(searchable_values), flags=re.UNICODE)
                elif table == "messages_fts_trigram":
                    candidates = [value[index:index + 3] for value in searchable_values for index in range(max(0, len(value) - 2))]
                else:
                    candidates = re.findall(r"[\w\u3400-\u9fff]+", " ".join(searchable_values), flags=re.UNICODE)
                    candidates.extend(
                        character
                        for value in searchable_values
                        for character in value
                        if "\u3400" <= character <= "\u9fff"
                    )
                if searchable_values and candidates:
                    matched = None
                    for candidate in candidates[:32]:
                        query = '"' + candidate.replace('"', '""') + '"'
                        matched = conn.execute(
                            f"SELECT 1 FROM {table} JOIN messages m ON m.id = {table}.rowid "
                            f"WHERE m.session_id = ? AND {table} MATCH ? LIMIT 1",
                            (sid, query),
                        ).fetchone()
                        if matched:
                            break
                    if not matched:
                        raise sqlite3.IntegrityError(
                            f"import postcondition: {table} MATCH witness failed for {sid}"
                        )
        if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise sqlite3.IntegrityError("import postcondition: foreign key check failed")

    def import_sessions(
        self,
        sessions: List[Dict[str, Any]],
        *,
        on_conflict: str = "skip",
        missing_parent: str = "detach",
        plan: Optional[SessionImportPlan] = None,
        create_backup: bool = False,
        backup_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Import portable sessions atomically; legacy defaults remain skip/detach."""
        execution_plan, normalized = self.plan_session_import(
            sessions,
            on_conflict=plan["on_conflict"] if plan is not None else on_conflict,
            missing_parent=plan["missing_parent"] if plan is not None else missing_parent,
            _return_normalized=True,
        )
        if plan is not None and dict(execution_plan) != dict(plan):
            raise ValueError("session import plan changed before execution")
        plan = execution_plan
        if not plan["ok"]:
            return {
                "ok": False, "imported": 0, "skipped": len(plan["skipped_ids"]),
                "detached": len(plan["detached_ids"]), "imported_ids": [],
                "skipped_ids": plan["skipped_ids"], "detached_ids": plan["detached_ids"],
                "errors": plan["errors"],
            }
        normalized_by_id = {item["session"]["id"]: item for item in normalized}
        source_by_id = {item["id"]: item for item in sessions if isinstance(item, dict) and "id" in item}

        backup_holder: Dict[str, Any] = {}
        backup_data_version: Optional[int] = None

        def _discard_prepared_backup() -> None:
            path_value = backup_holder.get("path")
            backup_holder.clear()
            if not path_value:
                return
            path = Path(path_value)
            try:
                path.unlink()
            except FileNotFoundError:
                return
            directory_fd = os.open(
                path.parent,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)

        def _prepare_backup(conn) -> None:
            nonlocal backup_data_version
            if backup_holder:
                _discard_prepared_backup()
            backup_holder.update(
                self._create_verified_backup_from_connection(conn, backup_dir)
            )
            backup_data_version = conn.execute("PRAGMA data_version").fetchone()[0]

        def _do(conn):
            if create_backup:
                current_data_version = conn.execute("PRAGMA data_version").fetchone()[0]
                if current_data_version != backup_data_version:
                    raise _ImportBackupSnapshotChanged(
                        "database changed after backup and before import transaction"
                    )
            imported_ids = []
            for sid in plan["imported_ids"]:
                item = normalized_by_id[sid]
                raw, messages = item["session"], item["messages"]
                system_prompt_hash = self._store_system_prompt(conn, raw.get("system_prompt"))
                conn.execute(
                    """INSERT INTO sessions (
                       id, source, user_id, model, model_config, system_prompt, system_prompt_hash,
                       parent_session_id, started_at, ended_at, end_reason, message_count,
                       tool_call_count, input_tokens, output_tokens, cache_read_tokens,
                       cache_write_tokens, reasoning_tokens, cwd, git_branch, git_repo_root,
                       billing_provider, billing_base_url, billing_mode, estimated_cost_usd,
                       actual_cost_usd, cost_status, cost_source, pricing_version, title,
                       api_call_count, archived)
                       VALUES (:id, :source, :user_id, :model, :model_config, NULL,
                       :system_prompt_hash, NULL, :started_at, :ended_at, :end_reason, 0, 0,
                       :input_tokens, :output_tokens, :cache_read_tokens, :cache_write_tokens,
                       :reasoning_tokens, :cwd, :git_branch, :git_repo_root, :billing_provider,
                       :billing_base_url, :billing_mode, :estimated_cost_usd, :actual_cost_usd,
                       :cost_status, :cost_source, :pricing_version, :title, :api_call_count,
                       :archived)""",
                    {
                        "id": sid, "source": raw.get("source") or "import",
                        "user_id": raw.get("user_id"), "model": raw.get("model"),
                        "model_config": raw.get("model_config"), "system_prompt_hash": system_prompt_hash,
                        "started_at": raw.get("started_at") if raw.get("started_at") is not None else time.time(),
                        "ended_at": raw.get("ended_at"), "end_reason": raw.get("end_reason"),
                        "input_tokens": raw.get("input_tokens") or 0, "output_tokens": raw.get("output_tokens") or 0,
                        "cache_read_tokens": raw.get("cache_read_tokens") or 0,
                        "cache_write_tokens": raw.get("cache_write_tokens") or 0,
                        "reasoning_tokens": raw.get("reasoning_tokens") or 0, "cwd": raw.get("cwd"),
                        "git_branch": raw.get("git_branch"), "git_repo_root": raw.get("git_repo_root"),
                        "billing_provider": raw.get("billing_provider"), "billing_base_url": raw.get("billing_base_url"),
                        "billing_mode": raw.get("billing_mode"), "estimated_cost_usd": raw.get("estimated_cost_usd"),
                        "actual_cost_usd": raw.get("actual_cost_usd"), "cost_status": raw.get("cost_status"),
                        "cost_source": raw.get("cost_source"), "pricing_version": raw.get("pricing_version"),
                        "title": raw.get("title"), "api_call_count": raw.get("api_call_count") or 0,
                        "archived": 1 if raw.get("archived") else 0,
                    },
                )
                sanitized = []
                for message in messages:
                    clean = dict(message)
                    for key in ("reasoning_details", "codex_reasoning_items", "codex_message_items"):
                        clean[key] = self._reasoning_json_value(clean.get(key))
                    sanitized.append(clean)
                count, tool_count = self._insert_message_rows(conn, sid, sanitized)
                conn.execute("UPDATE sessions SET message_count = ?, tool_call_count = ? WHERE id = ?", (count, tool_count, sid))
                imported_ids.append(sid)
            for child, parent in plan["parent_attachments"].items():
                conn.execute("UPDATE sessions SET parent_session_id = ? WHERE id = ?", (parent, child))
            self._verify_session_import_postconditions(conn, plan)
            for sid in imported_ids:
                source = dict(source_by_id[sid])
                if sid in plan["detached_ids"]:
                    source["parent_session_id"] = None
                session_row = conn.execute(
                    "SELECT s.*, COALESCE(sp.prompt, s.system_prompt) AS _system_prompt_resolved "
                    "FROM sessions s LEFT JOIN system_prompts sp ON sp.hash = s.system_prompt_hash "
                    "WHERE s.id = ?",
                    (sid,),
                ).fetchone()
                exported = self._session_row_dict(session_row) if session_row else None
                if exported is not None:
                    exported_messages = []
                    for message_row in conn.execute(
                        "SELECT * FROM messages WHERE session_id = ? AND active = 1 ORDER BY id",
                        (sid,),
                    ).fetchall():
                        message = dict(message_row)
                        message["content"] = self._decode_content(message.get("content"))
                        if message.get("tool_calls"):
                            message["tool_calls"] = json.loads(message["tool_calls"])
                        if message.get("display_metadata") is not None:
                            message["display_metadata"] = self._decode_display_metadata(
                                message["display_metadata"]
                            )
                        exported_messages.append(message)
                    exported["messages"] = exported_messages
                expected_projection = semantic_session_projection(source)
                actual_projection = semantic_session_projection(exported, source) if exported else None
                if expected_projection != actual_projection:
                    expected_keys = set(expected_projection or {})
                    actual_keys = set(actual_projection or {})
                    field = next(
                        (key for key in sorted(expected_keys | actual_keys)
                         if (expected_projection or {}).get(key) != (actual_projection or {}).get(key)),
                        "record",
                    )
                    raise sqlite3.IntegrityError(
                        f"import postcondition: semantic re-export differs for {sid} field {field}"
                    )
            return {
                "ok": True, "imported": len(imported_ids), "skipped": len(plan["skipped_ids"]),
                "detached": len(plan["detached_ids"]), "imported_ids": imported_ids,
                "skipped_ids": plan["skipped_ids"], "detached_ids": plan["detached_ids"],
                "backup": dict(backup_holder) if backup_holder else None,
                "errors": [],
            }

        for attempt in range(3):
            try:
                return self._execute_write(
                    _do,
                    before_begin=_prepare_backup if create_backup else None,
                )
            except _ImportBackupSnapshotChanged:
                _discard_prepared_backup()
                if attempt < 2:
                    continue
                raise RuntimeError(
                    "database kept changing between backup and import; no import was performed"
                )
            except BaseException as exc:
                if backup_holder:
                    setattr(exc, "backup_info", dict(backup_holder))
                raise

        raise AssertionError("unreachable import retry state")

    def _create_verified_backup_from_connection(
        self,
        source: sqlite3.Connection,
        backup_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Back up *source* into a private, inode-revalidated destination."""
        db_path = Path(self.db_path)
        directory = Path(backup_dir) if backup_dir else db_path.parent / "session-backups"
        directory = directory.expanduser().absolute()
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        parent_fd = os.open(directory.anchor, flags)
        directory_fd = -1
        destination_fd = -1
        name = ""
        temporary_name = ""
        published = False
        completed = False
        try:
            for index, part in enumerate(directory.parts[1:]):
                try:
                    next_fd = os.open(part, flags, dir_fd=parent_fd)
                except FileNotFoundError:
                    if index != len(directory.parts[1:]) - 1:
                        raise
                    os.mkdir(part, 0o700, dir_fd=parent_fd)
                    os.fsync(parent_fd)
                    next_fd = os.open(part, flags, dir_fd=parent_fd)
                os.close(parent_fd)
                parent_fd = next_fd
            directory_fd = parent_fd
            parent_fd = -1
            directory_stat = os.fstat(directory_fd)
            if directory_stat.st_uid != os.getuid() or directory_stat.st_mode & 0o077:
                raise OSError("backup directory must be private and owned by the current user")

            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            name = f"state-{stamp}-{uuid.uuid4().hex}.db"
            temporary_name = f".{name}.tmp-{uuid.uuid4().hex}"
            reserve_flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            destination_fd = os.open(temporary_name, reserve_flags, 0o600, dir_fd=directory_fd)
            reserved_stat = os.fstat(destination_fd)
            destination = directory / name
            temporary = directory / temporary_name
            path_stat = temporary.lstat()
            if (path_stat.st_dev, path_stat.st_ino) != (reserved_stat.st_dev, reserved_stat.st_ino):
                raise OSError("backup destination identity changed before SQLite open")

            with tempfile.TemporaryDirectory(prefix="hermes-session-backup-") as staging_name:
                staging_directory = Path(staging_name)
                os.chmod(staging_directory, 0o700)
                staging_stat = staging_directory.lstat()
                if (
                    not stat.S_ISDIR(staging_stat.st_mode)
                    or staging_stat.st_uid != os.getuid()
                    or staging_stat.st_mode & 0o077
                ):
                    raise OSError("backup staging directory is not private")
                staging_path = staging_directory / "backup.db"
                target = sqlite3.connect(staging_path)
                try:
                    source.backup(target, pages=256, sleep=0.01)
                    target.commit()
                    integrity = target.execute("PRAGMA integrity_check").fetchone()[0]
                    foreign_keys = [
                        list(row) for row in target.execute("PRAGMA foreign_key_check").fetchall()
                    ]
                    verified_staging_stat = staging_path.lstat()
                    if (
                        not stat.S_ISREG(verified_staging_stat.st_mode)
                        or verified_staging_stat.st_nlink != 1
                    ):
                        raise OSError("verified backup staging output is not a unique regular file")
                finally:
                    target.close()
                staging_fd = os.open(
                    staging_path,
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                )
                try:
                    staged_stat = os.fstat(staging_fd)
                    if (
                        not stat.S_ISREG(staged_stat.st_mode)
                        or staged_stat.st_nlink != 1
                        or (staged_stat.st_dev, staged_stat.st_ino)
                        != (verified_staging_stat.st_dev, verified_staging_stat.st_ino)
                    ):
                        raise OSError("backup staging output identity changed after verification")
                    while True:
                        chunk = os.read(staging_fd, 1024 * 1024)
                        if not chunk:
                            break
                        view = memoryview(chunk)
                        while view:
                            written = os.write(destination_fd, view)
                            view = view[written:]
                finally:
                    os.close(staging_fd)

            final_stat = os.fstat(destination_fd)
            path_stat = temporary.lstat()
            if (
                not stat.S_ISREG(final_stat.st_mode)
                or final_stat.st_nlink != 1
                or (path_stat.st_dev, path_stat.st_ino) != (final_stat.st_dev, final_stat.st_ino)
            ):
                raise OSError("backup destination is not the reserved unique regular file")
            os.fchmod(destination_fd, 0o600)
            os.fsync(destination_fd)
            os.lseek(destination_fd, 0, os.SEEK_SET)
            digest_hash = hashlib.sha256()
            while True:
                chunk = os.read(destination_fd, 1024 * 1024)
                if not chunk:
                    break
                digest_hash.update(chunk)
            if integrity != "ok" or foreign_keys:
                raise sqlite3.IntegrityError("backup verification failed")
            current_directory_stat = os.fstat(directory_fd)
            if (current_directory_stat.st_dev, current_directory_stat.st_ino) != (
                directory_stat.st_dev,
                directory_stat.st_ino,
            ):
                raise OSError("backup directory changed during creation")
            os.rename(
                temporary_name,
                name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
            published = True
            published_stat = destination.lstat()
            if (
                not stat.S_ISREG(published_stat.st_mode)
                or published_stat.st_nlink != 1
                or (published_stat.st_dev, published_stat.st_ino)
                != (final_stat.st_dev, final_stat.st_ino)
            ):
                raise OSError("published backup identity changed")
            os.fsync(directory_fd)
            completed = True
            return {
                "path": str(destination),
                "sha256": digest_hash.hexdigest(),
                "integrity_check": integrity,
                "foreign_key_check": foreign_keys,
            }
        finally:
            if destination_fd >= 0:
                os.close(destination_fd)
            if not completed and directory_fd >= 0:
                try:
                    cleanup_name = name if published else temporary_name
                    if cleanup_name:
                        os.unlink(cleanup_name, dir_fd=directory_fd)
                        os.fsync(directory_fd)
                except FileNotFoundError:
                    pass
            if directory_fd >= 0:
                os.close(directory_fd)
            if parent_fd >= 0:
                os.close(parent_fd)

    def create_verified_backup(self, backup_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Create and verify a consistent private backup of this database."""
        with self._lock:
            return self._create_verified_backup_from_connection(self._conn, backup_dir)
