"""SQLite WAL persistence and atomic JSON export for ceramic studio ranking audit logs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ceramic_studio_rank.core.pottery_wal_store import (
    PotteryWalStore,
    atomic_write_json,
)
from ceramic_studio_rank.firing_win_rerank.contracts import FiringWindowRerankResult
from ceramic_studio_rank.pottery_rank_log.contracts import (
    AuditExportSummary,
    RankLogError,
    SlateArchiveEntry,
)
from ceramic_studio_rank.studio_pol_vault.contracts import StudioPolicySnapshot


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _build_slate_id(
    session_id: str,
    visitor_id: str,
    config_hash: str,
    created_at_utc: str,
    sequence_salt: int,
) -> str:
    seed = f"{session_id}|{visitor_id}|{config_hash}|{created_at_utc}|{sequence_salt}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"SLT-{digest}"


def _build_idempotent_slate_id(idempotency_key: str) -> str:
    """Deterministic slate id so a retried key always resolves to the same slate."""
    digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:12]
    return f"SLT-IDEM-{digest}"


def _row_to_entry(row: Any) -> SlateArchiveEntry:
    payload = json.loads(row["slate_json"])
    rerank_block = payload.get("rerank", {})
    rejected_summary = payload.get("rejected_summary", {})
    return SlateArchiveEntry(
        slate_id=str(row["slate_id"]),
        session_id=str(row["session_id"]),
        visitor_id=str(row["visitor_id"]),
        policy_version=int(row["policy_version"]),
        config_hash=str(row["config_hash"]),
        status_code=str(row["status_code"]),
        created_at_utc=str(row["created_at_utc"]),
        final_count=len(rerank_block.get("final_slots", [])),
        adjacent_craft_collisions=int(rerank_block.get("adjacent_craft_collisions", 0)),
        rejected_summary={str(k): int(v) for k, v in rejected_summary.items()},
        payload=payload,
    )


class SlateArchiveRepository:
    """Reads and writes config-hash-bound studio ranking audit records in SQLite WAL."""

    def __init__(self, wal_store: PotteryWalStore) -> None:
        self.wal_store = wal_store

    def archive_slate(
        self,
        session_id: str,
        visitor_id: str,
        policy: StudioPolicySnapshot,
        rerank_result: FiringWindowRerankResult,
        rejected_summary: dict[str, int],
        extra_metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> SlateArchiveEntry:
        """Persist a ranking decision slate bound to policy_version and config_hash.

        When ``idempotency_key`` is supplied the slate uses a deterministic id and the
        unique ledger index turns a duplicate insert into the existing archived record,
        so a retried acknowledgement never produces a second slate.
        """
        if rerank_result.config_hash != policy.config_hash:
            raise RankLogError(
                "CONFIG_HASH_MISMATCH",
                f"Rerank config_hash {rerank_result.config_hash} does not match policy {policy.config_hash}",
            )

        now_iso = _utc_now_iso()
        body = {
            "session_id": session_id,
            "visitor_id": visitor_id,
            "policy_version": policy.version,
            "config_hash": policy.config_hash,
            "rejected_summary": dict(rejected_summary),
            "rerank": rerank_result.to_dict(),
            "metadata": dict(extra_metadata or {}),
            "idempotency_key": idempotency_key,
        }

        with self.wal_store.immediate_transaction() as conn:
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT * FROM pottery_rank_slates WHERE idempotency_key = ?;",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return _row_to_entry(existing)
                slate_id = _build_idempotent_slate_id(idempotency_key)
            else:
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM pottery_rank_slates;"
                ).fetchone()
                seq = int(count_row["cnt"]) + 1 if count_row else 1
                slate_id = _build_slate_id(
                    session_id=session_id,
                    visitor_id=visitor_id,
                    config_hash=policy.config_hash,
                    created_at_utc=now_iso,
                    sequence_salt=seq,
                )
            try:
                conn.execute(
                    """
                    INSERT INTO pottery_rank_slates (
                        slate_id, session_id, visitor_id, policy_version,
                        config_hash, status_code, slate_json, created_at_utc, idempotency_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        slate_id,
                        session_id,
                        visitor_id,
                        policy.version,
                        policy.config_hash,
                        rerank_result.status_code,
                        json.dumps(body, sort_keys=True, ensure_ascii=False),
                        now_iso,
                        idempotency_key,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                # Concurrent retry raced on the unique idempotency index: return the
                # already-archived slate rather than inserting a duplicate.
                if idempotency_key is None:
                    raise
                existing = conn.execute(
                    "SELECT * FROM pottery_rank_slates WHERE idempotency_key = ?;",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return _row_to_entry(existing)
                raise RankLogError(
                    "SLATE_ARCHIVE_CONFLICT",
                    f"Failed to persist idempotent slate: {exc}",
                ) from exc
            row = conn.execute(
                "SELECT * FROM pottery_rank_slates WHERE slate_id = ?;", (slate_id,)
            ).fetchone()
        return _row_to_entry(row)

    def query_slates(
        self,
        config_hash: str | None = None,
        session_id: str | None = None,
        limit: int = 50,
    ) -> list[SlateArchiveEntry]:
        if limit < 1 or limit > 500:
            raise RankLogError("INVALID_LIMIT", "limit must be between 1 and 500")
        clauses: list[str] = []
        params: list[Any] = []
        if config_hash:
            clauses.append("config_hash = ?")
            params.append(config_hash)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM pottery_rank_slates
            {where_sql}
            ORDER BY rowid DESC
            LIMIT ?;
        """
        params.append(limit)
        with self.wal_store.read_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_entry(r) for r in rows]

    def export_to_json(
        self,
        export_path: str | Path,
        config_hash: str | None = None,
        limit: int = 200,
    ) -> AuditExportSummary:
        entries = self.query_slates(config_hash=config_hash, limit=limit)
        exported_at = _utc_now_iso()
        doc = {
            "exported_at_utc": exported_at,
            "config_hash_filter": config_hash,
            "record_count": len(entries),
            "records": [entry.to_dict() for entry in entries],
        }
        written = atomic_write_json(export_path, doc)
        return AuditExportSummary(
            export_path=str(written),
            record_count=len(entries),
            config_hash_filter=config_hash,
            exported_at_utc=exported_at,
        )
