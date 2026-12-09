"""Two-phase idempotent ranking attempt ledger backed by the SQLite WAL store.

Lifecycle::

    begin_attempt -> PENDING
       |-- policy fence passes -> post_attempt  -> POSTED (slate emitted exactly once)
       |-- policy withdrawn    -> withhold      -> WITHHOLD_STALE_POLICY (no slate)
       |-- pipeline rejected  -> reject        -> REJECTED

A retry carrying the same idempotency key never creates a second attempt: a POSTED
attempt replays its stored result, a PENDING attempt is recovered, and a withheld
attempt is re-evaluated (imminent kiln windows may still be posted before close).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Sequence

from ceramic_studio_rank.core.pottery_wal_store import PotteryWalStore
from ceramic_studio_rank.pottery_rank_log.contracts import (
    LEDGER_PENDING,
    LEDGER_POSTED,
    LEDGER_REJECTED,
    LEDGER_SUPERSEDED_RETRY,
    LEDGER_WITHHOLD_STALE,
    RankLedgerError,
    RankingAttemptRecord,
)

_TERMINAL_REPLAYABLE = {LEDGER_POSTED}
_TERMINAL_BLOCKED = {LEDGER_WITHHOLD_STALE, LEDGER_REJECTED, LEDGER_SUPERSEDED_RETRY}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _row_to_record(row: Any) -> RankingAttemptRecord:
    return RankingAttemptRecord(
        idempotency_key=str(row["idempotency_key"]),
        session_id=str(row["session_id"]),
        visitor_id=str(row["visitor_id"]),
        request_fingerprint=str(row["request_fingerprint"]),
        attempt_policy_version=int(row["attempt_policy_version"]),
        attempt_config_hash=str(row["attempt_config_hash"]),
        active_policy_version=int(row["active_policy_version"]),
        active_config_hash=str(row["active_config_hash"]),
        status=str(row["status"]),
        is_imminent=bool(int(row["is_imminent"])),
        slate_id=row["slate_id"],
        result_json=row["result_json"],
        detail_code=row["detail_code"],
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
    )


class RankingAttemptLedger:
    """Persists idempotent ranking attempts and their two-phase posting state."""

    def __init__(self, wal_store: PotteryWalStore) -> None:
        self.wal_store = wal_store

    def get_attempt(self, idempotency_key: str) -> RankingAttemptRecord | None:
        with self.wal_store.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM ranking_attempt_ledger WHERE idempotency_key = ?;",
                (idempotency_key,),
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def begin_attempt(
        self,
        idempotency_key: str,
        session_id: str,
        visitor_id: str,
        request_fingerprint: str,
        attempt_policy_version: int,
        attempt_config_hash: str,
        active_policy_version: int,
        active_config_hash: str,
        is_imminent: bool,
    ) -> tuple[RankingAttemptRecord, bool]:
        """Register a PENDING attempt or return the existing one for a retried key.

        Returns ``(record, created)``. A reused key with a different request payload
        is rejected so a key cannot silently stand in for a different ranking request.
        """
        if not idempotency_key or not isinstance(idempotency_key, str):
            raise RankLedgerError(
                "MISSING_IDEMPOTENCY_KEY", "idempotency_key must be a non-empty string"
            )
        now_iso = _utc_now_iso()
        with self.wal_store.immediate_transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM ranking_attempt_ledger WHERE idempotency_key = ?;",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["request_fingerprint"]) != request_fingerprint:
                    raise RankLedgerError(
                        "IDEMPOTENCY_KEY_CONFLICT",
                        "Idempotency key reused with a different ranking request payload",
                    )
                return _row_to_record(existing), False

            conn.execute(
                """
                INSERT INTO ranking_attempt_ledger (
                    idempotency_key, session_id, visitor_id, request_fingerprint,
                    attempt_policy_version, attempt_config_hash,
                    active_policy_version, active_config_hash,
                    status, is_imminent, slate_id, result_json, detail_code,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?);
                """,
                (
                    idempotency_key,
                    session_id,
                    visitor_id,
                    request_fingerprint,
                    attempt_policy_version,
                    attempt_config_hash,
                    active_policy_version,
                    active_config_hash,
                    LEDGER_PENDING,
                    1 if is_imminent else 0,
                    now_iso,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM ranking_attempt_ledger WHERE idempotency_key = ?;",
                (idempotency_key,),
            ).fetchone()
        return _row_to_record(row), True

    def _transition(
        self,
        idempotency_key: str,
        status: str,
        detail_code: str | None,
        slate_id: str | None = None,
        result_json: str | None = None,
        is_imminent: bool | None = None,
    ) -> RankingAttemptRecord:
        now_iso = _utc_now_iso()
        with self.wal_store.immediate_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM ranking_attempt_ledger WHERE idempotency_key = ?;",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                raise RankLedgerError(
                    "ATTEMPT_NOT_FOUND",
                    f"Ranking attempt '{idempotency_key}' was never registered",
                )
            if is_imminent is None:
                conn.execute(
                    """
                    UPDATE ranking_attempt_ledger
                    SET status = ?, detail_code = ?, slate_id = COALESCE(?, slate_id),
                        result_json = COALESCE(?, result_json), updated_at_utc = ?
                    WHERE idempotency_key = ?;
                    """,
                    (status, detail_code, slate_id, result_json, now_iso, idempotency_key),
                )
            else:
                conn.execute(
                    """
                    UPDATE ranking_attempt_ledger
                    SET status = ?, detail_code = ?, slate_id = COALESCE(?, slate_id),
                        result_json = COALESCE(?, result_json), is_imminent = ?,
                        updated_at_utc = ?
                    WHERE idempotency_key = ?;
                    """,
                    (
                        status,
                        detail_code,
                        slate_id,
                        result_json,
                        1 if is_imminent else 0,
                        now_iso,
                        idempotency_key,
                    ),
                )
            updated = conn.execute(
                "SELECT * FROM ranking_attempt_ledger WHERE idempotency_key = ?;",
                (idempotency_key,),
            ).fetchone()
        return _row_to_record(updated)

    def post_attempt(
        self,
        idempotency_key: str,
        slate_id: str,
        result: dict[str, Any],
    ) -> RankingAttemptRecord:
        """Mark an attempt POSTED and persist the replayable result payload."""
        return self._transition(
            idempotency_key,
            LEDGER_POSTED,
            detail_code=None,
            slate_id=slate_id,
            result_json=json.dumps(result, sort_keys=True, ensure_ascii=False),
        )

    def withhold_for_stale_policy(self, idempotency_key: str, detail_code: str) -> RankingAttemptRecord:
        """Withhold a pending attempt computed under a since-withdrawn policy (no slate)."""
        return self._transition(idempotency_key, LEDGER_WITHHOLD_STALE, detail_code)

    def reject_attempt(self, idempotency_key: str, detail_code: str) -> RankingAttemptRecord:
        """Mark a non-postable attempt (empty pool / all windows closed) as rejected."""
        return self._transition(idempotency_key, LEDGER_REJECTED, detail_code)

    def revive_for_imminent_retry(self, idempotency_key: str) -> RankingAttemptRecord:
        """Move a withheld attempt back to PENDING and flag it as an imminent-window case."""
        return self._transition(
            idempotency_key, LEDGER_PENDING, detail_code=None, is_imminent=True
        )

    def list_attempts(
        self,
        statuses: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[RankingAttemptRecord]:
        if limit < 1 or limit > 1000:
            raise RankLedgerError("INVALID_LIMIT", "limit must be between 1 and 1000")
        with self.wal_store.read_connection() as conn:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                rows = conn.execute(
                    f"""
                    SELECT * FROM ranking_attempt_ledger
                    WHERE status IN ({placeholders})
                    ORDER BY updated_at_utc ASC
                    LIMIT ?;
                    """,
                    (*statuses, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ranking_attempt_ledger ORDER BY updated_at_utc ASC LIMIT ?;",
                    (limit,),
                ).fetchall()
        return [_row_to_record(r) for r in rows]

    def list_recoverable_pending(self, limit: int = 100) -> list[RankingAttemptRecord]:
        """Return PENDING attempts (e.g. interrupted by a lost acknowledgement)."""
        return self.list_attempts(statuses=(LEDGER_PENDING,), limit=limit)

    @staticmethod
    def is_terminal_replayable(status: str) -> bool:
        return status in _TERMINAL_REPLAYABLE

    @staticmethod
    def is_terminal_blocked(status: str) -> bool:
        return status in _TERMINAL_BLOCKED
