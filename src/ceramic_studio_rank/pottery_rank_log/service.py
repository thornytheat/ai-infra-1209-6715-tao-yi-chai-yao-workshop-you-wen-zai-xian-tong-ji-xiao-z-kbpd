"""Public service facade for config-hash-bound studio ranking audit logs and cache."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ceramic_studio_rank.core.pottery_wal_store import PotteryWalStore
from ceramic_studio_rank.firing_win_rerank.contracts import FiringWindowRerankResult
from ceramic_studio_rank.pottery_rank_log.contracts import (
    AuditExportSummary,
    SlateArchiveEntry,
)
from ceramic_studio_rank.pottery_rank_log.ranking_ledger import RankingAttemptLedger
from ceramic_studio_rank.pottery_rank_log.slate_archiver import SlateArchiveRepository
from ceramic_studio_rank.studio_pol_vault.contracts import StudioPolicySnapshot


class PotteryRankLogService:
    """Archives studio ranking slates and invalidates summary cache on policy epochs."""

    def __init__(self, wal_store: PotteryWalStore) -> None:
        self.wal_store = wal_store
        self._repo = SlateArchiveRepository(wal_store)
        self.ledger = RankingAttemptLedger(wal_store)
        self._lock = threading.RLock()
        self._summary_cache: dict[str, list[SlateArchiveEntry]] = {}
        self._active_config_hash: str | None = None
        self._cache_invalidations = 0
        self.wal_store.epoch_bus.subscribe(
            self.wal_store.namespace,
            "pottery_rank_log",
            self._on_epoch_change,
        )

    def _on_epoch_change(self, new_config_hash: str, _version: int) -> None:
        with self._lock:
            if self._active_config_hash != new_config_hash:
                self._summary_cache.clear()
                self._active_config_hash = new_config_hash
                self._cache_invalidations += 1

    @property
    def cache_size(self) -> int:
        with self._lock:
            return len(self._summary_cache)

    @property
    def cache_invalidations(self) -> int:
        with self._lock:
            return self._cache_invalidations

    def record_slate(
        self,
        session_id: str,
        visitor_id: str,
        policy: StudioPolicySnapshot,
        rerank_result: FiringWindowRerankResult,
        rejected_summary: dict[str, int] | None = None,
        extra_metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> SlateArchiveEntry:
        """Persist a new studio ranking slate and invalidate stale read cache."""
        entry = self._repo.archive_slate(
            session_id=session_id,
            visitor_id=visitor_id,
            policy=policy,
            rerank_result=rerank_result,
            rejected_summary=rejected_summary or {},
            extra_metadata=extra_metadata,
            idempotency_key=idempotency_key,
        )
        with self._lock:
            self._summary_cache.clear()
        return entry

    def list_slates(
        self,
        config_hash: str | None = None,
        session_id: str | None = None,
        limit: int = 50,
    ) -> tuple[list[SlateArchiveEntry], bool]:
        """List archived ranking slates with config_hash-keyed cache awareness."""
        epoch = self.wal_store.epoch_bus.current_epoch(self.wal_store.namespace)
        active_hash = epoch[1] if epoch else ""
        cache_key = f"{active_hash}|{config_hash or '*'}|{session_id or '*'}|{limit}"
        with self._lock:
            if active_hash and self._active_config_hash != active_hash:
                self._summary_cache.clear()
                self._active_config_hash = active_hash
                self._cache_invalidations += 1
            cached = self._summary_cache.get(cache_key)
            if cached is not None:
                return list(cached), True

        entries = self._repo.query_slates(
            config_hash=config_hash,
            session_id=session_id,
            limit=limit,
        )
        with self._lock:
            self._summary_cache[cache_key] = list(entries)
        return entries, False

    def export_audit_json(
        self,
        export_path: str | Path,
        config_hash: str | None = None,
        limit: int = 200,
    ) -> AuditExportSummary:
        """Atomically export archived ranking slates to a JSON file."""
        return self._repo.export_to_json(
            export_path=export_path,
            config_hash=config_hash,
            limit=limit,
        )
