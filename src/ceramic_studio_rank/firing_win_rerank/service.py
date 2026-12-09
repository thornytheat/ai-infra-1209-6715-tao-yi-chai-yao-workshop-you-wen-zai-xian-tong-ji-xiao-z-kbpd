"""Public service facade for kiln unsealing countdown reranking with config_hash cache."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Sequence

from ceramic_studio_rank.core.pottery_wal_store import (
    GLOBAL_EPOCH_BUS,
    PolicyEpochBus,
    canonical_config_hash,
)
from ceramic_studio_rank.craft_div_mixer.contracts import MixedStudioSlot
from ceramic_studio_rank.firing_win_rerank.contracts import (
    FiringWindowPolicySpec,
    FiringWindowRerankResult,
)
from ceramic_studio_rank.firing_win_rerank.kiln_countdown import (
    half_open_contains,
    half_open_overlaps,
    rerank_by_firing_window,
)
from ceramic_studio_rank.potter_ctx_in.contracts import PotterSessionRequest


class FiringWinRerankService:
    """Reranks mixed studio slates by kiln unsealing urgency and tracks config_hash cache."""

    def __init__(
        self,
        epoch_bus: PolicyEpochBus | None = None,
        namespace: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cache: dict[str, FiringWindowRerankResult] = {}
        self._active_config_hash: str | None = None
        self._cache_invalidations = 0
        self._epoch_bus = epoch_bus or GLOBAL_EPOCH_BUS
        if namespace is not None:
            self._epoch_bus.subscribe(namespace, "firing_win_rerank", self._on_epoch_change)

    def _on_epoch_change(self, new_config_hash: str, _version: int) -> None:
        with self._lock:
            if self._active_config_hash != new_config_hash:
                self._cache.clear()
                self._active_config_hash = new_config_hash
                self._cache_invalidations += 1

    @property
    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def cache_invalidations(self) -> int:
        with self._lock:
            return self._cache_invalidations

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_invalidations += 1

    def check_half_open_contains(
        self, start_utc: datetime, end_utc: datetime, probe_utc: datetime
    ) -> bool:
        """Check strict half-open membership [start_utc, end_utc)."""
        return half_open_contains(start_utc, end_utc, probe_utc)

    def check_half_open_overlaps(
        self,
        a_start: datetime,
        a_end: datetime,
        b_start: datetime,
        b_end: datetime,
    ) -> bool:
        """Check strict half-open overlap between two UTC intervals."""
        return half_open_overlaps(a_start, a_end, b_start, b_end)

    def rerank(
        self,
        mixed_slots: Sequence[MixedStudioSlot],
        session: PotterSessionRequest,
        policy: FiringWindowPolicySpec,
        reference_utc: datetime | None = None,
        use_cache: bool = True,
    ) -> FiringWindowRerankResult:
        """Rerank diversified studio slate by kiln unsealing countdown urgency."""
        with self._lock:
            if self._active_config_hash is not None and self._active_config_hash != policy.config_hash:
                self._cache.clear()
                self._cache_invalidations += 1
            self._active_config_hash = policy.config_hash

        ref_iso = reference_utc.isoformat() if reference_utc is not None else "session_start"
        if use_cache:
            # Include every policy hyperparameter in the key. Two epochs can legitimately
            # share a config_hash lineage (rollback / pinned retry) while differing in
            # half-life or boost weight, so hashing the full spec prevents key collisions.
            cache_key = canonical_config_hash(
                {
                    "config_hash": policy.config_hash,
                    "policy": {
                        "urgency_half_life_hours": policy.urgency_half_life_hours,
                        "imminent_boost_weight": policy.imminent_boost_weight,
                        "preheat_horizon_hours": policy.preheat_horizon_hours,
                        "craft_tie_guard_margin": policy.craft_tie_guard_margin,
                        "policy_version": policy.policy_version,
                    },
                    "session": session.to_dict(),
                    "reference_utc": ref_iso,
                    "slots": [s.to_dict() for s in mixed_slots],
                }
            )
        else:
            cache_key = None
        if use_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None and cached.config_hash == policy.config_hash:
                    return FiringWindowRerankResult(
                        config_hash=cached.config_hash,
                        policy_version=cached.policy_version,
                        status_code=cached.status_code,
                        final_slots=cached.final_slots,
                        filtered_out=cached.filtered_out,
                        adjacent_craft_collisions=cached.adjacent_craft_collisions,
                        cache_hit=True,
                    )

        result = rerank_by_firing_window(
            mixed_slots=mixed_slots,
            session=session,
            policy=policy,
            reference_utc=reference_utc,
        )
        if use_cache:
            with self._lock:
                self._cache[cache_key] = result
        return result
