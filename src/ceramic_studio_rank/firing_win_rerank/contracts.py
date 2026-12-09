"""Contracts for kiln unsealing half-open window validation and urgency reranking."""

from __future__ import annotations

from dataclasses import dataclass, field


class FiringWindowError(ValueError):
    """Raised when firing window policy parameters are non-positive or invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FiringWindowPolicySpec:
    """Urgency half-life and horizon policy bound to active config_hash."""

    config_hash: str
    policy_version: int
    urgency_half_life_hours: float = 12.0
    imminent_boost_weight: float = 0.38
    preheat_horizon_hours: float = 72.0
    craft_tie_guard_margin: float = 0.03


@dataclass(frozen=True)
class KilnUrgencySlot:
    """Final studio slate entry augmented with kiln unsealing countdown urgency."""

    final_rank: int
    studio_id: str
    studio_name: str
    primary_craft: str
    glaze_family: str
    base_diversity_score: float
    urgency_decay_boost: float
    final_rerank_score: float
    countdown_hours: float
    window_status: str
    unseal_start_utc: str
    unseal_end_utc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "final_rank": self.final_rank,
            "studio_id": self.studio_id,
            "studio_name": self.studio_name,
            "primary_craft": self.primary_craft,
            "glaze_family": self.glaze_family,
            "base_diversity_score": round(self.base_diversity_score, 8),
            "urgency_decay_boost": round(self.urgency_decay_boost, 8),
            "final_rerank_score": round(self.final_rerank_score, 8),
            "countdown_hours": round(self.countdown_hours, 4),
            "window_status": self.window_status,
            "unseal_start_utc": self.unseal_start_utc,
            "unseal_end_utc": self.unseal_end_utc,
        }


@dataclass(frozen=True)
class ExpiredOrOutsideWindowItem:
    """Studio excluded during firing-window half-open interval enforcement."""

    studio_id: str
    studio_name: str
    reason_code: str
    unseal_start_utc: str
    unseal_end_utc: str

    def to_dict(self) -> dict[str, str]:
        return {
            "studio_id": self.studio_id,
            "studio_name": self.studio_name,
            "reason_code": self.reason_code,
            "unseal_start_utc": self.unseal_start_utc,
            "unseal_end_utc": self.unseal_end_utc,
        }


@dataclass(frozen=True)
class FiringWindowRerankResult:
    """Final reranked studio slate with explicit empty-pool and collision metrics."""

    config_hash: str
    policy_version: int
    status_code: str
    final_slots: tuple[KilnUrgencySlot, ...] = field(default_factory=tuple)
    filtered_out: tuple[ExpiredOrOutsideWindowItem, ...] = field(default_factory=tuple)
    adjacent_craft_collisions: int = 0
    cache_hit: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "status_code": self.status_code,
            "final_count": len(self.final_slots),
            "filtered_out_count": len(self.filtered_out),
            "adjacent_craft_collisions": self.adjacent_craft_collisions,
            "cache_hit": self.cache_hit,
            "final_slots": [s.to_dict() for s in self.final_slots],
            "filtered_out": [f.to_dict() for f in self.filtered_out],
        }
