"""Contracts for ceramic glaze/technique sliding-window mixing and quota conservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from ceramic_studio_rank.studio_fine_score.contracts import ScoredStudioCandidate


class CraftDiversityError(ValueError):
    """Raised on invalid quota share weights or negative slot targets."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DiversityPolicySpec:
    """Parameters governing craft/glaze diversity penalties and slot quotas."""

    sliding_window_size: int = 2
    same_craft_penalty: float = 0.28
    same_glaze_penalty: float = 0.16
    enforce_hard_no_adjacent_same_craft: bool = True
    quota_boost_weight: float = 0.18
    craft_shares: dict[str, Decimal] = field(
        default_factory=lambda: {
            "wheel_throwing": Decimal("0.30"),
            "wood_firing": Decimal("0.25"),
            "celadon_glaze": Decimal("0.25"),
            "hand_building": Decimal("0.20"),
        }
    )


@dataclass(frozen=True)
class QuotaAllocationReport:
    """Largest-remainder quota allocation summary with strict conservation invariants."""

    target_slots: int
    theoretical_quotas: dict[str, int]
    effective_quotas: dict[str, int]
    theoretical_sum: int
    effective_sum: int
    share_sum: Decimal

    def to_dict(self) -> dict[str, object]:
        return {
            "target_slots": self.target_slots,
            "theoretical_quotas": dict(self.theoretical_quotas),
            "effective_quotas": dict(self.effective_quotas),
            "theoretical_sum": self.theoretical_sum,
            "effective_sum": self.effective_sum,
            "share_sum": str(self.share_sum),
        }


@dataclass(frozen=True)
class MixedStudioSlot:
    """Single studio slot emitted after sliding-window glaze/craft diversity mixing."""

    rank_pos: int
    scored: ScoredStudioCandidate
    diversity_adjusted_score: float
    diversity_penalty: float
    quota_bonus: float
    diversity_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "rank_pos": self.rank_pos,
            "studio_id": self.scored.candidate.studio_id,
            "studio_name": self.scored.candidate.studio_name,
            "primary_craft": self.scored.candidate.primary_craft,
            "glaze_family": self.scored.candidate.glaze_family,
            "base_calibrated_score": round(self.scored.calibrated_score, 8),
            "diversity_adjusted_score": round(self.diversity_adjusted_score, 8),
            "diversity_penalty": round(self.diversity_penalty, 6),
            "quota_bonus": round(self.quota_bonus, 6),
            "diversity_reason": self.diversity_reason,
        }


@dataclass(frozen=True)
class MixedSlateResult:
    """Diversified ceramic studio slate before kiln unsealing urgency reranking."""

    slots: tuple[MixedStudioSlot, ...]
    quota_report: QuotaAllocationReport
    adjacent_craft_collisions: int
    adjacent_glaze_collisions: int

    def to_dict(self) -> dict[str, object]:
        return {
            "slot_count": len(self.slots),
            "adjacent_craft_collisions": self.adjacent_craft_collisions,
            "adjacent_glaze_collisions": self.adjacent_glaze_collisions,
            "quota_report": self.quota_report.to_dict(),
            "slots": [s.to_dict() for s in self.slots],
        }
