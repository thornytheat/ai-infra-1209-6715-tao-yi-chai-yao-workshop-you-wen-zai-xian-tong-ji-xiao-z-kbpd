"""Data contracts and domain constants for ceramic visitor session context parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

VALID_CRAFTS: tuple[str, ...] = (
    "wheel_throwing",
    "wood_firing",
    "celadon_glaze",
    "hand_building",
)

VALID_SKILL_TIERS: tuple[str, ...] = (
    "novice",
    "apprentice",
    "artisan",
)

VALID_GLAZE_FAMILIES: tuple[str, ...] = (
    "longquan_celadon",
    "ash_natural_glaze",
    "tenmoku_iron",
    "underglaze_cobalt",
    "raw_stoneware",
)

CRAFT_ALIASES: dict[str, str] = {
    "wheel_throwing": "wheel_throwing",
    "wheel": "wheel_throwing",
    "拉坯": "wheel_throwing",
    "wood_firing": "wood_firing",
    "woodkiln": "wood_firing",
    "柴烧": "wood_firing",
    "celadon_glaze": "celadon_glaze",
    "celadon": "celadon_glaze",
    "青瓷": "celadon_glaze",
    "釉色": "celadon_glaze",
    "hand_building": "hand_building",
    "handbuild": "hand_building",
    "手捏": "hand_building",
    "泥条盘筑": "hand_building",
}

NULL_SENTINELS: frozenset[str] = frozenset(
    {"", "-", "--", "n/a", "na", "null", "none", "unknown", "未知"}
)


class PotterContextError(ValueError):
    """Domain validation error raised on malformed visitor or studio input."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PotterSessionRequest:
    """Normalized ceramic studio visitor request with UTC interval and CNY fee cap."""

    session_id: str
    visitor_id: str
    preferred_crafts: tuple[str, ...]
    skill_tier: str
    session_start_utc: datetime
    session_end_utc: datetime
    max_bench_fee_cny: Decimal
    target_slots: int

    @property
    def duration_minutes(self) -> int:
        delta = self.session_end_utc - self.session_start_utc
        return int(delta.total_seconds() // 60)

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "visitor_id": self.visitor_id,
            "preferred_crafts": list(self.preferred_crafts),
            "skill_tier": self.skill_tier,
            "session_start_utc": self.session_start_utc.isoformat().replace("+00:00", "Z"),
            "session_end_utc": self.session_end_utc.isoformat().replace("+00:00", "Z"),
            "max_bench_fee_cny": f"{self.max_bench_fee_cny:.2f}",
            "target_slots": self.target_slots,
        }


@dataclass(frozen=True)
class StudioSessionCandidate:
    """Validated ceramic studio candidate session entering feature normalization."""

    studio_id: str
    studio_name: str
    primary_craft: str
    glaze_family: str
    skill_tiers: tuple[str, ...]
    bench_fee_cny: Decimal
    firing_yield_rate: float
    kiln_temp_stability: float
    studio_rating: float
    unseal_start_utc: datetime
    unseal_end_utc: datetime
    available_benches: int
    ood_signal_override: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "studio_id": self.studio_id,
            "studio_name": self.studio_name,
            "primary_craft": self.primary_craft,
            "glaze_family": self.glaze_family,
            "skill_tiers": list(self.skill_tiers),
            "bench_fee_cny": f"{self.bench_fee_cny:.2f}",
            "firing_yield_rate": self.firing_yield_rate,
            "kiln_temp_stability": self.kiln_temp_stability,
            "studio_rating": self.studio_rating,
            "unseal_start_utc": self.unseal_start_utc.isoformat().replace("+00:00", "Z"),
            "unseal_end_utc": self.unseal_end_utc.isoformat().replace("+00:00", "Z"),
            "available_benches": self.available_benches,
        }


@dataclass(frozen=True)
class RejectedCandidateRecord:
    """Isolated candidate filtered out during context validation."""

    studio_id: str
    studio_name: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "studio_id": self.studio_id,
            "studio_name": self.studio_name,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ParsedContextBundle:
    """Output bundle combining normalized session request and accepted/rejected candidates."""

    session: PotterSessionRequest
    candidates: tuple[StudioSessionCandidate, ...]
    rejected: tuple[RejectedCandidateRecord, ...] = field(default_factory=tuple)
    craft_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "session": self.session.to_dict(),
            "accepted_count": len(self.candidates),
            "rejected_count": len(self.rejected),
            "craft_counts": dict(self.craft_counts),
            "rejected": [item.to_dict() for item in self.rejected],
        }
