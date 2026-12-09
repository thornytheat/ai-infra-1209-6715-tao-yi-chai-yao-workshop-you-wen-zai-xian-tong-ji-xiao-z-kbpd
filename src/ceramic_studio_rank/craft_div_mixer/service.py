"""Public service facade for craft diversity mixing and Hamilton quota conservation."""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from ceramic_studio_rank.craft_div_mixer.contracts import (
    DiversityPolicySpec,
    MixedSlateResult,
    QuotaAllocationReport,
)
from ceramic_studio_rank.craft_div_mixer.slate_mixer import (
    allocate_hamilton_quotas,
    mix_craft_diverse_slate,
)
from ceramic_studio_rank.studio_fine_score.contracts import ScoredStudioCandidate


class CraftDivMixerService:
    """Applies sliding-window glaze/craft mixing and largest-remainder quota allocation."""

    def compute_quotas(
        self,
        target_slots: int,
        craft_shares: dict[str, Decimal],
        supply_caps: dict[str, int] | None = None,
    ) -> QuotaAllocationReport:
        """Compute Hamilton quota allocation strictly conserving target_slots."""
        return allocate_hamilton_quotas(
            target_slots=target_slots,
            craft_shares=craft_shares,
            supply_caps=supply_caps,
        )

    def mix_slate(
        self,
        scored_candidates: Sequence[ScoredStudioCandidate],
        target_slots: int,
        policy: DiversityPolicySpec | None = None,
    ) -> MixedSlateResult:
        """Reorder fine-scored ceramic studios to prevent consecutive craft repetition."""
        resolved_policy = policy or DiversityPolicySpec()
        return mix_craft_diverse_slate(
            scored_candidates=scored_candidates,
            target_slots=target_slots,
            policy=resolved_policy,
        )
