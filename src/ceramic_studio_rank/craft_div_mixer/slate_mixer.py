"""Largest-remainder Hamilton quota allocation and sliding-window craft diversity mixing."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from typing import Sequence

from ceramic_studio_rank.craft_div_mixer.contracts import (
    CraftDiversityError,
    DiversityPolicySpec,
    MixedSlateResult,
    MixedStudioSlot,
    QuotaAllocationReport,
)
from ceramic_studio_rank.studio_fine_score.contracts import ScoredStudioCandidate


def allocate_hamilton_quotas(
    target_slots: int,
    craft_shares: dict[str, Decimal],
    supply_caps: dict[str, int] | None = None,
) -> QuotaAllocationReport:
    """Allocate integer craft slots via Decimal largest-remainder (Hamilton) conservation."""
    if target_slots < 0:
        raise CraftDiversityError("NEGATIVE_SLOTS", "target_slots must be non-negative")
    if not craft_shares:
        raise CraftDiversityError("EMPTY_SHARES", "craft_shares cannot be empty")

    cleaned_shares: dict[str, Decimal] = {}
    for craft, val in sorted(craft_shares.items()):
        dec = Decimal(str(val))
        if not dec.is_finite() or dec < Decimal("0"):
            raise CraftDiversityError(
                "INVALID_CRAFT_SHARE", f"Invalid share {val} for craft '{craft}'"
            )
        cleaned_shares[craft] = dec

    share_sum = sum(cleaned_shares.values(), Decimal("0"))
    if share_sum <= Decimal("0"):
        raise CraftDiversityError("ZERO_SHARE_SUM", "Sum of craft_shares must be positive")

    if target_slots == 0:
        zeros = {k: 0 for k in cleaned_shares}
        return QuotaAllocationReport(
            target_slots=0,
            theoretical_quotas=zeros,
            effective_quotas=dict(zeros),
            theoretical_sum=0,
            effective_sum=0,
            share_sum=share_sum,
        )

    exact_quotas: dict[str, Decimal] = {
        k: (share / share_sum) * Decimal(target_slots)
        for k, share in cleaned_shares.items()
    }
    floors: dict[str, int] = {
        k: int(q.to_integral_value(rounding=ROUND_DOWN))
        for k, q in exact_quotas.items()
    }
    remainder_slots = target_slots - sum(floors.values())
    ranked_remainders = sorted(
        cleaned_shares.keys(),
        key=lambda k: (-(exact_quotas[k] - Decimal(floors[k])), -cleaned_shares[k], k),
    )
    theoretical = dict(floors)
    for idx in range(remainder_slots):
        chosen_craft = ranked_remainders[idx % len(ranked_remainders)]
        theoretical[chosen_craft] += 1

    effective = dict(theoretical)
    if supply_caps is not None:
        caps = {k: max(0, int(supply_caps.get(k, 0))) for k in cleaned_shares}
        total_supply = sum(caps.values())
        capped_target = min(target_slots, total_supply)
        surplus = 0
        for craft in list(effective.keys()):
            if effective[craft] > caps[craft]:
                surplus += effective[craft] - caps[craft]
                effective[craft] = caps[craft]
        while surplus > 0 and sum(effective.values()) < capped_target:
            candidates = [k for k in sorted(cleaned_shares.keys()) if effective[k] < caps[k]]
            if not candidates:
                break
            candidates.sort(
                key=lambda k: (
                    -(exact_quotas[k] - Decimal(effective[k])),
                    -cleaned_shares[k],
                    k,
                )
            )
            best = candidates[0]
            effective[best] += 1
            surplus -= 1

    return QuotaAllocationReport(
        target_slots=target_slots,
        theoretical_quotas=theoretical,
        effective_quotas=effective,
        theoretical_sum=sum(theoretical.values()),
        effective_sum=sum(effective.values()),
        share_sum=share_sum,
    )


def mix_craft_diverse_slate(
    scored_candidates: Sequence[ScoredStudioCandidate],
    target_slots: int,
    policy: DiversityPolicySpec,
) -> MixedSlateResult:
    """Select and reorder scored studios using sliding-window glaze/craft diversity constraints."""
    if target_slots < 0:
        raise CraftDiversityError("NEGATIVE_SLOTS", "target_slots must be non-negative")
    if policy.sliding_window_size < 1:
        raise CraftDiversityError(
            "INVALID_WINDOW_SIZE", "sliding_window_size must be >= 1"
        )

    supply_counts: dict[str, int] = {}
    for item in scored_candidates:
        craft = item.candidate.primary_craft
        supply_counts[craft] = supply_counts.get(craft, 0) + 1

    quota_report = allocate_hamilton_quotas(
        target_slots=target_slots,
        craft_shares=policy.craft_shares,
        supply_caps=supply_counts,
    )

    if not scored_candidates or target_slots == 0:
        return MixedSlateResult(
            slots=(),
            quota_report=quota_report,
            adjacent_craft_collisions=0,
            adjacent_glaze_collisions=0,
        )

    pool = sorted(
        scored_candidates,
        key=lambda s: (-s.calibrated_score, s.candidate.studio_id),
    )
    remaining_quota = dict(quota_report.effective_quotas)
    selected: list[MixedStudioSlot] = []
    chosen_crafts: list[str] = []
    chosen_glazes: list[str] = []
    # Incremental bounded-window frequency counters avoid re-scanning the recent window
    # (and rebuilding generator objects) for every candidate on every pick.
    window = policy.sliding_window_size
    recent_craft_counts: dict[str, int] = {}
    recent_glaze_counts: dict[str, int] = {}
    pool_craft_counts: dict[str, int] = {}
    for item in pool:
        pool_craft_counts[item.candidate.primary_craft] = (
            pool_craft_counts.get(item.candidate.primary_craft, 0) + 1
        )

    slots_to_pick = min(target_slots, len(pool))
    # Hoist policy scalars and bound methods out of the hot inner scan so the O(n * k)
    # loop does not re-resolve the same attributes/dict lookups for every candidate.
    hard_no_adjacent = policy.enforce_hard_no_adjacent_same_craft
    craft_penalty_w = policy.same_craft_penalty
    glaze_penalty_w = policy.same_glaze_penalty
    quota_boost_w = policy.quota_boost_weight
    for rank_idx in range(1, slots_to_pick + 1):
        prev_craft = chosen_crafts[-1] if chosen_crafts else None

        # A different craft remains available in the pool iff it holds 2+ distinct crafts.
        has_non_adjacent_craft = prev_craft is not None and len(pool_craft_counts) > 1

        best_idx = 0
        best_score = -1e18
        best_penalty = 0.0
        best_bonus = 0.0
        best_reason = "PRIMARY_TOP"

        top_base_id = pool[0].candidate.studio_id
        top_base_craft = pool[0].candidate.primary_craft
        recent_craft_get = recent_craft_counts.get
        recent_glaze_get = recent_glaze_counts.get
        quota_get = remaining_quota.get
        for idx, cand_scored in enumerate(pool):
            cand = cand_scored.candidate
            craft = cand.primary_craft
            glaze = cand.glaze_family

            if hard_no_adjacent and has_non_adjacent_craft and craft == prev_craft:
                continue

            craft_repeats = recent_craft_get(craft, 0)
            glaze_repeats = recent_glaze_get(glaze, 0)
            penalty = craft_repeats * craft_penalty_w + glaze_repeats * glaze_penalty_w
            quota_need = quota_get(craft, 0)
            bonus = quota_boost_w if quota_need > 0 else 0.0
            adjusted = cand_scored.calibrated_score - penalty + bonus

            if (adjusted, -idx) > (best_score, -best_idx) or best_score < -1e17:
                best_score = adjusted
                best_idx = idx
                best_penalty = penalty
                best_bonus = bonus
                cand_id = cand.studio_id
                if prev_craft is not None and cand_id != top_base_id and top_base_craft == prev_craft:
                    best_reason = "NO_ADJACENT_CRAFT_SWAP"
                elif quota_need > 0 and cand_id != top_base_id:
                    best_reason = "QUOTA_BALANCE_PROMOTED"
                elif prev_craft is not None and craft == prev_craft:
                    best_reason = "RELAXED_POOL_EXHAUSTED"
                else:
                    best_reason = "PRIMARY_TOP"

        chosen = pool.pop(best_idx)
        craft = chosen.candidate.primary_craft
        glaze_family = chosen.candidate.glaze_family
        # Maintain the remaining-pool distinct-craft counter incrementally.
        pool_craft_counts[craft] -= 1
        if pool_craft_counts[craft] == 0:
            del pool_craft_counts[craft]
        if remaining_quota.get(craft, 0) > 0:
            remaining_quota[craft] -= 1

        # Slide the bounded window: evict the entry that falls out before adding the new one.
        if len(chosen_crafts) >= window:
            old_craft = chosen_crafts[-window]
            old_glaze = chosen_glazes[-window]
            recent_craft_counts[old_craft] -= 1
            if recent_craft_counts[old_craft] == 0:
                del recent_craft_counts[old_craft]
            recent_glaze_counts[old_glaze] -= 1
            if recent_glaze_counts[old_glaze] == 0:
                del recent_glaze_counts[old_glaze]
        recent_craft_counts[craft] = recent_craft_counts.get(craft, 0) + 1
        recent_glaze_counts[glaze_family] = recent_glaze_counts.get(glaze_family, 0) + 1
        chosen_crafts.append(craft)
        chosen_glazes.append(glaze_family)
        selected.append(
            MixedStudioSlot(
                rank_pos=rank_idx,
                scored=chosen,
                diversity_adjusted_score=best_score,
                diversity_penalty=best_penalty,
                quota_bonus=best_bonus,
                diversity_reason=best_reason,
            )
        )

    craft_collisions = sum(
        1 for i in range(1, len(selected))
        if selected[i].scored.candidate.primary_craft == selected[i - 1].scored.candidate.primary_craft
    )
    glaze_collisions = sum(
        1 for i in range(1, len(selected))
        if selected[i].scored.candidate.glaze_family == selected[i - 1].scored.candidate.glaze_family
    )

    return MixedSlateResult(
        slots=tuple(selected),
        quota_report=quota_report,
        adjacent_craft_collisions=craft_collisions,
        adjacent_glaze_collisions=glaze_collisions,
    )
