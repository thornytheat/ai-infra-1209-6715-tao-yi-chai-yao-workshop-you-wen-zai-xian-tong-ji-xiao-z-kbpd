"""Half-open UTC interval arithmetic and exponential kiln unsealing urgency decay."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Sequence

from ceramic_studio_rank.craft_div_mixer.contracts import MixedStudioSlot
from ceramic_studio_rank.firing_win_rerank.contracts import (
    ExpiredOrOutsideWindowItem,
    FiringWindowError,
    FiringWindowPolicySpec,
    FiringWindowRerankResult,
    KilnUrgencySlot,
)
from ceramic_studio_rank.potter_ctx_in.contracts import PotterSessionRequest


def half_open_contains(start_utc: datetime, end_utc: datetime, probe_utc: datetime) -> bool:
    """Strict half-open membership: start_utc <= probe_utc < end_utc."""
    s = start_utc.astimezone(timezone.utc)
    e = end_utc.astimezone(timezone.utc)
    p = probe_utc.astimezone(timezone.utc)
    return s <= p < e


def half_open_overlaps(
    a_start: datetime,
    a_end: datetime,
    b_start: datetime,
    b_end: datetime,
) -> bool:
    """Strict half-open interval overlap: max(a_start, b_start) < min(a_end, b_end)."""
    return max(a_start.astimezone(timezone.utc), b_start.astimezone(timezone.utc)) < min(
        a_end.astimezone(timezone.utc), b_end.astimezone(timezone.utc)
    )


def classify_kiln_window(
    unseal_start: datetime,
    unseal_end: datetime,
    session_start: datetime,
    session_end: datetime,
    reference_utc: datetime,
    preheat_horizon_hours: float,
) -> tuple[bool, str, float]:
    """Classify kiln unsealing window eligibility and countdown hours using [start, end)."""
    u_start = unseal_start.astimezone(timezone.utc)
    u_end = unseal_end.astimezone(timezone.utc)
    ref = reference_utc.astimezone(timezone.utc)

    if u_end <= ref:
        return False, "EXPIRED_WINDOW", 0.0

    if not half_open_overlaps(u_start, u_end, session_start, session_end):
        return False, "OUTSIDE_WINDOW", 0.0

    if half_open_contains(u_start, u_end, ref):
        remaining_hours = (u_end - ref).total_seconds() / 3600.0
        status = "IMMINENT_UNSEAL" if remaining_hours <= 2.0 else "ACTIVE_UNSEAL_WINDOW"
        return True, status, max(0.0, remaining_hours)

    wait_hours = (u_start - ref).total_seconds() / 3600.0
    if wait_hours > preheat_horizon_hours:
        return False, "OUTSIDE_PREHEAT_HORIZON", wait_hours
    status = "IMMINENT_UNSEAL" if wait_hours <= 4.0 else "PREHEAT_UPCOMING"
    return True, status, max(0.0, wait_hours)


def compute_urgency_decay_boost(
    countdown_hours: float,
    half_life_hours: float,
    imminent_boost_weight: float,
) -> float:
    """Compute exponential kiln unsealing urgency boost with half-life decay."""
    if not math.isfinite(half_life_hours) or half_life_hours <= 0.0:
        raise FiringWindowError("INVALID_HALF_LIFE", "urgency_half_life_hours must be > 0")
    if not math.isfinite(imminent_boost_weight) or imminent_boost_weight < 0.0:
        raise FiringWindowError(
            "INVALID_BOOST_WEIGHT", "imminent_boost_weight must be >= 0"
        )
    clamped_hours = max(0.0, float(countdown_hours))
    decay = math.exp(-math.log(2.0) * clamped_hours / half_life_hours)
    return imminent_boost_weight * decay


def rerank_by_firing_window(
    mixed_slots: Sequence[MixedStudioSlot],
    session: PotterSessionRequest,
    policy: FiringWindowPolicySpec,
    reference_utc: datetime | None = None,
) -> FiringWindowRerankResult:
    """Apply kiln unsealing countdown urgency reranking with empty-pool guard."""
    if policy.urgency_half_life_hours <= 0.0:
        raise FiringWindowError("INVALID_HALF_LIFE", "urgency_half_life_hours must be > 0")

    if not mixed_slots:
        return FiringWindowRerankResult(
            config_hash=policy.config_hash,
            policy_version=policy.policy_version,
            status_code="EMPTY_CANDIDATE_POOL",
            final_slots=(),
            filtered_out=(),
            adjacent_craft_collisions=0,
            cache_hit=False,
        )

    ref_time = (reference_utc or session.session_start_utc).astimezone(timezone.utc)
    eligible: list[KilnUrgencySlot] = []
    filtered_out: list[ExpiredOrOutsideWindowItem] = []

    for slot in mixed_slots:
        cand = slot.scored.candidate
        ok, status, countdown_hours = classify_kiln_window(
            unseal_start=cand.unseal_start_utc,
            unseal_end=cand.unseal_end_utc,
            session_start=session.session_start_utc,
            session_end=session.session_end_utc,
            reference_utc=ref_time,
            preheat_horizon_hours=policy.preheat_horizon_hours,
        )
        start_iso = cand.unseal_start_utc.isoformat().replace("+00:00", "Z")
        end_iso = cand.unseal_end_utc.isoformat().replace("+00:00", "Z")

        if not ok:
            filtered_out.append(
                ExpiredOrOutsideWindowItem(
                    studio_id=cand.studio_id,
                    studio_name=cand.studio_name,
                    reason_code=status,
                    unseal_start_utc=start_iso,
                    unseal_end_utc=end_iso,
                )
            )
            continue

        boost = compute_urgency_decay_boost(
            countdown_hours=countdown_hours,
            half_life_hours=policy.urgency_half_life_hours,
            imminent_boost_weight=policy.imminent_boost_weight,
        )
        final_score = slot.diversity_adjusted_score + boost
        eligible.append(
            KilnUrgencySlot(
                final_rank=0,
                studio_id=cand.studio_id,
                studio_name=cand.studio_name,
                primary_craft=cand.primary_craft,
                glaze_family=cand.glaze_family,
                base_diversity_score=slot.diversity_adjusted_score,
                urgency_decay_boost=boost,
                final_rerank_score=final_score,
                countdown_hours=countdown_hours,
                window_status=status,
                unseal_start_utc=start_iso,
                unseal_end_utc=end_iso,
            )
        )

    if not eligible:
        return FiringWindowRerankResult(
            config_hash=policy.config_hash,
            policy_version=policy.policy_version,
            status_code="ALL_WINDOWS_CLOSED",
            final_slots=(),
            filtered_out=tuple(filtered_out),
            adjacent_craft_collisions=0,
            cache_hit=False,
        )

    ordered = sorted(
        eligible,
        key=lambda s: (-s.final_rerank_score, s.studio_id),
    )

    # Guard against accidental craft collision within narrow tie margin
    arranged: list[KilnUrgencySlot] = []
    remaining = list(ordered)
    while remaining:
        if not arranged:
            picked = remaining.pop(0)
        else:
            prev_craft = arranged[-1].primary_craft
            top_score = remaining[0].final_rerank_score
            pick_idx = 0
            if remaining[0].primary_craft == prev_craft:
                for idx in range(1, len(remaining)):
                    if (
                        remaining[idx].primary_craft != prev_craft
                        and (top_score - remaining[idx].final_rerank_score) <= policy.craft_tie_guard_margin
                    ):
                        pick_idx = idx
                        break
            picked = remaining.pop(pick_idx)
        arranged.append(picked)

    numbered = [
        KilnUrgencySlot(
            final_rank=idx,
            studio_id=item.studio_id,
            studio_name=item.studio_name,
            primary_craft=item.primary_craft,
            glaze_family=item.glaze_family,
            base_diversity_score=item.base_diversity_score,
            urgency_decay_boost=item.urgency_decay_boost,
            final_rerank_score=item.final_rerank_score,
            countdown_hours=item.countdown_hours,
            window_status=item.window_status,
            unseal_start_utc=item.unseal_start_utc,
            unseal_end_utc=item.unseal_end_utc,
        )
        for idx, item in enumerate(arranged, start=1)
    ]

    collisions = sum(
        1 for i in range(1, len(numbered))
        if numbered[i].primary_craft == numbered[i - 1].primary_craft
    )

    return FiringWindowRerankResult(
        config_hash=policy.config_hash,
        policy_version=policy.policy_version,
        status_code="OK",
        final_slots=tuple(numbered),
        filtered_out=tuple(filtered_out),
        adjacent_craft_collisions=collisions,
        cache_hit=False,
    )
