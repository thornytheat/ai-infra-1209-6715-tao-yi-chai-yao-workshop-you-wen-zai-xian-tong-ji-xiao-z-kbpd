"""Public service facade for calibrated ceramic studio fine-ranking with config_hash caching."""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Sequence

from ceramic_studio_rank.core.pottery_wal_store import (
    GLOBAL_EPOCH_BUS,
    PolicyEpochBus,
    canonical_config_hash,
)
from ceramic_studio_rank.glaze_welford.contracts import CohortFeatureBaseline
from ceramic_studio_rank.glaze_welford.service import GlazeWelfordService
from ceramic_studio_rank.potter_ctx_in.contracts import (
    PotterSessionRequest,
    StudioSessionCandidate,
)
from ceramic_studio_rank.studio_fine_score.calibrated_scorer import (
    compute_studio_aspect_logits,
    helmholtz_free_energy,
    quantize_probs_unity,
    shifted_softmax,
    stable_sigmoid,
)
from ceramic_studio_rank.studio_fine_score.contracts import (
    BatchFineScoreResult,
    FineRankPolicySpec,
    FineScoreError,
    OodRejectedStudio,
    ScoredStudioCandidate,
)


class StudioFineScoreService:
    """Scores studio candidates with temperature calibration, OOD guard, and batch invariance."""

    def __init__(
        self,
        epoch_bus: PolicyEpochBus | None = None,
        namespace: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cache: dict[str, BatchFineScoreResult] = {}
        self._active_config_hash: str | None = None
        self._cache_invalidations = 0
        self._epoch_bus = epoch_bus or GLOBAL_EPOCH_BUS
        if namespace is not None:
            self._epoch_bus.subscribe(namespace, "studio_fine_score", self._on_epoch_change)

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

    def score_batch(
        self,
        session: PotterSessionRequest,
        candidates: Sequence[StudioSessionCandidate],
        policy: FineRankPolicySpec,
        baseline: CohortFeatureBaseline | None = None,
        valid_mask: Sequence[bool] | None = None,
        use_cache: bool = True,
    ) -> BatchFineScoreResult:
        """Score a batch of studio candidates with strict valid_mask batch invariance."""
        if valid_mask is not None and len(valid_mask) != len(candidates):
            raise FineScoreError(
                "MASK_LENGTH_MISMATCH", "valid_mask length must match candidates length"
            )

        with self._lock:
            if self._active_config_hash is not None and self._active_config_hash != policy.config_hash:
                self._cache.clear()
                self._cache_invalidations += 1
            self._active_config_hash = policy.config_hash

        mask = list(valid_mask) if valid_mask is not None else [True] * len(candidates)
        valid_indices = [idx for idx, flag in enumerate(mask) if flag]

        cache_key = canonical_config_hash(
            {
                "config_hash": policy.config_hash,
                "session": session.to_dict(),
                "studios": [candidates[i].to_dict() for i in valid_indices],
                "ood_overrides": [candidates[i].ood_signal_override for i in valid_indices],
                "baseline": baseline.to_dict() if baseline is not None else None,
            }
        )

        if use_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None and cached.config_hash == policy.config_hash:
                    return BatchFineScoreResult(
                        config_hash=cached.config_hash,
                        policy_version=cached.policy_version,
                        scored=cached.scored,
                        ood_rejected=cached.ood_rejected,
                        batch_prob_sum=cached.batch_prob_sum,
                        cache_hit=True,
                    )

        welford = GlazeWelfordService(variance_eps=policy.variance_eps)
        resolved_baseline, norm_list = welford.normalize_batch(
            candidates, baseline=baseline, valid_mask=mask
        )
        _ = resolved_baseline

        accepted_raw: list[tuple[StudioSessionCandidate, tuple[float, float, float], list[Decimal], float, float, float, float, bool, bool]] = []
        ood_rejected: list[OodRejectedStudio] = []

        for idx in valid_indices:
            cand = candidates[idx]
            norm_feat = norm_list[idx]
            assert norm_feat is not None
            aspect_logits, raw_logit, craft_matched, skill_matched = compute_studio_aspect_logits(
                cand, norm_feat, session, policy
            )
            energy = helmholtz_free_energy(aspect_logits, temperature=policy.temperature)
            is_ood = (
                energy > policy.ood_energy_threshold
                or norm_feat.max_abs_z > policy.max_abs_feature_z
                or cand.ood_signal_override is not None
            )
            if is_ood:
                ood_rejected.append(
                    OodRejectedStudio(
                        studio_id=cand.studio_id,
                        studio_name=cand.studio_name,
                        reason_code="OOD_ENERGY_REJECTED",
                        helmholtz_free_energy=energy,
                        max_abs_z=norm_feat.max_abs_z,
                    )
                )
                continue

            aspect_probs = quantize_probs_unity(
                shifted_softmax(aspect_logits, temperature=policy.temperature)
            )
            calibrated_score = stable_sigmoid(raw_logit / policy.temperature)
            accepted_raw.append(
                (
                    cand,
                    aspect_logits,
                    aspect_probs,
                    raw_logit,
                    calibrated_score,
                    energy,
                    norm_feat.max_abs_z,
                    craft_matched,
                    skill_matched,
                )
            )

        if accepted_raw:
            raw_logits = [item[3] for item in accepted_raw]
            batch_float_probs = shifted_softmax(raw_logits, temperature=policy.temperature)
            batch_dec_probs = quantize_probs_unity(batch_float_probs)
            batch_prob_sum = sum(batch_dec_probs, Decimal("0.000000"))
        else:
            batch_dec_probs = []
            batch_prob_sum = Decimal("0.000000")

        scored_items: list[ScoredStudioCandidate] = []
        for idx, item in enumerate(accepted_raw):
            (
                cand,
                aspect_logits,
                aspect_probs,
                raw_logit,
                calibrated_score,
                energy,
                max_abs_z,
                craft_matched,
                skill_matched,
            ) = item
            scored_items.append(
                ScoredStudioCandidate(
                    candidate=cand,
                    aspect_logits=aspect_logits,
                    aspect_probs_decimal=(aspect_probs[0], aspect_probs[1], aspect_probs[2]),
                    raw_logit=raw_logit,
                    calibrated_score=calibrated_score,
                    batch_softmax_prob=batch_dec_probs[idx],
                    helmholtz_free_energy=energy,
                    max_abs_z=max_abs_z,
                    craft_matched=craft_matched,
                    skill_matched=skill_matched,
                )
            )

        scored_items.sort(
            key=lambda s: (-s.calibrated_score, s.candidate.studio_id)
        )

        result = BatchFineScoreResult(
            config_hash=policy.config_hash,
            policy_version=policy.policy_version,
            scored=tuple(scored_items),
            ood_rejected=tuple(ood_rejected),
            batch_prob_sum=batch_prob_sum,
            cache_hit=False,
        )

        if use_cache:
            with self._lock:
                self._cache[cache_key] = result

        return result
