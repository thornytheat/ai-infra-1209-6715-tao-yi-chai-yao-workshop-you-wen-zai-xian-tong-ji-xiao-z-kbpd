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
from ceramic_studio_rank.glaze_welford.welford_scaler import (
    fit_cohort_baseline,
    normalize_candidate_with_baseline,
)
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

# Per-candidate accepted tuple prior to cohort-wide softmax probability assignment.
AcceptedRow = tuple[
    StudioSessionCandidate,
    tuple[float, float, float],
    list[Decimal] | None,
    float,
    float,
    float,
    float,
    bool,
    bool,
]

# Placeholder used when the expensive per-candidate aspect Decimal softmax is deferred.
# It is only ever present on rows that do not make the final slate; surfaced rows are
# backfilled with real values before results leave the engine.
_ASPECT_PLACEHOLDER: list[Decimal] | None = None


class StudioFineScoreService:
    """Scores studio candidates with temperature calibration, OOD guard, and batch invariance.

    Split-batch processing (``score_in_chunks``) freezes a single Welford baseline over the
    full candidate cohort, normalizes every chunk against that same baseline, and applies one
    global softmax across every accepted candidate. Chunk boundaries, candidate ordering, and
    gap-filling therefore never change a candidate's calibrated score, batch probability, or
    final rank relative to the whole-batch run. Chunking only bounds peak working memory.
    """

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

    def _build_cache_key(
        self,
        policy: FineRankPolicySpec,
        session: PotterSessionRequest,
        valid_candidates: Sequence[StudioSessionCandidate],
        baseline: CohortFeatureBaseline | None,
    ) -> str:
        # Order-insensitive (sorted by studio_id) so shuffled, split, or gap-filled requests
        # for the same cohort share an entry. Every policy hyperparameter is included so a
        # pinned retry under a different epoch never collides on config_hash alone.
        ordered = sorted(valid_candidates, key=lambda c: c.studio_id)
        return canonical_config_hash(
            {
                "config_hash": policy.config_hash,
                "policy": {
                    "policy_version": policy.policy_version,
                    "yield_weight": policy.yield_weight,
                    "temp_stability_weight": policy.temp_stability_weight,
                    "rating_weight": policy.rating_weight,
                    "craft_match_bonus": policy.craft_match_bonus,
                    "skill_alignment_bonus": policy.skill_alignment_bonus,
                    "temperature": policy.temperature,
                    "ood_energy_threshold": policy.ood_energy_threshold,
                    "max_abs_feature_z": policy.max_abs_feature_z,
                    "variance_eps": policy.variance_eps,
                },
                "session": session.to_dict(),
                "studios": [c.to_dict() for c in ordered],
                "ood_overrides": [c.ood_signal_override for c in ordered],
                "baseline": baseline.to_dict() if baseline is not None else None,
            }
        )

    def _evaluate_candidate(
        self,
        cand: StudioSessionCandidate,
        session: PotterSessionRequest,
        policy: FineRankPolicySpec,
        baseline: CohortFeatureBaseline,
        include_aspect_detail: bool = True,
    ) -> tuple[AcceptedRow | None, OodRejectedStudio | None]:
        """Normalize and score one candidate against the frozen cohort baseline (O(1)).

        When ``include_aspect_detail`` is False the per-candidate three-axis Decimal
        softmax (purely diagnostic) is deferred; ranking-relevant values are unchanged.
        """
        norm_feat = normalize_candidate_with_baseline(cand, baseline)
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
            return None, OodRejectedStudio(
                studio_id=cand.studio_id,
                studio_name=cand.studio_name,
                reason_code="OOD_ENERGY_REJECTED",
                helmholtz_free_energy=energy,
                max_abs_z=norm_feat.max_abs_z,
            )

        aspect_probs = (
            quantize_probs_unity(
                shifted_softmax(aspect_logits, temperature=policy.temperature)
            )
            if include_aspect_detail
            else _ASPECT_PLACEHOLDER
        )
        calibrated_score = stable_sigmoid(raw_logit / policy.temperature)
        return (
            cand,
            aspect_logits,
            aspect_probs,
            raw_logit,
            calibrated_score,
            energy,
            norm_feat.max_abs_z,
            craft_matched,
            skill_matched,
        ), None

    def _score_subset(
        self,
        session: PotterSessionRequest,
        subset: Sequence[StudioSessionCandidate],
        policy: FineRankPolicySpec,
        baseline: CohortFeatureBaseline,
        include_aspect_detail: bool = True,
    ) -> tuple[list[AcceptedRow], list[OodRejectedStudio]]:
        """Score only the candidates in ``subset`` against the shared frozen baseline."""
        accepted: list[AcceptedRow] = []
        rejected: list[OodRejectedStudio] = []
        for cand in subset:
            row, ood = self._evaluate_candidate(
                cand, session, policy, baseline, include_aspect_detail
            )
            if ood is not None:
                rejected.append(ood)
            else:
                assert row is not None
                accepted.append(row)
        return accepted, rejected

    def backfill_aspect_detail(
        self,
        scored: Sequence[ScoredStudioCandidate],
        session: PotterSessionRequest,
        policy: FineRankPolicySpec,
        baseline: CohortFeatureBaseline,
    ) -> tuple[ScoredStudioCandidate, ...]:
        """Recompute the diagnostic three-axis Decimal probs for surfaced candidates only."""
        backfilled: list[ScoredStudioCandidate] = []
        welford = GlazeWelfordService(variance_eps=policy.variance_eps)
        for item in scored:
            norm_feat = welford.normalize_one(item.candidate, baseline)
            aspect_logits, _, _, _ = compute_studio_aspect_logits(
                item.candidate, norm_feat, session, policy
            )
            aspect_probs = quantize_probs_unity(
                shifted_softmax(aspect_logits, temperature=policy.temperature)
            )
            backfilled.append(
                ScoredStudioCandidate(
                    candidate=item.candidate,
                    aspect_logits=item.aspect_logits,
                    aspect_probs_decimal=(
                        aspect_probs[0],
                        aspect_probs[1],
                        aspect_probs[2],
                    ),
                    raw_logit=item.raw_logit,
                    calibrated_score=item.calibrated_score,
                    batch_softmax_prob=item.batch_softmax_prob,
                    helmholtz_free_energy=item.helmholtz_free_energy,
                    max_abs_z=item.max_abs_z,
                    craft_matched=item.craft_matched,
                    skill_matched=item.skill_matched,
                )
            )
        return tuple(backfilled)

    @staticmethod
    def _assemble_scored(
        accepted_raw: Sequence[AcceptedRow],
        batch_dec_probs: Sequence[Decimal],
    ) -> list[ScoredStudioCandidate]:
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
            if aspect_probs is None:
                # Deferred diagnostic detail: neutral zero-Decimal placeholder until the
                # engine backfills only the candidates that reach the final slate.
                zero = Decimal("0.000000")
                aspect_prob_tuple = (zero, zero, zero)
            else:
                aspect_prob_tuple = (
                    aspect_probs[0],
                    aspect_probs[1],
                    aspect_probs[2],
                )
            scored_items.append(
                ScoredStudioCandidate(
                    candidate=cand,
                    aspect_logits=aspect_logits,
                    aspect_probs_decimal=aspect_prob_tuple,
                    raw_logit=raw_logit,
                    calibrated_score=calibrated_score,
                    batch_softmax_prob=batch_dec_probs[idx],
                    helmholtz_free_energy=energy,
                    max_abs_z=max_abs_z,
                    craft_matched=craft_matched,
                    skill_matched=skill_matched,
                )
            )
        # Deterministic total order: score desc, then stable studio_id tiebreak.
        scored_items.sort(key=lambda s: (-s.calibrated_score, s.candidate.studio_id))
        return scored_items

    def _finalize(
        self,
        policy: FineRankPolicySpec,
        accepted_raw: list[AcceptedRow],
        ood_rejected: list[OodRejectedStudio],
    ) -> BatchFineScoreResult:
        """Apply the single cohort-wide softmax and build the immutable result."""
        if accepted_raw:
            batch_dec_probs = quantize_probs_unity(
                shifted_softmax(
                    [item[3] for item in accepted_raw],
                    temperature=policy.temperature,
                )
            )
            batch_prob_sum = sum(batch_dec_probs, Decimal("0.000000"))
        else:
            batch_dec_probs = []
            batch_prob_sum = Decimal("0.000000")

        scored_items = self._assemble_scored(accepted_raw, batch_dec_probs)
        ood_rejected.sort(key=lambda o: o.studio_id)
        return BatchFineScoreResult(
            config_hash=policy.config_hash,
            policy_version=policy.policy_version,
            scored=tuple(scored_items),
            ood_rejected=tuple(ood_rejected),
            batch_prob_sum=batch_prob_sum,
            cache_hit=False,
        )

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
        valid_candidates = [candidates[i] for i, flag in enumerate(mask) if flag]
        # Skip the expensive cohort-wide hash when caching is disabled (the common
        # orchestration path), since the key would never be read or written.
        cache_key = (
            self._build_cache_key(policy, session, valid_candidates, baseline)
            if use_cache
            else None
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

        frozen_baseline = baseline or fit_cohort_baseline(
            valid_candidates, variance_eps=policy.variance_eps
        )
        accepted_raw, ood_rejected = self._score_subset(
            session, valid_candidates, policy, frozen_baseline
        )
        result = self._finalize(policy, accepted_raw, ood_rejected)

        if use_cache:
            with self._lock:
                self._cache[cache_key] = result
        return result

    def score_in_chunks(
        self,
        session: PotterSessionRequest,
        candidates: Sequence[StudioSessionCandidate],
        policy: FineRankPolicySpec,
        chunk_size: int,
        valid_mask: Sequence[bool] | None = None,
        baseline: CohortFeatureBaseline | None = None,
        use_cache: bool = True,
        include_aspect_detail: bool | None = None,
    ) -> BatchFineScoreResult:
        """Score a large candidate pool in bounded-size chunks while staying batch-identical.

        The Welford baseline is fit once over the full valid cohort (or taken from the
        caller-supplied frozen baseline), each chunk is normalized against that same baseline
        in O(chunk) work, and one global softmax spans all accepted candidates. The merged
        output is exactly what ``score_batch`` produces for the whole pool at once.

        ``include_aspect_detail`` defaults to lazy (None): small cohorts eagerly compute the
        diagnostic three-axis Decimal probs for every candidate, while large cohorts defer
        them. Surfaced rows are backfilled by the engine so external results stay identical.
        """
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise FineScoreError("INVALID_CHUNK_SIZE", "chunk_size must be a positive integer")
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
        valid_candidates = [candidates[i] for i, flag in enumerate(mask) if flag]
        # Skip the expensive cohort-wide hash when caching is disabled (the common
        # orchestration path), since the key would never be read or written.
        cache_key = (
            self._build_cache_key(policy, session, valid_candidates, baseline)
            if use_cache
            else None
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

        # Freeze one cohort-wide baseline before any chunk is scored.
        if baseline is None:
            frozen_baseline = fit_cohort_baseline(
                valid_candidates, variance_eps=policy.variance_eps
            )
        else:
            frozen_baseline = baseline

        # Below this cohort size the per-candidate diagnostic Decimal softmax is cheap
        # enough to keep eagerly (preserves the small-batch contract); above it the detail
        # is deferred and only final-slate candidates are backfilled by the engine.
        lazy_threshold = 256
        if include_aspect_detail is None:
            include_aspect_detail = len(valid_candidates) <= lazy_threshold

        # Streaming: only one chunk's candidates are normalized/evaluated at a time, so
        # peak scratch memory scales with chunk_size rather than the full cohort.
        accepted_raw: list[AcceptedRow] = []
        ood_rejected: list[OodRejectedStudio] = []
        for start in range(0, len(valid_candidates), chunk_size):
            subset = valid_candidates[start : start + chunk_size]
            chunk_accepted, chunk_ood = self._score_subset(
                session, subset, policy, frozen_baseline, include_aspect_detail
            )
            accepted_raw.extend(chunk_accepted)
            ood_rejected.extend(chunk_ood)

        result = self._finalize(policy, accepted_raw, ood_rejected)

        if use_cache:
            with self._lock:
                self._cache[cache_key] = result
        return result
