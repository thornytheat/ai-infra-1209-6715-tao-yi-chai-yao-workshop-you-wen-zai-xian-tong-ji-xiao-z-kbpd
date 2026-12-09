"""Public service facade for online Welford glaze and kiln feature normalization."""

from __future__ import annotations

from typing import Iterable, Sequence

from ceramic_studio_rank.glaze_welford.contracts import (
    CohortFeatureBaseline,
    NormalizedStudioFeatures,
    WelfordFeatureStats,
)
from ceramic_studio_rank.glaze_welford.welford_scaler import (
    OnlineWelfordAccumulator,
    fit_cohort_baseline,
    normalize_candidate_with_baseline,
)
from ceramic_studio_rank.potter_ctx_in.contracts import StudioSessionCandidate


class GlazeWelfordService:
    """Computes Welford statistics and normalizes ceramic studio quality features."""

    def __init__(self, variance_eps: float = 1e-6) -> None:
        self.variance_eps = variance_eps

    def fit_baseline(
        self,
        candidates: Iterable[StudioSessionCandidate],
    ) -> CohortFeatureBaseline:
        """Build a frozen Welford cohort baseline over the candidate pool."""
        return fit_cohort_baseline(candidates, variance_eps=self.variance_eps)

    def normalize_one(
        self,
        candidate: StudioSessionCandidate,
        baseline: CohortFeatureBaseline,
    ) -> NormalizedStudioFeatures:
        """Normalize one candidate deterministically against a frozen baseline."""
        return normalize_candidate_with_baseline(candidate, baseline)

    def normalize_batch(
        self,
        candidates: Sequence[StudioSessionCandidate],
        baseline: CohortFeatureBaseline | None = None,
        valid_mask: Sequence[bool] | None = None,
    ) -> tuple[CohortFeatureBaseline, list[NormalizedStudioFeatures | None]]:
        """Normalize a batch using an explicit baseline (or cohort fit on valid slots only)."""
        if valid_mask is not None and len(valid_mask) != len(candidates):
            raise ValueError("valid_mask length must match candidates length")

        if baseline is None:
            active = (
                [c for c, ok in zip(candidates, valid_mask) if ok]
                if valid_mask is not None
                else list(candidates)
            )
            baseline = self.fit_baseline(active)

        outputs: list[NormalizedStudioFeatures | None] = []
        for idx, cand in enumerate(candidates):
            if valid_mask is not None and not valid_mask[idx]:
                outputs.append(None)
            else:
                outputs.append(self.normalize_one(cand, baseline))
        return baseline, outputs

    def summarize_scalar_series(
        self, feature_name: str, values: Iterable[float]
    ) -> WelfordFeatureStats:
        """Compute Welford mean/variance stats directly for any scalar diagnostic stream."""
        acc = OnlineWelfordAccumulator(feature_name, variance_eps=self.variance_eps)
        acc.update_many(values)
        return acc.snapshot()
