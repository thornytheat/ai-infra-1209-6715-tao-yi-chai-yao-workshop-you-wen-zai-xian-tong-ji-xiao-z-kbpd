"""Single-pass Welford online mean/variance accumulator and safe z-score normalizer."""

from __future__ import annotations

import math
from typing import Iterable

from ceramic_studio_rank.glaze_welford.contracts import (
    CohortFeatureBaseline,
    NormalizedStudioFeatures,
    WelfordFeatureStats,
    WelfordNormalizationError,
)
from ceramic_studio_rank.potter_ctx_in.contracts import StudioSessionCandidate


class OnlineWelfordAccumulator:
    """Numerically stable single-pass Welford variance accumulator."""

    def __init__(self, feature_name: str, variance_eps: float = 1e-6) -> None:
        if not math.isfinite(variance_eps) or variance_eps <= 0.0:
            raise WelfordNormalizationError(
                "INVALID_VARIANCE_EPS", "variance_eps must be positive and finite"
            )
        self.feature_name = feature_name
        self.variance_eps = float(variance_eps)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise WelfordNormalizationError(
                "NON_FINITE_FEATURE",
                f"Feature '{self.feature_name}' received non-finite value {value}",
            )
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(float(val))

    def snapshot(self) -> WelfordFeatureStats:
        if self.count == 0:
            return WelfordFeatureStats(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_safe=math.sqrt(self.variance_eps),
                zero_variance_guarded=True,
            )
        raw_var = max(0.0, self.m2 / self.count)
        guarded = raw_var <= 1e-12 or self.count < 2
        std_safe = math.sqrt(raw_var + self.variance_eps)
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=raw_var,
            std_safe=std_safe,
            zero_variance_guarded=guarded,
        )


def normalize_scalar_with_stats(value: float, stats: WelfordFeatureStats) -> float:
    """Normalize a single observation against frozen Welford stats without div-by-zero."""
    if not math.isfinite(value):
        raise WelfordNormalizationError(
            "NON_FINITE_FEATURE",
            f"Cannot normalize non-finite value for '{stats.feature_name}'",
        )
    if stats.count == 0:
        return 0.0
    if stats.variance <= 1e-12 and abs(value - stats.mean) <= 1e-12:
        return 0.0
    return (value - stats.mean) / stats.std_safe


def fit_cohort_baseline(
    candidates: Iterable[StudioSessionCandidate],
    variance_eps: float = 1e-6,
) -> CohortFeatureBaseline:
    """Fit single-pass Welford accumulators across firing yield, temp stability, and rating."""
    yield_acc = OnlineWelfordAccumulator("firing_yield_rate", variance_eps=variance_eps)
    temp_acc = OnlineWelfordAccumulator("kiln_temp_stability", variance_eps=variance_eps)
    rating_acc = OnlineWelfordAccumulator("studio_rating", variance_eps=variance_eps)

    for cand in candidates:
        yield_acc.update(cand.firing_yield_rate)
        temp_acc.update(cand.kiln_temp_stability)
        rating_acc.update(cand.studio_rating)

    return CohortFeatureBaseline(
        yield_stats=yield_acc.snapshot(),
        temp_stats=temp_acc.snapshot(),
        rating_stats=rating_acc.snapshot(),
        variance_eps=variance_eps,
    )


def normalize_candidate_with_baseline(
    candidate: StudioSessionCandidate,
    baseline: CohortFeatureBaseline,
) -> NormalizedStudioFeatures:
    """Transform a single studio candidate using frozen cohort Welford statistics."""
    z_yield = normalize_scalar_with_stats(candidate.firing_yield_rate, baseline.yield_stats)
    z_temp = normalize_scalar_with_stats(candidate.kiln_temp_stability, baseline.temp_stats)
    z_rating = normalize_scalar_with_stats(candidate.studio_rating, baseline.rating_stats)
    max_abs = max(abs(z_yield), abs(z_temp), abs(z_rating))
    return NormalizedStudioFeatures(
        studio_id=candidate.studio_id,
        z_yield_rate=z_yield,
        z_temp_stability=z_temp,
        z_studio_rating=z_rating,
        max_abs_z=max_abs,
        zero_variance_flags={
            "firing_yield_rate": baseline.yield_stats.zero_variance_guarded,
            "kiln_temp_stability": baseline.temp_stats.zero_variance_guarded,
            "studio_rating": baseline.rating_stats.zero_variance_guarded,
        },
    )
