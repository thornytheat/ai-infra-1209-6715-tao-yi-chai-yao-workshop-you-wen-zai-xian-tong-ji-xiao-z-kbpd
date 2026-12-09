"""Contracts for Welford online mean/variance ceramic feature normalization."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_KEYS: tuple[str, ...] = (
    "firing_yield_rate",
    "kiln_temp_stability",
    "studio_rating",
)


class WelfordNormalizationError(ValueError):
    """Raised when feature vectors contain non-finite or incompatible dimensions."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Immutable snapshot of online Welford statistics for a single feature."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_safe: float
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": round(self.mean, 8),
            "variance": round(self.variance, 10),
            "std_safe": round(self.std_safe, 8),
            "zero_variance_guarded": self.zero_variance_guarded,
        }


@dataclass(frozen=True)
class CohortFeatureBaseline:
    """Frozen cohort Welford baseline across the three kiln/studio quality axes."""

    yield_stats: WelfordFeatureStats
    temp_stats: WelfordFeatureStats
    rating_stats: WelfordFeatureStats
    variance_eps: float

    def stats_map(self) -> dict[str, WelfordFeatureStats]:
        return {
            "firing_yield_rate": self.yield_stats,
            "kiln_temp_stability": self.temp_stats,
            "studio_rating": self.rating_stats,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "variance_eps": self.variance_eps,
            "features": {
                "firing_yield_rate": self.yield_stats.to_dict(),
                "kiln_temp_stability": self.temp_stats.to_dict(),
                "studio_rating": self.rating_stats.to_dict(),
            },
        }


@dataclass(frozen=True)
class NormalizedStudioFeatures:
    """Normalized z-score vector for a single ceramic studio candidate."""

    studio_id: str
    z_yield_rate: float
    z_temp_stability: float
    z_studio_rating: float
    max_abs_z: float
    zero_variance_flags: dict[str, bool]

    def as_vector(self) -> tuple[float, float, float]:
        return (self.z_yield_rate, self.z_temp_stability, self.z_studio_rating)

    def to_dict(self) -> dict[str, object]:
        return {
            "studio_id": self.studio_id,
            "z_yield_rate": round(self.z_yield_rate, 8),
            "z_temp_stability": round(self.z_temp_stability, 8),
            "z_studio_rating": round(self.z_studio_rating, 8),
            "max_abs_z": round(self.max_abs_z, 8),
            "zero_variance_flags": dict(self.zero_variance_flags),
        }
