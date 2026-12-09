"""Online Welford feature statistics and zero-variance-safe normalization subpackage."""

from ceramic_studio_rank.glaze_welford.contracts import (
    FEATURE_KEYS,
    CohortFeatureBaseline,
    NormalizedStudioFeatures,
    WelfordFeatureStats,
    WelfordNormalizationError,
)
from ceramic_studio_rank.glaze_welford.service import GlazeWelfordService

__all__ = [
    "FEATURE_KEYS",
    "CohortFeatureBaseline",
    "GlazeWelfordService",
    "NormalizedStudioFeatures",
    "WelfordFeatureStats",
    "WelfordNormalizationError",
]
