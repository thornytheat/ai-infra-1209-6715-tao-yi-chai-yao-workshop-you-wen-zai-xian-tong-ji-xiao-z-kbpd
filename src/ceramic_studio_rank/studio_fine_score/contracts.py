"""Contracts for temperature-calibrated fine-ranking and free-energy OOD gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from ceramic_studio_rank.potter_ctx_in.contracts import StudioSessionCandidate


class FineScoreError(ValueError):
    """Raised when scoring configuration or calibration inputs are invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FineRankPolicySpec:
    """Fine-ranking weight and calibration hyperparameters bound to a config_hash."""

    config_hash: str
    policy_version: int
    yield_weight: float = 1.35
    temp_stability_weight: float = 1.15
    rating_weight: float = 0.95
    craft_match_bonus: float = 0.85
    skill_alignment_bonus: float = 0.45
    temperature: float = 1.25
    ood_energy_threshold: float = -0.65
    max_abs_feature_z: float = 4.2
    variance_eps: float = 1e-6


@dataclass(frozen=True)
class ScoredStudioCandidate:
    """Calibrated fine-ranked ceramic studio candidate passing OOD guardrails."""

    candidate: StudioSessionCandidate
    aspect_logits: tuple[float, float, float]
    aspect_probs_decimal: tuple[Decimal, Decimal, Decimal]
    raw_logit: float
    calibrated_score: float
    batch_softmax_prob: Decimal
    helmholtz_free_energy: float
    max_abs_z: float
    craft_matched: bool
    skill_matched: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "studio_id": self.candidate.studio_id,
            "studio_name": self.candidate.studio_name,
            "primary_craft": self.candidate.primary_craft,
            "glaze_family": self.candidate.glaze_family,
            "raw_logit": round(self.raw_logit, 8),
            "calibrated_score": round(self.calibrated_score, 8),
            "batch_softmax_prob": str(self.batch_softmax_prob),
            "aspect_probs_decimal": [str(p) for p in self.aspect_probs_decimal],
            "helmholtz_free_energy": round(self.helmholtz_free_energy, 8),
            "max_abs_z": round(self.max_abs_z, 8),
            "craft_matched": self.craft_matched,
            "skill_matched": self.skill_matched,
        }


@dataclass(frozen=True)
class OodRejectedStudio:
    """Candidate rejected by Helmholtz free-energy or Z-score OOD gate."""

    studio_id: str
    studio_name: str
    reason_code: str
    helmholtz_free_energy: float
    max_abs_z: float

    def to_dict(self) -> dict[str, object]:
        return {
            "studio_id": self.studio_id,
            "studio_name": self.studio_name,
            "reason_code": self.reason_code,
            "helmholtz_free_energy": round(self.helmholtz_free_energy, 6),
            "max_abs_z": round(self.max_abs_z, 6),
        }


@dataclass(frozen=True)
class BatchFineScoreResult:
    """Batch fine-ranking result with probability conservation and OOD diagnostics."""

    config_hash: str
    policy_version: int
    scored: tuple[ScoredStudioCandidate, ...]
    ood_rejected: tuple[OodRejectedStudio, ...] = field(default_factory=tuple)
    batch_prob_sum: Decimal = Decimal("0.000000")
    cache_hit: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "scored_count": len(self.scored),
            "ood_rejected_count": len(self.ood_rejected),
            "batch_prob_sum": str(self.batch_prob_sum),
            "cache_hit": self.cache_hit,
            "scored": [item.to_dict() for item in self.scored],
            "ood_rejected": [item.to_dict() for item in self.ood_rejected],
        }
