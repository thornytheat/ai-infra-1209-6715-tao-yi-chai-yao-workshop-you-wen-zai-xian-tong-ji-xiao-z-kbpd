"""Shifted LogSumExp, Decimal Softmax conservation, Helmholtz OOD, and batch-invariant scoring."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Sequence

from ceramic_studio_rank.glaze_welford.contracts import NormalizedStudioFeatures
from ceramic_studio_rank.potter_ctx_in.contracts import (
    PotterSessionRequest,
    StudioSessionCandidate,
)
from ceramic_studio_rank.studio_fine_score.contracts import (
    FineRankPolicySpec,
    FineScoreError,
)

PROB_QUANT = Decimal("0.000001")


def shifted_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) without overflow/underflow via max-shift."""
    if not logits:
        raise FineScoreError("EMPTY_LOGITS", "Cannot compute logsumexp on empty sequence")
    for val in logits:
        if not math.isfinite(val):
            raise FineScoreError("NON_FINITE_LOGIT", f"Logit {val} is not finite")
    max_val = max(logits)
    sum_exp = sum(math.exp(val - max_val) for val in logits)
    return max_val + math.log(sum_exp)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute temperature-scaled softmax probabilities using max-shift stability."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise FineScoreError("INVALID_TEMPERATURE", "Temperature must be positive and finite")
    if not logits:
        return []
    scaled = [float(val) / temperature for val in logits]
    lse = shifted_logsumexp(scaled)
    return [math.exp(val - lse) for val in scaled]


def quantize_probs_unity(float_probs: Sequence[float]) -> list[Decimal]:
    """Quantize float probabilities to 6 decimals with largest-remainder unity conservation.

    Internally uses integer largest-remainder arithmetic (units of 1e-6) instead of
    constructing one ``Decimal`` per candidate up front, which is materially faster on
    large cohorts while producing bit-identical quantized values and a strict unity sum.
    """
    if not float_probs:
        return []
    scale_int = 1_000_000
    floors: list[int] = []
    remainders: list[tuple[float, int, int]] = []
    for i, p in enumerate(float_probs):
        units = max(0.0, float(p)) * scale_int
        floor_u = int(units // 1.0)
        floors.append(floor_u)
        # Negated index mirrors the original Decimal tie-break ordering exactly.
        remainders.append((units - floor_u, -i, i))
    remainder = scale_int - sum(floors)
    remainders.sort(reverse=True)
    quantum = Decimal("0.000001")
    for step in range(abs(remainder)):
        _, _, idx = remainders[step % len(remainders)]
        floors[idx] += 1 if remainder > 0 else -1
    return [(Decimal(u) * quantum).quantize(quantum) for u in floors]


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy F(x) = -T * logsumexp(logits / T)."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise FineScoreError("INVALID_TEMPERATURE", "Temperature must be positive and finite")
    scaled = [float(val) / temperature for val in logits]
    return -temperature * shifted_logsumexp(scaled)


def stable_sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid avoiding overflow on extreme logits."""
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over confidence predictions."""
    if len(confidences) != len(labels):
        raise FineScoreError("ECE_LENGTH_MISMATCH", "confidences and labels length mismatch")
    if not confidences:
        return 0.0
    if num_bins < 1:
        raise FineScoreError("INVALID_BINS", "num_bins must be >= 1")
    total = len(confidences)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        in_bin = [
            (conf, lbl)
            for conf, lbl in zip(confidences, labels)
            if (low <= conf < high) or (b == num_bins - 1 and conf == 1.0)
        ]
        if not in_bin:
            continue
        avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
        avg_acc = sum(l for _, l in in_bin) / len(in_bin)
        ece += (len(in_bin) / total) * abs(avg_acc - avg_conf)
    return ece


def compute_studio_aspect_logits(
    candidate: StudioSessionCandidate,
    norm_feat: NormalizedStudioFeatures,
    session: PotterSessionRequest,
    policy: FineRankPolicySpec,
) -> tuple[tuple[float, float, float], float, bool, bool]:
    """Compute 3-axis kiln-quality logits and combined calibrated score for one studio."""
    craft_matched = candidate.primary_craft in session.preferred_crafts
    skill_matched = session.skill_tier in candidate.skill_tiers

    context_bias = 0.75
    if craft_matched:
        context_bias += policy.craft_match_bonus
    if skill_matched:
        context_bias += policy.skill_alignment_bonus

    if candidate.ood_signal_override is not None:
        base_shift = float(candidate.ood_signal_override)
        aspect_logits = (
            base_shift + policy.yield_weight * norm_feat.z_yield_rate,
            base_shift + policy.temp_stability_weight * norm_feat.z_temp_stability,
            base_shift + policy.rating_weight * norm_feat.z_studio_rating,
        )
    else:
        aspect_logits = (
            context_bias + policy.yield_weight * norm_feat.z_yield_rate,
            context_bias + policy.temp_stability_weight * norm_feat.z_temp_stability,
            context_bias + policy.rating_weight * norm_feat.z_studio_rating,
        )

    raw_logit = sum(aspect_logits) / 3.0
    return aspect_logits, raw_logit, craft_matched, skill_matched
