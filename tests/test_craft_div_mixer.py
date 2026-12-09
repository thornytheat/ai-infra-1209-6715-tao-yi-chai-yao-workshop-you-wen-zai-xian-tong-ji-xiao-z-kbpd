"""Unit tests for craft sliding-window diversity mixing and Hamilton quota conservation."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from decimal import Decimal

from ceramic_studio_rank.craft_div_mixer import (
    CraftDivMixerService,
    CraftDiversityError,
    DiversityPolicySpec,
)
from ceramic_studio_rank.potter_ctx_in import StudioSessionCandidate
from ceramic_studio_rank.studio_fine_score import ScoredStudioCandidate


def _scored_item(
    studio_id: str,
    craft: str,
    glaze: str,
    score: float,
) -> ScoredStudioCandidate:
    cand = StudioSessionCandidate(
        studio_id=studio_id,
        studio_name=f"Craft-{studio_id}",
        primary_craft=craft,
        glaze_family=glaze,
        skill_tiers=("apprentice",),
        bench_fee_cny=Decimal("300.00"),
        firing_yield_rate=0.88,
        kiln_temp_stability=0.90,
        studio_rating=4.85,
        unseal_start_utc=datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc),
        unseal_end_utc=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        available_benches=5,
    )
    return ScoredStudioCandidate(
        candidate=cand,
        aspect_logits=(1.0, 1.0, 1.0),
        aspect_probs_decimal=(Decimal("0.333334"), Decimal("0.333333"), Decimal("0.333333")),
        raw_logit=1.0,
        calibrated_score=score,
        batch_softmax_prob=Decimal("0.200000"),
        helmholtz_free_energy=-1.8,
        max_abs_z=0.5,
        craft_matched=True,
        skill_matched=True,
    )


class TestCraftDivMixer(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CraftDivMixerService()

    def test_largest_remainder_quota_conservation(self) -> None:
        shares = {
            "wheel_throwing": Decimal("0.3333"),
            "wood_firing": Decimal("0.3333"),
            "celadon_glaze": Decimal("0.3334"),
        }
        for total in (1, 5, 7, 11, 17):
            report = self.svc.compute_quotas(target_slots=total, craft_shares=shares)
            self.assertEqual(report.theoretical_sum, total)
            self.assertEqual(sum(report.theoretical_quotas.values()), total)
            self.assertGreaterEqual(min(report.theoretical_quotas.values()), 0)

    def test_prevents_consecutive_same_craft_when_alternatives_exist(self) -> None:
        scored = [
            _scored_item("W1", "wood_firing", "ash_natural_glaze", 0.96),
            _scored_item("W2", "wood_firing", "tenmoku_iron", 0.95),
            _scored_item("W3", "wood_firing", "raw_stoneware", 0.94),
            _scored_item("C1", "celadon_glaze", "longquan_celadon", 0.89),
            _scored_item("T1", "wheel_throwing", "underglaze_cobalt", 0.87),
            _scored_item("H1", "hand_building", "raw_stoneware", 0.84),
        ]
        res = self.svc.mix_slate(
            scored_candidates=scored,
            target_slots=6,
            policy=DiversityPolicySpec(sliding_window_size=2, enforce_hard_no_adjacent_same_craft=True),
        )
        self.assertEqual(len(res.slots), 6)
        self.assertEqual(res.adjacent_craft_collisions, 0)
        crafts = [s.scored.candidate.primary_craft for s in res.slots]
        for idx in range(1, len(crafts)):
            self.assertNotEqual(crafts[idx], crafts[idx - 1])

    def test_relaxes_gracefully_when_pool_has_only_single_craft(self) -> None:
        scored = [
            _scored_item("W1", "wood_firing", "ash_natural_glaze", 0.92),
            _scored_item("W2", "wood_firing", "tenmoku_iron", 0.88),
            _scored_item("W3", "wood_firing", "longquan_celadon", 0.85),
        ]
        res = self.svc.mix_slate(scored_candidates=scored, target_slots=3)
        self.assertEqual(len(res.slots), 3)
        self.assertEqual(res.adjacent_craft_collisions, 2)
        self.assertEqual(res.slots[1].diversity_reason, "RELAXED_POOL_EXHAUSTED")

    def test_supply_constrained_quota_redistribution_conserves_total_supply(self) -> None:
        shares = {
            "wheel_throwing": Decimal("0.40"),
            "wood_firing": Decimal("0.30"),
            "celadon_glaze": Decimal("0.20"),
            "hand_building": Decimal("0.10"),
        }
        caps = {
            "wheel_throwing": 1,
            "wood_firing": 4,
            "celadon_glaze": 2,
            "hand_building": 0,
        }
        report = self.svc.compute_quotas(target_slots=6, craft_shares=shares, supply_caps=caps)
        self.assertEqual(report.theoretical_sum, 6)
        self.assertEqual(report.effective_sum, 6)
        self.assertEqual(report.effective_quotas["wheel_throwing"], 1)
        self.assertEqual(report.effective_quotas["hand_building"], 0)

    def test_empty_pool_and_zero_slots_safe(self) -> None:
        res = self.svc.mix_slate(scored_candidates=[], target_slots=5)
        self.assertEqual(len(res.slots), 0)
        self.assertEqual(res.quota_report.theoretical_sum, 5)

        zero_res = self.svc.mix_slate(
            scored_candidates=[_scored_item("S1", "wood_firing", "ash_natural_glaze", 0.9)],
            target_slots=0,
        )
        self.assertEqual(len(zero_res.slots), 0)
        self.assertEqual(zero_res.quota_report.theoretical_sum, 0)

    def test_invalid_diversity_parameters_raise_error(self) -> None:
        with self.assertRaises(CraftDiversityError) as ctx1:
            self.svc.compute_quotas(target_slots=-1, craft_shares={"wood_firing": Decimal("1")})
        self.assertEqual(ctx1.exception.code, "NEGATIVE_SLOTS")

        with self.assertRaises(CraftDiversityError) as ctx2:
            self.svc.compute_quotas(target_slots=3, craft_shares={"wood_firing": Decimal("0")})
        self.assertEqual(ctx2.exception.code, "ZERO_SHARE_SUM")


if __name__ == "__main__":
    unittest.main()
