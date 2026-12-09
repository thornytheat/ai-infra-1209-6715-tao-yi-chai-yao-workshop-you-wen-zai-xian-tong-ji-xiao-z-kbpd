"""Unit tests for kiln unsealing half-open UTC intervals and countdown urgency rerank."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from decimal import Decimal

from ceramic_studio_rank.craft_div_mixer import MixedStudioSlot
from ceramic_studio_rank.firing_win_rerank import (
    FiringWindowError,
    FiringWindowPolicySpec,
    FiringWinRerankService,
)
from ceramic_studio_rank.potter_ctx_in import (
    PotterSessionRequest,
    StudioSessionCandidate,
)
from ceramic_studio_rank.studio_fine_score import ScoredStudioCandidate


def _make_session(start_hour: int = 12, end_hour: int = 16) -> PotterSessionRequest:
    return PotterSessionRequest(
        session_id="SES-WIN-01",
        visitor_id="VIS-220",
        preferred_crafts=("wood_firing", "celadon_glaze"),
        skill_tier="apprentice",
        session_start_utc=datetime(2026, 12, 6, start_hour, 0, tzinfo=timezone.utc),
        session_end_utc=datetime(2026, 12, 6, end_hour, 0, tzinfo=timezone.utc),
        max_bench_fee_cny=Decimal("500.00"),
        target_slots=5,
    )


def _make_mixed_slot(
    studio_id: str,
    craft: str,
    unseal_start: datetime,
    unseal_end: datetime,
    base_score: float = 0.75,
    rank_pos: int = 1,
) -> MixedStudioSlot:
    cand = StudioSessionCandidate(
        studio_id=studio_id,
        studio_name=f"Kiln-{studio_id}",
        primary_craft=craft,
        glaze_family="longquan_celadon",
        skill_tiers=("apprentice",),
        bench_fee_cny=Decimal("320.00"),
        firing_yield_rate=0.87,
        kiln_temp_stability=0.90,
        studio_rating=4.84,
        unseal_start_utc=unseal_start,
        unseal_end_utc=unseal_end,
        available_benches=4,
    )
    scored = ScoredStudioCandidate(
        candidate=cand,
        aspect_logits=(1.0, 1.0, 1.0),
        aspect_probs_decimal=(Decimal("0.333334"), Decimal("0.333333"), Decimal("0.333333")),
        raw_logit=1.0,
        calibrated_score=base_score,
        batch_softmax_prob=Decimal("0.500000"),
        helmholtz_free_energy=-1.7,
        max_abs_z=0.4,
        craft_matched=True,
        skill_matched=True,
    )
    return MixedStudioSlot(
        rank_pos=rank_pos,
        scored=scored,
        diversity_adjusted_score=base_score,
        diversity_penalty=0.0,
        quota_bonus=0.0,
        diversity_reason="PRIMARY_TOP",
    )


class TestFiringWinRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FiringWinRerankService()
        self.policy = FiringWindowPolicySpec(
            config_hash="hash-win-v1",
            policy_version=1,
            urgency_half_life_hours=6.0,
            imminent_boost_weight=0.40,
            preheat_horizon_hours=48.0,
        )

    def test_half_open_utc_window_boundary_no_double_count(self) -> None:
        w1_start = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        w1_end = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        w2_start = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        w2_end = datetime(2026, 12, 6, 16, 0, tzinfo=timezone.utc)
        boundary = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

        self.assertFalse(self.svc.check_half_open_contains(w1_start, w1_end, boundary))
        self.assertTrue(self.svc.check_half_open_contains(w2_start, w2_end, boundary))
        self.assertFalse(self.svc.check_half_open_overlaps(w1_start, w1_end, w2_start, w2_end))

        sess = _make_session(start_hour=12, end_hour=16)
        slot_morning = _make_mixed_slot("EXACT-END", "wood_firing", w1_start, w1_end, 0.90, 1)
        slot_afternoon = _make_mixed_slot("EXACT-START", "celadon_glaze", w2_start, w2_end, 0.80, 2)

        res = self.svc.rerank(
            mixed_slots=[slot_morning, slot_afternoon],
            session=sess,
            policy=self.policy,
            reference_utc=boundary,
        )
        self.assertEqual([s.studio_id for s in res.final_slots], ["EXACT-START"])
        self.assertEqual([f.studio_id for f in res.filtered_out], ["EXACT-END"])
        self.assertEqual(res.filtered_out[0].reason_code, "EXPIRED_WINDOW")

    def test_imminent_kiln_unsealing_boosts_ranking_above_farther_kiln(self) -> None:
        sess = _make_session(start_hour=8, end_hour=20)
        ref = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)

        far_kiln = _make_mixed_slot(
            "FAR-KILN",
            "wheel_throwing",
            datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc),
            base_score=0.80,
            rank_pos=1,
        )
        imminent_kiln = _make_mixed_slot(
            "SOON-KILN",
            "wood_firing",
            datetime(2026, 12, 6, 8, 30, tzinfo=timezone.utc),
            datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
            base_score=0.72,
            rank_pos=2,
        )
        res = self.svc.rerank([far_kiln, imminent_kiln], sess, self.policy, reference_utc=ref)
        self.assertEqual(res.status_code, "OK")
        self.assertEqual([s.studio_id for s in res.final_slots], ["SOON-KILN", "FAR-KILN"])
        self.assertEqual(res.final_slots[0].window_status, "IMMINENT_UNSEAL")
        self.assertGreater(
            res.final_slots[0].urgency_decay_boost,
            res.final_slots[1].urgency_decay_boost,
        )

    def test_empty_candidate_pool_returns_safe_status(self) -> None:
        res = self.svc.rerank([], _make_session(), self.policy)
        self.assertEqual(res.status_code, "EMPTY_CANDIDATE_POOL")
        self.assertEqual(len(res.final_slots), 0)

    def test_all_windows_closed_returns_explicit_status(self) -> None:
        sess = _make_session(start_hour=14, end_hour=18)
        ref = datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc)
        old_slot = _make_mixed_slot(
            "OLD",
            "wood_firing",
            datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        )
        later_slot = _make_mixed_slot(
            "LATER",
            "celadon_glaze",
            datetime(2026, 12, 6, 19, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 6, 22, 0, tzinfo=timezone.utc),
        )
        res = self.svc.rerank([old_slot, later_slot], sess, self.policy, reference_utc=ref)
        self.assertEqual(res.status_code, "ALL_WINDOWS_CLOSED")
        reasons = {item.studio_id: item.reason_code for item in res.filtered_out}
        self.assertEqual(reasons["OLD"], "EXPIRED_WINDOW")
        self.assertEqual(reasons["LATER"], "OUTSIDE_WINDOW")

    def test_cache_invalidated_on_policy_hash_change(self) -> None:
        sess = _make_session(start_hour=8, end_hour=14)
        slot = _make_mixed_slot(
            "S1",
            "wood_firing",
            datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 6, 13, 0, tzinfo=timezone.utc),
        )
        r1 = self.svc.rerank([slot], sess, self.policy)
        r2 = self.svc.rerank([slot], sess, self.policy)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        pol2 = FiringWindowPolicySpec(config_hash="hash-win-v2", policy_version=2)
        r3 = self.svc.rerank([slot], sess, pol2)
        self.assertFalse(r3.cache_hit)
        self.assertGreaterEqual(self.svc.cache_invalidations, 1)

    def test_non_positive_half_life_raises_firing_window_error(self) -> None:
        bad_pol = FiringWindowPolicySpec(
            config_hash="bad", policy_version=1, urgency_half_life_hours=0.0
        )
        with self.assertRaises(FiringWindowError) as ctx:
            self.svc.rerank([], _make_session(), bad_pol)
        self.assertEqual(ctx.exception.code, "INVALID_HALF_LIFE")


if __name__ == "__main__":
    unittest.main()
