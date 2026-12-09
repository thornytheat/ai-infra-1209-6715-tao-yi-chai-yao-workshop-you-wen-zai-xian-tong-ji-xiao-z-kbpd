"""Unit tests for single-pass Welford ceramic feature normalization."""

from __future__ import annotations

import math
import statistics
import unittest
from datetime import datetime, timezone
from decimal import Decimal

from ceramic_studio_rank.glaze_welford import (
    GlazeWelfordService,
    WelfordNormalizationError,
)
from ceramic_studio_rank.potter_ctx_in import StudioSessionCandidate


def _make_studio(
    studio_id: str,
    yield_rate: float,
    temp_stab: float,
    rating: float,
) -> StudioSessionCandidate:
    return StudioSessionCandidate(
        studio_id=studio_id,
        studio_name=f"Studio-{studio_id}",
        primary_craft="wood_firing",
        glaze_family="ash_natural_glaze",
        skill_tiers=("apprentice",),
        bench_fee_cny=Decimal("300.00"),
        firing_yield_rate=yield_rate,
        kiln_temp_stability=temp_stab,
        studio_rating=rating,
        unseal_start_utc=datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc),
        unseal_end_utc=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        available_benches=3,
    )


class TestGlazeWelford(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = GlazeWelfordService(variance_eps=1e-6)

    def test_welford_large_offset_and_zero_variance_safe(self) -> None:
        offset = 1e5
        vals = [offset + 0.01, offset + 0.02, offset + 0.03, offset + 0.04]
        stats = self.svc.summarize_scalar_series("kiln_temp_offset", vals)
        expected_var = statistics.pvariance(vals)
        self.assertGreater(stats.variance, 0.0)
        self.assertAlmostEqual(stats.variance, expected_var, places=10)
        self.assertAlmostEqual(stats.mean, offset + 0.025, places=8)

        const_cohort = [
            _make_studio("S1", 0.85, 0.90, 4.80),
            _make_studio("S2", 0.85, 0.90, 4.80),
            _make_studio("S3", 0.85, 0.90, 4.80),
        ]
        baseline, normed = self.svc.normalize_batch(const_cohort)
        self.assertTrue(baseline.yield_stats.zero_variance_guarded)
        self.assertTrue(baseline.temp_stats.zero_variance_guarded)
        self.assertTrue(baseline.rating_stats.zero_variance_guarded)
        for item in normed:
            assert item is not None
            self.assertEqual(item.z_yield_rate, 0.0)
            self.assertEqual(item.z_temp_stability, 0.0)
            self.assertEqual(item.z_studio_rating, 0.0)
            self.assertTrue(math.isfinite(item.max_abs_z))

    def test_single_sample_and_empty_cohort_guard(self) -> None:
        empty_base = self.svc.fit_baseline([])
        self.assertEqual(empty_base.yield_stats.count, 0)
        self.assertGreater(empty_base.yield_stats.std_safe, 0.0)
        lone = _make_studio("LONE", 0.91, 0.88, 4.75)
        norm_lone = self.svc.normalize_one(lone, empty_base)
        self.assertEqual(norm_lone.as_vector(), (0.0, 0.0, 0.0))

        one_base, one_norm = self.svc.normalize_batch([lone])
        self.assertTrue(one_base.yield_stats.zero_variance_guarded)
        self.assertEqual(one_norm[0].as_vector(), (0.0, 0.0, 0.0))

    def test_masked_slots_do_not_contaminate_cohort_statistics(self) -> None:
        real_a = _make_studio("A", 0.80, 0.85, 4.50)
        real_b = _make_studio("B", 0.90, 0.95, 4.90)
        pad_junk = _make_studio("PAD", 0.01, 0.01, 0.10)

        base_clean, out_clean = self.svc.normalize_batch([real_a, real_b])
        base_masked, out_masked = self.svc.normalize_batch(
            [real_a, pad_junk, real_b, pad_junk],
            valid_mask=[True, False, True, False],
        )
        self.assertAlmostEqual(base_clean.yield_stats.mean, base_masked.yield_stats.mean, places=12)
        self.assertAlmostEqual(base_clean.yield_stats.std_safe, base_masked.yield_stats.std_safe, places=12)
        self.assertIsNone(out_masked[1])
        self.assertIsNone(out_masked[3])
        self.assertAlmostEqual(out_clean[0].z_yield_rate, out_masked[0].z_yield_rate, places=12)
        self.assertAlmostEqual(out_clean[1].z_studio_rating, out_masked[2].z_studio_rating, places=12)

    def test_non_finite_feature_raises_structured_error(self) -> None:
        with self.assertRaises(WelfordNormalizationError) as ctx:
            self.svc.summarize_scalar_series("yield", [0.8, float("nan"), 0.9])
        self.assertEqual(ctx.exception.code, "NON_FINITE_FEATURE")

    def test_invalid_variance_eps_rejected(self) -> None:
        bad_svc = GlazeWelfordService(variance_eps=0.0)
        with self.assertRaises(WelfordNormalizationError) as ctx:
            bad_svc.fit_baseline([_make_studio("A", 0.8, 0.9, 4.7)])
        self.assertEqual(ctx.exception.code, "INVALID_VARIANCE_EPS")

    def test_mask_length_mismatch_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.normalize_batch([_make_studio("A", 0.8, 0.9, 4.7)], valid_mask=[True, False])


if __name__ == "__main__":
    unittest.main()
