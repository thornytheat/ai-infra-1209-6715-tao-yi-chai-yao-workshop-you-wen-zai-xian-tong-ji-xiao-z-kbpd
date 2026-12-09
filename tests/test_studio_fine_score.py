"""Unit tests for calibrated fine-ranking, shifted LogSumExp, OOD, and batch invariance."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone
from decimal import Decimal

from ceramic_studio_rank.core import PolicyEpochBus
from ceramic_studio_rank.glaze_welford import GlazeWelfordService
from ceramic_studio_rank.potter_ctx_in import (
    PotterSessionRequest,
    StudioSessionCandidate,
)
from ceramic_studio_rank.studio_fine_score import (
    FineRankPolicySpec,
    FineScoreError,
    StudioFineScoreService,
)
from ceramic_studio_rank.studio_fine_score.calibrated_scorer import (
    compute_expected_calibration_error,
    helmholtz_free_energy,
    quantize_probs_unity,
    shifted_logsumexp,
    shifted_softmax,
    stable_sigmoid,
)


def _session() -> PotterSessionRequest:
    return PotterSessionRequest(
        session_id="SES-FINE-1",
        visitor_id="VIS-501",
        preferred_crafts=("wood_firing", "celadon_glaze"),
        skill_tier="apprentice",
        session_start_utc=datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc),
        session_end_utc=datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc),
        max_bench_fee_cny=Decimal("500.00"),
        target_slots=5,
    )


def _studio(
    studio_id: str,
    craft: str = "wood_firing",
    yield_rate: float = 0.88,
    temp_stab: float = 0.91,
    rating: float = 4.85,
    ood_override: float | None = None,
) -> StudioSessionCandidate:
    return StudioSessionCandidate(
        studio_id=studio_id,
        studio_name=f"Kiln-{studio_id}",
        primary_craft=craft,
        glaze_family="ash_natural_glaze",
        skill_tiers=("apprentice", "artisan"),
        bench_fee_cny=Decimal("320.00"),
        firing_yield_rate=yield_rate,
        kiln_temp_stability=temp_stab,
        studio_rating=rating,
        unseal_start_utc=datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc),
        unseal_end_utc=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        available_benches=5,
        ood_signal_override=ood_override,
    )


class TestStudioFineScore(unittest.TestCase):
    def setUp(self) -> None:
        self.bus = PolicyEpochBus()
        self.svc = StudioFineScoreService(epoch_bus=self.bus, namespace="test-ns")
        self.policy = FineRankPolicySpec(config_hash="hash-v1", policy_version=1)

    def test_extreme_logits_shifted_logsumexp_no_overflow(self) -> None:
        hi_logits = [500.0, 498.0, -500.0]
        lse = shifted_logsumexp(hi_logits)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(1.0 + math.exp(-2.0)), places=10)

        probs = shifted_softmax(hi_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=10)

        lo_logits = [-500.0, -501.0, -505.0]
        lo_probs = shifted_softmax(lo_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in lo_probs))
        self.assertAlmostEqual(sum(lo_probs), 1.0, places=10)

        dec_probs = quantize_probs_unity(lo_probs)
        self.assertEqual(sum(dec_probs, Decimal("0")), Decimal("1.000000"))

    def test_temperature_calibration_ece_and_ood_rejection(self) -> None:
        logits = [4.2, 3.8, 3.4, 2.9, 2.5, 2.1, -3.6, -3.1, -2.8, -2.4]
        labels = [1, 1, 0, 1, 0, 1, 0, 0, 1, 0]
        raw_confs = [stable_sigmoid(z) for z in logits]
        cal_confs = [stable_sigmoid(z / 2.5) for z in logits]
        ece_raw = compute_expected_calibration_error(raw_confs, labels, num_bins=5)
        ece_cal = compute_expected_calibration_error(cal_confs, labels, num_bins=5)
        self.assertLess(ece_cal, ece_raw)

        # Verify Helmholtz free-energy monotonicity & OOD rejection
        in_dist_energy = helmholtz_free_energy([1.8, 1.5, 1.4], temperature=1.25)
        ood_energy = helmholtz_free_energy([-420.0, -419.5, -420.5], temperature=1.25)
        self.assertLess(in_dist_energy, self.policy.ood_energy_threshold)
        self.assertGreater(ood_energy, self.policy.ood_energy_threshold)

        res = self.svc.score_batch(
            session=_session(),
            candidates=[
                _studio("IN-1", yield_rate=0.89, temp_stab=0.92, rating=4.9),
                _studio("IN-2", yield_rate=0.85, temp_stab=0.88, rating=4.75),
                _studio("OOD-TRAP", yield_rate=0.05, temp_stab=0.08, rating=1.2, ood_override=-420.0),
            ],
            policy=self.policy,
        )
        self.assertEqual([s.candidate.studio_id for s in res.scored], ["IN-1", "IN-2"])
        self.assertEqual([o.studio_id for o in res.ood_rejected], ["OOD-TRAP"])
        self.assertEqual(res.ood_rejected[0].reason_code, "OOD_ENERGY_REJECTED")
        self.assertEqual(res.batch_prob_sum, Decimal("1.000000"))

    def test_batch_invariance_single_vs_padded_batch(self) -> None:
        s1 = _studio("S1", craft="wood_firing", yield_rate=0.90, temp_stab=0.93, rating=4.90)
        s2 = _studio("S2", craft="celadon_glaze", yield_rate=0.82, temp_stab=0.86, rating=4.70)
        pad = _studio("PAD", craft="hand_building", yield_rate=0.10, temp_stab=0.10, rating=1.00)

        ref_baseline = GlazeWelfordService(variance_eps=1e-6).fit_baseline([s1, s2])
        sess = _session()

        single_res = self.svc.score_batch(
            session=sess,
            candidates=[s1],
            policy=self.policy,
            baseline=ref_baseline,
            use_cache=False,
        )
        padded_single = self.svc.score_batch(
            session=sess,
            candidates=[s1, pad, pad, pad, pad, pad, pad, pad],
            policy=self.policy,
            baseline=ref_baseline,
            valid_mask=[True, False, False, False, False, False, False, False],
            use_cache=False,
        )
        self.assertAlmostEqual(
            single_res.scored[0].calibrated_score,
            padded_single.scored[0].calibrated_score,
            delta=1e-9,
        )
        self.assertAlmostEqual(
            single_res.scored[0].helmholtz_free_energy,
            padded_single.scored[0].helmholtz_free_energy,
            delta=1e-9,
        )

        pair_res = self.svc.score_batch(
            session=sess,
            candidates=[s1, s2],
            policy=self.policy,
            baseline=ref_baseline,
            use_cache=False,
        )
        padded_pair = self.svc.score_batch(
            session=sess,
            candidates=[pad, s1, pad, pad, s2, pad, pad, pad],
            policy=self.policy,
            baseline=ref_baseline,
            valid_mask=[False, True, False, False, True, False, False, False],
            use_cache=False,
        )
        for a, b in zip(pair_res.scored, padded_pair.scored):
            self.assertEqual(a.candidate.studio_id, b.candidate.studio_id)
            self.assertAlmostEqual(a.calibrated_score, b.calibrated_score, delta=1e-9)
            self.assertEqual(a.batch_softmax_prob, b.batch_softmax_prob)

    def test_aspect_decimal_probabilities_always_sum_to_unity(self) -> None:
        res = self.svc.score_batch(
            session=_session(),
            candidates=[
                _studio("S1", yield_rate=0.87, temp_stab=0.91, rating=4.84),
                _studio("S2", yield_rate=0.83, temp_stab=0.89, rating=4.79),
                _studio("S3", yield_rate=0.91, temp_stab=0.95, rating=4.92),
            ],
            policy=self.policy,
        )
        for item in res.scored:
            self.assertEqual(sum(item.aspect_probs_decimal, Decimal("0")), Decimal("1.000000"))
        self.assertEqual(res.batch_prob_sum, Decimal("1.000000"))

    def test_cache_hit_and_config_hash_invalidation(self) -> None:
        sess = _session()
        cands = [_studio("S1"), _studio("S2", craft="celadon_glaze")]
        r1 = self.svc.score_batch(sess, cands, self.policy)
        r2 = self.svc.score_batch(sess, cands, self.policy)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(self.svc.cache_size, 1)

        self.bus.notify("test-ns", "hash-v2", 2)
        self.assertEqual(self.svc.cache_size, 0)
        self.assertGreaterEqual(self.svc.cache_invalidations, 1)

        policy_v2 = FineRankPolicySpec(config_hash="hash-v2", policy_version=2, temperature=1.8)
        r3 = self.svc.score_batch(sess, cands, policy_v2)
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.config_hash, "hash-v2")

    def test_chunked_scoring_matches_whole_batch_across_order_and_masks(self) -> None:
        import random

        cands = [
            _studio(
                f"C{i:02d}",
                craft=("wood_firing", "celadon_glaze", "hand_building")[i % 3],
                yield_rate=0.70 + 0.003 * i,
                temp_stab=0.72 + 0.002 * i,
                rating=4.0 + 0.01 * i,
            )
            for i in range(24)
        ]
        sess = _session()
        whole = self.svc.score_batch(sess, cands, self.policy, use_cache=False)
        whole_by_id = {s.candidate.studio_id: s for s in whole.scored}
        whole_order = [s.candidate.studio_id for s in whole.scored]

        def expect_identical(res: object, label: str) -> None:
            by_id = {s.candidate.studio_id: s for s in res.scored}
            self.assertEqual(
                [s.candidate.studio_id for s in res.scored], whole_order, label
            )
            for sid, ws in whole_by_id.items():
                rs = by_id[sid]
                self.assertAlmostEqual(
                    rs.calibrated_score, ws.calibrated_score, delta=1e-12, msg=label
                )
                self.assertEqual(
                    rs.batch_softmax_prob, ws.batch_softmax_prob, msg=label
                )
            self.assertEqual(res.batch_prob_sum, whole.batch_prob_sum, msg=label)

        # Every chunk boundary must reproduce the whole-batch result.
        for chunk_size in (1, 2, 5, 11, 100):
            expect_identical(
                self.svc.score_in_chunks(
                    sess, cands, self.policy, chunk_size, use_cache=False
                ),
                f"chunk-{chunk_size}",
            )

        # Shuffled candidate order produces identical scores and ranks.
        shuffled = list(cands)
        random.Random(11).shuffle(shuffled)
        expect_identical(
            self.svc.score_in_chunks(
                sess, shuffled, self.policy, 4, use_cache=False
            ),
            "shuffled",
        )

        # Gap-filled padded batch with an invalid mask ignores filler slots.
        padded: list[object] = []
        mask: list[bool] = []
        for cand in cands:
            padded.append(cand)
            mask.append(True)
            filler = _studio(f"FILL-{len(padded)}", yield_rate=0.05, rating=1.0)
            padded.append(filler)
            mask.append(False)
        expect_identical(
            self.svc.score_in_chunks(
                sess, padded, self.policy, 6, valid_mask=mask, use_cache=False
            ),
            "gap-filled",
        )

    def test_invalid_chunk_size_raises(self) -> None:
        with self.assertRaises(FineScoreError):
            self.svc.score_in_chunks(
                _session(), [_studio("S1")], self.policy, chunk_size=0
            )

    def test_invalid_temperature_and_mask_mismatch_raise_fine_score_error(self) -> None:
        with self.assertRaises(FineScoreError):
            shifted_softmax([1.0, 2.0], temperature=0.0)
        with self.assertRaises(FineScoreError):
            self.svc.score_batch(_session(), [_studio("S1")], self.policy, valid_mask=[True, False])


if __name__ == "__main__":
    unittest.main()
