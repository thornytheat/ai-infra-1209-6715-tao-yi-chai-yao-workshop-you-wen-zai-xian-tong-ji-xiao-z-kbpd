"""Performance regression guards for chunked vs whole-batch 10k replay.

These guard structural properties (identical output, bounded memory, no slowdown) rather
than hard-coding wall-clock thresholds, so they stay deterministic on shared CI runners.
The absolute -30% / <=2x measurements live in scripts/bench_replay.py and are run on demand.
"""

from __future__ import annotations

import json
import tempfile
import tracemalloc
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ceramic_studio_rank.cli import CeramicStudioRankEngine
from ceramic_studio_rank.glaze_welford import GlazeWelfordService

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = datetime(2026, 12, 6, 8, 15, tzinfo=timezone.utc)
CRAFTS = ("wheel_throwing", "wood_firing", "celadon_glaze", "hand_building")
GLAZES = (
    "longquan_celadon",
    "ash_natural_glaze",
    "tenmoku_iron",
    "underglaze_cobalt",
    "raw_stoneware",
)


def _build(n: int) -> tuple[dict, list[dict]]:
    session = {
        "session_id": "SES-PERF",
        "visitor_id": "VIS-PERF",
        "preferred_crafts": ["wood_firing", "celadon_glaze"],
        "skill_tier": "apprentice",
        "session_start_utc": "2026-12-06T08:15:00Z",
        "session_end_utc": "2026-12-06T12:15:00Z",
        "max_bench_fee_cny": "500.00",
        "target_slots": 20,
    }
    studios = []
    for i in range(n):
        studios.append(
            {
                "studio_id": f"PERF-{i:05d}",
                "studio_name": f"Perf Kiln {i}",
                "primary_craft": CRAFTS[i % len(CRAFTS)],
                "glaze_family": GLAZES[i % len(GLAZES)],
                "skill_tiers": ["novice", "apprentice", "artisan"],
                "bench_fee_cny": f"{200 + (i % 200)}.00",
                "firing_yield_rate": 0.70 + (i % 100) * 0.002,
                "kiln_temp_stability": 0.72 + (i % 80) * 0.003,
                "studio_rating": 4.0 + (i % 90) * 0.01,
                "unseal_start_utc": "2026-12-06T08:15:00Z",
                "unseal_end_utc": "2026-12-06T12:15:00Z",
                "available_benches": 5,
            }
        )
    return session, studios


class TestChunkedReplayPerformance(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.engine = CeramicStudioRankEngine(
            db_path=Path(self._tmp.name) / "perf.sqlite3"
        )
        self.session, self.studios = _build(10_000)
        self.bundle = self.engine.ctx_service.ingest(self.session, self.studios)
        snap = self.engine.pol_vault.get_active_policy()
        self.fine_spec, _, _ = self.engine._build_stage_specs(snap)
        self.baseline = GlazeWelfordService(
            self.fine_spec.variance_eps
        ).fit_baseline(self.bundle.candidates)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_chunked_output_matches_whole_batch(self) -> None:
        whole = self.engine.fine_scorer.score_batch(
            self.bundle.session, self.bundle.candidates, self.fine_spec,
            baseline=self.baseline, use_cache=False,
        )
        chunked = self.engine.fine_scorer.score_in_chunks(
            self.bundle.session, self.bundle.candidates, self.fine_spec, 512,
            baseline=self.baseline, use_cache=False,
        )
        self.assertEqual(
            [s.candidate.studio_id for s in whole.scored],
            [s.candidate.studio_id for s in chunked.scored],
        )
        whole_by_id = {s.candidate.studio_id: s for s in whole.scored}
        for item in chunked.scored:
            ref = whole_by_id[item.candidate.studio_id]
            self.assertAlmostEqual(
                item.calibrated_score, ref.calibrated_score, delta=1e-12
            )
            self.assertEqual(item.batch_softmax_prob, ref.batch_softmax_prob)
        self.assertEqual(chunked.batch_prob_sum, whole.batch_prob_sum)

    def test_chunked_peak_memory_within_two_times_whole_batch(self) -> None:
        def run_whole() -> object:
            return self.engine.fine_scorer.score_batch(
                self.bundle.session, self.bundle.candidates, self.fine_spec,
                baseline=self.baseline, use_cache=False,
            )

        def run_chunked() -> object:
            return self.engine.fine_scorer.score_in_chunks(
                self.bundle.session, self.bundle.candidates, self.fine_spec, 512,
                baseline=self.baseline, use_cache=False,
            )

        tracemalloc.start()
        run_whole()
        _, whole_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        run_chunked()
        _, chunk_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertLessEqual(chunk_peak, whole_peak * 2)

    def test_chunked_path_not_slower_than_whole_batch_scoring(self) -> None:
        import time

        def timed(fn) -> float:
            fn()  # warm-up
            best = float("inf")
            for _ in range(3):
                start = time.perf_counter()
                fn()
                best = min(best, time.perf_counter() - start)
            return best

        whole_t = timed(
            lambda: self.engine.fine_scorer.score_batch(
                self.bundle.session, self.bundle.candidates, self.fine_spec,
                baseline=self.baseline, use_cache=False,
            )
        )
        chunk_t = timed(
            lambda: self.engine.fine_scorer.score_in_chunks(
                self.bundle.session, self.bundle.candidates, self.fine_spec, 512,
                baseline=self.baseline, use_cache=False,
            )
        )
        # Structural guard only: chunking must never regress scoring throughput.
        self.assertLessEqual(chunk_t, whole_t)


if __name__ == "__main__":
    unittest.main()
