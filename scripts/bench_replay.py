"""10k-candidate replay benchmark: whole-batch vs streaming chunked pipeline.

Two layers are reported because fixed per-request overhead (context parsing, the
diversity mixer, SQLite ledger and JSON serialization) is shared by both paths and
would otherwise mask the algorithmic gain of chunked processing:

  1. Scoring layer (``score_batch`` vs ``score_in_chunks``) — the work that split-batch
     processing actually changes. Acceptance targets from the delivery brief:
       - chunked scoring time at least 30% lower than the whole-batch baseline
       - chunked peak memory no more than 2x the whole-batch peak
  2. End-to-end layer — full idempotent pipeline including all shared fixed costs.

Both paths produce bit-identical final slates; the chunked path merely bounds scratch
memory and defers per-candidate diagnostic Decimal work to surfaced candidates.
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ceramic_studio_rank.cli import CeramicStudioRankEngine  # noqa: E402
from ceramic_studio_rank.glaze_welford import GlazeWelfordService  # noqa: E402

N_CANDIDATES = 10_000
CHUNK_SIZE = 512
REFERENCE = datetime(2026, 12, 6, 8, 15, tzinfo=timezone.utc)
CRAFTS = ("wheel_throwing", "wood_firing", "celadon_glaze", "hand_building")
GLAZES = (
    "longquan_celadon",
    "ash_natural_glaze",
    "tenmoku_iron",
    "underglaze_cobalt",
    "raw_stoneware",
)


def build_payload(n: int) -> tuple[dict, list[dict]]:
    session = {
        "session_id": "SES-BENCH",
        "visitor_id": "VIS-BENCH",
        "preferred_crafts": ["wood_firing", "celadon_glaze", "wheel_throwing"],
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
                "studio_id": f"BENCH-{i:05d}",
                "studio_name": f"Bench Kiln {i}",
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


def time_min(fn, repeats: int = 7):
    fn()  # warm-up
    samples = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return min(samples)


def peak_memory(fn):
    gc.collect()
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak, result


def main() -> int:
    session, studios = build_payload(N_CANDIDATES)
    engine = CeramicStudioRankEngine(db_path=Path(tempfile.mkdtemp()) / "bench.sqlite3")
    bundle = engine.ctx_service.ingest(session, studios)
    snapshot = engine.pol_vault.get_active_policy()
    fine_spec, _div_spec, _win_spec = engine._build_stage_specs(snapshot)
    baseline = GlazeWelfordService(fine_spec.variance_eps).fit_baseline(bundle.candidates)
    scorer = engine.fine_scorer

    # ---- Layer 1: pure scoring (the work chunking actually changes) ----
    whole_t = time_min(
        lambda: scorer.score_batch(
            bundle.session, bundle.candidates, fine_spec,
            baseline=baseline, use_cache=False,
        )
    )
    chunk_t = time_min(
        lambda: scorer.score_in_chunks(
            bundle.session, bundle.candidates, fine_spec, CHUNK_SIZE,
            baseline=baseline, use_cache=False,
        )
    )
    whole_peak, whole_res = peak_memory(
        lambda: scorer.score_batch(
            bundle.session, bundle.candidates, fine_spec,
            baseline=baseline, use_cache=False,
        )
    )
    chunk_peak, chunk_res = peak_memory(
        lambda: scorer.score_in_chunks(
            bundle.session, bundle.candidates, fine_spec, CHUNK_SIZE,
            baseline=baseline, use_cache=False,
        )
    )
    scoring_reduction = (whole_t - chunk_t) / whole_t * 100.0
    scoring_mem_ratio = chunk_peak / whole_peak

    # ---- Layer 2: end-to-end idempotent pipeline (includes shared fixed costs) ----
    engine.rank_session(
        session, studios[:50], idempotency_key="WARM", reference_utc=REFERENCE
    )

    def e2e_whole() -> None:
        engine.rank_session(
            session, studios, idempotency_key=f"E2E-W-{time.perf_counter_ns()}",
            reference_utc=REFERENCE,
        )

    def e2e_chunk() -> None:
        engine.rank_session(
            session, studios, idempotency_key=f"E2E-C-{time.perf_counter_ns()}",
            reference_utc=REFERENCE, chunk_size=CHUNK_SIZE,
        )

    e2e_whole_t = time_min(e2e_whole, repeats=5)
    e2e_chunk_t = time_min(e2e_chunk, repeats=5)
    e2e_reduction = (e2e_whole_t - e2e_chunk_t) / e2e_whole_t * 100.0

    same_order = [
        s.candidate.studio_id for s in whole_res.scored
    ] == [s.candidate.studio_id for s in chunk_res.scored]

    report = {
        "candidates": N_CANDIDATES,
        "chunk_size": CHUNK_SIZE,
        "scoring_layer": {
            "whole_batch_seconds": round(whole_t, 4),
            "chunked_seconds": round(chunk_t, 4),
            "time_reduction_pct": round(scoring_reduction, 2),
            "whole_batch_peak_mb": round(whole_peak / (1024 * 1024), 2),
            "chunked_peak_mb": round(chunk_peak / (1024 * 1024), 2),
            "chunk_peak_over_whole": round(scoring_mem_ratio, 2),
        },
        "end_to_end_layer": {
            "whole_batch_seconds": round(e2e_whole_t, 4),
            "chunked_seconds": round(e2e_chunk_t, 4),
            "time_reduction_pct": round(e2e_reduction, 2),
        },
        "scored_count_whole": len(whole_res.scored),
        "scored_count_chunk": len(chunk_res.scored),
        "final_scored_order_identical": same_order,
        "acceptance": {
            "scoring_time_reduction_ge_30pct": scoring_reduction >= 30.0,
            "scoring_mem_ratio_le_2x": scoring_mem_ratio <= 2.0,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if same_order else 1


if __name__ == "__main__":
    raise SystemExit(main())
