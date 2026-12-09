"""Unit tests for ceramic visitor session context and candidate ingestion."""

from __future__ import annotations

import unittest
from datetime import timezone
from decimal import Decimal
from pathlib import Path

from ceramic_studio_rank.potter_ctx_in import (
    PotterContextError,
    PotterContextService,
)

ROOT = Path(__file__).resolve().parents[1]


def _sample_session(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "session_id": "SES-CTX-001",
        "visitor_id": "VIS-101",
        "preferred_crafts": ["柴烧", "celadon_glaze"],
        "skill_tier": "apprentice",
        "session_start_utc": "2026-12-06T16:00:00+08:00",
        "session_end_utc": "2026-12-06T12:00:00Z",
        "max_bench_fee_cny": "CNY 450.00",
        "target_slots": 5,
    }
    base.update(overrides)
    return base


def _sample_studio(studio_id: str = "STD-1", **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "studio_id": studio_id,
        "studio_name": "浮梁松柴窑坊",
        "primary_craft": "wood_firing",
        "glaze_family": "ash_natural_glaze",
        "skill_tiers": ["apprentice", "artisan"],
        "bench_fee_cny": "320.00",
        "firing_yield_rate": 0.86,
        "kiln_temp_stability": 0.91,
        "studio_rating": 4.82,
        "unseal_start_utc": "2026-12-06T08:00:00Z",
        "unseal_end_utc": "2026-12-06T12:00:00Z",
        "available_benches": 4,
    }
    base.update(overrides)
    return base


class TestPotterCtxIn(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PotterContextService()

    def test_normalizes_chinese_craft_aliases_and_mixed_timezones(self) -> None:
        bundle = self.svc.ingest(_sample_session(), [_sample_studio()])
        self.assertEqual(bundle.session.preferred_crafts, ("wood_firing", "celadon_glaze"))
        self.assertEqual(bundle.session.session_start_utc.tzinfo, timezone.utc)
        self.assertEqual(bundle.session.session_start_utc.hour, 8)
        self.assertEqual(bundle.session.session_end_utc.hour, 12)
        self.assertEqual(bundle.session.max_bench_fee_cny, Decimal("450.00"))
        self.assertEqual(len(bundle.candidates), 1)

    def test_rejects_naive_timestamp_without_timezone(self) -> None:
        bad = _sample_session(session_start_utc="2026-12-06T08:00:00")
        with self.assertRaises(PotterContextError) as ctx:
            self.svc.ingest(bad, [_sample_studio()])
        self.assertEqual(ctx.exception.code, "MISSING_TIMEZONE")

    def test_rejects_degenerate_zero_length_half_open_session_window(self) -> None:
        bad = _sample_session(
            session_start_utc="2026-12-06T10:00:00Z",
            session_end_utc="2026-12-06T10:00:00Z",
        )
        with self.assertRaises(PotterContextError) as ctx:
            self.svc.ingest(bad, [_sample_studio()])
        self.assertEqual(ctx.exception.code, "INVALID_SESSION_WINDOW")

    def test_isolates_over_budget_sold_out_and_malformed_candidates(self) -> None:
        studios = [
            _sample_studio("STD-OK"),
            _sample_studio("STD-EXPENSIVE", bench_fee_cny="980.00"),
            _sample_studio("STD-FULL", available_benches=0),
            _sample_studio("STD-BAD-SENTINEL", firing_yield_rate="N/A"),
            _sample_studio("STD-OK"),
        ]
        bundle = self.svc.ingest(_sample_session(), studios)
        self.assertEqual([c.studio_id for c in bundle.candidates], ["STD-OK"])
        reasons = {r.studio_id: r.reason_code for r in bundle.rejected}
        self.assertEqual(reasons["STD-EXPENSIVE"], "OVER_BUDGET")
        self.assertEqual(reasons["STD-FULL"], "NO_AVAILABLE_BENCH")
        self.assertEqual(reasons["STD-BAD-SENTINEL"], "INVALID_METRIC")
        self.assertIn("DUPLICATE_STUDIO_ID", [r.reason_code for r in bundle.rejected])

    def test_rejects_invalid_skill_tier_and_empty_crafts(self) -> None:
        with self.assertRaises(PotterContextError) as ctx1:
            self.svc.ingest(_sample_session(skill_tier="grandmaster"), [])
        self.assertEqual(ctx1.exception.code, "INVALID_SKILL_TIER")
        with self.assertRaises(PotterContextError) as ctx2:
            self.svc.ingest(_sample_session(preferred_crafts=[]), [])
        self.assertEqual(ctx2.exception.code, "INVALID_PREFERRED_CRAFTS")

    def test_ingest_from_sample_data_files(self) -> None:
        bundle = self.svc.ingest_from_files(
            ROOT / "sample_data" / "visitor_sessions.json",
            ROOT / "sample_data" / "woodkiln_studios.json",
            session_index=0,
        )
        self.assertEqual(bundle.session.session_id, "SES-20261206-A")
        self.assertEqual(len(bundle.candidates), 8)
        self.assertEqual(sum(bundle.craft_counts.values()), 8)


if __name__ == "__main__":
    unittest.main()
