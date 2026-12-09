"""Unit tests for config-hash-bound studio ranking audit archive and atomic export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ceramic_studio_rank.core import PotteryWalStore, StoragePersistenceError
from ceramic_studio_rank.firing_win_rerank import (
    FiringWindowRerankResult,
    KilnUrgencySlot,
)
from ceramic_studio_rank.pottery_rank_log import PotteryRankLogService, RankLogError
from ceramic_studio_rank.studio_pol_vault import StudioPolVaultService


def _make_rerank_result(config_hash: str, policy_version: int) -> FiringWindowRerankResult:
    slot = KilnUrgencySlot(
        final_rank=1,
        studio_id="STD-JDZ-001",
        studio_name="浮梁松柴古窑坊",
        primary_craft="wood_firing",
        glaze_family="ash_natural_glaze",
        base_diversity_score=0.81,
        urgency_decay_boost=0.25,
        final_rerank_score=1.06,
        countdown_hours=2.5,
        window_status="ACTIVE_UNSEAL_WINDOW",
        unseal_start_utc="2026-12-06T08:00:00Z",
        unseal_end_utc="2026-12-06T12:00:00Z",
    )
    return FiringWindowRerankResult(
        config_hash=config_hash,
        policy_version=policy_version,
        status_code="OK",
        final_slots=(slot,),
        filtered_out=(),
        adjacent_craft_collisions=0,
    )


class TestPotteryRankLog(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "rank_log.sqlite3"
        self.store = PotteryWalStore(self.db_path)
        self.vault = StudioPolVaultService(self.store)
        self.v1 = self.vault.bootstrap_from_configs()
        self.log_svc = PotteryRankLogService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_and_filter_slates_by_config_hash(self) -> None:
        r1 = _make_rerank_result(self.v1.config_hash, self.v1.version)
        entry1 = self.log_svc.record_slate(
            session_id="SES-A",
            visitor_id="VIS-1",
            policy=self.v1,
            rerank_result=r1,
            rejected_summary={"OVER_BUDGET": 1},
        )
        self.assertTrue(entry1.slate_id.startswith("SLT-"))
        self.assertEqual(entry1.config_hash, self.v1.config_hash)

        p2 = self.v1.to_payload()
        p2["weights"]["studio_rating"] = 1.9
        v2 = self.vault.publish_policy(p2, expected_version=1).snapshot
        r2 = _make_rerank_result(v2.config_hash, v2.version)
        self.log_svc.record_slate("SES-B", "VIS-2", v2, r2)

        only_v1, _ = self.log_svc.list_slates(config_hash=self.v1.config_hash)
        self.assertEqual(len(only_v1), 1)
        self.assertEqual(only_v1[0].session_id, "SES-A")

        only_v2, _ = self.log_svc.list_slates(config_hash=v2.config_hash)
        self.assertEqual(len(only_v2), 1)
        self.assertEqual(only_v2[0].session_id, "SES-B")

    def test_rejects_mismatched_config_hash_on_archive(self) -> None:
        bad_res = _make_rerank_result("wrong-hash-000", self.v1.version)
        with self.assertRaises(RankLogError) as ctx:
            self.log_svc.record_slate("SES-X", "VIS-X", self.v1, bad_res)
        self.assertEqual(ctx.exception.code, "CONFIG_HASH_MISMATCH")

    def test_read_cache_invalidated_when_policy_publishes_new_epoch(self) -> None:
        self.log_svc.record_slate(
            "SES-C", "VIS-C", self.v1, _make_rerank_result(self.v1.config_hash, 1)
        )
        _, hit1 = self.log_svc.list_slates(limit=10)
        _, hit2 = self.log_svc.list_slates(limit=10)
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(self.log_svc.cache_size, 1)

        p2 = self.v1.to_payload()
        p2["firing_window"]["urgency_half_life_hours"] = 6.0
        self.vault.publish_policy(p2, expected_version=1)
        self.assertEqual(self.log_svc.cache_size, 0)
        self.assertGreaterEqual(self.log_svc.cache_invalidations, 1)

        _, hit3 = self.log_svc.list_slates(limit=10)
        self.assertFalse(hit3)

    def test_atomic_json_export_roundtrip(self) -> None:
        self.log_svc.record_slate(
            "SES-EXP", "VIS-EXP", self.v1, _make_rerank_result(self.v1.config_hash, 1)
        )
        export_file = Path(self._tmp.name) / "exports" / "slates_audit.json"
        summary = self.log_svc.export_audit_json(export_file)
        self.assertEqual(summary.record_count, 1)
        self.assertTrue(export_file.is_file())
        loaded = json.loads(export_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded["record_count"], 1)
        self.assertEqual(loaded["records"][0]["session_id"], "SES-EXP")

    def test_atomic_export_unwritable_parent_file_raises_storage_error(self) -> None:
        blocker = Path(self._tmp.name) / "blocker_file"
        blocker.write_text("file not dir", encoding="utf-8")
        with self.assertRaises(StoragePersistenceError) as ctx:
            self.log_svc.export_audit_json(blocker / "audit.json")
        self.assertEqual(ctx.exception.code, "EXPORT_WRITE_FAILED")

    def test_invalid_query_limit_raises_rank_log_error(self) -> None:
        with self.assertRaises(RankLogError) as ctx:
            self.log_svc.list_slates(limit=0)
        self.assertEqual(ctx.exception.code, "INVALID_LIMIT")


if __name__ == "__main__":
    unittest.main()
