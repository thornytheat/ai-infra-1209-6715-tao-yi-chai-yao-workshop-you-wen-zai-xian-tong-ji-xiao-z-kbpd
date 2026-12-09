"""Unit tests for SQLite WAL optimistic-locked policy vault and config_hash bus."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from ceramic_studio_rank.core import (
    PotteryWalStore,
    StaleVersionError,
    StoragePersistenceError,
)
from ceramic_studio_rank.studio_pol_vault import (
    PolicyVaultError,
    StudioPolVaultService,
)


class TestStudioPolVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "pol_vault.sqlite3"
        self.store = PotteryWalStore(self.db_path)
        self.vault = StudioPolVaultService(self.store)
        self.v1 = self.vault.bootstrap_from_configs()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_wal_mode_enabled_and_initial_version_seeded(self) -> None:
        self.assertEqual(self.store.wal_mode_status(), "wal")
        self.assertEqual(self.v1.version, 1)
        self.assertTrue(self.v1.is_active)
        self.assertEqual(len(self.v1.config_hash), 64)

    def test_stale_version_publish_rejected_optimistic_lock(self) -> None:
        payload = self.v1.to_payload()
        payload["weights"]["yield_rate"] = 1.80
        pub = self.vault.publish_policy(payload, expected_version=1, operator="master-chen")
        self.assertEqual(pub.snapshot.version, 2)

        stale_payload = copy.deepcopy(payload)
        stale_payload["weights"]["yield_rate"] = 0.50
        with self.assertRaises(StaleVersionError) as ctx:
            self.vault.publish_policy(stale_payload, expected_version=1, operator="stale-bot")
        self.assertEqual(ctx.exception.code, "STALE_POLICY_VERSION")
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.vault.get_active_policy().weights["yield_rate"], 1.80)

    def test_publish_and_rollback_restore_exact_config_hash_and_notify_bus(self) -> None:
        events: list[tuple[str, int]] = []
        self.store.epoch_bus.subscribe(
            self.store.namespace, "listener-probe", lambda h, v: events.append((h, v))
        )

        p2 = self.v1.to_payload()
        p2["calibration"]["temperature"] = 1.9
        out2 = self.vault.publish_policy(p2, expected_version=1)
        self.assertNotEqual(out2.snapshot.config_hash, self.v1.config_hash)
        self.assertIn("listener-probe", out2.invalidated_caches)

        rb = self.vault.rollback_policy(target_version=1, expected_version=2)
        self.assertEqual(rb.action, "ROLLBACK")
        self.assertEqual(rb.snapshot.version, 1)
        self.assertEqual(rb.snapshot.config_hash, self.v1.config_hash)
        self.assertEqual(events[-1], (self.v1.config_hash, 1))

        # Stale rollback rejected as well
        with self.assertRaises(StaleVersionError):
            self.vault.rollback_policy(target_version=2, expected_version=2)

    def test_cyclic_stage_dependency_graph_rejected(self) -> None:
        p = self.v1.to_payload()
        p["stage_dependencies"] = {
            "welford": ["fine_score"],
            "fine_score": ["rerank"],
            "rerank": ["welford"],
        }
        with self.assertRaises(PolicyVaultError) as ctx:
            self.vault.publish_policy(p, expected_version=1)
        self.assertEqual(ctx.exception.code, "STAGE_GRAPH_CYCLE")

    def test_invalid_calibration_or_missing_target_version_rejected(self) -> None:
        bad = self.v1.to_payload()
        bad["calibration"]["temperature"] = -0.5
        with self.assertRaises(PolicyVaultError) as ctx1:
            self.vault.publish_policy(bad, expected_version=1)
        self.assertEqual(ctx1.exception.code, "INVALID_TEMPERATURE")

        with self.assertRaises(PolicyVaultError) as ctx2:
            self.vault.rollback_policy(target_version=99, expected_version=1)
        self.assertEqual(ctx2.exception.code, "TARGET_VERSION_NOT_FOUND")

    def test_unwritable_parent_file_path_raises_storage_persistence_error(self) -> None:
        blocker = Path(self._tmp.name) / "regular_blocker_file"
        blocker.write_text("not a directory", encoding="utf-8")
        with self.assertRaises(StoragePersistenceError) as ctx:
            PotteryWalStore(blocker / "nested.sqlite3")
        self.assertEqual(ctx.exception.code, "DB_PATH_NOT_WRITABLE")


if __name__ == "__main__":
    unittest.main()
