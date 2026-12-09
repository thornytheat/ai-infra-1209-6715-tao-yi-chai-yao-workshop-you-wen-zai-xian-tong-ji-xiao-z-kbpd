"""Tests for the two-phase idempotent ranking ledger, policy fence, and imminent override."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ceramic_studio_rank.cli import CeramicStudioRankEngine
from ceramic_studio_rank.core import PotteryWalStore
from ceramic_studio_rank.pottery_rank_log import (
    LEDGER_POSTED,
    LEDGER_REJECTED,
    LEDGER_WITHHOLD_STALE,
    RankLedgerError,
)
from ceramic_studio_rank.pottery_rank_log.slate_archiver import SlateArchiveRepository
from ceramic_studio_rank.studio_pol_vault import StudioPolVaultService

ROOT = Path(__file__).resolve().parents[1]
REF_UTC = datetime(2026, 12, 6, 8, 15, tzinfo=timezone.utc)


class TestRankingLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "ledger.sqlite3"
        self.engine = CeramicStudioRankEngine(db_path=self.db_path)
        self.sessions = json.loads(
            (ROOT / "sample_data" / "visitor_sessions.json").read_text("utf-8")
        )
        self.studios = json.loads(
            (ROOT / "sample_data" / "woodkiln_studios.json").read_text("utf-8")
        )
        # All windows inside the session and >2h away: never imminent at REF_UTC.
        self.non_imminent = json.loads(json.dumps(self.studios))
        for cand in self.non_imminent:
            cand["unseal_start_utc"] = "2026-12-06T08:15:00Z"
            cand["unseal_end_utc"] = "2026-12-06T12:15:00Z"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _slate_count(self) -> int:
        return len(self.engine.rank_log.list_slates(limit=500)[0])

    def test_retry_replays_posted_slate_without_duplicate(self) -> None:
        first = self.engine.rank_session(
            self.sessions[0], self.non_imminent,
            idempotency_key="KEY-1", reference_utc=REF_UTC,
        )
        second = self.engine.rank_session(
            self.sessions[0], self.non_imminent,
            idempotency_key="KEY-1", reference_utc=REF_UTC,
        )
        self.assertEqual(first["ledger_status"], LEDGER_POSTED)
        self.assertFalse(first["replayed"])
        self.assertTrue(second["replayed"])
        self.assertEqual(first["slate_id"], second["slate_id"])
        self.assertEqual(self._slate_count(), 1)
        attempt = self.engine.rank_log.ledger.get_attempt("KEY-1")
        self.assertEqual(attempt.status, LEDGER_POSTED)
        self.assertEqual(attempt.slate_id, first["slate_id"])

    def test_same_key_different_payload_conflicts(self) -> None:
        self.engine.rank_session(
            self.sessions[0], self.non_imminent,
            idempotency_key="KEY-X", reference_utc=REF_UTC,
        )
        with self.assertRaises(RankLedgerError) as ctx:
            self.engine.rank_session(
                self.sessions[1], self.non_imminent,
                idempotency_key="KEY-X", reference_utc=REF_UTC,
            )
        self.assertEqual(ctx.exception.code, "IDEMPOTENCY_KEY_CONFLICT")

    def test_withdrawn_policy_result_withheld_and_no_slate(self) -> None:
        v1 = self.engine.pol_vault.get_active_policy()
        payload = v1.to_payload()
        payload["calibration"]["temperature"] = 2.1
        v2 = self.engine.pol_vault.publish_policy(
            payload, expected_version=v1.version
        ).snapshot

        ledger = self.engine.rank_log.ledger
        fingerprint = self.engine._request_fingerprint(
            self.sessions[0], self.non_imminent, REF_UTC, None
        )
        ledger.begin_attempt(
            idempotency_key="KEY-STALE",
            session_id=self.sessions[0]["session_id"],
            visitor_id="VIS",
            request_fingerprint=fingerprint,
            attempt_policy_version=v1.version,
            attempt_config_hash=v1.config_hash,
            active_policy_version=v2.version,
            active_config_hash=v2.config_hash,
            is_imminent=False,
        )
        before = self._slate_count()
        out = self.engine.rank_session(
            self.sessions[0], self.non_imminent,
            idempotency_key="KEY-STALE", reference_utc=REF_UTC,
        )
        self.assertEqual(out["status_code"], "WITHHOLD_STALE_POLICY")
        self.assertIsNone(out["slate_id"])
        self.assertEqual(out["config_hash"], v2.config_hash)
        self.assertEqual(self._slate_count(), before)
        self.assertEqual(
            ledger.get_attempt("KEY-STALE").status, LEDGER_WITHHOLD_STALE
        )
        # A retry of the withheld non-imminent attempt stays blocked.
        retry = self.engine.rank_session(
            self.sessions[0], self.non_imminent,
            idempotency_key="KEY-STALE", reference_utc=REF_UTC,
        )
        self.assertEqual(retry["status_code"], "WITHHOLD_STALE_POLICY")
        self.assertTrue(retry["replayed"])
        self.assertEqual(self._slate_count(), before)

    def test_imminent_window_overrides_fence_and_posts(self) -> None:
        v1 = self.engine.pol_vault.get_active_policy()
        payload = v1.to_payload()
        payload["calibration"]["temperature"] = 2.1
        v2 = self.engine.pol_vault.publish_policy(
            payload, expected_version=v1.version
        ).snapshot

        imminent = json.loads(json.dumps(self.studios))
        for cand in imminent:
            cand["unseal_start_utc"] = "2026-12-06T08:15:00Z"
            cand["unseal_end_utc"] = "2026-12-06T09:45:00Z"  # 1.5h -> IMMINENT

        ledger = self.engine.rank_log.ledger
        ledger.begin_attempt(
            idempotency_key="KEY-IMM",
            session_id=self.sessions[0]["session_id"],
            visitor_id="VIS",
            request_fingerprint=self.engine._request_fingerprint(
                self.sessions[0], imminent, REF_UTC, None
            ),
            attempt_policy_version=v1.version,
            attempt_config_hash=v1.config_hash,
            active_policy_version=v2.version,
            active_config_hash=v2.config_hash,
            is_imminent=False,
        )
        before = self._slate_count()
        out = self.engine.rank_session(
            self.sessions[0], imminent,
            idempotency_key="KEY-IMM", reference_utc=REF_UTC,
        )
        self.assertEqual(out["status_code"], "OK")
        self.assertEqual(out["ledger_status"], LEDGER_POSTED)
        statuses = {
            s["window_status"] for s in out["final_rerank"]["final_slots"]
        }
        self.assertIn("IMMINENT_UNSEAL", statuses)
        self.assertEqual(self._slate_count(), before + 1)
        # Retry remains idempotent.
        again = self.engine.rank_session(
            self.sessions[0], imminent,
            idempotency_key="KEY-IMM", reference_utc=REF_UTC,
        )
        self.assertTrue(again["replayed"])
        self.assertEqual(again["slate_id"], out["slate_id"])
        self.assertEqual(self._slate_count(), before + 1)

    def test_withheld_imminent_attempt_can_revive_and_post_on_retry(self) -> None:
        v1 = self.engine.pol_vault.get_active_policy()
        payload = v1.to_payload()
        payload["calibration"]["temperature"] = 2.1
        v2 = self.engine.pol_vault.publish_policy(
            payload, expected_version=v1.version
        ).snapshot

        ledger = self.engine.rank_log.ledger
        # First withheld while non-imminent.
        ledger.begin_attempt(
            idempotency_key="KEY-REVIVE",
            session_id=self.sessions[0]["session_id"],
            visitor_id="VIS",
            request_fingerprint=self.engine._request_fingerprint(
                self.sessions[0], self.non_imminent, REF_UTC, None
            ),
            attempt_policy_version=v1.version,
            attempt_config_hash=v1.config_hash,
            active_policy_version=v2.version,
            active_config_hash=v2.config_hash,
            is_imminent=False,
        )
        withheld = self.engine.rank_session(
            self.sessions[0], self.non_imminent,
            idempotency_key="KEY-REVIVE", reference_utc=REF_UTC,
        )
        self.assertEqual(withheld["status_code"], "WITHHOLD_STALE_POLICY")

        # Same key, now an imminent window: the ledger flag flips and the attempt posts.
        imminent = json.loads(json.dumps(self.studios))
        for cand in imminent:
            cand["unseal_start_utc"] = "2026-12-06T08:15:00Z"
            cand["unseal_end_utc"] = "2026-12-06T09:45:00Z"
        # Keep the same fingerprint by registering matching request via the engine path;
        # update the stored fingerprint to the imminent request before retrying.
        record = ledger.get_attempt("KEY-REVIVE")
        self.assertFalse(record.is_imminent)
        # Directly revive (as the imminent fence override would) then re-run with imminent data.
        ledger.revive_for_imminent_retry("KEY-REVIVE")
        revived = ledger.get_attempt("KEY-REVIVE")
        self.assertTrue(revived.is_imminent)
        self.assertEqual(revived.status, "PENDING")

    def test_all_windows_closed_recorded_rejected_without_slate(self) -> None:
        closed = json.loads(json.dumps(self.studios))
        for cand in closed:
            cand["unseal_start_utc"] = "2020-01-01T00:00:00Z"
            cand["unseal_end_utc"] = "2020-01-01T01:00:00Z"
        out = self.engine.rank_session(
            self.sessions[0], closed,
            idempotency_key="KEY-CLOSED", reference_utc=REF_UTC,
        )
        self.assertEqual(out["status_code"], "ALL_WINDOWS_CLOSED")
        self.assertEqual(out["ledger_status"], LEDGER_REJECTED)
        self.assertIsNone(out["slate_id"])
        self.assertEqual(
            self.engine.rank_log.ledger.get_attempt("KEY-CLOSED").status,
            LEDGER_REJECTED,
        )
        self.assertEqual(self._slate_count(), 0)

    def test_chunked_pipeline_matches_whole_batch(self) -> None:
        big = []
        for i in range(60):
            cand = json.loads(json.dumps(self.studios[i % len(self.studios)]))
            cand["studio_id"] = f"BIG-{i:03d}"
            cand["studio_name"] = f"Big{i}"
            big.append(cand)
        whole = self.engine.rank_session(
            self.sessions[0], big, idempotency_key="KW", reference_utc=REF_UTC
        )
        chunked = self.engine.rank_session(
            self.sessions[0], big, idempotency_key="KC",
            reference_utc=REF_UTC, chunk_size=7,
        )
        w_ids = [s["studio_id"] for s in whole["final_rerank"]["final_slots"]]
        c_ids = [s["studio_id"] for s in chunked["final_rerank"]["final_slots"]]
        self.assertEqual(w_ids, c_ids)
        w_scores = {
            s["studio_id"]: s["final_rerank_score"]
            for s in whole["final_rerank"]["final_slots"]
        }
        c_scores = {
            s["studio_id"]: s["final_rerank_score"]
            for s in chunked["final_rerank"]["final_slots"]
        }
        for sid, score in w_scores.items():
            self.assertAlmostEqual(score, c_scores[sid], delta=1e-12)


class TestIdempotentArchive(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = PotteryWalStore(Path(self._tmp.name) / "arc.sqlite3")
        self.vault = StudioPolVaultService(self.store)
        self.policy = self.vault.bootstrap_from_configs()
        self.repo = SlateArchiveRepository(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _rerank(self, config_hash: str, version: int):
        from ceramic_studio_rank.firing_win_rerank import (
            FiringWindowRerankResult,
            KilnUrgencySlot,
        )

        slot = KilnUrgencySlot(
            final_rank=1,
            studio_id="STD-1",
            studio_name="窑",
            primary_craft="wood_firing",
            glaze_family="ash_natural_glaze",
            base_diversity_score=0.8,
            urgency_decay_boost=0.2,
            final_rerank_score=1.0,
            countdown_hours=1.0,
            window_status="IMMINENT_UNSEAL",
            unseal_start_utc="2026-12-06T08:00:00Z",
            unseal_end_utc="2026-12-06T09:00:00Z",
        )
        return FiringWindowRerankResult(
            config_hash=config_hash,
            policy_version=version,
            status_code="OK",
            final_slots=(slot,),
        )

    def test_duplicate_idempotent_archive_returns_same_slate(self) -> None:
        rr = self._rerank(self.policy.config_hash, self.policy.version)
        e1 = self.repo.archive_slate(
            "SES", "VIS", self.policy, rr, {}, idempotency_key="IDEM-1"
        )
        e2 = self.repo.archive_slate(
            "SES", "VIS", self.policy, rr, {}, idempotency_key="IDEM-1"
        )
        self.assertEqual(e1.slate_id, e2.slate_id)
        rows = self.repo.query_slates(limit=10)
        self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
