"""End-to-end integration tests for CLI, HTTP server, sample_data, and cross-module version propagation."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from ceramic_studio_rank.cli import CeramicStudioRankEngine, run_cli
from ceramic_studio_rank.server import create_server

ROOT = Path(__file__).resolve().parents[1]


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e_ceramic.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_demo_and_degraded_sample_data_roundtrip(self) -> None:
        rc_demo, out_demo = run_cli(["--db-path", str(self.db_path), "demo"])
        self.assertEqual(rc_demo, 0)
        self.assertEqual(out_demo["status_code"], "OK")
        self.assertEqual(out_demo["diversity_mixing"]["adjacent_craft_collisions"], 0)
        self.assertEqual(out_demo["final_rerank"]["adjacent_craft_collisions"], 0)
        self.assertGreater(len(out_demo["final_rerank"]["final_slots"]), 0)

        rc_deg, out_deg = run_cli(["--db-path", str(self.db_path), "degraded"])
        self.assertEqual(rc_deg, 0)
        self.assertEqual(out_deg["status_code"], "OK")
        rejected = out_deg["rejected_summary"]
        self.assertEqual(rejected.get("OVER_BUDGET"), 1)
        self.assertEqual(rejected.get("OOD_ENERGY_REJECTED"), 1)
        self.assertEqual(rejected.get("EXPIRED_WINDOW"), 1)
        final_ids = [s["studio_id"] for s in out_deg["final_rerank"]["final_slots"]]
        self.assertIn("STD-EDGE-EXACT-START", final_ids)
        self.assertNotIn("STD-EDGE-EXACT-END", final_ids)
        self.assertNotIn("STD-OOD-PLASTIC", final_ids)

    def test_cli_publish_rollback_logs_and_atomic_export(self) -> None:
        run_cli(["--db-path", str(self.db_path), "demo"])
        policy_file = Path(self._tmp.name) / "policy_v2.json"
        new_policy = json.loads((ROOT / "configs" / "kiln_rank_policy.json").read_text("utf-8"))
        new_policy["weights"]["yield_rate"] = 2.1
        new_policy["craft_shares"] = json.loads(
            (ROOT / "configs" / "craft_quota_rules.json").read_text("utf-8")
        )["craft_shares"]
        policy_file.write_text(json.dumps(new_policy), encoding="utf-8")

        rc_pub, out_pub = run_cli(
            [
                "--db-path",
                str(self.db_path),
                "publish",
                "--policy-json",
                str(policy_file),
                "--expected-version",
                "1",
            ]
        )
        self.assertEqual(rc_pub, 0)
        self.assertEqual(out_pub["snapshot"]["version"], 2)

        rc_rb, out_rb = run_cli(
            [
                "--db-path",
                str(self.db_path),
                "rollback",
                "--target-version",
                "1",
                "--expected-version",
                "2",
            ]
        )
        self.assertEqual(rc_rb, 0)
        self.assertEqual(out_rb["snapshot"]["version"], 1)

        export_path = Path(self._tmp.name) / "cli_logs_export.json"
        rc_logs, out_logs = run_cli(
            ["--db-path", str(self.db_path), "logs", "--export-json", str(export_path)]
        )
        self.assertEqual(rc_logs, 0)
        self.assertEqual(out_logs["count"], 1)
        self.assertTrue(export_path.is_file())

    def test_policy_publish_rollback_invalidates_three_modules(self) -> None:
        engine = CeramicStudioRankEngine(
            db_path=self.db_path, enable_stage_cache=True
        )
        sessions = json.loads((ROOT / "sample_data" / "visitor_sessions.json").read_text("utf-8"))
        studios = json.loads((ROOT / "sample_data" / "woodkiln_studios.json").read_text("utf-8"))

        # Populate caches in studio_fine_score, firing_win_rerank, and pottery_rank_log
        res1 = engine.rank_session(sessions[0], studios)
        self.assertEqual(engine.fine_scorer.cache_size, 1)
        self.assertEqual(engine.win_reranker.cache_size, 1)
        _, hit_before = engine.rank_log.list_slates(limit=10)
        self.assertFalse(hit_before)
        self.assertEqual(engine.rank_log.cache_size, 1)

        # Second call hits all caches before policy change
        res1_cached = engine.rank_session(sessions[0], studios, persist_log=False)
        self.assertTrue(res1_cached["fine_ranking"]["cache_hit"])
        self.assertTrue(res1_cached["final_rerank"]["cache_hit"])
        _, log_hit = engine.rank_log.list_slates(limit=10)
        self.assertTrue(log_hit)

        # Publish new policy -> invalidates all 3 downstream caches via config_hash
        v1 = engine.pol_vault.get_active_policy()
        v2_payload = v1.to_payload()
        v2_payload["firing_window"]["urgency_half_life_hours"] = 4.0
        v2_payload["calibration"]["temperature"] = 1.65
        outcome = engine.pol_vault.publish_policy(v2_payload, expected_version=1)

        self.assertIn("studio_fine_score", outcome.invalidated_caches)
        self.assertIn("firing_win_rerank", outcome.invalidated_caches)
        self.assertIn("pottery_rank_log", outcome.invalidated_caches)
        self.assertEqual(engine.fine_scorer.cache_size, 0)
        self.assertEqual(engine.win_reranker.cache_size, 0)
        self.assertEqual(engine.rank_log.cache_size, 0)

        res2 = engine.rank_session(sessions[0], studios)
        self.assertEqual(res2["policy_version"], 2)
        self.assertNotEqual(res2["config_hash"], res1["config_hash"])
        self.assertFalse(res2["fine_ranking"]["cache_hit"])
        self.assertFalse(res2["final_rerank"]["cache_hit"])

        # Roll back to v1 -> invalidates again and restores v1 config_hash
        rb_outcome = engine.pol_vault.rollback_policy(target_version=1, expected_version=2)
        self.assertEqual(rb_outcome.snapshot.config_hash, v1.config_hash)
        self.assertEqual(engine.fine_scorer.cache_size, 0)
        self.assertEqual(engine.win_reranker.cache_size, 0)
        self.assertEqual(engine.rank_log.cache_size, 0)

    def test_http_server_roundtrip_healthz_routes_rank_policy_and_logs(self) -> None:
        httpd, _ = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            st_h, health = _http_json(f"{base}/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["wal_mode"], "wal")
            self.assertEqual(health["active_version"], 1)

            st_r, routes = _http_json(f"{base}/routes")
            self.assertEqual(st_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/pottery/rank", paths)
            self.assertIn("/api/pottery/policy/publish", paths)
            self.assertIn("/api/pottery/policy/rollback", paths)
            self.assertIn("/api/pottery/logs", paths)

            sessions = json.loads((ROOT / "sample_data" / "visitor_sessions.json").read_text("utf-8"))
            studios = json.loads((ROOT / "sample_data" / "woodkiln_studios.json").read_text("utf-8"))
            st_rank, rank_out = _http_json(
                f"{base}/api/pottery/rank",
                method="POST",
                payload={"session": sessions[1], "studios": studios},
            )
            self.assertEqual(st_rank, 200)
            self.assertEqual(rank_out["status_code"], "OK")

            st_logs, logs_out = _http_json(f"{base}/api/pottery/logs?limit=10")
            self.assertEqual(st_logs, 200)
            self.assertEqual(logs_out["count"], 1)

            new_pol = json.loads((ROOT / "configs" / "kiln_rank_policy.json").read_text("utf-8"))
            new_pol["weights"]["temp_stability"] = 1.85
            st_pub, pub_out = _http_json(
                f"{base}/api/pottery/policy/publish",
                method="POST",
                payload={"policy": new_pol, "expected_version": 1},
            )
            self.assertEqual(st_pub, 200)
            self.assertEqual(pub_out["snapshot"]["version"], 2)

            st_rb, rb_out = _http_json(
                f"{base}/api/pottery/policy/rollback",
                method="POST",
                payload={"target_version": 1, "expected_version": 2},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb_out["snapshot"]["version"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_http_rank_idempotent_retry_returns_same_slate(self) -> None:
        httpd, engine = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            sessions = json.loads((ROOT / "sample_data" / "visitor_sessions.json").read_text("utf-8"))
            studios = json.loads((ROOT / "sample_data" / "woodkiln_studios.json").read_text("utf-8"))
            payload = {
                "session": sessions[0],
                "studios": studios,
                "idempotency_key": "HTTP-IDEM-1",
            }
            st1, r1 = _http_json(f"{base}/api/pottery/rank", method="POST", payload=payload)
            st2, r2 = _http_json(f"{base}/api/pottery/rank", method="POST", payload=payload)
            self.assertEqual(st1, 200)
            self.assertEqual(st2, 200)
            self.assertEqual(r1["slate_id"], r2["slate_id"])
            self.assertFalse(r1["replayed"])
            self.assertTrue(r2["replayed"])
            # Only one archived slate despite two POSTs.
            logs = engine.rank_log.list_slates(limit=50)[0]
            self.assertEqual(len(logs), 1)

            # Same key with a different payload is a 409 conflict.
            conflict = dict(payload)
            conflict["session"] = sessions[1]
            stc, rc = _http_json(f"{base}/api/pottery/rank", method="POST", payload=conflict)
            self.assertEqual(stc, 409)
            self.assertEqual(rc["error_code"], "IDEMPOTENCY_KEY_CONFLICT")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_http_rank_rejects_invalid_chunk_size(self) -> None:
        httpd, _ = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            sessions = json.loads((ROOT / "sample_data" / "visitor_sessions.json").read_text("utf-8"))
            studios = json.loads((ROOT / "sample_data" / "woodkiln_studios.json").read_text("utf-8"))
            st, body = _http_json(
                f"{base}/api/pottery/rank",
                method="POST",
                payload={"session": sessions[0], "studios": studios, "chunk_size": 0},
            )
            self.assertEqual(st, 400)
            self.assertEqual(body["error_code"], "INVALID_CHUNK_SIZE")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_http_server_returns_400_on_malformed_payload_and_409_on_stale_version(self) -> None:
        httpd, _ = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            st_bad, err_bad = _http_json(
                f"{base}/api/pottery/rank",
                method="POST",
                payload={"session": {"session_id": "X"}, "studios": []},
            )
            self.assertEqual(st_bad, 400)
            self.assertIn("error_code", err_bad)

            st_missing, err_missing = _http_json(
                f"{base}/api/pottery/policy/publish",
                method="POST",
                payload={"expected_version": 1},
            )
            self.assertEqual(st_missing, 400)
            self.assertEqual(err_missing["error_code"], "MISSING_PUBLISH_FIELDS")

            new_pol = json.loads((ROOT / "configs" / "kiln_rank_policy.json").read_text("utf-8"))
            st_stale, err_stale = _http_json(
                f"{base}/api/pottery/policy/publish",
                method="POST",
                payload={"policy": new_pol, "expected_version": 99},
            )
            self.assertEqual(st_stale, 409)
            self.assertEqual(err_stale["error_code"], "STALE_POLICY_VERSION")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_cli_returns_nonzero_json_error_on_invalid_input(self) -> None:
        bad_input = Path(self._tmp.name) / "bad_input.json"
        bad_input.write_text('{"session": {}, "studios": []}', encoding="utf-8")
        rc, out = run_cli(["--db-path", str(self.db_path), "rank", "--input-json", str(bad_input)])
        self.assertEqual(rc, 1)
        self.assertIn("error_code", out)


if __name__ == "__main__":
    unittest.main()
