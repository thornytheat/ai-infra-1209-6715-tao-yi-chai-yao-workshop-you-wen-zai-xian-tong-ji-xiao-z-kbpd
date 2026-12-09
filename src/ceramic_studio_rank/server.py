"""Pure-stdlib ThreadingHTTPServer API for ceramic_studio_rank."""

from __future__ import annotations

import json
import os
import signal
import sys
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ceramic_studio_rank.cli import (
    CeramicStudioRankEngine,
    DEFAULT_POLICY_CFG,
    DEFAULT_QUOTA_CFG,
    PROJECT_ROOT,
)
from ceramic_studio_rank.core import StaleVersionError, StoragePersistenceError
from ceramic_studio_rank.craft_div_mixer import CraftDiversityError
from ceramic_studio_rank.firing_win_rerank import FiringWindowError
from ceramic_studio_rank.glaze_welford import WelfordNormalizationError
from ceramic_studio_rank.potter_ctx_in import PotterContextError
from ceramic_studio_rank.pottery_rank_log import RankLedgerError, RankLogError
from ceramic_studio_rank.studio_fine_score import FineScoreError
from ceramic_studio_rank.studio_pol_vault import PolicyVaultError

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness, WAL mode, and active policy hash"},
    {"method": "GET", "path": "/routes", "summary": "HTTP endpoint catalog"},
    {"method": "GET", "path": "/api/pottery/logs", "summary": "Query archived ranking slates"},
    {"method": "POST", "path": "/api/pottery/rank", "summary": "Rank ceramic studios for a visitor session"},
    {"method": "POST", "path": "/api/pottery/policy/publish", "summary": "Publish new policy with optimistic lock"},
    {"method": "POST", "path": "/api/pottery/policy/rollback", "summary": "Roll back policy to target version"},
]


def _parse_iso_optional(raw: Any) -> datetime | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise PotterContextError("INVALID_TIMESTAMP", "reference_utc must be an ISO-8601 string")
    text = raw.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PotterContextError("INVALID_TIMESTAMP", f"Invalid ISO timestamp: {raw}") from exc
    if dt.tzinfo is None:
        raise PotterContextError("MISSING_TIMEZONE", "reference_utc must specify timezone offset")
    return dt.astimezone(timezone.utc)


def create_request_handler(engine: CeramicStudioRankEngine) -> type[BaseHTTPRequestHandler]:
    """Bind an HTTP request handler class to a CeramicStudioRankEngine instance."""

    class CeramicRankRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise PotterContextError("INVALID_CONTENT_LENGTH", "Malformed Content-Length") from exc
            if length <= 0:
                raise PotterContextError("EMPTY_REQUEST_BODY", "Request body cannot be empty")
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PotterContextError("MALFORMED_JSON", f"Invalid JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise PotterContextError("INVALID_PAYLOAD", "JSON body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            try:
                if path == "/healthz":
                    snap = engine.pol_vault.get_active_policy()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "service": "ceramic_studio_rank",
                            "wal_mode": engine.store.wal_mode_status(),
                            "active_version": snap.version,
                            "config_hash": snap.config_hash,
                        },
                    )
                    return

                if path == "/routes":
                    self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
                    return

                if path == "/api/pottery/logs":
                    cfg_hash = query.get("config_hash", [None])[0]
                    sess_id = query.get("session_id", [None])[0]
                    raw_limit = query.get("limit", ["50"])[0]
                    try:
                        limit = int(raw_limit)
                    except ValueError as exc:
                        raise RankLogError("INVALID_LIMIT", "limit query param must be integer") from exc
                    entries, cache_hit = engine.rank_log.list_slates(
                        config_hash=cfg_hash,
                        session_id=sess_id,
                        limit=limit,
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "count": len(entries),
                            "cache_hit": cache_hit,
                            "cache_invalidations": engine.rank_log.cache_invalidations,
                            "records": [e.to_dict() for e in entries],
                        },
                    )
                    return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error_code": "ROUTE_NOT_FOUND", "message": f"Unknown route {path}"},
                )
            except (RankLogError, StoragePersistenceError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_code": exc.code, "message": exc.message},
                )

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()

                if path == "/api/pottery/rank":
                    if "session" not in body or "studios" not in body:
                        raise PotterContextError(
                            "MISSING_RANK_FIELDS",
                            "Payload requires 'session' object and 'studios' list",
                        )
                    ref_utc = _parse_iso_optional(body.get("reference_utc"))
                    persist_log = bool(body.get("persist_log", True))
                    idem_key = body.get("idempotency_key")
                    if idem_key is not None and not isinstance(idem_key, str):
                        raise PotterContextError(
                            "INVALID_IDEMPOTENCY_KEY", "idempotency_key must be a string"
                        )
                    chunk_raw = body.get("chunk_size")
                    chunk_size = None
                    if chunk_raw is not None:
                        if isinstance(chunk_raw, bool) or not isinstance(chunk_raw, int) or chunk_raw < 1:
                            raise PotterContextError(
                                "INVALID_CHUNK_SIZE", "chunk_size must be a positive integer"
                            )
                        chunk_size = chunk_raw
                    result = engine.rank_session(
                        session_payload=body["session"],
                        studios_payload=body["studios"],
                        reference_utc=ref_utc,
                        persist_log=persist_log,
                        idempotency_key=idem_key,
                        chunk_size=chunk_size,
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/pottery/policy/publish":
                    if "policy" not in body or "expected_version" not in body:
                        raise PolicyVaultError(
                            "MISSING_PUBLISH_FIELDS",
                            "Payload requires 'policy' object and 'expected_version' integer",
                        )
                    expected = body["expected_version"]
                    if isinstance(expected, bool) or not isinstance(expected, int):
                        raise PolicyVaultError(
                            "INVALID_EXPECTED_VERSION", "expected_version must be an integer"
                        )
                    outcome = engine.pol_vault.publish_policy(
                        policy_payload=body["policy"],
                        expected_version=expected,
                        operator=str(body.get("operator") or "api-operator"),
                        note=str(body.get("note") or "api publish"),
                    )
                    self._send_json(HTTPStatus.OK, outcome.to_dict())
                    return

                if path == "/api/pottery/policy/rollback":
                    if "target_version" not in body or "expected_version" not in body:
                        raise PolicyVaultError(
                            "MISSING_ROLLBACK_FIELDS",
                            "Payload requires 'target_version' and 'expected_version' integers",
                        )
                    target = body["target_version"]
                    expected = body["expected_version"]
                    if (
                        isinstance(target, bool)
                        or isinstance(expected, bool)
                        or not isinstance(target, int)
                        or not isinstance(expected, int)
                    ):
                        raise PolicyVaultError(
                            "INVALID_VERSION_ARGS",
                            "target_version and expected_version must be integers",
                        )
                    outcome = engine.pol_vault.rollback_policy(
                        target_version=target,
                        expected_version=expected,
                        operator=str(body.get("operator") or "api-operator"),
                        note=str(body.get("note") or "api rollback"),
                    )
                    self._send_json(HTTPStatus.OK, outcome.to_dict())
                    return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error_code": "ROUTE_NOT_FOUND", "message": f"Unknown route {path}"},
                )

            except StaleVersionError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error_code": exc.code,
                        "message": str(exc),
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                )
            except RankLedgerError as exc:
                status = (
                    HTTPStatus.CONFLICT
                    if exc.code == "IDEMPOTENCY_KEY_CONFLICT"
                    else HTTPStatus.BAD_REQUEST
                )
                self._send_json(status, {"error_code": exc.code, "message": exc.message})
            except (
                PotterContextError,
                WelfordNormalizationError,
                FineScoreError,
                CraftDiversityError,
                FiringWindowError,
                PolicyVaultError,
                RankLogError,
                StoragePersistenceError,
            ) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_code": exc.code, "message": exc.message},
                )

    return CeramicRankRequestHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, CeramicStudioRankEngine]:
    resolved_db = Path(
        db_path or os.environ.get("CSR_DB_PATH") or (PROJECT_ROOT / "data" / "ceramic_studio_rank.sqlite3")
    )
    policy_cfg = os.environ.get("CSR_POLICY_CONFIG") or DEFAULT_POLICY_CFG
    quota_cfg = os.environ.get("CSR_QUOTA_CONFIG") or DEFAULT_QUOTA_CFG
    enable_stage_cache = os.environ.get("CSR_ENABLE_STAGE_CACHE", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    engine = CeramicStudioRankEngine(
        db_path=resolved_db,
        policy_config_path=policy_cfg,
        quota_config_path=quota_cfg,
        enable_stage_cache=enable_stage_cache,
    )
    handler_cls = create_request_handler(engine)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    return httpd, engine


def main() -> int:
    host = os.environ.get("CSR_HOST", "0.0.0.0")
    port = int(os.environ.get("CSR_PORT", "8000"))
    httpd, _ = create_server(host=host, port=port)

    def _shutdown(_signum: int, _frame: Any) -> None:
        httpd.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
