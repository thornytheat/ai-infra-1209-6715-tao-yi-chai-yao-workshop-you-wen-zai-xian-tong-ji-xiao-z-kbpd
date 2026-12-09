"""SQLite WAL store, optimistic locking, atomic JSON export, and config-hash epoch bus."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


class StoragePersistenceError(RuntimeError):
    """Raised when SQLite WAL or atomic JSON persistence fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class StaleVersionError(RuntimeError):
    """Raised when an optimistic-locked write observes a mismatched version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        super().__init__(
            f"Stale policy version: expected {expected_version}, actual {actual_version}"
        )
        self.code = "STALE_POLICY_VERSION"
        self.expected_version = expected_version
        self.actual_version = actual_version


def canonical_config_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON."""
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def detect_dependency_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan SCC detector returning any non-trivial or self-loop cycles."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    nodes = sorted(set(graph.keys()) | {nbr for nbrs in graph.values() for nbr in nbrs})
    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            node, idx = call_stack[-1]
            neighbors = graph.get(node, [])
            if idx < len(neighbors):
                call_stack[-1] = (node, idx + 1)
                nxt = neighbors[idx]
                if nxt not in indices:
                    indices[nxt] = lowlink[nxt] = index_counter
                    index_counter += 1
                    tarjan_stack.append(nxt)
                    on_stack.add(nxt)
                    call_stack.append((nxt, 0))
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nxt])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == indices[node]:
                    comp: list[str] = []
                    while True:
                        member = tarjan_stack.pop()
                        on_stack.discard(member)
                        comp.append(member)
                        if member == node:
                            break
                    if len(comp) > 1 or node in graph.get(node, []):
                        sccs.append(sorted(comp))
    return sccs


class PolicyEpochBus:
    """Thread-safe registry tracking active config_hash per store key and invalidating caches."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._epochs: dict[str, tuple[int, str]] = {}
        self._listeners: dict[str, dict[str, Callable[[str, int], None]]] = {}

    def subscribe(
        self,
        namespace: str,
        listener_id: str,
        callback: Callable[[str, int], None],
    ) -> None:
        with self._lock:
            self._listeners.setdefault(namespace, {})[listener_id] = callback

    def notify(self, namespace: str, config_hash: str, version: int) -> list[str]:
        with self._lock:
            self._epochs[namespace] = (version, config_hash)
            callbacks = list(self._listeners.get(namespace, {}).items())
        invoked: list[str] = []
        for listener_id, cb in callbacks:
            cb(config_hash, version)
            invoked.append(listener_id)
        return invoked

    def current_epoch(self, namespace: str) -> tuple[int, str] | None:
        with self._lock:
            return self._epochs.get(namespace)

    def clear_namespace(self, namespace: str) -> None:
        with self._lock:
            self._epochs.pop(namespace, None)
            self._listeners.pop(namespace, None)


GLOBAL_EPOCH_BUS = PolicyEpochBus()


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Atomically write JSON to target_path via tempfile.NamedTemporaryFile + os.replace."""
    dest = Path(target_path)
    parent = dest.parent
    tmp_path: str | None = None
    try:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except OSError as exc:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise StoragePersistenceError(
            "EXPORT_WRITE_FAILED",
            f"Failed to atomically write JSON to {dest}: {exc}",
        ) from exc


class PotteryWalStore:
    """SQLite WAL connection manager with BEGIN IMMEDIATE locking and schema bootstrap."""

    def __init__(
        self,
        db_path: str | Path,
        epoch_bus: PolicyEpochBus | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.namespace = str(self.db_path)
        self.epoch_bus = epoch_bus or GLOBAL_EPOCH_BUS
        self._write_lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=5.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            raise StoragePersistenceError(
                "DB_PATH_NOT_WRITABLE",
                f"Cannot open SQLite WAL database at {self.db_path}: {exc}",
            ) from exc

    def _init_schema(self) -> None:
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS studio_policy_versions (
                    version INTEGER PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    note TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS studio_policy_pointer (
                    slot_id INTEGER PRIMARY KEY CHECK (slot_id = 1),
                    active_version INTEGER NOT NULL,
                    active_config_hash TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pottery_rank_slates (
                    slate_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    visitor_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    status_code TEXT NOT NULL,
                    slate_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            # Idempotency column added after the initial snapshot; migrate pre-existing
            # databases in place so a unique retry key can be enforced per slate.
            slate_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(pottery_rank_slates);").fetchall()
            }
            if "idempotency_key" not in slate_cols:
                conn.execute(
                    "ALTER TABLE pottery_rank_slates ADD COLUMN idempotency_key TEXT;"
                )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_pottery_rank_slates_idem
                ON pottery_rank_slates (idempotency_key)
                WHERE idempotency_key IS NOT NULL;
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pottery_rank_slates_hash
                ON pottery_rank_slates (config_hash, created_at_utc DESC);
                """
            )
            # Two-phase ranking ledger: every ranking attempt is registered before the
            # expensive pipeline runs and only committed (posted) after the policy fence
            # passes, so retries never double-post and withdrawn policies never post.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ranking_attempt_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    visitor_id TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    attempt_policy_version INTEGER NOT NULL,
                    attempt_config_hash TEXT NOT NULL,
                    active_policy_version INTEGER NOT NULL,
                    active_config_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    is_imminent INTEGER NOT NULL DEFAULT 0,
                    slate_id TEXT,
                    result_json TEXT,
                    detail_code TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ranking_ledger_status
                ON ranking_attempt_ledger (status, updated_at_utc DESC);
                """
            )

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception as exc:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                if isinstance(exc, (StaleVersionError, StoragePersistenceError)):
                    raise
                if isinstance(exc, (sqlite3.Error, OSError)):
                    raise StoragePersistenceError(
                        "DB_TRANSACTION_FAILED",
                        f"SQLite WAL transaction failed: {exc}",
                    ) from exc
                raise
            finally:
                conn.close()

    def wal_mode_status(self) -> str:
        with self.read_connection() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"
