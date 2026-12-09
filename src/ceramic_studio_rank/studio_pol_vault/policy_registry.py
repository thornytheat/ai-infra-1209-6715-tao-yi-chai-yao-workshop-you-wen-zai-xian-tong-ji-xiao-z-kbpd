"""SQLite WAL BEGIN IMMEDIATE optimistic-locked policy publish, rollback, and DAG check."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from ceramic_studio_rank.core.pottery_wal_store import (
    PotteryWalStore,
    StaleVersionError,
    canonical_config_hash,
    detect_dependency_cycles,
)
from ceramic_studio_rank.studio_pol_vault.contracts import (
    PolicyPublishOutcome,
    PolicyVaultError,
    StudioPolicySnapshot,
)

DEFAULT_CRAFT_SHARES: dict[str, str] = {
    "wheel_throwing": "0.30",
    "wood_firing": "0.25",
    "celadon_glaze": "0.25",
    "hand_building": "0.20",
}

DEFAULT_POLICY_BODY: dict[str, Any] = {
    "policy_id": "csr-kiln-v1",
    "weights": {
        "yield_rate": 1.35,
        "temp_stability": 1.15,
        "studio_rating": 0.95,
        "craft_match_bonus": 0.85,
        "skill_alignment_bonus": 0.45,
    },
    "calibration": {
        "temperature": 1.25,
        "ood_energy_threshold": -0.65,
        "max_abs_feature_z": 4.2,
        "variance_eps": 1e-6,
    },
    "firing_window": {
        "urgency_half_life_hours": 12.0,
        "imminent_boost_weight": 0.38,
        "preheat_horizon_hours": 72.0,
    },
    "diversity": {
        "sliding_window_size": 2,
        "same_craft_penalty": 0.28,
        "same_glaze_penalty": 0.16,
        "enforce_hard_no_adjacent_same_craft": True,
    },
    "craft_shares": dict(DEFAULT_CRAFT_SHARES),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_and_normalize_policy(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate policy parameters, stage dependency DAG, and canonicalize fields."""
    if not isinstance(raw, dict):
        raise PolicyVaultError("INVALID_POLICY_BODY", "Policy payload must be a JSON object")

    if "stage_dependencies" in raw and raw["stage_dependencies"] is not None:
        graph = raw["stage_dependencies"]
        if not isinstance(graph, dict):
            raise PolicyVaultError(
                "INVALID_STAGE_GRAPH", "stage_dependencies must be an adjacency dict"
            )
        cycles = detect_dependency_cycles(
            {str(k): [str(v) for v in vs] for k, vs in graph.items()}
        )
        if cycles:
            raise PolicyVaultError(
                "STAGE_GRAPH_CYCLE",
                f"Cyclic policy stage dependency detected: {cycles[0]}",
            )

    policy_id = str(raw.get("policy_id") or "").strip()
    if not policy_id:
        raise PolicyVaultError("MISSING_POLICY_ID", "policy_id must be non-empty")

    weights_in = raw.get("weights") or DEFAULT_POLICY_BODY["weights"]
    cal_in = raw.get("calibration") or DEFAULT_POLICY_BODY["calibration"]
    fw_in = raw.get("firing_window") or DEFAULT_POLICY_BODY["firing_window"]
    div_in = raw.get("diversity") or DEFAULT_POLICY_BODY["diversity"]
    shares_in = raw.get("craft_shares") or DEFAULT_CRAFT_SHARES

    weights = {
        "yield_rate": float(weights_in["yield_rate"]),
        "temp_stability": float(weights_in["temp_stability"]),
        "studio_rating": float(weights_in["studio_rating"]),
        "craft_match_bonus": float(weights_in.get("craft_match_bonus", 0.85)),
        "skill_alignment_bonus": float(weights_in.get("skill_alignment_bonus", 0.45)),
    }
    for k, v in weights.items():
        if not math.isfinite(v):
            raise PolicyVaultError("INVALID_WEIGHT", f"Weight '{k}' must be finite")

    calibration = {
        "temperature": float(cal_in["temperature"]),
        "ood_energy_threshold": float(cal_in["ood_energy_threshold"]),
        "max_abs_feature_z": float(cal_in.get("max_abs_feature_z", 4.2)),
        "variance_eps": float(cal_in.get("variance_eps", 1e-6)),
    }
    if not math.isfinite(calibration["temperature"]) or calibration["temperature"] <= 0.0:
        raise PolicyVaultError("INVALID_TEMPERATURE", "calibration.temperature must be > 0")
    if not math.isfinite(calibration["variance_eps"]) or calibration["variance_eps"] <= 0.0:
        raise PolicyVaultError("INVALID_VARIANCE_EPS", "calibration.variance_eps must be > 0")
    if not math.isfinite(calibration["max_abs_feature_z"]) or calibration["max_abs_feature_z"] <= 0.0:
        raise PolicyVaultError("INVALID_Z_THRESHOLD", "calibration.max_abs_feature_z must be > 0")

    firing_window = {
        "urgency_half_life_hours": float(fw_in["urgency_half_life_hours"]),
        "imminent_boost_weight": float(fw_in["imminent_boost_weight"]),
        "preheat_horizon_hours": float(fw_in.get("preheat_horizon_hours", 72.0)),
    }
    if not math.isfinite(firing_window["urgency_half_life_hours"]) or firing_window["urgency_half_life_hours"] <= 0.0:
        raise PolicyVaultError("INVALID_HALF_LIFE", "urgency_half_life_hours must be > 0")
    if not math.isfinite(firing_window["imminent_boost_weight"]) or firing_window["imminent_boost_weight"] < 0.0:
        raise PolicyVaultError("INVALID_BOOST_WEIGHT", "imminent_boost_weight must be >= 0")

    diversity = {
        "sliding_window_size": int(div_in.get("sliding_window_size", 2)),
        "same_craft_penalty": float(div_in.get("same_craft_penalty", 0.28)),
        "same_glaze_penalty": float(div_in.get("same_glaze_penalty", 0.16)),
        "enforce_hard_no_adjacent_same_craft": bool(
            div_in.get("enforce_hard_no_adjacent_same_craft", True)
        ),
    }
    if diversity["sliding_window_size"] < 1:
        raise PolicyVaultError("INVALID_WINDOW_SIZE", "sliding_window_size must be >= 1")

    normalized_shares: dict[str, str] = {}
    share_total = Decimal("0")
    for craft, val in sorted(dict(shares_in).items()):
        try:
            dec = Decimal(str(val))
        except InvalidOperation as exc:
            raise PolicyVaultError(
                "INVALID_CRAFT_SHARE", f"Invalid craft share for '{craft}': {val}"
            ) from exc
        if not dec.is_finite() or dec < Decimal("0"):
            raise PolicyVaultError(
                "INVALID_CRAFT_SHARE", f"Negative/non-finite share for '{craft}'"
            )
        normalized_shares[str(craft)] = str(dec)
        share_total += dec
    if share_total <= Decimal("0"):
        raise PolicyVaultError("ZERO_SHARE_SUM", "Sum of craft_shares must be positive")

    return {
        "policy_id": policy_id,
        "weights": weights,
        "calibration": calibration,
        "firing_window": firing_window,
        "diversity": diversity,
        "craft_shares": normalized_shares,
    }


def _row_to_snapshot(row: Any) -> StudioPolicySnapshot:
    body = json.loads(row["policy_json"])
    return StudioPolicySnapshot(
        version=int(row["version"]),
        policy_id=str(row["policy_id"]),
        config_hash=str(row["config_hash"]),
        operator=str(row["operator"]),
        note=str(row["note"]),
        created_at_utc=str(row["created_at_utc"]),
        is_active=bool(int(row["is_active"])),
        weights=dict(body["weights"]),
        calibration=dict(body["calibration"]),
        firing_window=dict(body["firing_window"]),
        diversity=dict(body["diversity"]),
        craft_shares=dict(body["craft_shares"]),
    )


class PolicyRegistryStore:
    """Manages versioned ranking policies in SQLite WAL with optimistic concurrency control."""

    def __init__(self, wal_store: PotteryWalStore) -> None:
        self.wal_store = wal_store

    def ensure_seeded(self, default_body: dict[str, Any] | None = None) -> StudioPolicySnapshot:
        """Seed initial policy version 1 if no policy versions exist yet."""
        seed_raw = default_body or DEFAULT_POLICY_BODY
        normalized = validate_and_normalize_policy(seed_raw)
        cfg_hash = canonical_config_hash(normalized)
        now_iso = _utc_now_iso()

        with self.wal_store.immediate_transaction() as conn:
            ptr = conn.execute(
                "SELECT active_version, active_config_hash FROM studio_policy_pointer WHERE slot_id = 1;"
            ).fetchone()
            if ptr is None:
                conn.execute(
                    """
                    INSERT INTO studio_policy_versions (
                        version, policy_id, config_hash, operator, note, policy_json, is_active, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?);
                    """,
                    (
                        1,
                        normalized["policy_id"],
                        cfg_hash,
                        "system-bootstrap",
                        "Initial default kiln ranking policy",
                        json.dumps(normalized, sort_keys=True, ensure_ascii=False),
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO studio_policy_pointer (slot_id, active_version, active_config_hash, updated_at_utc)
                    VALUES (1, 1, ?, ?);
                    """,
                    (cfg_hash, now_iso),
                )
                active_ver = 1
                active_hash = cfg_hash
            else:
                active_ver = int(ptr["active_version"])
                active_hash = str(ptr["active_config_hash"])
            row = conn.execute(
                "SELECT * FROM studio_policy_versions WHERE version = ?;", (active_ver,)
            ).fetchone()
        self.wal_store.epoch_bus.notify(self.wal_store.namespace, active_hash, active_ver)
        return _row_to_snapshot(row)

    def get_active(self) -> StudioPolicySnapshot:
        with self.wal_store.read_connection() as conn:
            row = conn.execute(
                """
                SELECT v.* FROM studio_policy_versions v
                JOIN studio_policy_pointer p ON v.version = p.active_version
                WHERE p.slot_id = 1;
                """
            ).fetchone()
        if row is None:
            return self.ensure_seeded()
        return _row_to_snapshot(row)

    def list_versions(self) -> list[StudioPolicySnapshot]:
        with self.wal_store.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM studio_policy_versions ORDER BY version DESC;"
            ).fetchall()
        return [_row_to_snapshot(r) for r in rows]

    def publish(
        self,
        policy_payload: dict[str, Any],
        expected_version: int,
        operator: str = "kiln-operator",
        note: str = "policy update",
    ) -> PolicyPublishOutcome:
        """Atomically publish a new policy version using BEGIN IMMEDIATE optimistic locking."""
        normalized = validate_and_normalize_policy(policy_payload)
        cfg_hash = canonical_config_hash(normalized)
        now_iso = _utc_now_iso()

        with self.wal_store.immediate_transaction() as conn:
            ptr = conn.execute(
                "SELECT active_version, active_config_hash FROM studio_policy_pointer WHERE slot_id = 1;"
            ).fetchone()
            if ptr is None:
                raise PolicyVaultError(
                    "POLICY_NOT_INITIALIZED", "No active policy pointer in database"
                )
            prev_ver = int(ptr["active_version"])
            prev_hash = str(ptr["active_config_hash"])
            if prev_ver != expected_version:
                raise StaleVersionError(expected_version=expected_version, actual_version=prev_ver)

            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM studio_policy_versions;"
            ).fetchone()
            next_ver = int(max_row["max_ver"]) + 1

            conn.execute("UPDATE studio_policy_versions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO studio_policy_versions (
                    version, policy_id, config_hash, operator, note, policy_json, is_active, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?);
                """,
                (
                    next_ver,
                    normalized["policy_id"],
                    cfg_hash,
                    operator,
                    note,
                    json.dumps(normalized, sort_keys=True, ensure_ascii=False),
                    now_iso,
                ),
            )
            conn.execute(
                """
                UPDATE studio_policy_pointer
                SET active_version = ?, active_config_hash = ?, updated_at_utc = ?
                WHERE slot_id = 1;
                """,
                (next_ver, cfg_hash, now_iso),
            )
            row = conn.execute(
                "SELECT * FROM studio_policy_versions WHERE version = ?;", (next_ver,)
            ).fetchone()

        invoked = self.wal_store.epoch_bus.notify(self.wal_store.namespace, cfg_hash, next_ver)
        return PolicyPublishOutcome(
            action="PUBLISH",
            snapshot=_row_to_snapshot(row),
            previous_version=prev_ver,
            previous_config_hash=prev_hash,
            invalidated_caches=tuple(invoked),
        )

    def rollback(
        self,
        target_version: int,
        expected_version: int,
        operator: str = "kiln-operator",
        note: str = "rollback to prior version",
    ) -> PolicyPublishOutcome:
        """Atomically roll back active policy pointer to a prior version with version lock."""
        now_iso = _utc_now_iso()
        with self.wal_store.immediate_transaction() as conn:
            ptr = conn.execute(
                "SELECT active_version, active_config_hash FROM studio_policy_pointer WHERE slot_id = 1;"
            ).fetchone()
            if ptr is None:
                raise PolicyVaultError(
                    "POLICY_NOT_INITIALIZED", "No active policy pointer in database"
                )
            prev_ver = int(ptr["active_version"])
            prev_hash = str(ptr["active_config_hash"])
            if prev_ver != expected_version:
                raise StaleVersionError(expected_version=expected_version, actual_version=prev_ver)

            target_row = conn.execute(
                "SELECT * FROM studio_policy_versions WHERE version = ?;", (target_version,)
            ).fetchone()
            if target_row is None:
                raise PolicyVaultError(
                    "TARGET_VERSION_NOT_FOUND",
                    f"Policy version {target_version} does not exist",
                )

            target_hash = str(target_row["config_hash"])
            conn.execute("UPDATE studio_policy_versions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                "UPDATE studio_policy_versions SET is_active = 1 WHERE version = ?;",
                (target_version,),
            )
            conn.execute(
                """
                UPDATE studio_policy_pointer
                SET active_version = ?, active_config_hash = ?, updated_at_utc = ?
                WHERE slot_id = 1;
                """,
                (target_version, target_hash, now_iso),
            )
            updated_row = conn.execute(
                "SELECT * FROM studio_policy_versions WHERE version = ?;", (target_version,)
            ).fetchone()

        invoked = self.wal_store.epoch_bus.notify(
            self.wal_store.namespace, target_hash, target_version
        )
        return PolicyPublishOutcome(
            action="ROLLBACK",
            snapshot=_row_to_snapshot(updated_row),
            previous_version=prev_ver,
            previous_config_hash=prev_hash,
            invalidated_caches=tuple(invoked),
        )
