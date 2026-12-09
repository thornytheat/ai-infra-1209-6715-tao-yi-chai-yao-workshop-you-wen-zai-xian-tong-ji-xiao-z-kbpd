"""Contracts for SQLite WAL optimistic-locked ceramic ranking policy snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PolicyVaultError(ValueError):
    """Raised when policy validation, stage DAG check, or target version lookup fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class StudioPolicySnapshot:
    """Immutable persisted ranking & kiln-window policy bound to a canonical config_hash."""

    version: int
    policy_id: str
    config_hash: str
    operator: str
    note: str
    created_at_utc: str
    is_active: bool
    weights: dict[str, float]
    calibration: dict[str, float]
    firing_window: dict[str, float]
    diversity: dict[str, Any]
    craft_shares: dict[str, str] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "weights": dict(self.weights),
            "calibration": dict(self.calibration),
            "firing_window": dict(self.firing_window),
            "diversity": dict(self.diversity),
            "craft_shares": dict(self.craft_shares),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "policy_id": self.policy_id,
            "config_hash": self.config_hash,
            "operator": self.operator,
            "note": self.note,
            "created_at_utc": self.created_at_utc,
            "is_active": self.is_active,
            "weights": dict(self.weights),
            "calibration": dict(self.calibration),
            "firing_window": dict(self.firing_window),
            "diversity": dict(self.diversity),
            "craft_shares": dict(self.craft_shares),
        }


@dataclass(frozen=True)
class PolicyPublishOutcome:
    """Result of an atomic publish or rollback operation with cache invalidation list."""

    action: str
    snapshot: StudioPolicySnapshot
    previous_version: int | None
    previous_config_hash: str | None
    invalidated_caches: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "previous_version": self.previous_version,
            "previous_config_hash": self.previous_config_hash,
            "invalidated_caches": list(self.invalidated_caches),
            "snapshot": self.snapshot.to_dict(),
        }
