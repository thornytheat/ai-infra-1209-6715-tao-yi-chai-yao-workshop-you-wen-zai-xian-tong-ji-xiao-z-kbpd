"""Public service facade for ceramic ranking policy publish, rollback, and bootstrap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ceramic_studio_rank.core.pottery_wal_store import PotteryWalStore
from ceramic_studio_rank.studio_pol_vault.contracts import (
    PolicyPublishOutcome,
    PolicyVaultError,
    StudioPolicySnapshot,
)
from ceramic_studio_rank.studio_pol_vault.policy_registry import (
    DEFAULT_POLICY_BODY,
    PolicyRegistryStore,
)


class StudioPolVaultService:
    """High-level policy registry facade backed by SQLite WAL optimistic locking."""

    def __init__(self, wal_store: PotteryWalStore) -> None:
        self.wal_store = wal_store
        self._registry = PolicyRegistryStore(wal_store)

    def bootstrap_from_configs(
        self,
        policy_config_path: str | Path | None = None,
        quota_config_path: str | Path | None = None,
    ) -> StudioPolicySnapshot:
        """Load initial policy JSON files if provided and ensure version 1 is seeded."""
        body = dict(DEFAULT_POLICY_BODY)
        if policy_config_path is not None and Path(policy_config_path).is_file():
            loaded = json.loads(Path(policy_config_path).read_text(encoding="utf-8"))
            for key in ("policy_id", "weights", "calibration", "firing_window", "diversity"):
                if key in loaded:
                    body[key] = loaded[key]
        if quota_config_path is not None and Path(quota_config_path).is_file():
            q_loaded = json.loads(Path(quota_config_path).read_text(encoding="utf-8"))
            if "craft_shares" in q_loaded:
                body["craft_shares"] = q_loaded["craft_shares"]
        return self._registry.ensure_seeded(body)

    def get_active_policy(self) -> StudioPolicySnapshot:
        """Fetch currently active policy snapshot from SQLite WAL."""
        return self._registry.get_active()

    def list_policy_versions(self) -> list[StudioPolicySnapshot]:
        """Return all persisted policy versions sorted newest first."""
        return self._registry.list_versions()

    def publish_policy(
        self,
        policy_payload: dict[str, Any],
        expected_version: int,
        operator: str = "kiln-operator",
        note: str = "policy update",
    ) -> PolicyPublishOutcome:
        """Publish new policy version guarded by optimistic expected_version lock."""
        if expected_version < 1:
            raise PolicyVaultError("INVALID_EXPECTED_VERSION", "expected_version must be >= 1")
        return self._registry.publish(
            policy_payload=policy_payload,
            expected_version=expected_version,
            operator=operator,
            note=note,
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        operator: str = "kiln-operator",
        note: str = "rollback policy",
    ) -> PolicyPublishOutcome:
        """Roll back active policy pointer to target_version under optimistic lock."""
        if target_version < 1 or expected_version < 1:
            raise PolicyVaultError(
                "INVALID_VERSION_ARGS", "target_version and expected_version must be >= 1"
            )
        return self._registry.rollback(
            target_version=target_version,
            expected_version=expected_version,
            operator=operator,
            note=note,
        )
