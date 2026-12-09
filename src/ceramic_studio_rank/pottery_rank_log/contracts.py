"""Contracts for ceramic studio ranking audit archive and atomic JSON export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RankLogError(ValueError):
    """Raised on invalid audit query arguments or missing slate archive entries."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SlateArchiveEntry:
    """Persisted ceramic studio final slate bound to policy_version and config_hash."""

    slate_id: str
    session_id: str
    visitor_id: str
    policy_version: int
    config_hash: str
    status_code: str
    created_at_utc: str
    final_count: int
    adjacent_craft_collisions: int
    rejected_summary: dict[str, int] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_id": self.slate_id,
            "session_id": self.session_id,
            "visitor_id": self.visitor_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "status_code": self.status_code,
            "created_at_utc": self.created_at_utc,
            "final_count": self.final_count,
            "adjacent_craft_collisions": self.adjacent_craft_collisions,
            "rejected_summary": dict(self.rejected_summary),
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class AuditExportSummary:
    """Result metadata of an atomic JSON audit log export."""

    export_path: str
    record_count: int
    config_hash_filter: str | None
    exported_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_path": self.export_path,
            "record_count": self.record_count,
            "config_hash_filter": self.config_hash_filter,
            "exported_at_utc": self.exported_at_utc,
        }
