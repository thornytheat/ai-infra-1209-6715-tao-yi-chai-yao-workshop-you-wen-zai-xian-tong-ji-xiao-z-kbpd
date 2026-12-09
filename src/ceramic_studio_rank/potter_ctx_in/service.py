"""Public service facade for visitor session and ceramic studio context ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ceramic_studio_rank.potter_ctx_in.contracts import (
    ParsedContextBundle,
    PotterContextError,
)
from ceramic_studio_rank.potter_ctx_in.session_parser import (
    parse_studio_candidates,
    parse_visitor_session,
)


class PotterContextService:
    """Ingests and validates visitor preference payloads and studio candidates."""

    def ingest(
        self,
        session_payload: dict[str, Any],
        studio_payloads: list[dict[str, Any]],
    ) -> ParsedContextBundle:
        """Validate visitor session and partition studio candidates into accepted/rejected."""
        session = parse_visitor_session(session_payload)
        accepted, rejected = parse_studio_candidates(studio_payloads, session)
        craft_counts: dict[str, int] = {}
        for studio in accepted:
            craft_counts[studio.primary_craft] = craft_counts.get(studio.primary_craft, 0) + 1
        return ParsedContextBundle(
            session=session,
            candidates=tuple(accepted),
            rejected=tuple(rejected),
            craft_counts=craft_counts,
        )

    def ingest_from_files(
        self,
        session_file: str | Path,
        studios_file: str | Path,
        session_index: int = 0,
    ) -> ParsedContextBundle:
        """Load session and studio lists from JSON files on disk."""
        s_path = Path(session_file)
        st_path = Path(studios_file)
        if not s_path.is_file() or not st_path.is_file():
            raise PotterContextError(
                "SAMPLE_FILE_MISSING",
                f"Missing session or studio JSON file: {s_path}, {st_path}",
            )
        raw_sessions = json.loads(s_path.read_text(encoding="utf-8"))
        raw_studios = json.loads(st_path.read_text(encoding="utf-8"))
        if isinstance(raw_sessions, list):
            if session_index < 0 or session_index >= len(raw_sessions):
                raise PotterContextError(
                    "SESSION_INDEX_OUT_OF_RANGE",
                    f"session_index {session_index} out of range",
                )
            session_obj = raw_sessions[session_index]
        else:
            session_obj = raw_sessions
        if isinstance(raw_studios, dict) and "studios" in raw_studios:
            raw_studios = raw_studios["studios"]
        return self.ingest(session_obj, raw_studios)
