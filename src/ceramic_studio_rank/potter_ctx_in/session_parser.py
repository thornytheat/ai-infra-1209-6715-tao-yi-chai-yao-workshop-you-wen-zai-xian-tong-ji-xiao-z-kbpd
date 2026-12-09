"""Parsing and validation rules for ceramic visitor sessions and studio candidates."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from ceramic_studio_rank.potter_ctx_in.contracts import (
    CRAFT_ALIASES,
    NULL_SENTINELS,
    VALID_CRAFTS,
    VALID_GLAZE_FAMILIES,
    VALID_SKILL_TIERS,
    PotterContextError,
    PotterSessionRequest,
    RejectedCandidateRecord,
    StudioSessionCandidate,
)

_FEE_STRIP_RE = re.compile(r"^(?:CNY|RMB|¥|￥)\s*", re.IGNORECASE)


def normalize_craft_token(raw: Any) -> str:
    """Map craft name or Chinese/English synonym to canonical craft token."""
    if not isinstance(raw, str):
        raise PotterContextError("INVALID_CRAFT_TOKEN", "Craft token must be a string")
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = CRAFT_ALIASES.get(cleaned) or CRAFT_ALIASES.get(raw.strip())
    if canonical not in VALID_CRAFTS:
        raise PotterContextError(
            "INVALID_CRAFT_TOKEN",
            f"Unsupported ceramic craft '{raw}'; expected one of {VALID_CRAFTS}",
        )
    return canonical


def parse_utc_timestamp(raw: Any, field_name: str) -> datetime:
    """Parse ISO-8601 timestamp with explicit offset and normalize to UTC."""
    if not isinstance(raw, str) or raw.strip().lower() in NULL_SENTINELS:
        raise PotterContextError(
            "INVALID_TIMESTAMP",
            f"Field '{field_name}' must be a non-empty ISO-8601 timestamp",
        )
    text = raw.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PotterContextError(
            "INVALID_TIMESTAMP",
            f"Field '{field_name}' is not valid ISO-8601: {raw}",
        ) from exc
    if parsed.tzinfo is None:
        raise PotterContextError(
            "MISSING_TIMEZONE",
            f"Field '{field_name}' must include explicit timezone offset (e.g. Z or +08:00)",
        )
    return parsed.astimezone(timezone.utc)


def parse_decimal_fee(raw: Any, field_name: str) -> Decimal:
    """Parse CNY bench fee into quantized 2-decimal Decimal."""
    if isinstance(raw, bool) or raw is None:
        raise PotterContextError("INVALID_FEE", f"Field '{field_name}' is missing")
    text = str(raw).strip()
    if text.lower() in NULL_SENTINELS:
        raise PotterContextError("INVALID_FEE", f"Field '{field_name}' is null sentinel")
    text = _FEE_STRIP_RE.sub("", text).replace(",", "")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise PotterContextError(
            "INVALID_FEE", f"Field '{field_name}' is not a valid decimal: {raw}"
        ) from exc
    if not value.is_finite() or value < Decimal("0"):
        raise PotterContextError(
            "INVALID_FEE", f"Field '{field_name}' must be finite and non-negative"
        )
    return value.quantize(Decimal("0.01"))


def _parse_bounded_float(
    raw: Any,
    field_name: str,
    low: float,
    high: float,
) -> float:
    if isinstance(raw, bool) or raw is None:
        raise PotterContextError("INVALID_METRIC", f"Missing metric '{field_name}'")
    if isinstance(raw, str) and raw.strip().lower() in NULL_SENTINELS:
        raise PotterContextError("INVALID_METRIC", f"Null sentinel in '{field_name}'")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise PotterContextError(
            "INVALID_METRIC", f"Non-numeric '{field_name}': {raw}"
        ) from exc
    if not math.isfinite(val) or val < low or val > high:
        raise PotterContextError(
            "OUT_OF_RANGE_METRIC",
            f"Metric '{field_name}'={val} outside [{low}, {high}]",
        )
    return val


def parse_visitor_session(payload: dict[str, Any]) -> PotterSessionRequest:
    """Validate and normalize a ceramic visitor ranking request payload."""
    if not isinstance(payload, dict):
        raise PotterContextError("INVALID_PAYLOAD", "Session payload must be a JSON object")

    session_id = str(payload.get("session_id") or "").strip()
    visitor_id = str(payload.get("visitor_id") or "").strip()
    if not session_id or not visitor_id:
        raise PotterContextError(
            "MISSING_SESSION_IDENTITY",
            "Both 'session_id' and 'visitor_id' must be non-empty",
        )

    raw_crafts = payload.get("preferred_crafts")
    if not isinstance(raw_crafts, list) or not raw_crafts:
        raise PotterContextError(
            "INVALID_PREFERRED_CRAFTS",
            "'preferred_crafts' must be a non-empty list",
        )
    seen_crafts: list[str] = []
    for item in raw_crafts:
        norm = normalize_craft_token(item)
        if norm not in seen_crafts:
            seen_crafts.append(norm)

    skill_tier = str(payload.get("skill_tier") or "").strip().lower()
    if skill_tier not in VALID_SKILL_TIERS:
        raise PotterContextError(
            "INVALID_SKILL_TIER",
            f"Unsupported skill_tier '{skill_tier}'; expected {VALID_SKILL_TIERS}",
        )

    start_utc = parse_utc_timestamp(payload.get("session_start_utc"), "session_start_utc")
    end_utc = parse_utc_timestamp(payload.get("session_end_utc"), "session_end_utc")
    if start_utc >= end_utc:
        raise PotterContextError(
            "INVALID_SESSION_WINDOW",
            "Half-open session window requires session_start_utc < session_end_utc",
        )

    max_fee = parse_decimal_fee(payload.get("max_bench_fee_cny"), "max_bench_fee_cny")

    raw_slots = payload.get("target_slots", 6)
    if isinstance(raw_slots, bool) or not isinstance(raw_slots, int) or raw_slots < 1 or raw_slots > 50:
        raise PotterContextError(
            "INVALID_TARGET_SLOTS",
            "'target_slots' must be an integer between 1 and 50",
        )

    return PotterSessionRequest(
        session_id=session_id,
        visitor_id=visitor_id,
        preferred_crafts=tuple(seen_crafts),
        skill_tier=skill_tier,
        session_start_utc=start_utc,
        session_end_utc=end_utc,
        max_bench_fee_cny=max_fee,
        target_slots=raw_slots,
    )


def parse_studio_candidates(
    raw_studios: list[dict[str, Any]],
    session: PotterSessionRequest,
) -> tuple[list[StudioSessionCandidate], list[RejectedCandidateRecord]]:
    """Parse candidate studio sessions, isolating malformed/over-budget/sold-out items."""
    if not isinstance(raw_studios, list):
        raise PotterContextError("INVALID_STUDIOS_LIST", "'studios' must be a list")

    accepted: list[StudioSessionCandidate] = []
    rejected: list[RejectedCandidateRecord] = []
    seen_ids: set[str] = set()
    # Replay batches frequently repeat identical unseal windows; memoize the expensive
    # ISO parse + UTC conversion per call. Scoped locally so no state leaks across requests.
    ts_cache: dict[str, datetime] = {}

    def _cached_utc(raw_ts: Any, field: str) -> datetime:
        key = raw_ts if isinstance(raw_ts, str) else None
        if key is not None and key in ts_cache:
            return ts_cache[key]
        parsed_ts = parse_utc_timestamp(raw_ts, field)
        if key is not None:
            ts_cache[key] = parsed_ts
        return parsed_ts

    for idx, item in enumerate(raw_studios):
        if not isinstance(item, dict):
            rejected.append(
                RejectedCandidateRecord(
                    studio_id=f"ROW-{idx}",
                    studio_name="",
                    reason_code="MALFORMED_STUDIO_RECORD",
                    detail="Candidate entry is not a JSON object",
                )
            )
            continue

        studio_id = str(item.get("studio_id") or f"ROW-{idx}").strip()
        studio_name = str(item.get("studio_name") or "").strip()

        if not studio_id or not studio_name:
            rejected.append(
                RejectedCandidateRecord(
                    studio_id=studio_id,
                    studio_name=studio_name,
                    reason_code="MALFORMED_STUDIO_RECORD",
                    detail="Missing studio_id or studio_name",
                )
            )
            continue

        if studio_id in seen_ids:
            rejected.append(
                RejectedCandidateRecord(
                    studio_id=studio_id,
                    studio_name=studio_name,
                    reason_code="DUPLICATE_STUDIO_ID",
                    detail=f"Duplicate studio_id '{studio_id}' ignored",
                )
            )
            continue
        seen_ids.add(studio_id)

        try:
            primary_craft = normalize_craft_token(item.get("primary_craft"))
            glaze_family = str(item.get("glaze_family") or "").strip().lower()
            if glaze_family not in VALID_GLAZE_FAMILIES:
                raise PotterContextError(
                    "INVALID_GLAZE_FAMILY",
                    f"Unsupported glaze_family '{glaze_family}'",
                )

            raw_tiers = item.get("skill_tiers")
            if not isinstance(raw_tiers, list) or not raw_tiers:
                raise PotterContextError("INVALID_SKILL_TIERS", "Missing skill_tiers list")
            tiers: list[str] = []
            for tier_val in raw_tiers:
                t_norm = str(tier_val).strip().lower()
                if t_norm not in VALID_SKILL_TIERS:
                    raise PotterContextError("INVALID_SKILL_TIER", f"Invalid tier '{t_norm}'")
                if t_norm not in tiers:
                    tiers.append(t_norm)

            fee = parse_decimal_fee(item.get("bench_fee_cny"), "bench_fee_cny")
            yield_rate = _parse_bounded_float(
                item.get("firing_yield_rate"), "firing_yield_rate", 0.0, 1.0
            )
            temp_stab = _parse_bounded_float(
                item.get("kiln_temp_stability"), "kiln_temp_stability", 0.0, 1.0
            )
            rating = _parse_bounded_float(
                item.get("studio_rating"), "studio_rating", 0.0, 5.0
            )
            unseal_start = _cached_utc(
                item.get("unseal_start_utc"), "unseal_start_utc"
            )
            unseal_end = _cached_utc(
                item.get("unseal_end_utc"), "unseal_end_utc"
            )
            if unseal_start >= unseal_end:
                raise PotterContextError(
                    "INVALID_UNSEAL_WINDOW",
                    "Half-open unseal window requires unseal_start_utc < unseal_end_utc",
                )

            benches_raw = item.get("available_benches")
            if isinstance(benches_raw, bool) or not isinstance(benches_raw, int):
                raise PotterContextError(
                    "INVALID_BENCH_COUNT", "available_benches must be an integer"
                )

            ood_override_raw = item.get("ood_signal_override")
            ood_override: float | None = None
            if ood_override_raw is not None:
                ood_override = float(ood_override_raw)
                if not math.isfinite(ood_override):
                    raise PotterContextError(
                        "INVALID_METRIC", "ood_signal_override must be finite"
                    )
        except PotterContextError as exc:
            rejected.append(
                RejectedCandidateRecord(
                    studio_id=studio_id,
                    studio_name=studio_name,
                    reason_code=exc.code,
                    detail=exc.message,
                )
            )
            continue

        if benches_raw <= 0:
            rejected.append(
                RejectedCandidateRecord(
                    studio_id=studio_id,
                    studio_name=studio_name,
                    reason_code="NO_AVAILABLE_BENCH",
                    detail="available_benches <= 0",
                )
            )
            continue

        if fee > session.max_bench_fee_cny:
            rejected.append(
                RejectedCandidateRecord(
                    studio_id=studio_id,
                    studio_name=studio_name,
                    reason_code="OVER_BUDGET",
                    detail=f"bench_fee_cny {fee} exceeds max_bench_fee_cny {session.max_bench_fee_cny}",
                )
            )
            continue

        accepted.append(
            StudioSessionCandidate(
                studio_id=studio_id,
                studio_name=studio_name,
                primary_craft=primary_craft,
                glaze_family=glaze_family,
                skill_tiers=tuple(tiers),
                bench_fee_cny=fee,
                firing_yield_rate=yield_rate,
                kiln_temp_stability=temp_stab,
                studio_rating=rating,
                unseal_start_utc=unseal_start,
                unseal_end_utc=unseal_end,
                available_benches=benches_raw,
                ood_signal_override=ood_override,
            )
        )

    return accepted, rejected
