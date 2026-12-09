"""CLI entrypoint and pipeline orchestrator for ceramic_studio_rank."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

from ceramic_studio_rank.core import (
    PotteryWalStore,
    StaleVersionError,
    StoragePersistenceError,
    canonical_config_hash,
)
from ceramic_studio_rank.craft_div_mixer import (
    CraftDivMixerService,
    CraftDiversityError,
    DiversityPolicySpec,
    MixedSlateResult,
)
from ceramic_studio_rank.firing_win_rerank import (
    FiringWindowError,
    FiringWindowPolicySpec,
    FiringWindowRerankResult,
    FiringWinRerankService,
)
from ceramic_studio_rank.glaze_welford import (
    CohortFeatureBaseline,
    GlazeWelfordService,
    WelfordNormalizationError,
)
from ceramic_studio_rank.potter_ctx_in import (
    ParsedContextBundle,
    PotterContextError,
    PotterContextService,
)
from ceramic_studio_rank.pottery_rank_log import (
    LEDGER_POSTED,
    LEDGER_REJECTED,
    LEDGER_WITHHOLD_STALE,
    PotteryRankLogService,
    RankLedgerError,
    RankLogError,
)
from ceramic_studio_rank.studio_fine_score import (
    BatchFineScoreResult,
    FineRankPolicySpec,
    FineScoreError,
    StudioFineScoreService,
)
from ceramic_studio_rank.studio_pol_vault import (
    PolicyVaultError,
    StudioPolicySnapshot,
    StudioPolVaultService,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_CFG = PROJECT_ROOT / "configs" / "kiln_rank_policy.json"
DEFAULT_QUOTA_CFG = PROJECT_ROOT / "configs" / "craft_quota_rules.json"
DEFAULT_STUDIOS_SAMPLE = PROJECT_ROOT / "sample_data" / "woodkiln_studios.json"
DEFAULT_SESSIONS_SAMPLE = PROJECT_ROOT / "sample_data" / "visitor_sessions.json"
DEFAULT_DEGRADED_SAMPLE = PROJECT_ROOT / "sample_data" / "kiln_firing_anomalies.json"


class CeramicStudioRankEngine:
    """Orchestrates all seven ranking, diversity, firing-window, policy, and archive services."""

    def __init__(
        self,
        db_path: str | Path,
        policy_config_path: str | Path | None = None,
        quota_config_path: str | Path | None = None,
        enable_stage_cache: bool = False,
    ) -> None:
        self.store = PotteryWalStore(db_path=db_path)
        # Stage caches are opt-in: the default orchestration path recomputes every request
        # against its pinned policy epoch so stale/cross-epoch cache entries can never leak.
        self.enable_stage_cache = enable_stage_cache
        self.ctx_service = PotterContextService()
        self.pol_vault = StudioPolVaultService(self.store)
        self.pol_vault.bootstrap_from_configs(
            policy_config_path=policy_config_path or DEFAULT_POLICY_CFG,
            quota_config_path=quota_config_path or DEFAULT_QUOTA_CFG,
        )
        self.fine_scorer = StudioFineScoreService(
            epoch_bus=self.store.epoch_bus,
            namespace=self.store.namespace,
        )
        self.div_mixer = CraftDivMixerService()
        self.win_reranker = FiringWinRerankService(
            epoch_bus=self.store.epoch_bus,
            namespace=self.store.namespace,
        )
        self.rank_log = PotteryRankLogService(self.store)

    def _build_stage_specs(
        self, snapshot: StudioPolicySnapshot
    ) -> tuple[FineRankPolicySpec, DiversityPolicySpec, FiringWindowPolicySpec]:
        fine_spec = FineRankPolicySpec(
            config_hash=snapshot.config_hash,
            policy_version=snapshot.version,
            yield_weight=float(snapshot.weights["yield_rate"]),
            temp_stability_weight=float(snapshot.weights["temp_stability"]),
            rating_weight=float(snapshot.weights["studio_rating"]),
            craft_match_bonus=float(snapshot.weights["craft_match_bonus"]),
            skill_alignment_bonus=float(snapshot.weights["skill_alignment_bonus"]),
            temperature=float(snapshot.calibration["temperature"]),
            ood_energy_threshold=float(snapshot.calibration["ood_energy_threshold"]),
            max_abs_feature_z=float(snapshot.calibration["max_abs_feature_z"]),
            variance_eps=float(snapshot.calibration["variance_eps"]),
        )
        div_spec = DiversityPolicySpec(
            sliding_window_size=int(snapshot.diversity["sliding_window_size"]),
            same_craft_penalty=float(snapshot.diversity["same_craft_penalty"]),
            same_glaze_penalty=float(snapshot.diversity["same_glaze_penalty"]),
            enforce_hard_no_adjacent_same_craft=bool(
                snapshot.diversity["enforce_hard_no_adjacent_same_craft"]
            ),
            craft_shares={k: Decimal(str(v)) for k, v in snapshot.craft_shares.items()},
        )
        win_spec = FiringWindowPolicySpec(
            config_hash=snapshot.config_hash,
            policy_version=snapshot.version,
            urgency_half_life_hours=float(snapshot.firing_window["urgency_half_life_hours"]),
            imminent_boost_weight=float(snapshot.firing_window["imminent_boost_weight"]),
            preheat_horizon_hours=float(snapshot.firing_window["preheat_horizon_hours"]),
        )
        return fine_spec, div_spec, win_spec

    def _run_pipeline(
        self,
        session_payload: dict[str, Any],
        studios_payload: list[dict[str, Any]],
        reference_utc: datetime | None,
        chunk_size: int | None = None,
        pinned_snapshot: StudioPolicySnapshot | None = None,
        use_stage_cache: bool | None = None,
    ) -> tuple[
        StudioPolicySnapshot,
        ParsedContextBundle,
        CohortFeatureBaseline,
        BatchFineScoreResult,
        MixedSlateResult,
        FiringWindowRerankResult,
        dict[str, int],
    ]:
        """Execute the deterministic ranking pipeline under a pinned policy snapshot.

        When ``pinned_snapshot`` is supplied every stage uses that exact epoch even if the
        active policy is switched or rolled back mid-flight, so the post-commit fence can
        meaningfully compare the scoring epoch against the now-active one.

        ``use_stage_cache`` defaults to ``False``: the orchestrator recomputes each request
        against its pinned epoch so a shared service cache can never return a result cached
        under a different policy/input combination. The standalone stage services still
        cache when called directly.
        """
        snapshot = pinned_snapshot or self.pol_vault.get_active_policy()
        fine_spec, div_spec, win_spec = self._build_stage_specs(snapshot)
        stage_cache = self.enable_stage_cache if use_stage_cache is None else use_stage_cache

        bundle = self.ctx_service.ingest(session_payload, studios_payload)
        welford = GlazeWelfordService(variance_eps=fine_spec.variance_eps)
        baseline = welford.fit_baseline(bundle.candidates)

        if chunk_size is not None and chunk_size > 0:
            fine_res = self.fine_scorer.score_in_chunks(
                session=bundle.session,
                candidates=bundle.candidates,
                policy=fine_spec,
                chunk_size=chunk_size,
                baseline=baseline,
                use_cache=stage_cache,
            )
        else:
            fine_res = self.fine_scorer.score_batch(
                session=bundle.session,
                candidates=bundle.candidates,
                policy=fine_spec,
                baseline=baseline,
                use_cache=stage_cache,
            )
        mixed_res = self.div_mixer.mix_slate(
            scored_candidates=fine_res.scored,
            target_slots=bundle.session.target_slots,
            policy=div_spec,
        )
        rerank_res = self.win_reranker.rerank(
            mixed_slots=mixed_res.slots,
            session=bundle.session,
            policy=win_spec,
            reference_utc=reference_utc,
            use_cache=stage_cache,
        )

        # In the lazy chunked path the per-candidate diagnostic Decimal probs were deferred;
        # backfill them only for studios that actually reach the final reranked slate.
        if chunk_size is not None and chunk_size > 0 and len(bundle.candidates) > 256:
            surfaced_ids = {slot.studio_id for slot in rerank_res.final_slots}
            surfaced = [s for s in fine_res.scored if s.candidate.studio_id in surfaced_ids]
            backfilled = self.fine_scorer.backfill_aspect_detail(
                surfaced, bundle.session, fine_spec, baseline
            )
            backfill_map = {s.candidate.studio_id: s for s in backfilled}
            fine_res = BatchFineScoreResult(
                config_hash=fine_res.config_hash,
                policy_version=fine_res.policy_version,
                scored=tuple(
                    backfill_map.get(s.candidate.studio_id, s) for s in fine_res.scored
                ),
                ood_rejected=fine_res.ood_rejected,
                batch_prob_sum=fine_res.batch_prob_sum,
                cache_hit=fine_res.cache_hit,
            )

        rejected_summary: dict[str, int] = {}
        for item in bundle.rejected:
            rejected_summary[item.reason_code] = rejected_summary.get(item.reason_code, 0) + 1
        for ood_item in fine_res.ood_rejected:
            rejected_summary[ood_item.reason_code] = (
                rejected_summary.get(ood_item.reason_code, 0) + 1
            )
        for win_item in rerank_res.filtered_out:
            rejected_summary[win_item.reason_code] = (
                rejected_summary.get(win_item.reason_code, 0) + 1
            )
        return snapshot, bundle, baseline, fine_res, mixed_res, rerank_res, rejected_summary

    @staticmethod
    def _imminent_window_present(rerank_res: FiringWindowRerankResult) -> bool:
        """Whether the slate still contains an imminent unseal window racing to close."""
        return any(slot.window_status == "IMMINENT_UNSEAL" for slot in rerank_res.final_slots)

    @staticmethod
    def _request_fingerprint(
        session_payload: dict[str, Any],
        studios_payload: list[dict[str, Any]],
        reference_utc: datetime | None,
        chunk_size: int | None,
    ) -> str:
        """Stable hash of the full ranking request so retries can be verified byte-for-byte."""
        material = {
            "session": session_payload,
            "studios": studios_payload,
            "reference_utc": reference_utc.isoformat() if reference_utc is not None else None,
            "chunk_size": chunk_size,
        }
        return canonical_config_hash(material)

    def _assemble_result(
        self,
        snapshot: StudioPolicySnapshot,
        bundle: ParsedContextBundle,
        baseline: CohortFeatureBaseline,
        fine_res: BatchFineScoreResult,
        mixed_res: MixedSlateResult,
        rerank_res: FiringWindowRerankResult,
        rejected_summary: dict[str, int],
        slate_id: str | None,
        idempotency_key: str | None,
        ledger_status: str | None,
        replay: bool,
    ) -> dict[str, Any]:
        return {
            "status_code": rerank_res.status_code,
            "policy_version": snapshot.version,
            "config_hash": snapshot.config_hash,
            "slate_id": slate_id,
            "idempotency_key": idempotency_key,
            "ledger_status": ledger_status,
            "replayed": replay,
            "context": bundle.to_dict(),
            "welford_baseline": baseline.to_dict(),
            "fine_ranking": fine_res.to_dict(),
            "diversity_mixing": mixed_res.to_dict(),
            "final_rerank": rerank_res.to_dict(),
            "rejected_summary": rejected_summary,
        }

    def rank_session_idempotent(
        self,
        session_payload: dict[str, Any],
        studios_payload: list[dict[str, Any]],
        idempotency_key: str,
        reference_utc: datetime | None = None,
        chunk_size: int | None = None,
    ) -> dict[str, Any]:
        """Rank with a two-phase ledger, policy fence, imminent-window override, and replay.

        - A retried key that already POSTED replays the stored slate: no duplicate ranking.
        - A result computed under a policy withdrawn before commit is withheld, unless the
          slate contains an imminent kiln unseal window, which may still post before close.
        - Empty/closed pool outcomes are recorded as REJECTED rather than emitted as slates.
        """
        ledger = self.rank_log.ledger
        fingerprint = self._request_fingerprint(
            session_payload, studios_payload, reference_utc, chunk_size
        )

        existing = ledger.get_attempt(idempotency_key)
        if existing is not None and existing.request_fingerprint != fingerprint:
            raise RankLedgerError(
                "IDEMPOTENCY_KEY_CONFLICT",
                "Idempotency key reused with a different ranking request payload",
            )

        # 1) Replay fast paths for already-terminal attempts.
        if existing is not None:
            if existing.status == LEDGER_POSTED and existing.result_json is not None:
                return {
                    **json.loads(existing.result_json),
                    "replayed": True,
                    "ledger_status": LEDGER_POSTED,
                }
            if (
                existing.status == LEDGER_WITHHOLD_STALE
                and not existing.is_imminent
            ):
                return {
                    "status_code": "WITHHOLD_STALE_POLICY",
                    "policy_version": existing.active_policy_version,
                    "config_hash": existing.active_config_hash,
                    "slate_id": None,
                    "idempotency_key": idempotency_key,
                    "ledger_status": existing.status,
                    "replayed": True,
                    "detail_code": existing.detail_code,
                }
            if (
                existing.status == LEDGER_REJECTED
                and existing.result_json is not None
            ):
                return {**json.loads(existing.result_json), "replayed": True}

        # 2) Pin the policy epoch this attempt is computed against. A retried PENDING (or
        #    an imminent-flagged withheld attempt) reuses its originally pinned epoch
        #    rather than the current active one, so the fence compares like-for-like.
        if existing is not None and existing.status in {"PENDING", LEDGER_WITHHOLD_STALE}:
            pinned = self._load_policy_snapshot(existing.attempt_policy_version)
        else:
            pinned = self.pol_vault.get_active_policy()
            ledger.begin_attempt(
                idempotency_key=idempotency_key,
                session_id=str(session_payload.get("session_id") or ""),
                visitor_id=str(session_payload.get("visitor_id") or ""),
                request_fingerprint=fingerprint,
                attempt_policy_version=pinned.version,
                attempt_config_hash=pinned.config_hash,
                active_policy_version=pinned.version,
                active_config_hash=pinned.config_hash,
                is_imminent=False,
            )

        # 3) Compute deterministically under the pinned policy snapshot.
        snapshot, bundle, baseline, fine_res, mixed_res, rerank_res, rejected_summary = (
            self._run_pipeline(
                session_payload,
                studios_payload,
                reference_utc,
                chunk_size,
                pinned_snapshot=pinned,
            )
        )
        is_imminent = self._imminent_window_present(rerank_res)

        # 4) Empty/closed pools are valid non-slates: persist the decision and return.
        if rerank_res.status_code in {"EMPTY_CANDIDATE_POOL", "ALL_WINDOWS_CLOSED"}:
            result = self._assemble_result(
                snapshot, bundle, baseline, fine_res, mixed_res, rerank_res,
                rejected_summary, None, idempotency_key, LEDGER_REJECTED, replay=False,
            )
            ledger.reject_attempt(idempotency_key, rerank_res.status_code)
            return result

        # 5) Policy fence: the active epoch must still equal the scoring epoch.
        active_now = self.pol_vault.get_active_policy()
        fence_ok = active_now.config_hash == snapshot.config_hash
        if not fence_ok and not is_imminent:
            ledger.withhold_for_stale_policy(idempotency_key, "STALE_POLICY_VERSION")
            return {
                "status_code": "WITHHOLD_STALE_POLICY",
                "policy_version": active_now.version,
                "config_hash": active_now.config_hash,
                "slate_id": None,
                "idempotency_key": idempotency_key,
                "ledger_status": LEDGER_WITHHOLD_STALE,
                "replayed": False,
                "detail_code": "STALE_POLICY_VERSION",
            }
        if not fence_ok and is_imminent:
            # Imminent kiln window beats the rollback fence so the booking can still
            # be issued before the window closes; the override is recorded in metadata.
            ledger.revive_for_imminent_retry(idempotency_key)

        # 6) Post exactly once. The unique idempotency index guards concurrent retries.
        archive_entry = self.rank_log.record_slate(
            session_id=bundle.session.session_id,
            visitor_id=bundle.session.visitor_id,
            policy=snapshot,
            rerank_result=rerank_res,
            rejected_summary=rejected_summary,
            extra_metadata={
                "baseline": baseline.to_dict(),
                "quota_report": mixed_res.quota_report.to_dict(),
                "fence_overridden_imminent": (not fence_ok),
                "pinned_policy_version": pinned.version,
            },
            idempotency_key=idempotency_key,
        )
        result = self._assemble_result(
            snapshot, bundle, baseline, fine_res, mixed_res, rerank_res,
            rejected_summary, archive_entry.slate_id, idempotency_key,
            LEDGER_POSTED, replay=False,
        )
        # Persist only the compact replay envelope, not the full ten-thousand-row scoring
        # detail: a retry must return the same final slate without recomputing, and the
        # complete decision remains available via the config-hash-bound slate archive.
        replay_envelope = {
            "status_code": result["status_code"],
            "policy_version": result["policy_version"],
            "config_hash": result["config_hash"],
            "slate_id": archive_entry.slate_id,
            "idempotency_key": idempotency_key,
            "rejected_summary": rejected_summary,
            "final_rerank": rerank_res.to_dict(),
        }
        ledger.post_attempt(idempotency_key, archive_entry.slate_id, replay_envelope)
        return result

    def _load_policy_snapshot(self, version: int) -> StudioPolicySnapshot:
        """Load a specific historical policy snapshot by version for pinned retries."""
        for snap in self.pol_vault.list_policy_versions():
            if snap.version == version:
                return snap
        raise RankLedgerError(
            "PINNED_POLICY_NOT_FOUND",
            f"Pinned policy version {version} no longer exists in the vault",
        )

    def rank_session(
        self,
        session_payload: dict[str, Any],
        studios_payload: list[dict[str, Any]],
        reference_utc: datetime | None = None,
        persist_log: bool = True,
        idempotency_key: str | None = None,
        chunk_size: int | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end ceramic studio fine-ranking, diversity mixing, and urgency reranking.

        With an ``idempotency_key`` the full two-phase ledger path is used; otherwise the
        original direct (best-effort) behavior is preserved for backward compatibility.
        """
        if idempotency_key is not None:
            return self.rank_session_idempotent(
                session_payload=session_payload,
                studios_payload=studios_payload,
                idempotency_key=idempotency_key,
                reference_utc=reference_utc,
                chunk_size=chunk_size,
            )

        snapshot, bundle, baseline, fine_res, mixed_res, rerank_res, rejected_summary = (
            self._run_pipeline(session_payload, studios_payload, reference_utc, chunk_size)
        )

        archive_entry = None
        if persist_log:
            archive_entry = self.rank_log.record_slate(
                session_id=bundle.session.session_id,
                visitor_id=bundle.session.visitor_id,
                policy=snapshot,
                rerank_result=rerank_res,
                rejected_summary=rejected_summary,
                extra_metadata={
                    "baseline": baseline.to_dict(),
                    "quota_report": mixed_res.quota_report.to_dict(),
                },
            )

        return self._assemble_result(
            snapshot, bundle, baseline, fine_res, mixed_res, rerank_res,
            rejected_summary,
            archive_entry.slate_id if archive_entry else None,
            None, None, replay=False,
        )


def _resolve_db_path(cli_db: str | None) -> Path:
    if cli_db:
        return Path(cli_db)
    env_db = os.environ.get("CSR_DB_PATH")
    if env_db:
        return Path(env_db)
    return PROJECT_ROOT / "data" / "ceramic_studio_rank.sqlite3"


def _parse_reference_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ceramic-studio-rank",
        description="Ceramic wood-fired studio ranking, glaze diversity mixing, and kiln unsealing reranker",
    )
    parser.add_argument("--db-path", default=None, help="Path to SQLite WAL database")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run normal sample studio ranking demo")
    p_demo.add_argument("--session-index", type=int, default=0)

    sub.add_parser("degraded", help="Run degraded/anomalous kiln studio ranking scenario")

    p_rank = sub.add_parser("rank", help="Rank studios from custom JSON files or inline payload")
    p_rank.add_argument("--input-json", required=True, help="JSON file with session and studios")
    p_rank.add_argument("--reference-utc", default=None, help="Optional reference UTC ISO timestamp")
    p_rank.add_argument(
        "--idempotency-key",
        default=None,
        help="Idempotency key enabling the two-phase ledger and retry-safe posting",
    )
    p_rank.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Score in bounded chunks while keeping whole-batch identical scores/ranks",
    )

    p_pub = sub.add_parser("publish", help="Publish updated ranking policy JSON with optimistic lock")
    p_pub.add_argument("--policy-json", required=True, help="Path to policy JSON payload")
    p_pub.add_argument("--expected-version", type=int, required=True)
    p_pub.add_argument("--operator", default="cli-operator")
    p_pub.add_argument("--note", default="cli policy publish")

    p_rb = sub.add_parser("rollback", help="Roll back active policy to target version")
    p_rb.add_argument("--target-version", type=int, required=True)
    p_rb.add_argument("--expected-version", type=int, required=True)
    p_rb.add_argument("--operator", default="cli-operator")
    p_rb.add_argument("--note", default="cli policy rollback")

    p_logs = sub.add_parser("logs", help="Query or export config-hash-bound ranking audit slates")
    p_logs.add_argument("--config-hash", default=None)
    p_logs.add_argument("--session-id", default=None)
    p_logs.add_argument("--limit", type=int, default=20)
    p_logs.add_argument("--export-json", default=None, help="Optional atomic JSON export path")

    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    db_path = _resolve_db_path(args.db_path)

    try:
        engine = CeramicStudioRankEngine(db_path=db_path)

        if args.command == "demo":
            sessions = json.loads(DEFAULT_SESSIONS_SAMPLE.read_text(encoding="utf-8"))
            studios = json.loads(DEFAULT_STUDIOS_SAMPLE.read_text(encoding="utf-8"))
            session_obj = sessions[args.session_index]
            out = engine.rank_session(session_obj, studios)
            return 0, out

        if args.command == "degraded":
            degraded_doc = json.loads(DEFAULT_DEGRADED_SAMPLE.read_text(encoding="utf-8"))
            out = engine.rank_session(
                degraded_doc["session"],
                degraded_doc["studios"],
                reference_utc=_parse_reference_utc(degraded_doc["session"]["session_start_utc"]),
            )
            return 0, out

        if args.command == "rank":
            doc = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            out = engine.rank_session(
                doc["session"],
                doc["studios"],
                reference_utc=_parse_reference_utc(args.reference_utc),
                idempotency_key=args.idempotency_key,
                chunk_size=args.chunk_size,
            )
            return 0, out

        if args.command == "publish":
            payload = json.loads(Path(args.policy_json).read_text(encoding="utf-8"))
            outcome = engine.pol_vault.publish_policy(
                policy_payload=payload,
                expected_version=args.expected_version,
                operator=args.operator,
                note=args.note,
            )
            return 0, outcome.to_dict()

        if args.command == "rollback":
            outcome = engine.pol_vault.rollback_policy(
                target_version=args.target_version,
                expected_version=args.expected_version,
                operator=args.operator,
                note=args.note,
            )
            return 0, outcome.to_dict()

        if args.command == "logs":
            entries, cache_hit = engine.rank_log.list_slates(
                config_hash=args.config_hash,
                session_id=args.session_id,
                limit=args.limit,
            )
            result: dict[str, Any] = {
                "cache_hit": cache_hit,
                "count": len(entries),
                "records": [e.to_dict() for e in entries],
            }
            if args.export_json:
                summary = engine.rank_log.export_audit_json(
                    export_path=args.export_json,
                    config_hash=args.config_hash,
                    limit=args.limit,
                )
                result["export"] = summary.to_dict()
            return 0, result

        return 1, {"error_code": "UNKNOWN_COMMAND", "message": f"Unsupported command {args.command}"}

    except (
        PotterContextError,
        WelfordNormalizationError,
        FineScoreError,
        CraftDiversityError,
        FiringWindowError,
        PolicyVaultError,
        RankLogError,
        RankLedgerError,
        StaleVersionError,
        StoragePersistenceError,
        json.JSONDecodeError,
        OSError,
        KeyError,
        IndexError,
    ) as exc:
        code = getattr(exc, "code", type(exc).__name__.upper())
        return 1, {"error_code": code, "message": str(exc)}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
