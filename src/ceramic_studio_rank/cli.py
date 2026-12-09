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
)
from ceramic_studio_rank.craft_div_mixer import (
    CraftDivMixerService,
    CraftDiversityError,
    DiversityPolicySpec,
)
from ceramic_studio_rank.firing_win_rerank import (
    FiringWindowError,
    FiringWindowPolicySpec,
    FiringWinRerankService,
)
from ceramic_studio_rank.glaze_welford import (
    GlazeWelfordService,
    WelfordNormalizationError,
)
from ceramic_studio_rank.potter_ctx_in import (
    PotterContextError,
    PotterContextService,
)
from ceramic_studio_rank.pottery_rank_log import (
    PotteryRankLogService,
    RankLogError,
)
from ceramic_studio_rank.studio_fine_score import (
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
    ) -> None:
        self.store = PotteryWalStore(db_path=db_path)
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

    def rank_session(
        self,
        session_payload: dict[str, Any],
        studios_payload: list[dict[str, Any]],
        reference_utc: datetime | None = None,
        persist_log: bool = True,
    ) -> dict[str, Any]:
        """Run end-to-end ceramic studio fine-ranking, diversity mixing, and urgency reranking."""
        snapshot = self.pol_vault.get_active_policy()
        fine_spec, div_spec, win_spec = self._build_stage_specs(snapshot)

        bundle = self.ctx_service.ingest(session_payload, studios_payload)
        welford = GlazeWelfordService(variance_eps=fine_spec.variance_eps)
        baseline = welford.fit_baseline(bundle.candidates)

        fine_res = self.fine_scorer.score_batch(
            session=bundle.session,
            candidates=bundle.candidates,
            policy=fine_spec,
            baseline=baseline,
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

        return {
            "status_code": rerank_res.status_code,
            "policy_version": snapshot.version,
            "config_hash": snapshot.config_hash,
            "slate_id": archive_entry.slate_id if archive_entry else None,
            "context": bundle.to_dict(),
            "welford_baseline": baseline.to_dict(),
            "fine_ranking": fine_res.to_dict(),
            "diversity_mixing": mixed_res.to_dict(),
            "final_rerank": rerank_res.to_dict(),
            "rejected_summary": rejected_summary,
        }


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
