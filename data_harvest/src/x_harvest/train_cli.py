from __future__ import annotations

import argparse
import json
import sys

DEFAULT_HORIZON_SPEC = "10m,30m,1h,3h,6h,12h,24h,72h,168h"
DEFAULT_QUANTILES_SPEC = "0.1,0.5,0.9"
PRIMARY_OBJECTIVE_CHOICES = ["huber", "log_mse", "nll", "quantile"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train multimodal incremental trajectory forecaster from harvested X snapshots."
    )

    parser.add_argument("--data-dir", required=True, help="Directory with harvested JSON files.")
    parser.add_argument("--output-dir", required=True, help="Directory to write model checkpoint and summary.")

    parser.add_argument("--horizons", default=DEFAULT_HORIZON_SPEC, help="Comma list like 10m,30m,1h,3h,24h,7d")
    parser.add_argument("--target-metric", default="impression_count", help="Primary cumulative metric key.")
    parser.add_argument("--mode", choices=["prepost", "nowcast"], default="prepost")
    parser.add_argument("--live-offset-hours", type=float, default=None, help="Nowcast offset in hours.")
    parser.add_argument(
        "--max-horizon-lag-hours",
        type=float,
        default=None,
        help="Maximum allowed lag between requested horizon and selected snapshot.",
    )

    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--min-examples", type=int, default=200)
    parser.add_argument("--max-files", type=int, default=None)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--stage-a-epochs", type=int, default=25)
    parser.add_argument("--stage-b-epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--stage-b-lr-factor", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=6)

    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--text-dim", type=int, default=128)
    parser.add_argument("--vision-dim", type=int, default=64)
    parser.add_argument("--url-dim", type=int, default=32)
    parser.add_argument("--tab-dim", type=int, default=128)
    parser.add_argument("--graph-dim", type=int, default=64)
    parser.add_argument("--growth-dim", type=int, default=64)
    parser.add_argument("--fused-dim", type=int, default=256)
    parser.add_argument("--user-dim", type=int, default=48)
    parser.add_argument("--segment-dim", type=int, default=32)
    parser.add_argument("--no-segment-embedding", action="store_true")

    parser.add_argument("--text-backbone-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--vision-backbone-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--backbone-device", default="auto", help="auto|cpu|cuda|mps for semantic backbones.")
    parser.add_argument("--semantic-text-dim", type=int, default=384)
    parser.add_argument("--semantic-vision-dim", type=int, default=512)
    parser.add_argument("--semantic-url-dim", type=int, default=384)
    parser.add_argument(
        "--strict-backbone-requirements",
        dest="strict_backbone_requirements",
        action="store_true",
        default=True,
        help="Require open-weight backbones and fail if unavailable (default).",
    )
    parser.add_argument(
        "--allow-backbone-fallback",
        dest="strict_backbone_requirements",
        action="store_false",
        help="Allow deterministic fallback vectors when backbone deps/models are unavailable.",
    )
    parser.add_argument("--media-request-timeout", type=float, default=8.0)
    parser.add_argument("--max-growth-steps", type=int, default=16)
    parser.add_argument("--max-graph-nodes", type=int, default=256)
    parser.add_argument("--graph-message-passing-steps", type=int, default=2)

    parser.add_argument("--primary-objective", choices=PRIMARY_OBJECTIVE_CHOICES, default="huber")
    parser.add_argument("--quantiles", default=DEFAULT_QUANTILES_SPEC)
    parser.add_argument("--huber-delta", type=float, default=0.75)
    parser.add_argument("--aux-engagement-weight", type=float, default=0.15)
    parser.add_argument("--efficiency-weight", type=float, default=0.05)
    parser.add_argument("--cumulative-anchor-weight", type=float, default=0.10)
    parser.add_argument("--cumulative-anchor-horizons", default="24h,168h")

    parser.add_argument("--stage-a-unfreeze-content-encoders", action="store_true")
    parser.add_argument("--disable-stage-b", action="store_true")
    parser.add_argument("--stage-b-recent-days", type=int, default=90)
    parser.add_argument("--stage-b-replay-fraction", type=float, default=0.15)
    parser.add_argument("--stage-b-enable-content-adapters", action="store_true")

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda|mps")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--virality-horizon", default="24h")
    parser.add_argument("--virality-quantile", type=float, default=0.95)
    parser.add_argument("--virality-kappa", type=float, default=50.0)
    parser.add_argument("--virality-mc-samples", type=int, default=250)
    parser.add_argument("--virality-reference-window-days", type=int, default=90)
    parser.add_argument("--virality-significance-threshold", type=float, default=0.95)
    parser.add_argument("--calibration-bins", type=int, default=10)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "nowcast" and args.live_offset_hours is None:
        parser.error("--live-offset-hours is required when --mode nowcast is selected.")

    try:
        from .training_pipeline import TrainingConfig, train_increment_model
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": (
                        "Training dependencies are not available. "
                        "Install with: pip install -e .[train]. "
                        f"Details: {exc}"
                    ),
                }
            ),
            file=sys.stderr,
        )
        return 2

    config = TrainingConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        horizons=args.horizons,
        target_metric=args.target_metric,
        mode=args.mode,
        live_offset_hours=args.live_offset_hours,
        max_horizon_lag_hours=args.max_horizon_lag_hours,
        text_backbone_model=args.text_backbone_model,
        vision_backbone_model=args.vision_backbone_model,
        backbone_device=args.backbone_device,
        semantic_text_dim=args.semantic_text_dim,
        semantic_vision_dim=args.semantic_vision_dim,
        semantic_url_dim=args.semantic_url_dim,
        strict_backbone_requirements=args.strict_backbone_requirements,
        media_request_timeout=args.media_request_timeout,
        max_growth_steps=args.max_growth_steps,
        max_graph_nodes=args.max_graph_nodes,
        graph_message_passing_steps=args.graph_message_passing_steps,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        min_examples=args.min_examples,
        max_files=args.max_files,
        batch_size=args.batch_size,
        stage_a_epochs=args.stage_a_epochs,
        stage_b_epochs=args.stage_b_epochs,
        learning_rate=args.learning_rate,
        stage_b_lr_factor=args.stage_b_lr_factor,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        dropout=args.dropout,
        text_dim=args.text_dim,
        vision_dim=args.vision_dim,
        url_dim=args.url_dim,
        tab_dim=args.tab_dim,
        graph_dim=args.graph_dim,
        growth_dim=args.growth_dim,
        fused_dim=args.fused_dim,
        user_dim=args.user_dim,
        segment_dim=args.segment_dim,
        use_segment_embedding=not args.no_segment_embedding,
        primary_objective=args.primary_objective,
        quantiles=args.quantiles,
        huber_delta=args.huber_delta,
        aux_engagement_weight=args.aux_engagement_weight,
        efficiency_weight=args.efficiency_weight,
        cumulative_anchor_weight=args.cumulative_anchor_weight,
        cumulative_anchor_horizons=args.cumulative_anchor_horizons,
        stage_a_freeze_content_encoders=not args.stage_a_unfreeze_content_encoders,
        stage_b_enabled=not args.disable_stage_b,
        stage_b_recent_days=args.stage_b_recent_days,
        stage_b_replay_fraction=args.stage_b_replay_fraction,
        stage_b_enable_content_adapters=args.stage_b_enable_content_adapters,
        early_stopping_patience=args.early_stopping_patience,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
        virality_horizon=args.virality_horizon,
        virality_quantile=args.virality_quantile,
        virality_kappa=args.virality_kappa,
        virality_mc_samples=args.virality_mc_samples,
        virality_reference_window_days=args.virality_reference_window_days,
        virality_significance_threshold=args.virality_significance_threshold,
        calibration_bins=args.calibration_bins,
    )

    try:
        summary = train_increment_model(config)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps({"status": "ok", "summary": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
