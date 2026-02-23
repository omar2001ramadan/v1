from __future__ import annotations

import json
import random
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import (
    DEFAULT_AUX_METRICS,
    PRIMARY_OBJECTIVES,
    PRIMARY_OBJECTIVE_QUANTILE,
    PreparedSplit,
    TrainingConfig,
    parse_horizon_hours,
    parse_quantiles,
)
from .data import (
    _build_user_index,
    _collect_feature_names,
    _prepare_split,
    _split_by_time,
    _subset_split,
    build_examples_from_harvest,
)
from .losses import compute_loss
from .metrics import _strip_prediction_arrays, compute_local_virality_metrics, evaluate_split
from .model import OmniTrajectoryModel, TrajectoryDataset, collate_batch

def _choose_device(requested: str) -> torch.device:
    token = requested.lower().strip()
    if token == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(token)


def _segment_weights(horizons: list[float]) -> np.ndarray:
    starts = [0.0] + horizons[:-1]
    deltas = np.asarray([max(1e-6, end - start) for start, end in zip(starts, horizons)], dtype=np.float32)
    return deltas / deltas.sum()


def _anchor_mask(horizons: list[float], anchor_spec: str) -> np.ndarray:
    targets = parse_horizon_hours(anchor_spec)
    mask = np.zeros((len(horizons),), dtype=np.float32)
    for target in targets:
        idx = min(range(len(horizons)), key=lambda i: abs(horizons[i] - target))
        mask[idx] = 1.0
    return mask


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_trainable_stage_a(model: OmniTrajectoryModel, config: TrainingConfig) -> None:
    for param in model.parameters():
        param.requires_grad = True

    if not config.stage_a_freeze_content_encoders:
        return

    for module in [model.text_encoder, model.image_encoder, model.video_encoder, model.url_encoder]:
        for param in module.parameters():
            param.requires_grad = False


def _model_trainable_stage_b(model: OmniTrajectoryModel, config: TrainingConfig) -> None:
    # Fine-tune head + user embeddings, optionally content adapters.
    for param in model.parameters():
        param.requires_grad = False

    train_modules: list[nn.Module] = [
        model.fusion_projection,
        model.fusion_norm,
        model.primary_residual_head,
        model.engagement_head,
        model.efficiency_head,
        model.user_embedding,
        model.user_baseline,
    ]
    if model.primary_sigma_head is not None:
        train_modules.append(model.primary_sigma_head)
    if model.primary_quantile_head is not None:
        train_modules.append(model.primary_quantile_head)

    if config.stage_b_enable_content_adapters:
        train_modules.extend([model.content_fuser, model.tab_encoder, model.graph_encoder, model.growth_summary_encoder])
    if model.segment_embedding is not None:
        train_modules.append(model.segment_embedding)

    for module in train_modules:
        for param in module.parameters():
            param.requires_grad = True


def _collect_stage_b_indices(split_train: PreparedSplit, config: TrainingConfig) -> list[int]:
    if not split_train.created_at:
        return []
    latest = max(split_train.created_at)
    cutoff = latest - timedelta(days=max(1, config.stage_b_recent_days))

    recent = [i for i, ts in enumerate(split_train.created_at) if ts >= cutoff]
    older = [i for i, ts in enumerate(split_train.created_at) if ts < cutoff]

    replay_count = int(len(recent) * max(0.0, config.stage_b_replay_fraction))
    replay_count = min(replay_count, len(older))
    if replay_count > 0:
        replay = random.sample(older, replay_count)
    else:
        replay = []

    return sorted(set(recent + replay))


def _train_stage(
    model: OmniTrajectoryModel,
    train_split: PreparedSplit,
    val_split: PreparedSplit,
    config: TrainingConfig,
    quantiles: list[float],
    segment_weights: np.ndarray,
    anchor_mask: np.ndarray,
    stage_name: str,
    epochs: int,
    learning_rate: float,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    loader = DataLoader(
        TrajectoryDataset(train_split),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_batch,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError(f"No trainable parameters in stage {stage_name}.")

    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=config.weight_decay)

    segment_weights_t = torch.tensor(segment_weights, dtype=torch.float32, device=device)
    anchor_mask_t = torch.tensor(anchor_mask, dtype=torch.float32, device=device)

    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    patience = 0

    stage_history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for batch in loader:
            batch = _move_batch_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            loss, loss_parts = compute_loss(
                output=out,
                batch=batch,
                config=config,
                segment_weights=segment_weights_t,
                anchor_mask=anchor_mask_t,
                quantiles=quantiles,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            train_loss_sum += float(loss.detach().cpu())
            train_batches += 1

        train_loss = train_loss_sum / max(1, train_batches)
        val_metrics = evaluate_split(
            model=model,
            split=val_split,
            config=config,
            segment_weights=segment_weights,
            anchor_mask=anchor_mask,
            quantiles=quantiles,
            horizons=parse_horizon_hours(config.horizons),
            device=device,
        )

        row = {
            "stage": stage_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_loss_parts": loss_parts,
            "val_loss": val_metrics["loss"],
            "val_wrmse_increment": val_metrics["wrmse_increment"],
            "val_wrmse_cumulative": val_metrics["wrmse_cumulative"],
        }
        stage_history.append(row)

        score = float(val_metrics["wrmse_cumulative"])
        if score < best_val:
            best_val = score
            patience = 0
            best_state = {
                "stage": stage_name,
                "epoch": epoch,
                "score": score,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "val_metrics": val_metrics,
            }
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break

    if best_state is None:
        raise RuntimeError(f"Stage {stage_name} did not produce a checkpoint.")
    return best_state, stage_history


def train_increment_model(config: TrainingConfig) -> dict[str, Any]:
    if config.primary_objective not in PRIMARY_OBJECTIVES:
        raise ValueError(
            f"Unsupported primary objective: {config.primary_objective}. "
            f"Allowed: {sorted(PRIMARY_OBJECTIVES)}"
        )

    quantiles = parse_quantiles(config.quantiles)
    if config.primary_objective != PRIMARY_OBJECTIVE_QUANTILE:
        quantiles = [0.5]

    _seed_everything(config.seed)

    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    horizons = parse_horizon_hours(config.horizons)
    examples = build_examples_from_harvest(config)
    if len(examples) < config.min_examples:
        raise RuntimeError(
            f"Not enough trainable examples. found={len(examples)} min_required={config.min_examples}. "
            "Check snapshot coverage, horizon config, and collection history depth."
        )

    train_idx, val_idx, test_idx = _split_by_time(examples, train_frac=config.train_frac, val_frac=config.val_frac)
    if not train_idx or not val_idx or not test_idx:
        raise RuntimeError(
            f"Chronological split invalid: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}"
        )

    postctx_names = _collect_feature_names(examples, "postctx_features")
    author_names = _collect_feature_names(examples, "author_features")
    history_names = _collect_feature_names(examples, "history_features")
    growth_summary_names = _collect_feature_names(examples, "growth_summary_features")

    user_to_idx = _build_user_index(examples, train_idx)

    split_train = _prepare_split(
        name="train",
        examples=examples,
        indices=train_idx,
        postctx_names=postctx_names,
        author_names=author_names,
        history_names=history_names,
        growth_summary_names=growth_summary_names,
        user_to_idx=user_to_idx,
        max_growth_steps=config.max_growth_steps,
        aux_metric_count=len(DEFAULT_AUX_METRICS),
    )
    split_val = _prepare_split(
        name="val",
        examples=examples,
        indices=val_idx,
        postctx_names=postctx_names,
        author_names=author_names,
        history_names=history_names,
        growth_summary_names=growth_summary_names,
        user_to_idx=user_to_idx,
        max_growth_steps=config.max_growth_steps,
        aux_metric_count=len(DEFAULT_AUX_METRICS),
    )
    split_test = _prepare_split(
        name="test",
        examples=examples,
        indices=test_idx,
        postctx_names=postctx_names,
        author_names=author_names,
        history_names=history_names,
        growth_summary_names=growth_summary_names,
        user_to_idx=user_to_idx,
        max_growth_steps=config.max_growth_steps,
        aux_metric_count=len(DEFAULT_AUX_METRICS),
    )

    device = _choose_device(config.device)

    model = OmniTrajectoryModel(
        config=config,
        horizon_count=len(horizons),
        quantiles=quantiles,
        aux_target_count=len(DEFAULT_AUX_METRICS),
        user_count=len(user_to_idx),
        text_embedding_dim=split_train.text_embedding.shape[1],
        image_embedding_dim=split_train.image_embedding.shape[1],
        video_embedding_dim=split_train.video_embedding.shape[1],
        url_embedding_dim=split_train.url_embedding.shape[1],
        postctx_dim=split_train.postctx.shape[1],
        author_dim=split_train.author.shape[1],
        history_dim=split_train.history.shape[1],
        graph_node_feature_dim=split_train.graph_nodes.shape[2],
        growth_summary_dim=split_train.growth_summary.shape[1],
        growth_seq_dim=split_train.growth_seq.shape[2],
    ).to(device)

    segment_weights = _segment_weights(horizons)
    anchor_mask = _anchor_mask(horizons, config.cumulative_anchor_horizons)

    all_history: list[dict[str, Any]] = []
    global_best: dict[str, Any] | None = None

    # Stage A: all-time pretrain
    _model_trainable_stage_a(model, config)
    stage_a_best, stage_a_history = _train_stage(
        model=model,
        train_split=split_train,
        val_split=split_val,
        config=config,
        quantiles=quantiles,
        segment_weights=segment_weights,
        anchor_mask=anchor_mask,
        stage_name="stage_a",
        epochs=config.stage_a_epochs,
        learning_rate=config.learning_rate,
        device=device,
    )
    all_history.extend(stage_a_history)

    model.load_state_dict(stage_a_best["model_state_dict"])
    global_best = stage_a_best

    # Stage B: recent fine-tune with replay
    if config.stage_b_enabled and config.stage_b_epochs > 0:
        stage_b_indices = _collect_stage_b_indices(split_train, config)
        if stage_b_indices:
            split_stage_b = _subset_split(split_train, name="stage_b_train", indices=stage_b_indices)
            _model_trainable_stage_b(model, config)
            stage_b_best, stage_b_history = _train_stage(
                model=model,
                train_split=split_stage_b,
                val_split=split_val,
                config=config,
                quantiles=quantiles,
                segment_weights=segment_weights,
                anchor_mask=anchor_mask,
                stage_name="stage_b",
                epochs=config.stage_b_epochs,
                learning_rate=config.learning_rate * config.stage_b_lr_factor,
                device=device,
            )
            all_history.extend(stage_b_history)

            model.load_state_dict(stage_b_best["model_state_dict"])
            if float(stage_b_best["score"]) < float(global_best["score"]):
                global_best = stage_b_best

    if global_best is None:
        raise RuntimeError("Training did not produce a best checkpoint.")

    model.load_state_dict(global_best["model_state_dict"])

    metrics_train = evaluate_split(
        model=model,
        split=split_train,
        config=config,
        segment_weights=segment_weights,
        anchor_mask=anchor_mask,
        quantiles=quantiles,
        horizons=horizons,
        device=device,
    )
    metrics_val = evaluate_split(
        model=model,
        split=split_val,
        config=config,
        segment_weights=segment_weights,
        anchor_mask=anchor_mask,
        quantiles=quantiles,
        horizons=horizons,
        device=device,
    )
    metrics_test = evaluate_split(
        model=model,
        split=split_test,
        config=config,
        segment_weights=segment_weights,
        anchor_mask=anchor_mask,
        quantiles=quantiles,
        horizons=horizons,
        device=device,
    )

    virality = compute_local_virality_metrics(
        train_split=split_train,
        train_pred_d=metrics_train["pred_d"],
        eval_split=split_test,
        eval_pred_d=metrics_test["pred_d"],
        eval_pred_sigma=metrics_test["pred_sigma"],
        eval_pred_quantiles=metrics_test["pred_quantiles"],
        quantiles=quantiles,
        horizons=horizons,
        config=config,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": asdict(config),
        "horizons_hours": horizons,
        "quantiles": quantiles,
        "user_to_idx": user_to_idx,
        "feature_names": {
            "postctx": postctx_names,
            "author": author_names,
            "history": history_names,
            "growth_summary": growth_summary_names,
        },
        "graph_node_feature_dim": int(split_train.graph_nodes.shape[2]),
    }

    checkpoint_path = output_dir / "trajectory_model.pt"
    torch.save(checkpoint, checkpoint_path)

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "examples_total": len(examples),
        "split_sizes": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "horizons_hours": horizons,
        "primary_objective": config.primary_objective,
        "best_stage": global_best["stage"],
        "best_epoch": global_best["epoch"],
        "best_val_wrmse_cumulative": global_best["score"],
        "history": all_history,
        "metrics": {
            "train": _strip_prediction_arrays(metrics_train),
            "val": _strip_prediction_arrays(metrics_val),
            "test": _strip_prediction_arrays(metrics_test),
            "local_virality_test": virality,
        },
    }

    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
