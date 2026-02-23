from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import (
    PRIMARY_OBJECTIVE_NLL,
    PRIMARY_OBJECTIVE_QUANTILE,
    TrainingConfig,
    parse_horizon_hours,
)
from .losses import compute_loss
from .model import OmniTrajectoryModel, TrajectoryDataset, collate_batch


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}

def _spearman_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if y_true.size < 3:
        return None

    def _rank(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(arr.shape[0], dtype=np.float64)
        return ranks

    rx = _rank(y_true)
    ry = _rank(y_pred)

    rx_center = rx - rx.mean()
    ry_center = ry - ry.mean()
    denom = math.sqrt(float((rx_center**2).sum()) * float((ry_center**2).sum()))
    if denom <= 1e-12:
        return None
    return float((rx_center * ry_center).sum() / denom)


def _safe_quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def _auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return None

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sum_ranks_pos = ranks[y_true == 1].sum()
    return float((sum_ranks_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    positives = int((y_true == 1).sum())
    if positives == 0:
        return None

    order = np.argsort(-y_score)
    y_sorted = y_true[order]

    tp = 0
    fp = 0
    precision_prev = 1.0
    recall_prev = 0.0
    area = 0.0

    for label in y_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / max(1, tp + fp)
        recall = tp / positives
        area += (recall - recall_prev) * (precision + precision_prev) / 2.0
        precision_prev = precision
        recall_prev = recall

    return float(area)


def _calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, bins: int) -> dict[str, Any]:
    bins = max(2, bins)
    edges = np.linspace(0.0, 1.0, bins + 1)
    points: list[dict[str, float]] = []
    ece = 0.0
    n = y_true.shape[0]

    for i in range(bins):
        lo = edges[i]
        hi = edges[i + 1]
        if i == bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_prob = float(y_prob[mask].mean())
        avg_true = float(y_true[mask].mean())
        frac = count / max(1, n)
        ece += frac * abs(avg_prob - avg_true)
        points.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "avg_probability": avg_prob,
                "empirical_positive_rate": avg_true,
            }
        )

    return {"ece": float(ece), "bins": points}


def _sample_d_from_quantiles(pred_quant: np.ndarray, quantiles: list[float], sample_count: int, rng: np.random.Generator) -> np.ndarray:
    # pred_quant: [M, K]
    m, k = pred_quant.shape
    u = rng.uniform(0.0, 1.0, size=(sample_count, m))
    sampled = np.zeros((sample_count, m), dtype=np.float64)

    q_arr = np.asarray(quantiles, dtype=np.float64)
    for h in range(m):
        sampled[:, h] = np.interp(u[:, h], q_arr, pred_quant[h])
    return sampled


def compute_local_virality_metrics(
    train_split: PreparedSplit,
    train_pred_d: np.ndarray | None,
    eval_split: PreparedSplit,
    eval_pred_d: np.ndarray,
    eval_pred_sigma: np.ndarray | None,
    eval_pred_quantiles: np.ndarray | None,
    quantiles: list[float],
    horizons: list[float],
    config: TrainingConfig,
) -> dict[str, Any]:
    target_h = parse_horizon_hours(config.virality_horizon)[0]
    h_idx = min(range(len(horizons)), key=lambda i: abs(horizons[i] - target_h))
    train_mask = train_split.y_mask[:, h_idx] > 0
    if not np.any(train_mask):
        return {"available": False, "reason": "No labels for virality horizon in train split."}

    train_y = train_split.y_target[:, h_idx].astype(np.float64)
    train_ts = np.asarray([ts.timestamp() for ts in train_split.created_at], dtype=np.float64)
    train_users = np.asarray(train_split.user_id, dtype=object)
    train_comms = np.asarray(train_split.community_key, dtype=object)

    eval_ts = np.asarray([ts.timestamp() for ts in eval_split.created_at], dtype=np.float64)
    window_seconds = max(1, int(config.virality_reference_window_days)) * 86_400.0
    sample_count = max(16, int(config.virality_mc_samples))

    point_sigma: np.ndarray | None = None
    if train_pred_d is not None and train_pred_d.shape == train_split.d_target.shape:
        residual = train_split.d_target.astype(np.float64) - train_pred_d.astype(np.float64)
        sigma = np.zeros((len(horizons),), dtype=np.float64)
        for h in range(len(horizons)):
            mask_h = train_split.d_mask[:, h] > 0
            if np.any(mask_h):
                sigma[h] = float(np.std(residual[mask_h, h]))
        sigma = np.clip(sigma, 0.05, None)
        point_sigma = sigma

    y_true_labels: list[int] = []
    y_prob: list[float] = []
    declared: list[int] = []
    rng = np.random.default_rng(config.seed)
    probability_source = "point_with_residual_uncertainty"

    for i in range(eval_split.y_target.shape[0]):
        if eval_split.y_mask[i, h_idx] <= 0:
            continue

        now_ts = eval_ts[i]
        in_window = train_mask & (train_ts < now_ts) & (train_ts >= (now_ts - window_seconds))
        if not np.any(in_window):
            in_window = train_mask & (train_ts < now_ts)
        if not np.any(in_window):
            in_window = train_mask
        if not np.any(in_window):
            continue

        user = eval_split.user_id[i]
        comm = eval_split.community_key[i]

        user_vals = train_y[in_window & (train_users == user)]
        comm_vals = train_y[in_window & (train_comms == comm)]
        global_vals = train_y[in_window]

        user_q = float(np.quantile(user_vals, config.virality_quantile)) if user_vals.size > 0 else None
        comm_q = float(np.quantile(comm_vals, config.virality_quantile)) if comm_vals.size > 0 else None
        global_q = float(np.quantile(global_vals, config.virality_quantile)) if global_vals.size > 0 else None
        if global_q is None:
            continue

        if user_q is None and comm_q is None:
            threshold = global_q
        elif user_q is None:
            threshold = comm_q if comm_q is not None else global_q
        elif comm_q is None:
            threshold = user_q
        else:
            n_user = int(user_vals.size)
            lam = n_user / (n_user + config.virality_kappa)
            threshold = lam * user_q + (1.0 - lam) * comm_q

        y_true = float(eval_split.y_target[i, h_idx])
        y_true_labels.append(1 if y_true > threshold else 0)

        if config.primary_objective == PRIMARY_OBJECTIVE_NLL and eval_pred_sigma is not None:
            probability_source = "nll_mc"
            mu = eval_pred_d[i].astype(np.float64)
            sigma = np.clip(eval_pred_sigma[i], 1e-4, None)
            d_samples = rng.normal(loc=mu, scale=sigma, size=(sample_count, len(horizons)))
            delta_samples = np.expm1(d_samples).clip(min=0.0)
            y_samples = np.log1p(np.cumsum(delta_samples, axis=1)[:, h_idx])
            prob = float((y_samples > threshold).mean())
        elif config.primary_objective == PRIMARY_OBJECTIVE_QUANTILE and eval_pred_quantiles is not None:
            probability_source = "quantile_mc"
            d_samples = _sample_d_from_quantiles(eval_pred_quantiles[i], quantiles, sample_count, rng)
            delta_samples = np.expm1(d_samples).clip(min=0.0)
            y_samples = np.log1p(np.cumsum(delta_samples, axis=1)[:, h_idx])
            prob = float((y_samples > threshold).mean())
        else:
            mu = eval_pred_d[i].astype(np.float64)
            sigma = point_sigma if point_sigma is not None else np.full((len(horizons),), 0.25, dtype=np.float64)
            d_samples = rng.normal(loc=mu, scale=sigma, size=(sample_count, len(horizons)))
            delta_samples = np.expm1(d_samples).clip(min=0.0)
            y_samples = np.log1p(np.cumsum(delta_samples, axis=1)[:, h_idx])
            prob = float((y_samples > threshold).mean())

        y_prob.append(prob)
        declared.append(1 if prob >= config.virality_significance_threshold else 0)

    if not y_true_labels:
        return {"available": False, "reason": "No labels for virality horizon in eval split."}

    y_true_arr = np.asarray(y_true_labels, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    declared_arr = np.asarray(declared, dtype=np.int64)

    brier = float(np.mean((y_prob_arr - y_true_arr) ** 2))
    auroc = _auc_roc(y_true_arr, y_prob_arr)
    auprc = _auprc(y_true_arr, y_prob_arr)
    calibration = _calibration_curve(y_true_arr, y_prob_arr, config.calibration_bins)

    tp = int(((declared_arr == 1) & (y_true_arr == 1)).sum())
    fp = int(((declared_arr == 1) & (y_true_arr == 0)).sum())
    fn = int(((declared_arr == 0) & (y_true_arr == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None

    return {
        "available": True,
        "horizon_hours": horizons[h_idx],
        "quantile": config.virality_quantile,
        "kappa": config.virality_kappa,
        "reference_window_days": int(config.virality_reference_window_days),
        "significance_threshold": float(config.virality_significance_threshold),
        "probability_source": probability_source,
        "samples": int(y_true_arr.shape[0]),
        "positive_rate": float(y_true_arr.mean()),
        "mean_predicted_probability": float(y_prob_arr.mean()),
        "declared_viral_rate": float(declared_arr.mean()),
        "declared_precision": precision,
        "declared_recall": recall,
        "brier": brier,
        "auroc": auroc,
        "auprc": auprc,
        "calibration": calibration,
    }


def _slice_metrics(
    split: PreparedSplit,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_mask: np.ndarray,
    horizons: list[float],
    segment_weights: np.ndarray,
) -> dict[str, Any]:
    if y_true.shape[0] == 0:
        return {"available": False, "reason": "empty split"}

    key_horizon = 24.0 if horizons else 0.0
    key_idx = min(range(len(horizons)), key=lambda i: abs(horizons[i] - key_horizon)) if horizons else 0

    def _slice_stats(indices: np.ndarray) -> dict[str, Any] | None:
        if indices.size == 0:
            return None
        mask = y_mask[indices, key_idx] > 0
        if not np.any(mask):
            return None
        y_t = y_true[indices, key_idx][mask]
        y_p = y_pred[indices, key_idx][mask]
        err = y_p - y_t
        return {
            "count": int(mask.sum()),
            "rmse_cumulative_log": float(np.sqrt(np.mean(err**2))),
            "mae_cumulative_log": float(np.mean(np.abs(err))),
            "mean_true_log": float(np.mean(y_t)),
            "mean_pred_log": float(np.mean(y_p)),
        }

    def _postctx_flag(name: str) -> np.ndarray | None:
        if name not in split.postctx_names:
            return None
        idx = split.postctx_names.index(name)
        return split.postctx[:, idx] > 0.5

    format_slices: list[dict[str, Any]] = []
    for flag_name in ["has_image", "has_video_preview", "has_url"]:
        flag = _postctx_flag(flag_name)
        if flag is None:
            continue
        for label, mask in [("yes", flag), ("no", ~flag)]:
            stats = _slice_stats(np.where(mask)[0])
            if stats is not None:
                format_slices.append({"slice": f"{flag_name}={label}", **stats})

    topic_slices: list[dict[str, Any]] = []
    topic_counter = Counter(split.topic_cluster)
    for topic, _ in topic_counter.most_common(12):
        idx = np.asarray([i for i, t in enumerate(split.topic_cluster) if t == topic], dtype=np.int64)
        stats = _slice_stats(idx)
        if stats is not None:
            topic_slices.append({"slice": topic, **stats})

    weekday_slices: list[dict[str, Any]] = []
    weekday_names = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    for day in range(7):
        idx = np.asarray([i for i, ts in enumerate(split.created_at) if ts.weekday() == day], dtype=np.int64)
        stats = _slice_stats(idx)
        if stats is not None:
            weekday_slices.append({"slice": weekday_names[day], **stats})

    hour_bucket_slices: list[dict[str, Any]] = []

    def _hour_bucket(hour: int) -> str:
        if 0 <= hour <= 5:
            return "00_05"
        if 6 <= hour <= 11:
            return "06_11"
        if 12 <= hour <= 17:
            return "12_17"
        return "18_23"

    for bucket in ["00_05", "06_11", "12_17", "18_23"]:
        idx = np.asarray([i for i, ts in enumerate(split.created_at) if _hour_bucket(ts.hour) == bucket], dtype=np.int64)
        stats = _slice_stats(idx)
        if stats is not None:
            hour_bucket_slices.append({"slice": bucket, **stats})

    cta_slices: list[dict[str, Any]] = []
    cta_feature_names = ["cta_action_prompt", "cta_question", "cta_link_prompt", "cta_none"]
    for cta_name in cta_feature_names:
        flag = _postctx_flag(cta_name)
        if flag is None:
            continue
        stats = _slice_stats(np.where(flag)[0])
        if stats is not None:
            cta_slices.append({"slice": cta_name, **stats})

    return {
        "available": True,
        "horizon_hours": float(horizons[key_idx]) if horizons else None,
        "format": format_slices,
        "topic_cluster_top": topic_slices,
        "weekday": weekday_slices,
        "hour_bucket": hour_bucket_slices,
        "cta_type": cta_slices,
    }


def evaluate_split(
    model: OmniTrajectoryModel,
    split: PreparedSplit,
    config: TrainingConfig,
    segment_weights: np.ndarray,
    anchor_mask: np.ndarray,
    quantiles: list[float],
    horizons: list[float],
    device: torch.device,
) -> dict[str, Any]:
    loader = DataLoader(
        TrajectoryDataset(split),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_batch,
    )

    model.eval()

    total_loss = 0.0
    total_batches = 0

    m = split.d_target.shape[1]
    sq_inc = np.zeros((m,), dtype=np.float64)
    n_inc = np.zeros((m,), dtype=np.float64)
    sq_cum = np.zeros((m,), dtype=np.float64)
    n_cum = np.zeros((m,), dtype=np.float64)
    abs_inc = np.zeros((m,), dtype=np.float64)
    abs_cum = np.zeros((m,), dtype=np.float64)

    pred_d_rows: list[np.ndarray] = []
    pred_sigma_rows: list[np.ndarray] = []
    pred_quant_rows: list[np.ndarray] = []

    segment_weights_t = torch.tensor(segment_weights, dtype=torch.float32, device=device)
    anchor_mask_t = torch.tensor(anchor_mask, dtype=torch.float32, device=device)

    with torch.no_grad():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            out = model(batch)
            loss, _ = compute_loss(
                output=out,
                batch=batch,
                config=config,
                segment_weights=segment_weights_t,
                anchor_mask=anchor_mask_t,
                quantiles=quantiles,
            )
            total_loss += float(loss.detach().cpu())
            total_batches += 1

            d_pred = out["d_point"].detach().cpu().numpy()
            d_true = batch["d_target"].detach().cpu().numpy()
            d_mask = batch["d_mask"].detach().cpu().numpy()

            inc_err = d_pred - d_true
            sq_inc += (inc_err**2 * d_mask).sum(axis=0)
            abs_inc += (np.abs(inc_err) * d_mask).sum(axis=0)
            n_inc += d_mask.sum(axis=0)

            delta_pred = np.expm1(d_pred).clip(min=0.0)
            y_pred = np.log1p(np.cumsum(delta_pred, axis=1))
            y_true = batch["y_target"].detach().cpu().numpy()
            y_mask = batch["y_mask"].detach().cpu().numpy()

            cum_err = y_pred - y_true
            sq_cum += (cum_err**2 * y_mask).sum(axis=0)
            abs_cum += (np.abs(cum_err) * y_mask).sum(axis=0)
            n_cum += y_mask.sum(axis=0)

            pred_d_rows.append(d_pred)
            if config.primary_objective == PRIMARY_OBJECTIVE_NLL:
                pred_sigma_rows.append(out["sigma"].detach().cpu().numpy())
            if config.primary_objective == PRIMARY_OBJECTIVE_QUANTILE:
                pred_quant_rows.append(out["quantiles"].detach().cpu().numpy())

    rmse_inc = np.sqrt(sq_inc / np.clip(n_inc, 1.0, None))
    rmse_cum = np.sqrt(sq_cum / np.clip(n_cum, 1.0, None))
    mae_inc = abs_inc / np.clip(n_inc, 1.0, None)
    mae_cum = abs_cum / np.clip(n_cum, 1.0, None)

    wrmse_inc = float((rmse_inc * segment_weights).sum())
    wrmse_cum = float((rmse_cum * segment_weights).sum())

    pred_d_all = np.concatenate(pred_d_rows, axis=0) if pred_d_rows else np.zeros((0, m), dtype=np.float32)
    delta_all = np.expm1(pred_d_all).clip(min=0.0)
    y_pred_all = np.log1p(np.cumsum(delta_all, axis=1))
    y_true_all = split.y_target
    y_mask_all = split.y_mask

    key_h = parse_horizon_hours(config.virality_horizon)[0]
    key_idx = min(range(len(horizons)), key=lambda i: abs(horizons[i] - key_h))
    valid = y_mask_all[:, key_idx] > 0
    spearman = _spearman_correlation(y_true_all[valid, key_idx], y_pred_all[valid, key_idx]) if valid.any() else None

    metrics = {
        "split": split.name,
        "loss": total_loss / max(1, total_batches),
        "rmse_increment_per_horizon": rmse_inc.tolist(),
        "rmse_cumulative_per_horizon": rmse_cum.tolist(),
        "mae_increment_per_horizon": mae_inc.tolist(),
        "mae_cumulative_per_horizon": mae_cum.tolist(),
        "wrmse_increment": wrmse_inc,
        "wrmse_cumulative": wrmse_cum,
        "spearman_cumulative_at_key_horizon": spearman,
        "slice_analysis": _slice_metrics(split, y_true_all, y_pred_all, y_mask_all, horizons, segment_weights),
        "pred_d": pred_d_all,
        "pred_sigma": np.concatenate(pred_sigma_rows, axis=0) if pred_sigma_rows else None,
        "pred_quantiles": np.concatenate(pred_quant_rows, axis=0) if pred_quant_rows else None,
    }
    return metrics


def _strip_prediction_arrays(metrics: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(metrics)
    cleaned.pop("pred_d", None)
    cleaned.pop("pred_sigma", None)
    cleaned.pop("pred_quantiles", None)
    return cleaned
