from __future__ import annotations

import torch

from .config import (
    PRIMARY_OBJECTIVE_HUBER,
    PRIMARY_OBJECTIVE_LOG_MSE,
    PRIMARY_OBJECTIVE_NLL,
    PRIMARY_OBJECTIVE_QUANTILE,
    TrainingConfig,
)

def _huber_loss(error: torch.Tensor, delta: float) -> torch.Tensor:
    abs_error = error.abs()
    quadratic = torch.minimum(abs_error, torch.tensor(delta, device=error.device))
    linear = abs_error - quadratic
    return 0.5 * quadratic.pow(2) + delta * linear


def _pinball_loss(target: torch.Tensor, pred_quantiles: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    # target: [B, M], pred_quantiles: [B, M, K]
    q = torch.tensor(quantiles, device=target.device, dtype=target.dtype).view(1, 1, -1)
    diff = target.unsqueeze(-1) - pred_quantiles
    return torch.maximum(q * diff, (q - 1.0) * diff)


def _masked_weighted_mean(value: torch.Tensor, mask: torch.Tensor, segment_weights: torch.Tensor) -> torch.Tensor:
    # value and mask are [B, M]
    # Match the writeup formulas:
    #   L = (1 / sum(m)) * sum(m * w * err)
    # i.e. interval weights scale segment contribution but do not change
    # the normalization term from observed-segment count.
    weighted = value * mask * segment_weights.unsqueeze(0)
    denom = mask.sum().clamp_min(1e-8)
    return weighted.sum() / denom


def compute_primary_loss(
    output: dict[str, torch.Tensor],
    d_target: torch.Tensor,
    d_mask: torch.Tensor,
    segment_weights: torch.Tensor,
    config: TrainingConfig,
    quantiles: list[float],
) -> torch.Tensor:
    objective = config.primary_objective
    if objective == PRIMARY_OBJECTIVE_HUBER:
        return _masked_weighted_mean(
            _huber_loss(d_target - output["d_point"], config.huber_delta),
            d_mask,
            segment_weights,
        )
    if objective == PRIMARY_OBJECTIVE_LOG_MSE:
        return _masked_weighted_mean((d_target - output["d_point"]).pow(2), d_mask, segment_weights)
    if objective == PRIMARY_OBJECTIVE_NLL:
        mu = output["mu"]
        sigma = output["sigma"]
        nll = ((d_target - mu) ** 2) / (2.0 * sigma**2) + torch.log(sigma)
        return _masked_weighted_mean(nll, d_mask, segment_weights)
    if objective == PRIMARY_OBJECTIVE_QUANTILE:
        pinball = _pinball_loss(d_target, output["quantiles"], quantiles).mean(dim=2)
        return _masked_weighted_mean(pinball, d_mask, segment_weights)

    raise ValueError(f"Unsupported objective: {objective}")


def compute_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: TrainingConfig,
    segment_weights: torch.Tensor,
    anchor_mask: torch.Tensor,
    quantiles: list[float],
) -> tuple[torch.Tensor, dict[str, float]]:
    d_target = batch["d_target"]
    d_mask = batch["d_mask"]

    primary = compute_primary_loss(output, d_target, d_mask, segment_weights, config, quantiles)
    total = primary

    # Auxiliary engagement loss (log-Huber / log-MSE analogous to primary recommendation).
    if config.aux_engagement_weight > 0:
        eng_err = batch["eng_target"] - output["eng_d"]
        if config.primary_objective == PRIMARY_OBJECTIVE_LOG_MSE:
            eng_loss = _masked_weighted_mean(eng_err.pow(2).mean(dim=2), d_mask, segment_weights)
        else:
            eng_loss = _masked_weighted_mean(_huber_loss(eng_err, config.huber_delta).mean(dim=2), d_mask, segment_weights)
        total = total + config.aux_engagement_weight * eng_loss
    else:
        eng_loss = torch.tensor(0.0, device=d_target.device)

    # Auxiliary efficiency loss.
    if config.efficiency_weight > 0:
        eff_err = batch["eff_target"] - output["eff"]
        if config.primary_objective == PRIMARY_OBJECTIVE_LOG_MSE:
            eff_loss = _masked_weighted_mean(eff_err.pow(2), d_mask, segment_weights)
        else:
            eff_loss = _masked_weighted_mean(_huber_loss(eff_err, config.huber_delta), d_mask, segment_weights)
        total = total + config.efficiency_weight * eff_loss
    else:
        eff_loss = torch.tensor(0.0, device=d_target.device)

    # Cumulative anchor loss on selected horizons.
    if config.cumulative_anchor_weight > 0:
        d_point = output["d_point"]
        delta_point = torch.expm1(d_point).clamp_min(0.0)
        v_cum = torch.cumsum(delta_point, dim=1)
        y_pred = torch.log1p(v_cum)

        y_mask = batch["y_mask"] * anchor_mask.unsqueeze(0)
        anchor_loss = _masked_weighted_mean((batch["y_target"] - y_pred).pow(2), y_mask, segment_weights)
        total = total + config.cumulative_anchor_weight * anchor_loss
    else:
        anchor_loss = torch.tensor(0.0, device=d_target.device)

    return total, {
        "primary": float(primary.detach().cpu()),
        "eng": float(eng_loss.detach().cpu()),
        "eff": float(eff_loss.detach().cpu()),
        "anchor": float(anchor_loss.detach().cpu()),
        "total": float(total.detach().cpu()),
    }
