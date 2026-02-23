from __future__ import annotations

import hashlib
import json
import math
import random
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

DEFAULT_HORIZON_SPEC = "10m,30m,1h,3h,6h,12h,24h,72h,168h"
DEFAULT_AUX_METRICS = ["like_count", "retweet_count", "reply_count", "quote_count", "bookmark_count"]
DEFAULT_QUANTILES_SPEC = "0.1,0.5,0.9"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")

PRIMARY_OBJECTIVE_HUBER = "huber"
PRIMARY_OBJECTIVE_LOG_MSE = "log_mse"
PRIMARY_OBJECTIVE_NLL = "nll"
PRIMARY_OBJECTIVE_QUANTILE = "quantile"
PRIMARY_OBJECTIVES = {
    PRIMARY_OBJECTIVE_HUBER,
    PRIMARY_OBJECTIVE_LOG_MSE,
    PRIMARY_OBJECTIVE_NLL,
    PRIMARY_OBJECTIVE_QUANTILE,
}
GRAPH_KINDS = ["target", "follower", "following", "mutual", "unknown"]
GRAPH_NODE_FEATURE_DIM = len(GRAPH_KINDS) + 8
TOPIC_STOPWORDS = {
    "the",
    "a",
    "an",
    "to",
    "of",
    "and",
    "or",
    "for",
    "with",
    "in",
    "on",
    "at",
    "is",
    "are",
    "be",
    "this",
    "that",
    "it",
    "rt",
}


def _parse_iso_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_horizon_hours(spec: str) -> list[float]:
    values: list[float] = []
    for raw in spec.split(","):
        token = raw.strip().lower()
        if not token:
            continue
        if token.endswith("ms"):
            hours = float(token[:-2]) / 3_600_000.0
        elif token.endswith("m"):
            hours = float(token[:-1]) / 60.0
        elif token.endswith("h"):
            hours = float(token[:-1])
        elif token.endswith("d"):
            hours = float(token[:-1]) * 24.0
        else:
            hours = float(token)
        if hours <= 0:
            raise ValueError(f"Horizon must be positive: {raw}")
        values.append(hours)

    if not values:
        raise ValueError("No valid horizons parsed.")
    return sorted(set(values))


def parse_quantiles(spec: str) -> list[float]:
    values: list[float] = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        q = float(token)
        if q <= 0.0 or q >= 1.0:
            raise ValueError(f"Quantile must be in (0,1): {raw}")
        values.append(q)
    if not values:
        raise ValueError("No quantiles parsed.")
    return sorted(set(values))


def _normalize_url_domain(url: str) -> str:
    raw = url.lower().strip()
    raw = raw.replace("https://", "").replace("http://", "")
    raw = raw.split("/")[0]
    raw = raw.split("?")[0]
    return raw


def _bucket_followers(followers_count: float) -> str:
    followers_count = max(0.0, followers_count)
    if followers_count < 100:
        return "f_lt_100"
    if followers_count < 1_000:
        return "f_100_1k"
    if followers_count < 10_000:
        return "f_1k_10k"
    if followers_count < 100_000:
        return "f_10k_100k"
    if followers_count < 1_000_000:
        return "f_100k_1m"
    return "f_ge_1m"


@dataclass
class SnapshotRecord:
    user_id: str
    username: str
    post_id: str
    created_at: datetime
    collected_at: datetime
    age_hours: float
    lang: str
    metrics: dict[str, float]
    topic_cluster: str
    text_embedding: list[float]
    image_embedding: list[float]
    video_embedding: list[float]
    url_embedding: list[float]
    postctx_features: dict[str, float]
    author_features: dict[str, float]
    history_features: dict[str, float]
    graph_nodes: list[list[float]]
    graph_adj: list[list[float]]
    graph_mask: list[float]
    growth_summary_features: dict[str, float]
    growth_sequence: list[list[float]]


@dataclass
class TrajectoryExample:
    user_id: str
    username: str
    post_id: str
    created_at: datetime
    lang: str
    topic_cluster: str
    community_key: str
    followers_count: float
    text_embedding: list[float]
    image_embedding: list[float]
    video_embedding: list[float]
    url_embedding: list[float]
    postctx_features: dict[str, float]
    author_features: dict[str, float]
    history_features: dict[str, float]
    graph_nodes: list[list[float]]
    graph_adj: list[list[float]]
    graph_mask: list[float]
    growth_summary_features: dict[str, float]
    growth_sequence: list[list[float]]
    d_target: list[float]
    d_mask: list[float]
    y_target: list[float]
    y_mask: list[float]
    eng_target: list[list[float]]
    eff_target: list[float]


@dataclass
class PreparedSplit:
    name: str
    text_embedding: np.ndarray
    image_embedding: np.ndarray
    video_embedding: np.ndarray
    url_embedding: np.ndarray
    postctx: np.ndarray
    author: np.ndarray
    history: np.ndarray
    graph_nodes: np.ndarray
    graph_adj: np.ndarray
    graph_mask: np.ndarray
    growth_summary: np.ndarray
    growth_seq: np.ndarray
    growth_len: np.ndarray
    user_idx: np.ndarray
    d_target: np.ndarray
    d_mask: np.ndarray
    y_target: np.ndarray
    y_mask: np.ndarray
    eng_target: np.ndarray
    eff_target: np.ndarray
    user_id: list[str]
    community_key: list[str]
    topic_cluster: list[str]
    postctx_names: list[str]
    followers_count: np.ndarray
    created_at: list[datetime]


@dataclass
class TrainingConfig:
    data_dir: str
    output_dir: str
    horizons: str = DEFAULT_HORIZON_SPEC
    target_metric: str = "impression_count"
    mode: str = "prepost"
    live_offset_hours: float | None = None
    max_horizon_lag_hours: float | None = None

    text_backbone_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vision_backbone_model: str = "openai/clip-vit-base-patch32"
    backbone_device: str = "auto"
    semantic_text_dim: int = 384
    semantic_vision_dim: int = 512
    semantic_url_dim: int = 384
    strict_backbone_requirements: bool = True
    media_request_timeout: float = 8.0

    max_growth_steps: int = 16
    max_graph_nodes: int = 256
    graph_message_passing_steps: int = 2
    train_frac: float = 0.70
    val_frac: float = 0.15
    min_examples: int = 200
    max_files: int | None = None

    batch_size: int = 128
    stage_a_epochs: int = 25
    stage_b_epochs: int = 8
    learning_rate: float = 1e-3
    stage_b_lr_factor: float = 0.2
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    layers: int = 3
    dropout: float = 0.15
    text_dim: int = 128
    vision_dim: int = 64
    url_dim: int = 32
    tab_dim: int = 128
    graph_dim: int = 64
    growth_dim: int = 64
    fused_dim: int = 256
    user_dim: int = 48
    segment_dim: int = 32
    use_segment_embedding: bool = True

    primary_objective: str = PRIMARY_OBJECTIVE_HUBER
    quantiles: str = DEFAULT_QUANTILES_SPEC
    huber_delta: float = 0.75
    aux_engagement_weight: float = 0.15
    efficiency_weight: float = 0.05
    cumulative_anchor_weight: float = 0.10
    cumulative_anchor_horizons: str = "24h,168h"

    stage_a_freeze_content_encoders: bool = True
    stage_b_enabled: bool = True
    stage_b_recent_days: int = 90
    stage_b_replay_fraction: float = 0.15
    stage_b_enable_content_adapters: bool = False

    early_stopping_patience: int = 6
    num_workers: int = 0
    device: str = "auto"
    seed: int = 42

    virality_horizon: str = "24h"
    virality_quantile: float = 0.95
    virality_kappa: float = 50.0
    virality_mc_samples: int = 250
    virality_reference_window_days: int = 90
    virality_significance_threshold: float = 0.95
    calibration_bins: int = 10


class TrajectoryDataset(Dataset):
    def __init__(self, split: PreparedSplit):
        self.split = split

    def __len__(self) -> int:
        return int(self.split.user_idx.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "text_embedding": torch.tensor(self.split.text_embedding[index], dtype=torch.float32),
            "image_embedding": torch.tensor(self.split.image_embedding[index], dtype=torch.float32),
            "video_embedding": torch.tensor(self.split.video_embedding[index], dtype=torch.float32),
            "url_embedding": torch.tensor(self.split.url_embedding[index], dtype=torch.float32),
            "postctx": torch.tensor(self.split.postctx[index], dtype=torch.float32),
            "author": torch.tensor(self.split.author[index], dtype=torch.float32),
            "history": torch.tensor(self.split.history[index], dtype=torch.float32),
            "graph_nodes": torch.tensor(self.split.graph_nodes[index], dtype=torch.float32),
            "graph_adj": torch.tensor(self.split.graph_adj[index], dtype=torch.float32),
            "graph_mask": torch.tensor(self.split.graph_mask[index], dtype=torch.float32),
            "growth_summary": torch.tensor(self.split.growth_summary[index], dtype=torch.float32),
            "growth_seq": torch.tensor(self.split.growth_seq[index], dtype=torch.float32),
            "growth_len": torch.tensor(self.split.growth_len[index], dtype=torch.long),
            "user_idx": torch.tensor(self.split.user_idx[index], dtype=torch.long),
            "d_target": torch.tensor(self.split.d_target[index], dtype=torch.float32),
            "d_mask": torch.tensor(self.split.d_mask[index], dtype=torch.float32),
            "y_target": torch.tensor(self.split.y_target[index], dtype=torch.float32),
            "y_mask": torch.tensor(self.split.y_mask[index], dtype=torch.float32),
            "eng_target": torch.tensor(self.split.eng_target[index], dtype=torch.float32),
            "eff_target": torch.tensor(self.split.eff_target[index], dtype=torch.float32),
        }


def collate_batch(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        "text_embedding": torch.stack([sample["text_embedding"] for sample in samples], dim=0),
        "image_embedding": torch.stack([sample["image_embedding"] for sample in samples], dim=0),
        "video_embedding": torch.stack([sample["video_embedding"] for sample in samples], dim=0),
        "url_embedding": torch.stack([sample["url_embedding"] for sample in samples], dim=0),
        "postctx": torch.stack([sample["postctx"] for sample in samples], dim=0),
        "author": torch.stack([sample["author"] for sample in samples], dim=0),
        "history": torch.stack([sample["history"] for sample in samples], dim=0),
        "graph_nodes": torch.stack([sample["graph_nodes"] for sample in samples], dim=0),
        "graph_adj": torch.stack([sample["graph_adj"] for sample in samples], dim=0),
        "graph_mask": torch.stack([sample["graph_mask"] for sample in samples], dim=0),
        "growth_summary": torch.stack([sample["growth_summary"] for sample in samples], dim=0),
        "growth_seq": torch.stack([sample["growth_seq"] for sample in samples], dim=0),
        "growth_len": torch.stack([sample["growth_len"] for sample in samples], dim=0),
        "user_idx": torch.stack([sample["user_idx"] for sample in samples], dim=0),
        "d_target": torch.stack([sample["d_target"] for sample in samples], dim=0),
        "d_mask": torch.stack([sample["d_mask"] for sample in samples], dim=0),
        "y_target": torch.stack([sample["y_target"] for sample in samples], dim=0),
        "y_mask": torch.stack([sample["y_mask"] for sample in samples], dim=0),
        "eng_target": torch.stack([sample["eng_target"] for sample in samples], dim=0),
        "eff_target": torch.stack([sample["eff_target"] for sample in samples], dim=0),
    }


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        blocks: list[nn.Module] = []
        in_dim = input_dim
        effective_layers = max(1, layers)
        for _ in range(effective_layers - 1):
            blocks.append(nn.Linear(in_dim, hidden_dim))
            blocks.append(nn.GELU())
            blocks.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        blocks.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphNeuralEncoder(nn.Module):
    def __init__(self, node_feature_dim: int, hidden_dim: int, output_dim: int, steps: int, dropout: float):
        super().__init__()
        self.steps = max(1, int(steps))
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # nodes: [B, N, F], adjacency: [B, N, N], node_mask: [B, N]
        mask = node_mask.unsqueeze(-1)
        h = torch.relu(self.input_projection(nodes)) * mask

        n = adjacency.shape[-1]
        identity = torch.eye(n, device=adjacency.device, dtype=adjacency.dtype).unsqueeze(0)
        valid_pair = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
        adj = adjacency * valid_pair + identity * valid_pair
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adj_norm = adj / deg

        for _ in range(self.steps):
            neigh = torch.bmm(adj_norm, h)
            h = torch.relu(self.self_projection(h) + self.neighbor_projection(neigh))
            h = self.dropout(h) * mask

        pooled = (h * mask).sum(dim=1) / node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.output_projection(pooled)


class OmniTrajectoryModel(nn.Module):
    def __init__(
        self,
        config: TrainingConfig,
        horizon_count: int,
        quantiles: list[float],
        aux_target_count: int,
        user_count: int,
        text_embedding_dim: int,
        image_embedding_dim: int,
        video_embedding_dim: int,
        url_embedding_dim: int,
        postctx_dim: int,
        author_dim: int,
        history_dim: int,
        graph_node_feature_dim: int,
        growth_summary_dim: int,
        growth_seq_dim: int,
    ):
        super().__init__()
        self.config = config
        self.horizon_count = horizon_count
        self.quantiles = quantiles
        self.aux_target_count = aux_target_count

        self.text_encoder = MLP(text_embedding_dim, config.text_dim, config.hidden_dim, 2, config.dropout)
        self.image_encoder = MLP(image_embedding_dim, config.vision_dim, config.hidden_dim, 2, config.dropout)
        self.video_encoder = MLP(video_embedding_dim, config.vision_dim, config.hidden_dim, 2, config.dropout)
        self.url_encoder = MLP(url_embedding_dim, config.url_dim, config.hidden_dim, 2, config.dropout)

        content_input_dim = config.text_dim + config.vision_dim + config.vision_dim
        self.content_fuser = MLP(content_input_dim, config.fused_dim, config.hidden_dim, 2, config.dropout)

        tab_input_dim = postctx_dim + author_dim + history_dim
        self.tab_encoder = MLP(tab_input_dim, config.tab_dim, config.hidden_dim, 2, config.dropout)
        self.graph_encoder = GraphNeuralEncoder(
            node_feature_dim=graph_node_feature_dim,
            hidden_dim=config.hidden_dim,
            output_dim=config.graph_dim,
            steps=config.graph_message_passing_steps,
            dropout=config.dropout,
        )

        self.growth_sequence_encoder = nn.GRU(
            input_size=growth_seq_dim,
            hidden_size=config.growth_dim,
            num_layers=1,
            batch_first=True,
        )
        self.growth_summary_encoder = MLP(growth_summary_dim, config.growth_dim, config.hidden_dim, 2, config.dropout)

        fused_input_dim = config.fused_dim + config.url_dim + config.tab_dim + config.graph_dim + config.growth_dim
        self.fusion_projection = nn.Linear(fused_input_dim, config.fused_dim)
        self.fusion_norm = nn.LayerNorm(config.fused_dim)
        self.fusion_dropout = nn.Dropout(config.dropout)

        self.user_embedding = nn.Embedding(user_count, config.user_dim)
        self.user_baseline = nn.Linear(config.user_dim, horizon_count)

        self.segment_embedding = nn.Embedding(horizon_count, config.segment_dim) if config.use_segment_embedding else None

        head_in_dim = config.fused_dim + (config.segment_dim if config.use_segment_embedding else 0)
        self.primary_residual_head = MLP(head_in_dim, 1, config.hidden_dim, config.layers, config.dropout)

        if config.primary_objective == PRIMARY_OBJECTIVE_NLL:
            self.primary_sigma_head = MLP(head_in_dim, 1, config.hidden_dim, config.layers, config.dropout)
        else:
            self.primary_sigma_head = None

        if config.primary_objective == PRIMARY_OBJECTIVE_QUANTILE:
            self.primary_quantile_head = MLP(head_in_dim, len(quantiles), config.hidden_dim, config.layers, config.dropout)
        else:
            self.primary_quantile_head = None

        self.engagement_head = MLP(head_in_dim, aux_target_count, config.hidden_dim, config.layers, config.dropout)
        self.efficiency_head = MLP(head_in_dim, 1, config.hidden_dim, config.layers, config.dropout)

    def encode_growth(self, growth_seq: torch.Tensor, growth_len: torch.Tensor, growth_summary: torch.Tensor) -> torch.Tensor:
        # growth_seq: [B, K, D]
        packed_out, hidden = self.growth_sequence_encoder(growth_seq)
        last_hidden = hidden[-1]

        # If sequence length is 0 for a row, replace with encoded summary.
        summary_vec = self.growth_summary_encoder(growth_summary)
        no_seq_mask = (growth_len <= 0).float().unsqueeze(1)
        return last_hidden * (1.0 - no_seq_mask) + summary_vec * no_seq_mask

    def _segment_fused_hidden(self, fused: torch.Tensor) -> torch.Tensor:
        batch_size = fused.shape[0]
        fused_expanded = fused.unsqueeze(1).expand(batch_size, self.horizon_count, fused.shape[1])

        if self.segment_embedding is None:
            return fused_expanded

        indices = torch.arange(self.horizon_count, device=fused.device)
        seg = self.segment_embedding(indices).unsqueeze(0).expand(batch_size, self.horizon_count, -1)
        return torch.cat([fused_expanded, seg], dim=2)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        z_text = self.text_encoder(batch["text_embedding"])
        z_img = self.image_encoder(batch["image_embedding"])
        z_vid = self.video_encoder(batch["video_embedding"])
        z_content = self.content_fuser(torch.cat([z_text, z_img, z_vid], dim=1))

        z_url = self.url_encoder(batch["url_embedding"])

        z_tab = self.tab_encoder(torch.cat([batch["postctx"], batch["author"], batch["history"]], dim=1))
        z_graph = self.graph_encoder(batch["graph_nodes"], batch["graph_adj"], batch["graph_mask"])
        z_growth = self.encode_growth(batch["growth_seq"], batch["growth_len"], batch["growth_summary"])

        fused = torch.cat([z_content, z_url, z_tab, z_graph, z_growth], dim=1)
        fused = self.fusion_projection(fused)
        fused = self.fusion_norm(fused)
        fused = self.fusion_dropout(fused)

        segment_hidden = self._segment_fused_hidden(fused)
        baseline = self.user_baseline(self.user_embedding(batch["user_idx"]))

        out: dict[str, torch.Tensor] = {"baseline_d": baseline}

        if self.config.primary_objective == PRIMARY_OBJECTIVE_QUANTILE:
            quant_raw = self.primary_quantile_head(segment_hidden) + baseline.unsqueeze(-1)
            quant = torch.log1p(torch.nn.functional.softplus(quant_raw))
            quant, _ = torch.sort(quant, dim=2)
            out["quantiles"] = quant
            q_median_index = min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - 0.5))
            out["d_point"] = quant[:, :, q_median_index]
        elif self.config.primary_objective == PRIMARY_OBJECTIVE_NLL:
            residual_mu = self.primary_residual_head(segment_hidden).squeeze(-1)
            sigma_raw = self.primary_sigma_head(segment_hidden).squeeze(-1)
            mu = torch.log1p(torch.nn.functional.softplus(baseline + residual_mu))
            sigma = torch.nn.functional.softplus(sigma_raw) + 1e-4
            out["mu"] = mu
            out["sigma"] = sigma
            out["d_point"] = mu
        else:
            residual_s = self.primary_residual_head(segment_hidden).squeeze(-1)
            delta_pred = torch.nn.functional.softplus(baseline + residual_s)
            d_pred = torch.log1p(delta_pred)
            out["d_point"] = d_pred

        eng = self.engagement_head(segment_hidden)
        eng = torch.log1p(torch.nn.functional.softplus(eng))
        out["eng_d"] = eng

        eff = self.efficiency_head(segment_hidden).squeeze(-1)
        out["eff"] = eff
        return out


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


def _extract_post_context_features(post: dict[str, Any], created_at: datetime) -> dict[str, float]:
    text = str(post.get("text") or "")
    text_l = text.lower()
    hashtags = post.get("hashtags") or []
    mentions = post.get("mentions") or []
    urls = post.get("urls") or []
    image_urls = post.get("image_urls") or []
    video_preview_urls = post.get("video_preview_urls") or []

    lang = str(post.get("lang") or "").lower()
    source = str(post.get("source") or "").lower()

    hour = float(created_at.hour)
    weekday = float(created_at.weekday())
    cta_terms = [
        "follow",
        "retweet",
        "reply",
        "comment",
        "share",
        "click",
        "read",
        "join",
        "vote",
        "subscribe",
        "sign up",
        "check out",
        "download",
        "watch",
        "buy",
    ]
    has_question = 1.0 if "?" in text else 0.0
    has_action_prompt = 1.0 if any(term in text_l for term in cta_terms) else 0.0
    has_link_prompt = 1.0 if ("http" in text_l or "link" in text_l or "bio" in text_l) else 0.0

    return {
        "text_char_len": float(len(text)),
        "text_word_len": float(len(TOKEN_PATTERN.findall(text))),
        "hashtags_count": float(len(hashtags)),
        "mentions_count": float(len(mentions)),
        "urls_count": float(len(urls)),
        "images_count": float(len(image_urls)),
        "video_previews_count": float(len(video_preview_urls)),
        "has_image": 1.0 if image_urls else 0.0,
        "has_video_preview": 1.0 if video_preview_urls else 0.0,
        "has_url": 1.0 if urls else 0.0,
        "possibly_sensitive": 1.0 if post.get("possibly_sensitive") else 0.0,
        "is_reply": 1.0 if post.get("in_reply_to_user_id") else 0.0,
        "has_reference": 1.0 if (post.get("referenced_tweets") or []) else 0.0,
        "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        "weekday_sin": math.sin(2.0 * math.pi * weekday / 7.0),
        "weekday_cos": math.cos(2.0 * math.pi * weekday / 7.0),
        "lang_en": 1.0 if lang == "en" else 0.0,
        "lang_es": 1.0 if lang == "es" else 0.0,
        "lang_ar": 1.0 if lang == "ar" else 0.0,
        "lang_ja": 1.0 if lang == "ja" else 0.0,
        "source_web": 1.0 if "web" in source else 0.0,
        "source_iphone": 1.0 if "iphone" in source else 0.0,
        "source_android": 1.0 if "android" in source else 0.0,
        "cta_question": has_question,
        "cta_action_prompt": has_action_prompt,
        "cta_link_prompt": has_link_prompt,
        "cta_none": 1.0 if (has_question + has_action_prompt + has_link_prompt) <= 0 else 0.0,
    }


def _extract_author_features(profile_features: dict[str, Any]) -> dict[str, float]:
    followers_count = _safe_float(profile_features.get("followers_count"))
    following_count = _safe_float(profile_features.get("following_count"))
    return {
        "followers_log": math.log1p(followers_count),
        "following_log": math.log1p(following_count),
        "tweet_count_log": math.log1p(_safe_float(profile_features.get("tweet_count"))),
        "listed_count_log": math.log1p(_safe_float(profile_features.get("listed_count"))),
        "account_age_days_log": math.log1p(_safe_float(profile_features.get("account_age_days"))),
        "followers_to_following_ratio": _safe_float(profile_features.get("followers_to_following_ratio")),
        "verified_flag": 1.0 if profile_features.get("verified") else 0.0,
        "protected_flag": 1.0 if profile_features.get("protected") else 0.0,
    }


def _extract_history_features(history_features: dict[str, Any]) -> dict[str, float]:
    engagement_avg = history_features.get("engagement_avg_per_post") or {}
    content_mix = history_features.get("content_mix") or {}

    return {
        "posts_analyzed_log": math.log1p(_safe_float(history_features.get("posts_analyzed"))),
        "span_days_log": math.log1p(_safe_float(history_features.get("span_days"))),
        "active_days_log": math.log1p(_safe_float(history_features.get("active_days"))),
        "posts_per_day_over_span": _safe_float(history_features.get("posts_per_day_over_span")),
        "posts_per_active_day": _safe_float(history_features.get("posts_per_active_day")),
        "avg_interval_hours": _safe_float(history_features.get("avg_interval_hours")),
        "posts_last_7d_log": math.log1p(_safe_float(history_features.get("posts_last_7d"))),
        "posts_last_30d_log": math.log1p(_safe_float(history_features.get("posts_last_30d"))),
        "posts_last_90d_log": math.log1p(_safe_float(history_features.get("posts_last_90d"))),
        "eng_avg_likes_log": math.log1p(_safe_float(engagement_avg.get("likes"))),
        "eng_avg_retweets_log": math.log1p(_safe_float(engagement_avg.get("retweets"))),
        "eng_avg_replies_log": math.log1p(_safe_float(engagement_avg.get("replies"))),
        "eng_avg_quotes_log": math.log1p(_safe_float(engagement_avg.get("quotes"))),
        "eng_avg_bookmarks_log": math.log1p(_safe_float(engagement_avg.get("bookmarks"))),
        "eng_avg_impressions_log": math.log1p(_safe_float(engagement_avg.get("impressions"))),
        "content_image_rate": _safe_float(content_mix.get("image_rate")),
        "content_video_rate": _safe_float(content_mix.get("video_rate")),
        "content_url_rate": _safe_float(content_mix.get("url_rate")),
    }


def _resolve_backbone_device(token: str) -> torch.device:
    value = (token or "auto").lower().strip()
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(value)


def _hash_to_dense_vector(text: str, dim: int) -> np.ndarray:
    dim = max(1, int(dim))
    values = np.zeros((dim,), dtype=np.float32)
    if not text:
        return values

    tokens = TOKEN_PATTERN.findall(text.lower()) or ["_empty_"]
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = -1.0 if (int(digest[8:16], 16) % 2) else 1.0
        values[idx] += sign

    norm = float(np.linalg.norm(values))
    if norm > 0:
        values /= norm
    return values


def _resize_embedding(vec: np.ndarray, dim: int) -> np.ndarray:
    dim = max(1, int(dim))
    out = np.zeros((dim,), dtype=np.float32)
    flat = vec.astype(np.float32).reshape(-1)
    take = min(dim, flat.shape[0])
    if take > 0:
        out[:take] = flat[:take]
    return out


class SemanticBackboneSuite:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = _resolve_backbone_device(config.backbone_device)
        self._text_model: Any = None
        self._clip_model: Any = None
        self._clip_processor: Any = None
        self._warned_fallback = False
        self._cache: dict[str, np.ndarray] = {}

    def _warn_fallback(self, reason: str) -> None:
        if self.config.strict_backbone_requirements:
            raise RuntimeError(
                "Open-weight semantic backbone requirement failed. "
                f"Use --allow-backbone-fallback to allow deterministic fallback. reason={reason}"
            )
        if not self._warned_fallback:
            warnings.warn(f"Semantic backbone fallback enabled. reason={reason}", RuntimeWarning, stacklevel=2)
            self._warned_fallback = True

    def _load_text_model(self) -> None:
        if self._text_model is not None:
            return
        if not self.config.strict_backbone_requirements:
            self._warn_fallback("fallback mode enabled for text backbone")
            self._text_model = False
            return
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.config.text_backbone_model, device=str(self.device))
            self._text_model = model
        except Exception as exc:
            self._warn_fallback(f"text model unavailable: {exc}")
            self._text_model = False

    def _load_clip_model(self) -> None:
        if self._clip_model is not None and self._clip_processor is not None:
            return
        if not self.config.strict_backbone_requirements:
            self._warn_fallback("fallback mode enabled for vision backbone")
            self._clip_model = False
            self._clip_processor = False
            return
        try:
            from transformers import AutoProcessor, CLIPModel

            model = CLIPModel.from_pretrained(self.config.vision_backbone_model).to(self.device)
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            processor = AutoProcessor.from_pretrained(self.config.vision_backbone_model)
            self._clip_model = model
            self._clip_processor = processor
        except Exception as exc:
            self._warn_fallback(f"vision model unavailable: {exc}")
            self._clip_model = False
            self._clip_processor = False

    def _encode_text_with_backbone(self, text: str) -> np.ndarray:
        self._load_text_model()
        if self._text_model is False:
            return _hash_to_dense_vector(text, self.config.semantic_text_dim)
        vector = self._text_model.encode([text], normalize_embeddings=True)
        return _resize_embedding(np.asarray(vector[0], dtype=np.float32), self.config.semantic_text_dim)

    def _download_image(self, url: str) -> Any | None:
        try:
            import requests
            from PIL import Image

            response = requests.get(url, timeout=self.config.media_request_timeout)
            response.raise_for_status()
            return Image.open(BytesIO(response.content)).convert("RGB")
        except Exception:
            return None

    def encode_text(self, text: str) -> list[float]:
        key = f"text::{text}"
        cached = self._cache.get(key)
        if cached is not None:
            return cached.tolist()
        vector = self._encode_text_with_backbone(text)
        self._cache[key] = vector
        return vector.tolist()

    def encode_urls(self, urls: list[str]) -> list[float]:
        domains = [_normalize_url_domain(str(url)) for url in urls if isinstance(url, str) and url.strip()]
        text = " ".join(domains)
        key = f"url::{text}"
        cached = self._cache.get(key)
        if cached is not None:
            return cached.tolist()

        vector = self._encode_text_with_backbone(text)
        vector = _resize_embedding(vector, self.config.semantic_url_dim)
        self._cache[key] = vector
        return vector.tolist()

    def _encode_images(self, urls: list[str], out_dim: int, prefix: str) -> list[float]:
        if not urls:
            return np.zeros((out_dim,), dtype=np.float32).tolist()

        key = f"{prefix}::{'|'.join(urls[:4])}"
        cached = self._cache.get(key)
        if cached is not None:
            return cached.tolist()

        self._load_clip_model()
        if self._clip_model is False or self._clip_processor is False:
            vector = _hash_to_dense_vector(" ".join(urls), out_dim)
            self._cache[key] = vector
            return vector.tolist()

        pil_images = []
        for url in urls[:2]:
            image = self._download_image(url)
            if image is not None:
                pil_images.append(image)
        if not pil_images:
            vector = _hash_to_dense_vector(" ".join(urls), out_dim)
            self._cache[key] = vector
            return vector.tolist()

        with torch.no_grad():
            batch = self._clip_processor(images=pil_images, return_tensors="pt")
            pixel_values = batch["pixel_values"].to(self.device)
            features = self._clip_model.get_image_features(pixel_values=pixel_values)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            vec = features.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        vector = _resize_embedding(vec, out_dim)
        self._cache[key] = vector
        return vector.tolist()

    def encode_image_urls(self, urls: list[str]) -> list[float]:
        return self._encode_images(urls, out_dim=self.config.semantic_vision_dim, prefix="img")

    def encode_video_preview_urls(self, urls: list[str]) -> list[float]:
        return self._encode_images(urls, out_dim=self.config.semantic_vision_dim, prefix="vid")


def _post_text_for_embedding(post: dict[str, Any]) -> str:
    return " ".join(
        [
            str(post.get("text") or ""),
            " ".join([str(tag) for tag in post.get("hashtags") or []]),
            " ".join([str(mention) for mention in post.get("mentions") or []]),
        ]
    ).strip()


def _topic_cluster_from_post(post: dict[str, Any], text_embedding: list[float]) -> str:
    hashtags = [str(tag).lower() for tag in (post.get("hashtags") or []) if str(tag).strip()]
    if hashtags:
        return f"tag:{hashtags[0][:24]}"

    urls = [str(url) for url in (post.get("urls") or []) if str(url).strip()]
    if urls:
        return f"url:{_normalize_url_domain(urls[0])[:24]}"

    text = str(post.get("text") or "").lower()
    words = [tok for tok in TOKEN_PATTERN.findall(text) if len(tok) > 2 and tok not in TOPIC_STOPWORDS]
    if words:
        return f"kw:{words[0][:24]}"

    arr = np.asarray(text_embedding, dtype=np.float32)
    digest = hashlib.md5(arr[: min(32, arr.shape[0])].tobytes(), usedforsecurity=False).hexdigest()
    return f"emb:{int(digest[:6], 16) % 64:02d}"


def _extract_graph_structure_tensors(network_graph: dict[str, Any], max_nodes: int) -> tuple[list[list[float]], list[list[float]], list[float]]:
    max_nodes = max(1, int(max_nodes))
    raw_nodes = network_graph.get("nodes") if isinstance(network_graph, dict) else None
    raw_edges = network_graph.get("edges") if isinstance(network_graph, dict) else None
    nodes = [node for node in (raw_nodes or []) if isinstance(node, dict)]
    edges = [edge for edge in (raw_edges or []) if isinstance(edge, dict)]

    node_by_id: dict[str, dict[str, Any]] = {}
    for node in nodes:
        uid = str(node.get("id") or "").strip()
        if uid:
            node_by_id[uid] = node

    if not node_by_id:
        node_by_id["__target__"] = {"id": "__target__", "kind": "target", "metrics": {}}

    target_candidates = [uid for uid, node in node_by_id.items() if str(node.get("kind") or "").lower() == "target"]
    target_id = target_candidates[0] if target_candidates else sorted(node_by_id.keys())[0]

    def order_key(uid: str) -> tuple[int, str]:
        kind = str(node_by_id[uid].get("kind") or "unknown").lower()
        try:
            kind_idx = GRAPH_KINDS.index(kind)
        except ValueError:
            kind_idx = len(GRAPH_KINDS) - 1
        return (kind_idx, uid)

    ordered_ids = [target_id] + [uid for uid in sorted(node_by_id.keys(), key=order_key) if uid != target_id]
    selected = ordered_ids[:max_nodes]
    index = {uid: i for i, uid in enumerate(selected)}

    in_deg = np.zeros((max_nodes,), dtype=np.float32)
    out_deg = np.zeros((max_nodes,), dtype=np.float32)
    adj = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    for edge in edges:
        src = str(edge.get("source") or "").strip()
        dst = str(edge.get("target") or "").strip()
        if src not in index or dst not in index:
            continue
        s_idx = index[src]
        d_idx = index[dst]
        adj[s_idx, d_idx] = 1.0
        adj[d_idx, s_idx] = 1.0
        out_deg[s_idx] += 1.0
        in_deg[d_idx] += 1.0

    features = np.zeros((max_nodes, GRAPH_NODE_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((max_nodes,), dtype=np.float32)
    for uid, i in index.items():
        node = node_by_id[uid]
        kind = str(node.get("kind") or "unknown").lower()
        if kind not in GRAPH_KINDS:
            kind = "unknown"
        kind_idx = GRAPH_KINDS.index(kind)
        features[i, kind_idx] = 1.0

        metrics = node.get("metrics") if isinstance(node.get("metrics"), dict) else {}
        base = len(GRAPH_KINDS)
        features[i, base + 0] = math.log1p(max(0.0, _safe_float(metrics.get("followers_count"))))
        features[i, base + 1] = math.log1p(max(0.0, _safe_float(metrics.get("following_count"))))
        features[i, base + 2] = math.log1p(max(0.0, _safe_float(metrics.get("tweet_count"))))
        features[i, base + 3] = math.log1p(max(0.0, _safe_float(metrics.get("listed_count"))))
        features[i, base + 4] = math.log1p(max(0.0, float(in_deg[i])))
        features[i, base + 5] = math.log1p(max(0.0, float(out_deg[i])))
        features[i, base + 6] = 1.0 if node.get("verified") else 0.0
        features[i, base + 7] = 1.0 if node.get("protected") else 0.0
        mask[i] = 1.0

    return features.tolist(), adj.tolist(), mask.tolist()


def _extract_growth_sequence_and_summary(
    follower_growth: dict[str, Any],
    max_steps: int,
) -> tuple[list[list[float]], dict[str, float]]:
    snapshots = follower_growth.get("snapshots") if isinstance(follower_growth, dict) else None
    if not isinstance(snapshots, list):
        snapshots = []

    parsed: list[tuple[datetime, dict[str, Any]]] = []
    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        ts = _parse_iso_ts(snap.get("collected_at_utc"))
        if ts is None:
            continue
        parsed.append((ts, snap))

    parsed.sort(key=lambda item: item[0])
    parsed = parsed[-max_steps:]

    seq: list[list[float]] = []
    prev_ts: datetime | None = None
    prev_followers: float | None = None
    prev_tweets: float | None = None

    for ts, snap in parsed:
        followers = _safe_float(snap.get("followers_count"))
        following = _safe_float(snap.get("following_count"))
        tweets = _safe_float(snap.get("tweet_count"))
        listed = _safe_float(snap.get("listed_count"))

        if prev_ts is not None:
            delta_hours = max(1e-6, (ts - prev_ts).total_seconds() / 3600.0)
            delta_followers_per_h = (followers - (prev_followers or 0.0)) / delta_hours
            delta_tweets_per_h = (tweets - (prev_tweets or 0.0)) / delta_hours
        else:
            delta_hours = 0.0
            delta_followers_per_h = 0.0
            delta_tweets_per_h = 0.0

        seq.append(
            [
                math.log1p(max(0.0, followers)),
                math.log1p(max(0.0, following)),
                math.log1p(max(0.0, tweets)),
                math.log1p(max(0.0, listed)),
                delta_followers_per_h,
                delta_tweets_per_h,
            ]
        )

        prev_ts = ts
        prev_followers = followers
        prev_tweets = tweets

    if seq:
        latest = seq[-1]
        summary = {
            "growth_snapshot_count": float(len(seq)),
            "growth_followers_log_latest": latest[0],
            "growth_following_log_latest": latest[1],
            "growth_tweets_log_latest": latest[2],
            "growth_listed_log_latest": latest[3],
            "growth_followers_per_hour_latest": latest[4],
            "growth_tweets_per_hour_latest": latest[5],
        }
    else:
        summary = {
            "growth_snapshot_count": 0.0,
            "growth_followers_log_latest": 0.0,
            "growth_following_log_latest": 0.0,
            "growth_tweets_log_latest": 0.0,
            "growth_listed_log_latest": 0.0,
            "growth_followers_per_hour_latest": 0.0,
            "growth_tweets_per_hour_latest": 0.0,
        }

    return seq, summary


def _select_snapshot_at_or_after(
    sorted_snapshots: list[SnapshotRecord],
    horizon_hours: float,
    max_lag_hours: float | None,
) -> SnapshotRecord | None:
    for snapshot in sorted_snapshots:
        if snapshot.age_hours < horizon_hours:
            continue
        if max_lag_hours is not None and (snapshot.age_hours - horizon_hours) > max_lag_hours:
            return None
        return snapshot
    return None


def _select_snapshot_at_or_before(
    sorted_snapshots: list[SnapshotRecord],
    horizon_hours: float,
    *,
    strict_before: bool = False,
) -> SnapshotRecord | None:
    candidate: SnapshotRecord | None = None
    for snapshot in sorted_snapshots:
        if (snapshot.age_hours < horizon_hours) if strict_before else (snapshot.age_hours <= horizon_hours):
            candidate = snapshot
        else:
            break
    return candidate


def _build_horizon_values(
    snapshots: list[SnapshotRecord],
    horizons: list[float],
    metric_key: str,
    max_lag_hours: float | None,
) -> list[float | None]:
    values: list[float | None] = []
    for horizon in horizons:
        snap = _select_snapshot_at_or_after(snapshots, horizon, max_lag_hours)
        if snap is None:
            values.append(None)
            continue
        values.append(_safe_float(snap.metrics.get(metric_key), default=0.0))
    return values


def _increments_from_cumulative(cumulative: list[float | None]) -> tuple[list[float], list[float]]:
    # Segment i is valid iff both endpoints (v_{i-1}, v_i) are observed.
    deltas: list[float] = []
    mask: list[float] = []
    prev_value: float | None = 0.0

    for value in cumulative:
        if value is None or prev_value is None:
            deltas.append(0.0)
            mask.append(0.0)
        else:
            current = float(value)
            delta = max(0.0, current - prev_value)
            deltas.append(math.log1p(delta))
            mask.append(1.0)

        prev_value = float(value) if value is not None else None

    return deltas, mask


def _cumulative_log_values(cumulative: list[float | None]) -> tuple[list[float], list[float]]:
    y: list[float] = []
    mask: list[float] = []
    for value in cumulative:
        if value is None:
            y.append(0.0)
            mask.append(0.0)
            continue
        y.append(math.log1p(max(0.0, float(value))))
        mask.append(1.0)
    return y, mask


def _apply_nowcast_mask(horizons: list[float], live_offset_hours: float | None, mask: list[float]) -> list[float]:
    if live_offset_hours is None:
        return mask
    result = list(mask)
    start = 0.0
    for i, end in enumerate(horizons):
        # Strict leakage control: only predict segments whose start is after
        # the live feature cutoff.
        if start <= live_offset_hours:
            result[i] = 0.0
        start = end
    return result


def build_examples_from_harvest(config: TrainingConfig) -> list[TrajectoryExample]:
    data_path = Path(config.data_dir).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_path}")

    horizons = parse_horizon_hours(config.horizons)
    snapshot_by_post: dict[tuple[str, str], list[SnapshotRecord]] = defaultdict(list)
    semantic_backbones = SemanticBackboneSuite(config)
    content_embedding_cache: dict[str, tuple[list[float], list[float], list[float], list[float], str]] = {}
    graph_tensor_cache: dict[str, tuple[list[list[float]], list[list[float]], list[float]]] = {}

    json_files = sorted(data_path.rglob("*.json"))
    if config.max_files is not None:
        json_files = json_files[: config.max_files]

    for file_path in json_files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if "posts" not in payload or "harvest_meta" not in payload:
            continue

        collected_at = _parse_iso_ts((payload.get("harvest_meta") or {}).get("collected_at_utc"))
        if collected_at is None:
            continue

        profile_features = payload.get("profile_features") or {}
        history_features = payload.get("history_features") or {}
        network_graph = ((payload.get("network") or {}).get("graph") or {})
        follower_growth = payload.get("follower_growth") or {}

        author_block = _extract_author_features(profile_features)
        history_block = _extract_history_features(history_features)
        growth_sequence, growth_summary = _extract_growth_sequence_and_summary(
            follower_growth=follower_growth,
            max_steps=config.max_growth_steps,
        )

        user_id = str(profile_features.get("user_id") or "")
        username = str(profile_features.get("username") or "")
        if not user_id:
            continue

        graph_cache_key = (
            f"{user_id}|{_safe_float(network_graph.get('node_count'))}|"
            f"{_safe_float(network_graph.get('edge_count'))}|{config.max_graph_nodes}"
        )
        if graph_cache_key not in graph_tensor_cache:
            graph_tensor_cache[graph_cache_key] = _extract_graph_structure_tensors(
                network_graph=network_graph,
                max_nodes=config.max_graph_nodes,
            )
        graph_nodes, graph_adj, graph_mask = graph_tensor_cache[graph_cache_key]

        for post in payload.get("posts", []):
            post_id = str(post.get("id") or "")
            created_at = _parse_iso_ts(post.get("created_at"))
            if not post_id or created_at is None:
                continue
            if created_at > collected_at:
                continue

            age_hours = (collected_at - created_at).total_seconds() / 3600.0
            if age_hours < 0:
                continue

            metrics = post.get("metrics") or {}
            metric_values = {
                "impression_count": _safe_float(metrics.get("impression_count")),
                "like_count": _safe_float(metrics.get("like_count")),
                "retweet_count": _safe_float(metrics.get("retweet_count")),
                "reply_count": _safe_float(metrics.get("reply_count")),
                "quote_count": _safe_float(metrics.get("quote_count")),
                "bookmark_count": _safe_float(metrics.get("bookmark_count")),
            }

            post_text = _post_text_for_embedding(post)
            image_urls = [str(url) for url in (post.get("image_urls") or []) if str(url).strip()]
            video_urls = [str(url) for url in (post.get("video_preview_urls") or []) if str(url).strip()]
            url_list = [str(url) for url in (post.get("urls") or []) if str(url).strip()]
            content_cache_key = hashlib.md5(
                json.dumps(
                    {
                        "text": post_text,
                        "images": image_urls[:4],
                        "videos": video_urls[:4],
                        "urls": url_list[:8],
                    },
                    sort_keys=True,
                    ensure_ascii=True,
                ).encode("utf-8"),
                usedforsecurity=False,
            ).hexdigest()
            cached_content = content_embedding_cache.get(content_cache_key)
            if cached_content is None:
                text_embedding = semantic_backbones.encode_text(post_text)
                image_embedding = semantic_backbones.encode_image_urls(image_urls)
                video_embedding = semantic_backbones.encode_video_preview_urls(video_urls)
                url_embedding = semantic_backbones.encode_urls(url_list)
                topic_cluster = _topic_cluster_from_post(post, text_embedding)
                cached_content = (
                    text_embedding,
                    image_embedding,
                    video_embedding,
                    url_embedding,
                    topic_cluster,
                )
                content_embedding_cache[content_cache_key] = cached_content
            text_embedding, image_embedding, video_embedding, url_embedding, topic_cluster = cached_content

            snapshot_by_post[(user_id, post_id)].append(
                SnapshotRecord(
                    user_id=user_id,
                    username=username,
                    post_id=post_id,
                    created_at=created_at,
                    collected_at=collected_at,
                    age_hours=age_hours,
                    lang=str(post.get("lang") or "").lower(),
                    metrics=metric_values,
                    topic_cluster=topic_cluster,
                    text_embedding=list(text_embedding),
                    image_embedding=list(image_embedding),
                    video_embedding=list(video_embedding),
                    url_embedding=list(url_embedding),
                    postctx_features=_extract_post_context_features(post, created_at),
                    author_features=author_block,
                    history_features=history_block,
                    graph_nodes=[list(row) for row in graph_nodes],
                    graph_adj=[list(row) for row in graph_adj],
                    graph_mask=list(graph_mask),
                    growth_summary_features=growth_summary,
                    growth_sequence=growth_sequence,
                )
            )

    examples: list[TrajectoryExample] = []
    aux_keys = list(DEFAULT_AUX_METRICS)

    for (_, _), snapshots in snapshot_by_post.items():
        snapshots = sorted(snapshots, key=lambda item: item.age_hours)
        if not snapshots:
            continue

        earliest = snapshots[0]

        cumulative_target = _build_horizon_values(
            snapshots=snapshots,
            horizons=horizons,
            metric_key=config.target_metric,
            max_lag_hours=config.max_horizon_lag_hours,
        )
        d_target, d_mask = _increments_from_cumulative(cumulative_target)
        if config.mode == "nowcast":
            d_mask = _apply_nowcast_mask(horizons, config.live_offset_hours, d_mask)

        if sum(d_mask) <= 0:
            continue

        y_target, y_mask = _cumulative_log_values(cumulative_target)

        eng_target_matrix: list[list[float]] = []
        for aux_key in aux_keys:
            cumulative_aux = _build_horizon_values(
                snapshots=snapshots,
                horizons=horizons,
                metric_key=aux_key,
                max_lag_hours=config.max_horizon_lag_hours,
            )
            aux_delta, _ = _increments_from_cumulative(cumulative_aux)
            eng_target_matrix.append(aux_delta)

        # [horizon, metric]
        eng_target = [[eng_target_matrix[k][h] for k in range(len(aux_keys))] for h in range(len(horizons))]

        eff_target: list[float] = []
        for h in range(len(horizons)):
            engagement_delta_sum = 0.0
            for k in range(len(aux_keys)):
                engagement_delta_sum += max(0.0, math.expm1(eng_target[h][k]))
            impression_delta = max(0.0, math.expm1(d_target[h]))
            eff_target.append(math.log1p(engagement_delta_sum) - math.log1p(impression_delta))

        postctx = dict(earliest.postctx_features)
        if config.mode == "nowcast" and config.live_offset_hours is not None:
            live_snapshot = _select_snapshot_at_or_before(
                snapshots,
                config.live_offset_hours,
                strict_before=True,
            )
            if live_snapshot:
                postctx["live_observed"] = 1.0
                postctx["live_impression_log"] = math.log1p(live_snapshot.metrics.get("impression_count", 0.0))
                postctx["live_like_log"] = math.log1p(live_snapshot.metrics.get("like_count", 0.0))
                postctx["live_retweet_log"] = math.log1p(live_snapshot.metrics.get("retweet_count", 0.0))
                postctx["live_reply_log"] = math.log1p(live_snapshot.metrics.get("reply_count", 0.0))
                postctx["live_quote_log"] = math.log1p(live_snapshot.metrics.get("quote_count", 0.0))
                postctx["live_bookmark_log"] = math.log1p(live_snapshot.metrics.get("bookmark_count", 0.0))
            else:
                postctx["live_observed"] = 0.0
                postctx["live_impression_log"] = 0.0
                postctx["live_like_log"] = 0.0
                postctx["live_retweet_log"] = 0.0
                postctx["live_reply_log"] = 0.0
                postctx["live_quote_log"] = 0.0
                postctx["live_bookmark_log"] = 0.0

        followers_count = math.expm1(earliest.author_features.get("followers_log", 0.0))
        community_key = f"{_bucket_followers(followers_count)}|{earliest.lang or 'unknown'}|{earliest.topic_cluster}"

        examples.append(
            TrajectoryExample(
                user_id=earliest.user_id,
                username=earliest.username,
                post_id=earliest.post_id,
                created_at=earliest.created_at,
                lang=earliest.lang,
                topic_cluster=earliest.topic_cluster,
                community_key=community_key,
                followers_count=followers_count,
                text_embedding=list(earliest.text_embedding),
                image_embedding=list(earliest.image_embedding),
                video_embedding=list(earliest.video_embedding),
                url_embedding=list(earliest.url_embedding),
                postctx_features=postctx,
                author_features=dict(earliest.author_features),
                history_features=dict(earliest.history_features),
                graph_nodes=[list(row) for row in earliest.graph_nodes],
                graph_adj=[list(row) for row in earliest.graph_adj],
                graph_mask=list(earliest.graph_mask),
                growth_summary_features=dict(earliest.growth_summary_features),
                growth_sequence=[list(step) for step in earliest.growth_sequence],
                d_target=d_target,
                d_mask=d_mask,
                y_target=y_target,
                y_mask=y_mask,
                eng_target=eng_target,
                eff_target=eff_target,
            )
        )

    return examples


def _split_by_time(examples: list[TrajectoryExample], train_frac: float, val_frac: float) -> tuple[list[int], list[int], list[int]]:
    ordered = sorted(enumerate(examples), key=lambda item: item[1].created_at)
    indices = [idx for idx, _ in ordered]

    n = len(indices)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    return train_idx, val_idx, test_idx


def _collect_feature_names(examples: list[TrajectoryExample], field: str) -> list[str]:
    names: set[str] = set()
    for ex in examples:
        names.update(getattr(ex, field).keys())
    return sorted(names)


def _matrix_from_examples(examples: list[TrajectoryExample], indices: list[int], field: str, names: list[str]) -> np.ndarray:
    matrix = np.zeros((len(indices), len(names)), dtype=np.float32)
    for row, idx in enumerate(indices):
        record = getattr(examples[idx], field)
        for col, name in enumerate(names):
            matrix[row, col] = float(record.get(name, 0.0))
    return matrix


def _build_user_index(examples: list[TrajectoryExample], train_indices: list[int]) -> dict[str, int]:
    users = sorted({examples[idx].user_id for idx in train_indices})
    mapping = {"__unknown__": 0}
    for i, user_id in enumerate(users, start=1):
        mapping[user_id] = i
    return mapping


def _growth_tensor_from_examples(examples: list[TrajectoryExample], indices: list[int], max_steps: int) -> tuple[np.ndarray, np.ndarray]:
    dim = 6
    values = np.zeros((len(indices), max_steps, dim), dtype=np.float32)
    lengths = np.zeros((len(indices),), dtype=np.int64)

    for row, idx in enumerate(indices):
        seq = examples[idx].growth_sequence[-max_steps:]
        length = min(len(seq), max_steps)
        lengths[row] = length
        if length == 0:
            continue
        start = max_steps - length
        values[row, start:max_steps, :] = np.asarray(seq[-length:], dtype=np.float32)

    return values, lengths


def _prepare_split(
    name: str,
    examples: list[TrajectoryExample],
    indices: list[int],
    postctx_names: list[str],
    author_names: list[str],
    history_names: list[str],
    growth_summary_names: list[str],
    user_to_idx: dict[str, int],
    max_growth_steps: int,
    aux_metric_count: int,
) -> PreparedSplit:
    text_embedding = np.asarray([examples[idx].text_embedding for idx in indices], dtype=np.float32)
    image_embedding = np.asarray([examples[idx].image_embedding for idx in indices], dtype=np.float32)
    video_embedding = np.asarray([examples[idx].video_embedding for idx in indices], dtype=np.float32)
    url_embedding = np.asarray([examples[idx].url_embedding for idx in indices], dtype=np.float32)

    postctx = _matrix_from_examples(examples, indices, "postctx_features", postctx_names)
    author = _matrix_from_examples(examples, indices, "author_features", author_names)
    history = _matrix_from_examples(examples, indices, "history_features", history_names)
    graph_nodes = np.asarray([examples[idx].graph_nodes for idx in indices], dtype=np.float32)
    graph_adj = np.asarray([examples[idx].graph_adj for idx in indices], dtype=np.float32)
    graph_mask = np.asarray([examples[idx].graph_mask for idx in indices], dtype=np.float32)
    growth_summary = _matrix_from_examples(examples, indices, "growth_summary_features", growth_summary_names)

    growth_seq, growth_len = _growth_tensor_from_examples(examples, indices, max_growth_steps)

    user_idx = np.zeros((len(indices),), dtype=np.int64)
    d_target: list[list[float]] = []
    d_mask: list[list[float]] = []
    y_target: list[list[float]] = []
    y_mask: list[list[float]] = []
    eng_target: list[list[list[float]]] = []
    eff_target: list[list[float]] = []
    user_id: list[str] = []
    community_key: list[str] = []
    topic_cluster: list[str] = []
    followers_count: list[float] = []
    created_at: list[datetime] = []

    for row, idx in enumerate(indices):
        ex = examples[idx]
        user_idx[row] = user_to_idx.get(ex.user_id, 0)
        d_target.append(ex.d_target)
        d_mask.append(ex.d_mask)
        y_target.append(ex.y_target)
        y_mask.append(ex.y_mask)
        eng_target.append(ex.eng_target)
        eff_target.append(ex.eff_target)
        user_id.append(ex.user_id)
        community_key.append(ex.community_key)
        topic_cluster.append(ex.topic_cluster)
        followers_count.append(ex.followers_count)
        created_at.append(ex.created_at)

    return PreparedSplit(
        name=name,
        text_embedding=text_embedding,
        image_embedding=image_embedding,
        video_embedding=video_embedding,
        url_embedding=url_embedding,
        postctx=postctx,
        author=author,
        history=history,
        graph_nodes=graph_nodes,
        graph_adj=graph_adj,
        graph_mask=graph_mask,
        growth_summary=growth_summary,
        growth_seq=growth_seq,
        growth_len=growth_len,
        user_idx=user_idx,
        d_target=np.asarray(d_target, dtype=np.float32),
        d_mask=np.asarray(d_mask, dtype=np.float32),
        y_target=np.asarray(y_target, dtype=np.float32),
        y_mask=np.asarray(y_mask, dtype=np.float32),
        eng_target=np.asarray(eng_target, dtype=np.float32).reshape(len(indices), -1, aux_metric_count),
        eff_target=np.asarray(eff_target, dtype=np.float32),
        user_id=user_id,
        community_key=community_key,
        topic_cluster=topic_cluster,
        postctx_names=list(postctx_names),
        followers_count=np.asarray(followers_count, dtype=np.float32),
        created_at=created_at,
    )


def _subset_split(split: PreparedSplit, name: str, indices: list[int]) -> PreparedSplit:
    return PreparedSplit(
        name=name,
        text_embedding=split.text_embedding[indices],
        image_embedding=split.image_embedding[indices],
        video_embedding=split.video_embedding[indices],
        url_embedding=split.url_embedding[indices],
        postctx=split.postctx[indices],
        author=split.author[indices],
        history=split.history[indices],
        graph_nodes=split.graph_nodes[indices],
        graph_adj=split.graph_adj[indices],
        graph_mask=split.graph_mask[indices],
        growth_summary=split.growth_summary[indices],
        growth_seq=split.growth_seq[indices],
        growth_len=split.growth_len[indices],
        user_idx=split.user_idx[indices],
        d_target=split.d_target[indices],
        d_mask=split.d_mask[indices],
        y_target=split.y_target[indices],
        y_mask=split.y_mask[indices],
        eng_target=split.eng_target[indices],
        eff_target=split.eff_target[indices],
        user_id=[split.user_id[i] for i in indices],
        community_key=[split.community_key[i] for i in indices],
        topic_cluster=[split.topic_cluster[i] for i in indices],
        postctx_names=list(split.postctx_names),
        followers_count=split.followers_count[indices],
        created_at=[split.created_at[i] for i in indices],
    )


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
