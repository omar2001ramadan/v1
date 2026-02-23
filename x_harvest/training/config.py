from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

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
