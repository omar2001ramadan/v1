from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import (
    DEFAULT_AUX_METRICS,
    GRAPH_KINDS,
    GRAPH_NODE_FEATURE_DIM,
    TOKEN_PATTERN,
    TOPIC_STOPWORDS,
    PreparedSplit,
    SnapshotRecord,
    TrajectoryExample,
    TrainingConfig,
    _bucket_followers,
    _normalize_url_domain,
    _parse_iso_ts,
    _safe_float,
    parse_horizon_hours,
)

class SemanticBackboneSuite:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = _resolve_backbone_device(config.backbone_device)
        self._text_model: Any = None
        self._clip_model: Any = None
        self._clip_processor: Any = None
        self._cache: dict[str, np.ndarray] = {}

    def _raise_backbone_error(self, reason: str) -> None:
        raise RuntimeError(
            "Open-weight semantic backbone requirement failed. "
            f"No fallback path is enabled. reason={reason}"
        )

    def _load_text_model(self) -> None:
        if self._text_model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.config.text_backbone_model, device=str(self.device))
            self._text_model = model
        except Exception as exc:
            self._raise_backbone_error(
                f"text model unavailable: model={self.config.text_backbone_model} error={exc}"
            )

    def _load_clip_model(self) -> None:
        if self._clip_model is not None and self._clip_processor is not None:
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
            self._raise_backbone_error(
                f"vision model unavailable: model={self.config.vision_backbone_model} error={exc}"
            )

    def _encode_text_with_backbone(self, text: str) -> np.ndarray:
        self._load_text_model()
        vector = self._text_model.encode([text], normalize_embeddings=True)
        return _resize_embedding(np.asarray(vector[0], dtype=np.float32), self.config.semantic_text_dim)

    def _download_image(self, url: str) -> Any:
        try:
            import requests
            from PIL import Image

            response = requests.get(url, timeout=self.config.media_request_timeout)
            response.raise_for_status()
            return Image.open(BytesIO(response.content)).convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                "Unable to compute vision embedding: media download/parse failed "
                f"for url={url} error={exc}"
            ) from exc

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

        pil_images = []
        for url in urls[:2]:
            image = self._download_image(url)
            pil_images.append(image)
        if not pil_images:
            raise RuntimeError(
                "Unable to compute vision embedding: all candidate media downloads failed. "
                f"urls={urls[:2]}"
            )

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


def _profile_features_as_of(
    profile_features: dict[str, Any],
    follower_growth: dict[str, Any],
    as_of: datetime,
    *,
    strict: bool,
) -> dict[str, Any]:
    # Reconstruct profile counts as-of post time using historical snapshots.
    # In strict mode, if no snapshot exists at/before t0, avoid using future counts.
    out = dict(profile_features)
    snapshots = follower_growth.get("snapshots") if isinstance(follower_growth, dict) else None

    best_snapshot: dict[str, Any] | None = None
    best_ts: datetime | None = None
    if isinstance(snapshots, list):
        for snap in snapshots:
            if not isinstance(snap, dict):
                continue
            ts = _parse_iso_ts(snap.get("collected_at_utc"))
            if ts is None or ts > as_of:
                continue
            if best_ts is None or ts > best_ts:
                best_ts = ts
                best_snapshot = snap

    if best_snapshot is not None:
        out["followers_count"] = _safe_float(best_snapshot.get("followers_count"))
        out["following_count"] = _safe_float(best_snapshot.get("following_count"))
        out["tweet_count"] = _safe_float(best_snapshot.get("tweet_count"))
        out["listed_count"] = _safe_float(best_snapshot.get("listed_count"))
    elif strict:
        raise RuntimeError(
            "Strict pre-post feature reconstruction failed: no follower_growth snapshot "
            "exists at or before post creation time."
        )

    created_ts = _parse_iso_ts(profile_features.get("created_at"))
    if created_ts is not None:
        age_days = (as_of - created_ts).total_seconds() / 86400.0
        out["account_age_days"] = max(0.0, age_days)

    return out


def _compute_history_features_as_of(posts: list[dict[str, Any]], as_of: datetime) -> dict[str, Any]:
    # Strictly historical: only posts created before the target post timestamp.
    eligible: list[tuple[datetime, dict[str, Any]]] = []
    for post in posts:
        ts = _parse_iso_ts(post.get("created_at"))
        if ts is None or ts >= as_of:
            continue
        eligible.append((ts, post))

    eligible.sort(key=lambda item: item[0])
    timestamps = [ts for ts, _ in eligible]
    count = len(eligible)

    oldest = timestamps[0] if timestamps else None
    newest = timestamps[-1] if timestamps else None
    span_days = ((newest - oldest).total_seconds() / 86400.0) if oldest and newest else 0.0
    active_days = len({ts.date().isoformat() for ts in timestamps})

    last_7d = 0
    last_30d = 0
    last_90d = 0
    total_likes = 0.0
    total_retweets = 0.0
    total_replies = 0.0
    total_quotes = 0.0
    total_bookmarks = 0.0
    total_impressions = 0.0
    with_images = 0
    with_video = 0
    with_urls = 0

    for ts, post in eligible:
        age_days = (as_of - ts).days
        if age_days <= 7:
            last_7d += 1
        if age_days <= 30:
            last_30d += 1
        if age_days <= 90:
            last_90d += 1

        # Do not use harvested engagement metrics here. They are observed at
        # collection time and may include post-t0 information relative to the
        # target post, which would leak future signal in strict pre-post mode.
        total_likes += 0.0
        total_retweets += 0.0
        total_replies += 0.0
        total_quotes += 0.0
        total_bookmarks += 0.0
        total_impressions += 0.0

        if post.get("image_urls"):
            with_images += 1
        if post.get("video_preview_urls"):
            with_video += 1
        if post.get("urls"):
            with_urls += 1

    intervals_hours: list[float] = []
    for i in range(1, len(timestamps)):
        delta = timestamps[i] - timestamps[i - 1]
        intervals_hours.append(delta.total_seconds() / 3600.0)
    avg_interval_hours = (sum(intervals_hours) / len(intervals_hours)) if intervals_hours else 0.0

    posts_per_day_over_span = (float(count) / span_days) if count and span_days > 0 else 0.0
    posts_per_active_day = (float(count) / float(active_days)) if count and active_days > 0 else 0.0

    return {
        "posts_analyzed": count,
        "span_days": span_days,
        "active_days": active_days,
        "posts_per_day_over_span": posts_per_day_over_span,
        "posts_per_active_day": posts_per_active_day,
        "avg_interval_hours": avg_interval_hours,
        "posts_last_7d": last_7d,
        "posts_last_30d": last_30d,
        "posts_last_90d": last_90d,
        "engagement_avg_per_post": {
            "likes": (total_likes / count) if count else 0.0,
            "retweets": (total_retweets / count) if count else 0.0,
            "replies": (total_replies / count) if count else 0.0,
            "quotes": (total_quotes / count) if count else 0.0,
            "bookmarks": (total_bookmarks / count) if count else 0.0,
            "impressions": (total_impressions / count) if count else 0.0,
        },
        "content_mix": {
            "image_rate": (with_images / count) if count else 0.0,
            "video_rate": (with_video / count) if count else 0.0,
            "url_rate": (with_urls / count) if count else 0.0,
        },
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
        if start < live_offset_hours:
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

        payload_posts = payload.get("posts", [])
        if not isinstance(payload_posts, list):
            payload_posts = []

        for post in payload_posts:
            post_id = str(post.get("id") or "")
            created_at = _parse_iso_ts(post.get("created_at"))
            if not post_id or created_at is None:
                continue
            if created_at > collected_at:
                continue

            age_hours = (collected_at - created_at).total_seconds() / 3600.0
            if age_hours < 0:
                continue

            strict_prepost = config.mode == "prepost"
            profile_asof = _profile_features_as_of(
                profile_features=profile_features,
                follower_growth=follower_growth,
                as_of=created_at,
                strict=strict_prepost,
            )
            author_block = _extract_author_features(profile_asof)

            if strict_prepost:
                history_raw = _compute_history_features_as_of(payload_posts, created_at)
                history_block = _extract_history_features(history_raw)
            else:
                history_block = _extract_history_features(history_features)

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
