from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backblaze import BackblazeUploader
from .config import BackblazeConfig, HarvestFilterConfig, ProxyConfig
from .features import (
    compute_history_features,
    compute_network_graph,
    compute_profile_features,
    normalize_network_user,
    normalize_post,
)
from .scraper_adapter import apply_post_filters, build_follower_growth_series
from .scraper_web_client import ScraperWebClient


class ScraperWebPipeline:
    def __init__(
        self,
        *,
        backblaze: BackblazeConfig | None,
        proxy_cfg: ProxyConfig,
        accounts_config_file: str,
        user_by_screen_name_url: str,
        user_tweets_url: str,
        followers_url: str,
        following_url: str,
        likes_url: str,
        bookmarks_url: str,
        timeout_seconds: float = 15.0,
        max_retries: int = 4,
    ):
        self.client = ScraperWebClient(
            accounts_config_file=accounts_config_file,
            proxy_cfg=proxy_cfg,
            user_by_screen_name_url=user_by_screen_name_url,
            user_tweets_url=user_tweets_url,
            followers_url=followers_url,
            following_url=following_url,
            likes_url=likes_url,
            bookmarks_url=bookmarks_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self.proxy_enabled = bool(proxy_cfg.enabled and proxy_cfg.proxy_url)
        self.uploader = BackblazeUploader(backblaze) if backblaze else None
        self.b2_prefix = backblaze.prefix if backblaze else "x-harvest"

    def _build_follower_history(
        self,
        *,
        username: str,
        user_id: str,
        current_snapshot: dict[str, Any],
        dry_run: bool,
    ) -> tuple[str | None, dict[str, Any]]:
        history_key = f"{self.b2_prefix}/_metrics/{username}_followers_history.json"
        if dry_run:
            return None, {"username": username, "user_id": user_id, "snapshots": [current_snapshot]}
        if not self.uploader:
            raise RuntimeError("Backblaze configuration is required when dry_run is false.")

        existing = self.uploader.download_json(history_key)
        if existing is None:
            snapshots = [current_snapshot]
        elif isinstance(existing, dict) and isinstance(existing.get("snapshots"), list):
            snapshots = [snap for snap in existing["snapshots"] if isinstance(snap, dict)] + [current_snapshot]
        else:
            raise RuntimeError(
                "Follower history payload is invalid in Backblaze: expected object with list 'snapshots' "
                f"for key={history_key}"
            )

        deduped: dict[str, dict[str, Any]] = {}
        for snap in snapshots:
            ts = snap.get("collected_at_utc")
            if isinstance(ts, str) and ts:
                deduped[ts] = snap

        ordered = sorted(deduped.values(), key=lambda snap: str(snap.get("collected_at_utc", "")))
        payload = {"username": username, "user_id": user_id, "snapshots": ordered}
        self.uploader.upload_json(history_key, payload)
        return history_key, payload

    def run_for_user(
        self,
        *,
        username: str,
        max_posts: int,
        max_followers: int,
        max_following: int,
        max_liked_posts: int,
        max_bookmarks: int,
        filters: HarvestFilterConfig,
        local_output_dir: str | None,
        dry_run: bool,
    ) -> dict[str, Any]:
        target = username.strip().lstrip("@").lower()
        if not target:
            raise RuntimeError("Username cannot be empty.")

        profile = self.client.get_user_by_username(target)
        user_id = str(profile.get("id") or "").strip()
        if not user_id:
            raise RuntimeError(f"Resolved profile for username={target} is missing id.")

        tweets_raw, tweets_media_map = self.client.get_user_tweets(user_id, max_posts=max(0, int(max_posts)))
        normalized_posts_raw = [normalize_post(post, tweets_media_map) for post in tweets_raw]
        posts_filtered, post_drop_reasons = apply_post_filters(normalized_posts_raw, filters)
        if not posts_filtered:
            raise RuntimeError(
                f"No posts left after filtering for username={target}. "
                f"drop_reasons={post_drop_reasons}"
            )

        followers_raw: list[dict[str, Any]] = []
        following_raw: list[dict[str, Any]] = []
        liked_raw: list[dict[str, Any]] = []
        liked_media_map: dict[str, dict[str, Any]] = {}
        bookmarks_raw: list[dict[str, Any]] = []
        bookmarks_media_map: dict[str, dict[str, Any]] = {}

        if max_followers > 0:
            followers_raw = self.client.get_user_followers(user_id, max_users=max_followers)
        if max_following > 0:
            following_raw = self.client.get_user_following(user_id, max_users=max_following)
        if max_liked_posts > 0:
            liked_raw, liked_media_map = self.client.get_user_liked_tweets(user_id, max_posts=max_liked_posts)
        if max_bookmarks > 0:
            bookmarks_raw, bookmarks_media_map = self.client.get_user_bookmarks(user_id, max_posts=max_bookmarks)

        followers = [normalize_network_user(user) for user in followers_raw]
        following = [normalize_network_user(user) for user in following_raw]
        network_graph = compute_network_graph(profile, followers, following)

        liked_posts_raw = [normalize_post(post, liked_media_map) for post in liked_raw]
        bookmarked_posts_raw = [normalize_post(post, bookmarks_media_map) for post in bookmarks_raw]
        liked_posts, liked_drop_reasons = apply_post_filters(liked_posts_raw, filters)
        bookmarked_posts, bookmarked_drop_reasons = apply_post_filters(bookmarked_posts_raw, filters)

        profile_features = compute_profile_features(profile)
        history_features = compute_history_features(posts_filtered)

        collected_at = datetime.now(timezone.utc).isoformat()
        current_snapshot = {
            "collected_at_utc": collected_at,
            "followers_count": profile_features.get("followers_count"),
            "following_count": profile_features.get("following_count"),
            "tweet_count": profile_features.get("tweet_count"),
            "listed_count": profile_features.get("listed_count"),
        }
        follower_history_key, follower_history_doc = self._build_follower_history(
            username=target,
            user_id=user_id,
            current_snapshot=current_snapshot,
            dry_run=dry_run,
        )
        follower_growth_series = build_follower_growth_series(follower_history_doc.get("snapshots", []))

        document = {
            "harvest_meta": {
                "source": "x_scraper_web_graphql",
                "collected_at_utc": collected_at,
                "proxy_enabled": self.proxy_enabled,
                "max_posts_requested": max_posts,
                "max_followers_requested": max_followers,
                "max_following_requested": max_following,
                "max_liked_posts_requested": max_liked_posts,
                "max_bookmarks_requested": max_bookmarks,
                "posts_collected_raw": len(normalized_posts_raw),
                "posts_collected": len(posts_filtered),
                "followers_collected": len(followers),
                "following_collected": len(following),
                "liked_posts_collected_raw": len(liked_posts_raw),
                "liked_posts_collected": len(liked_posts),
                "bookmarks_collected_raw": len(bookmarked_posts_raw),
                "bookmarks_collected": len(bookmarked_posts),
                "filter_config": filters.as_dict(),
                "filter_drop_reasons": {
                    "posts": post_drop_reasons,
                    "liked_posts": liked_drop_reasons,
                    "bookmarked_posts": bookmarked_drop_reasons,
                },
            },
            "profile_raw": profile,
            "profile_features": profile_features,
            "history_features": history_features,
            "network": {
                "followers": followers,
                "following": following,
                "graph": network_graph,
            },
            "liked_posts": liked_posts,
            "bookmarked_posts": bookmarked_posts,
            "follower_growth": {
                "history_key": follower_history_key,
                "snapshots": follower_history_doc.get("snapshots", []),
                "series": follower_growth_series,
            },
            "posts": posts_filtered,
        }

        b2_key = None
        if not dry_run:
            if not self.uploader:
                raise RuntimeError("Backblaze configuration is required when dry_run is false.")
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            b2_key = f"{self.b2_prefix}/{day}/{target}_{ts}.json"
            self.uploader.upload_json(b2_key, document)

        local_path = None
        if local_output_dir:
            out_dir = Path(local_output_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            local_path = out_dir / f"{target}.json"
            local_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "username": target,
            "user_id": user_id,
            "posts_collected": len(posts_filtered),
            "posts_collected_raw": len(normalized_posts_raw),
            "followers_collected": len(followers),
            "following_collected": len(following),
            "liked_posts_collected": len(liked_posts),
            "liked_posts_collected_raw": len(liked_posts_raw),
            "bookmarks_collected": len(bookmarked_posts),
            "bookmarks_collected_raw": len(bookmarked_posts_raw),
            "b2_key": b2_key,
            "follower_history_key": follower_history_key,
            "local_path": str(local_path) if local_path else None,
            "followers_count": profile_features.get("followers_count"),
            "following_count": profile_features.get("following_count"),
            "account_age_days": profile_features.get("account_age_days"),
            "posts_last_30d": history_features.get("posts_last_30d"),
            "posts_per_day_over_span": history_features.get("posts_per_day_over_span"),
        }
