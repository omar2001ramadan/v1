from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from .backblaze import BackblazeUploader
from .config import AppConfig
from .features import (
    compute_history_features,
    compute_network_graph,
    compute_profile_features,
    normalize_network_user,
    normalize_post,
)
from .x_client import XApiError, XClient

_T = TypeVar("_T")


class HarvestPipeline:
    def __init__(self, config: AppConfig):
        self.config = config
        self.x_client = XClient(config.x_api, config.proxy)
        self.uploader = BackblazeUploader(config.backblaze) if config.backblaze else None

    @staticmethod
    def _parse_iso_ts(value: str | None) -> datetime | None:
        if not value:
            return None
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    def _optional_collect(self, collector: Callable[[], _T]) -> tuple[_T | None, str | None]:
        try:
            return collector(), None
        except XApiError as exc:
            return None, str(exc)

    def _build_follower_growth_series(self, snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def to_int(value: Any) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0

        ordered = sorted(
            [snap for snap in snapshots if isinstance(snap, dict)],
            key=lambda snap: str(snap.get("collected_at_utc", "")),
        )
        series: list[dict[str, Any]] = []
        previous: dict[str, Any] | None = None

        for snapshot in ordered:
            item = dict(snapshot)
            if previous:
                item["delta_followers"] = to_int(snapshot.get("followers_count")) - to_int(previous.get("followers_count"))
                item["delta_following"] = to_int(snapshot.get("following_count")) - to_int(previous.get("following_count"))
                item["delta_tweets"] = to_int(snapshot.get("tweet_count")) - to_int(previous.get("tweet_count"))
                current_ts = self._parse_iso_ts(snapshot.get("collected_at_utc"))
                previous_ts = self._parse_iso_ts(previous.get("collected_at_utc"))
                if current_ts and previous_ts:
                    item["delta_hours"] = (current_ts - previous_ts).total_seconds() / 3600.0
                else:
                    item["delta_hours"] = None
            else:
                item["delta_followers"] = None
                item["delta_following"] = None
                item["delta_tweets"] = None
                item["delta_hours"] = None

            series.append(item)
            previous = snapshot

        return series

    def run_for_user(
        self,
        username: str,
        max_posts: int | None = None,
        max_followers: int | None = None,
        max_following: int | None = None,
        max_liked_posts: int | None = None,
        max_bookmarks: int | None = None,
        local_output_dir: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        username = username.strip().lstrip("@").lower()
        max_posts = max_posts or self.config.max_posts_default
        max_followers = max_followers if max_followers is not None else self.config.max_followers_default
        max_following = max_following if max_following is not None else self.config.max_following_default
        max_liked_posts = max_liked_posts if max_liked_posts is not None else self.config.max_liked_posts_default
        max_bookmarks = max_bookmarks if max_bookmarks is not None else self.config.max_bookmarks_default

        profile = self.x_client.get_user_by_username(username)
        tweets, media_map = self.x_client.get_user_tweets(profile["id"], max_posts=max_posts)
        normalized_posts = [normalize_post(post, media_map) for post in tweets]

        collection_errors: dict[str, str] = {}

        followers_raw: list[dict[str, Any]] = []
        following_raw: list[dict[str, Any]] = []
        liked_tweets_raw: list[dict[str, Any]] = []
        liked_media_map: dict[str, dict[str, Any]] = {}
        bookmarks_raw: list[dict[str, Any]] = []
        bookmarks_media_map: dict[str, dict[str, Any]] = {}

        if max_followers > 0:
            followers_result, error = self._optional_collect(
                lambda: self.x_client.get_user_followers(profile["id"], max_users=max_followers)
            )
            if error:
                collection_errors["followers"] = error
            else:
                followers_raw = followers_result or []

        if max_following > 0:
            following_result, error = self._optional_collect(
                lambda: self.x_client.get_user_following(profile["id"], max_users=max_following)
            )
            if error:
                collection_errors["following"] = error
            else:
                following_raw = following_result or []

        if max_liked_posts > 0:
            liked_result, error = self._optional_collect(
                lambda: self.x_client.get_user_liked_tweets(profile["id"], max_posts=max_liked_posts)
            )
            if error:
                collection_errors["liked_posts"] = error
            elif liked_result:
                liked_tweets_raw, liked_media_map = liked_result

        if max_bookmarks > 0:
            bookmarks_result, error = self._optional_collect(
                lambda: self.x_client.get_user_bookmarks(profile["id"], max_posts=max_bookmarks)
            )
            if error:
                collection_errors["bookmarks"] = error
            elif bookmarks_result:
                bookmarks_raw, bookmarks_media_map = bookmarks_result

        followers = [normalize_network_user(user) for user in followers_raw]
        following = [normalize_network_user(user) for user in following_raw]
        network_graph = compute_network_graph(profile, followers, following)
        liked_posts = [normalize_post(post, liked_media_map) for post in liked_tweets_raw]
        bookmarked_posts = [normalize_post(post, bookmarks_media_map) for post in bookmarks_raw]

        profile_features = compute_profile_features(profile)
        history_features = compute_history_features(normalized_posts)

        collected_at = datetime.now(timezone.utc).isoformat()
        b2_prefix = self.config.backblaze.prefix if self.config.backblaze else "x-harvest"
        follower_history_key = f"{b2_prefix}/_metrics/{username}_followers_history.json"
        current_snapshot = {
            "collected_at_utc": collected_at,
            "followers_count": profile_features.get("followers_count"),
            "following_count": profile_features.get("following_count"),
            "tweet_count": profile_features.get("tweet_count"),
            "listed_count": profile_features.get("listed_count"),
        }

        follower_history_doc: dict[str, Any] = {
            "username": username,
            "user_id": profile.get("id"),
            "snapshots": [current_snapshot],
        }
        if dry_run:
            follower_history_doc["note"] = "dry_run_history_not_persisted"
        else:
            if not self.uploader:
                raise RuntimeError("Backblaze configuration is required when dry_run is false.")
            existing_history = self.uploader.download_json(follower_history_key) or {}
            previous_snapshots = existing_history.get("snapshots")
            if isinstance(previous_snapshots, list):
                combined = previous_snapshots + [current_snapshot]
            else:
                combined = [current_snapshot]

            deduped: dict[str, dict[str, Any]] = {}
            for snap in combined:
                if not isinstance(snap, dict):
                    continue
                ts = snap.get("collected_at_utc")
                if isinstance(ts, str) and ts:
                    deduped[ts] = snap

            snapshots = sorted(deduped.values(), key=lambda snap: str(snap.get("collected_at_utc", "")))
            follower_history_doc = {
                "username": username,
                "user_id": profile.get("id"),
                "snapshots": snapshots,
            }
            self.uploader.upload_json(follower_history_key, follower_history_doc)

        follower_growth_series = self._build_follower_growth_series(follower_history_doc.get("snapshots", []))
        document = {
            "harvest_meta": {
                "source": "x_api_v2",
                "collected_at_utc": collected_at,
                "proxy_enabled": self.config.proxy.enabled,
                "max_posts_requested": max_posts,
                "max_followers_requested": max_followers,
                "max_following_requested": max_following,
                "max_liked_posts_requested": max_liked_posts,
                "max_bookmarks_requested": max_bookmarks,
                "posts_collected": len(normalized_posts),
                "followers_collected": len(followers),
                "following_collected": len(following),
                "liked_posts_collected": len(liked_posts),
                "bookmarks_collected": len(bookmarked_posts),
            },
            "collection_errors": collection_errors,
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
                "history_key": None if dry_run else follower_history_key,
                "snapshots": follower_history_doc.get("snapshots", []),
                "series": follower_growth_series,
            },
            "posts": normalized_posts,
        }

        key = None
        if not dry_run:
            if not self.uploader:
                raise RuntimeError("Backblaze configuration is required when dry_run is false.")
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            key = f"{b2_prefix}/{day}/{username}_{ts}.json"
            self.uploader.upload_json(key, document)

        local_path = None
        if local_output_dir:
            output_dir = Path(local_output_dir).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            local_path = output_dir / f"{username}.json"
            local_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "username": username,
            "user_id": profile.get("id"),
            "posts_collected": len(normalized_posts),
            "followers_collected": len(followers),
            "following_collected": len(following),
            "liked_posts_collected": len(liked_posts),
            "bookmarks_collected": len(bookmarked_posts),
            "b2_key": key,
            "follower_history_key": None if dry_run else follower_history_key,
            "local_path": str(local_path) if local_path else None,
            "followers_count": profile_features.get("followers_count"),
            "following_count": profile_features.get("following_count"),
            "account_age_days": profile_features.get("account_age_days"),
            "posts_last_30d": history_features.get("posts_last_30d"),
            "posts_per_day_over_span": history_features.get("posts_per_day_over_span"),
            "collection_errors": collection_errors,
        }
