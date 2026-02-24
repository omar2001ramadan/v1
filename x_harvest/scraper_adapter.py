from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backblaze import BackblazeUploader
from .config import BackblazeConfig, HarvestFilterConfig
from .features import compute_history_features, compute_network_graph, compute_profile_features

_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_MENTION_RE = re.compile(r"@([A-Za-z0-9_]+)")
_URL_RE = re.compile(r"https?://\\S+")


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_old_twitter_ts(value: str | None) -> str | None:
    if not value:
        return None
    # Old scraper format example: "Wed Oct 10 20:19:24 +0000 2018"
    try:
        dt = datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except ValueError:
        return None


def _parse_iso_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _legacy_post_to_normalized(record: dict[str, Any]) -> dict[str, Any]:
    text = str(record.get("text") or "")
    image_urls_raw = record.get("media_url_https")
    if isinstance(image_urls_raw, list):
        image_urls = [str(url) for url in image_urls_raw if str(url).strip()]
    elif isinstance(image_urls_raw, str) and image_urls_raw.strip():
        image_urls = [image_urls_raw.strip()]
    else:
        image_urls = []

    created_at = _parse_old_twitter_ts(record.get("created_at")) or datetime.now(timezone.utc).isoformat()
    hashtags = [token.lower() for token in _HASHTAG_RE.findall(text)]
    mentions = [token.lower() for token in _MENTION_RE.findall(text)]
    urls = _URL_RE.findall(text)

    likes = _safe_int(record.get("likes"))
    impressions = _safe_int(record.get("impressions"))

    referenced_tweets: list[dict[str, str]] = []
    if text.startswith("RT @"):
        referenced_tweets.append({"type": "retweeted", "id": ""})

    return {
        "id": str(record.get("id_str") or ""),
        "text": text,
        "created_at": created_at,
        "lang": None,
        "conversation_id": None,
        "author_id": None,
        "in_reply_to_user_id": None,
        "source": "old_scraper",
        "possibly_sensitive": False,
        "referenced_tweets": referenced_tweets,
        "geo": {
            "place_id": None,
            "country_code": None,
            "country": None,
            "full_name": None,
            "name": None,
            "place_type": None,
        },
        "metrics": {
            "retweet_count": 0,
            "reply_count": 0,
            "like_count": likes,
            "quote_count": 0,
            "bookmark_count": 0,
            "impression_count": impressions,
        },
        "hashtags": hashtags,
        "mentions": mentions,
        "urls": urls,
        "media_keys": [],
        "image_urls": image_urls,
        "video_preview_urls": [],
        "media": [],
    }


def _build_profile_raw(username: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    latest = records[0]
    latest_ts = _parse_old_twitter_ts(latest.get("created_at"))
    for rec in records[1:]:
        ts = _parse_old_twitter_ts(rec.get("created_at"))
        if ts is None:
            continue
        if latest_ts is None or ts > latest_ts:
            latest = rec
            latest_ts = ts

    creator = latest.get("creator") if isinstance(latest.get("creator"), dict) else {}
    synthetic_id = f"scraper:{username}"
    return {
        "id": synthetic_id,
        "username": username,
        "name": latest.get("user_name"),
        "description": None,
        "location": None,
        "url": None,
        "verified": bool(creator.get("is_blue_verified")),
        "protected": False,
        "profile_image_url": None,
        "pinned_tweet_id": None,
        "created_at": None,
        "public_metrics": {
            "followers_count": _safe_int(creator.get("followers_count")),
            "following_count": _safe_int(creator.get("following_count")),
            "tweet_count": _safe_int(creator.get("posts_count"), default=len(records)),
            "listed_count": 0,
        },
    }


def apply_post_filters(posts: list[dict[str, Any]], filters: HarvestFilterConfig) -> tuple[list[dict[str, Any]], dict[str, int]]:
    drop_reasons: dict[str, int] = defaultdict(int)
    out: list[dict[str, Any]] = []

    start_ts = _parse_iso_ts(filters.start_time_utc)
    end_ts = _parse_iso_ts(filters.end_time_utc)
    if filters.start_time_utc and start_ts is None:
        raise RuntimeError(f"Invalid FILTER_START_TIME_UTC value: {filters.start_time_utc}")
    if filters.end_time_utc and end_ts is None:
        raise RuntimeError(f"Invalid FILTER_END_TIME_UTC value: {filters.end_time_utc}")

    for post in posts:
        created_at = _parse_iso_ts(post.get("created_at"))
        if created_at is None:
            drop_reasons["invalid_created_at"] += 1
            continue
        if start_ts and created_at < start_ts:
            drop_reasons["before_start_time"] += 1
            continue
        if end_ts and created_at > end_ts:
            drop_reasons["after_end_time"] += 1
            continue

        if filters.lang_allowlist:
            lang = str(post.get("lang") or "").lower()
            if lang not in filters.lang_allowlist:
                drop_reasons["lang_not_allowed"] += 1
                continue

        if filters.exclude_replies and post.get("in_reply_to_user_id"):
            drop_reasons["reply_excluded"] += 1
            continue

        if filters.exclude_reposts:
            refs = post.get("referenced_tweets") or []
            is_repost = any(isinstance(r, dict) and r.get("type") == "retweeted" for r in refs)
            if is_repost:
                drop_reasons["repost_excluded"] += 1
                continue

        if filters.require_media:
            has_media = bool((post.get("image_urls") or [])) or bool((post.get("video_preview_urls") or []))
            if not has_media:
                drop_reasons["media_required"] += 1
                continue

        if filters.require_text and not str(post.get("text") or "").strip():
            drop_reasons["text_required"] += 1
            continue

        metrics = post.get("metrics") if isinstance(post.get("metrics"), dict) else {}
        if _safe_int(metrics.get("like_count")) < filters.min_like_count:
            drop_reasons["min_like_count"] += 1
            continue
        if _safe_int(metrics.get("impression_count")) < filters.min_impression_count:
            drop_reasons["min_impression_count"] += 1
            continue

        if filters.us_only:
            geo = post.get("geo") if isinstance(post.get("geo"), dict) else {}
            country_code = str(geo.get("country_code") or "").upper()
            if country_code == "US":
                out.append(post)
                continue
            if filters.require_geo_for_us:
                drop_reasons["us_only_geo_missing_or_non_us"] += 1
                continue

        out.append(post)

    return out, dict(drop_reasons)


def build_follower_growth_series(snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        [snap for snap in snapshots if isinstance(snap, dict)],
        key=lambda snap: str(snap.get("collected_at_utc", "")),
    )
    series: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None

    for snapshot in ordered:
        item = dict(snapshot)
        if previous:
            item["delta_followers"] = _safe_int(snapshot.get("followers_count")) - _safe_int(previous.get("followers_count"))
            item["delta_following"] = _safe_int(snapshot.get("following_count")) - _safe_int(previous.get("following_count"))
            item["delta_tweets"] = _safe_int(snapshot.get("tweet_count")) - _safe_int(previous.get("tweet_count"))
            current_ts = _parse_iso_ts(snapshot.get("collected_at_utc"))
            previous_ts = _parse_iso_ts(previous.get("collected_at_utc"))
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


class ScraperAdapterPipeline:
    def __init__(self, backblaze: BackblazeConfig | None):
        self.uploader = BackblazeUploader(backblaze) if backblaze else None
        self.b2_prefix = backblaze.prefix if backblaze else "x-harvest"

    def _build_follower_history(
        self,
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

    def run(
        self,
        input_jsonl: str,
        usernames: list[str] | None,
        local_output_dir: str | None,
        dry_run: bool,
        filters: HarvestFilterConfig,
    ) -> dict[str, Any]:
        path = Path(input_jsonl).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Scraper input JSONL not found: {path}")

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSONL in scraper input at line {line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    raise RuntimeError(f"Invalid record type in scraper input at line {line_no}: expected JSON object.")
                username = str(record.get("screen_name") or "").strip().lstrip("@").lower()
                if not username:
                    raise RuntimeError(f"Scraper record missing screen_name at line {line_no}.")
                grouped[username].append(record)

        targets = sorted(set(usernames)) if usernames else sorted(grouped.keys())
        if not targets:
            raise RuntimeError("No target usernames resolved from scraper input and CLI arguments.")

        missing = [username for username in targets if username not in grouped]
        if missing:
            raise RuntimeError(
                "Requested usernames are missing in scraper input: " + ", ".join(missing[:20])
            )

        summaries: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        output_dir = None
        if local_output_dir:
            output_dir = Path(local_output_dir).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)

        for username in targets:
            try:
                raw_records = grouped[username]
                posts_raw = [_legacy_post_to_normalized(record) for record in raw_records]
                posts_filtered, drop_reasons = apply_post_filters(posts_raw, filters)
                if not posts_filtered:
                    raise RuntimeError(
                        f"No posts left after filtering for username={username}. "
                        f"drop_reasons={drop_reasons}"
                    )

                profile_raw = _build_profile_raw(username, raw_records)
                profile_features = compute_profile_features(profile_raw)
                history_features = compute_history_features(posts_filtered)
                network_graph = compute_network_graph(profile_raw, [], [])

                collected_at = datetime.now(timezone.utc).isoformat()
                current_snapshot = {
                    "collected_at_utc": collected_at,
                    "followers_count": profile_features.get("followers_count"),
                    "following_count": profile_features.get("following_count"),
                    "tweet_count": profile_features.get("tweet_count"),
                    "listed_count": profile_features.get("listed_count"),
                }
                follower_history_key, follower_history_doc = self._build_follower_history(
                    username=username,
                    user_id=str(profile_raw.get("id") or ""),
                    current_snapshot=current_snapshot,
                    dry_run=dry_run,
                )
                follower_growth_series = build_follower_growth_series(follower_history_doc.get("snapshots", []))

                document = {
                    "harvest_meta": {
                        "source": "old_scraper_adapter",
                        "collected_at_utc": collected_at,
                        "proxy_enabled": None,
                        "max_posts_requested": None,
                        "max_followers_requested": 0,
                        "max_following_requested": 0,
                        "max_liked_posts_requested": 0,
                        "max_bookmarks_requested": 0,
                        "posts_collected_raw": len(posts_raw),
                        "posts_collected": len(posts_filtered),
                        "followers_collected": 0,
                        "following_collected": 0,
                        "liked_posts_collected": 0,
                        "bookmarks_collected": 0,
                        "filter_config": filters.as_dict(),
                        "filter_drop_reasons": drop_reasons,
                    },
                    "profile_raw": profile_raw,
                    "profile_features": profile_features,
                    "history_features": history_features,
                    "network": {
                        "followers": [],
                        "following": [],
                        "graph": network_graph,
                    },
                    "liked_posts": [],
                    "bookmarked_posts": [],
                    "follower_growth": {
                        "history_key": follower_history_key,
                        "snapshots": follower_history_doc.get("snapshots", []),
                        "series": follower_growth_series,
                    },
                    "posts": posts_filtered,
                }

                key = None
                if not dry_run:
                    if not self.uploader:
                        raise RuntimeError("Backblaze configuration is required when dry_run is false.")
                    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    key = f"{self.b2_prefix}/{day}/{username}_{ts}.json"
                    self.uploader.upload_json(key, document)

                local_path = None
                if output_dir:
                    local_path = output_dir / f"{username}.json"
                    local_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")

                summaries.append(
                    {
                        "username": username,
                        "user_id": profile_raw.get("id"),
                        "posts_collected": len(posts_filtered),
                        "posts_collected_raw": len(posts_raw),
                        "followers_collected": 0,
                        "following_collected": 0,
                        "liked_posts_collected": 0,
                        "bookmarks_collected": 0,
                        "b2_key": key,
                        "follower_history_key": follower_history_key,
                        "local_path": str(local_path) if local_path else None,
                        "followers_count": profile_features.get("followers_count"),
                        "following_count": profile_features.get("following_count"),
                        "account_age_days": profile_features.get("account_age_days"),
                        "posts_last_30d": history_features.get("posts_last_30d"),
                        "posts_per_day_over_span": history_features.get("posts_per_day_over_span"),
                    }
                )
            except Exception as exc:
                failures.append({"username": username, "error": str(exc)})

        return {"processed": len(summaries), "failed": len(failures), "results": summaries, "failures": failures}
