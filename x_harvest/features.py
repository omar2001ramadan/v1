from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any


def _safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _parse_iso_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def normalize_post(post: dict[str, Any], media_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    entities = post.get("entities", {})
    metrics = post.get("public_metrics", {})
    attachments = post.get("attachments", {})
    media_keys = attachments.get("media_keys", [])
    geo = post.get("geo") or {}
    place = post.get("_x_place") if isinstance(post.get("_x_place"), dict) else {}
    place_id = geo.get("place_id")

    media_objects = [media_map[key] for key in media_keys if key in media_map]
    image_urls = [m.get("url") for m in media_objects if m.get("type") == "photo" and m.get("url")]
    video_preview_urls = [
        m.get("preview_image_url")
        for m in media_objects
        if m.get("type") in {"video", "animated_gif"} and m.get("preview_image_url")
    ]

    hashtags = [h.get("tag", "").lower() for h in entities.get("hashtags", []) if h.get("tag")]
    mentions = [m.get("username", "").lower() for m in entities.get("mentions", []) if m.get("username")]
    urls = [u.get("expanded_url") or u.get("url") for u in entities.get("urls", []) if u.get("expanded_url") or u.get("url")]

    return {
        "id": post.get("id"),
        "text": post.get("text"),
        "created_at": post.get("created_at"),
        "lang": post.get("lang"),
        "conversation_id": post.get("conversation_id"),
        "author_id": post.get("author_id"),
        "in_reply_to_user_id": post.get("in_reply_to_user_id"),
        "source": post.get("source"),
        "possibly_sensitive": post.get("possibly_sensitive"),
        "referenced_tweets": post.get("referenced_tweets", []),
        "geo": {
            "place_id": place_id,
            "country_code": place.get("country_code"),
            "country": place.get("country"),
            "full_name": place.get("full_name"),
            "name": place.get("name"),
            "place_type": place.get("place_type"),
        },
        "metrics": {
            "retweet_count": metrics.get("retweet_count", 0),
            "reply_count": metrics.get("reply_count", 0),
            "like_count": metrics.get("like_count", 0),
            "quote_count": metrics.get("quote_count", 0),
            "bookmark_count": metrics.get("bookmark_count", 0),
            "impression_count": metrics.get("impression_count", 0),
        },
        "hashtags": hashtags,
        "mentions": mentions,
        "urls": urls,
        "media_keys": media_keys,
        "image_urls": image_urls,
        "video_preview_urls": video_preview_urls,
        "media": media_objects,
    }


def normalize_network_user(user: dict[str, Any]) -> dict[str, Any]:
    metrics = user.get("public_metrics", {})
    return {
        "id": user.get("id"),
        "username": user.get("username"),
        "name": user.get("name"),
        "description": user.get("description"),
        "location": user.get("location"),
        "url": user.get("url"),
        "verified": user.get("verified"),
        "protected": user.get("protected"),
        "profile_image_url": user.get("profile_image_url"),
        "created_at": user.get("created_at"),
        "metrics": {
            "followers_count": metrics.get("followers_count", 0),
            "following_count": metrics.get("following_count", 0),
            "tweet_count": metrics.get("tweet_count", 0),
            "listed_count": metrics.get("listed_count", 0),
        },
    }


def compute_network_graph(
    target_profile: dict[str, Any],
    followers: list[dict[str, Any]],
    following: list[dict[str, Any]],
) -> dict[str, Any]:
    target_id = target_profile.get("id")
    target_node = {
        "id": target_id,
        "username": target_profile.get("username"),
        "name": target_profile.get("name"),
        "kind": "target",
    }
    nodes: dict[str, dict[str, Any]] = {}
    if target_id:
        nodes[target_id] = target_node

    follower_ids: set[str] = set()
    following_ids: set[str] = set()
    edges: list[dict[str, str]] = []

    for user in followers:
        uid = user.get("id")
        if not uid:
            continue
        follower_ids.add(uid)
        node = dict(user)
        node["kind"] = "follower"
        nodes.setdefault(uid, node)
        if target_id:
            edges.append({"source": uid, "target": target_id, "relation": "follows"})

    for user in following:
        uid = user.get("id")
        if not uid:
            continue
        following_ids.add(uid)
        existing = nodes.get(uid)
        if existing:
            if existing.get("kind") == "follower":
                existing["kind"] = "mutual"
        else:
            node = dict(user)
            node["kind"] = "following"
            nodes[uid] = node
        if target_id:
            edges.append({"source": target_id, "target": uid, "relation": "follows"})

    mutual_ids = follower_ids.intersection(following_ids)
    for uid in mutual_ids:
        if uid in nodes:
            nodes[uid]["kind"] = "mutual"

    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "followers_collected": len(follower_ids),
        "following_collected": len(following_ids),
        "mutual_count": len(mutual_ids),
        "mutual_rate_of_following": _safe_div(float(len(mutual_ids)), float(len(following_ids))),
        "mutual_rate_of_followers": _safe_div(float(len(mutual_ids)), float(len(follower_ids))),
        "nodes": list(nodes.values()),
        "edges": edges,
    }


def compute_profile_features(profile: dict[str, Any]) -> dict[str, Any]:
    metrics = profile.get("public_metrics", {})
    followers = metrics.get("followers_count", 0)
    following = metrics.get("following_count", 0)
    account_created = _parse_iso_timestamp(profile.get("created_at"))
    now = datetime.now(timezone.utc)

    return {
        "user_id": profile.get("id"),
        "username": profile.get("username"),
        "name": profile.get("name"),
        "description": profile.get("description"),
        "location": profile.get("location"),
        "url": profile.get("url"),
        "verified": profile.get("verified"),
        "protected": profile.get("protected"),
        "profile_image_url": profile.get("profile_image_url"),
        "pinned_tweet_id": profile.get("pinned_tweet_id"),
        "created_at": profile.get("created_at"),
        "account_age_days": (now - account_created).days if account_created else None,
        "followers_count": followers,
        "following_count": following,
        "tweet_count": metrics.get("tweet_count", 0),
        "listed_count": metrics.get("listed_count", 0),
        "followers_to_following_ratio": _safe_div(float(followers), float(following)),
    }


def compute_history_features(posts: list[dict[str, Any]]) -> dict[str, Any]:
    timestamps = [_parse_iso_timestamp(post.get("created_at")) for post in posts]
    timestamps = [ts for ts in timestamps if ts is not None]
    timestamps_sorted = sorted(timestamps)

    now = datetime.now(timezone.utc)
    per_hour = Counter()
    per_weekday = Counter()
    per_day = Counter()
    lang_counter = Counter()
    hashtag_counter = Counter()
    mention_counter = Counter()

    total_likes = 0
    total_retweets = 0
    total_replies = 0
    total_quotes = 0
    total_bookmarks = 0
    total_impressions = 0
    with_images = 0
    with_video = 0
    with_urls = 0

    for post in posts:
        ts = _parse_iso_timestamp(post.get("created_at"))
        if ts:
            per_hour[str(ts.hour)] += 1
            per_weekday[str(ts.weekday())] += 1
            per_day[ts.date().isoformat()] += 1

        lang = post.get("lang")
        if lang:
            lang_counter[lang] += 1

        hashtag_counter.update(post.get("hashtags", []))
        mention_counter.update(post.get("mentions", []))

        metrics = post.get("metrics", {})
        total_likes += metrics.get("like_count", 0)
        total_retweets += metrics.get("retweet_count", 0)
        total_replies += metrics.get("reply_count", 0)
        total_quotes += metrics.get("quote_count", 0)
        total_bookmarks += metrics.get("bookmark_count", 0)
        total_impressions += metrics.get("impression_count", 0)

        if post.get("image_urls"):
            with_images += 1
        if post.get("video_preview_urls"):
            with_video += 1
        if post.get("urls"):
            with_urls += 1

    count = len(posts)
    oldest = timestamps_sorted[0] if timestamps_sorted else None
    newest = timestamps_sorted[-1] if timestamps_sorted else None
    span_days = ((newest - oldest).total_seconds() / 86400.0) if oldest and newest else 0.0
    active_days = len(per_day)

    last_7d = 0
    last_30d = 0
    last_90d = 0
    for ts in timestamps:
        age_days = (now - ts).days
        if age_days <= 7:
            last_7d += 1
        if age_days <= 30:
            last_30d += 1
        if age_days <= 90:
            last_90d += 1

    intervals_hours: list[float] = []
    for i in range(1, len(timestamps_sorted)):
        delta = timestamps_sorted[i] - timestamps_sorted[i - 1]
        intervals_hours.append(delta.total_seconds() / 3600.0)

    avg_interval_hours = sum(intervals_hours) / len(intervals_hours) if intervals_hours else None

    return {
        "posts_analyzed": count,
        "first_post_at": oldest.isoformat() if oldest else None,
        "latest_post_at": newest.isoformat() if newest else None,
        "span_days": span_days,
        "active_days": active_days,
        "posts_per_day_over_span": _safe_div(float(count), span_days if span_days > 0 else 1.0) if count else 0.0,
        "posts_per_active_day": _safe_div(float(count), float(active_days)) if count else 0.0,
        "avg_interval_hours": avg_interval_hours,
        "posts_last_7d": last_7d,
        "posts_last_30d": last_30d,
        "posts_last_90d": last_90d,
        "hourly_distribution": dict(per_hour),
        "weekday_distribution": dict(per_weekday),
        "language_distribution": dict(lang_counter),
        "top_hashtags": hashtag_counter.most_common(20),
        "top_mentions": mention_counter.most_common(20),
        "engagement_totals": {
            "likes": total_likes,
            "retweets": total_retweets,
            "replies": total_replies,
            "quotes": total_quotes,
            "bookmarks": total_bookmarks,
            "impressions": total_impressions,
        },
        "engagement_avg_per_post": {
            "likes": _safe_div(total_likes, count) if count else 0.0,
            "retweets": _safe_div(total_retweets, count) if count else 0.0,
            "replies": _safe_div(total_replies, count) if count else 0.0,
            "quotes": _safe_div(total_quotes, count) if count else 0.0,
            "bookmarks": _safe_div(total_bookmarks, count) if count else 0.0,
            "impressions": _safe_div(total_impressions, count) if count else 0.0,
        },
        "content_mix": {
            "posts_with_images": with_images,
            "posts_with_video_preview": with_video,
            "posts_with_urls": with_urls,
            "image_rate": _safe_div(with_images, count) if count else 0.0,
            "video_rate": _safe_div(with_video, count) if count else 0.0,
            "url_rate": _safe_div(with_urls, count) if count else 0.0,
        },
    }
