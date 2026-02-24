from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import ProxyConfig


class ScraperWebError(RuntimeError):
    pass


DEFAULT_FEATURES: dict[str, Any] = {
    "includePromotedContent": False,
    "view_counts_everywhere_api_enabled": True,
    "responsive_web_graphql_skip_user_profile_image_extensions_enabled": True,
    "responsive_web_graphql_timeline_navigation_enabled": True,
    "longform_notetweets_consumption_enabled": True,
    "longform_notetweets_inline_media_enabled": True,
    "responsive_web_enhance_cards_enabled": True,
}


def _to_iso(value: str | None) -> str | None:
    if not value:
        return None
    # Old X time format: "Wed Oct 10 20:19:24 +0000 2018"
    try:
        dt = datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except ValueError:
        return None


def _walk_dicts(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_dicts(item)


def _unwrap_result(result: dict[str, Any]) -> dict[str, Any]:
    obj = result
    if obj.get("__typename") == "TweetWithVisibilityResults" and isinstance(obj.get("tweet"), dict):
        obj = obj["tweet"]
    while isinstance(obj.get("result"), dict):
        inner = obj["result"]
        if "legacy" in inner or "rest_id" in inner:
            obj = inner
        else:
            break
    return obj


class ScraperWebClient:
    def __init__(
        self,
        accounts_config_file: str,
        proxy_cfg: ProxyConfig,
        user_by_screen_name_url: str,
        user_tweets_url: str,
        followers_url: str,
        following_url: str,
        likes_url: str,
        bookmarks_url: str,
        timeout_seconds: float = 15.0,
        max_retries: int = 4,
    ):
        self.accounts = self._load_accounts(accounts_config_file)
        self.sessions = self._build_sessions(proxy_cfg)
        self._account_idx = 0
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.max_retries = max(1, int(max_retries))

        self.user_by_screen_name_url = user_by_screen_name_url
        self.user_tweets_url = user_tweets_url
        self.followers_url = followers_url
        self.following_url = following_url
        self.likes_url = likes_url
        self.bookmarks_url = bookmarks_url

    @staticmethod
    def _load_accounts(path: str) -> list[dict[str, Any]]:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise ScraperWebError(f"accounts config file not found: {p}")
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ScraperWebError(f"accounts config invalid JSON: {p} error={exc}") from exc
        if not isinstance(payload, list) or not payload:
            raise ScraperWebError("accounts config must be a non-empty JSON array.")
        accounts: list[dict[str, Any]] = []
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                raise ScraperWebError(f"accounts[{idx}] must be an object.")
            headers = item.get("headers")
            cookies = item.get("cookies")
            if not isinstance(headers, dict) or not isinstance(cookies, dict):
                raise ScraperWebError(f"accounts[{idx}] requires dict headers and dict cookies.")
            accounts.append({"headers": headers, "cookies": cookies})
        return accounts

    def _build_sessions(self, proxy_cfg: ProxyConfig) -> list[requests.Session]:
        sessions = [requests.Session() for _ in self.accounts]
        if proxy_cfg.enabled and proxy_cfg.proxy_url:
            for session in sessions:
                session.proxies = {"http": proxy_cfg.proxy_url, "https": proxy_cfg.proxy_url}
                session.trust_env = False
        return sessions

    def _pick_account(self) -> tuple[int, requests.Session, dict[str, Any]]:
        idx = self._account_idx % len(self.accounts)
        self._account_idx = (self._account_idx + 1) % len(self.accounts)
        return idx, self.sessions[idx], self.accounts[idx]

    def _post_graphql(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            idx, session, account = self._pick_account()
            try:
                response = session.post(
                    url,
                    headers=account["headers"],
                    cookies=account["cookies"],
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                last_error = ScraperWebError(
                    f"network error calling GraphQL url={url} account_idx={idx}: {type(exc).__name__}: {exc}"
                )
                time.sleep(min(2**attempt, 8))
                continue

            if response.status_code in {401, 403}:
                last_error = ScraperWebError(
                    f"auth/permission failure ({response.status_code}) for url={url} account_idx={idx}"
                )
                time.sleep(min(2**attempt, 8))
                continue

            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 12
                last_error = ScraperWebError(f"rate-limited url={url} account_idx={idx}")
                time.sleep(min(wait, 30))
                continue

            if not response.ok:
                last_error = ScraperWebError(
                    f"GraphQL request failed ({response.status_code}) url={url} body={response.text[:300]}"
                )
                time.sleep(min(2**attempt, 8))
                continue

            try:
                data = response.json()
            except ValueError as exc:
                last_error = ScraperWebError(f"non-JSON GraphQL response url={url}: {exc}")
                time.sleep(min(2**attempt, 8))
                continue

            if isinstance(data, dict) and data.get("errors"):
                last_error = ScraperWebError(f"GraphQL logical error url={url}: {data.get('errors')}")
                time.sleep(min(2**attempt, 8))
                continue
            if not isinstance(data, dict):
                last_error = ScraperWebError(f"GraphQL payload must be object for url={url}")
                time.sleep(min(2**attempt, 8))
                continue
            return data

        if last_error is not None:
            raise last_error
        raise ScraperWebError(f"Unknown GraphQL failure for url={url}")

    @staticmethod
    def _extract_entries_and_cursor(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        entries: list[dict[str, Any]] = []
        next_cursor: str | None = None
        for node in _walk_dicts(payload):
            maybe_entries = node.get("entries")
            if not isinstance(maybe_entries, list):
                continue
            for entry in maybe_entries:
                if isinstance(entry, dict):
                    entries.append(entry)
                    entry_id = str(entry.get("entryId") or "")
                    content = entry.get("content") if isinstance(entry.get("content"), dict) else {}
                    cursor_value = content.get("value")
                    if (
                        isinstance(cursor_value, str)
                        and cursor_value
                        and (
                            entry_id.startswith("cursor-bottom-")
                            or entry_id.startswith("cursor-top-")
                            or str(content.get("cursorType") or "").lower() in {"bottom", "showmorethreads"}
                        )
                    ):
                        next_cursor = cursor_value
        return entries, next_cursor

    @staticmethod
    def _extract_tweet_results(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        entries, next_cursor = ScraperWebClient._extract_entries_and_cursor(payload)
        results: list[dict[str, Any]] = []

        for entry in entries:
            content = entry.get("content")
            for node in _walk_dicts(content):
                tweet_results = node.get("tweet_results")
                if isinstance(tweet_results, dict) and isinstance(tweet_results.get("result"), dict):
                    results.append(tweet_results["result"])
        return results, next_cursor

    @staticmethod
    def _extract_user_results(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        entries, next_cursor = ScraperWebClient._extract_entries_and_cursor(payload)
        results: list[dict[str, Any]] = []

        for entry in entries:
            content = entry.get("content")
            for node in _walk_dicts(content):
                user_results = node.get("user_results")
                if isinstance(user_results, dict) and isinstance(user_results.get("result"), dict):
                    results.append(user_results["result"])
                user_result = node.get("user_result")
                if isinstance(user_result, dict) and isinstance(user_result.get("result"), dict):
                    results.append(user_result["result"])
        return results, next_cursor

    @staticmethod
    def _convert_user_result_to_v2(result: dict[str, Any]) -> dict[str, Any] | None:
        obj = _unwrap_result(result)
        legacy = obj.get("legacy") if isinstance(obj.get("legacy"), dict) else {}
        user_id = str(obj.get("rest_id") or legacy.get("id_str") or "").strip()
        username = str(legacy.get("screen_name") or "").strip()
        if not user_id or not username:
            return None
        public_metrics = {
            "followers_count": int(legacy.get("followers_count") or 0),
            "following_count": int(legacy.get("friends_count") or 0),
            "tweet_count": int(legacy.get("statuses_count") or 0),
            "listed_count": int(legacy.get("listed_count") or 0),
        }
        pinned_ids = legacy.get("pinned_tweet_ids_str")
        if isinstance(pinned_ids, list) and pinned_ids:
            pinned_tweet_id = pinned_ids[0]
        else:
            pinned_tweet_id = None
        return {
            "id": user_id,
            "username": username,
            "name": legacy.get("name"),
            "description": legacy.get("description"),
            "location": legacy.get("location"),
            "url": legacy.get("url"),
            "verified": bool(legacy.get("verified")) or bool(obj.get("is_blue_verified")),
            "protected": bool(legacy.get("protected")),
            "profile_image_url": legacy.get("profile_image_url_https"),
            "created_at": _to_iso(legacy.get("created_at")),
            "pinned_tweet_id": pinned_tweet_id,
            "public_metrics": public_metrics,
        }

    @staticmethod
    def _convert_tweet_result_to_v2(
        result: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
        obj = _unwrap_result(result)
        legacy = obj.get("legacy") if isinstance(obj.get("legacy"), dict) else {}
        tweet_id = str(obj.get("rest_id") or legacy.get("id_str") or "").strip()
        if not tweet_id:
            return None, {}

        author_id = None
        core_user = (
            obj.get("core", {})
            .get("user_results", {})
            .get("result", {})
        )
        if isinstance(core_user, dict):
            core_user_unwrapped = _unwrap_result(core_user)
            author_id = core_user_unwrapped.get("rest_id") or (
                core_user_unwrapped.get("legacy", {}) if isinstance(core_user_unwrapped.get("legacy"), dict) else {}
            ).get("id_str")

        entities = legacy.get("entities") if isinstance(legacy.get("entities"), dict) else {}
        hashtags = []
        for item in entities.get("hashtags", []):
            if isinstance(item, dict):
                tag = item.get("text")
                if isinstance(tag, str) and tag:
                    hashtags.append({"tag": tag})
        mentions = []
        for item in entities.get("user_mentions", []):
            if isinstance(item, dict):
                sn = item.get("screen_name")
                if isinstance(sn, str) and sn:
                    mentions.append({"username": sn})
        urls = []
        for item in entities.get("urls", []):
            if isinstance(item, dict):
                expanded = item.get("expanded_url")
                short = item.get("url")
                if expanded or short:
                    urls.append({"expanded_url": expanded, "url": short})

        media_map: dict[str, dict[str, Any]] = {}
        media_keys: list[str] = []
        ext_entities = legacy.get("extended_entities") if isinstance(legacy.get("extended_entities"), dict) else {}
        media_list = ext_entities.get("media")
        if isinstance(media_list, list):
            for idx, media in enumerate(media_list):
                if not isinstance(media, dict):
                    continue
                media_key = str(media.get("media_key") or f"legacy-{tweet_id}-{idx}")
                media_type = str(media.get("type") or "").lower()
                out_media = {
                    "media_key": media_key,
                    "type": "photo" if media_type == "photo" else ("video" if media_type in {"video", "animated_gif"} else media_type),
                    "url": media.get("media_url_https") if media_type == "photo" else None,
                    "preview_image_url": media.get("media_url_https") if media_type in {"video", "animated_gif"} else None,
                    "duration_ms": None,
                    "height": None,
                    "width": None,
                    "public_metrics": {},
                }
                media_map[media_key] = out_media
                media_keys.append(media_key)

        referenced_tweets: list[dict[str, str]] = []
        retweeted_id = legacy.get("retweeted_status_id_str")
        quoted_id = legacy.get("quoted_status_id_str")
        replied_to_id = legacy.get("in_reply_to_status_id_str")
        if retweeted_id:
            referenced_tweets.append({"type": "retweeted", "id": str(retweeted_id)})
        if quoted_id:
            referenced_tweets.append({"type": "quoted", "id": str(quoted_id)})
        if replied_to_id:
            referenced_tweets.append({"type": "replied_to", "id": str(replied_to_id)})

        views = obj.get("views") if isinstance(obj.get("views"), dict) else {}
        view_count_raw = views.get("count")
        try:
            view_count = int(view_count_raw)
        except (TypeError, ValueError):
            view_count = 0

        legacy_place = legacy.get("place") if isinstance(legacy.get("place"), dict) else {}
        place_id = str(
            legacy_place.get("id")
            or legacy.get("place_id")
            or ""
        ).strip()
        x_place = (
            {
                "id": place_id,
                "country_code": legacy_place.get("country_code"),
                "country": legacy_place.get("country"),
                "full_name": legacy_place.get("full_name"),
                "name": legacy_place.get("name"),
                "place_type": legacy_place.get("place_type"),
            }
            if place_id
            else None
        )

        post = {
            "id": tweet_id,
            "text": legacy.get("full_text") or legacy.get("text") or "",
            "created_at": _to_iso(legacy.get("created_at")),
            "lang": legacy.get("lang"),
            "conversation_id": legacy.get("conversation_id_str") or tweet_id,
            "author_id": str(author_id) if author_id else None,
            "in_reply_to_user_id": str(legacy.get("in_reply_to_user_id_str")) if legacy.get("in_reply_to_user_id_str") else None,
            "source": legacy.get("source"),
            "possibly_sensitive": bool(legacy.get("possibly_sensitive")),
            "referenced_tweets": referenced_tweets,
            "public_metrics": {
                "retweet_count": int(legacy.get("retweet_count") or 0),
                "reply_count": int(legacy.get("reply_count") or 0),
                "like_count": int(legacy.get("favorite_count") or 0),
                "quote_count": int(legacy.get("quote_count") or 0),
                "bookmark_count": int(legacy.get("bookmark_count") or 0),
                "impression_count": view_count,
            },
            "entities": {
                "hashtags": hashtags,
                "mentions": mentions,
                "urls": urls,
            },
            "attachments": {"media_keys": media_keys},
            "geo": {"place_id": place_id or None},
        }
        if x_place is not None:
            post["_x_place"] = x_place
        if not post["created_at"]:
            post["created_at"] = datetime.now(timezone.utc).isoformat()

        return post, media_map

    def _paginate_tweets(self, url: str, variables_base: dict[str, Any], max_items: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        items: list[dict[str, Any]] = []
        media_map: dict[str, dict[str, Any]] = {}
        seen_ids: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None

        while len(items) < max_items:
            page_size = min(100, max_items - len(items))
            variables = dict(variables_base)
            variables["count"] = page_size
            variables["cursor"] = cursor
            payload = {"variables": variables, "features": DEFAULT_FEATURES}
            page = self._post_graphql(url, payload)
            raw_results, next_cursor = self._extract_tweet_results(page)
            if not raw_results:
                break

            for raw in raw_results:
                post, media = self._convert_tweet_result_to_v2(raw)
                if post is None:
                    continue
                post_id = str(post.get("id") or "")
                if not post_id or post_id in seen_ids:
                    continue
                seen_ids.add(post_id)
                items.append(post)
                media_map.update(media)
                if len(items) >= max_items:
                    break

            if not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        return items[:max_items], media_map

    def _paginate_users(self, url: str, variables_base: dict[str, Any], max_items: int) -> list[dict[str, Any]]:
        users: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None

        while len(users) < max_items:
            page_size = min(200, max_items - len(users))
            variables = dict(variables_base)
            variables["count"] = page_size
            variables["cursor"] = cursor
            payload = {"variables": variables, "features": DEFAULT_FEATURES}
            page = self._post_graphql(url, payload)
            raw_results, next_cursor = self._extract_user_results(page)
            if not raw_results:
                break

            for raw in raw_results:
                user = self._convert_user_result_to_v2(raw)
                if user is None:
                    continue
                uid = str(user.get("id") or "")
                if not uid or uid in seen_ids:
                    continue
                seen_ids.add(uid)
                users.append(user)
                if len(users) >= max_items:
                    break

            if not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        return users[:max_items]

    def get_user_by_username(self, username: str) -> dict[str, Any]:
        payload = {
            "variables": {
                "screen_name": username,
                "withSafetyModeUserFields": True,
            },
            "features": DEFAULT_FEATURES,
        }
        page = self._post_graphql(self.user_by_screen_name_url, payload)

        direct = (
            page.get("data", {})
            .get("user", {})
            .get("result")
        )
        if isinstance(direct, dict):
            candidate = self._convert_user_result_to_v2(direct)
            if candidate and str(candidate.get("username", "")).lower() == username.lower():
                return candidate

        # Strictly require a precise username match.
        for node in _walk_dicts(page):
            if "legacy" not in node:
                continue
            candidate = self._convert_user_result_to_v2(node)
            if candidate and str(candidate.get("username", "")).lower() == username.lower():
                return candidate

        raise ScraperWebError(f"Unable to resolve user profile for username={username}")

    def get_user_tweets(self, user_id: str, max_posts: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        variables = {"userId": user_id, "includePromotedContent": False, "withVoice": True}
        return self._paginate_tweets(self.user_tweets_url, variables_base=variables, max_items=max_posts)

    def get_user_followers(self, user_id: str, max_users: int) -> list[dict[str, Any]]:
        variables = {"userId": user_id, "includePromotedContent": False}
        return self._paginate_users(self.followers_url, variables_base=variables, max_items=max_users)

    def get_user_following(self, user_id: str, max_users: int) -> list[dict[str, Any]]:
        variables = {"userId": user_id, "includePromotedContent": False}
        return self._paginate_users(self.following_url, variables_base=variables, max_items=max_users)

    def get_user_liked_tweets(self, user_id: str, max_posts: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        variables = {"userId": user_id, "includePromotedContent": False}
        return self._paginate_tweets(self.likes_url, variables_base=variables, max_items=max_posts)

    def get_user_bookmarks(self, user_id: str, max_posts: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        # Some bookmark operations ignore userId, but keeping it does not break in most GraphQL configs.
        variables = {"userId": user_id, "includePromotedContent": False}
        return self._paginate_tweets(self.bookmarks_url, variables_base=variables, max_items=max_posts)
