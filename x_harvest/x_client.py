from __future__ import annotations

import time
from typing import Any

import requests
from requests import RequestException

from .config import ProxyConfig, XApiConfig


class XApiError(RuntimeError):
    pass


class XClient:
    USER_FIELDS = ",".join(
        [
            "created_at",
            "description",
            "entities",
            "location",
            "name",
            "pinned_tweet_id",
            "profile_image_url",
            "protected",
            "public_metrics",
            "url",
            "username",
            "verified",
        ]
    )
    TWEET_FIELDS = ",".join(
        [
            "id",
            "text",
            "created_at",
            "lang",
            "geo",
            "conversation_id",
            "author_id",
            "in_reply_to_user_id",
            "referenced_tweets",
            "possibly_sensitive",
            "public_metrics",
            "source",
            "entities",
            "attachments",
        ]
    )
    MEDIA_FIELDS = ",".join(
        [
            "media_key",
            "type",
            "url",
            "preview_image_url",
            "duration_ms",
            "height",
            "width",
            "public_metrics",
        ]
    )
    PLACE_FIELDS = ",".join(
        [
            "id",
            "country",
            "country_code",
            "full_name",
            "name",
            "place_type",
        ]
    )

    def __init__(self, x_cfg: XApiConfig, proxy_cfg: ProxyConfig):
        self.x_cfg = x_cfg
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {x_cfg.bearer_token}",
                "User-Agent": "x-harvest-b2/0.1",
            }
        )
        if proxy_cfg.enabled and proxy_cfg.proxy_url:
            self.session.proxies = {
                "http": proxy_cfg.proxy_url,
                "https": proxy_cfg.proxy_url,
            }
            self.session.trust_env = False

    def _request_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.x_cfg.base_url.rstrip('/')}/{path.lstrip('/')}"
        last_error: Exception | None = None

        for attempt in range(5):
            try:
                response = self.session.get(url, params=params, timeout=self.x_cfg.timeout_seconds)
            except RequestException as exc:
                last_error = XApiError(f"X API network error at {path}: {exc}")
                if attempt == 4:
                    raise last_error
                time.sleep(min(2**attempt, 20))
                continue

            if response.status_code == 429:
                reset_epoch = int(response.headers.get("x-rate-limit-reset", "0"))
                retry_after = response.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    wait_seconds = int(retry_after)
                else:
                    wait_seconds = max(2, reset_epoch - int(time.time()))
                if attempt == 4:
                    raise XApiError(f"X API rate limited at {path}: {response.text[:300]}")
                time.sleep(min(wait_seconds, 60))
                continue

            if response.status_code >= 500:
                last_error = XApiError(
                    f"X API server error ({response.status_code}) at {path}: {response.text[:300]}"
                )
                if attempt == 4:
                    raise last_error
                time.sleep(min(2**attempt, 20))
                continue

            if not response.ok:
                raise XApiError(f"X API request failed ({response.status_code}) at {path}: {response.text[:500]}")

            try:
                payload = response.json()
            except ValueError as exc:
                raise XApiError(
                    f"X API returned non-JSON payload ({response.status_code}) at {path}: {exc}; "
                    f"body={response.text[:300]}"
                ) from exc

            if "errors" in payload and not payload.get("data"):
                raise XApiError(f"X API logical error at {path}: {payload['errors']}")
            return payload

        if last_error:
            raise last_error
        raise XApiError("Unknown X API request failure.")

    def get_user_by_username(self, username: str) -> dict[str, Any]:
        params = {"user.fields": self.USER_FIELDS}
        payload = self._request_json(f"users/by/username/{username}", params=params)
        data = payload.get("data")
        if not data:
            raise XApiError(f"User not found or inaccessible: {username}")
        return data

    def _paginate_tweets(self, path: str, max_items: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        if max_items <= 0:
            return [], {}

        tweets: list[dict[str, Any]] = []
        media_map: dict[str, dict[str, Any]] = {}
        next_token: str | None = None
        seen_tokens: set[str] = set()

        while len(tweets) < max_items:
            page_size = min(100, max_items - len(tweets))
            params: dict[str, Any] = {
                "max_results": page_size,
                "tweet.fields": self.TWEET_FIELDS,
                "media.fields": self.MEDIA_FIELDS,
                "place.fields": self.PLACE_FIELDS,
                "expansions": "attachments.media_keys,geo.place_id",
            }
            if next_token:
                params["pagination_token"] = next_token

            payload = self._request_json(path, params=params)
            page_data = payload.get("data", [])
            if not page_data:
                break

            tweets.extend(page_data)
            includes = payload.get("includes", {})
            for media in includes.get("media", []):
                key = media.get("media_key")
                if key:
                    media_map[key] = media
            place_map: dict[str, dict[str, Any]] = {}
            for place in includes.get("places", []):
                place_id = place.get("id")
                if place_id:
                    place_map[place_id] = place
            for tweet in page_data:
                place_id = ((tweet.get("geo") or {}).get("place_id")) if isinstance(tweet, dict) else None
                if place_id and place_id in place_map:
                    tweet["_x_place"] = place_map[place_id]

            meta = payload.get("meta", {})
            next_token = meta.get("next_token")
            if not next_token:
                break
            if next_token in seen_tokens:
                break
            seen_tokens.add(next_token)

        return tweets[:max_items], media_map

    def _paginate_users(self, path: str, max_items: int) -> list[dict[str, Any]]:
        if max_items <= 0:
            return []

        users: list[dict[str, Any]] = []
        next_token: str | None = None
        seen_tokens: set[str] = set()

        while len(users) < max_items:
            page_size = min(1000, max_items - len(users))
            params: dict[str, Any] = {
                "max_results": page_size,
                "user.fields": self.USER_FIELDS,
            }
            if next_token:
                params["pagination_token"] = next_token

            payload = self._request_json(path, params=params)
            page_data = payload.get("data", [])
            if not page_data:
                break

            users.extend(page_data)
            meta = payload.get("meta", {})
            next_token = meta.get("next_token")
            if not next_token:
                break
            if next_token in seen_tokens:
                break
            seen_tokens.add(next_token)

        return users[:max_items]

    def get_user_tweets(self, user_id: str, max_posts: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        return self._paginate_tweets(f"users/{user_id}/tweets", max_posts)

    def get_user_liked_tweets(
        self,
        user_id: str,
        max_posts: int,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        return self._paginate_tweets(f"users/{user_id}/liked_tweets", max_posts)

    def get_user_bookmarks(
        self,
        user_id: str,
        max_posts: int,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        return self._paginate_tweets(f"users/{user_id}/bookmarks", max_posts)

    def get_user_followers(self, user_id: str, max_users: int) -> list[dict[str, Any]]:
        return self._paginate_users(f"users/{user_id}/followers", max_users)

    def get_user_following(self, user_id: str, max_users: int) -> list[dict[str, Any]]:
        return self._paginate_users(f"users/{user_id}/following", max_users)
