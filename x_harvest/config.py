from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import quote


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _csv_to_tuple(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    parts = [part.strip().lower() for part in value.split(",")]
    cleaned = [part for part in parts if part]
    return tuple(cleaned)


@dataclass(frozen=True)
class ProxyConfig:
    enabled: bool
    proxy_url: Optional[str]

    @staticmethod
    def from_env() -> "ProxyConfig":
        enabled = _as_bool(os.getenv("OX_PROXY_ENABLED"), default=True)
        direct = os.getenv("OX_PROXY_URL")
        if direct:
            return ProxyConfig(enabled=enabled, proxy_url=direct)

        username = os.getenv("OX_USERNAME")
        password = os.getenv("OX_PASSWORD")
        host = os.getenv("OX_HOST", "pr.oxylabs.io")
        port = os.getenv("OX_PORT", "7777")
        scheme = os.getenv("OX_SCHEME", "http")

        if username and password:
            encoded_user = quote(username, safe="")
            encoded_password = quote(password, safe="")
            proxy_url = f"{scheme}://{encoded_user}:{encoded_password}@{host}:{port}"
            return ProxyConfig(enabled=enabled, proxy_url=proxy_url)

        return ProxyConfig(enabled=False, proxy_url=None)


@dataclass(frozen=True)
class BackblazeConfig:
    key_id: str
    application_key: str
    bucket: str
    region: str
    endpoint: str
    prefix: str

    @staticmethod
    def from_env() -> "BackblazeConfig":
        region = os.getenv("B2_REGION", "us-west-004")
        endpoint = os.getenv("B2_ENDPOINT", f"https://s3.{region}.backblazeb2.com")
        return BackblazeConfig(
            key_id=_required_env("B2_KEY_ID"),
            application_key=_required_env("B2_APPLICATION_KEY"),
            bucket=_required_env("B2_BUCKET"),
            region=region,
            endpoint=endpoint,
            prefix=os.getenv("B2_PREFIX", "x-harvest"),
        )


@dataclass(frozen=True)
class XApiConfig:
    bearer_token: str
    base_url: str
    timeout_seconds: int

    @staticmethod
    def from_env() -> "XApiConfig":
        return XApiConfig(
            bearer_token=_required_env("X_BEARER_TOKEN"),
            base_url=os.getenv("X_API_BASE_URL", "https://api.twitter.com/2"),
            timeout_seconds=int(os.getenv("X_TIMEOUT_SECONDS", "30")),
        )


@dataclass(frozen=True)
class HarvestFilterConfig:
    lang_allowlist: tuple[str, ...]
    start_time_utc: str | None
    end_time_utc: str | None
    exclude_replies: bool
    exclude_reposts: bool
    require_media: bool
    require_text: bool
    min_like_count: int
    min_impression_count: int
    us_only: bool
    require_geo_for_us: bool

    @staticmethod
    def from_env() -> "HarvestFilterConfig":
        return HarvestFilterConfig(
            lang_allowlist=_csv_to_tuple(os.getenv("FILTER_LANG_ALLOWLIST")),
            start_time_utc=os.getenv("FILTER_START_TIME_UTC"),
            end_time_utc=os.getenv("FILTER_END_TIME_UTC"),
            exclude_replies=_as_bool(os.getenv("FILTER_EXCLUDE_REPLIES"), default=False),
            exclude_reposts=_as_bool(os.getenv("FILTER_EXCLUDE_REPOSTS"), default=False),
            require_media=_as_bool(os.getenv("FILTER_REQUIRE_MEDIA"), default=False),
            require_text=_as_bool(os.getenv("FILTER_REQUIRE_TEXT"), default=False),
            min_like_count=max(0, int(os.getenv("FILTER_MIN_LIKE_COUNT", "0"))),
            min_impression_count=max(0, int(os.getenv("FILTER_MIN_IMPRESSION_COUNT", "0"))),
            us_only=_as_bool(os.getenv("FILTER_US_ONLY"), default=False),
            require_geo_for_us=_as_bool(os.getenv("FILTER_REQUIRE_GEO_FOR_US"), default=True),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "lang_allowlist": list(self.lang_allowlist),
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "exclude_replies": self.exclude_replies,
            "exclude_reposts": self.exclude_reposts,
            "require_media": self.require_media,
            "require_text": self.require_text,
            "min_like_count": self.min_like_count,
            "min_impression_count": self.min_impression_count,
            "us_only": self.us_only,
            "require_geo_for_us": self.require_geo_for_us,
        }


@dataclass(frozen=True)
class AppConfig:
    x_api: XApiConfig
    proxy: ProxyConfig
    backblaze: BackblazeConfig | None
    filters: HarvestFilterConfig
    max_posts_default: int
    max_followers_default: int
    max_following_default: int
    max_liked_posts_default: int
    max_bookmarks_default: int

    @staticmethod
    def from_env(require_backblaze: bool = True) -> "AppConfig":
        backblaze = BackblazeConfig.from_env() if require_backblaze else AppConfig._optional_backblaze_from_env()
        return AppConfig(
            x_api=XApiConfig.from_env(),
            proxy=ProxyConfig.from_env(),
            backblaze=backblaze,
            filters=HarvestFilterConfig.from_env(),
            max_posts_default=int(os.getenv("MAX_POSTS", "500")),
            max_followers_default=int(os.getenv("MAX_FOLLOWERS", "5000")),
            max_following_default=int(os.getenv("MAX_FOLLOWING", "5000")),
            max_liked_posts_default=int(os.getenv("MAX_LIKED_POSTS", "500")),
            max_bookmarks_default=int(os.getenv("MAX_BOOKMARKS", "500")),
        )

    @staticmethod
    def _optional_backblaze_from_env() -> BackblazeConfig | None:
        key_id = os.getenv("B2_KEY_ID")
        application_key = os.getenv("B2_APPLICATION_KEY")
        bucket = os.getenv("B2_BUCKET")
        if key_id and application_key and bucket:
            return BackblazeConfig.from_env()
        return None
