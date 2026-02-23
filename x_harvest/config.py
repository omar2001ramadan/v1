from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional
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
class AppConfig:
    x_api: XApiConfig
    proxy: ProxyConfig
    backblaze: BackblazeConfig | None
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
