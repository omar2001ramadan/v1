from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv


def _read_usernames(usernames_arg: str | None, usernames_file: str | None) -> list[str]:
    usernames: list[str] = []
    if usernames_arg:
        usernames.extend([u.strip().lstrip("@") for u in usernames_arg.split(",") if u.strip()])
    if usernames_file:
        path = Path(usernames_file).expanduser().resolve()
        lines = path.read_text(encoding="utf-8").splitlines()
        usernames.extend([line.strip().lstrip("@") for line in lines if line.strip() and not line.strip().startswith("#")])
    return sorted(set(usernames))


def _parse_lang_allowlist(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    out = [part.strip().lower() for part in value.split(",") if part.strip()]
    return tuple(out)


def _require_option(parser: argparse.ArgumentParser, value: str | None, option_name: str) -> str:
    if value:
        return value
    parser.error(f"Missing required option: {option_name}")
    raise RuntimeError("unreachable")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Harvest public X profile/tweet data and upload to Backblaze B2."
    )
    parser.add_argument("--usernames", help="Comma separated X usernames.")
    parser.add_argument("--usernames-file", help="Path to text file with one username per line.")
    parser.add_argument(
        "--ingest-mode",
        choices=["scraper_web", "scraper_jsonl"],
        default="scraper_web",
        help="Choose ingestion backend. Default is scraper_web (no X API calls).",
    )
    parser.add_argument(
        "--scraper-input-jsonl",
        default=None,
        help="Use legacy scraper JSONL ingestion path.",
    )

    parser.add_argument(
        "--accounts-config-file",
        default=os.getenv("ACCOUNTS_CONFIG_FILE", "accounts_config.json"),
        help="Account cookie/header JSON for scraper_web mode.",
    )
    parser.add_argument(
        "--scraper-timeout-seconds",
        type=float,
        default=float(os.getenv("SCRAPER_TIMEOUT_SECONDS", "15")),
        help="HTTP timeout seconds for scraper_web mode.",
    )
    parser.add_argument(
        "--scraper-max-retries",
        type=int,
        default=int(os.getenv("SCRAPER_MAX_RETRIES", "4")),
        help="Max retries per GraphQL request in scraper_web mode.",
    )
    parser.add_argument(
        "--scraper-user-by-screen-name-url",
        default=os.getenv("SCRAPER_USER_BY_SCREEN_NAME_URL"),
        help="GraphQL URL for user lookup by screen_name.",
    )
    parser.add_argument(
        "--scraper-user-tweets-url",
        default=os.getenv("SCRAPER_USER_TWEETS_URL"),
        help="GraphQL URL for user tweets timeline.",
    )
    parser.add_argument(
        "--scraper-followers-url",
        default=os.getenv("SCRAPER_FOLLOWERS_URL"),
        help="GraphQL URL for followers timeline.",
    )
    parser.add_argument(
        "--scraper-following-url",
        default=os.getenv("SCRAPER_FOLLOWING_URL"),
        help="GraphQL URL for following timeline.",
    )
    parser.add_argument(
        "--scraper-likes-url",
        default=os.getenv("SCRAPER_LIKES_URL"),
        help="GraphQL URL for user likes timeline.",
    )
    parser.add_argument(
        "--scraper-bookmarks-url",
        default=os.getenv("SCRAPER_BOOKMARKS_URL"),
        help="GraphQL URL for bookmarks timeline.",
    )

    parser.add_argument("--max-posts", type=int, default=None, help="Max posts per user (default: MAX_POSTS env).")
    parser.add_argument(
        "--max-followers",
        type=int,
        default=None,
        help="Max followers to collect per user (default: MAX_FOLLOWERS env).",
    )
    parser.add_argument(
        "--max-following",
        type=int,
        default=None,
        help="Max following to collect per user (default: MAX_FOLLOWING env).",
    )
    parser.add_argument(
        "--max-liked-posts",
        type=int,
        default=None,
        help="Max liked posts to collect per user (default: MAX_LIKED_POSTS env).",
    )
    parser.add_argument(
        "--max-bookmarks",
        type=int,
        default=None,
        help="Max bookmarks to collect per user (default: MAX_BOOKMARKS env).",
    )

    parser.add_argument("--local-output-dir", default=None, help="Also write one JSON file per user locally.")
    parser.add_argument("--dry-run", action="store_true", help="Do not upload to Backblaze; only local processing.")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop on first failed username.")

    parser.add_argument("--lang-allowlist", default=None, help="Comma list of allowed post languages (e.g. en,es).")
    parser.add_argument("--start-time-utc", default=None, help="Keep posts with created_at >= this ISO UTC timestamp.")
    parser.add_argument("--end-time-utc", default=None, help="Keep posts with created_at <= this ISO UTC timestamp.")
    parser.add_argument("--exclude-replies", action="store_true", help="Drop reply posts.")
    parser.add_argument("--exclude-reposts", action="store_true", help="Drop repost/retweet posts.")
    parser.add_argument("--require-media", action="store_true", help="Keep only posts with media attachments.")
    parser.add_argument("--require-text", action="store_true", help="Keep only posts with non-empty text.")
    parser.add_argument("--min-like-count", type=int, default=None, help="Keep posts with like_count >= this value.")
    parser.add_argument(
        "--min-impression-count",
        type=int,
        default=None,
        help="Keep posts with impression_count >= this value.",
    )
    parser.add_argument("--us-only", action="store_true", help="Keep only posts with place.country_code=US.")
    parser.add_argument(
        "--allow-missing-geo-in-us-only",
        action="store_true",
        help="With --us-only, keep posts that have no place geo instead of dropping them.",
    )
    return parser


def _build_filters(args: argparse.Namespace):
    from .config import HarvestFilterConfig

    filters = HarvestFilterConfig.from_env()
    if args.lang_allowlist is not None:
        filters = replace(filters, lang_allowlist=_parse_lang_allowlist(args.lang_allowlist) or ())
    if args.start_time_utc is not None:
        filters = replace(filters, start_time_utc=args.start_time_utc)
    if args.end_time_utc is not None:
        filters = replace(filters, end_time_utc=args.end_time_utc)
    if args.exclude_replies:
        filters = replace(filters, exclude_replies=True)
    if args.exclude_reposts:
        filters = replace(filters, exclude_reposts=True)
    if args.require_media:
        filters = replace(filters, require_media=True)
    if args.require_text:
        filters = replace(filters, require_text=True)
    if args.min_like_count is not None:
        filters = replace(filters, min_like_count=max(0, int(args.min_like_count)))
    if args.min_impression_count is not None:
        filters = replace(filters, min_impression_count=max(0, int(args.min_impression_count)))
    if args.us_only:
        filters = replace(filters, us_only=True)
    if args.allow_missing_geo_in_us_only:
        filters = replace(filters, require_geo_for_us=False)
    return filters


def main() -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()

    from .config import BackblazeConfig, ProxyConfig

    usernames = _read_usernames(args.usernames, args.usernames_file)
    filters = _build_filters(args)

    if args.ingest_mode == "scraper_jsonl":
        if not args.scraper_input_jsonl:
            parser.error("--scraper-input-jsonl is required when --ingest-mode scraper_jsonl is selected.")
        from .scraper_adapter import ScraperAdapterPipeline

        try:
            backblaze_cfg = None if args.dry_run else BackblazeConfig.from_env()
        except ValueError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

        adapter = ScraperAdapterPipeline(backblaze=backblaze_cfg)
        result = adapter.run(
            input_jsonl=args.scraper_input_jsonl,
            usernames=(usernames if usernames else None),
            local_output_dir=args.local_output_dir,
            dry_run=args.dry_run,
            filters=filters,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("failed") else 0

    if not usernames:
        parser.error("No usernames provided. Use --usernames or --usernames-file.")

    try:
        backblaze_cfg = None if args.dry_run else BackblazeConfig.from_env()
        proxy_cfg = ProxyConfig.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    from .scraper_web_pipeline import ScraperWebPipeline

    user_by_screen_name_url = _require_option(parser, args.scraper_user_by_screen_name_url, "--scraper-user-by-screen-name-url")
    user_tweets_url = _require_option(parser, args.scraper_user_tweets_url, "--scraper-user-tweets-url")
    followers_url = _require_option(parser, args.scraper_followers_url, "--scraper-followers-url")
    following_url = _require_option(parser, args.scraper_following_url, "--scraper-following-url")
    likes_url = _require_option(parser, args.scraper_likes_url, "--scraper-likes-url")
    bookmarks_url = _require_option(parser, args.scraper_bookmarks_url, "--scraper-bookmarks-url")

    max_posts = args.max_posts if args.max_posts is not None else int(os.getenv("MAX_POSTS", "500"))
    max_followers = args.max_followers if args.max_followers is not None else int(os.getenv("MAX_FOLLOWERS", "5000"))
    max_following = args.max_following if args.max_following is not None else int(os.getenv("MAX_FOLLOWING", "5000"))
    max_liked_posts = args.max_liked_posts if args.max_liked_posts is not None else int(os.getenv("MAX_LIKED_POSTS", "500"))
    max_bookmarks = args.max_bookmarks if args.max_bookmarks is not None else int(os.getenv("MAX_BOOKMARKS", "500"))

    pipeline = ScraperWebPipeline(
        backblaze=backblaze_cfg,
        proxy_cfg=proxy_cfg,
        accounts_config_file=args.accounts_config_file,
        user_by_screen_name_url=user_by_screen_name_url,
        user_tweets_url=user_tweets_url,
        followers_url=followers_url,
        following_url=following_url,
        likes_url=likes_url,
        bookmarks_url=bookmarks_url,
        timeout_seconds=args.scraper_timeout_seconds,
        max_retries=args.scraper_max_retries,
    )

    summaries: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []

    for username in usernames:
        try:
            summary = pipeline.run_for_user(
                username=username,
                max_posts=max_posts,
                max_followers=max_followers,
                max_following=max_following,
                max_liked_posts=max_liked_posts,
                max_bookmarks=max_bookmarks,
                filters=filters,
                local_output_dir=args.local_output_dir,
                dry_run=args.dry_run,
            )
            summaries.append(summary)
            print(json.dumps({"status": "ok", **summary}, ensure_ascii=False))
        except Exception as exc:  # pragma: no cover - operational path
            error = {"username": username, "error": str(exc)}
            failures.append(error)
            print(json.dumps({"status": "error", **error}, ensure_ascii=False), file=sys.stderr)
            if args.stop_on_error:
                break

    output = {"processed": len(summaries), "failed": len(failures), "results": summaries, "failures": failures}
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
