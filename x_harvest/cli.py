from __future__ import annotations

import argparse
import json
import sys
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
    deduped = sorted(set(usernames))
    return deduped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Harvest public X profile/tweet data and upload to Backblaze B2."
    )
    parser.add_argument("--usernames", help="Comma separated X usernames.")
    parser.add_argument("--usernames-file", help="Path to text file with one username per line.")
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
    return parser


def main() -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    from .config import AppConfig
    from .pipeline import HarvestPipeline

    usernames = _read_usernames(args.usernames, args.usernames_file)
    if not usernames:
        parser.error("No usernames provided. Use --usernames or --usernames-file.")

    try:
        config = AppConfig.from_env(require_backblaze=not args.dry_run)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    pipeline = HarvestPipeline(config)
    summaries: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []

    for username in usernames:
        try:
            summary = pipeline.run_for_user(
                username=username,
                max_posts=args.max_posts,
                max_followers=args.max_followers,
                max_following=args.max_following,
                max_liked_posts=args.max_liked_posts,
                max_bookmarks=args.max_bookmarks,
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
