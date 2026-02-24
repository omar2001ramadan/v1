# X Harvest -> Backblaze B2

This project collects public X account data (profile + post history), extracts structured features, and uploads one JSON document per account to Backblaze B2.

It is scraper-first (no X API calls) and supports Oxylabs proxy routing.

## Project Layout

- `x_harvest/`: scraper-based harvesting pipeline, feature extraction, Backblaze upload, and CLIs.
- `training/`: modular training stack:
  - `config.py` (dataclasses/constants/parsers)
  - `data.py` (harvest-to-tensor preparation, semantic backbone adapters)
  - `model.py` (encoders + trajectory head)
  - `losses.py` (primary/aux losses)
  - `metrics.py` (evaluation + local virality)
  - `trainer.py` (Stage A/B orchestration)
- `x_harvest/training_pipeline.py`: backward-compatible shim that re-exports from `training/pipeline.py`.

## What gets extracted

- Profile metadata: username, name, bio, location, verified/protected flags, profile image URL, follower/following/tweet/list counts, account age, and ratio features.
- Post-level metadata/content: post id, text, created timestamp, language, conversation ids, metrics (likes, replies, reposts, quotes, bookmarks, impressions), hashtags, mentions, links, image URLs, video preview URLs, and attached media objects.
- History/frequency features: post cadence over time, posts in last 7/30/90 days, hourly and weekday distributions, language mix, top hashtags/mentions, engagement totals/averages, and content mix rates.
- Follower/following network: one-hop follower/following lists with normalized user metadata plus graph `nodes`/`edges` and mutual-connection metrics.
- Liked posts and bookmarked posts (when token scopes/permissions allow).
- Follower growth time series: persistent snapshots of follower/following/tweet counts per run, stored in Backblaze and appended over time.

## Setup

1. Create and activate a Python environment.
2. Install the package:

```bash
pip install -e .
```

Install training dependencies when needed:

```bash
pip install -e .[train]
```

3. Copy env template and fill credentials:

```bash
cp .env.example .env
```

Required env vars:

- `B2_KEY_ID`
- `B2_APPLICATION_KEY`
- `B2_BUCKET`

When running with `--dry-run`, Backblaze credentials are optional.

Oxylabs options:

- Either set `OX_PROXY_URL`
- Or set `OX_USERNAME`, `OX_PASSWORD`, `OX_HOST`, `OX_PORT`, `OX_SCHEME`
- Set `OX_PROXY_ENABLED=true` to force proxy routing

Scraper-web mode (no X API calls):

- Single command scraping + canonical `x_harvest` output:

```bash
x-harvest \
  --ingest-mode scraper_web \
  --accounts-config-file ./accounts_config.json \
  --scraper-user-by-screen-name-url "$SCRAPER_USER_BY_SCREEN_NAME_URL" \
  --scraper-user-tweets-url "$SCRAPER_USER_TWEETS_URL" \
  --scraper-followers-url "$SCRAPER_FOLLOWERS_URL" \
  --scraper-following-url "$SCRAPER_FOLLOWING_URL" \
  --scraper-likes-url "$SCRAPER_LIKES_URL" \
  --scraper-bookmarks-url "$SCRAPER_BOOKMARKS_URL" \
  --usernames nasa,spacex \
  --dry-run \
  --local-output-dir ./out
```

Optional adapter mode from an existing scraper JSONL:

```bash
x-harvest \
  --ingest-mode scraper_jsonl \
  --scraper-input-jsonl ./dataset.jsonl \
  --usernames nasa,spacex \
  --local-output-dir ./out
```

Scraper endpoint URLs can be provided by CLI options above or env vars:

- `SCRAPER_USER_BY_SCREEN_NAME_URL`
- `SCRAPER_USER_TWEETS_URL`
- `SCRAPER_FOLLOWERS_URL`
- `SCRAPER_FOLLOWING_URL`
- `SCRAPER_LIKES_URL`
- `SCRAPER_BOOKMARKS_URL`

Collection limits:

- `MAX_POSTS`
- `MAX_FOLLOWERS`
- `MAX_FOLLOWING`
- `MAX_LIKED_POSTS`
- `MAX_BOOKMARKS`

## Run

Single/multiple usernames:

```bash
x-harvest --ingest-mode scraper_web --usernames elonmusk,nasa --max-posts 800
```

With network + likes/bookmarks limits:

```bash
x-harvest \
  --ingest-mode scraper_web \
  --scraper-user-by-screen-name-url "$SCRAPER_USER_BY_SCREEN_NAME_URL" \
  --scraper-user-tweets-url "$SCRAPER_USER_TWEETS_URL" \
  --scraper-followers-url "$SCRAPER_FOLLOWERS_URL" \
  --scraper-following-url "$SCRAPER_FOLLOWING_URL" \
  --scraper-likes-url "$SCRAPER_LIKES_URL" \
  --scraper-bookmarks-url "$SCRAPER_BOOKMARKS_URL" \
  --usernames nasa \
  --max-posts 800 \
  --max-followers 5000 \
  --max-following 5000 \
  --max-liked-posts 500 \
  --max-bookmarks 500
```

From file (one username per line):

```bash
x-harvest --ingest-mode scraper_web --usernames-file usernames.txt --max-posts 1000
```

Local JSON output in addition to B2 upload:

```bash
x-harvest --ingest-mode scraper_web --usernames nasa --local-output-dir ./out
```

Dry run (no Backblaze upload):

```bash
x-harvest --ingest-mode scraper_web --usernames nasa --dry-run --local-output-dir ./out
```

## Train Trajectory Model

The training pipeline follows an incremental trajectory setup:
- Targets are per-segment log-increments (`log(1 + Δimpressions)`).
- Content representation uses frozen open-weight semantic backbones (text + vision) and a graph-structure GNN encoder over `network.graph`.
- Primary objective supports `huber`, `log_mse`, `nll`, or `quantile`.
- Evaluation reports both increment RMSE and reconstructed cumulative RMSE.
- Local virality probability is evaluated with Monte Carlo when probabilistic objectives (`nll`/`quantile`) are used.

Example:

```bash
x-harvest-train \
  --data-dir ./out \
  --output-dir ./model_runs/run_001 \
  --horizons 10m,30m,1h,3h,6h,12h,24h,72h,168h \
  --mode prepost \
  --batch-size 128 \
  --stage-a-epochs 30 \
  --stage-b-epochs 8 \
  --text-backbone-model sentence-transformers/all-MiniLM-L6-v2 \
  --vision-backbone-model openai/clip-vit-base-patch32 \
  --primary-objective nll
```

Nowcasting mode (requires live offset):

```bash
x-harvest-train \
  --data-dir ./out \
  --output-dir ./model_runs/run_nowcast \
  --mode nowcast \
  --live-offset-hours 1 \
  --primary-objective huber \
  --horizons 10m,30m,1h,3h,6h,12h,24h,72h,168h
```

Outputs:
- `trajectory_model.pt`: trained model + preprocessing state.
- `training_summary.json`: split sizes, learning history, RMSE metrics, local virality metrics.

## Backblaze object layout

Objects are uploaded under:

`<B2_PREFIX>/<YYYY-MM-DD>/<username>_<UTC timestamp>.json`

Example:

`x-harvest/2026-02-23/nasa_20260223T195501Z.json`

## Notes

- This implementation is scraper-first and performs no X API calls.
- `scraper_jsonl` mode adapts legacy scraper output to the same training schema.
- Bookmarks are private and availability depends on the authenticated scraper account context.
- Collect only data you are authorized to collect and process.
