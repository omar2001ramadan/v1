# X Harvest -> Backblaze B2

This project collects public X account data (profile + post history), extracts structured features, and uploads one JSON document per account to Backblaze B2.

It supports routing X API calls through an Oxylabs proxy.

## Project Layout

- `x_harvest/`: harvesting pipeline, API client, feature extraction, Backblaze upload, and CLIs.
- `x_harvest/training/`: modular training stack:
  - `config.py` (dataclasses/constants/parsers)
  - `data.py` (harvest-to-tensor preparation, semantic backbone adapters)
  - `model.py` (encoders + trajectory head)
  - `losses.py` (primary/aux losses)
  - `metrics.py` (evaluation + local virality)
  - `trainer.py` (Stage A/B orchestration)
- `x_harvest/training_pipeline.py`: backward-compatible shim that re-exports from `x_harvest/training/pipeline.py`.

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

- `X_BEARER_TOKEN`
- `B2_KEY_ID`
- `B2_APPLICATION_KEY`
- `B2_BUCKET`

When running with `--dry-run`, Backblaze credentials are optional.

Oxylabs options:

- Either set `OX_PROXY_URL`
- Or set `OX_USERNAME`, `OX_PASSWORD`, `OX_HOST`, `OX_PORT`, `OX_SCHEME`
- Set `OX_PROXY_ENABLED=true` to force proxy routing

Collection limits:

- `MAX_POSTS`
- `MAX_FOLLOWERS`
- `MAX_FOLLOWING`
- `MAX_LIKED_POSTS`
- `MAX_BOOKMARKS`

## Run

Single/multiple usernames:

```bash
x-harvest --usernames elonmusk,nasa --max-posts 800
```

With network + likes/bookmarks limits:

```bash
x-harvest \
  --usernames nasa \
  --max-posts 800 \
  --max-followers 5000 \
  --max-following 5000 \
  --max-liked-posts 500 \
  --max-bookmarks 500
```

From file (one username per line):

```bash
x-harvest --usernames-file usernames.txt --max-posts 1000
```

Local JSON output in addition to B2 upload:

```bash
x-harvest --usernames nasa --local-output-dir ./out
```

Dry run (no Backblaze upload):

```bash
x-harvest --usernames nasa --dry-run --local-output-dir ./out
```

## Train Trajectory Model

The training pipeline follows an incremental trajectory setup:
- Targets are per-segment log-increments (`log(1 + Δimpressions)`).
- Content representation uses frozen open-weight semantic backbones (text + vision) and a graph-structure GNN encoder over `network.graph`.
- Loss supports `huber`, `log_mse`, `nll`, or `quantile` as the primary objective.
- Evaluation reports both increment RMSE and reconstructed cumulative RMSE.
- Local virality is evaluated as account/community-relative top-quantile exceedance with shrinkage and Monte Carlo probability.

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

If you want an offline fallback (no backbone downloads), add:

```bash
--allow-backbone-fallback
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

- This implementation uses X API v2. The Bearer token must have sufficient access for the requested fields/endpoints.
- Bookmarks are private in X API and are only retrievable for the authenticated user with proper scopes; they are not available for arbitrary third-party accounts.
- Liked-post access may depend on your token type and scopes. If unavailable, the pipeline records the endpoint error in `collection_errors`.
- Collect only data you are authorized to collect and process.
