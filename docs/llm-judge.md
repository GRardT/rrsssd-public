# LLM judge and local fallback runbook

This project uses a two-stage gray-zone path:

1. OpenRouter live judge first
2. deferred local `llama-server` fallback second

The local path is not a peer to OpenRouter. It is used after retryable OpenRouter failure or intentional OpenRouter-disabled routing, and is constrained by queue TTL, cooldown, daily budget, Jellyfin activity, host load, and host temperature.

Gray-zone judgment coverage is the priority. Fail-open is the last-resort live-poll escape hatch when no OpenRouter or deferred local route can produce, or be scheduled to produce, a usable judgment.

## Current State

- there is no shadow mode
- there is no live cross-encoder stage
- OpenRouter is the primary gray-zone judge
- local `llama-server` is a deferred fallback only
- fallback is queued, never inline in the main decision path

Live route order:

1. preferred discovered `:free` models
2. remaining discovered `:free` models
3. retry retryable failures with backoff
4. `openrouter/free` as the last-resort router fallback
5. if still unusable, enqueue the top failed pair for deferred local fallback when eligible
6. if neither live nor deferred judgment is available, fail open as unjudged

If `LLM_JUDGE_ENABLED=false`, gray-zone entries skip OpenRouter entirely and route directly to deferred local fallback when `LOCAL_JUDGE_ENABLED=true`.

## Required Environment

Set these in `.env`:

```env
LLM_JUDGE_ENABLED=true
LLM_JUDGE_URL=https://openrouter.ai/api/v1/chat/completions
LLM_JUDGE_MODELS_URL=https://openrouter.ai/api/v1/models
LLM_JUDGE_API_KEY=your-openrouter-api-key
LLM_JUDGE_PREFERRED_MODELS=stepfun/step-3.5-flash:free
LLM_JUDGE_ROUTER_FALLBACK_MODEL=openrouter/free
LLM_JUDGE_TIMEOUT_SECONDS=45
LLM_JUDGE_MAX_RETRIES=1
LLM_JUDGE_RETRY_BACKOFF_SECONDS=1.0
LLM_JUDGE_RATE_LIMIT_BACKOFF_SECONDS=8.0
LLM_JUDGE_POOL_REFRESH_MINUTES=15
LLM_JUDGE_MODEL_COOLDOWN_MINUTES=15
LLM_JUDGE_CONTENT_CHARS=1000
LLM_JUDGE_TEMPERATURE=0.0
LLM_JUDGE_TOP_P=1.0
LLM_JUDGE_SITE_URL=https://localhost/rrsssd
LLM_JUDGE_APP_NAME=rrsssd
LOCAL_JUDGE_ENABLED=true
LOCAL_JUDGE_URL=http://host.docker.internal:8082/v1/chat/completions
LOCAL_JUDGE_TIMEOUT_SECONDS=120
LOCAL_JUDGE_QUEUE_TTL_HOURS=4
LOCAL_JUDGE_COOLDOWN_MINUTES=20
LOCAL_JUDGE_DAILY_CAP=20
LOCAL_JUDGE_CHECK_MINUTES=5
LOCAL_JUDGE_TEMP_THRESHOLD_C=65.0
LOCAL_JUDGE_LOAD_THRESHOLD_1M=2.5
LOCAL_JUDGE_PARSE_FAILURES_RETENTION_DAYS=14
LOCAL_JUDGE_METRICS_INTERVAL_MINUTES=1
LOCAL_JUDGE_METRICS_RETENTION_DAYS=7
LOCAL_JUDGE_ATTRIBUTION_RETENTION_DAYS=7
JELLYFIN_URL=http://host.docker.internal:8096
JELLYFIN_API_KEY=your-jellyfin-api-key
```

Keep both `LOCAL_JUDGE_URL` and the native-service `JELLYFIN_URL` on `host.docker.internal`. Do not pin a Docker bridge gateway IP in `.env`; the rrsssd bridge can be recreated, and the old gateway path can stop working without the app code changing. Restrict host ports 8082 and 8096 to the current rrsssd bridge in UFW.

## Bring Up

```bash
docker compose -f docker-compose.yml -f docker-compose.local-judge.yml up -d --build
curl http://127.0.0.1:8800/health
curl http://127.0.0.1:8800/config
curl http://127.0.0.1:8800/stats
```

## Local Fallback Maintenance

When the deduper is rebuilt from a clean state:

- wiping `var/deduper/` resets the local queue state and the local daily-usage counters
- recreating the Docker network may require refreshing the UFW allow rule for the new rrsssd `br-*` bridge interface

Recommended operator sequence after a full reset:

```bash
docker network inspect rrsssd_rrsssd-network
sudo ufw allow in on br-<current-network-id-prefix> to any port 8082 proto tcp comment 'rrsssd deduper -> llama-server'
sudo ufw allow in on br-<current-network-id-prefix> to any port 8096 proto tcp comment 'rrsssd deduper -> host jellyfin'
sudo ufw status numbered
docker compose up -d --build deduper
curl http://127.0.0.1:8800/health
```

If the local fallback queue is growing, check container reachability to
`host.docker.internal:8082` for `local_service_unavailable` and
`host.docker.internal:8096` for `jellyfin_api_error` before touching the
fallback logic.

## What To Watch

Watch these OpenRouter counters in `/stats`:

- `last_poll_llm_calls`
- `last_poll_llm_pool_calls`
- `last_poll_llm_router_fallback_calls`
- `last_poll_llm_rate_limits`
- `last_poll_llm_failures`
- `last_poll_llm_fail_open_uniques`
- `last_poll_judgment_deferred_local`
- `last_poll_unjudged_fail_open`
- `last_poll_llm_retries`
- `pool_refreshes`
- `pool_refresh_failures`
- `cooldown_activations`
- `active_model_order`
- `cooled_down_models`
- `last_model`
- `last_requested_model`
- `last_error`

Watch these local fallback fields in `/stats` and `/health`:

- `queue_pending`
- `queue_pending_apply`
- `daily_attempts_used`
- `cooldown_until`
- `last_block_reason`
- `current_load_1m`
- `current_temp_c`
- `jellyfin_active_sessions`
- `telemetry_last_sample_at`
- `telemetry_write_error_count`

Watch these logs:

- `var/deduper/dedup_scores_YYYY-MM-DD.log`
- `var/deduper/llm_judge_YYYY-MM-DD.log`
- `var/deduper/local_fallback_YYYY-MM-DD.log`
- `var/deduper/local_fallback_metrics_YYYY-MM-DD.log`
- `var/deduper/local_fallback_attribution_YYYY-MM-DD.log`
- `var/deduper/local_parse_failures_YYYY-MM-DD.log`

Local-fallback log responsibilities:

- `local_fallback_*.log`
  - queue admissions
  - queue drops
  - worker-empty / worker-blocked events
  - local judge attempts
  - duplicate apply retries
- `local_fallback_metrics_*.log`
  - minute-level load/temp/Jellyfin snapshots
  - queue depth
  - budget usage
  - current blocker state
- `local_fallback_attribution_*.log`
  - top host CPU processes for each minute
  - top Docker containers for each minute
  - attribution lookup errors if a source is unavailable
- `local_parse_failures_*.log`
  - full raw local-model output for local parse failures only
  - pair ids and titles
  - score, finish reason, error type
  - compact previews of the compared article blobs

## Failure Semantics

Retryable OpenRouter failures:

- transport problems
- timeouts
- `429`
- `5xx`

Non-retryable failures:

- non-rate-limit `4xx`

Deferred local fallback admission rules:

- retryable OpenRouter failures and intentional OpenRouter-disabled routing can enqueue
- only the top failed pair is queued
- one local attempt per pair
- queue items older than `LOCAL_JUDGE_QUEUE_TTL_HOURS` are dropped
- read or missing entries are dropped when revisited
- local inference is blocked by Jellyfin playback, load threshold, temp threshold, cooldown, daily cap, or service unavailability

Live semantic routing rules:

- `score >= BI_ENCODER_UPPER_THRESHOLD` => duplicate immediately
- `score < BI_ENCODER_LOWER_THRESHOLD` => unique immediately
- `BI_ENCODER_LOWER_THRESHOLD <= score < BI_ENCODER_UPPER_THRESHOLD` => OpenRouter judge, then deferred local fallback if OpenRouter fails retryably
- if OpenRouter is disabled intentionally, gray-zone entries route directly to deferred local fallback

If both OpenRouter and the deferred local path fail to produce a usable result, the pipeline remains fail-open for the live article decision. Treat this as `unjudged_fail_open`, not as a confident unique judgment.

## Historical Telemetry

`local_fallback_metrics_YYYY-MM-DD.log` is the tuning log for host impact. It writes one JSON row per sample interval and rotates daily with retention cleanup.

Each row includes:

- timestamp
- `load_1m`
- `temp_c`
- `jellyfin_active_sessions`
- queue depth
- daily attempts used
- worker state
- last block reason
- sample kind

Use it to answer:

- how long the host stays warm after local inference
- whether the current cooldown is too conservative
- whether Jellyfin usage overlaps with hotter baselines
- whether the local budget can be increased without noticeable impact

`local_fallback_attribution_YYYY-MM-DD.log` is the companion attribution log. It writes one JSON row per minute with the top host CPU processes and the top Docker containers at that moment so a spike can be traced back to actual workload.

`local_parse_failures_YYYY-MM-DD.log` is the parse-failure audit log. It keeps the full raw local-model output, titles, pair ids, score, finish reason, and compact article previews for local parse failures only. It rotates daily with `14`-day retention.

Attribution data source details:

- host `/proc` is mounted read-only at `/host/proc`
- host thermal zones are mounted read-only at `/host/sys/class/thermal`
- host Docker container metadata is mounted read-only at `/host/var/lib/docker/containers`

These mounts come from `docker-compose.local-judge.yml` and are observability-only. They do not participate in scoring or dedupe decisions.

Recommended operator workflow after a suspicious spike:

1. Find the timestamp in `local_fallback_metrics_*.log`.
2. Check the same timestamp in `local_fallback_attribution_*.log`.
3. Confirm whether local fallback was active or blocked in `local_fallback_*.log`.
4. If the local model returned unusable text, inspect `local_parse_failures_*.log`.

## Useful Commands

```bash
curl http://127.0.0.1:8800/health
curl http://127.0.0.1:8800/stats
curl http://127.0.0.1:8800/local-fallback/queue
curl -X POST http://127.0.0.1:8800/local-fallback/run-once
tail -n 50 var/deduper/llm_judge_$(date +%F).log
tail -n 50 var/deduper/local_fallback_$(date +%F).log
tail -n 50 var/deduper/local_fallback_metrics_$(date +%F).log
tail -n 50 var/deduper/local_fallback_attribution_$(date +%F).log
tail -n 50 var/deduper/local_parse_failures_$(date +%F).log
```

`/local-fallback/enqueue-test` exists for controlled acceptance testing and is not part of normal operations.

Generate a standalone HTML report for the current window:

```bash
python scripts/report_local_fallback.py --hours 24
```
