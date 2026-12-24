# rrsssd

Self-hosted filter that removes repeated news from an RSS reader.

Several outlets usually cover the same story. rrsssd sits next to [Miniflux](https://miniflux.app), compares every new article with the ones from the last few days, and marks the repeats as read before they reach your phone.

It runs on a repurposed laptop with other services, so it is built to stay small, bind only to private addresses and survive restarts and upstream failures.

## How it works

```
 feeds ──> Miniflux ──────────> phone / reader apps
              │  ▲
   new entries│  │mark duplicates as read
              ▼  │
           deduper ──> PostgreSQL + pgvector
              │
              └─ gray zone only ──> LLM judge ──> local model queue
```

Every five minutes the deduper fetches recent entries and, for each new one:

1. Extracts the article text. An identical text hash is a duplicate.
2. Embeds it on the CPU with `BAAI/bge-small-en-v1.5` and finds the closest recent articles with pgvector.
3. Decides by similarity:

| Score | Decision |
|---|---|
| 0.91 or more | Duplicate |
| 0.82 to 0.91 | Ask an LLM: same story, yes or no? |
| Below 0.82 | New story |

In five days of my own feeds (19–23 December 2026) it found repeats for 107 of 425 entries. 145 fell in the gray zone, and the remote judge settled 128 of them.

## Design decisions

- **When in doubt, show the article.** A missed duplicate is a small annoyance; a hidden story is a real loss. If no judge can answer, the entry stays unread and is logged as unjudged, not as unique.
- **The LLM is optional and expected to fail.** The judge rotates through OpenRouter's free models with retries and cooldowns. Without it, clear cases still work.
- **The local model gets out of the way.** Failed judgments can go to a queue served by `llama-server` on the same host. It runs one job at a time, only when Jellyfin is idle and load and temperature are low, with a daily limit.
- **The local model was chosen by testing.** I ran 16 models in 61 configurations on the server's own CPU, against 60 pairs I reviewed by hand. To my surprise, Qwen3 1.7B beat newer ones such as Qwen3.5, Gemma 4 and Ling 3.0. See [the full benchmark](docs/local-judge-benchmark.md).
- **Each entry is settled once.** Outcomes are stored in PostgreSQL under a per-entry advisory lock and committed one by one, so a crash neither loses finished work nor judges it again. See [docs/idempotency.md](docs/idempotency.md).
- **Private by default.** Every port binds to `127.0.0.1`. To read from other devices, bind Miniflux to a VPN address such as Tailscale's instead of opening it to the internet.

## Services

| Service | Role | Default address |
|---|---|---|
| `miniflux` + `postgres-miniflux` | RSS server and its database | `127.0.0.1:8380` |
| `deduper` | FastAPI service with the scheduler and pipeline | `127.0.0.1:8800` |
| `postgres-vectors` | Embeddings and processing state | `127.0.0.1:55433` |

I read through my own fork of [ReactFlux](https://github.com/electh/ReactFlux), which is not included. Any Miniflux client works.

## Getting started

You need Docker with Compose. The first build downloads PyTorch for CPU and the embedding model, so it takes a while.

```bash
cp .env.example .env          # set your own passwords
docker compose up -d miniflux
```

Sign in at <http://127.0.0.1:8380>, create a key under **Settings > API Keys**, and save it in `.env` as `MINIFLUX_API_TOKEN`. Then start the rest:

```bash
docker compose up -d --build
curl http://127.0.0.1:8800/health
```

Add your feeds in Miniflux. The first poll runs shortly after.

### Turning on the LLM judge

Set `LLM_JUDGE_ENABLED=true` and `LLM_JUDGE_API_KEY` in `.env`. The titles and first 1,000 characters of both articles are sent to OpenRouter.

For the local queue, also set `LOCAL_JUDGE_ENABLED=true` and the Jellyfin address and key, then start with the extra file:

```bash
docker compose -f docker-compose.yml -f docker-compose.local-judge.yml up -d
```

That file gives the deduper read-only access to host CPU, temperature and container metadata. Read the warning in it first. [docs/llm-judge.md](docs/llm-judge.md) covers operation and troubleshooting.

## Configuration

Everything is set in `.env`, and [.env.example](.env.example) documents each value. The ones worth knowing:

| Variable | Default | Meaning |
|---|---|---|
| `BI_ENCODER_UPPER_THRESHOLD` | `0.91` | At or above this, duplicate |
| `BI_ENCODER_LOWER_THRESHOLD` | `0.82` | Below this, new story |
| `LOOKBACK_DAYS` | `5` | How far back to compare |
| `POLL_INTERVAL_MINUTES` | `5` | How often to check |
| `SOURCE_PRIORITY_MODE` | `off` | `enforce` keeps the version from the feed you prefer |

Changing the embedding model means starting over with `scripts/reset_embeddings.py`, because scores are not comparable between models.

## Checking its decisions

Every decision is written to daily JSON logs in `var/deduper/`, with the score, the matched article and the model that answered.

```bash
python scripts/view_scores.py --near-miss    # pairs in the gray zone (needs rich)
python scripts/evaluate_quality.py sample    # draw a sample to label by hand
```

`/stats` has the live counters.

## Tests

```bash
pip install pytest -r deduper/requirements.txt
export PYTHONPATH=deduper MINIFLUX_API_KEY=test LLM_JUDGE_ENABLED=false LOCAL_JUDGE_ENABLED=false
python -m pytest tests
```

The database tests are skipped unless `RRSSSD_TEST_DATABASE_URL` points to a **disposable** PostgreSQL with pgvector, because they delete table contents. CI runs all of them.

## Limits

- The thresholds are tuned for my own feeds, and the embedding model is English-first. Yours may need different values.
- The local queue is a file, so run a single deduper instance.
- Miniflux and PostgreSQL do not share a transaction. A crash at the wrong moment can repeat an LLM call, but not lose an entry.
