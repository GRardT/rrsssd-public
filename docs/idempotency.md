# Deduper idempotency

## Scope

The poller fetches both read and unread entries from the previous 48 hours every five minutes. Originally, embedding existence was the only processed marker. Duplicate entries were marked read without an embedding, so the next poll judged them again. Repeated `yes` events therefore did not represent distinct duplicate articles.

The ledger adds durable processing state without putting duplicate embeddings into candidate search. It does not introduce hard feed/category isolation or change the similarity thresholds. Semantic comparisons remain global to preserve cross-feed duplicates.

## State and transactions

`processed_entries` contains entry ID, outcome, matched entry ID, decision path, and timestamp. Outcomes include `duplicate`, `unique`, `deferred`, and `unjudged_fail_open`. Fail-open means the entry stays visible, not that a model established uniqueness.

- A row or existing embedding causes later polls to skip the entry. Existing embeddings require no backfill.
- Processing takes a PostgreSQL transaction-scoped advisory lock for the entry before the initial check. Each batch entry commits independently, including skipped entries so locks are released. Later failures cannot roll back prior successful entries.
- Duplicate state is recorded only after the Miniflux read action succeeds. Exact-hash calls with their own session also commit before returning.
- Duplicate state takes precedence over subsequent unique/deferred writes. The upsert resolves the winning row before removing any embedding belonging to a duplicate. This also removes a late poll embedding that was invisible to an earlier worker transaction.
- Source-priority replacement retains the preferred entry's embedding and records the retired entry as duplicate. Deferred local acceptance uses the same finalizer; it does not insert the preferred entry's already-existing embedding again.

These are committed-result idempotency guarantees, **not exactly-once external requests**. A crash or database failure after OpenRouter responded but before commit can cause a retry. Miniflux actions and PostgreSQL commits are not a distributed transaction. Pair caching/durable request-result storage would be a separate change; no successful-response cache is included here.

## Deferred local work

The local queue remains a file-backed queue intended for one deduper service instance. Do not run multiple workers against the same queue file.

- An existing queued pair counts as idempotent enqueue success.
- The worker waits for committed deferred state and an embedding before inference. A queue write made before a rolled-back poll transaction cannot prematurely resolve the entry.
- Local application takes the entry lock and rechecks readiness. Local `yes` uses normal source-priority handling.
- Confirmed duplicate actions use `pending_apply`; local no/error/drop settlement uses `pending_terminal`. These survive inference TTL expiry and retry database/Miniflux application without another inference.
- Errors, missing/read entries, and inference expiry settle deferred state using a fail-open unique outcome with an explicit `local_fallback_*` decision path. This is a visibility policy, not semantic proof of uniqueness.
- Legacy confirmed items without ledger state remain held for operator reconciliation; they do not block ready inference items. Surviving legacy terminal queue records are reconciled before removal.

Terminal-state retention is `max(LOOKBACK_DAYS + 2, ceil(POLL_LOOKBACK_HOURS / 24) + 1)` days. Deferred ledger rows and their embeddings are exempt from cleanup until settled, so an extended application outage cannot discard confirmed work. The normal candidate search still applies its own lookback.

Queue-file loss/corruption is not automatically reconstructed from PostgreSQL. Back up the queue together with the database; investigate orphaned deferred rows rather than deleting state blindly. A stale or missing candidate for a confirmed priority decision requires reconciliation and remains visible as pending application.

## Logging and metrics

Semantic routing remains unchanged: scores at or above 0.91 are automatic duplicates, scores below 0.82 are automatic uniques, and only the gray zone uses the LLM judge/fallback path. If required gray-zone candidate text is missing, the result stays explicitly unjudged/fail-open; a lower candidate's rejection cannot establish uniqueness.

`DEDUP_LOG_SKIPPED_ENTRIES=false` omits already-processed score records. Set true only for short diagnostic sessions. The setting is passed through Compose.

`/stats` distinguishes fetched, processed, failed, and skipped entries; reports gray-zone judgment latency; and includes ledger totals by outcome. Per-entry API-call/attempt/latency values accumulate across evaluated gray-zone candidates. These request counters are not counts of distinct duplicate stories.

## Tests

The PostgreSQL tests cover schema creation, state precedence, interleaved writes, lock lifetime, deferred retention and local priority finalization. They delete table contents, so point `RRSSSD_TEST_DATABASE_URL` at a disposable database, never at a real one. See the README for the commands.

## Rolling back

`init_database()` creates the table and indexes through `create_all()`. Going back to a version without the ledger is schema-compatible, but old code ignores it and reprocesses duplicates. Do not drop the table. Settle outstanding `pending_terminal` queue items first, because older workers do not understand that state.
