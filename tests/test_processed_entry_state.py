#!/usr/bin/env python3
"""Database semantics for terminal dedupe processing state."""

import importlib
import os
import types
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

TEST_DATABASE_URL = os.environ.get("RRSSSD_TEST_DATABASE_URL")
if TEST_DATABASE_URL:
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    database = importlib.import_module("database")
else:
    database = types.SimpleNamespace()


@unittest.skipUnless(TEST_DATABASE_URL, "RRSSSD_TEST_DATABASE_URL is required")
class ProcessedEntryStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_database()

    def setUp(self):
        with database.SessionLocal() as db:
            db.query(database.ArticleEmbedding).delete()
            db.query(database.ProcessedEntry).delete()
            db.commit()

    def test_marking_terminal_outcome_makes_entry_processed(self):
        with database.SessionLocal() as db:
            self.assertFalse(database.entry_processed(db, 101))
            record = database.mark_entry_processed(
                db=db,
                miniflux_entry_id=101,
                outcome="duplicate",
                matched_entry_id=99,
                decision_path="llm_accept",
            )
            self.assertEqual(record.miniflux_entry_id, 101)
            db.commit()

        with database.SessionLocal() as db:
            self.assertTrue(database.entry_processed(db, 101))
            stored = db.get(database.ProcessedEntry, 101)
            self.assertEqual(stored.outcome, "duplicate")
            self.assertEqual(stored.matched_entry_id, 99)
            self.assertEqual(stored.decision_path, "llm_accept")

    def test_terminal_outcome_replaces_deferred_without_duplicate_row(self):
        with database.SessionLocal() as db:
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=202,
                outcome="deferred",
                matched_entry_id=200,
                decision_path="llm_failure_unique",
            )
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=202,
                outcome="unique",
                matched_entry_id=None,
                decision_path="local_fallback_reject",
            )
            db.commit()

        with database.SessionLocal() as db:
            self.assertEqual(db.query(database.ProcessedEntry).count(), 1)
            stored = db.get(database.ProcessedEntry, 202)
            self.assertEqual(stored.outcome, "unique")
            self.assertIsNone(stored.matched_entry_id)
            self.assertEqual(stored.decision_path, "local_fallback_reject")

    def test_late_unique_write_cannot_overwrite_duplicate_outcome(self):
        with database.SessionLocal() as db:
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=204,
                outcome="duplicate",
                matched_entry_id=201,
                decision_path="source_priority_replace",
            )
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=204,
                outcome="unique",
                matched_entry_id=203,
                decision_path="local_fallback_reject",
            )
            db.commit()

        with database.SessionLocal() as db:
            stored = db.get(database.ProcessedEntry, 204)
            self.assertEqual(stored.outcome, "duplicate")
            self.assertEqual(stored.matched_entry_id, 201)
            self.assertEqual(stored.decision_path, "source_priority_replace")

    def test_deferred_write_cannot_overwrite_terminal_outcome(self):
        with database.SessionLocal() as db:
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=203,
                outcome="duplicate",
                matched_entry_id=201,
                decision_path="local_fallback_accept",
            )
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=203,
                outcome="deferred",
                matched_entry_id=None,
                decision_path="llm_failure_unique",
            )
            db.commit()

        with database.SessionLocal() as db:
            stored = db.get(database.ProcessedEntry, 203)
            self.assertEqual(stored.outcome, "duplicate")
            self.assertEqual(stored.matched_entry_id, 201)
            self.assertEqual(stored.decision_path, "local_fallback_accept")

    def test_cleanup_removes_only_expired_processing_state(self):
        with database.SessionLocal() as db:
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=301,
                outcome="duplicate",
                matched_entry_id=300,
                decision_path="llm_accept",
            )
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=302,
                outcome="unique",
                matched_entry_id=None,
                decision_path="stored_unique",
            )
            old = db.get(database.ProcessedEntry, 301)
            old.processed_at = datetime.now() - timedelta(days=10)
            db.commit()

        with database.SessionLocal() as db:
            deleted = database.cleanup_old_processed_entries(db, days=7)

        with database.SessionLocal() as db:
            self.assertEqual(deleted, 1)
            self.assertFalse(database.entry_processed(db, 301))
            self.assertTrue(database.entry_processed(db, 302))

    def test_cleanup_preserves_deferred_state_and_embedding_for_pending_apply(self):
        with database.SessionLocal() as db:
            embedding = database.store_embedding(db, 601, 1, [0.5] * 384, "pending", "Pending")
            row = database.mark_entry_processed(db, 601, "deferred", 600, "llm_failure_unique")
            embedding.created_at = row.processed_at = database._naive_now() - timedelta(days=30)
            db.commit()
            database.cleanup_old_embeddings(db, days=7)
            database.cleanup_old_processed_entries(db, days=7)
        with database.SessionLocal() as db:
            self.assertTrue(database.entry_processed(db, 601))
            self.assertTrue(database.embedding_exists(db, 601))

    def test_processing_stats_report_terminal_outcomes(self):
        with database.SessionLocal() as db:
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=401,
                outcome="duplicate",
                matched_entry_id=400,
                decision_path="llm_accept",
            )
            database.mark_entry_processed(
                db=db,
                miniflux_entry_id=402,
                outcome="unique",
                matched_entry_id=None,
                decision_path="stored_unique",
            )
            db.commit()
            stats = database.get_processed_entry_stats(db)

        self.assertEqual(stats["processed_entries_total"], 2)
        self.assertEqual(stats["processed_entries_by_outcome"], {"duplicate": 1, "unique": 1})

    def test_late_poll_embedding_is_removed_when_duplicate_already_won(self):
        # Poll inserts an embedding not yet visible to the fallback transaction.
        with database.SessionLocal() as poll, database.SessionLocal() as worker:
            database.store_embedding(poll, 501, 1, [0.5] * 384, "body", "test")
            database.mark_entry_processed(worker, 501, "duplicate", 500, "local_fallback_accept")
            worker.commit()
            winner = database.mark_entry_processed(poll, 501, "deferred", 500, "llm_failure_unique")
            self.assertEqual(winner.outcome, "duplicate")
            poll.commit()
        with database.SessionLocal() as db:
            self.assertEqual(db.get(database.ProcessedEntry, 501).outcome, "duplicate")
            self.assertFalse(database.embedding_exists(db, 501))

    def test_entry_lock_is_exclusive_until_transaction_ends(self):
        with database.SessionLocal() as first, database.SessionLocal() as second:
            lock = getattr(database, "lock_entry_processing", lambda *args: None)
            lock(first, 502)
            query = database.text("SELECT pg_try_advisory_xact_lock(CAST(:key AS BIGINT))")
            self.assertFalse(second.execute(query, {"key": -502}).scalar())
            first.commit()
            self.assertTrue(second.execute(query, {"key": -502}).scalar())
            second.rollback()

    def test_processing_state_retention_covers_polling_window(self):
        self.assertEqual(
            database.processing_state_retention_days(
                candidate_lookback_days=5,
                poll_lookback_hours=48,
            ),
            7,
        )
        self.assertEqual(
            database.processing_state_retention_days(
                candidate_lookback_days=2,
                poll_lookback_hours=240,
            ),
            11,
        )

    def test_local_priority_replacement_preserves_existing_deferred_embedding(self):
        import tempfile
        import threading
        from pathlib import Path
        from datetime import timezone

        local = importlib.import_module("local_fallback")
        dedup = importlib.import_module("deduplicator")
        with database.SessionLocal() as db:
            database.store_embedding(db, 801, 1, [0.5] * 384, "current", "Preferred")
            database.store_embedding(db, 800, 2, [0.5] * 384, "candidate", "Other")
            database.mark_entry_processed(db, 801, "deferred", 800, "llm_failure_unique")
            db.commit()
        read_ids = []
        entry = SimpleNamespace(id=801, feed_id=1, title="Preferred")
        client = SimpleNamespace(get_entry=lambda entry_id: entry,
                                 mark_as_read=read_ids.append, add_label=lambda *args: None)
        with tempfile.TemporaryDirectory() as directory:
            manager = local.LocalFallbackManager.__new__(local.LocalFallbackManager)
            manager._tz = timezone.utc
            manager._state_lock = threading.Lock()
            manager._queue_path = Path(directory) / "queue.json"
            manager.settings = SimpleNamespace(local_judge_daily_cap=100)
            manager._save_state({"items": [{"pair_key": "801:800", "entry_id": 801,
                "candidate_entry_id": 800, "candidate_title": "Other", "status": "pending_apply"}],
                "daily_usage": {}, "cooldown_until": None})
            with (patch.object(local, "get_miniflux_client", return_value=client),
                  patch.object(dedup, "settings", SimpleNamespace(source_priority_mode="enforce")),
                  patch.object(dedup, "audit_source_priority", return_value={"action": "would_replace_existing"})):
                result = manager._apply_pending_duplicate("801:800")
            self.assertEqual(result["status"], "resolved_unique", result)
        with database.SessionLocal() as db:
            self.assertEqual(db.get(database.ProcessedEntry, 801).outcome, "unique")
            self.assertEqual(db.get(database.ProcessedEntry, 800).outcome, "duplicate")
            self.assertTrue(database.embedding_exists(db, 801))
            self.assertFalse(database.embedding_exists(db, 800))
        self.assertEqual(read_ids, [800])

    def test_duplicate_is_judged_once_across_repeated_processing(self):
        deduplicator_module = importlib.import_module("deduplicator")
        judge_calls = []
        read_ids = []
        candidate = SimpleNamespace(
            miniflux_entry_id=9100,
            title="Earlier report",
            feed_id=20,
        )
        entry = SimpleNamespace(
            id=9101,
            title="Repeated report",
            feed_id=21,
            url="https://example.test/repeated",
            content="body",
        )
        response = SimpleNamespace(
            answer="yes",
            parse_ok=True,
            retry_used=False,
            latency_seconds=0.1,
            requested_model="test-model",
            model="test-model",
            attempt_count=1,
            api_calls=1,
            fallback_used=False,
            error_type=None,
            error=None,
            retry_count=0,
            router_api_calls=0,
            pool_api_calls=1,
            rate_limit_events=0,
        )
        judge = SimpleNamespace(
            judge_pair=lambda **kwargs: judge_calls.append(kwargs) or response
        )
        settings = SimpleNamespace(
            source_priority_mode="off",
            dedup_log_skipped_entries=False,
            lookback_days=5,
            bi_encoder_lower_threshold=0.82,
            bi_encoder_upper_threshold=0.91,
            llm_judge_content_chars=1000,
            llm_judge_enabled=True,
        )
        deduplicator = deduplicator_module.Deduplicator.__new__(
            deduplicator_module.Deduplicator
        )
        deduplicator.miniflux = SimpleNamespace(
            mark_as_read=lambda entry_id: read_ids.append(entry_id),
            add_label=lambda entry_id, label: None,
        )

        with (
            patch.object(deduplicator_module, "settings", settings),
            patch.object(
                deduplicator_module.Deduplicator,
                "_extract_text",
                return_value=("repeated report body", "fallback"),
            ),
            patch.object(deduplicator_module, "embed_text", return_value=[0.5] * 384),
            patch.object(deduplicator_module, "find_exact_duplicate", return_value=None),
            patch.object(
                deduplicator_module,
                "find_similar_articles",
                return_value=[(candidate, 0.86)],
            ),
            patch.object(
                deduplicator_module,
                "get_article_content",
                return_value="earlier report body",
            ),
            patch.object(deduplicator_module, "get_llm_judge", return_value=judge),
            patch.object(deduplicator_module, "audit_source_priority", return_value=None),
            patch.object(deduplicator_module, "log_article", return_value=None),
        ):
            with database.SessionLocal() as db:
                first = deduplicator.process_entry(entry, db=db)
                db.commit()
            with database.SessionLocal() as db:
                second = deduplicator.process_entry(entry, db=db)

        self.assertTrue(first.is_duplicate)
        self.assertEqual(first.decision_path, "llm_accept")
        self.assertEqual(second.decision_path, "skipped")
        self.assertEqual(len(judge_calls), 1)
        self.assertEqual(read_ids, [9101])


if __name__ == "__main__":
    unittest.main()
