#!/usr/bin/env python3
"""Persisted local queue regression tests; no live services required."""
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_local_fallback_processing_state import DbStub, MinifluxStub, load_local_fallback


class QueueSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.recorder = {"deleted": [], "processed": []}
        self.entry = SimpleNamespace(id=101, title="Entry", feed_id=1, published_at=None, is_unread=True)
        self.client = MinifluxStub(self.entry)
        self.db = DbStub()
        self.module = load_local_fallback(self.recorder, self.client, self.db)
        self.manager = self.module.LocalFallbackManager.__new__(self.module.LocalFallbackManager)
        self.manager.settings = SimpleNamespace(local_judge_enabled=True, local_judge_queue_ttl_hours=24,
                                                local_judge_daily_cap=100)
        self.manager._tz = timezone.utc
        self.manager._state_lock = threading.Lock()
        self.manager._worker_lock = threading.Lock()
        self.manager._queue_path = Path(self.temp.name) / "queue.json"
        self.manager._check_blockers = lambda now: None
        self.manager._register_attempt = lambda state, now: state["daily_usage"].setdefault(
            now.date().isoformat(), {"attempts": 0, "resolved_unique": 0, "resolved_duplicate": 0, "resolved_error": 0})
        self.judgments = []
        self.response = SimpleNamespace(parse_ok=True, answer="no", error=None, error_type=None)
        def judge(**kwargs):
            self.judgments.append(kwargs)
            return self.response
        self.manager._judge = SimpleNamespace(judge_pair=judge)

    def enqueue(self):
        return self.manager.enqueue(self.entry, 99, "Candidate", 0.9, "body a", "body b", "timeout", "timeout")

    def test_legacy_terminal_queue_record_is_reconciled_before_pruning(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0]["status"] = "resolved_error"
        self.manager._save_state(state)
        self.manager._hydrate_runtime()
        self.assertEqual(self.manager.process_queue()["status"], "resolved_error")
        self.assertEqual(self.recorder["processed"][-1]["decision_path"], "local_fallback_error")
        self.manager._hydrate_runtime()
        self.assertEqual(self.manager._load_state()["items"], [])

    def test_terminal_retry_is_visible_in_runtime_and_snapshot(self):
        self.enqueue()
        self.db.commit = lambda: (_ for _ in ()).throw(RuntimeError("offline"))
        self.manager._resolve_drop("101:99", "dropped_missing", "missing")
        snapshot = self.manager.get_queue_snapshot()
        self.assertEqual(self.module.get_local_fallback_runtime_status().get("queue_pending_terminal"), 1)
        self.assertEqual(snapshot["items"][0].get("terminal_decision_path"), "local_fallback_dropped_missing")

    def test_legacy_unready_confirmed_item_does_not_starve_ready_inference(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0]["status"] = "pending_apply"
        self.manager._save_state(state)
        self.db.rows.pop(101)
        self.entry.id = 102
        self.db.rows[102] = SimpleNamespace(outcome="deferred")
        self.db.embeddings[102] = self.db.embeddings[101]
        self.enqueue()
        self.assertEqual(self.manager.process_queue()["status"], "resolved_unique")
        self.assertEqual([call["entry_id"] for call in self.judgments], [102])
        self.assertEqual(self.manager._load_state()["items"][0]["status"], "pending_apply")

    def test_legacy_unready_terminal_item_does_not_starve_ready_inference(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0]["status"] = "resolved_unique"
        self.manager._save_state(state)
        self.manager._hydrate_runtime()
        self.db.rows.pop(101)
        self.db.embeddings.pop(101)
        self.entry.id = 102
        self.db.rows[102] = SimpleNamespace(outcome="deferred")
        self.db.embeddings[102] = SimpleNamespace(feed_id=2, title="Candidate")
        self.enqueue()

        self.assertEqual(self.manager.process_queue()["status"], "resolved_unique")
        self.assertEqual([call["entry_id"] for call in self.judgments], [102])
        remaining = self.manager._load_state()["items"]
        self.assertEqual(remaining[0]["status"], "pending_terminal")
        self.assertEqual(remaining[0]["entry_id"], 101)

    def test_terminal_fail_open_never_demotes_duplicate(self):
        self.enqueue()
        self.db.rows[101] = SimpleNamespace(outcome="duplicate", decision_path="source_priority_replace")
        result = self.manager._resolve_drop("101:99", "dropped_missing", "missing")
        self.assertEqual(result["status"], "dropped_missing")
        self.assertEqual(self.recorder["processed"], [])
        self.assertEqual(self.db.rows[101].outcome, "duplicate")

    def test_terminal_failure_remains_durable_until_commit_recovers(self):
        self.enqueue()
        commit = self.db.commit
        self.db.commit = lambda: (_ for _ in ()).throw(RuntimeError("offline"))
        result = self.manager._resolve_drop("101:99", "dropped_missing", "missing")
        self.assertEqual(result["status"], "pending_terminal")
        self.manager._hydrate_runtime()
        self.assertEqual(self.manager._load_state()["items"][0]["status"], "pending_terminal")
        self.db.commit = commit
        self.assertEqual(self.manager.process_queue()["status"], "dropped_missing")

    def test_duplicate_apply_failure_survives_restart_and_ttl_without_reinference(self):
        from test_source_priority_enforcement import load_deduplicator
        dedup, _ = load_deduplicator(None, mode="off")
        dedup.mark_entry_processed = self.module.mark_entry_processed
        self.db.embeddings[99] = SimpleNamespace(feed_id=2, title="Candidate")
        self.enqueue()
        self.response = SimpleNamespace(parse_ok=True, answer="yes", error=None)
        mark_as_read = self.client.mark_as_read
        self.client.mark_as_read = lambda entry_id: (_ for _ in ()).throw(RuntimeError("Miniflux unavailable"))
        with patch.dict("sys.modules", {"deduplicator": dedup}):
            with self.assertLogs(level="ERROR"):
                self.assertEqual(self.manager.process_queue()["status"], "pending_apply")
            state = self.manager._load_state()
            state["items"][0]["expires_at"] = "2000-01-01T00:00:00+00:00"
            self.manager._save_state(state)
            self.manager._hydrate_runtime()
            self.client.mark_as_read = mark_as_read
            self.assertEqual(self.manager.process_queue()["status"], "resolved_duplicate")
        self.assertEqual(len(self.judgments), 1)
        self.assertEqual(self.client.read_ids, [101])

    def test_local_no_is_persisted_and_retried_after_commit_failure_without_reinference(self):
        self.enqueue()
        commit = self.db.commit
        self.db.commit = lambda: (_ for _ in ()).throw(RuntimeError("commit unavailable"))
        result = self.manager.process_queue()
        self.assertEqual(result["status"], "pending_terminal")
        self.assertEqual(self.manager._load_state()["items"][0]["local_answer"], "no")
        self.db.commit = commit
        self.manager._hydrate_runtime()
        self.assertEqual(self.manager.process_queue()["status"], "resolved_unique")
        self.assertEqual(len(self.judgments), 1)
        self.assertIn(101, self.db.locks)

    def test_local_no_rechecks_embedding_after_inference_before_applying(self):
        self.enqueue()
        def judge(**kwargs):
            self.db.embeddings.clear()
            return self.response
        self.manager._judge.judge_pair = judge
        self.assertEqual(self.manager.process_queue()["status"], "waiting_for_processing")
        self.assertEqual(self.recorder["processed"], [])

    def test_source_priority_commit_replay_acknowledges_unique_without_hiding_current(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0]["status"] = "pending_apply"
        self.manager._save_state(state)
        self.db.rows[101] = SimpleNamespace(
            outcome="unique",
            decision_path="source_priority_replace",
            matched_entry_id=99,
        )
        self.assertEqual(self.manager.process_queue()["status"], "resolved_unique")
        self.assertEqual(self.client.read_ids, [])
        self.assertEqual(self.recorder["processed"], [])

    def test_local_yes_keeps_current_higher_priority_source(self):
        from test_source_priority_enforcement import load_deduplicator
        dedup, recorder = load_deduplicator({"action": "would_replace_existing"})
        self.db.embeddings[99] = SimpleNamespace(feed_id=2, title="Candidate")
        self.enqueue()
        self.response = SimpleNamespace(parse_ok=True, answer="yes", error=None)
        with patch.dict("sys.modules", {"deduplicator": dedup}):
            result = self.manager.process_queue()
        self.assertEqual(self.client.read_ids, [99])
        self.assertEqual(result["status"], "resolved_unique")
        self.assertIn(99, recorder.deleted)
        self.assertEqual(recorder.processed[-1]["outcome"], "unique")
        self.assertEqual(recorder.processed[-1]["decision_path"], "source_priority_replace")
        self.assertIn(101, self.db.locks)
        self.assertEqual(recorder.embedded_text, [])

    def test_dropped_read_entry_reconciles_deferred_ledger(self):
        self.enqueue()
        self.entry.is_unread = False
        self.assertEqual(self.manager.process_queue()["status"], "dropped_read")
        self.assertEqual(self.recorder["processed"][-1]["decision_path"], "local_fallback_dropped_read")
        self.assertIn(101, self.db.locks)

    def test_failed_judgment_reconciles_deferred_ledger(self):
        self.enqueue()
        self.response = SimpleNamespace(parse_ok=False, answer=None, error="bad output", error_type="parse_failure")
        self.assertEqual(self.manager.process_queue()["status"], "resolved_error")
        self.assertEqual(self.recorder["processed"][-1]["decision_path"], "local_fallback_error")

    def test_expiry_reconciles_deferred_ledger_before_removing_work(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0]["expires_at"] = "2000-01-01T00:00:00+00:00"
        self.manager._save_state(state)
        self.manager.process_queue()
        self.assertEqual(self.recorder["processed"][-1]["outcome"], "unique")
        self.assertEqual(self.recorder["processed"][-1]["decision_path"], "local_fallback_expired")
        self.assertIn(101, self.db.locks)
        self.assertEqual(self.judgments, [])

    def test_inference_waits_for_committed_deferred_and_embedding(self):
        for outcome, has_embedding in [(None, False), (None, True), ("deferred", False), ("unique", True)]:
            with self.subTest(outcome=outcome, has_embedding=has_embedding):
                self.db.rows = {} if outcome is None else {101: SimpleNamespace(outcome=outcome)}
                self.db.embeddings = {101: object()} if has_embedding else {}
                self.enqueue()
                result = self.manager.process_queue()
                self.assertEqual(result["status"], "waiting_for_processing")
                self.assertEqual(self.judgments, [])
                self.assertEqual(self.recorder["processed"], [])

    def test_duplicate_apply_waits_for_committed_deferred_and_embedding(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0]["status"] = "pending_apply"
        self.manager._register_attempt(state, datetime.now(timezone.utc))
        self.manager._save_state(state)
        self.db.rows.clear()
        self.db.embeddings.clear()
        result = self.manager.process_queue()
        self.assertEqual(result["status"], "waiting_for_processing")
        self.assertEqual(self.client.read_ids, [])
        self.assertEqual(self.recorder["processed"], [])

    def test_pending_apply_survives_ttl_and_reload(self):
        self.enqueue()
        state = self.manager._load_state()
        state["items"][0].update(status="pending_apply", expires_at="2000-01-01T00:00:00+00:00")
        self.manager._save_state(state)
        self.manager._hydrate_runtime()
        self.assertEqual(self.manager._load_state()["items"][0]["status"], "pending_apply")

    def test_existing_active_pair_enqueue_is_idempotent_success(self):
        self.assertTrue(self.enqueue())
        self.assertTrue(self.enqueue())
        self.assertEqual(len(self.manager._load_state()["items"]), 1)


if __name__ == "__main__":
    unittest.main()
