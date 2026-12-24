#!/usr/bin/env python3
"""Regression tests for deduper processing idempotency."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def load_deduplicator(
    *,
    embedding_present=False,
    processing_state_present=False,
    log_records=None,
    log_skipped_entries=False,
):
    log_records = log_records if log_records is not None else []
    modules = {}

    modules["sqlalchemy"] = types.ModuleType("sqlalchemy")
    modules["sqlalchemy.orm"] = types.ModuleType("sqlalchemy.orm")
    setattr(modules["sqlalchemy.orm"], "Session", object)

    modules["config"] = types.ModuleType("config")
    setattr(
        modules["config"],
        "get_settings",
        lambda: SimpleNamespace(
            source_priority_mode="off",
            poll_lookback_hours=48,
            batch_size=100,
            dedup_log_skipped_entries=log_skipped_entries,
        ),
    )

    modules["database"] = types.ModuleType("database")
    setattr(modules["database"], "get_db_context", lambda: None)
    setattr(modules["database"], "embedding_exists", lambda db, entry_id: embedding_present)
    setattr(modules["database"], "entry_processed", lambda db, entry_id: processing_state_present)
    setattr(modules["database"], "mark_entry_processed", lambda **kwargs: None)
    for name in (
        "lock_entry_processing",
        "find_exact_duplicate",
        "find_similar_articles",
        "store_embedding",
        "compute_content_hash",
        "get_article_content",
        "delete_embedding",
    ):
        setattr(modules["database"], name, lambda *args, **kwargs: None)

    modules["embedder"] = types.ModuleType("embedder")
    setattr(
        modules["embedder"],
        "embed_text",
        lambda text: (_ for _ in ()).throw(AssertionError("processed entry must not be embedded")),
    )
    setattr(modules["embedder"], "get_embedder", lambda: object())

    modules["extractor"] = types.ModuleType("extractor")
    fail_extraction = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("processed entry must not be extracted")
    )
    setattr(modules["extractor"], "extract_article_text", fail_extraction)
    setattr(modules["extractor"], "generate_fallback_text", lambda *args, **kwargs: "")
    setattr(modules["extractor"], "rate_limited_extract", fail_extraction)

    modules["llm_judge"] = types.ModuleType("llm_judge")
    setattr(modules["llm_judge"], "build_article_blob", lambda *args, **kwargs: "")
    setattr(modules["llm_judge"], "build_messages", lambda a, b: [{"role": "user", "content": a + b}])
    setattr(modules["llm_judge"], "clean_text", lambda value: value or "")
    setattr(
        modules["llm_judge"],
        "get_llm_judge",
        lambda: (_ for _ in ()).throw(AssertionError("processed entry must not be judged")),
    )

    modules["local_fallback"] = types.ModuleType("local_fallback")
    setattr(modules["local_fallback"], "get_local_fallback_manager", lambda: object())

    modules["miniflux_client"] = types.ModuleType("miniflux_client")
    setattr(modules["miniflux_client"], "Entry", SimpleNamespace)
    setattr(modules["miniflux_client"], "get_miniflux_client", lambda: object())

    modules["score_logger"] = types.ModuleType("score_logger")
    setattr(modules["score_logger"], "log_article", lambda *args, **kwargs: log_records.append(kwargs))

    modules["source_priority"] = types.ModuleType("source_priority")
    setattr(modules["source_priority"], "ACTION_WOULD_REPLACE_EXISTING", "would_replace_existing")
    setattr(modules["source_priority"], "MODE_ENFORCE", "enforce")
    setattr(modules["source_priority"], "audit_source_priority", lambda *args, **kwargs: None)

    modules["thresholds"] = types.ModuleType("thresholds")
    setattr(modules["thresholds"], "classify_score", lambda *args, **kwargs: "unique")

    originals = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        path = Path(__file__).parents[1] / "deduper" / "deduplicator.py"
        spec = importlib.util.spec_from_file_location("deduplicator_idempotency_test", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in originals.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class DeduperIdempotencyTests(unittest.TestCase):
    def test_processing_lock_precedes_both_processed_checks(self):
        module = load_deduplicator(processing_state_present=True)
        events = []
        db = SimpleNamespace(rollback=lambda: None)
        module.lock_entry_processing = lambda current_db, entry_id: events.append(
            ("lock", current_db, entry_id)
        )
        module.embedding_exists = lambda current_db, entry_id: events.append("embedding") or False
        module.entry_processed = lambda current_db, entry_id: events.append("state") or True
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)

        result = deduplicator.process_entry(SimpleNamespace(id=101), db=db)

        self.assertEqual(result.decision_path, "skipped")
        self.assertEqual(events, [("lock", db, 101), "embedding", "state"])

    def test_terminal_processing_state_skips_entry_without_embedding(self):
        log_records = []
        module = load_deduplicator(
            processing_state_present=True,
            log_records=log_records,
        )
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        entry = SimpleNamespace(id=101, title="Already classified", url="https://example.test/101", content="body")

        result = deduplicator.process_entry(entry, db=SimpleNamespace(rollback=lambda: None))

        self.assertEqual(result.decision_path, "skipped")
        self.assertEqual(result.judgment_status, "not_required")
        self.assertEqual(log_records, [])

    def test_skipped_entry_logging_can_be_enabled_for_diagnostics(self):
        log_records = []
        module = load_deduplicator(
            processing_state_present=True,
            log_records=log_records,
            log_skipped_entries=True,
        )
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        entry = SimpleNamespace(id=102, title="Already classified", url="https://example.test/102", content="body")

        deduplicator.process_entry(entry, db=SimpleNamespace(rollback=lambda: None))

        self.assertEqual(len(log_records), 1)
        self.assertEqual(log_records[0]["decision_path"], "skipped")

    def test_poll_metrics_do_not_count_skipped_entries_as_processed(self):
        module = load_deduplicator()
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        entries = [SimpleNamespace(id=1), SimpleNamespace(id=2), SimpleNamespace(id=3)]
        deduplicator.miniflux = SimpleNamespace(get_recent_entries=lambda **kwargs: entries)
        deduplicator.process_batch = lambda current_entries: [
            module.DedupResult(is_duplicate=False, entry_id=1, decision_path="skipped"),
            module.DedupResult(is_duplicate=False, entry_id=2, decision_path="stored_unique"),
            module.DedupResult(is_duplicate=True, entry_id=3, decision_path="llm_accept"),
        ]

        processed, duplicates = deduplicator.run_poll_cycle()

        self.assertEqual((processed, duplicates), (2, 1))
        metrics = module.get_runtime_metrics()
        self.assertEqual(metrics["last_poll_entries_fetched"], 3)
        self.assertEqual(metrics["last_poll_processed"], 2)
        self.assertEqual(metrics["last_poll_skipped"], 1)

    def test_poll_metrics_exclude_processing_errors_from_successes(self):
        module = load_deduplicator()
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        deduplicator.miniflux = SimpleNamespace(
            get_recent_entries=lambda **kwargs: [SimpleNamespace(id=i) for i in range(4)]
        )
        deduplicator.process_batch = lambda entries: [
            module.DedupResult(is_duplicate=False, entry_id=0, decision_path="skipped"),
            module.DedupResult(is_duplicate=False, entry_id=1, decision_path="stored_unique"),
            module.DedupResult(is_duplicate=True, entry_id=2, decision_path="llm_accept"),
            module.DedupResult(
                is_duplicate=True, entry_id=3, decision_path="processing_error",
                judgment_status="processing_error",
            ),
        ]

        self.assertEqual(deduplicator.run_poll_cycle(), (2, 1))
        metrics = module.get_runtime_metrics()
        self.assertEqual(metrics["last_poll_processed"], 2)
        self.assertEqual(metrics["last_poll_failed"], 1)
        self.assertEqual(metrics["last_poll_skipped"], 1)
        deduplicator.miniflux.get_recent_entries = lambda **kwargs: []
        self.assertEqual(deduplicator.run_poll_cycle(), (0, 0))
        self.assertEqual(module.get_runtime_metrics()["last_poll_failed"], 0)

    def test_batch_failure_does_not_erase_earlier_judgment(self):
        from test_judgment_semantics import JudgmentSemanticsTests, ManagerStub, load_deduplicator as load_semantics

        fixtures = JudgmentSemanticsTests()
        settings = fixtures.make_settings()
        settings.lookback_days = 14
        settings.dedup_log_skipped_entries = False
        judged = []
        judge = SimpleNamespace(
            judge_pair=lambda **kwargs: judged.append(kwargs["entry_id"]) or fixtures.make_response()
        )
        module = load_semantics(settings, ManagerStub(queued=False), lambda: judge)

        class TransactionDb:
            def __init__(self):
                self.pending = set()
                self.committed = set()
                self.rollbacks = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.pending.clear()

            def commit(self):
                self.committed.update(self.pending)
                self.pending.clear()

            def rollback(self):
                self.pending.clear()
                self.rollbacks += 1

        db = TransactionDb()
        module.get_db_context = lambda: db
        module.entry_processed = lambda current_db, entry_id: entry_id in current_db.committed
        module.mark_entry_processed = lambda **kwargs: kwargs["db"].pending.add(kwargs["miniflux_entry_id"])
        module.find_similar_articles = lambda *args, **kwargs: [
            (fixtures.make_candidate()[0]["article"], 0.86)
        ]
        module.get_article_content = lambda *args: "candidate body"
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)

        def extract(entry):
            if entry.id == 11:
                raise RuntimeError("later extraction failure")
            return "entry body", "fallback"

        deduplicator._extract_text = extract
        entries = [SimpleNamespace(id=i, title="Entry", feed_id=100) for i in (10, 11)]
        with self.assertLogs(module.logger, level="ERROR"):
            first = deduplicator.process_batch(entries)
        second = deduplicator.process_batch(entries[:1])

        self.assertEqual([result.decision_path for result in first], ["llm_reject", "processing_error"])
        self.assertEqual(second[0].decision_path, "skipped")
        self.assertEqual(db.committed, {10})
        self.assertEqual(db.rollbacks, 1)
        self.assertEqual(judged, [10])

    def test_batch_commit_failure_returns_processing_error(self):
        module = load_deduplicator()

        class FailingDb:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def commit(self):
                raise RuntimeError("commit failed")

            def rollback(self):
                pass

        module.get_db_context = FailingDb
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        def process_entry(entry, db):
            return module.DedupResult(
                is_duplicate=True, entry_id=entry.id, decision_path="llm_accept",
                llm_api_calls=2,
            )
        deduplicator.process_entry = process_entry
        with self.assertLogs(module.logger, level="ERROR"):
            results = deduplicator.process_batch([SimpleNamespace(id=10)])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].judgment_status, "processing_error")
        self.assertEqual(results[0].decision_path, "processing_error")
        self.assertFalse(results[0].is_duplicate)
        self.assertEqual(results[0].llm_api_calls, 2)
        self.assertEqual(results[0].llm_error, "commit failed")

    def test_batch_commits_each_resolved_entry_without_waiting_for_batch_end(self):
        module = load_deduplicator()

        class DbRecorder:
            def __init__(self):
                self.commits = 0
                self.rollbacks = 0

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def commit(self):
                self.commits += 1

            def rollback(self):
                self.rollbacks += 1

        db = DbRecorder()
        results = {
            1: module.DedupResult(is_duplicate=False, entry_id=1, decision_path="stored_unique"),
            2: module.DedupResult(is_duplicate=False, entry_id=2, decision_path="skipped"),
            3: module.DedupResult(is_duplicate=True, entry_id=3, decision_path="llm_accept"),
        }
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        deduplicator.process_entry = lambda entry, current_db: results[entry.id]
        setattr(module, "get_db_context", lambda: db)

        processed = deduplicator.process_batch(
            [SimpleNamespace(id=1), SimpleNamespace(id=2), SimpleNamespace(id=3)]
        )

        self.assertEqual(processed, [results[1], results[2], results[3]])
        # Skips also acquire a transaction lock; release it before the next entry.
        self.assertEqual(db.commits, 3)
        self.assertEqual(db.rollbacks, 0)


if __name__ == "__main__":
    unittest.main()
