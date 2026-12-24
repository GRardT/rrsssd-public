#!/usr/bin/env python3
"""Processing-state semantics for deferred local fallback outcomes."""

import importlib.util
import sys
import threading
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class DbStub:
    def __init__(self):
        self.commits = 0
        self.rows = {101: SimpleNamespace(outcome="deferred", matched_entry_id=99)}
        self.embeddings = {101: SimpleNamespace(embedding=[0.1], content="entry body", feed_id=1)}
        self.locks = []

    def get(self, model, entry_id):
        return self.rows.get(entry_id)

    def query(self, model):
        return SimpleNamespace(filter_by=lambda **kw: SimpleNamespace(
            first=lambda: self.embeddings.get(kw["miniflux_entry_id"])))

    def commit(self):
        self.commits += 1


class DbContext:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, exc_type, exc, tb):
        return False


class MinifluxStub:
    def __init__(self, entry=None):
        self.read_ids = []
        self.labels = []
        self.entry = entry

    def mark_as_read(self, entry_id):
        self.read_ids.append(entry_id)

    def add_label(self, entry_id, label):
        self.labels.append((entry_id, label))

    def get_entry(self, entry_id):
        return self.entry


def load_local_fallback(recorder, client, db):
    modules = {}
    modules["config"] = types.ModuleType("config")
    setattr(modules["config"], "get_settings", lambda: SimpleNamespace(timezone="UTC"))

    modules["database"] = types.ModuleType("database")
    modules["database"].ProcessedEntry = type("ProcessedEntry", (), {})
    modules["database"].ArticleEmbedding = type("ArticleEmbedding", (), {})
    modules["database"].lock_entry_processing = lambda session, entry_id: session.locks.append(entry_id)
    modules["database"].embedding_exists = lambda session, entry_id: entry_id in session.embeddings
    setattr(modules["database"], "delete_embedding", lambda session, entry_id: recorder["deleted"].append(entry_id))
    setattr(modules["database"], "get_db_context", lambda: DbContext(db))
    setattr(
        modules["database"],
        "mark_entry_processed",
        lambda **kwargs: recorder["processed"].append(kwargs),
    )

    modules["llm_judge"] = types.ModuleType("llm_judge")
    setattr(modules["llm_judge"], "JudgeResponse", SimpleNamespace)
    for name in ("build_messages", "extract_message_text", "parse_llm_answer"):
        setattr(modules["llm_judge"], name, lambda *args, **kwargs: None)

    modules["miniflux_client"] = types.ModuleType("miniflux_client")
    setattr(modules["miniflux_client"], "Entry", SimpleNamespace)
    setattr(modules["miniflux_client"], "get_miniflux_client", lambda: client)

    originals = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        path = Path(__file__).parents[1] / "deduper" / "local_fallback.py"
        spec = importlib.util.spec_from_file_location("local_fallback_processing_state_test", path)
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


class LocalFallbackProcessingStateTests(unittest.TestCase):
    def test_local_duplicate_replaces_deferred_state_with_terminal_duplicate(self):
        recorder = {"deleted": [], "processed": []}
        client = MinifluxStub(SimpleNamespace(id=101, feed_id=1, title="Entry"))
        db = DbStub()
        db.embeddings[99] = SimpleNamespace(feed_id=2, title="Candidate")
        module = load_local_fallback(recorder, client, db)
        from test_source_priority_enforcement import load_deduplicator
        dedup, _ = load_deduplicator(None, mode="off")
        dedup.mark_entry_processed = module.mark_entry_processed
        now = datetime.now(timezone.utc)
        day_key = now.date().isoformat()
        item = {
            "pair_key": "101:99",
            "entry_id": 101,
            "candidate_entry_id": 99,
            "status": "pending_apply",
        }
        state = {
            "items": [item],
            "daily_usage": {
                day_key: {"attempts": 1, "resolved_duplicate": 0, "resolved_unique": 0, "resolved_error": 0}
            },
        }
        manager = module.LocalFallbackManager.__new__(module.LocalFallbackManager)
        manager._tz = timezone.utc
        manager._state_lock = threading.Lock()
        manager._load_state = lambda: state
        manager._save_state = lambda current: None
        manager._refresh_runtime = lambda current, current_time: None

        with patch.dict("sys.modules", {"deduplicator": dedup}):
            result = manager._apply_pending_duplicate("101:99")

        self.assertEqual(result, {"status": "resolved_duplicate"})
        self.assertEqual(client.read_ids, [101])
        self.assertEqual(recorder["deleted"], [101])
        self.assertEqual(
            recorder["processed"],
            [
                {
                    "db": db,
                    "miniflux_entry_id": 101,
                    "outcome": "duplicate",
                    "matched_entry_id": 99,
                    "decision_path": "local_fallback_accept",
                }
            ],
        )
        self.assertEqual(db.commits, 1)

    def test_local_unique_replaces_deferred_state_with_terminal_unique(self):
        recorder = {"deleted": [], "processed": []}
        entry = SimpleNamespace(id=101, is_unread=True)
        client = MinifluxStub(entry=entry)
        db = DbStub()
        module = load_local_fallback(recorder, client, db)
        now = datetime.now(timezone.utc)
        day_key = now.date().isoformat()
        item = {
            "pair_key": "101:99",
            "entry_id": 101,
            "candidate_entry_id": 99,
            "entry_title": "Entry",
            "candidate_title": "Candidate",
            "bi_score": 0.86,
            "article_a": "entry body",
            "article_b": "candidate body",
            "status": "pending",
        }
        state = {
            "items": [item],
            "daily_usage": {
                day_key: {"attempts": 0, "resolved_duplicate": 0, "resolved_unique": 0, "resolved_error": 0}
            },
        }
        manager = module.LocalFallbackManager.__new__(module.LocalFallbackManager)
        manager.settings = SimpleNamespace(local_judge_enabled=True)
        manager._tz = timezone.utc
        manager._worker_lock = threading.Lock()
        manager._state_lock = threading.Lock()
        manager._load_state = lambda: state
        manager._save_state = lambda current: None
        manager._refresh_runtime = lambda current, current_time: None
        manager._prune_state = lambda current, current_time: None
        manager._first_item = lambda statuses: "101:99" if item["status"] in statuses else None
        manager._find_item = lambda current, pair_key: item if pair_key == "101:99" else None
        manager._check_blockers = lambda current_time: None
        manager._entry_is_too_old = lambda current_entry: False
        manager._register_attempt = lambda current, current_time: None
        manager._judge = SimpleNamespace(
            judge_pair=lambda **kwargs: SimpleNamespace(parse_ok=True, answer="no", error=None)
        )

        result = manager.process_queue()

        self.assertEqual(result, {"status": "resolved_unique"})
        self.assertEqual(
            recorder["processed"],
            [
                {
                    "db": db,
                    "miniflux_entry_id": 101,
                    "outcome": "unique",
                    "matched_entry_id": 99,
                    "decision_path": "local_fallback_reject",
                }
            ],
        )
        self.assertEqual(db.commits, 1)


if __name__ == "__main__":
    unittest.main()
