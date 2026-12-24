#!/usr/bin/env python3
"""
Focused checks for source-priority enforcement finalization.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY


class MinifluxStub:
    def __init__(self):
        self.read_ids = []
        self.labels = []

    def mark_as_read(self, entry_id):
        self.read_ids.append(entry_id)
        return True

    def add_label(self, entry_id, label):
        self.labels.append((entry_id, label))
        return True


class CallRecorder:
    def __init__(self):
        self.stored = []
        self.deleted = []
        self.embedded_text = []
        self.processed = []


def load_deduplicator(priority_record, mode="enforce", recorder=None):
    recorder = recorder or CallRecorder()
    modules = {}

    modules["sqlalchemy"] = types.ModuleType("sqlalchemy")
    modules["sqlalchemy.orm"] = types.ModuleType("sqlalchemy.orm")
    modules["sqlalchemy.orm"].Session = object

    modules["config"] = types.ModuleType("config")
    modules["config"].get_settings = lambda: SimpleNamespace(
        source_priority_mode=mode,
        dedup_log_skipped_entries=False,
    )

    modules["database"] = types.ModuleType("database")
    modules["database"].get_db_context = lambda *args, **kwargs: None
    modules["database"].lock_entry_processing = lambda *args, **kwargs: None
    modules["database"].embedding_exists = lambda *args, **kwargs: False
    setattr(
        modules["database"],
        "entry_processed",
        lambda db, entry_id: any(
            record["miniflux_entry_id"] == entry_id for record in recorder.processed
        ),
    )
    modules["database"].find_exact_duplicate = lambda *args, **kwargs: None
    modules["database"].find_similar_articles = lambda *args, **kwargs: []
    modules["database"].compute_content_hash = lambda text: "hash"
    modules["database"].get_article_content = lambda *args, **kwargs: None

    def store_embedding(**kwargs):
        recorder.stored.append(kwargs)
        return SimpleNamespace(miniflux_entry_id=kwargs["miniflux_entry_id"])

    def delete_embedding(db, miniflux_entry_id):
        recorder.deleted.append(miniflux_entry_id)
        return 1

    modules["database"].store_embedding = store_embedding
    modules["database"].delete_embedding = delete_embedding

    def mark_entry_processed(**kwargs):
        recorder.processed.append(kwargs)

    setattr(modules["database"], "mark_entry_processed", mark_entry_processed)

    modules["embedder"] = types.ModuleType("embedder")

    def embed_text(text):
        recorder.embedded_text.append(text)
        return [0.25]

    modules["embedder"].embed_text = embed_text
    modules["embedder"].get_embedder = lambda: object()

    modules["extractor"] = types.ModuleType("extractor")
    modules["extractor"].extract_article_text = lambda *args, **kwargs: ""
    modules["extractor"].generate_fallback_text = lambda title, content: content or title or ""
    modules["extractor"].rate_limited_extract = lambda url, content: content or ""

    modules["llm_judge"] = types.ModuleType("llm_judge")
    modules["llm_judge"].build_article_blob = lambda title, content, chars: content[:chars]
    modules["llm_judge"].get_llm_judge = lambda: object()

    modules["local_fallback"] = types.ModuleType("local_fallback")
    modules["local_fallback"].get_local_fallback_manager = lambda: object()

    modules["miniflux_client"] = types.ModuleType("miniflux_client")
    modules["miniflux_client"].Entry = SimpleNamespace
    modules["miniflux_client"].get_miniflux_client = lambda: object()

    modules["score_logger"] = types.ModuleType("score_logger")
    modules["score_logger"].log_article = lambda *args, **kwargs: None

    modules["source_priority"] = types.ModuleType("source_priority")
    modules["source_priority"].ACTION_WOULD_REPLACE_EXISTING = "would_replace_existing"
    modules["source_priority"].MODE_ENFORCE = "enforce"
    modules["source_priority"].audit_source_priority = lambda *args, **kwargs: priority_record

    modules["thresholds"] = types.ModuleType("thresholds")
    modules["thresholds"].classify_score = lambda score, lower, upper: "unique"

    originals = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        path = Path(__file__).parents[1] / "deduper" / "deduplicator.py"
        spec = importlib.util.spec_from_file_location("deduplicator_source_priority_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, recorder
    finally:
        for name, original in originals.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class SourcePriorityEnforcementTests(unittest.TestCase):
    def make_entry(self):
        return SimpleNamespace(id=10, title="Preferred", feed_id=10)

    def make_duplicate_result(self, module):
        return module.DedupResult(
            is_duplicate=True,
            entry_id=10,
            matched_entry_id=20,
            matched_title="Lower",
            matched_feed_id=20,
            similarity_score=0.95,
            detection_method="bi_encoder_high",
            decision_path="bi_encoder_high",
        )

    def test_enforced_replacement_marks_lower_priority_match_and_stores_current(self):
        priority_record = {"action": "would_replace_existing"}
        module, recorder = load_deduplicator(priority_record)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        deduplicator.miniflux = MinifluxStub()
        result = self.make_duplicate_result(module)

        deduplicator._finalize_duplicate_decision(
            entry=self.make_entry(),
            result=result,
            db=object(),
            embedding=[0.5],
            extracted_text="preferred body",
        )

        self.assertEqual(deduplicator.miniflux.read_ids, [20])
        self.assertEqual(deduplicator.miniflux.labels, [(20, "duplicate")])
        self.assertEqual(recorder.deleted, [20])
        self.assertEqual(recorder.stored[0]["miniflux_entry_id"], 10)
        self.assertEqual(recorder.stored[0]["feed_id"], 10)
        self.assertEqual(recorder.stored[0]["embedding"], [0.5])
        self.assertEqual(
            recorder.processed,
            [
                {
                    "db": ANY,
                    "miniflux_entry_id": 20,
                    "outcome": "duplicate",
                    "matched_entry_id": 10,
                    "decision_path": "bi_encoder_high",
                },
                {
                    "db": ANY,
                    "miniflux_entry_id": 10,
                    "outcome": "unique",
                    "matched_entry_id": 20,
                    "decision_path": "source_priority_replace",
                },
            ],
        )
        self.assertFalse(result.is_duplicate)
        self.assertEqual(result.decision_path, "source_priority_replace")
        self.assertEqual(result.action_taken, "replaced_lower_priority_match")

    def test_non_replacement_keeps_current_duplicate_behavior(self):
        priority_record = {"action": "would_keep_existing"}
        module, recorder = load_deduplicator(priority_record)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        deduplicator.miniflux = MinifluxStub()
        result = self.make_duplicate_result(module)

        deduplicator._finalize_duplicate_decision(
            entry=self.make_entry(),
            result=result,
            db=object(),
            embedding=[0.5],
            extracted_text="preferred body",
        )

        self.assertEqual(deduplicator.miniflux.read_ids, [10])
        self.assertEqual(deduplicator.miniflux.labels, [(10, "duplicate")])
        self.assertEqual(recorder.deleted, [])
        self.assertEqual(recorder.stored, [])
        self.assertEqual(
            recorder.processed,
            [
                {
                    "db": ANY,
                    "miniflux_entry_id": 10,
                    "outcome": "duplicate",
                    "matched_entry_id": 20,
                    "decision_path": "bi_encoder_high",
                }
            ],
        )
        self.assertTrue(result.is_duplicate)
        self.assertEqual(result.action_taken, "marked_read")

    def test_exact_hash_replacement_generates_embedding_before_storing_current(self):
        priority_record = {"action": "would_replace_existing"}
        module, recorder = load_deduplicator(priority_record)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        deduplicator.miniflux = MinifluxStub()
        result = self.make_duplicate_result(module)
        result.detection_method = "exact_hash"
        result.decision_path = "exact_hash"

        deduplicator._finalize_duplicate_decision(
            entry=self.make_entry(),
            result=result,
            db=object(),
            embedding=None,
            extracted_text="exact body",
        )

        self.assertEqual(recorder.embedded_text, ["Title: Preferred\nContent: exact body"])
        self.assertEqual(recorder.stored[0]["embedding"], [0.25])
        self.assertEqual(deduplicator.miniflux.read_ids, [20])
        self.assertFalse(result.is_duplicate)

    def test_own_session_exact_hash_commits_state_before_close(self):
        for action in ("would_keep_existing", "would_replace_existing"):
            with self.subTest(action=action):
                module, recorder = load_deduplicator({"action": action})
                committed = []
                events = []

                def commit():
                    committed.extend(recorder.processed)
                    recorder.processed.clear()
                    events.append("commit")

                def close():
                    recorder.processed.clear()
                    events.append("close")

                db = SimpleNamespace(commit=commit, close=close, rollback=lambda: None)
                module.get_db_context = lambda: db
                module.entry_processed = lambda db, entry_id: any(
                    record["miniflux_entry_id"] == entry_id for record in committed
                )
                module.find_exact_duplicate = lambda *args: SimpleNamespace(
                    miniflux_entry_id=20, title="Lower", feed_id=20,
                )
                deduplicator = module.Deduplicator.__new__(module.Deduplicator)
                deduplicator.miniflux = MinifluxStub()
                deduplicator._extract_text = lambda entry: ("exact body", "full")
                deduplicator._can_use_exact_hash = lambda *args: True

                result = deduplicator.process_entry(self.make_entry())

                self.assertNotEqual(result.decision_path, "processing_error")
                self.assertEqual(events, ["commit", "close"])
                self.assertEqual(committed[-1]["miniflux_entry_id"], 10)
                self.assertEqual(
                    deduplicator.process_entry(self.make_entry()).decision_path, "skipped",
                )
                if action == "would_replace_existing":
                    self.assertEqual(recorder.stored[0]["miniflux_entry_id"], 10)
                    self.assertEqual(recorder.deleted, [20])
                    self.assertEqual(committed[0]["outcome"], "duplicate")

    def test_duplicate_terminal_state_skips_same_entry_on_next_poll(self):
        priority_record = {"action": "would_keep_existing"}
        module, recorder = load_deduplicator(priority_record)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        deduplicator.miniflux = MinifluxStub()
        entry = self.make_entry()
        first_result = self.make_duplicate_result(module)
        db = SimpleNamespace(rollback=lambda: None)

        deduplicator._finalize_duplicate_decision(
            entry=entry,
            result=first_result,
            db=db,
            embedding=[0.5],
            extracted_text="preferred body",
        )
        second_result = deduplicator.process_entry(entry, db=db)

        self.assertEqual(second_result.decision_path, "skipped")
        self.assertEqual(deduplicator.miniflux.read_ids, [10])
        self.assertEqual(len(recorder.processed), 1)


if __name__ == "__main__":
    unittest.main()
