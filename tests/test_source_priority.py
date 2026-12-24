#!/usr/bin/env python3
"""
Focused checks for source-priority audit semantics.
"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def load_source_priority(settings):
    config = types.ModuleType("config")
    config.get_settings = lambda: settings
    original = sys.modules.get("config")
    sys.modules["config"] = config
    try:
        path = Path(__file__).parents[1] / "deduper" / "source_priority.py"
        spec = importlib.util.spec_from_file_location("source_priority_semantics_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if original is None:
            sys.modules.pop("config", None)
        else:
            sys.modules["config"] = original


class SourcePriorityTests(unittest.TestCase):
    def make_settings(self, mode="audit", feed_ids="10,20"):
        return SimpleNamespace(
            timezone="UTC",
            source_priority_mode=mode,
            source_priority_feed_ids=feed_ids,
        )

    def test_feed_ids_rank_in_config_order(self):
        module = load_source_priority(self.make_settings())
        config = module.parse_source_priority_feed_ids("42, 7, 99")

        self.assertTrue(config.enabled)
        self.assertEqual(config.ranks, {42: 0, 7: 1, 99: 2})

    def test_malformed_feed_ids_disable_priority(self):
        module = load_source_priority(self.make_settings())
        config = module.parse_source_priority_feed_ids("42, nope")

        self.assertFalse(config.enabled)
        self.assertEqual(config.disabled_reason, "invalid_feed_id:nope")

    def test_audit_records_current_higher_priority_as_would_replace(self):
        settings = self.make_settings(mode="audit", feed_ids="10,20")
        module = load_source_priority(settings)

        with tempfile.TemporaryDirectory() as tmpdir:
            module.init_source_priority_logger(str(Path(tmpdir) / "source_priority.log"))
            record = module.audit_source_priority(
                entry_id=1,
                entry_title="Preferred",
                entry_feed_id=10,
                matched_entry_id=2,
                matched_title="Lower",
                matched_feed_id=20,
                detection_method="bi_encoder_high",
                decision_path="bi_encoder_high",
                score=0.95,
            )
            module.get_source_priority_logger().close()

            paths = sorted(Path(tmpdir).glob("source_priority_*.log"))
            self.assertEqual(len(paths), 1)
            row = json.loads(paths[0].read_text().strip())

        self.assertEqual(record["action"], "would_replace_existing")
        self.assertEqual(row["action"], "would_replace_existing")
        self.assertEqual(row["entry_priority_rank"], 0)
        self.assertEqual(row["matched_priority_rank"], 1)

    def test_audit_records_existing_higher_priority_as_would_keep(self):
        module = load_source_priority(self.make_settings(mode="audit", feed_ids="10,20"))
        record = module.audit_source_priority(
            entry_id=1,
            entry_title="Lower",
            entry_feed_id=20,
            matched_entry_id=2,
            matched_title="Preferred",
            matched_feed_id=10,
            detection_method="llm_judge",
            decision_path="llm_accept",
            score=0.86,
        )

        self.assertEqual(record["action"], "would_keep_existing")

    def test_off_mode_returns_no_record(self):
        module = load_source_priority(self.make_settings(mode="off", feed_ids="10,20"))
        record = module.audit_source_priority(
            entry_id=1,
            entry_title="Entry",
            entry_feed_id=10,
            matched_entry_id=2,
            matched_title="Matched",
            matched_feed_id=20,
            detection_method="exact_hash",
            decision_path="exact_hash",
            score=1.0,
        )

        self.assertIsNone(record)

    def test_unlisted_feed_pair_returns_no_record(self):
        module = load_source_priority(self.make_settings(mode="audit", feed_ids="10,20"))
        current_unlisted = module.audit_source_priority(
            entry_id=1,
            entry_title="Entry",
            entry_feed_id=99,
            matched_entry_id=2,
            matched_title="Matched",
            matched_feed_id=20,
            detection_method="bi_encoder_high",
            decision_path="bi_encoder_high",
            score=0.95,
        )
        matched_unlisted = module.audit_source_priority(
            entry_id=1,
            entry_title="Entry",
            entry_feed_id=10,
            matched_entry_id=2,
            matched_title="Matched",
            matched_feed_id=99,
            detection_method="bi_encoder_high",
            decision_path="bi_encoder_high",
            score=0.95,
        )

        self.assertIsNone(current_unlisted)
        self.assertIsNone(matched_unlisted)

    def test_enforce_mode_returns_same_scoped_replacement_action(self):
        module = load_source_priority(self.make_settings(mode="enforce", feed_ids="10,20"))
        record = module.audit_source_priority(
            entry_id=1,
            entry_title="Preferred",
            entry_feed_id=10,
            matched_entry_id=2,
            matched_title="Lower",
            matched_feed_id=20,
            detection_method="bi_encoder_high",
            decision_path="bi_encoder_high",
            score=0.95,
        )

        self.assertEqual(record["mode"], "enforce")
        self.assertEqual(record["action"], "would_replace_existing")


if __name__ == "__main__":
    unittest.main()
