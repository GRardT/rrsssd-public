#!/usr/bin/env python3
"""
Score log compatibility tests for judgment semantics fields.
"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def load_score_logger():
    config = types.ModuleType("config")
    config.get_settings = lambda: SimpleNamespace(timezone="UTC")
    original = sys.modules.get("config")
    sys.modules["config"] = config
    try:
        path = Path(__file__).parents[1] / "deduper" / "score_logger.py"
        spec = importlib.util.spec_from_file_location("score_logger_semantics_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if original is None:
            sys.modules.pop("config", None)
        else:
            sys.modules["config"] = original


class ScoreLoggerSemanticsTests(unittest.TestCase):
    def test_log_keeps_legacy_fields_and_adds_judgment_fields(self):
        module = load_score_logger()
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = module.ScoreLogger(str(Path(tmpdir) / "dedup_scores.log"))
            logger.log(
                entry_id=1,
                title="Title",
                duplicate=False,
                detection_method="llm_failure_unique",
                decision_path="llm_failure_unique",
                top_match_id=2,
                top_match_title="Match",
                score=0.86,
                threshold=None,
                extraction_chars=100,
                mode="full",
                bi_encoder_score=0.86,
                judgment_status="deferred_local",
                judgment_route="local_deferred",
                local_fallback_queued=True,
                local_fallback_reason="http_429",
            )
            logger.close()

            paths = sorted(Path(tmpdir).glob("dedup_scores_*.log"))
            self.assertEqual(len(paths), 1)
            row = json.loads(paths[0].read_text().strip())

        self.assertEqual(row["decision_path"], "llm_failure_unique")
        self.assertEqual(row["detection"], "llm_failure_unique")
        self.assertEqual(row["judgment_status"], "deferred_local")
        self.assertEqual(row["judgment_route"], "local_deferred")
        self.assertTrue(row["local_fallback_queued"])
        self.assertEqual(row["local_fallback_reason"], "http_429")


if __name__ == "__main__":
    unittest.main()
