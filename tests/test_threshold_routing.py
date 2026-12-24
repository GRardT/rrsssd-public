#!/usr/bin/env python3
"""
Focused boundary checks for dedupe routing thresholds.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "deduper"))

from thresholds import (  # noqa: E402
    DEFAULT_BI_ENCODER_LOWER_THRESHOLD,
    DEFAULT_BI_ENCODER_UPPER_THRESHOLD,
    classify_score,
)


class ThresholdRoutingTests(unittest.TestCase):
    def test_score_below_lower_is_unique(self):
        self.assertEqual(classify_score(0.8199, DEFAULT_BI_ENCODER_LOWER_THRESHOLD, DEFAULT_BI_ENCODER_UPPER_THRESHOLD), "unique")

    def test_score_at_lower_is_gray_zone(self):
        self.assertEqual(classify_score(0.8200, DEFAULT_BI_ENCODER_LOWER_THRESHOLD, DEFAULT_BI_ENCODER_UPPER_THRESHOLD), "gray_zone")

    def test_score_below_upper_is_gray_zone(self):
        self.assertEqual(classify_score(0.9099, DEFAULT_BI_ENCODER_LOWER_THRESHOLD, DEFAULT_BI_ENCODER_UPPER_THRESHOLD), "gray_zone")

    def test_score_at_upper_is_duplicate(self):
        self.assertEqual(classify_score(0.9100, DEFAULT_BI_ENCODER_LOWER_THRESHOLD, DEFAULT_BI_ENCODER_UPPER_THRESHOLD), "duplicate")


if __name__ == "__main__":
    unittest.main()
