"""
Canonical dedupe routing thresholds.
"""

DEFAULT_BI_ENCODER_UPPER_THRESHOLD = 0.91
DEFAULT_BI_ENCODER_LOWER_THRESHOLD = 0.82


def classify_score(score: float, lower: float, upper: float) -> str:
    if score >= upper:
        return "duplicate"
    if score < lower:
        return "unique"
    return "gray_zone"
