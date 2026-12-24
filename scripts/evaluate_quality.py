#!/usr/bin/env python3
"""
Utilities for building and evaluating a labeled quality sample from dedup score logs.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_LOG_DIR = Path(__file__).parents[1] / "var" / "deduper"
DEFAULT_OUTPUT = Path("quality_sample.jsonl")


def load_latest_rows(log_dir: Path):
    rows = {}
    for path in sorted(log_dir.glob("dedup_scores_*.log")):
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue

                entry_id = row.get("entry_id")
                if entry_id is None:
                    continue

                decision_path = get_decision_path(row)
                existing = rows.get(entry_id)
                if existing is None:
                    rows[entry_id] = row
                    continue

                existing_path = get_decision_path(existing)
                row_ts = row.get("ts", "")
                existing_ts = existing.get("ts", "")

                if existing_path == "skipped" and decision_path != "skipped":
                    rows[entry_id] = row
                elif existing_path != "skipped" and decision_path == "skipped":
                    continue
                elif row_ts >= existing_ts:
                    rows[entry_id] = row

    return list(rows.values())


def get_decision_path(row):
    return row.get("decision_path") or row.get("detection") or "unknown"


def get_row_timestamp(row):
    return row.get("ts", "")


def get_primary_score(row):
    score = row.get("score")
    return score if score is not None else -1.0


def normalize_text(value):
    if not value:
        return ""
    lowered = value.lower()
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def cluster_key(row):
    if row.get("top_match_id") is not None:
        return f"match-id:{row['top_match_id']}"

    top_match_title = normalize_text(row.get("top_match_title"))
    if top_match_title:
        return f"match-title:{top_match_title[:80]}"

    title = normalize_text(row.get("title"))
    if title:
        return f"title:{title[:80]}"

    return f"entry:{row.get('entry_id')}"


def normalize_row(row):
    return {
        "sample_id": f"entry-{row.get('entry_id')}",
        "entry_id": row.get("entry_id"),
        "title": row.get("title"),
        "top_match_id": row.get("top_match_id"),
        "top_match_title": row.get("top_match_title"),
        "predicted_duplicate": bool(row.get("duplicate")),
        "decision_path": row.get("decision_path") or row.get("detection") or "unknown",
        "mode": row.get("mode"),
        "score": row.get("score"),
        "threshold": row.get("threshold"),
        "bi_encoder_score": row.get("bi_encoder_score"),
        "llm_requested_model": row.get("llm_requested_model"),
        "llm_answer": row.get("llm_answer"),
        "llm_parse_ok": row.get("llm_parse_ok"),
        "llm_model": row.get("llm_model"),
        "llm_fallback_used": row.get("llm_fallback_used"),
        "llm_error_type": row.get("llm_error_type"),
        "judgment_status": row.get("judgment_status"),
        "judgment_route": row.get("judgment_route"),
        "local_fallback_queued": row.get("local_fallback_queued"),
        "local_fallback_reason": row.get("local_fallback_reason"),
        "ts": row.get("ts"),
        "review_bucket": None,
        "human_label": None,
        "notes": "",
    }


def build_sample(rows, per_bucket, seed):
    random.seed(seed)
    buckets = defaultdict(list)

    for row in rows:
        decision_path = row.get("decision_path") or row.get("detection") or "unknown"
        if decision_path == "skipped":
            continue
        buckets[decision_path].append(normalize_row(row))

    sample = []
    for decision_path, bucket_rows in sorted(buckets.items()):
        shuffled = list(bucket_rows)
        random.shuffle(shuffled)
        sample.extend(shuffled[:per_bucket])

    sample.sort(key=lambda row: (row["decision_path"], row["entry_id"]))
    return sample


def sort_rows_for_bucket(rows, decision_path):
    if decision_path == "bi_encoder_high":
        return sorted(
            rows,
            key=lambda row: (
                row.get("bi_encoder_score") is None,
                row.get("bi_encoder_score", 1.0),
                -row.get("entry_id", 0),
            ),
        )

    if decision_path == "exact_hash":
        return sorted(rows, key=get_row_timestamp, reverse=True)

    if decision_path == "stored_unique":
        return sorted(
            rows,
            key=lambda row: (
                row.get("bi_encoder_score") is None,
                row.get("bi_encoder_score", row.get("score", -1.0)),
                get_row_timestamp(row),
            ),
            reverse=True,
        )

    if decision_path == "llm_accept":
        return sorted(
            rows,
            key=lambda row: (
                row.get("llm_parse_ok") is False,
                row.get("bi_encoder_score") is None,
                row.get("bi_encoder_score", -1.0),
                get_row_timestamp(row),
            ),
            reverse=True,
        )

    if decision_path in {"llm_reject", "llm_failure_unique"}:
        return sorted(
            rows,
            key=lambda row: (
                row.get("judgment_status") == "deferred_local",
                row.get("llm_parse_ok") is False,
                row.get("bi_encoder_score") is None,
                row.get("bi_encoder_score", -1.0),
                get_row_timestamp(row),
            ),
            reverse=True,
        )

    return sorted(rows, key=get_row_timestamp, reverse=True)


def build_review_batch(rows, seed, plan=None):
    random.seed(seed)
    plan = plan or {
        "llm_accept": 10,
        "llm_reject": 10,
        "llm_failure_unique": 5,
        "bi_encoder_high": 5,
        "exact_hash": 3,
        "stored_unique": 2,
    }

    rows_by_path = defaultdict(list)
    for row in rows:
        decision_path = get_decision_path(row)
        if decision_path == "skipped":
            continue
        rows_by_path[decision_path].append(row)

    selected = []
    seen_clusters = set()
    seen_entries = set()

    for decision_path, count in plan.items():
        candidates = sort_rows_for_bucket(rows_by_path.get(decision_path, []), decision_path)
        bucket_selected = []

        for row in candidates:
            if row.get("entry_id") in seen_entries:
                continue
            row_cluster_key = cluster_key(row)
            if row_cluster_key in seen_clusters:
                continue

            normalized = normalize_row(row)
            normalized["review_bucket"] = decision_path
            bucket_selected.append(normalized)
            seen_entries.add(row.get("entry_id"))
            seen_clusters.add(row_cluster_key)

            if len(bucket_selected) == count:
                break

        if len(bucket_selected) < count:
            for row in candidates:
                if row.get("entry_id") in seen_entries:
                    continue

                normalized = normalize_row(row)
                normalized["review_bucket"] = decision_path
                bucket_selected.append(normalized)
                seen_entries.add(row.get("entry_id"))

                if len(bucket_selected) == count:
                    break

        selected.extend(bucket_selected[:count])

    selected.sort(
        key=lambda row: (
            row.get("review_bucket", ""),
            row.get("ts", ""),
            row.get("entry_id", 0),
        )
    )
    return selected


def write_sample(rows, output_path: Path):
    with open(output_path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def load_labeled_rows(input_path: Path):
    rows = []
    with open(input_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def normalize_human_label(value):
    if value in (True, False):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "duplicate", "dup", "yes", "y"}:
            return True
        if normalized in {"false", "unique", "non-duplicate", "no", "n"}:
            return False
    raise ValueError(f"Unrecognized human_label value: {value!r}")


def report(rows):
    labeled = []
    for row in rows:
        human = normalize_human_label(row.get("human_label"))
        if human is None:
            continue
        labeled.append((row, human))

    if not labeled:
        print("No labeled rows found. Add human_label=true/false before running report.")
        return 1

    tp = fp = tn = fn = 0
    by_path = Counter()
    by_mode = Counter()

    for row, human in labeled:
        predicted = bool(row.get("predicted_duplicate"))
        path = row.get("decision_path", "unknown")
        mode = row.get("mode", "unknown")

        if predicted and human:
            tp += 1
            by_path[f"{path}:correct"] += 1
            by_mode[f"{mode}:correct"] += 1
        elif predicted and not human:
            fp += 1
            by_path[f"{path}:wrong"] += 1
            by_mode[f"{mode}:wrong"] += 1
        elif not predicted and human:
            fn += 1
            by_path[f"{path}:wrong"] += 1
            by_mode[f"{mode}:wrong"] += 1
        else:
            tn += 1
            by_path[f"{path}:correct"] += 1
            by_mode[f"{mode}:correct"] += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(labeled) if labeled else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print(f"Labeled rows: {len(labeled)}")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
    print(f"Accuracy:  {accuracy:.3f}")
    print("\nBy decision path:")
    for key, count in sorted(by_path.items()):
        print(f"  {key}: {count}")
    print("\nBy extraction mode:")
    for key, count in sorted(by_mode.items()):
        print(f"  {key}: {count}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Build and evaluate rrsssd quality samples")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample_parser = subparsers.add_parser("sample", help="Build a labeled sample skeleton from current logs")
    sample_parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    sample_parser.add_argument("--per-bucket", type=int, default=15)
    sample_parser.add_argument("--seed", type=int, default=42)
    sample_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    batch_parser = subparsers.add_parser(
        "review-batch",
        help="Build the first manual review batch with a fixed decision-path mix",
    )
    batch_parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    batch_parser.add_argument("--seed", type=int, default=42)
    batch_parser.add_argument("--output", type=Path, default=Path("quality_review_batch_01.jsonl"))

    report_parser = subparsers.add_parser("report", help="Report quality metrics from a labeled sample")
    report_parser.add_argument("--input", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "sample":
        rows = load_latest_rows(args.log_dir)
        sample = build_sample(rows, args.per_bucket, args.seed)
        write_sample(sample, args.output)
        print(f"Wrote {len(sample)} sample rows to {args.output}")
        return 0

    if args.command == "review-batch":
        rows = load_latest_rows(args.log_dir)
        batch = build_review_batch(rows, args.seed)
        write_sample(batch, args.output)
        counts = Counter(row["review_bucket"] for row in batch)
        print(f"Wrote {len(batch)} review rows to {args.output}")
        print(f"Bucket mix: {dict(counts)}")
        return 0

    labeled_rows = load_labeled_rows(args.input)
    return report(labeled_rows)


if __name__ == "__main__":
    sys.exit(main())
