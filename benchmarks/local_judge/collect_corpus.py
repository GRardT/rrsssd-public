#!/usr/bin/env python3
"""Collect reproducible real-article judge pairs from rrsssd runtime data."""

import argparse
import html
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_LOG_DIR = Path("var/deduper")
DEFAULT_OUTPUT = Path("var/benchmarks/local_judge/candidates.jsonl")
DEFAULT_MINIFLUX_URL = "http://127.0.0.1:8380"


def parse_dotenv(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def clean_text(value: Optional[str]) -> str:
    if not value:
        return ""
    value = re.sub(r"(?is)<script.*?>.*?</script>", " ", value)
    value = re.sub(r"(?is)<style.*?>.*?</style>", " ", value)
    value = re.sub(r"(?s)<[^>]+>", " ", value)
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def build_article_blob(entry: Dict, content_chars: int) -> str:
    """Mirror deduper.llm_judge.build_article_blob for persisted benchmark input."""
    title = clean_text(entry.get("title"))
    content = clean_text(entry.get("content") or entry.get("summary"))
    if content_chars > 0:
        content = content[:content_chars]
    parts = [f"Title: {title or '(missing)'}"]
    if content:
        parts.append(f"Content: {content}")
    return "\n".join(parts)


def load_successful_pairs(log_dir: Path) -> List[Dict]:
    latest_by_pair: Dict[Tuple[int, int], Dict] = {}
    for path in sorted(log_dir.glob("llm_judge_*.log")):
        with path.open(errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("llm_parse_ok") or row.get("llm_answer") not in {"yes", "no"}:
                    continue
                entry_id = row.get("entry_id")
                candidate_id = row.get("candidate_entry_id")
                if not isinstance(entry_id, int) or not isinstance(candidate_id, int):
                    continue
                pair_key = tuple(sorted((entry_id, candidate_id)))
                latest_by_pair[pair_key] = row
    return list(latest_by_pair.values())


def score_bin(score: float) -> str:
    if score < 0.85:
        return "low"
    if score < 0.88:
        return "mid"
    return "high"


def select_pairs(rows: List[Dict], limit: int, seed: int) -> List[Dict]:
    """Stratify by prior answer and score band without treating it as truth."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[Dict]] = {}
    for row in rows:
        score = float(row.get("bi_score") or 0.0)
        key = (row["llm_answer"], score_bin(score))
        buckets.setdefault(key, []).append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected: List[Dict] = []
    keys = [
        (answer, band)
        for band in ("low", "mid", "high")
        for answer in ("yes", "no")
    ]
    while len(selected) < limit:
        made_progress = False
        for key in keys:
            bucket = buckets.get(key, [])
            if bucket and len(selected) < limit:
                selected.append(bucket.pop())
                made_progress = True
        if not made_progress:
            break
    return selected


def fetch_entry(base_url: str, token: str, entry_id: int) -> Optional[Dict]:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/entries/{entry_id}",
        headers={"X-Auth-Token": token},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        print(f"Skipping missing entry {entry_id}: {exc}", file=sys.stderr)
        return None


def write_rows(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--content-chars", type=int, default=1000)
    parser.add_argument("--miniflux-url")
    args = parser.parse_args()

    dotenv = parse_dotenv(Path(".env"))
    token = os.getenv("MINIFLUX_API_TOKEN") or dotenv.get("MINIFLUX_API_TOKEN")
    base_url = (
        args.miniflux_url
        or os.getenv("MINIFLUX_BASE_URL")
        or dotenv.get("MINIFLUX_BASE_URL")
        or DEFAULT_MINIFLUX_URL
    )
    if not token:
        raise RuntimeError("MINIFLUX_API_TOKEN is required via environment or .env")

    candidates = select_pairs(load_successful_pairs(args.log_dir), args.limit * 2, args.seed)
    cache: Dict[int, Optional[Dict]] = {}
    corpus: List[Dict] = []
    for source in candidates:
        entry_id = int(source["entry_id"])
        candidate_id = int(source["candidate_entry_id"])
        if entry_id not in cache:
            cache[entry_id] = fetch_entry(base_url, token, entry_id)
        if candidate_id not in cache:
            cache[candidate_id] = fetch_entry(base_url, token, candidate_id)
        entry = cache[entry_id]
        candidate = cache[candidate_id]
        if not entry or not candidate:
            continue
        corpus.append(
            {
                "sample_id": f"{entry_id}:{candidate_id}",
                "entry_id": entry_id,
                "candidate_entry_id": candidate_id,
                "title_a": clean_text(entry.get("title")),
                "title_b": clean_text(candidate.get("title")),
                "article_a": build_article_blob(entry, args.content_chars),
                "article_b": build_article_blob(candidate, args.content_chars),
                "bi_score": float(source.get("bi_score") or 0.0),
                "source_timestamp": source.get("ts"),
                "selection_model": source.get("llm_model"),
                "selection_model_answer": source.get("llm_answer"),
                "reference_label": None,
                "label_notes": "",
                "label_status": "pending_review",
                "content_chars": args.content_chars,
                "prompt_builder": "build_messages_v1",
                "data_origin": "rrsssd_miniflux_and_llm_judge_logs",
            }
        )
        if len(corpus) >= args.limit:
            break

    write_rows(args.output, corpus)
    yes_count = sum(row["selection_model_answer"] == "yes" for row in corpus)
    no_count = sum(row["selection_model_answer"] == "no" for row in corpus)
    print(f"Wrote {len(corpus)} real pairs to {args.output} (selection yes={yes_count}, no={no_count})")
    return 0 if len(corpus) == args.limit else 1


if __name__ == "__main__":
    sys.exit(main())
