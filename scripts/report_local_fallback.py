#!/usr/bin/env python3
"""
Generate a standalone HTML report for local fallback activity and host telemetry.
Stdlib-only on purpose.
"""

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List
from zoneinfo import ZoneInfo


DEFAULT_LOG_DIR = Path(__file__).parents[1] / "var" / "deduper"
DEFAULT_OUTPUT = Path(__file__).parents[1] / "reports" / "local_fallback_last24h.html"
DEFAULT_TIMEZONE = ZoneInfo("Europe/Madrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a standalone local fallback HTML report")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    return parser.parse_args()


def parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=DEFAULT_TIMEZONE)
    return parsed


def window_from_args(args: argparse.Namespace) -> tuple[datetime, datetime]:
    end = parse_iso(args.end) if args.end else datetime.now(DEFAULT_TIMEZONE)
    start = parse_iso(args.start) if args.start else end - timedelta(hours=args.hours)
    return start, end


def load_jsonl_rows(log_dir: Path, prefix: str, start: datetime, end: datetime) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(log_dir.glob(f"{prefix}_*.log")):
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts = row.get("ts")
                if not ts:
                    continue
                try:
                    row_ts = parse_iso(ts)
                except ValueError:
                    continue
                if start <= row_ts <= end:
                    row["_ts"] = row_ts
                    rows.append(row)
    rows.sort(key=lambda row: row["_ts"])
    return rows


def scale_points(rows: List[Dict[str, Any]], key: str, width: int, height: int) -> str:
    if not rows:
        return ""

    values = [row.get(key) for row in rows if isinstance(row.get(key), (int, float))]
    if not values:
        return ""
    min_value = min(values)
    max_value = max(values)
    span = max(max_value - min_value, 1.0)
    total = max(len(rows) - 1, 1)
    points = []
    for index, row in enumerate(rows):
        value = row.get(key)
        if not isinstance(value, (int, float)):
            continue
        x = round((index / total) * width, 2)
        y = round(height - ((value - min_value) / span) * height, 2)
        points.append(f"{x},{y}")
    return " ".join(points)


def summarize_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    temps = [row["temp_c"] for row in rows if isinstance(row.get("temp_c"), (int, float))]
    loads = [row["load_1m"] for row in rows if isinstance(row.get("load_1m"), (int, float))]
    queue = [row["queue_pending"] for row in rows if isinstance(row.get("queue_pending"), (int, float))]
    return {
        "samples": len(rows),
        "max_temp_c": max(temps) if temps else None,
        "avg_temp_c": round(statistics.mean(temps), 2) if temps else None,
        "max_load_1m": max(loads) if loads else None,
        "avg_load_1m": round(statistics.mean(loads), 3) if loads else None,
        "max_queue_pending": max(queue) if queue else None,
        "avg_queue_pending": round(statistics.mean(queue), 2) if queue else None,
    }


def summarize_events(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    actions = Counter(row.get("action") for row in rows)
    return {
        "actions": actions,
        "attempts": actions.get("local_judge_attempt", 0),
        "duplicates": actions.get("resolved_duplicate", 0),
        "uniques": actions.get("resolved_unique", 0),
        "expired": actions.get("dropped_expired", 0),
        "read_drops": actions.get("dropped_read", 0),
        "queued": actions.get("queue_enqueued", 0),
    }


def summarize_blockers(rows: List[Dict[str, Any]]) -> Counter:
    blockers = Counter()
    for row in rows:
        if row.get("action") == "worker_blocked":
            blockers[row.get("reason")] += 1
    return blockers


def summarize_attribution(rows: List[Dict[str, Any]]) -> tuple[List[tuple[str, int]], List[tuple[str, int]]]:
    containers = Counter()
    processes = Counter()
    for row in rows:
        for container in row.get("top_containers") or []:
            name = container.get("container_name")
            if name:
                containers[name] += 1
        for process in row.get("top_processes") or []:
            command = process.get("command")
            if command:
                processes[command] += 1
    return containers.most_common(8), processes.most_common(8)


def format_table_rows(rows: Iterable[Dict[str, Any]], columns: List[str], limit: int = 10) -> str:
    header = "".join(f"<th>{escape_html(column)}</th>" for column in columns)
    body_rows = []
    for row in list(rows)[:limit]:
        cells = "".join(f"<td>{escape_html(str(row.get(column, '')))}</td>" for column in columns)
        body_rows.append(f"<tr>{cells}</tr>")
    if not body_rows:
        body_rows.append(f"<tr><td colspan=\"{len(columns)}\">No rows in window</td></tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def format_counter_rows(counter: Counter, labels: tuple[str, str]) -> str:
    header = "".join(f"<th>{escape_html(label)}</th>" for label in labels)
    rows = []
    for key, value in counter.most_common():
        rows.append(f"<tr><td>{escape_html(str(key))}</td><td>{value}</td></tr>")
    if not rows:
        rows.append("<tr><td colspan=\"2\">No rows in window</td></tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def escape_html(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_html(
    start: datetime,
    end: datetime,
    metrics_rows: List[Dict[str, Any]],
    event_rows: List[Dict[str, Any]],
    attribution_rows: List[Dict[str, Any]],
    parse_rows: List[Dict[str, Any]],
) -> str:
    metrics = summarize_metrics(metrics_rows)
    events = summarize_events(event_rows)
    blockers = summarize_blockers(event_rows)
    top_containers, top_processes = summarize_attribution(attribution_rows)

    width = 880
    height = 220
    temp_points = scale_points(metrics_rows, "temp_c", width, height)
    load_points = scale_points(metrics_rows, "load_1m", width, height)
    queue_points = scale_points(metrics_rows, "queue_pending", width, height)

    parse_table_rows = []
    for row in parse_rows:
        parse_table_rows.append(
            {
                "ts": row.get("ts"),
                "entry_id": row.get("entry_id"),
                "candidate_entry_id": row.get("candidate_entry_id"),
                "entry_title": row.get("entry_title"),
                "candidate_title": row.get("candidate_title"),
                "bi_score": row.get("bi_score"),
                "finish_reason": row.get("finish_reason"),
                "raw_output": row.get("raw_output"),
            }
        )

    def counter_table(items: List[tuple[str, int]], left: str, right: str) -> str:
        rows = [f"<tr><td>{escape_html(name)}</td><td>{count}</td></tr>" for name, count in items]
        if not rows:
            rows.append("<tr><td colspan=\"2\">No rows in window</td></tr>")
        return f"<table><thead><tr><th>{left}</th><th>{right}</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Local Fallback Report</title>
  <style>
    body {{ font-family: Georgia, serif; margin: 24px; background: #f7f4ec; color: #1f1b16; }}
    h1, h2 {{ margin: 0 0 12px; }}
    .meta {{ margin-bottom: 24px; color: #5d5246; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(280px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #fffdf8; border: 1px solid #d9cdbd; border-radius: 10px; padding: 16px; }}
    .chart {{ margin-bottom: 24px; background: #fffdf8; border: 1px solid #d9cdbd; border-radius: 10px; padding: 16px; }}
    svg {{ width: 100%; height: auto; background: #faf7f0; border-radius: 6px; }}
    polyline {{ fill: none; stroke-width: 3; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; border-bottom: 1px solid #e8dece; padding: 8px; vertical-align: top; }}
    th {{ background: #f4ede2; }}
    pre {{ white-space: pre-wrap; word-break: break-word; margin: 0; font-size: 13px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  </style>
</head>
<body>
  <h1>Local Fallback Report</h1>
  <div class="meta">Window: {escape_html(start.isoformat(timespec="seconds"))} to {escape_html(end.isoformat(timespec="seconds"))}</div>

  <div class="grid">
    <div class="card"><h2>Metrics Summary</h2>
      <table><tbody>
        <tr><th>Samples</th><td>{metrics['samples']}</td></tr>
        <tr><th>Max Temp</th><td>{metrics['max_temp_c']}</td></tr>
        <tr><th>Avg Temp</th><td>{metrics['avg_temp_c']}</td></tr>
        <tr><th>Max Load</th><td>{metrics['max_load_1m']}</td></tr>
        <tr><th>Avg Load</th><td>{metrics['avg_load_1m']}</td></tr>
        <tr><th>Max Queue</th><td>{metrics['max_queue_pending']}</td></tr>
        <tr><th>Avg Queue</th><td>{metrics['avg_queue_pending']}</td></tr>
      </tbody></table>
    </div>
    <div class="card"><h2>Event Summary</h2>
      <table><tbody>
        <tr><th>Queued</th><td>{events['queued']}</td></tr>
        <tr><th>Attempts</th><td>{events['attempts']}</td></tr>
        <tr><th>Resolved Duplicate</th><td>{events['duplicates']}</td></tr>
        <tr><th>Resolved Unique</th><td>{events['uniques']}</td></tr>
        <tr><th>Expired</th><td>{events['expired']}</td></tr>
        <tr><th>Read Drops</th><td>{events['read_drops']}</td></tr>
        <tr><th>Parse Failures</th><td>{len(parse_rows)}</td></tr>
      </tbody></table>
    </div>
  </div>

  <div class="chart">
    <h2>Temperature Curve</h2>
    <svg viewBox="0 0 {width} {height}">
      <polyline points="{temp_points}" stroke="#c0492e"></polyline>
    </svg>
  </div>

  <div class="chart">
    <h2>Load Curve</h2>
    <svg viewBox="0 0 {width} {height}">
      <polyline points="{load_points}" stroke="#2c6fbb"></polyline>
    </svg>
  </div>

  <div class="chart">
    <h2>Queue Depth Curve</h2>
    <svg viewBox="0 0 {width} {height}">
      <polyline points="{queue_points}" stroke="#4d7c45"></polyline>
    </svg>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Worker Block Reasons</h2>
      {format_counter_rows(blockers, ("Reason", "Count"))}
    </div>
    <div class="card">
      <h2>Top Containers</h2>
      {counter_table(top_containers, "Container", "Minutes Present")}
    </div>
  </div>

  <div class="card" style="margin-bottom:24px;">
    <h2>Top Processes</h2>
    {counter_table(top_processes, "Command", "Minutes Present")}
  </div>

  <div class="card">
    <h2>Recent Parse Failures</h2>
    {format_table_rows(parse_table_rows, ["ts", "entry_id", "candidate_entry_id", "entry_title", "candidate_title", "bi_score", "finish_reason", "raw_output"], limit=50)}
  </div>
</body>
</html>"""


def main() -> int:
    args = parse_args()
    start, end = window_from_args(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    metrics_rows = load_jsonl_rows(args.log_dir, "local_fallback_metrics", start, end)
    event_rows = load_jsonl_rows(args.log_dir, "local_fallback", start, end)
    attribution_rows = load_jsonl_rows(args.log_dir, "local_fallback_attribution", start, end)
    parse_rows = load_jsonl_rows(args.log_dir, "local_parse_failures", start, end)

    html = build_html(start, end, metrics_rows, event_rows, attribution_rows, parse_rows)
    args.output.write_text(html)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
