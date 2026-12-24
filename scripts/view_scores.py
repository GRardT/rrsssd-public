#!/usr/bin/env python3
"""
Terminal-based dedup score log viewer.
Color-coded, sortable, filterable — no web server needed.
Reads all dedup_scores_YYYY-MM-DD.log files in the log directory.
"""

import argparse
import glob as glob_module
import json
import sys
from collections import Counter
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deduper"))
from thresholds import (
    DEFAULT_BI_ENCODER_LOWER_THRESHOLD,
    DEFAULT_BI_ENCODER_UPPER_THRESHOLD,
)

console = Console()

DEFAULT_LOG_DIR = Path(__file__).parents[1] / "var" / "deduper"


def load_logs(log_dir: Path):
    pattern = log_dir / "dedup_scores_*.log"
    paths = sorted(glob_module.glob(str(pattern)))

    rows_by_entry = {}
    skipped = 0

    for path in paths:
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue

                entry_id = row.get("entry_id")
                if entry_id is None:
                    continue

                rows_by_entry.setdefault(entry_id, []).append(row)

    if skipped:
        console.print(f"[dim]Skipped {skipped} line(s) with parse errors[/dim]")

    for entry_rows in rows_by_entry.values():
        entry_rows.sort(key=lambda row: row.get("ts", ""))

    return rows_by_entry


def select_latest_rows(rows_by_entry, include_skipped=False, latest_state=False):
    selected = []

    for entry_rows in rows_by_entry.values():
        if latest_state:
            selected.append(entry_rows[-1])
            continue

        if include_skipped:
            selected.append(entry_rows[-1])
            continue

        non_skipped = [row for row in entry_rows if row.get("mode") != "skipped"]
        if non_skipped:
            selected.append(non_skipped[-1])
        else:
            selected.append(entry_rows[-1])

    return selected


def is_near_miss(row):
    judgment_status = row.get("judgment_status")
    if judgment_status in {"deferred_local", "unjudged_fail_open"}:
        return True

    decision_path = row.get("decision_path") or row.get("detection")
    if decision_path in {"llm_reject", "llm_failure_unique"}:
        return True

    bi_score = row.get("bi_encoder_score")
    score = row.get("score") or 0
    duplicate = row.get("duplicate")
    if duplicate:
        return False

    if bi_score is not None:
        return DEFAULT_BI_ENCODER_LOWER_THRESHOLD <= bi_score < DEFAULT_BI_ENCODER_UPPER_THRESHOLD

    return DEFAULT_BI_ENCODER_LOWER_THRESHOLD <= score < DEFAULT_BI_ENCODER_UPPER_THRESHOLD


def filter_rows(rows, args):
    if args.duplicates_only:
        rows = [r for r in rows if r.get("duplicate")]
    elif args.non_duplicates:
        rows = [r for r in rows if not r.get("duplicate")]
    elif args.near_miss:
        rows = [r for r in rows if is_near_miss(r)]

    if args.mode:
        rows = [r for r in rows if r.get("mode") == args.mode]

    if args.path:
        rows = [r for r in rows if (r.get("decision_path") or r.get("detection")) == args.path]

    if args.min_score is not None:
        rows = [r for r in rows if (r.get("score") or 0) >= args.min_score]

    if args.max_score is not None:
        rows = [r for r in rows if (r.get("score") or 0) <= args.max_score]

    if args.search:
        search_lower = args.search.lower()
        rows = [r for r in rows if search_lower in r.get("title", "").lower()]

    return rows


def score_color(score):
    if score >= DEFAULT_BI_ENCODER_UPPER_THRESHOLD:
        return "bright_red"
    elif score >= DEFAULT_BI_ENCODER_LOWER_THRESHOLD:
        return "red"
    elif score >= 0.70:
        return "orange1"
    elif score >= 0.60:
        return "yellow"
    elif score > 0:
        return "dim"
    return "black"


def mode_label(mode):
    labels = {
        "full": "[cyan]full[/cyan]",
        "fallback": "[magenta]fallback[/magenta]",
        "skipped": "[dim]skipped[/dim]",
    }
    return labels.get(mode, mode)


def summary_stats(rows, all_rows):
    scored = [r for r in all_rows if (r.get("score") or 0) > 0]
    dups = [r for r in all_rows if r.get("duplicate")]
    near = [r for r in all_rows if is_near_miss(r)]
    fresh = [r for r in all_rows if r.get("mode") != "skipped"]
    path_counts = Counter((r.get("decision_path") or r.get("detection") or "unknown") for r in all_rows)
    mode_counts = Counter(r.get("mode", "unknown") for r in all_rows)
    path_lines = "\n".join(
        f"[white]{path}:[/white] [b]{count}[/b]"
        for path, count in path_counts.most_common(6)
    )
    mode_lines = "\n".join(
        f"[white]{mode}:[/white] [b]{count}[/b]"
        for mode, count in mode_counts.most_common()
    )

    panel = Panel(
        f"[white]Total entries:[/white] [b]{len(all_rows)}[/b]\n"
        f"[white]Fresh entries:[/white] [b]{len(fresh)}[/b]\n"
        f"[white]With score:[/white] [b]{len(scored)}[/b]\n"
        f"[white]Duplicates:[/white] [b red]{len(dups)}[/b red]\n"
        f"[white]Near-miss:[/white] [b yellow]{len(near)}[/b yellow]\n\n"
        f"[b]Decision paths[/b]\n{path_lines}\n\n"
        f"[b]Modes[/b]\n{mode_lines}",
        title="Summary",
        box=box.ROUNDED,
        expand=False,
    )
    console.print(panel)


def show_table(rows, args):
    table = Table(
        title=f"Scores ({len(rows)} entries)",
        box=box.SIMPLE,
        show_lines=False,
        pad_edge=False,
    )
    table.add_column("Score", style="bold", width=7, no_wrap=True)
    table.add_column("Bi", width=7, no_wrap=True)
    table.add_column("LLM", width=5, no_wrap=True)
    table.add_column("Model", width=22)
    table.add_column("Dup?", width=4)
    table.add_column("Path", width=22)
    table.add_column("Judgment", width=18)
    table.add_column("Mode", width=9)
    table.add_column("Delta", width=7)
    table.add_column("Entry ID", width=8)
    table.add_column("Title", no_wrap=False)
    table.add_column("Top Match", no_wrap=False)

    for r in rows:
        score = r.get("score") or 0
        bi_score = r.get("bi_encoder_score")
        llm_answer = r.get("llm_answer")
        llm_model = r.get("llm_model") or "—"
        delta = r.get("delta")
        dup = r.get("duplicate", False)
        mode = r.get("mode", "?")
        path = r.get("decision_path") or r.get("detection") or "unknown"
        judgment = r.get("judgment_status") or "unknown"
        title = (r.get("title") or "")[:55]
        match = (r.get("top_match_title") or "")[:55]

        delta_str = f"{delta:+.4f}" if delta is not None else "   -   "
        dup_str = "[red]&#x2713;[/red]" if dup else ""

        c = console.get_style(score_color(score))
        table.add_row(
            f"[{c}]{score:.4f}[/{c}]",
            f"{bi_score:.4f}" if bi_score is not None else "   -   ",
            llm_answer or "  -  ",
            llm_model[:22],
            dup_str,
            path[:22],
            judgment[:18],
            mode_label(mode),
            delta_str,
            str(r.get("entry_id", "")),
            Text(title, style="white"),
            Text(match, style="dim"),
        )

    console.print(table)


def show_detail(rows, args):
    for r in rows[: args.limit]:
        score = r.get("score") or 0
        threshold = r.get("threshold")
        dup = r.get("duplicate", False)
        detection = r.get("decision_path") or r.get("detection") or "—"
        judgment = r.get("judgment_status") or "unknown"
        route = r.get("judgment_route") or "none"

        status = "[red]DUPLICATE[/red]" if dup else "[green]unique[/green]"
        c = score_color(score)

        title = r.get("title") or "—"
        match = r.get("top_match_title") or "—"

        console.print()
        console.print(
            Panel(
                f"[{c}]{'=' * 70}[/{c}]\n"
                f"[{c}]{score:.4f}[/{c}]  {status}  |  path: [dim]{detection}[/dim]\n"
                f"[white]judgment:[/white] {judgment}  "
                f"[white]route:[/white] {route}\n"
                f"[white]bi:[/white] {fmt_optional(r.get('bi_encoder_score'))}  "
                f"[white]llm:[/white] {r.get('llm_answer') or '—'}  "
                f"[white]model:[/white] {r.get('llm_model') or '—'}  "
                f"[white]threshold:[/white] {fmt_optional(threshold)}\n"
                f"[{c}]{'─' * 70}[/{c}]\n"
                f"[b white]Article:[/b white] {title}\n"
                f"[b dim]Matches:[/b dim] {match}",
                title=f"Entry {r.get('entry_id')}  [{r.get('ts', '')[:19]}]",
                box=box.SIMPLE_HEAVY,
                expand=False,
            )
        )


def score_dist(rows):
    table = Table(title="Score Distribution", box=box.SIMPLE)
    table.add_column("Bucket")
    table.add_column("Count", justify="right")

    buckets = [
        (">= 0.91", lambda score: score >= DEFAULT_BI_ENCODER_UPPER_THRESHOLD),
        ("0.82-0.91", lambda score: DEFAULT_BI_ENCODER_LOWER_THRESHOLD <= score < DEFAULT_BI_ENCODER_UPPER_THRESHOLD),
        ("0.70-0.82", lambda score: 0.70 <= score < DEFAULT_BI_ENCODER_LOWER_THRESHOLD),
        ("0.60-0.70", lambda score: 0.60 <= score < 0.70),
        ("0.00-0.60", lambda score: 0 < score < 0.60),
        ("0.00", lambda score: score == 0),
    ]

    for label, predicate in buckets:
        count = sum(1 for row in rows if predicate(row.get("score") or 0))
        table.add_row(label, str(count))

    console.print(table)


def fmt_optional(value):
    if value is None:
        return "—"
    return f"{value:.4f}"


def main():
    parser = argparse.ArgumentParser(description="Browse dedup_scores.log")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory containing dedup_scores_YYYY-MM-DD.log files (default: {DEFAULT_LOG_DIR})",
    )
    parser.add_argument(
        "--sort",
        choices=["score", "ts", "delta"],
        default="score",
        help="Sort by score, ts, or delta (default: score)",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse sort order",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Max rows to show in table (default: 50)",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Show detailed per-entry view instead of table",
    )
    parser.add_argument(
        "--duplicates",
        action="store_true",
        dest="duplicates_only",
        help="Show only duplicate entries",
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        dest="non_duplicates",
        help="Show only unique (non-duplicate) entries with scores",
    )
    parser.add_argument(
        "--near-miss",
        action="store_true",
        dest="near_miss",
        help="Show only near-miss entries (primarily LLM rejects or fail-open uniques)",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "fallback", "skipped"],
        help="Filter by extraction mode",
    )
    parser.add_argument(
        "--include-skipped",
        action="store_true",
        help="Include skipped rows when selecting the latest row per entry",
    )
    parser.add_argument(
        "--latest-state",
        action="store_true",
        help="Show the literal latest row per entry, even if it is a skipped row",
    )
    parser.add_argument(
        "--path",
        type=str,
        help="Filter by decision path (for example: llm_failure_unique)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        help="Minimum score filter",
    )
    parser.add_argument(
        "--max-score",
        type=float,
        help="Maximum score filter",
    )
    parser.add_argument(
        "--search",
        type=str,
        help="Search titles for substring (case-insensitive)",
    )
    parser.add_argument(
        "--dist",
        action="store_true",
        help="Show score distribution instead of table",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Show summary stats",
    )
    args = parser.parse_args()

    if not args.log_dir.is_dir():
        console.print(f"[red]Directory not found: {args.log_dir}[/red]")
        sys.exit(1)

    rows_by_entry = load_logs(args.log_dir)
    all_rows = select_latest_rows(
        rows_by_entry,
        include_skipped=args.include_skipped,
        latest_state=args.latest_state,
    )

    if not all_rows:
        console.print("[yellow]No log entries found.[/yellow]")
        sys.exit(0)

    if args.summary:
        summary_stats(all_rows, all_rows)
        return

    if args.dist:
        score_dist(all_rows)
        return

    filtered = filter_rows(all_rows, args)

    if args.sort == "score":
        filtered.sort(key=lambda r: r.get("score", 0), reverse=not args.reverse)
    elif args.sort == "ts":
        filtered.sort(key=lambda r: r.get("ts", ""), reverse=args.reverse)
    elif args.sort == "delta":
        filtered.sort(key=lambda r: (r.get("delta") is None, r.get("delta", 0)), reverse=True)

    summary_stats(filtered, all_rows)

    if args.detail:
        show_detail(filtered, args)
    else:
        show_table(filtered[: args.limit], args)
        if len(filtered) > args.limit:
            console.print(f"\n[dim](showing {args.limit} of {len(filtered)} entries)[/dim]")


if __name__ == "__main__":
    main()
