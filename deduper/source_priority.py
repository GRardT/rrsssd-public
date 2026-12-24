"""
Source-priority winner review for duplicate decisions.

This module does not detect duplicates. It records and returns what configured
source priority should do after the existing pipeline has already decided that
two entries are duplicates.
"""

import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Optional, Set
from zoneinfo import ZoneInfo

from config import get_settings


logger = logging.getLogger(__name__)

MODE_OFF = "off"
MODE_AUDIT = "audit"
MODE_ENFORCE = "enforce"
ACTION_WOULD_KEEP_EXISTING = "would_keep_existing"
ACTION_WOULD_REPLACE_EXISTING = "would_replace_existing"
ACTION_NO_PRIORITY_CHANGE = "no_priority_change"


@dataclass
class SourcePriorityConfig:
    enabled: bool
    ranks: Dict[int, int]
    disabled_reason: Optional[str] = None


class SourcePriorityLogger:
    def __init__(self, log_path: Optional[str] = None, retention_days: int = 14):
        self.log_path = log_path
        self.retention_days = retention_days
        self._file_handle = None
        self._current_date: Optional[date] = None
        self._log_dir = None

        if log_path:
            self._log_dir = Path(log_path).parent
            try:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                self._open_current_file()
                self._cleanup_old_logs()
            except Exception as exc:
                logger.warning(f"Could not open source priority log file {log_path}: {exc}")

    def _filename_for_date(self, d: date) -> Path:
        return self._log_dir / f"source_priority_{d.isoformat()}.log"

    def _today(self) -> date:
        settings = get_settings()
        return datetime.now(ZoneInfo(settings.timezone)).date()

    def _open_current_file(self) -> None:
        path = self._filename_for_date(self._today())
        if self._file_handle is not None:
            self._file_handle.close()

        self._file_handle = open(str(path), "a")
        self._current_date = self._today()
        logger.info(f"Source priority logger writing to {path} (retention: {self.retention_days} days)")

    def _maybe_roll(self) -> None:
        if self._file_handle is not None and self._today() != self._current_date:
            self._open_current_file()

    def _cleanup_old_logs(self) -> None:
        cutoff = self._today()
        pattern = re.compile(r"^source_priority_(\d{4}-\d{2}-\d{2})\.log$")
        removed: Set[str] = set()
        for path in self._log_dir.glob("source_priority_*.log"):
            match = pattern.match(path.name)
            if not match:
                continue
            file_date = date.fromisoformat(match.group(1))
            if (cutoff - file_date).days > self.retention_days:
                try:
                    path.unlink()
                    removed.add(path.name)
                except OSError:
                    pass
        if removed:
            logger.info(f"Removed {len(removed)} old source priority log(s): {', '.join(sorted(removed))}")

    def log(self, record: Dict[str, object]) -> None:
        self._maybe_roll()
        if self._file_handle:
            self._file_handle.write(json.dumps(record) + "\n")
            self._file_handle.flush()

    def close(self) -> None:
        if self._file_handle:
            self._file_handle.close()
            self._file_handle = None
            self._current_date = None


_source_priority_logger: Optional[SourcePriorityLogger] = None
_source_priority_config: Optional[SourcePriorityConfig] = None
_source_priority_warning_emitted = False


def init_source_priority_logger(log_path: Optional[str] = None, retention_days: int = 14) -> None:
    global _source_priority_logger
    if get_settings().source_priority_mode == MODE_OFF or not log_path:
        _source_priority_logger = None
        return
    _source_priority_logger = SourcePriorityLogger(log_path, retention_days=retention_days)


def get_source_priority_logger() -> Optional[SourcePriorityLogger]:
    return _source_priority_logger


def reset_source_priority_cache() -> None:
    global _source_priority_config, _source_priority_warning_emitted
    _source_priority_config = None
    _source_priority_warning_emitted = False


def parse_source_priority_feed_ids(value: str) -> SourcePriorityConfig:
    value = (value or "").strip()
    if not value:
        return SourcePriorityConfig(enabled=False, ranks={}, disabled_reason="empty_feed_list")

    ranks: Dict[int, int] = {}
    for index, raw_part in enumerate(value.split(",")):
        part = raw_part.strip()
        if not part:
            return SourcePriorityConfig(enabled=False, ranks={}, disabled_reason="empty_feed_id")
        try:
            feed_id = int(part)
        except ValueError:
            return SourcePriorityConfig(enabled=False, ranks={}, disabled_reason=f"invalid_feed_id:{part}")
        if feed_id <= 0:
            return SourcePriorityConfig(enabled=False, ranks={}, disabled_reason=f"invalid_feed_id:{part}")
        if feed_id in ranks:
            return SourcePriorityConfig(enabled=False, ranks={}, disabled_reason=f"duplicate_feed_id:{feed_id}")
        ranks[feed_id] = index

    return SourcePriorityConfig(enabled=True, ranks=ranks)


def get_source_priority_config() -> SourcePriorityConfig:
    global _source_priority_config, _source_priority_warning_emitted
    if _source_priority_config is None:
        settings = get_settings()
        _source_priority_config = parse_source_priority_feed_ids(settings.source_priority_feed_ids)
        if not _source_priority_config.enabled and settings.source_priority_mode != MODE_OFF:
            if not _source_priority_warning_emitted:
                logger.warning(
                    "Source priority disabled: "
                    f"{_source_priority_config.disabled_reason or 'invalid_configuration'}"
                )
                _source_priority_warning_emitted = True
    return _source_priority_config


def _rank(feed_id: int, ranks: Dict[int, int]) -> int:
    return ranks.get(feed_id, len(ranks))


def _action_for(current_feed_id: int, matched_feed_id: int, ranks: Dict[int, int]) -> str:
    current_rank = _rank(current_feed_id, ranks)
    matched_rank = _rank(matched_feed_id, ranks)
    if current_rank < matched_rank:
        return ACTION_WOULD_REPLACE_EXISTING
    if current_rank > matched_rank:
        return ACTION_WOULD_KEEP_EXISTING
    return ACTION_NO_PRIORITY_CHANGE


def audit_source_priority(
    entry_id: int,
    entry_title: str,
    entry_feed_id: int,
    matched_entry_id: Optional[int],
    matched_title: Optional[str],
    matched_feed_id: Optional[int],
    detection_method: Optional[str],
    decision_path: str,
    score: Optional[float],
) -> Optional[Dict[str, object]]:
    settings = get_settings()
    if settings.source_priority_mode == MODE_OFF:
        return None

    config = get_source_priority_config()
    if not config.enabled or matched_entry_id is None or matched_feed_id is None:
        return None
    if entry_feed_id not in config.ranks or matched_feed_id not in config.ranks:
        return None

    now = datetime.now(ZoneInfo(settings.timezone)).isoformat(timespec="milliseconds")
    current_rank = _rank(entry_feed_id, config.ranks)
    matched_rank = _rank(matched_feed_id, config.ranks)
    record: Dict[str, object] = {
        "ts": now,
        "mode": settings.source_priority_mode,
        "action": _action_for(entry_feed_id, matched_feed_id, config.ranks),
        "entry_id": entry_id,
        "entry_title": (entry_title or "")[:200],
        "entry_feed_id": entry_feed_id,
        "entry_priority_rank": current_rank,
        "entry_priority_listed": entry_feed_id in config.ranks,
        "matched_entry_id": matched_entry_id,
        "matched_title": (matched_title or "")[:200] if matched_title else None,
        "matched_feed_id": matched_feed_id,
        "matched_priority_rank": matched_rank,
        "matched_priority_listed": matched_feed_id in config.ranks,
        "detection": detection_method,
        "decision_path": decision_path,
        "score": round(score, 4) if score is not None else None,
    }

    if _source_priority_logger:
        _source_priority_logger.log(record)
    return record
