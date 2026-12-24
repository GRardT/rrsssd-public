"""
Structured score logger for per-article duplicate analysis.
Logs one JSON line per processed article to a daily rotating file for offline analysis.
"""

import json
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Optional, Set
from zoneinfo import ZoneInfo

from config import get_settings


class ScoreLogger:
    def __init__(self, log_path: Optional[str] = None, retention_days: int = 14):
        self.log_path = log_path
        self.retention_days = retention_days
        self._file_handle = None
        self._current_date: Optional[date] = None
        self._logger = logging.getLogger("deduper.scores")
        self._log_dir = None

        if log_path:
            self._log_dir = Path(log_path).parent
            try:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                self._open_current_file()
                self._cleanup_old_logs()
            except Exception as e:
                self._logger.warning(f"Could not open score log file {log_path}: {e}")

    def _filename_for_date(self, d: date) -> Path:
        return self._log_dir / f"dedup_scores_{d.isoformat()}.log"

    def _open_current_file(self) -> None:
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        today = datetime.now(tz).date()
        path = self._filename_for_date(today)

        if self._file_handle is not None:
            self._file_handle.close()

        self._file_handle = open(str(path), "a")
        self._current_date = today
        self._logger.info(f"Score logger writing to {path} (retention: {self.retention_days} days)")

    def _maybe_roll(self) -> None:
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        today = datetime.now(tz).date()
        if today != self._current_date:
            self._open_current_file()

    def _cleanup_old_logs(self) -> None:
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        cutoff = datetime.now(tz).date()
        pattern = re.compile(r"^dedup_scores_(\d{4}-\d{2}-\d{2})\.log$")
        removed: Set[str] = set()
        for path in self._log_dir.glob("dedup_scores_*.log"):
            match = pattern.match(path.name)
            if not match:
                continue
            file_date = date.fromisoformat(match.group(1))
            age = (cutoff - file_date).days
            if age > self.retention_days:
                try:
                    path.unlink()
                    removed.add(path.name)
                except OSError:
                    pass
        if removed:
            self._logger.info(f"Removed {len(removed)} old score log(s): {', '.join(sorted(removed))}")

    def log(
        self,
        entry_id: int,
        title: str,
        duplicate: bool,
        detection_method: Optional[str],
        decision_path: str,
        top_match_id: Optional[int],
        top_match_title: Optional[str],
        score: Optional[float],
        threshold: Optional[float],
        extraction_chars: int,
        mode: str,
        bi_encoder_score: Optional[float] = None,
        llm_judge_used: bool = False,
        llm_answer: Optional[str] = None,
        llm_parse_ok: Optional[bool] = None,
        llm_retry_used: bool = False,
        llm_latency_seconds: Optional[float] = None,
        llm_requested_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_attempt_count: Optional[int] = None,
        llm_api_calls: int = 0,
        llm_fallback_used: bool = False,
        llm_candidate_index: Optional[int] = None,
        llm_candidate_count: Optional[int] = None,
        llm_error_type: Optional[str] = None,
        llm_error: Optional[str] = None,
        judgment_status: str = "unknown",
        judgment_route: str = "none",
        local_fallback_queued: bool = False,
        local_fallback_reason: Optional[str] = None,
    ) -> None:
        self._maybe_roll()

        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        ts = datetime.now(tz).isoformat(timespec="milliseconds")
        score_value = round(score, 4) if score is not None else None
        threshold_value = round(threshold, 4) if threshold is not None else None
        delta_value = None
        if score_value is not None and threshold_value is not None:
            delta_value = round(score_value - threshold_value, 4)

        record = {
            "ts": ts,
            "entry_id": entry_id,
            "title": (title or "")[:200],
            "duplicate": duplicate,
            "detection": detection_method,
            "decision_path": decision_path,
            "top_match_id": top_match_id,
            "top_match_title": (top_match_title or "")[:200] if top_match_title else None,
            "score": score_value,
            "threshold": threshold_value,
            "delta": delta_value,
            "extraction_chars": extraction_chars,
            "mode": mode,
            "bi_encoder_score": round(bi_encoder_score, 4) if bi_encoder_score is not None else None,
            "llm_judge_used": llm_judge_used,
            "llm_answer": llm_answer,
            "llm_parse_ok": llm_parse_ok,
            "llm_retry_used": llm_retry_used,
            "llm_latency_seconds": round(llm_latency_seconds, 4) if llm_latency_seconds is not None else None,
            "llm_requested_model": llm_requested_model,
            "llm_model": llm_model,
            "llm_attempt_count": llm_attempt_count,
            "llm_api_calls": llm_api_calls,
            "llm_fallback_used": llm_fallback_used,
            "llm_candidate_index": llm_candidate_index,
            "llm_candidate_count": llm_candidate_count,
            "llm_error_type": llm_error_type,
            "llm_error": llm_error,
            "judgment_status": judgment_status,
            "judgment_route": judgment_route,
            "local_fallback_queued": local_fallback_queued,
            "local_fallback_reason": local_fallback_reason,
        }

        if self._file_handle:
            self._file_handle.write(json.dumps(record) + "\n")
            self._file_handle.flush()

    def close(self) -> None:
        if self._file_handle:
            self._file_handle.close()
            self._file_handle = None
            self._current_date = None


_score_logger: Optional[ScoreLogger] = None


def get_score_logger() -> Optional[ScoreLogger]:
    return _score_logger


def init_score_logger(log_path: Optional[str] = None, retention_days: int = 14) -> None:
    global _score_logger
    _score_logger = ScoreLogger(log_path, retention_days=retention_days)


def log_article(
    entry_id: int,
    title: str,
    duplicate: bool,
    detection_method: Optional[str],
    decision_path: str,
    top_match_id: Optional[int],
    top_match_title: Optional[str],
    score: Optional[float],
    threshold: Optional[float],
    extraction_chars: int,
    mode: str,
    bi_encoder_score: Optional[float] = None,
    llm_judge_used: bool = False,
    llm_answer: Optional[str] = None,
    llm_parse_ok: Optional[bool] = None,
    llm_retry_used: bool = False,
    llm_latency_seconds: Optional[float] = None,
    llm_requested_model: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_attempt_count: Optional[int] = None,
    llm_api_calls: int = 0,
    llm_fallback_used: bool = False,
    llm_candidate_index: Optional[int] = None,
    llm_candidate_count: Optional[int] = None,
    llm_error_type: Optional[str] = None,
    llm_error: Optional[str] = None,
    judgment_status: str = "unknown",
    judgment_route: str = "none",
    local_fallback_queued: bool = False,
    local_fallback_reason: Optional[str] = None,
) -> None:
    if _score_logger:
        _score_logger.log(
            entry_id=entry_id,
            title=title,
            duplicate=duplicate,
            detection_method=detection_method,
            decision_path=decision_path,
            top_match_id=top_match_id,
            top_match_title=top_match_title,
            score=score,
            threshold=threshold,
            extraction_chars=extraction_chars,
            mode=mode,
            bi_encoder_score=bi_encoder_score,
            llm_judge_used=llm_judge_used,
            llm_answer=llm_answer,
            llm_parse_ok=llm_parse_ok,
            llm_retry_used=llm_retry_used,
            llm_latency_seconds=llm_latency_seconds,
            llm_requested_model=llm_requested_model,
            llm_model=llm_model,
            llm_attempt_count=llm_attempt_count,
            llm_api_calls=llm_api_calls,
            llm_fallback_used=llm_fallback_used,
            llm_candidate_index=llm_candidate_index,
            llm_candidate_count=llm_candidate_count,
            llm_error_type=llm_error_type,
            llm_error=llm_error,
            judgment_status=judgment_status,
            judgment_route=judgment_route,
            local_fallback_queued=local_fallback_queued,
            local_fallback_reason=local_fallback_reason,
        )
