"""
Deferred local llama-server fallback queue, runtime gates, and audit logging.
"""

import json
import logging
import os
import re
import socket
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from config import get_settings
import database
from database import delete_embedding, get_db_context, mark_entry_processed
from llm_judge import JudgeResponse, build_messages, extract_message_text, parse_llm_answer
from miniflux_client import Entry, get_miniflux_client


logger = logging.getLogger(__name__)

PROCESS_SAMPLE_TOP_N = 5
ARTICLE_PREVIEW_CHARS = 400


@dataclass
class JellyfinStatus:
    ok: bool
    active_sessions: int
    error: Optional[str] = None


class DailyJsonLogger:
    def __init__(
        self,
        log_path: Optional[str],
        filename_prefix: str,
        logger_name: str,
        retention_days: Optional[int] = None,
    ):
        self.log_path = log_path
        self.filename_prefix = filename_prefix
        self.retention_days = retention_days
        self._file_handle = None
        self._current_date: Optional[date] = None
        self._logger = logging.getLogger(logger_name)
        self._log_dir: Optional[Path] = None

        if log_path:
            self._log_dir = Path(log_path).parent
            try:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                self._open_current_file()
                if self.retention_days is not None:
                    self._cleanup_old_logs()
            except Exception as exc:
                self._logger.warning(f"Could not open log file {log_path}: {exc}")

    def _filename_for_date(self, current_date: date) -> Path:
        return self._log_dir / f"{self.filename_prefix}_{current_date.isoformat()}.log"

    def _open_current_file(self) -> None:
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        today = datetime.now(tz).date()
        path = self._filename_for_date(today)

        if self._file_handle is not None:
            self._file_handle.close()

        self._file_handle = open(str(path), "a")
        self._current_date = today
        if self.retention_days is None:
            self._logger.info(f"{self.filename_prefix} logger writing to {path}")
        else:
            self._logger.info(
                f"{self.filename_prefix} logger writing to {path} (retention: {self.retention_days} days)"
            )

    def _maybe_roll(self) -> None:
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        today = datetime.now(tz).date()
        if today != self._current_date:
            self._open_current_file()
            if self.retention_days is not None:
                self._cleanup_old_logs()

    def _cleanup_old_logs(self) -> None:
        if not self._log_dir or self.retention_days is None:
            return
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        cutoff = datetime.now(tz).date()
        pattern = re.compile(rf"^{re.escape(self.filename_prefix)}_(\d{{4}}-\d{{2}}-\d{{2}})\.log$")
        removed: Set[str] = set()
        for path in self._log_dir.glob(f"{self.filename_prefix}_*.log"):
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
            self._logger.info(
                f"Removed {len(removed)} old {self.filename_prefix} log(s): {', '.join(sorted(removed))}"
            )

    def log(self, record: Dict[str, Any]) -> None:
        self._maybe_roll()
        if self._file_handle:
            self._file_handle.write(json.dumps(record) + "\n")
            self._file_handle.flush()


_local_fallback_logger: Optional[DailyJsonLogger] = None
_local_parse_failure_logger: Optional[DailyJsonLogger] = None
_local_fallback_metrics_logger: Optional[DailyJsonLogger] = None
_local_fallback_attribution_logger: Optional[DailyJsonLogger] = None


def init_local_fallback_logger(log_path: Optional[str]) -> None:
    global _local_fallback_logger
    _local_fallback_logger = DailyJsonLogger(
        log_path=log_path,
        filename_prefix="local_fallback",
        logger_name="deduper.local_fallback",
    )


def init_local_parse_failure_logger(log_path: Optional[str], retention_days: int) -> None:
    global _local_parse_failure_logger
    _local_parse_failure_logger = DailyJsonLogger(
        log_path=log_path,
        filename_prefix="local_parse_failures",
        logger_name="deduper.local_parse_failures",
        retention_days=retention_days,
    )


def init_local_fallback_metrics_logger(log_path: Optional[str], retention_days: int) -> None:
    global _local_fallback_metrics_logger
    _local_fallback_metrics_logger = DailyJsonLogger(
        log_path=log_path,
        filename_prefix="local_fallback_metrics",
        logger_name="deduper.local_fallback_metrics",
        retention_days=retention_days,
    )


def init_local_fallback_attribution_logger(log_path: Optional[str], retention_days: int) -> None:
    global _local_fallback_attribution_logger
    _local_fallback_attribution_logger = DailyJsonLogger(
        log_path=log_path,
        filename_prefix="local_fallback_attribution",
        logger_name="deduper.local_fallback_attribution",
        retention_days=retention_days,
    )


def _log_local_event(record: Dict[str, Any]) -> None:
    settings = get_settings()
    record = dict(record)
    record["ts"] = datetime.now(ZoneInfo(settings.timezone)).isoformat(timespec="milliseconds")
    if _local_fallback_logger:
        _local_fallback_logger.log(record)


def _log_local_metrics(record: Dict[str, Any]) -> None:
    settings = get_settings()
    record = dict(record)
    record["ts"] = datetime.now(ZoneInfo(settings.timezone)).isoformat(timespec="milliseconds")
    if _local_fallback_metrics_logger:
        _local_fallback_metrics_logger.log(record)


def _log_local_parse_failure(record: Dict[str, Any]) -> None:
    settings = get_settings()
    record = dict(record)
    record["ts"] = datetime.now(ZoneInfo(settings.timezone)).isoformat(timespec="milliseconds")
    if _local_parse_failure_logger:
        _local_parse_failure_logger.log(record)


def _log_local_attribution(record: Dict[str, Any]) -> None:
    settings = get_settings()
    record = dict(record)
    record["ts"] = datetime.now(ZoneInfo(settings.timezone)).isoformat(timespec="milliseconds")
    if _local_fallback_attribution_logger:
        _local_fallback_attribution_logger.log(record)


_local_runtime: Dict[str, Any] = {
    "enabled": False,
    "queue_path": None,
    "log_path": None,
    "queue_pending": 0,
    "queue_pending_apply": 0,
    "queue_pending_terminal": 0,
    "queue_total_items": 0,
    "enqueued_total": 0,
    "enqueue_skipped_existing": 0,
    "expired_total": 0,
    "read_drops_total": 0,
    "missing_drops_total": 0,
    "local_attempts_total": 0,
    "local_duplicate_total": 0,
    "local_unique_total": 0,
    "local_error_total": 0,
    "action_retry_total": 0,
    "jellyfin_blocks_total": 0,
    "thermal_blocks_total": 0,
    "load_blocks_total": 0,
    "cooldown_blocks_total": 0,
    "budget_blocks_total": 0,
    "service_unavailable_blocks_total": 0,
    "last_enqueued_at": None,
    "last_processed_at": None,
    "last_attempt_at": None,
    "last_duplicate_at": None,
    "last_error": None,
    "last_block_reason": None,
    "cooldown_until": None,
    "daily_attempts_used": 0,
    "daily_attempts_limit": 0,
    "current_load_1m": None,
    "current_temp_c": None,
    "jellyfin_active_sessions": None,
    "worker_running": False,
    "telemetry_log_path": None,
    "telemetry_interval_minutes": 0,
    "telemetry_retention_days": 0,
    "telemetry_last_sample_at": None,
    "telemetry_write_error_count": 0,
    "telemetry_last_error": None,
    "parse_failures_log_path": None,
    "parse_failures_retention_days": 0,
    "parse_failures_last_write_at": None,
    "parse_failures_write_error_count": 0,
    "parse_failures_last_error": None,
    "attribution_log_path": None,
    "attribution_retention_days": 0,
    "attribution_last_sample_at": None,
    "attribution_write_error_count": 0,
    "attribution_last_error": None,
}


def get_local_fallback_runtime_status() -> Dict[str, Any]:
    return dict(_local_runtime)


RETRYABLE_ENQUEUE_ERROR_TYPES = {"http_429", "timeout", "transport", "http_5xx", "openrouter_disabled"}


class LocalJudge:
    def __init__(self):
        self.settings = get_settings()
        self._parsed_url = urlparse(self.settings.local_judge_url)

    def is_reachable(self) -> bool:
        host = self._parsed_url.hostname
        port = self._parsed_url.port or (443 if self._parsed_url.scheme == "https" else 80)
        if not host:
            return False
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            return False

    def judge_pair(
        self,
        entry_id: int,
        candidate_entry_id: int,
        entry_title: Optional[str],
        candidate_title: Optional[str],
        bi_score: float,
        article_a: str,
        article_b: str,
    ) -> JudgeResponse:
        messages = build_messages(article_a, article_b)
        payload = {
            "messages": messages,
            "stream": False,
        }
        request = urllib.request.Request(
            self.settings.local_judge_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = datetime.now(timezone.utc)
        try:
            with urllib.request.urlopen(request, timeout=self.settings.local_judge_timeout_seconds) as response:
                body = response.read().decode("utf-8")
                payload_resp = json.loads(body) if body else {}
                choice = (payload_resp.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = extract_message_text(message)
                parsed = parse_llm_answer(content)
                error_type = None if parsed in {"yes", "no"} else "parse_failure"
                result = JudgeResponse(
                    answer=parsed,
                    parse_ok=parsed in {"yes", "no"},
                    latency_seconds=(datetime.now(timezone.utc) - started).total_seconds(),
                    requested_model="local_llama",
                    model=payload_resp.get("model"),
                    finish_reason=choice.get("finish_reason"),
                    raw_output=content,
                    http_status=response.status,
                    error=None if parsed in {"yes", "no"} else "parse_failure",
                    error_type=error_type,
                    retry_used=False,
                    attempt_count=1,
                    retry_count=0,
                    api_calls=1,
                    route="local_queue",
                )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8")
            result = JudgeResponse(
                answer=None,
                parse_ok=False,
                latency_seconds=(datetime.now(timezone.utc) - started).total_seconds(),
                requested_model="local_llama",
                http_status=exc.code,
                error=body or f"local_http_{exc.code}",
                error_type="http_5xx" if exc.code >= 500 else "http_4xx_nonretryable",
                retry_used=False,
                attempt_count=1,
                retry_count=0,
                api_calls=1,
                route="local_queue",
                raw_output=body,
            )
        except socket.timeout as exc:
            result = JudgeResponse(
                answer=None,
                parse_ok=False,
                latency_seconds=(datetime.now(timezone.utc) - started).total_seconds(),
                requested_model="local_llama",
                error=str(exc),
                error_type="timeout",
                retry_used=False,
                attempt_count=1,
                retry_count=0,
                api_calls=1,
                route="local_queue",
                raw_output=str(exc),
            )
        except Exception as exc:
            result = JudgeResponse(
                answer=None,
                parse_ok=False,
                latency_seconds=(datetime.now(timezone.utc) - started).total_seconds(),
                requested_model="local_llama",
                error=str(exc),
                error_type="transport",
                retry_used=False,
                attempt_count=1,
                retry_count=0,
                api_calls=1,
                route="local_queue",
                raw_output=str(exc),
            )

        _log_local_event(
            {
                "action": "local_judge_attempt",
                "entry_id": entry_id,
                "candidate_entry_id": candidate_entry_id,
                "bi_score": round(bi_score, 4),
                "parse_ok": result.parse_ok,
                "answer": result.answer,
                "error_type": result.error_type,
                "error": result.error,
                "latency_seconds": round(result.latency_seconds, 4),
                "finish_reason": result.finish_reason,
                "llm_model": result.model,
            }
        )
        if not result.parse_ok:
            self._log_parse_failure(
                entry_id=entry_id,
                candidate_entry_id=candidate_entry_id,
                entry_title=entry_title,
                candidate_title=candidate_title,
                bi_score=bi_score,
                article_a=article_a,
                article_b=article_b,
                messages=messages,
                result=result,
            )
        return result

    def _log_parse_failure(
        self,
        entry_id: int,
        candidate_entry_id: int,
        entry_title: Optional[str],
        candidate_title: Optional[str],
        bi_score: float,
        article_a: str,
        article_b: str,
        messages: List[Dict[str, str]],
        result: JudgeResponse,
    ) -> None:
        system_prompt = ""
        message_roles: List[str] = []
        if messages:
            message_roles = [message.get("role", "") for message in messages]
            system_prompt = messages[0].get("content", "") if messages[0].get("role") == "system" else ""

        record = {
            "pair_key": f"{entry_id}:{candidate_entry_id}",
            "entry_id": entry_id,
            "candidate_entry_id": candidate_entry_id,
            "entry_title": entry_title,
            "candidate_title": candidate_title,
            "bi_score": round(bi_score, 4),
            "error_type": result.error_type,
            "error": result.error,
            "finish_reason": result.finish_reason,
            "http_status": result.http_status,
            "requested_model": result.requested_model,
            "llm_model": result.model,
            "latency_seconds": round(result.latency_seconds, 4),
            "prompt_builder": "build_messages_v1",
            "message_count": len(messages),
            "message_roles": message_roles,
            "system_prompt": system_prompt,
            "article_a_chars": len(article_a),
            "article_b_chars": len(article_b),
            "article_a_preview": article_a[:ARTICLE_PREVIEW_CHARS],
            "article_b_preview": article_b[:ARTICLE_PREVIEW_CHARS],
            "raw_output": result.raw_output,
        }
        try:
            _log_local_parse_failure(record)
            _local_runtime["parse_failures_last_write_at"] = datetime.now(
                ZoneInfo(self.settings.timezone)
            ).isoformat(timespec="seconds")
            _local_runtime["parse_failures_last_error"] = None
        except Exception as exc:
            _local_runtime["parse_failures_write_error_count"] += 1
            _local_runtime["parse_failures_last_error"] = str(exc)
            logger.error(f"Local parse failure audit write failed: {exc}")


class LocalFallbackManager:
    def __init__(self):
        self.settings = get_settings()
        self._tz = ZoneInfo(self.settings.timezone)
        self._state_lock = threading.Lock()
        self._worker_lock = threading.Lock()
        self._queue_path = Path(self.settings.local_judge_queue_path)
        self._queue_path.parent.mkdir(parents=True, exist_ok=True)
        self._judge = LocalJudge()
        self._host_proc_path = Path(self.settings.local_judge_host_proc_path)
        self._docker_containers_path = Path(self.settings.local_judge_docker_containers_path)
        self._cpu_count = os.cpu_count() or 1
        self._prev_total_cpu_jiffies: Optional[int] = None
        self._prev_proc_cpu_jiffies: Dict[int, int] = {}
        self._container_name_cache: Dict[str, str] = {}
        _local_runtime["enabled"] = self.settings.local_judge_enabled
        _local_runtime["queue_path"] = str(self._queue_path)
        _local_runtime["log_path"] = self.settings.local_judge_log_path
        _local_runtime["daily_attempts_limit"] = self.settings.local_judge_daily_cap
        _local_runtime["parse_failures_log_path"] = self.settings.local_judge_parse_failures_log_path
        _local_runtime["parse_failures_retention_days"] = self.settings.local_judge_parse_failures_retention_days
        _local_runtime["telemetry_log_path"] = self.settings.local_judge_metrics_log_path
        _local_runtime["telemetry_interval_minutes"] = self.settings.local_judge_metrics_interval_minutes
        _local_runtime["telemetry_retention_days"] = self.settings.local_judge_metrics_retention_days
        _local_runtime["attribution_log_path"] = self.settings.local_judge_attribution_log_path
        _local_runtime["attribution_retention_days"] = self.settings.local_judge_attribution_retention_days
        self._hydrate_runtime()

    def _hydrate_runtime(self) -> None:
        now = datetime.now(self._tz)
        with self._state_lock:
            state = self._load_state()
            self._prune_state(state, now)
            self._save_state(state)
            self._refresh_runtime(state, now)

    @staticmethod
    def should_enqueue_for_error(error_type: Optional[str]) -> bool:
        return (error_type or "").strip() in RETRYABLE_ENQUEUE_ERROR_TYPES

    def get_queue_snapshot(self) -> Dict[str, Any]:
        now = datetime.now(self._tz)
        with self._state_lock:
            state = self._load_state()
            self._prune_state(state, now)
            self._save_state(state)
            self._refresh_runtime(state, now)
            items = [
                {
                    "pair_key": item["pair_key"],
                    "entry_id": item["entry_id"],
                    "candidate_entry_id": item["candidate_entry_id"],
                    "entry_title": item.get("entry_title"),
                    "candidate_title": item.get("candidate_title"),
                    "bi_score": item.get("bi_score"),
                    "queued_at": item.get("queued_at"),
                    "expires_at": item.get("expires_at"),
                    "status": item.get("status"),
                    "enqueue_error_type": item.get("enqueue_error_type"),
                    "enqueue_error": item.get("enqueue_error"),
                    "local_attempted_at": item.get("local_attempted_at"),
                    "resolved_at": item.get("resolved_at"),
                    "last_action_error": item.get("last_action_error"),
                    "terminal_status": item.get("terminal_status"),
                    "terminal_decision_path": item.get("terminal_decision_path"),
                    "terminal_reason": item.get("terminal_reason"),
                }
                for item in state["items"]
            ]
        return {
            "queue_path": str(self._queue_path),
            "cooldown_until": _local_runtime.get("cooldown_until"),
            "daily_attempts_used": _local_runtime.get("daily_attempts_used"),
            "daily_attempts_limit": _local_runtime.get("daily_attempts_limit"),
            "items": items,
        }

    def enqueue(
        self,
        entry: Entry,
        candidate_entry_id: int,
        candidate_title: Optional[str],
        bi_score: float,
        article_a: str,
        article_b: str,
        error_type: Optional[str],
        error: Optional[str],
    ) -> bool:
        if not self.settings.local_judge_enabled:
            return False
        if not self.should_enqueue_for_error(error_type):
            _log_local_event(
                {
                    "action": "queue_skipped_nonretryable",
                    "entry_id": entry.id,
                    "candidate_entry_id": candidate_entry_id,
                    "bi_score": round(bi_score, 4),
                    "error_type": error_type,
                    "error": error,
                }
            )
            return False

        now = datetime.now(self._tz)
        pair_key = self._pair_key(entry.id, candidate_entry_id)
        with self._state_lock:
            state = self._load_state()
            self._prune_state(state, now)
            for item in state["items"]:
                if item["pair_key"] == pair_key:
                    _local_runtime["enqueue_skipped_existing"] += 1
                    _log_local_event(
                        {
                            "action": "queue_skipped_existing",
                            "pair_key": pair_key,
                            "entry_id": entry.id,
                            "candidate_entry_id": candidate_entry_id,
                        }
                    )
                    self._save_state(state)
                    self._refresh_runtime(state, now)
                    return True  # Already queued is an idempotent deferred success.

            item = {
                "pair_key": pair_key,
                "entry_id": entry.id,
                "candidate_entry_id": candidate_entry_id,
                "entry_title": entry.title,
                "candidate_title": candidate_title,
                "bi_score": round(bi_score, 4),
                "article_a": article_a,
                "article_b": article_b,
                "queued_at": now.isoformat(timespec="seconds"),
                "expires_at": (now + timedelta(hours=self.settings.local_judge_queue_ttl_hours)).isoformat(
                    timespec="seconds"
                ),
                "published_at": entry.published_at,
                "status": "pending",
                "enqueue_error_type": error_type,
                "enqueue_error": error,
                "local_answer": None,
                "local_error": None,
                "local_attempted_at": None,
                "resolved_at": None,
                "last_action_error": None,
            }
            state["items"].append(item)
            self._save_state(state)
            _local_runtime["enqueued_total"] += 1
            _local_runtime["last_enqueued_at"] = now.isoformat(timespec="seconds")
            self._refresh_runtime(state, now)

        _log_local_event(
            {
                "action": "queue_enqueued",
                "pair_key": pair_key,
                "entry_id": entry.id,
                "candidate_entry_id": candidate_entry_id,
                "bi_score": round(bi_score, 4),
                "error_type": error_type,
                "error": error,
            }
        )
        return True

    def process_queue(self) -> Dict[str, Any]:
        if not self.settings.local_judge_enabled:
            return {"status": "disabled"}
        if not self._worker_lock.acquire(blocking=False):
            _local_runtime["last_block_reason"] = "worker_busy"
            _log_local_event({"action": "worker_blocked", "reason": "worker_busy"})
            return {"status": "busy"}

        _local_runtime["worker_running"] = True
        now = datetime.now(self._tz)
        try:
            with self._state_lock:
                state = self._load_state()
                self._prune_state(state, now)
                self._save_state(state)
                self._refresh_runtime(state, now)

            pending_terminal = self._first_item({"pending_terminal"})
            if pending_terminal is not None:
                return self._apply_pending_terminal(pending_terminal)

            pending_apply = self._first_item({"pending_apply"})
            if pending_apply is not None:
                return self._apply_pending_duplicate(pending_apply)

            pending_pair_key = self._first_item({"pending"})
            if pending_pair_key is None:
                with self._state_lock:
                    waiting = any(item["status"] in {"pending", "pending_apply"}
                                  for item in self._load_state()["items"])
                if waiting:
                    _local_runtime["last_block_reason"] = "waiting_for_processing"
                    return {"status": "waiting_for_processing"}
                _local_runtime["last_processed_at"] = now.isoformat(timespec="seconds")
                _local_runtime["last_block_reason"] = "queue_empty"
                _log_local_event({"action": "worker_empty"})
                return {"status": "empty"}

            block = self._check_blockers(now)
            if block:
                _log_local_event(
                    {
                        "action": "worker_blocked",
                        "reason": block,
                        "jellyfin_active_sessions": _local_runtime.get("jellyfin_active_sessions"),
                        "current_load_1m": _local_runtime.get("current_load_1m"),
                        "current_temp_c": _local_runtime.get("current_temp_c"),
                        "cooldown_until": _local_runtime.get("cooldown_until"),
                    }
                )
                return {"status": "blocked", "reason": block}

            with self._state_lock:
                state = self._load_state()
                pending = self._find_item(state, pending_pair_key)
                if pending is None:
                    self._refresh_runtime(state, now)
                    _log_local_event(
                        {"action": "worker_missing_before_attempt", "pair_key": pending_pair_key}
                    )
                    return {"status": "missing_before_attempt"}

            with get_db_context() as db:
                if not self._processing_ready(db, pending):
                    return {"status": "waiting_for_processing"}

            entry = get_miniflux_client().get_entry(pending["entry_id"])
            if entry is None:
                return self._resolve_drop(pending["pair_key"], "dropped_missing", "entry_missing")
            if not entry.is_unread:
                return self._resolve_drop(pending["pair_key"], "dropped_read", "entry_not_unread")
            if self._entry_is_too_old(entry):
                return self._resolve_drop(pending["pair_key"], "dropped_expired", "entry_published_too_old")

            _log_local_event(
                {
                    "action": "worker_attempting",
                    "pair_key": pending["pair_key"],
                    "entry_id": pending["entry_id"],
                    "candidate_entry_id": pending["candidate_entry_id"],
                    "bi_score": pending["bi_score"],
                }
            )

            response = self._judge.judge_pair(
                entry_id=pending["entry_id"],
                candidate_entry_id=pending["candidate_entry_id"],
                entry_title=pending.get("entry_title"),
                candidate_title=pending.get("candidate_title"),
                bi_score=pending["bi_score"],
                article_a=pending["article_a"],
                article_b=pending["article_b"],
            )
            with self._state_lock:
                state = self._load_state()
                item = self._find_item(state, pending["pair_key"])
                if item is None:
                    self._refresh_runtime(state, now)
                    _log_local_event(
                        {"action": "worker_missing_after_attempt", "pair_key": pending["pair_key"]}
                    )
                    return {"status": "missing_after_attempt"}

                self._register_attempt(state, now)
                item["local_attempted_at"] = now.isoformat(timespec="seconds")
                item["local_error"] = response.error
                item["local_answer"] = response.answer
                if response.parse_ok and response.answer == "yes":
                    item["status"] = "pending_apply"
                    self._save_state(state)
                    self._refresh_runtime(state, now)
                elif response.parse_ok and response.answer == "no":
                    item.update(status="pending_terminal", terminal_status="resolved_unique",
                                terminal_reason=None, terminal_decision_path="local_fallback_reject")
                    self._save_state(state)
                    self._refresh_runtime(state, now)
                else:
                    item.update(status="pending_terminal", terminal_status="resolved_error",
                                terminal_reason=response.error or response.error_type,
                                terminal_decision_path="local_fallback_error")
                    state["daily_usage"][self._day_key(now)]["resolved_error"] += 1
                    _local_runtime["local_error_total"] += 1
                    _local_runtime["last_error"] = response.error or response.error_type
                    self._save_state(state)
                    self._refresh_runtime(state, now)

            if not response.parse_ok or response.answer != "yes":
                return self._apply_pending_terminal(pending["pair_key"])
            return self._apply_pending_duplicate(pending["pair_key"])
        finally:
            _local_runtime["worker_running"] = False
            self._worker_lock.release()

    def sample_telemetry(self) -> Dict[str, Any]:
        now = datetime.now(self._tz)
        try:
            with self._state_lock:
                state = self._load_state()
                self._prune_state(state, now)
                self._save_state(state)
                self._refresh_runtime(state, now)

            jellyfin_status = self._get_jellyfin_status()
            load_1m = self._get_load_average()
            temp_c = self._get_max_temp_c()
            _local_runtime["jellyfin_active_sessions"] = jellyfin_status.active_sessions
            _local_runtime["current_load_1m"] = load_1m
            _local_runtime["current_temp_c"] = temp_c

            metric_errors: List[str] = []
            if not jellyfin_status.ok:
                metric_errors.append(f"jellyfin_api_error:{jellyfin_status.error}")
            if load_1m is None:
                metric_errors.append("missing_load_metric")
            if temp_c is None:
                metric_errors.append("missing_temp_metric")

            sample_kind = self._telemetry_sample_kind(now)
            record = {
                "sample_kind": sample_kind,
                "load_1m": load_1m,
                "temp_c": temp_c,
                "jellyfin_active_sessions": jellyfin_status.active_sessions if jellyfin_status.ok else None,
                "queue_pending": _local_runtime.get("queue_pending"),
                "queue_pending_apply": _local_runtime.get("queue_pending_apply"),
                "daily_attempts_used": _local_runtime.get("daily_attempts_used"),
                "daily_attempts_limit": _local_runtime.get("daily_attempts_limit"),
                "worker_running": _local_runtime.get("worker_running"),
                "last_block_reason": _local_runtime.get("last_block_reason"),
                "last_attempt_at": _local_runtime.get("last_attempt_at"),
                "last_duplicate_at": _local_runtime.get("last_duplicate_at"),
                "metric_error": "; ".join(metric_errors) if metric_errors else None,
            }
            _log_local_metrics(record)
            _local_runtime["telemetry_last_sample_at"] = now.isoformat(timespec="seconds")
            _local_runtime["telemetry_last_error"] = None
        except Exception as exc:
            _local_runtime["telemetry_write_error_count"] += 1
            _local_runtime["telemetry_last_error"] = str(exc)
            logger.error(f"Local fallback telemetry sample failed: {exc}")
            return {"status": "error", "error": str(exc)}

        try:
            attribution = self._capture_attribution_snapshot(record)
            _log_local_attribution(attribution)
            _local_runtime["attribution_last_sample_at"] = now.isoformat(timespec="seconds")
            _local_runtime["attribution_last_error"] = attribution.get("attribution_error")
            _local_runtime["telemetry_last_sample_at"] = now.isoformat(timespec="seconds")
            return {
                "status": "sampled",
                "sample_kind": sample_kind,
                "metric_error": record["metric_error"],
                "attribution_error": attribution.get("attribution_error"),
            }
        except Exception as exc:
            _local_runtime["attribution_write_error_count"] += 1
            _local_runtime["attribution_last_error"] = str(exc)
            logger.error(f"Local fallback attribution sample failed: {exc}")
            return {"status": "partial_error", "error": str(exc), "sample_kind": sample_kind}

    @staticmethod
    def _processing_ready(db, item: Dict[str, Any], allow_duplicate: bool = False) -> bool:
        """Only committed deferred work is runnable, including pre-ledger queue files.

        Legacy items without a deferred ledger are deliberately held, not inferred
        from an embedding alone. Pending inference can expire; confirmed actions
        remain visible for reconciliation. A terminal duplicate allows apply replay.
        """
        row = db.get(database.ProcessedEntry, item["entry_id"])
        if row is None:
            return False
        if allow_duplicate and row.outcome == "duplicate":
            return True
        if (allow_duplicate and row.outcome == "unique"
                and getattr(row, "decision_path", None) == "source_priority_replace"
                and row.matched_entry_id == item["candidate_entry_id"]):
            return True  # Replay of a committed priority swap, not fresh inference.
        return row.outcome == "deferred" and database.embedding_exists(db, item["entry_id"])

    def _apply_pending_duplicate(self, pair_key: str) -> Dict[str, Any]:
        now = datetime.now(self._tz)
        with self._state_lock:
            state = self._load_state()
            item = self._find_item(state, pair_key)
            if item is None:
                self._refresh_runtime(state, now)
                return {"status": "missing"}

        entry_id = item["entry_id"]
        resolved_status = "resolved_duplicate"
        try:
            with get_db_context() as db:
                database.lock_entry_processing(db, entry_id)
                if not self._processing_ready(db, item, allow_duplicate=True):
                    return {"status": "waiting_for_processing"}
                client = get_miniflux_client()
                row = db.get(database.ProcessedEntry, entry_id)
                if row.outcome == "unique":
                    resolved_status = "resolved_unique"
                elif row.outcome == "duplicate":
                    # Crash after DB commit but before queue acknowledgement: do
                    # not rerun priority arbitration or overwrite winning provenance.
                    client.mark_as_read(entry_id)
                    try:
                        client.add_label(entry_id, "duplicate")
                    except Exception as exc:
                        logger.warning(f"Failed to add duplicate label for entry {entry_id}: {exc}")
                    delete_embedding(db, entry_id)
                else:
                    # Lazy import avoids the deduplicator -> local_fallback cycle
                    # and __new__ avoids initializing an embedding model in this worker.
                    from deduplicator import Deduplicator, DedupResult

                    entry = client.get_entry(entry_id)
                    if entry is None:
                        raise RuntimeError("confirmed duplicate entry missing; reconciliation required")
                    current = db.query(database.ArticleEmbedding).filter_by(miniflux_entry_id=entry_id).first()
                    candidate = db.query(database.ArticleEmbedding).filter_by(
                        miniflux_entry_id=item["candidate_entry_id"]
                    ).first()
                    if candidate is None:
                        candidate = client.get_entry(item["candidate_entry_id"])
                    if candidate is None:
                        raise RuntimeError("duplicate candidate missing; source priority cannot be evaluated")
                    result = DedupResult(
                        is_duplicate=True, entry_id=entry_id,
                        matched_entry_id=item["candidate_entry_id"],
                        matched_title=item.get("candidate_title"), matched_feed_id=candidate.feed_id,
                        similarity_score=item.get("bi_score") or 0.0, detection_method="local_fallback",
                        decision_path="local_fallback_accept",
                    )
                    finalizer = Deduplicator.__new__(Deduplicator)
                    finalizer.miniflux = client
                    finalizer._finalize_duplicate_decision(
                        entry=entry, result=result, db=db,
                        embedding=list(current.embedding), extracted_text=current.content or item.get("article_a", ""),
                    )
                    if result.is_duplicate:
                        delete_embedding(db, entry_id)
                    else:
                        resolved_status = "resolved_unique"
                db.commit()
        except Exception as exc:
            with self._state_lock:
                state = self._load_state()
                item = self._find_item(state, pair_key)
                if item is not None:
                    item["status"] = "pending_apply"
                    item["last_action_error"] = str(exc)
                    self._save_state(state)
                    _local_runtime["action_retry_total"] += 1
                    _local_runtime["last_error"] = str(exc)
                    self._refresh_runtime(state, now)
            _log_local_event(
                {
                    "action": "apply_duplicate_failed",
                    "pair_key": pair_key,
                    "entry_id": entry_id,
                    "candidate_entry_id": item["candidate_entry_id"] if item else None,
                    "error": str(exc),
                }
            )
            return {"status": "pending_apply", "error": str(exc)}

        with self._state_lock:
            state = self._load_state()
            item = self._find_item(state, pair_key)
            if item is not None:
                item["status"] = resolved_status
                item["resolved_at"] = now.isoformat(timespec="seconds")
                item["last_action_error"] = None
                usage = state["daily_usage"].setdefault(
                    self._day_key(now),
                    {"attempts": 0, "resolved_duplicate": 0, "resolved_unique": 0, "resolved_error": 0},
                )
                usage[resolved_status] += 1
                self._save_state(state)
                counter = (
                    "local_duplicate_total"
                    if resolved_status == "resolved_duplicate"
                    else "local_unique_total"
                )
                _local_runtime[counter] += 1
                _local_runtime["last_duplicate_at"] = now.isoformat(timespec="seconds")
                self._refresh_runtime(state, now)

        _log_local_event(
            {
                "action": resolved_status,
                "pair_key": pair_key,
                "entry_id": entry_id,
                "candidate_entry_id": item["candidate_entry_id"] if item else None,
            }
        )
        return {"status": resolved_status}

    def _apply_pending_terminal(self, pair_key: str) -> Dict[str, Any]:
        """Commit fail-open state before acknowledging a discarded queue item.

        Never acquire a database lock while holding _state_lock: enqueue is called
        by the poller while it owns the very same entry's transaction lock.
        """
        now = datetime.now(self._tz)
        with self._state_lock:
            state = self._load_state()
            item = self._find_item(state, pair_key)
            if item is None:
                return {"status": "missing"}
            item = dict(item)
        try:
            with get_db_context() as db:
                database.lock_entry_processing(db, item["entry_id"])
                row = db.get(database.ProcessedEntry, item["entry_id"])
                if item["terminal_status"] == "resolved_unique" and (
                    row is None or (row.outcome == "deferred" and not database.embedding_exists(db, item["entry_id"]))
                ):
                    return {"status": "waiting_for_processing"}
                # No row means a rolled-back/legacy producer, not permission to
                # manufacture a unique ledger without its candidate embedding.
                if row is not None and row.outcome == "deferred":
                    mark_entry_processed(
                        db=db,
                        miniflux_entry_id=item["entry_id"],
                        outcome="unique",
                        matched_entry_id=item["candidate_entry_id"],
                        decision_path=item["terminal_decision_path"],
                    )
                db.commit()
        except Exception as exc:
            with self._state_lock:
                state = self._load_state()
                current = self._find_item(state, pair_key)
                if current is not None:
                    current["last_action_error"] = str(exc)
                    self._save_state(state)
            return {"status": "pending_terminal", "error": str(exc)}

        status = item["terminal_status"]
        with self._state_lock:
            state = self._load_state()
            current = self._find_item(state, pair_key)
            if current is not None:
                current["status"] = status
                current["resolved_at"] = now.isoformat(timespec="seconds")
                current["last_action_error"] = None
                if status == "resolved_unique":
                    usage = state["daily_usage"].setdefault(
                        self._day_key(now),
                        {"attempts": 0, "resolved_duplicate": 0, "resolved_unique": 0, "resolved_error": 0},
                    )
                    usage["resolved_unique"] += 1
                    _local_runtime["local_unique_total"] += 1
                self._save_state(state)
                self._refresh_runtime(state, now)
        if status == "resolved_unique":
            return {"status": status}
        return {"status": status, "reason": item.get("terminal_reason")}

    def _resolve_drop(self, pair_key: str, status: str, reason: str) -> Dict[str, Any]:
        now = datetime.now(self._tz)
        with self._state_lock:
            state = self._load_state()
            item = self._find_item(state, pair_key)
            if item is not None:
                decision_path = "local_fallback_expired" if status == "dropped_expired" else f"local_fallback_{status}"
                item.update(status="pending_terminal", terminal_status=status,
                            terminal_reason=reason, terminal_decision_path=decision_path)
                self._save_state(state)
                if status == "dropped_expired":
                    _local_runtime["expired_total"] += 1
                elif status == "dropped_read":
                    _local_runtime["read_drops_total"] += 1
                elif status == "dropped_missing":
                    _local_runtime["missing_drops_total"] += 1
                self._refresh_runtime(state, now)

        _log_local_event(
            {
                "action": status,
                "pair_key": pair_key,
                "reason": reason,
            }
        )
        return self._apply_pending_terminal(pair_key)

    def _check_blockers(self, now: datetime) -> Optional[str]:
        with self._state_lock:
            state = self._load_state()
            self._prune_state(state, now)
            self._save_state(state)
            attempts_used = state["daily_usage"].setdefault(
                self._day_key(now),
                {"attempts": 0, "resolved_duplicate": 0, "resolved_unique": 0, "resolved_error": 0},
            )["attempts"]
            cooldown_until = self._parse_datetime(state.get("cooldown_until"))

        if attempts_used >= self.settings.local_judge_daily_cap:
            _local_runtime["budget_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "daily_cap_reached"
            return "daily_cap_reached"
        if cooldown_until and cooldown_until > now:
            _local_runtime["cooldown_blocks_total"] += 1
            _local_runtime["cooldown_until"] = cooldown_until.isoformat(timespec="seconds")
            _local_runtime["last_block_reason"] = "cooldown_active"
            return "cooldown_active"
        if not self._judge.is_reachable():
            _local_runtime["service_unavailable_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "local_service_unavailable"
            return "local_service_unavailable"

        jellyfin_status = self._get_jellyfin_status()
        _local_runtime["jellyfin_active_sessions"] = jellyfin_status.active_sessions
        if not jellyfin_status.ok:
            _local_runtime["service_unavailable_blocks_total"] += 1
            _local_runtime["last_error"] = jellyfin_status.error
            _local_runtime["last_block_reason"] = "jellyfin_api_error"
            return "jellyfin_api_error"
        if jellyfin_status.active_sessions > 0:
            _local_runtime["jellyfin_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "jellyfin_active_sessions"
            return "jellyfin_active_sessions"

        load_1m = self._get_load_average()
        temp_c = self._get_max_temp_c()
        _local_runtime["current_load_1m"] = load_1m
        _local_runtime["current_temp_c"] = temp_c
        if load_1m is None:
            _local_runtime["load_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "missing_load_metric"
            return "missing_load_metric"
        if temp_c is None:
            _local_runtime["thermal_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "missing_temp_metric"
            return "missing_temp_metric"
        if load_1m > self.settings.local_judge_load_threshold_1m:
            _local_runtime["load_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "load_threshold"
            return "load_threshold"
        if temp_c > self.settings.local_judge_temp_threshold_c:
            _local_runtime["thermal_blocks_total"] += 1
            _local_runtime["last_block_reason"] = "temp_threshold"
            return "temp_threshold"
        _local_runtime["last_block_reason"] = None
        _local_runtime["last_error"] = None
        return None

    def _register_attempt(self, state: Dict[str, Any], now: datetime) -> None:
        day_key = self._day_key(now)
        daily = state["daily_usage"].setdefault(
            day_key,
            {"attempts": 0, "resolved_duplicate": 0, "resolved_unique": 0, "resolved_error": 0},
        )
        daily["attempts"] += 1
        state["cooldown_until"] = (
            now + timedelta(minutes=self.settings.local_judge_cooldown_minutes)
        ).isoformat(timespec="seconds")
        self._save_state(state)
        _local_runtime["local_attempts_total"] += 1
        _local_runtime["last_attempt_at"] = now.isoformat(timespec="seconds")

    def _telemetry_sample_kind(self, now: datetime) -> str:
        if _local_runtime.get("last_block_reason"):
            return "blocker_state"

        last_attempt_at = self._parse_datetime(_local_runtime.get("last_attempt_at"))
        recent_window = timedelta(
            minutes=max(10, self.settings.local_judge_metrics_interval_minutes * 2)
        )
        if last_attempt_at and now - last_attempt_at <= recent_window:
            return "recent_local_attempt"
        return "idle"

    def _get_jellyfin_status(self) -> JellyfinStatus:
        request = urllib.request.Request(
            f"{self.settings.jellyfin_url.rstrip('/')}/Sessions",
            headers={
                "Authorization": (
                    f'MediaBrowser Token="{self.settings.jellyfin_api_key}", '
                    'Client="rrsssd", Device="deduper", DeviceId="rrsssd", Version="1.0"'
                )
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                body = response.read().decode("utf-8")
                payload = json.loads(body) if body else []
                return JellyfinStatus(
                    ok=True,
                    active_sessions=sum(1 for session in payload if self._session_has_active_playback(session)),
                )
        except Exception as exc:
            return JellyfinStatus(ok=False, active_sessions=0, error=str(exc))

    @staticmethod
    def _session_has_active_playback(session: Dict[str, Any]) -> bool:
        now_playing = session.get("NowPlayingItem")
        if not isinstance(now_playing, dict) or not now_playing:
            return False

        play_state = session.get("PlayState") or {}
        if play_state.get("PositionTicks") is not None:
            return True

        if session.get("TranscodingInfo"):
            return True

        return True

    def _get_load_average(self) -> Optional[float]:
        try:
            return round(os.getloadavg()[0], 3)
        except OSError:
            return None

    def _get_max_temp_c(self) -> Optional[float]:
        candidates: List[float] = []
        for base in (Path("/host/sys/class/thermal"), Path("/sys/class/thermal")):
            if not base.exists():
                continue
            for path in base.glob("thermal_zone*/temp"):
                try:
                    raw = path.read_text().strip()
                    if not re.match(r"^\d+$", raw):
                        continue
                    value = int(raw) / 1000.0
                    if value > 0:
                        candidates.append(value)
                except OSError:
                    continue
        if not candidates:
            return None
        return round(max(candidates), 1)

    def _capture_attribution_snapshot(self, metrics_record: Dict[str, Any]) -> Dict[str, Any]:
        attribution_error: List[str] = []
        top_processes = self._sample_top_processes()
        if top_processes is None:
            attribution_error.append("process_attribution_unavailable")
            top_processes = []

        try:
            top_containers = self._aggregate_top_containers(top_processes)
        except Exception as exc:
            attribution_error.append(f"container_attribution_error:{exc}")
            top_containers = []

        record = {
            "sample_kind": metrics_record.get("sample_kind"),
            "load_1m": metrics_record.get("load_1m"),
            "temp_c": metrics_record.get("temp_c"),
            "jellyfin_active_sessions": metrics_record.get("jellyfin_active_sessions"),
            "queue_pending": metrics_record.get("queue_pending"),
            "queue_pending_apply": metrics_record.get("queue_pending_apply"),
            "daily_attempts_used": metrics_record.get("daily_attempts_used"),
            "daily_attempts_limit": metrics_record.get("daily_attempts_limit"),
            "last_block_reason": metrics_record.get("last_block_reason"),
            "top_processes": top_processes,
            "top_containers": top_containers,
            "attribution_error": "; ".join(attribution_error) if attribution_error else None,
        }
        return record

    def _sample_top_processes(self) -> Optional[List[Dict[str, Any]]]:
        if not self._host_proc_path.exists():
            return None

        total_cpu_jiffies = self._read_total_cpu_jiffies()
        if total_cpu_jiffies is None:
            return None

        current_proc_jiffies: Dict[int, int] = {}
        process_rows: List[Dict[str, Any]] = []
        for proc_dir in self._host_proc_path.iterdir():
            if not proc_dir.is_dir() or not proc_dir.name.isdigit():
                continue
            pid = int(proc_dir.name)
            proc_cpu_jiffies = self._read_process_cpu_jiffies(proc_dir)
            if proc_cpu_jiffies is None:
                continue
            current_proc_jiffies[pid] = proc_cpu_jiffies

            previous_proc = self._prev_proc_cpu_jiffies.get(pid)
            previous_total = self._prev_total_cpu_jiffies
            if previous_proc is None or previous_total is None:
                continue

            total_delta = total_cpu_jiffies - previous_total
            proc_delta = proc_cpu_jiffies - previous_proc
            if total_delta <= 0 or proc_delta <= 0:
                continue

            cpu_pct = (proc_delta / total_delta) * self._cpu_count * 100.0
            if cpu_pct <= 0:
                continue

            command = self._read_process_command(proc_dir)
            container_id = self._read_container_id(proc_dir)
            container_name = self._lookup_container_name(container_id) if container_id else None
            process_rows.append(
                {
                    "pid": pid,
                    "command": command,
                    "cpu_pct": round(cpu_pct, 2),
                    "container_name": container_name,
                }
            )

        self._prev_total_cpu_jiffies = total_cpu_jiffies
        self._prev_proc_cpu_jiffies = current_proc_jiffies
        process_rows.sort(key=lambda item: item["cpu_pct"], reverse=True)
        return process_rows[:PROCESS_SAMPLE_TOP_N]

    def _aggregate_top_containers(self, top_processes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        container_totals: Dict[str, float] = {}
        for item in top_processes:
            container_name = item.get("container_name")
            if not container_name:
                continue
            container_totals[container_name] = container_totals.get(container_name, 0.0) + float(
                item.get("cpu_pct") or 0.0
            )
        rows = [
            {"container_name": name, "cpu_pct": round(cpu_pct, 2)}
            for name, cpu_pct in container_totals.items()
        ]
        rows.sort(key=lambda item: item["cpu_pct"], reverse=True)
        return rows[:PROCESS_SAMPLE_TOP_N]

    def _read_total_cpu_jiffies(self) -> Optional[int]:
        stat_path = self._host_proc_path / "stat"
        try:
            with stat_path.open() as handle:
                first = handle.readline().strip()
        except OSError:
            return None
        if not first.startswith("cpu "):
            return None
        parts = first.split()[1:]
        try:
            return sum(int(part) for part in parts)
        except ValueError:
            return None

    @staticmethod
    def _read_process_cpu_jiffies(proc_dir: Path) -> Optional[int]:
        stat_path = proc_dir / "stat"
        try:
            raw = stat_path.read_text().strip()
        except OSError:
            return None
        close_paren = raw.rfind(")")
        if close_paren == -1:
            return None
        parts = raw[close_paren + 2 :].split()
        if len(parts) < 13:
            return None
        try:
            return int(parts[11]) + int(parts[12])
        except ValueError:
            return None

    @staticmethod
    def _read_process_command(proc_dir: Path) -> str:
        cmdline_path = proc_dir / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
            command = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            if command:
                return command[:200]
        except OSError:
            pass
        comm_path = proc_dir / "comm"
        try:
            return comm_path.read_text().strip()[:200]
        except OSError:
            return proc_dir.name

    @staticmethod
    def _read_container_id(proc_dir: Path) -> Optional[str]:
        cgroup_path = proc_dir / "cgroup"
        try:
            raw = cgroup_path.read_text()
        except OSError:
            return None
        match = re.search(r"([0-9a-f]{64})", raw)
        if match:
            return match.group(1)
        return None

    def _lookup_container_name(self, container_id: str) -> str:
        cached = self._container_name_cache.get(container_id)
        if cached:
            return cached

        if not self._docker_containers_path.exists():
            short_id = container_id[:12]
            self._container_name_cache[container_id] = short_id
            return short_id

        config_path = self._docker_containers_path / container_id / "config.v2.json"
        try:
            payload = json.loads(config_path.read_text())
            container_name = str(payload.get("Name") or "").lstrip("/") or container_id[:12]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            container_name = container_id[:12]

        self._container_name_cache[container_id] = container_name
        return container_name

    def _entry_is_too_old(self, entry: Entry) -> bool:
        published_at = entry.published_at
        if not published_at:
            return False
        try:
            published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc) - published.astimezone(timezone.utc)
            return age > timedelta(hours=self.settings.local_judge_queue_ttl_hours)
        except Exception:
            return False

    def _pair_key(self, entry_id: int, candidate_entry_id: int) -> str:
        return f"{entry_id}:{candidate_entry_id}"

    def _load_state(self) -> Dict[str, Any]:
        if not self._queue_path.exists():
            return {"items": [], "daily_usage": {}, "cooldown_until": None}
        try:
            payload = json.loads(self._queue_path.read_text())
        except (OSError, json.JSONDecodeError):
            payload = {"items": [], "daily_usage": {}, "cooldown_until": None}
        payload.setdefault("items", [])
        payload.setdefault("daily_usage", {})
        payload.setdefault("cooldown_until", None)
        return payload

    def _save_state(self, state: Dict[str, Any]) -> None:
        self._queue_path.write_text(json.dumps(state, indent=2, sort_keys=True))

    def _refresh_runtime(self, state: Dict[str, Any], now: datetime) -> None:
        pending = sum(1 for item in state["items"] if item["status"] == "pending")
        pending_apply = sum(1 for item in state["items"] if item["status"] == "pending_apply")
        _local_runtime["queue_pending"] = pending
        _local_runtime["queue_pending_apply"] = pending_apply
        _local_runtime["queue_pending_terminal"] = sum(
            1 for item in state["items"] if item["status"] == "pending_terminal"
        )
        _local_runtime["queue_total_items"] = len(state["items"])
        _local_runtime["cooldown_until"] = state.get("cooldown_until")
        _local_runtime["daily_attempts_used"] = state["daily_usage"].get(self._day_key(now), {}).get("attempts", 0)
        _local_runtime["daily_attempts_limit"] = self.settings.local_judge_daily_cap
        _local_runtime["last_processed_at"] = now.isoformat(timespec="seconds")

    def _prune_state(self, state: Dict[str, Any], now: datetime) -> None:
        fresh_items = []
        legacy_terminal_paths = {
            "resolved_error": "local_fallback_error",
            "resolved_unique": "local_fallback_reject",
            "dropped_expired": "local_fallback_expired",
            "dropped_missing": "local_fallback_dropped_missing",
            "dropped_read": "local_fallback_dropped_read",
        }
        for item in state["items"]:
            expires_at = self._parse_datetime(item.get("expires_at"))
            status = item.get("status")
            if status in legacy_terminal_paths and "terminal_decision_path" not in item:
                # Old queue files could acknowledge drops/errors without settling
                # a deferred ledger. Reconcile these surviving records once.
                item.update(status="pending_terminal", terminal_status=status,
                            terminal_reason=item.get("last_action_error"),
                            terminal_decision_path=legacy_terminal_paths[status])
                fresh_items.append(item)
                continue
            # Confirmed actions are durable retries, not inference work: no TTL.
            if status == "pending" and expires_at and expires_at <= now:
                # Pruning also runs inside enqueue. Stage only; the worker commits
                # terminal ledger state outside the queue mutex before removal.
                item.update(status="pending_terminal", terminal_status="dropped_expired",
                            terminal_reason="queue_ttl_elapsed", terminal_decision_path="local_fallback_expired")
                fresh_items.append(item)
                _local_runtime["expired_total"] += 1
                _log_local_event(
                    {
                        "action": "dropped_expired",
                        "pair_key": item.get("pair_key"),
                        "reason": "queue_ttl_elapsed",
                    }
                )
                continue
            if status not in {"pending", "pending_apply", "pending_terminal"}:
                continue
            fresh_items.append(item)
        state["items"] = fresh_items

        cutoff_days = now.date() - timedelta(days=7)
        state["daily_usage"] = {
            day_key: value
            for day_key, value in state["daily_usage"].items()
            if date.fromisoformat(day_key) >= cutoff_days
        }

    def _first_item(self, statuses: set[str]) -> Optional[str]:
        with self._state_lock:
            state = self._load_state()
            items = [
                item for item in state["items"]
                if item["status"] in statuses
            ]
            items.sort(key=lambda item: item.get("queued_at") or "")
        # A pre-ledger confirmed action must remain queued without starving newer
        # committed work. Readiness is checked again under the apply entry lock.
        for item in items:
            if item["status"] in {"pending", "pending_apply"}:
                with get_db_context() as db:
                    if not self._processing_ready(db, item, allow_duplicate=item["status"] == "pending_apply"):
                        continue
            elif item["status"] == "pending_terminal":
                with get_db_context() as db:
                    row = db.get(database.ProcessedEntry, item["entry_id"])
                    if row is None:
                        continue
                    if (
                        item.get("terminal_status") == "resolved_unique"
                        and row.outcome == "deferred"
                        and not database.embedding_exists(db, item["entry_id"])
                    ):
                        continue
            return item["pair_key"]
        return None

    @staticmethod
    def _find_item(state: Dict[str, Any], pair_key: str) -> Optional[Dict[str, Any]]:
        for item in state["items"]:
            if item["pair_key"] == pair_key:
                return item
        return None

    @staticmethod
    def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            return None

    @staticmethod
    def _day_key(value: datetime) -> str:
        return value.date().isoformat()


_local_fallback_manager: Optional[LocalFallbackManager] = None


def get_local_fallback_manager() -> LocalFallbackManager:
    global _local_fallback_manager
    if _local_fallback_manager is None:
        _local_fallback_manager = LocalFallbackManager()
    return _local_fallback_manager
