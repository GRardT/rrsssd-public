"""
OpenRouter-backed LLM judge client and rotating audit log helpers.
"""

import html
import json
import logging
import random
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from zoneinfo import ZoneInfo

from config import get_settings


logger = logging.getLogger(__name__)


def clean_text(value: Optional[str]) -> str:
    if not value:
        return ""

    value = re.sub(r"(?is)<script.*?>.*?</script>", " ", value)
    value = re.sub(r"(?is)<style.*?>.*?</style>", " ", value)
    value = re.sub(r"(?s)<[^>]+>", " ", value)
    value = html.unescape(value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def build_article_blob(title: Optional[str], content: Optional[str], content_chars: int) -> str:
    cleaned_title = clean_text(title)
    cleaned_content = clean_text(content)
    if content_chars > 0:
        cleaned_content = cleaned_content[:content_chars]

    parts = [f"Title: {cleaned_title or '(missing)'}"]
    if cleaned_content:
        parts.append(f"Content: {cleaned_content}")
    return "\n".join(parts)


def build_messages(article_a: str, article_b: str) -> List[Dict[str, str]]:
    system = (
        "You compare two news stories.\n"
        "Answer yes if they describe the same underlying story, event, announcement, report, or update.\n"
        "Answer no if they describe different stories, even if they are related or about the same topic.\n"
        "Differences in wording, detail level, quotes, or background do not make them different stories by themselves.\n"
        "Your final answer must resolve to yes or no."
    )

    user = (
        "Story A:\n"
        f"{article_a}\n\n"
        "Story B:\n"
        f"{article_b}\n\n"
        "Are these the same story?"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_llm_answer(content: str) -> Optional[str]:
    if not content:
        return None

    normalized = content.strip().lower()
    if normalized in {"yes", "no"}:
        return normalized

    punctuation_trimmed = normalized.strip(" \t\r\n*`_\"'.,:;!?()[]{}<>")
    if punctuation_trimmed in {"yes", "no"}:
        return punctuation_trimmed

    leading_match = re.match(
        r"^[\s>*`_\"'(\[]*(yes|no)[\s*`_\"').,:;!?\\-]*(?:\n|$)",
        normalized,
    )
    if leading_match:
        return leading_match.group(1)

    lines = [line.strip().lower() for line in content.splitlines() if line.strip()]
    for line in reversed(lines):
        compact = line.strip(" \t\r\n*`_\"'.,:;!?()[]{}<>")
        if compact in {"yes", "no"}:
            return compact
        if line.startswith("final:"):
            value = line.split(":", 1)[1].strip().strip(" \t\r\n*`_\"'.,:;!?()[]{}<>")
            if value in {"yes", "no"}:
                return value
        if line.startswith("answer:"):
            value = line.split(":", 1)[1].strip().strip(" \t\r\n*`_\"'.,:;!?()[]{}<>")
            if value in {"yes", "no"}:
                return value

    match = re.search(r"\b(yes|no)\b\s*$", normalized)
    if match:
        return match.group(1)

    trailing_match = re.search(r"\b(yes|no)\b(?:[\s*`_\"'.,:;!?()\[\]{}<>-]*)$", normalized)
    if trailing_match:
        return trailing_match.group(1)

    return None


def extract_message_text(message: Dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        return "\n".join(parts)
    return ""


def classify_http_error(http_status: Optional[int]) -> str:
    if http_status is None:
        return "transport"
    if http_status == 429:
        return "http_429"
    if 500 <= http_status <= 599:
        return "http_5xx"
    if 400 <= http_status <= 499:
        return "http_4xx_nonretryable"
    return "http_unknown"


def is_retryable_error(error_type: Optional[str]) -> bool:
    return error_type in {"transport", "timeout", "http_429", "http_5xx", "parse_failure"}


def parse_preferred_models(raw_value: str) -> List[str]:
    return [part.strip() for part in raw_value.split(",") if part.strip()]


def isoformat_or_none(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.isoformat(timespec="seconds")


@dataclass
class JudgeResponse:
    answer: Optional[str]
    parse_ok: bool
    latency_seconds: float
    requested_model: Optional[str] = None
    model: Optional[str] = None
    finish_reason: Optional[str] = None
    raw_output: Optional[str] = None
    http_status: Optional[int] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    retry_used: bool = False
    attempt_count: int = 1
    retry_count: int = 0
    api_calls: int = 1
    pool_api_calls: int = 0
    router_api_calls: int = 0
    rate_limit_events: int = 0
    fallback_used: bool = False
    route: str = "pool"

    @property
    def predicted_duplicate(self) -> Optional[bool]:
        if self.answer == "yes":
            return True
        if self.answer == "no":
            return False
        return None


@dataclass
class ModelRoute:
    model: str
    route: str


_initial_settings = get_settings()


_llm_runtime: Dict[str, Any] = {
    "calls_total": 0,
    "calls_succeeded": 0,
    "parse_failures": 0,
    "transport_failures": 0,
    "rate_limit_events": 0,
    "retries": 0,
    "router_fallback_calls": 0,
    "pool_model_calls": 0,
    "total_latency_seconds": 0.0,
    "last_call_at": None,
    "last_success_at": None,
    "last_error_at": None,
    "last_error": None,
    "last_http_status": None,
    "last_model": None,
    "last_requested_model": None,
    "pool_refreshes": 0,
    "pool_refresh_failures": 0,
    "cooldown_activations": 0,
    "last_pool_refresh_at": None,
    "next_pool_refresh_at": None,
    "last_pool_refresh_error": None,
    "preferred_models_configured": parse_preferred_models(_initial_settings.llm_judge_preferred_models),
    "preferred_models_available": [],
    "discovered_free_models_count": 0,
    "active_model_order": [],
    "cooled_down_models": {},
}


def get_llm_runtime_status() -> Dict[str, Any]:
    return dict(_llm_runtime)


class LLMJudgeLogger:
    def __init__(self, log_path: Optional[str] = None, retention_days: int = 14):
        self.log_path = log_path
        self.retention_days = retention_days
        self._file_handle = None
        self._current_date: Optional[date] = None
        self._logger = logging.getLogger("deduper.llm_judge")
        self._log_dir = None

        if log_path:
            self._log_dir = Path(log_path).parent
            try:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                self._open_current_file()
                self._cleanup_old_logs()
            except Exception as exc:
                self._logger.warning(f"Could not open LLM judge log file {log_path}: {exc}")

    def _filename_for_date(self, d: date) -> Path:
        return self._log_dir / f"llm_judge_{d.isoformat()}.log"

    def _open_current_file(self) -> None:
        settings = get_settings()
        tz = ZoneInfo(settings.timezone)
        today = datetime.now(tz).date()
        path = self._filename_for_date(today)

        if self._file_handle is not None:
            self._file_handle.close()

        self._file_handle = open(str(path), "a")
        self._current_date = today
        self._logger.info(f"LLM judge logger writing to {path} (retention: {self.retention_days} days)")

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
        pattern = re.compile(r"^llm_judge_(\d{4}-\d{2}-\d{2})\.log$")
        removed: Set[str] = set()
        for path in self._log_dir.glob("llm_judge_*.log"):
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
            self._logger.info(f"Removed {len(removed)} old LLM judge log(s): {', '.join(sorted(removed))}")

    def log(self, record: Dict[str, Any]) -> None:
        self._maybe_roll()
        if self._file_handle:
            self._file_handle.write(json.dumps(record) + "\n")
            self._file_handle.flush()

    def close(self) -> None:
        if self._file_handle:
            self._file_handle.close()
            self._file_handle = None
            self._current_date = None


_llm_judge_logger: Optional[LLMJudgeLogger] = None


def init_llm_judge_logger(log_path: Optional[str], retention_days: int) -> None:
    global _llm_judge_logger
    _llm_judge_logger = LLMJudgeLogger(log_path, retention_days=retention_days)


def _log_llm_event(
    entry_id: int,
    candidate_entry_id: int,
    bi_score: float,
    response: JudgeResponse,
) -> None:
    settings = get_settings()
    tz = ZoneInfo(settings.timezone)
    ts = datetime.now(tz).isoformat(timespec="milliseconds")

    record = {
        "ts": ts,
        "entry_id": entry_id,
        "candidate_entry_id": candidate_entry_id,
        "bi_score": round(bi_score, 4),
        "route": response.route,
        "requested_model": response.requested_model,
        "llm_model": response.model,
        "attempt_count": response.attempt_count,
        "llm_answer": response.answer,
        "llm_parse_ok": response.parse_ok,
        "llm_retry_used": response.retry_used,
        "llm_latency_seconds": round(response.latency_seconds, 4),
        "finish_reason": response.finish_reason,
        "http_status": response.http_status,
        "error_type": response.error_type,
        "error": response.error,
        "fallback_used": response.fallback_used,
    }

    if response.error_type == "parse_failure" or response.error:
        record["raw_output"] = response.raw_output

    if _llm_judge_logger:
        _llm_judge_logger.log(record)


class LLMJudge:
    def __init__(self):
        self.settings = get_settings()
        self._tz = ZoneInfo(self.settings.timezone)
        self._preferred_models = parse_preferred_models(self.settings.llm_judge_preferred_models)
        self._discovered_free_models: List[str] = []
        self._cooldowns: Dict[str, datetime] = {}
        self._last_pool_refresh_at: Optional[datetime] = None
        self._next_pool_refresh_at: Optional[datetime] = None
        self._last_pool_refresh_error: Optional[str] = None
        self._sync_pool_runtime([])

    def judge_pair(
        self,
        entry_id: int,
        candidate_entry_id: int,
        bi_score: float,
        article_a: str,
        article_b: str,
    ) -> JudgeResponse:
        total_start = time.perf_counter()
        messages = build_messages(article_a, article_b)
        routes = self._build_routes()

        total_api_calls = 0
        pool_api_calls = 0
        router_api_calls = 0
        retry_count = 0
        rate_limit_events = 0
        final_response: Optional[JudgeResponse] = None

        for route in routes:
            response = self._judge_with_model(
                entry_id=entry_id,
                candidate_entry_id=candidate_entry_id,
                bi_score=bi_score,
                route=route.route,
                model=route.model,
                messages=messages,
                fallback_used=route.route == "router_fallback",
                article_a=article_a,
                article_b=article_b,
            )
            final_response = response
            total_api_calls += response.api_calls
            retry_count += response.retry_count
            rate_limit_events += response.rate_limit_events
            if route.route == "router_fallback":
                router_api_calls += response.api_calls
            else:
                pool_api_calls += response.api_calls

            if response.parse_ok:
                response.api_calls = total_api_calls
                response.pool_api_calls = pool_api_calls
                response.router_api_calls = router_api_calls
                response.retry_count = retry_count
                response.rate_limit_events = rate_limit_events
                response.latency_seconds = time.perf_counter() - total_start
                response.fallback_used = router_api_calls > 0
                return response

        final_response = final_response or JudgeResponse(
            answer=None,
            parse_ok=False,
            latency_seconds=time.perf_counter() - total_start,
            error="no_available_routes",
            error_type="transport",
            route="pool",
        )
        final_response.api_calls = total_api_calls
        final_response.pool_api_calls = pool_api_calls
        final_response.router_api_calls = router_api_calls
        final_response.retry_count = retry_count
        final_response.rate_limit_events = rate_limit_events
        final_response.latency_seconds = time.perf_counter() - total_start
        final_response.fallback_used = router_api_calls > 0
        return final_response

    def _build_routes(self) -> List[ModelRoute]:
        active_pool = self._get_active_pool()
        routes = [ModelRoute(model=model, route="pool") for model in active_pool]
        router_model = self.settings.llm_judge_router_fallback_model
        if not self._is_on_cooldown(router_model):
            routes.append(ModelRoute(model=router_model, route="router_fallback"))
        self._sync_pool_runtime([route.model for route in routes])
        return routes

    def _get_active_pool(self) -> List[str]:
        self._refresh_pool_if_due()
        self._prune_expired_cooldowns()

        discovered = [model for model in self._discovered_free_models if not self._is_on_cooldown(model)]
        preferred_available = [model for model in self._preferred_models if model in discovered]
        preferred_set = set(preferred_available)
        remaining = [model for model in discovered if model not in preferred_set]

        self._sync_pool_runtime(preferred_available + remaining)
        return preferred_available + remaining

    def _refresh_pool_if_due(self) -> None:
        now = datetime.now(self._tz)
        if self._next_pool_refresh_at and now < self._next_pool_refresh_at:
            return
        self._refresh_pool(now)

    def _refresh_pool(self, now: datetime) -> None:
        try:
            response = self._request_json(
                self.settings.llm_judge_models_url,
                payload=None,
                timeout=self.settings.llm_judge_timeout_seconds,
                method="GET",
            )[1]
            models = response.get("data", response if isinstance(response, list) else [])
            discovered = sorted({
                model.get("id", "").strip()
                for model in models
                if isinstance(model, dict)
                and isinstance(model.get("id"), str)
                and model.get("id", "").strip().endswith(":free")
            })
            self._discovered_free_models = discovered
            self._last_pool_refresh_at = now
            self._next_pool_refresh_at = now + timedelta(minutes=self.settings.llm_judge_pool_refresh_minutes)
            self._last_pool_refresh_error = None
            _llm_runtime["pool_refreshes"] += 1
            logger.info(
                "Refreshed free-model pool: %s discovered, %s preferred available",
                len(discovered),
                len([model for model in self._preferred_models if model in discovered]),
            )
        except Exception as exc:
            self._last_pool_refresh_error = str(exc)
            self._last_pool_refresh_at = now
            self._next_pool_refresh_at = now + timedelta(minutes=self.settings.llm_judge_pool_refresh_minutes)
            _llm_runtime["pool_refresh_failures"] += 1
            logger.warning(f"Failed to refresh free-model pool: {exc}")
        self._sync_pool_runtime([])

    def _prune_expired_cooldowns(self) -> None:
        now = datetime.now(self._tz)
        expired = [model for model, until in self._cooldowns.items() if until <= now]
        for model in expired:
            del self._cooldowns[model]

    def _is_on_cooldown(self, model: str) -> bool:
        until = self._cooldowns.get(model)
        if until is None:
            return False
        if until <= datetime.now(self._tz):
            del self._cooldowns[model]
            return False
        return True

    def _apply_cooldown(self, model: str, error_type: Optional[str]) -> None:
        if not is_retryable_error(error_type):
            return

        until = datetime.now(self._tz) + timedelta(minutes=self.settings.llm_judge_model_cooldown_minutes)
        self._cooldowns[model] = until
        _llm_runtime["cooldown_activations"] += 1
        logger.info(
            "Cooling down judge model %s until %s after %s",
            model,
            until.isoformat(timespec="seconds"),
            error_type or "unknown_error",
        )
        self._sync_pool_runtime([])

    def _sync_pool_runtime(self, active_order: List[str]) -> None:
        preferred_available = [
            model for model in self._preferred_models
            if model in self._discovered_free_models and not self._is_on_cooldown(model)
        ]
        cooled_down = {
            model: isoformat_or_none(until)
            for model, until in sorted(self._cooldowns.items())
            if self._is_on_cooldown(model)
        }
        _llm_runtime["preferred_models_configured"] = list(self._preferred_models)
        _llm_runtime["preferred_models_available"] = preferred_available
        _llm_runtime["discovered_free_models_count"] = len(self._discovered_free_models)
        _llm_runtime["active_model_order"] = list(active_order)
        _llm_runtime["cooled_down_models"] = cooled_down
        _llm_runtime["last_pool_refresh_at"] = isoformat_or_none(self._last_pool_refresh_at)
        _llm_runtime["next_pool_refresh_at"] = isoformat_or_none(self._next_pool_refresh_at)
        _llm_runtime["last_pool_refresh_error"] = self._last_pool_refresh_error

    def _judge_with_model(
        self,
        entry_id: int,
        candidate_entry_id: int,
        bi_score: float,
        route: str,
        model: str,
        messages: List[Dict[str, str]],
        fallback_used: bool = False,
        article_a: str = "",
        article_b: str = "",
    ) -> JudgeResponse:
        settings = self.settings
        attempt_count = 0
        rate_limit_events = 0
        last_response: Optional[JudgeResponse] = None
        route_start = time.perf_counter()

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": settings.llm_judge_temperature,
            "top_p": settings.llm_judge_top_p,
        }
        for attempt in range(settings.llm_judge_max_retries + 1):
            attempt_count += 1
            attempt_start = time.perf_counter()
            try:
                http_status, response = self._request_json(
                    settings.llm_judge_url,
                    payload=payload,
                    timeout=settings.llm_judge_timeout_seconds,
                    method="POST",
                )
                latency = time.perf_counter() - attempt_start

                if http_status != 200:
                    error_type = classify_http_error(http_status)
                    if error_type == "http_429":
                        rate_limit_events += 1
                    error = self._extract_error_message(response, error_type)
                    last_response = JudgeResponse(
                        answer=None,
                        parse_ok=False,
                        latency_seconds=latency,
                        requested_model=model,
                        model=response.get("model"),
                        http_status=http_status,
                        error=error,
                        error_type=error_type,
                        retry_used=attempt_count > 1,
                        attempt_count=attempt_count,
                        retry_count=max(0, attempt_count - 1),
                        api_calls=attempt_count,
                        rate_limit_events=rate_limit_events,
                        fallback_used=fallback_used,
                        route=route,
                        raw_output=json.dumps(response) if response else None,
                    )
                else:
                    choice = (response.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    content = extract_message_text(message)
                    parsed = parse_llm_answer(content)
                    error_type = None if parsed in {"yes", "no"} else "parse_failure"
                    raw_output = content
                    if error_type == "parse_failure":
                        raw_output = json.dumps(
                            {
                                "choice": choice,
                                "message": message,
                                "response": response,
                            }
                        )
                    last_response = JudgeResponse(
                        answer=parsed,
                        parse_ok=parsed in {"yes", "no"},
                        latency_seconds=latency,
                        requested_model=model,
                        model=response.get("model"),
                        finish_reason=choice.get("finish_reason"),
                        raw_output=raw_output,
                        http_status=http_status,
                        error=None if parsed in {"yes", "no"} else "parse_failure",
                        error_type=error_type,
                        retry_used=attempt_count > 1,
                        attempt_count=attempt_count,
                        retry_count=max(0, attempt_count - 1),
                        api_calls=attempt_count,
                        rate_limit_events=rate_limit_events,
                        fallback_used=fallback_used,
                        route=route,
                    )
            except TimeoutError as exc:
                latency = time.perf_counter() - attempt_start
                last_response = JudgeResponse(
                    answer=None,
                    parse_ok=False,
                    latency_seconds=latency,
                    requested_model=model,
                    http_status=None,
                    error=str(exc),
                    error_type="timeout",
                    retry_used=attempt_count > 1,
                    attempt_count=attempt_count,
                    retry_count=max(0, attempt_count - 1),
                    api_calls=attempt_count,
                    rate_limit_events=rate_limit_events,
                    fallback_used=fallback_used,
                    route=route,
                    raw_output=str(exc),
                )
            except Exception as exc:
                latency = time.perf_counter() - attempt_start
                last_response = JudgeResponse(
                    answer=None,
                    parse_ok=False,
                    latency_seconds=latency,
                    requested_model=model,
                    http_status=None,
                    error=str(exc),
                    error_type="transport",
                    retry_used=attempt_count > 1,
                    attempt_count=attempt_count,
                    retry_count=max(0, attempt_count - 1),
                    api_calls=attempt_count,
                    rate_limit_events=rate_limit_events,
                    fallback_used=fallback_used,
                    route=route,
                    raw_output=str(exc),
                )

            self._update_runtime_for_attempt(last_response)
            _log_llm_event(
                entry_id=entry_id,
                candidate_entry_id=candidate_entry_id,
                bi_score=bi_score,
                response=last_response,
            )

            if last_response.parse_ok:
                break

            if not is_retryable_error(last_response.error_type):
                break

            if attempt < settings.llm_judge_max_retries:
                _llm_runtime["retries"] += 1
                time.sleep(self._backoff_seconds(last_response.error_type, attempt))

        final_response = last_response or JudgeResponse(
            answer=None,
            parse_ok=False,
            latency_seconds=time.perf_counter() - route_start,
            requested_model=model,
            error="unknown",
            error_type="transport",
            route=route,
            fallback_used=fallback_used,
        )
        final_response.latency_seconds = time.perf_counter() - route_start
        final_response.retry_used = attempt_count > 1
        final_response.attempt_count = attempt_count
        final_response.retry_count = max(0, attempt_count - 1)
        final_response.api_calls = attempt_count
        final_response.rate_limit_events = rate_limit_events
        final_response.fallback_used = fallback_used
        final_response.route = route
        if not final_response.parse_ok:
            self._apply_cooldown(model, final_response.error_type)
        return final_response

    def _backoff_seconds(self, error_type: Optional[str], attempt: int) -> float:
        if error_type == "http_429":
            base = self.settings.llm_judge_rate_limit_backoff_seconds
        else:
            base = self.settings.llm_judge_retry_backoff_seconds
        return base * (attempt + 1) + random.uniform(0.0, 0.25)

    def _update_runtime_for_attempt(self, response: JudgeResponse) -> None:
        now = datetime.now(self._tz).isoformat(timespec="seconds")
        _llm_runtime["calls_total"] += 1
        _llm_runtime["total_latency_seconds"] += response.latency_seconds
        _llm_runtime["last_call_at"] = now
        _llm_runtime["last_http_status"] = response.http_status
        _llm_runtime["last_model"] = response.model
        _llm_runtime["last_requested_model"] = response.requested_model

        if response.route == "router_fallback":
            _llm_runtime["router_fallback_calls"] += 1
        else:
            _llm_runtime["pool_model_calls"] += 1

        if response.error_type == "http_429":
            _llm_runtime["rate_limit_events"] += 1

        if response.parse_ok:
            _llm_runtime["calls_succeeded"] += 1
            _llm_runtime["last_success_at"] = now
            _llm_runtime["last_error"] = None
        else:
            if response.error_type == "parse_failure":
                _llm_runtime["parse_failures"] += 1
            else:
                _llm_runtime["transport_failures"] += 1
            _llm_runtime["last_error"] = response.error or response.error_type or "unknown"
            _llm_runtime["last_error_at"] = now

    def _extract_error_message(self, response: Dict[str, Any], default_error_type: str) -> str:
        error = response.get("error")
        if isinstance(error, dict):
            return error.get("message") or error.get("code") or default_error_type
        if isinstance(error, str):
            return error
        message = response.get("message")
        if isinstance(message, str):
            return message
        return default_error_type

    def _request_json(
        self,
        url: str,
        payload: Optional[Dict[str, Any]],
        timeout: int,
        method: str,
    ) -> tuple[int, Dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.llm_judge_api_key}",
            "HTTP-Referer": self.settings.llm_judge_site_url,
            "X-Title": self.settings.llm_judge_app_name,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers=headers,
            method=method,
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                return response.status, json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8")
            try:
                payload_resp = json.loads(body) if body else {}
            except json.JSONDecodeError:
                payload_resp = {"raw": body}
            return exc.code, payload_resp
        except socket.timeout as exc:
            raise TimeoutError("llm_request_timeout") from exc
        except (urllib.error.URLError, ConnectionResetError) as exc:
            raise RuntimeError(f"llm_request_failed:{exc}") from exc


_llm_judge: Optional[LLMJudge] = None


def get_llm_judge() -> LLMJudge:
    global _llm_judge
    if _llm_judge is None:
        _llm_judge = LLMJudge()
    return _llm_judge
