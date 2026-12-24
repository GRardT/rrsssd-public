"""
Main application module for the deduper service.
FastAPI app with health checks and APScheduler for polling.
"""

import logging
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from config import get_settings
from database import (
    init_database,
    get_db_context,
    cleanup_old_embeddings,
    cleanup_old_processed_entries,
    processing_state_retention_days,
    vacuum_analyze,
    get_stats,
)
from miniflux_client import get_miniflux_client
from deduplicator import run_poll_cycle, get_runtime_metrics
from score_logger import init_score_logger
from source_priority import init_source_priority_logger
from llm_judge import get_llm_runtime_status, init_llm_judge_logger
from local_fallback import (
    get_local_fallback_runtime_status,
    get_local_fallback_manager,
    init_local_fallback_logger,
    init_local_parse_failure_logger,
    init_local_fallback_metrics_logger,
    init_local_fallback_attribution_logger,
)

# Get settings
settings = get_settings()

# Setup structured logging
def setup_logging():
    """Configure structured logging."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Reduce noise from third-party libraries
    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("trafilatura").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger(__name__)

init_score_logger(settings.dedup_log_path, retention_days=settings.lookback_days)
init_source_priority_logger(
    settings.source_priority_log_path,
    retention_days=settings.lookback_days,
)
init_llm_judge_logger(
    settings.llm_judge_log_path,
    retention_days=settings.llm_judge_log_retention_days,
)
init_local_fallback_logger(settings.local_judge_log_path)
init_local_parse_failure_logger(
    settings.local_judge_parse_failures_log_path,
    retention_days=settings.local_judge_parse_failures_retention_days,
)
init_local_fallback_metrics_logger(
    settings.local_judge_metrics_log_path,
    retention_days=settings.local_judge_metrics_retention_days,
)
init_local_fallback_attribution_logger(
    settings.local_judge_attribution_log_path,
    retention_days=settings.local_judge_attribution_retention_days,
)

# Global scheduler
scheduler: BackgroundScheduler = BackgroundScheduler()
poll_lock = threading.Lock()
initial_poll_status: Dict[str, Any] = {
    "scheduled": False,
    "running": False,
    "completed": False,
    "started_at": None,
    "finished_at": None,
    "last_error": None,
}
poll_status: Dict[str, Any] = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "last_error": None,
    "last_trigger": None,
}


def _run_poll_cycle_once(trigger_name: str) -> tuple[int, int]:
    if not poll_lock.acquire(blocking=False):
        raise RuntimeError("poll_already_running")

    poll_status["running"] = True
    poll_status["started_at"] = datetime.now().isoformat(timespec="seconds")
    poll_status["finished_at"] = None
    poll_status["last_error"] = None
    poll_status["last_trigger"] = trigger_name

    try:
        return run_poll_cycle()
    except Exception as exc:
        poll_status["last_error"] = str(exc)
        raise
    finally:
        poll_status["running"] = False
        poll_status["finished_at"] = datetime.now().isoformat(timespec="seconds")
        poll_lock.release()


def scheduled_poll_job():
    """Job that runs on schedule to poll for new articles."""
    try:
        logger.info("Running scheduled poll job")
        processed, duplicates = _run_poll_cycle_once("scheduled")
        logger.info(f"Scheduled job complete: {processed} processed, {duplicates} duplicates")
    except RuntimeError as exc:
        if str(exc) == "poll_already_running":
            logger.warning("Skipping scheduled poll job because another poll is already running")
            return
        logger.error(f"Scheduled poll job failed: {exc}")
    except Exception as e:
        logger.error(f"Scheduled poll job failed: {e}")


def initial_poll_job():
    """Run the initial catch-up poll without blocking FastAPI startup."""
    initial_poll_status["running"] = True
    initial_poll_status["completed"] = False
    initial_poll_status["started_at"] = datetime.now().isoformat(timespec="seconds")
    initial_poll_status["finished_at"] = None
    initial_poll_status["last_error"] = None

    try:
        logger.info("Running initial poll cycle in background")
        processed, duplicates = _run_poll_cycle_once("initial")
        logger.info(f"Initial poll complete: {processed} processed, {duplicates} duplicates")
    except RuntimeError as exc:
        initial_poll_status["last_error"] = str(exc)
        logger.warning(f"Initial poll skipped: {exc}")
    except Exception as e:
        initial_poll_status["last_error"] = str(e)
        logger.error(f"Initial poll failed: {e}")
    finally:
        initial_poll_status["running"] = False
        initial_poll_status["completed"] = True
        initial_poll_status["finished_at"] = datetime.now().isoformat(timespec="seconds")


def scheduled_local_fallback_job():
    """Process one eligible deferred local fallback item."""
    try:
        result = get_local_fallback_manager().process_queue()
        logger.debug(f"Local fallback queue check result: {result}")
    except Exception as exc:
        logger.error(f"Local fallback job failed: {exc}")


def scheduled_local_fallback_metrics_job():
    """Sample historical host metrics for local fallback tuning."""
    try:
        result = get_local_fallback_manager().sample_telemetry()
        logger.debug(f"Local fallback telemetry sample result: {result}")
    except Exception as exc:
        logger.error(f"Local fallback telemetry job failed: {exc}")


def scheduled_cleanup_job():
    """Job that runs daily to clean up old embeddings."""
    try:
        logger.info("Running scheduled cleanup job")
        
        cleanup_days = settings.lookback_days + 2
        processing_cleanup_days = processing_state_retention_days(
            candidate_lookback_days=settings.lookback_days,
            poll_lookback_hours=settings.poll_lookback_hours,
        )
        
        with get_db_context() as db:
            deleted = cleanup_old_embeddings(db, cleanup_days)
            processed_deleted = cleanup_old_processed_entries(db, processing_cleanup_days)
            logger.info(f"Cleanup job deleted {deleted} old embeddings")
            logger.info(
                f"Cleanup job deleted {processed_deleted} processing records older than "
                f"{processing_cleanup_days} days"
            )
            
            # Run vacuum analyze
            vacuum_analyze(db)
            logger.info("Vacuum analyze complete")
            
    except Exception as e:
        logger.error(f"Scheduled cleanup job failed: {e}")


def start_scheduler():
    """Start the background scheduler."""
    global scheduler
    
    if scheduler.running:
        logger.warning("Scheduler already running")
        return
    
    # Add poll job
    scheduler.add_job(
        scheduled_poll_job,
        trigger=IntervalTrigger(minutes=settings.poll_interval_minutes),
        id="poll_job",
        name="Poll for new articles",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )

    scheduler.add_job(
        initial_poll_job,
        trigger=DateTrigger(run_date=datetime.now() + timedelta(seconds=2)),
        id="initial_poll_job",
        name="Initial catch-up poll",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )

    scheduler.add_job(
        scheduled_local_fallback_job,
        trigger=IntervalTrigger(minutes=settings.local_judge_check_minutes),
        id="local_fallback_job",
        name="Process deferred local fallback queue",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        scheduled_local_fallback_metrics_job,
        trigger=IntervalTrigger(minutes=settings.local_judge_metrics_interval_minutes),
        id="local_fallback_metrics_job",
        name="Sample deferred local fallback host metrics",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    initial_poll_status["scheduled"] = True
    
    # Add cleanup job (runs daily at 3 AM)
    from apscheduler.triggers.cron import CronTrigger
    scheduler.add_job(
        scheduled_cleanup_job,
        trigger=CronTrigger(hour=3, minute=0),
        id="cleanup_job",
        name="Clean up old embeddings",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    
    scheduler.start()
    logger.info(
        f"Scheduler started with poll interval: {settings.poll_interval_minutes} minutes"
    )


def stop_scheduler():
    """Stop the background scheduler."""
    global scheduler
    
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    # Startup
    logger.info("Starting up deduper service")
    
    try:
        # Initialize database
        logger.info("Initializing database")
        init_database()
        logger.info("Database initialized")

        # Initialize deferred local fallback manager
        get_local_fallback_manager()
        
        # Start scheduler
        start_scheduler()

    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    
    logger.info("Startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down deduper service")
    stop_scheduler()
    logger.info("Shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="rrsssd - Really Smart RSS Deduplicator",
    description="Semantic deduplication service for Miniflux RSS feeds",
    version="1.0.0",
    lifespan=lifespan
)


class LocalFallbackEnqueueRequest(BaseModel):
    entry_id: int = Field(..., ge=1)
    candidate_entry_id: int = Field(..., ge=1)
    bi_score: float = Field(..., ge=0.0, le=1.0)
    article_a: str = Field(..., min_length=1)
    article_b: str = Field(..., min_length=1)
    candidate_title: str | None = None
    error_type: str = Field(default="http_429", min_length=1)
    error: str | None = None


def _public_settings() -> Dict[str, Any]:
    """Return effective runtime settings with secrets removed."""
    preferred_models = [
        part.strip() for part in settings.llm_judge_preferred_models.split(",") if part.strip()
    ]
    return {
        "miniflux_url": settings.miniflux_url,
        "bi_encoder_upper_threshold": settings.bi_encoder_upper_threshold,
        "bi_encoder_lower_threshold": settings.bi_encoder_lower_threshold,
        "llm_judge_enabled": settings.llm_judge_enabled,
        "llm_judge_url": settings.llm_judge_url,
        "llm_judge_models_url": settings.llm_judge_models_url,
        "llm_judge_preferred_models": preferred_models,
        "llm_judge_router_fallback_model": settings.llm_judge_router_fallback_model,
        "llm_judge_timeout_seconds": settings.llm_judge_timeout_seconds,
        "llm_judge_max_retries": settings.llm_judge_max_retries,
        "llm_judge_retry_backoff_seconds": settings.llm_judge_retry_backoff_seconds,
        "llm_judge_rate_limit_backoff_seconds": settings.llm_judge_rate_limit_backoff_seconds,
        "llm_judge_pool_refresh_minutes": settings.llm_judge_pool_refresh_minutes,
        "llm_judge_model_cooldown_minutes": settings.llm_judge_model_cooldown_minutes,
        "llm_judge_content_chars": settings.llm_judge_content_chars,
        "llm_judge_temperature": settings.llm_judge_temperature,
        "llm_judge_top_p": settings.llm_judge_top_p,
        "llm_judge_site_url": settings.llm_judge_site_url,
        "llm_judge_app_name": settings.llm_judge_app_name,
        "llm_judge_log_path": settings.llm_judge_log_path,
        "llm_judge_log_retention_days": settings.llm_judge_log_retention_days,
        "local_judge_enabled": settings.local_judge_enabled,
        "local_judge_url": settings.local_judge_url,
        "local_judge_timeout_seconds": settings.local_judge_timeout_seconds,
        "local_judge_queue_ttl_hours": settings.local_judge_queue_ttl_hours,
        "local_judge_cooldown_minutes": settings.local_judge_cooldown_minutes,
        "local_judge_daily_cap": settings.local_judge_daily_cap,
        "local_judge_check_minutes": settings.local_judge_check_minutes,
        "local_judge_temp_threshold_c": settings.local_judge_temp_threshold_c,
        "local_judge_load_threshold_1m": settings.local_judge_load_threshold_1m,
        "local_judge_queue_path": settings.local_judge_queue_path,
        "local_judge_log_path": settings.local_judge_log_path,
        "local_judge_parse_failures_log_path": settings.local_judge_parse_failures_log_path,
        "local_judge_parse_failures_retention_days": settings.local_judge_parse_failures_retention_days,
        "local_judge_metrics_log_path": settings.local_judge_metrics_log_path,
        "local_judge_metrics_retention_days": settings.local_judge_metrics_retention_days,
        "local_judge_metrics_interval_minutes": settings.local_judge_metrics_interval_minutes,
        "local_judge_attribution_log_path": settings.local_judge_attribution_log_path,
        "local_judge_attribution_retention_days": settings.local_judge_attribution_retention_days,
        "jellyfin_url": settings.jellyfin_url,
        "lookback_days": settings.lookback_days,
        "poll_interval_minutes": settings.poll_interval_minutes,
        "poll_lookback_hours": settings.poll_lookback_hours,
        "batch_size": settings.batch_size,
        "log_level": settings.log_level,
        "dedup_log_path": settings.dedup_log_path,
        "dedup_log_skipped_entries": settings.dedup_log_skipped_entries,
        "source_priority_mode": settings.source_priority_mode,
        "source_priority_feed_ids": settings.source_priority_feed_ids,
        "source_priority_log_path": settings.source_priority_log_path,
        "extraction_timeout": settings.extraction_timeout,
        "min_text_length": settings.min_text_length,
        "max_text_length": settings.max_text_length,
        "fetch_delay_ms": settings.fetch_delay_ms,
        "user_agent": settings.user_agent,
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "timezone": settings.timezone,
    }


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """
    Health check endpoint.
    Returns 200 only if all dependencies are healthy.
    """
    health_status = {
        "status": "healthy",
        "services": {}
    }
    
    # Check database
    try:
        with get_db_context() as db:
            stats = get_stats(db)
            health_status["services"]["database"] = {
                "status": "healthy",
                "stats": stats
            }
    except Exception as e:
        health_status["services"]["database"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "unhealthy"
    
    # Check Miniflux
    try:
        client = get_miniflux_client()
        if client.health_check():
            health_status["services"]["miniflux"] = {
                "status": "healthy"
            }
        else:
            health_status["services"]["miniflux"] = {
                "status": "unhealthy",
                "error": "Health check returned false"
            }
            health_status["status"] = "unhealthy"
    except Exception as e:
        health_status["services"]["miniflux"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "unhealthy"
    
    # Check scheduler
    health_status["services"]["scheduler"] = {
        "status": "healthy" if scheduler.running else "stopped",
        "running": scheduler.running
    }
    llm_runtime = get_llm_runtime_status()
    local_runtime = get_local_fallback_runtime_status()
    health_status["services"]["llm_judge"] = {
        "status": "enabled" if settings.llm_judge_enabled else "disabled",
        "router_fallback_model": settings.llm_judge_router_fallback_model,
        "preferred_models_configured": llm_runtime.get("preferred_models_configured"),
        "preferred_models_available": llm_runtime.get("preferred_models_available"),
        "discovered_free_models_count": llm_runtime.get("discovered_free_models_count"),
        "active_model_order": llm_runtime.get("active_model_order"),
        "cooled_down_models": llm_runtime.get("cooled_down_models"),
        "last_call_at": llm_runtime.get("last_call_at"),
        "last_success_at": llm_runtime.get("last_success_at"),
        "last_error_at": llm_runtime.get("last_error_at"),
        "last_error": llm_runtime.get("last_error"),
        "last_http_status": llm_runtime.get("last_http_status"),
        "last_model": llm_runtime.get("last_model"),
        "last_requested_model": llm_runtime.get("last_requested_model"),
        "last_pool_refresh_at": llm_runtime.get("last_pool_refresh_at"),
        "next_pool_refresh_at": llm_runtime.get("next_pool_refresh_at"),
        "last_pool_refresh_error": llm_runtime.get("last_pool_refresh_error"),
    }
    health_status["services"]["local_fallback"] = {
        "status": "enabled" if settings.local_judge_enabled else "disabled",
        "queue_pending": local_runtime.get("queue_pending"),
        "queue_pending_apply": local_runtime.get("queue_pending_apply"),
        "worker_running": local_runtime.get("worker_running"),
        "daily_attempts_used": local_runtime.get("daily_attempts_used"),
        "daily_attempts_limit": local_runtime.get("daily_attempts_limit"),
        "cooldown_until": local_runtime.get("cooldown_until"),
        "last_block_reason": local_runtime.get("last_block_reason"),
        "last_error": local_runtime.get("last_error"),
        "current_load_1m": local_runtime.get("current_load_1m"),
        "current_temp_c": local_runtime.get("current_temp_c"),
        "jellyfin_active_sessions": local_runtime.get("jellyfin_active_sessions"),
    }
    health_status["services"]["initial_poll"] = {
        "scheduled": initial_poll_status["scheduled"],
        "running": initial_poll_status["running"],
        "completed": initial_poll_status["completed"],
        "started_at": initial_poll_status["started_at"],
        "finished_at": initial_poll_status["finished_at"],
        "last_error": initial_poll_status["last_error"],
    }
    health_status["services"]["poll"] = dict(poll_status)

    if health_status["status"] != "healthy":
        raise HTTPException(status_code=503, detail=health_status)
    
    return health_status


@app.get("/config")
async def get_runtime_config() -> Dict[str, Any]:
    """Expose the effective non-secret runtime configuration."""
    return {
        "status": "success",
        "data": _public_settings(),
    }


@app.get("/stats")
async def get_statistics() -> Dict[str, Any]:
    """Get deduper statistics."""
    try:
        with get_db_context() as db:
            stats = get_stats(db)
            return {
                "status": "success",
                "data": {
                    "database": stats,
                    "runtime": get_runtime_metrics(),
                    "llm_judge": get_llm_runtime_status(),
                    "local_fallback": get_local_fallback_runtime_status(),
                    "local_fallback_telemetry": {
                        "enabled": bool(settings.local_judge_metrics_log_path),
                        "log_path": settings.local_judge_metrics_log_path,
                        "retention_days": settings.local_judge_metrics_retention_days,
                        "interval_minutes": settings.local_judge_metrics_interval_minutes,
                        "last_sample_at": get_local_fallback_runtime_status().get("telemetry_last_sample_at"),
                        "write_error_count": get_local_fallback_runtime_status().get("telemetry_write_error_count"),
                        "last_error": get_local_fallback_runtime_status().get("telemetry_last_error"),
                    },
                    "local_fallback_parse_failures": {
                        "enabled": bool(settings.local_judge_parse_failures_log_path),
                        "log_path": settings.local_judge_parse_failures_log_path,
                        "retention_days": settings.local_judge_parse_failures_retention_days,
                        "last_write_at": get_local_fallback_runtime_status().get("parse_failures_last_write_at"),
                        "write_error_count": get_local_fallback_runtime_status().get("parse_failures_write_error_count"),
                        "last_error": get_local_fallback_runtime_status().get("parse_failures_last_error"),
                    },
                    "local_fallback_attribution": {
                        "enabled": bool(settings.local_judge_attribution_log_path),
                        "log_path": settings.local_judge_attribution_log_path,
                        "retention_days": settings.local_judge_attribution_retention_days,
                        "interval_minutes": settings.local_judge_metrics_interval_minutes,
                        "last_sample_at": get_local_fallback_runtime_status().get("attribution_last_sample_at"),
                        "write_error_count": get_local_fallback_runtime_status().get("attribution_write_error_count"),
                        "last_error": get_local_fallback_runtime_status().get("attribution_last_error"),
                    },
                }
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.post("/poll")
async def trigger_poll() -> Dict[str, Any]:
    """Manually trigger a poll cycle."""
    try:
        processed, duplicates = _run_poll_cycle_once("manual")
        return {
            "status": "success",
            "data": {
                "processed": processed,
                "duplicates": duplicates
            }
        }
    except RuntimeError as exc:
        if str(exc) == "poll_already_running":
            raise HTTPException(status_code=409, detail="Poll already running")
        raise HTTPException(status_code=500, detail=f"Poll failed: {str(exc)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Poll failed: {str(e)}")


@app.post("/cleanup")
async def trigger_cleanup() -> Dict[str, Any]:
    """Manually trigger cleanup of old embeddings."""
    try:
        cleanup_days = settings.lookback_days + 2
        processing_cleanup_days = processing_state_retention_days(
            candidate_lookback_days=settings.lookback_days,
            poll_lookback_hours=settings.poll_lookback_hours,
        )
        
        with get_db_context() as db:
            deleted = cleanup_old_embeddings(db, cleanup_days)
            processed_deleted = cleanup_old_processed_entries(db, processing_cleanup_days)
            vacuum_analyze(db)
        
        return {
            "status": "success",
            "data": {
                "deleted": deleted,
                "processed_deleted": processed_deleted,
                "cleanup_days": cleanup_days,
                "processing_cleanup_days": processing_cleanup_days,
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")


@app.get("/local-fallback/queue")
async def get_local_fallback_queue() -> Dict[str, Any]:
    """Return the persisted local fallback queue snapshot."""
    try:
        return {
            "status": "success",
            "data": get_local_fallback_manager().get_queue_snapshot(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Local fallback queue read failed: {str(e)}")


@app.post("/local-fallback/run-once")
async def run_local_fallback_once() -> Dict[str, Any]:
    """Process at most one local fallback item immediately."""
    try:
        result = get_local_fallback_manager().process_queue()
        return {
            "status": "success",
            "data": result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Local fallback run failed: {str(e)}")


@app.post("/local-fallback/enqueue-test")
async def enqueue_local_fallback_test(request: LocalFallbackEnqueueRequest) -> Dict[str, Any]:
    """Inject a controlled queue item through the real local fallback enqueue path."""
    try:
        client = get_miniflux_client()
        entry = client.get_entry(request.entry_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Entry {request.entry_id} not found")

        candidate_title = request.candidate_title
        if candidate_title is None:
            candidate = client.get_entry(request.candidate_entry_id)
            candidate_title = candidate.title if candidate else None

        queued = get_local_fallback_manager().enqueue(
            entry=entry,
            candidate_entry_id=request.candidate_entry_id,
            candidate_title=candidate_title,
            bi_score=request.bi_score,
            article_a=request.article_a,
            article_b=request.article_b,
            error_type=request.error_type,
            error=request.error,
        )
        return {
            "status": "success",
            "data": {
                "queued": queued,
                "entry_id": request.entry_id,
                "candidate_entry_id": request.candidate_entry_id,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Local fallback enqueue failed: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with basic info."""
    return {
        "name": "rrsssd - Really Smart RSS Deduplicator",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "stats": "/stats",
            "poll": "/poll (POST)",
            "cleanup": "/cleanup (POST)",
            "local_fallback_queue": "/local-fallback/queue",
            "local_fallback_run_once": "/local-fallback/run-once (POST)",
            "local_fallback_enqueue_test": "/local-fallback/enqueue-test (POST)",
        }
    }


# Error handlers
@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    """Handle generic exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": str(exc)}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        log_level=settings.log_level
    )
