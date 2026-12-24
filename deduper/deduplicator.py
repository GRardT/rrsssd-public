"""
Core deduplication logic for the deduper service.
Orchestrates text extraction, embedding, and duplicate detection.
"""

import logging
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from config import get_settings
from database import (
    get_db_context, embedding_exists, entry_processed, mark_entry_processed, find_exact_duplicate,
    find_similar_articles, store_embedding, compute_content_hash,
    get_article_content, delete_embedding, lock_entry_processing
)
from embedder import embed_text, get_embedder
from extractor import generate_fallback_text, rate_limited_extract
from llm_judge import build_article_blob, get_llm_judge
from local_fallback import get_local_fallback_manager
from miniflux_client import get_miniflux_client, Entry
from score_logger import log_article
from source_priority import ACTION_WOULD_REPLACE_EXISTING, MODE_ENFORCE, audit_source_priority
from thresholds import classify_score

# Get settings
settings = get_settings()

# Setup logging
logger = logging.getLogger(__name__)

JUDGMENT_NOT_REQUIRED = "not_required"
JUDGMENT_DUPLICATE = "duplicate"
JUDGMENT_UNIQUE = "unique"
JUDGMENT_DEFERRED_LOCAL = "deferred_local"
JUDGMENT_UNJUDGED_FAIL_OPEN = "unjudged_fail_open"
JUDGMENT_PROCESSING_ERROR = "processing_error"

ROUTE_NONE = "none"
ROUTE_EXACT_HASH = "exact_hash"
ROUTE_BI_ENCODER = "bi_encoder"
ROUTE_OPENROUTER = "openrouter"
ROUTE_LOCAL_DEFERRED = "local_deferred"




@dataclass
class DedupResult:
    """Result of deduplication check."""
    is_duplicate: bool
    entry_id: int
    matched_entry_id: Optional[int] = None
    matched_title: Optional[str] = None
    matched_feed_id: Optional[int] = None
    similarity_score: Optional[float] = None
    detection_method: Optional[str] = None
    action_taken: str = "none"
    top_match_id: Optional[int] = None
    top_match_title: Optional[str] = None
    extraction_chars: int = 0
    mode: str = "unknown"
    bi_encoder_score: Optional[float] = None
    decision_path: str = "unknown"
    decision_threshold: Optional[float] = None
    llm_judge_used: bool = False
    llm_answer: Optional[str] = None
    llm_parse_ok: Optional[bool] = None
    llm_retry_used: bool = False
    llm_latency_seconds: Optional[float] = None
    llm_requested_model: Optional[str] = None
    llm_model: Optional[str] = None
    llm_attempt_count: Optional[int] = None
    llm_api_calls: int = 0
    llm_fallback_used: bool = False
    llm_candidate_index: Optional[int] = None
    llm_candidate_count: Optional[int] = None
    llm_error_type: Optional[str] = None
    llm_error: Optional[str] = None
    judgment_status: str = "unknown"
    judgment_route: str = ROUTE_NONE
    local_fallback_queued: bool = False
    local_fallback_reason: Optional[str] = None


runtime_metrics: Dict[str, Any] = {
    "last_poll_started_at": None,
    "last_poll_finished_at": None,
    "last_poll_duration_seconds": None,
    "last_poll_processed": 0,
    "last_poll_failed": 0,
    "last_poll_skipped": 0,
    "last_poll_duplicates": 0,
    "last_poll_entries_fetched": 0,
    "last_poll_zone_a_duplicates": 0,
    "last_poll_stored_unique": 0,
    "last_poll_llm_duplicates": 0,
    "last_poll_llm_fail_open_uniques": 0,
    "last_poll_gray_zone_candidates": 0,
    "last_poll_gray_zone_batches": 0,
    "last_poll_gray_zone_seconds": 0.0,
    "last_poll_gray_zone_avg_seconds": 0.0,
    "last_poll_llm_calls": 0,
    "last_poll_llm_accepts": 0,
    "last_poll_llm_rejects": 0,
    "last_poll_llm_failures": 0,
    "last_poll_llm_retries": 0,
    "last_poll_llm_router_fallback_calls": 0,
    "last_poll_llm_rate_limits": 0,
    "last_poll_llm_pool_calls": 0,
    "last_poll_llm_seconds": 0.0,
    "last_poll_llm_avg_seconds": 0.0,
    "last_poll_llm_avg_candidates": 0.0,
    "last_poll_local_fallback_enqueued": 0,
    "last_poll_judgment_deferred_local": 0,
    "last_poll_unjudged_fail_open": 0,
    "last_poll_error": None,
}


def _fresh_runtime_metrics() -> Dict[str, Any]:
    return {
        "entries_fetched": 0,
        "zone_a_duplicates": 0,
        "stored_unique": 0,
        "llm_duplicates": 0,
        "llm_fail_open_uniques": 0,
        "gray_zone_candidates": 0,
        "gray_zone_batches": 0,
        "gray_zone_seconds": 0.0,
        "llm_calls": 0,
        "llm_accepts": 0,
        "llm_rejects": 0,
        "llm_failures": 0,
        "llm_retries": 0,
        "llm_router_fallback_calls": 0,
        "llm_rate_limits": 0,
        "llm_pool_calls": 0,
        "llm_seconds": 0.0,
        "llm_candidates_total": 0,
        "llm_judged_entries": 0,
        "local_fallback_enqueued": 0,
        "judgment_deferred_local": 0,
        "unjudged_fail_open": 0,
    }


def get_runtime_metrics() -> Dict[str, Any]:
    return deepcopy(runtime_metrics)


class Deduplicator:
    """
    Main deduplication orchestrator.
    Handles the full pipeline from entry processing to duplicate marking.
    """
    
    def __init__(self):
        """Initialize the deduplicator."""
        self.embedder = get_embedder()
        self.miniflux = get_miniflux_client()
        logger.info("Deduplicator initialized")
    
    def process_entry(
        self,
        entry: Entry,
        db: Optional[Session] = None
    ) -> DedupResult:
        """
        Process a single entry through the deduplication pipeline.
        
        Args:
            entry: Miniflux entry to process
            db: Database session (optional, will create if not provided)
            
        Returns:
            DedupResult with outcome information
        """
        result = DedupResult(
            is_duplicate=False,
            entry_id=entry.id,
        )
        
        # Use provided session or create new one
        should_close_db = db is None
        db = db or get_db_context()
        
        try:
            # Serialize same-entry work until the caller commits (or we close our session).
            # A crash before commit can still retry an external judgment.
            lock_entry_processing(db, entry.id)
            # Step 1: Check if already processed
            if embedding_exists(db, entry.id) or entry_processed(db, entry.id):
                logger.debug(f"Entry {entry.id} already processed, skipping")
                result.detection_method = "skipped_already_processed"
                result.decision_path = "skipped"
                result.mode = "skipped"
                result.judgment_status = JUDGMENT_NOT_REQUIRED
                result.judgment_route = ROUTE_NONE
                if settings.dedup_log_skipped_entries:
                    log_article(
                        entry_id=entry.id,
                        title=entry.title,
                        duplicate=False,
                        detection_method="skipped_already_processed",
                        decision_path="skipped",
                        top_match_id=None,
                        top_match_title=None,
                        score=0.0,
                        threshold=0.0,
                        extraction_chars=0,
                        mode="skipped",
                        bi_encoder_score=None,
                        judgment_status=JUDGMENT_NOT_REQUIRED,
                        judgment_route=ROUTE_NONE,
                    )
                return result
            
            # Step 2: Extract full text
            extracted_text, extraction_mode = self._extract_text(entry)
            exact_hash_allowed = self._can_use_exact_hash(extracted_text, extraction_mode)
            
            # Step 3: Check for exact hash match (fast path)
            exact_match = None
            if exact_hash_allowed:
                content_hash = compute_content_hash(extracted_text)
                exact_match = find_exact_duplicate(db, content_hash)
            else:
                logger.debug(
                    f"Skipping exact-hash check for entry {entry.id}: mode={extraction_mode}, "
                    f"chars={len(extracted_text)}"
                )
            
            if exact_match and exact_match.miniflux_entry_id != entry.id:
                logger.info(
                    f"Exact duplicate detected: entry {entry.id} matches {exact_match.miniflux_entry_id}"
                )
                result.is_duplicate = True
                result.matched_entry_id = exact_match.miniflux_entry_id
                result.matched_title = exact_match.title
                result.matched_feed_id = exact_match.feed_id
                result.similarity_score = 1.0
                result.detection_method = "exact_hash"
                result.top_match_id = exact_match.miniflux_entry_id
                result.top_match_title = exact_match.title
                result.extraction_chars = len(extracted_text)
                result.mode = extraction_mode
                result.bi_encoder_score = None
                result.decision_path = "exact_hash"
                result.decision_threshold = 1.0
                result.judgment_status = JUDGMENT_DUPLICATE
                result.judgment_route = ROUTE_EXACT_HASH
                
                self._finalize_duplicate_decision(
                    entry=entry,
                    result=result,
                    db=db,
                    embedding=None,
                    extracted_text=extracted_text,
                )
                
                log_article(
                    entry_id=entry.id,
                    title=entry.title,
                    duplicate=result.is_duplicate,
                    detection_method=result.detection_method,
                    decision_path=result.decision_path,
                    top_match_id=result.top_match_id,
                    top_match_title=result.top_match_title,
                    score=1.0,
                    threshold=1.0,
                    extraction_chars=result.extraction_chars,
                    mode=result.mode,
                    bi_encoder_score=None,
                    judgment_status=result.judgment_status,
                    judgment_route=result.judgment_route,
                )
                if should_close_db:
                    db.commit()
                return result
            
            # Step 4: Generate embedding
            formatted_input = f"Title: {entry.title}\nContent: {extracted_text[:1500]}"
            embedding = embed_text(formatted_input)

            # Step 5: Collect semantic candidates
            similar_articles = sorted(
                find_similar_articles(db, embedding, settings.lookback_days, limit=5),
                key=lambda candidate: candidate[1],
                reverse=True,
            )
            semantic_candidates = []
            top_match = None
            top_score = 0.0

            for article, similarity in similar_articles:
                if article.miniflux_entry_id == entry.id:
                    continue

                if similarity > top_score:
                    top_score = similarity
                    top_match = article

                stored_content = get_article_content(db, article.miniflux_entry_id)
                semantic_candidates.append(
                    {
                        "article": article,
                        "bi_score": float(similarity),
                        "stored_content": stored_content,
                    }
                )

            result.top_match_id = top_match.miniflux_entry_id if top_match else None
            result.top_match_title = top_match.title if top_match else None
            result.extraction_chars = len(extracted_text)
            result.mode = extraction_mode
            result.similarity_score = top_score
            result.bi_encoder_score = top_score if top_match else None

            self._resolve_with_llm(entry, extracted_text, semantic_candidates, result)

            if result.is_duplicate:
                self._finalize_duplicate_decision(
                    entry=entry,
                    result=result,
                    db=db,
                    embedding=embedding,
                    extracted_text=extracted_text,
                )
            else:
                # Step 6: Not a duplicate, store embedding
                store_embedding(
                    db=db,
                    miniflux_entry_id=entry.id,
                    feed_id=entry.feed_id,
                    embedding=embedding,
                    content=extracted_text,
                    title=entry.title
                )
                mark_entry_processed(
                    db=db,
                    miniflux_entry_id=entry.id,
                    outcome=(
                        "deferred"
                        if result.judgment_status == JUDGMENT_DEFERRED_LOCAL
                        else JUDGMENT_UNJUDGED_FAIL_OPEN
                        if result.judgment_status == JUDGMENT_UNJUDGED_FAIL_OPEN
                        else "unique"
                    ),
                    matched_entry_id=result.matched_entry_id,
                    decision_path=result.decision_path,
                )
                logger.debug(f"Stored embedding for entry {entry.id}")
            
            log_article(
                entry_id=entry.id,
                title=entry.title,
                duplicate=result.is_duplicate,
                detection_method=result.detection_method,
                decision_path=result.decision_path,
                top_match_id=result.top_match_id,
                top_match_title=result.top_match_title,
                score=self._decision_score(result),
                threshold=result.decision_threshold,
                extraction_chars=result.extraction_chars,
                mode=result.mode,
                bi_encoder_score=result.bi_encoder_score,
                llm_judge_used=result.llm_judge_used,
                llm_answer=result.llm_answer,
                llm_parse_ok=result.llm_parse_ok,
                llm_retry_used=result.llm_retry_used,
                llm_latency_seconds=result.llm_latency_seconds,
                llm_requested_model=result.llm_requested_model,
                llm_model=result.llm_model,
                llm_attempt_count=result.llm_attempt_count,
                llm_api_calls=result.llm_api_calls,
                llm_fallback_used=result.llm_fallback_used,
                llm_candidate_index=result.llm_candidate_index,
                llm_candidate_count=result.llm_candidate_count,
                llm_error_type=result.llm_error_type,
                llm_error=result.llm_error,
                judgment_status=result.judgment_status,
                judgment_route=result.judgment_route,
                local_fallback_queued=result.local_fallback_queued,
                local_fallback_reason=result.local_fallback_reason,
            )
            
            if should_close_db:
                db.commit()
            
        except Exception as e:
            if db is not None:
                db.rollback()
            logger.error(f"Error processing entry {entry.id}: {e}")
            result.judgment_status = JUDGMENT_PROCESSING_ERROR
            result.judgment_route = ROUTE_NONE
            result.detection_method = "processing_error"
            result.decision_path = "processing_error"
            result.llm_error_type = "processing_error"
            result.llm_error = str(e)
            log_article(
                entry_id=entry.id,
                title=entry.title,
                duplicate=False,
                detection_method=result.detection_method,
                decision_path=result.decision_path,
                top_match_id=result.top_match_id,
                top_match_title=result.top_match_title,
                score=self._decision_score(result),
                threshold=result.decision_threshold,
                extraction_chars=result.extraction_chars,
                mode=result.mode,
                bi_encoder_score=result.bi_encoder_score,
                llm_error_type=result.llm_error_type,
                llm_error=result.llm_error,
                judgment_status=result.judgment_status,
                judgment_route=result.judgment_route,
            )
            # Don't raise, just log and continue
        
        finally:
            if should_close_db:
                db.close()
        
        return result
    
    def process_batch(self, entries: List[Entry]) -> List[DedupResult]:
        """
        Process a batch of entries.
        
        Args:
            entries: List of entries to process
            
        Returns:
            List of DedupResults
        """
        results = []
        
        with get_db_context() as db:
            for i, entry in enumerate(entries):
                result = DedupResult(is_duplicate=False, entry_id=entry.id)
                try:
                    result = self.process_entry(entry, db)

                    # Skipped entries also hold a transaction-scoped processing lock.
                    if result.decision_path != "processing_error":
                        db.commit()
                        logger.debug(
                            f"Committed resolved entry {entry.id}: {i + 1}/{len(entries)}"
                        )

                    results.append(result)
                    
                except Exception as e:
                    db.rollback()
                    logger.error(f"Error in batch processing entry {entry.id}: {e}")
                    result.is_duplicate = False
                    result.judgment_status = JUDGMENT_PROCESSING_ERROR
                    result.judgment_route = ROUTE_NONE
                    result.detection_method = "processing_error"
                    result.decision_path = "processing_error"
                    result.llm_error_type = "processing_error"
                    result.llm_error = str(e)
                    results.append(result)
                    # Continue with next entry
        
        return results
    
    def _extract_text(self, entry: Entry) -> tuple:
        """
        Extract text from entry.
        
        Args:
            entry: Miniflux entry
            
        Returns:
            Tuple of (extracted_text, mode) where mode is "full" or "fallback"
        """
        extracted = rate_limited_extract(entry.url, entry.content)
        mode = "full"
        
        if len(extracted) < settings.min_text_length:
            logger.debug(
                f"Full extraction yielded {len(extracted)} chars, using fallback for entry {entry.id}"
            )
            extracted = generate_fallback_text(entry.title, entry.content)
            mode = "fallback"
        
        return extracted, mode

    def _can_use_exact_hash(self, extracted_text: str, extraction_mode: str) -> bool:
        """
        Exact-hash matching is only safe on trustworthy full-text extraction.
        """
        if extraction_mode != "full":
            return False
        if not extracted_text or not extracted_text.strip():
            return False
        return len(extracted_text) >= settings.min_text_length

    def _decision_score(self, result: DedupResult) -> float:
        """
        Return the score that should be compared against the logged decision threshold.
        """
        if result.bi_encoder_score is not None:
            return result.bi_encoder_score
        return result.similarity_score or 0.0

    def _set_duplicate_result(
        self,
        result: DedupResult,
        article,
        similarity_score: float,
        detection_method: str,
        decision_path: str,
        decision_threshold: Optional[float],
    ) -> None:
        result.is_duplicate = True
        result.matched_entry_id = article.miniflux_entry_id
        result.matched_title = article.title
        result.matched_feed_id = article.feed_id
        result.similarity_score = similarity_score
        result.detection_method = detection_method
        result.top_match_id = article.miniflux_entry_id
        result.top_match_title = article.title
        result.bi_encoder_score = similarity_score
        result.decision_path = decision_path
        result.decision_threshold = decision_threshold
        result.judgment_status = JUDGMENT_DUPLICATE
        result.judgment_route = ROUTE_OPENROUTER if decision_path == "llm_accept" else ROUTE_BI_ENCODER

    def _set_unique_result(
        self,
        result: DedupResult,
        decision_path: str,
        decision_threshold: Optional[float],
        detection_method: str,
        judgment_status: str = JUDGMENT_NOT_REQUIRED,
        judgment_route: str = ROUTE_BI_ENCODER,
    ) -> None:
        result.is_duplicate = False
        result.decision_path = decision_path
        result.decision_threshold = decision_threshold
        result.detection_method = detection_method
        result.judgment_status = judgment_status
        result.judgment_route = judgment_route

    def _audit_source_priority_decision(self, entry: Entry, result: DedupResult) -> Optional[Dict[str, object]]:
        """
        Record source-priority audit data without affecting duplicate handling.
        """
        try:
            return audit_source_priority(
                entry_id=entry.id,
                entry_title=entry.title,
                entry_feed_id=entry.feed_id,
                matched_entry_id=result.matched_entry_id,
                matched_title=result.matched_title,
                matched_feed_id=result.matched_feed_id,
                detection_method=result.detection_method,
                decision_path=result.decision_path,
                score=self._decision_score(result),
            )
        except Exception as exc:
            logger.warning(f"Source priority audit failed for entry {entry.id}: {exc}")
            return None

    def _finalize_duplicate_decision(
        self,
        entry: Entry,
        result: DedupResult,
        db: Session,
        embedding: Optional[List[float]],
        extracted_text: str,
    ) -> None:
        """
        Apply the already-made duplicate decision, optionally enforcing source priority.
        """
        priority_record = self._audit_source_priority_decision(entry, result)
        if (
            settings.source_priority_mode == MODE_ENFORCE
            and priority_record
            and priority_record.get("action") == ACTION_WOULD_REPLACE_EXISTING
        ):
            self._replace_lower_priority_match(
                entry=entry,
                result=result,
                db=db,
                embedding=embedding,
                extracted_text=extracted_text,
            )
            return

        self._mark_duplicate(entry.id, result)
        mark_entry_processed(
            db=db,
            miniflux_entry_id=entry.id,
            outcome="duplicate",
            matched_entry_id=result.matched_entry_id,
            decision_path=result.decision_path,
        )
        result.action_taken = "marked_read"

    def _replace_lower_priority_match(
        self,
        entry: Entry,
        result: DedupResult,
        db: Session,
        embedding: Optional[List[float]],
        extracted_text: str,
    ) -> None:
        """
        Keep the current higher-priority entry and retire the lower-priority match.
        """
        if result.matched_entry_id is None:
            raise ValueError("source priority replacement requires matched_entry_id")

        if embedding is None:
            formatted_input = f"Title: {entry.title}\nContent: {extracted_text[:1500]}"
            embedding = embed_text(formatted_input)

        # Deferred local judgments already have a searchable embedding.
        if not embedding_exists(db, entry.id):
            store_embedding(
                db=db,
                miniflux_entry_id=entry.id,
                feed_id=entry.feed_id,
                embedding=embedding,
                content=extracted_text,
                title=entry.title,
            )
        deleted = delete_embedding(db, result.matched_entry_id)

        lower_priority_result = DedupResult(
            is_duplicate=True,
            entry_id=result.matched_entry_id,
            matched_entry_id=entry.id,
            matched_title=entry.title,
            matched_feed_id=entry.feed_id,
            similarity_score=result.similarity_score,
            detection_method=result.detection_method,
        )
        self._mark_duplicate(result.matched_entry_id, lower_priority_result)

        mark_entry_processed(
            db=db,
            miniflux_entry_id=result.matched_entry_id,
            outcome="duplicate",
            matched_entry_id=entry.id,
            decision_path=result.decision_path,
        )

        logger.info(
            f"Source priority kept entry {entry.id} and marked lower-priority "
            f"match {result.matched_entry_id} as duplicate (deleted_embeddings={deleted})"
        )
        result.is_duplicate = False
        result.detection_method = "source_priority_replace"
        result.decision_path = "source_priority_replace"
        result.action_taken = "replaced_lower_priority_match"
        mark_entry_processed(
            db=db,
            miniflux_entry_id=entry.id,
            outcome="unique",
            matched_entry_id=result.matched_entry_id,
            decision_path=result.decision_path,
        )

    def _set_unjudged_result(
        self,
        result: DedupResult,
        article,
        bi_score: float,
        reason: str,
    ) -> None:
        result.is_duplicate = False
        result.top_match_id = article.miniflux_entry_id
        result.top_match_title = article.title
        result.similarity_score = bi_score
        result.bi_encoder_score = bi_score
        result.decision_path = "llm_failure_unique"
        result.decision_threshold = None
        result.detection_method = "llm_failure_unique"
        result.judgment_status = JUDGMENT_UNJUDGED_FAIL_OPEN
        result.judgment_route = ROUTE_NONE
        result.local_fallback_reason = reason

    def _mark_local_deferred(
        self,
        result: DedupResult,
        article,
        bi_score: float,
        reason: str,
        queued: bool,
    ) -> None:
        self._set_unjudged_result(result, article, bi_score, reason)
        result.local_fallback_queued = queued
        if queued:
            result.judgment_status = JUDGMENT_DEFERRED_LOCAL
            result.judgment_route = ROUTE_LOCAL_DEFERRED

    def _record_llm_call(self, response) -> None:
        active_metrics = runtime_metrics.get("_active")
        if active_metrics is None:
            return

        active_metrics["llm_calls"] += response.api_calls
        active_metrics["llm_seconds"] += response.latency_seconds
        active_metrics["llm_retries"] += response.retry_count
        active_metrics["llm_router_fallback_calls"] += response.router_api_calls
        active_metrics["llm_pool_calls"] += response.pool_api_calls
        active_metrics["llm_rate_limits"] += response.rate_limit_events

    def _record_llm_entry_outcome(self, outcome: str, candidates_evaluated: int) -> None:
        active_metrics = runtime_metrics.get("_active")
        if active_metrics is None:
            return

        active_metrics["llm_judged_entries"] += 1
        active_metrics["llm_candidates_total"] += candidates_evaluated
        if outcome == "accept":
            active_metrics["llm_accepts"] += 1
            active_metrics["llm_duplicates"] += 1
        elif outcome == "reject":
            active_metrics["llm_rejects"] += 1
        elif outcome == "failure":
            active_metrics["llm_failures"] += 1
            active_metrics["llm_fail_open_uniques"] += 1

    def _resolve_with_llm(
        self,
        entry: Entry,
        extracted_text: str,
        semantic_candidates: List[Dict[str, Any]],
        result: DedupResult,
    ) -> None:
        lower = settings.bi_encoder_lower_threshold
        upper = settings.bi_encoder_upper_threshold
        top_score = result.bi_encoder_score or 0.0
        top_match_article = semantic_candidates[0]["article"] if semantic_candidates else None

        top_score_band = classify_score(top_score, lower, upper)

        if top_match_article and top_score_band == "duplicate":
            logger.info(
                f"High-confidence semantic duplicate detected: entry {entry.id} '{entry.title[:50]}...' "
                f"matches {top_match_article.miniflux_entry_id} "
                f"'{top_match_article.title[:50] if top_match_article.title else ''}...' "
                f"(score: {top_score:.3f})"
            )
            self._set_duplicate_result(
                result=result,
                article=top_match_article,
                similarity_score=top_score,
                detection_method="bi_encoder_high",
                decision_path="bi_encoder_high",
                decision_threshold=upper,
            )
            return

        if top_score_band == "unique" or not semantic_candidates:
            self._set_unique_result(
                result=result,
                decision_path="stored_unique",
                decision_threshold=lower,
                detection_method="stored_unique",
            )
            return

        candidates_with_bands = [
            (candidate, classify_score(candidate["bi_score"], lower, upper))
            for candidate in semantic_candidates
        ]
        judge_candidates = [
            candidate
            for candidate, band in candidates_with_bands
            if band == "gray_zone"
        ]

        # A lower candidate's rejection (including deferred local rejection) cannot
        # settle an entry with another required comparison that lacks content.
        if any(not (candidate["stored_content"] or "").strip() for candidate in judge_candidates):
            self._set_unjudged_result(
                result=result,
                article=top_match_article,
                bi_score=top_score,
                reason="missing_candidate_content",
            )
            return

        active_metrics = runtime_metrics.get("_active")
        if active_metrics is not None and judge_candidates:
            gray_count = sum(1 for _, band in candidates_with_bands if band == "gray_zone")
            active_metrics["gray_zone_candidates"] += gray_count
            if gray_count:
                active_metrics["gray_zone_batches"] += 1

        if not judge_candidates:
            if top_match_article:
                self._set_unjudged_result(
                    result=result,
                    article=top_match_article,
                    bi_score=top_score,
                    reason="missing_candidate_content",
                )
            else:
                self._set_unique_result(
                    result=result,
                    decision_path="stored_unique",
                    decision_threshold=lower,
                    detection_method="stored_unique",
                )
            return

        article_a = build_article_blob(entry.title, extracted_text, settings.llm_judge_content_chars)
        if not settings.llm_judge_enabled:
            candidate = judge_candidates[0]
            article = candidate["article"]
            article_b = build_article_blob(article.title, candidate["stored_content"], settings.llm_judge_content_chars)
            queued = get_local_fallback_manager().enqueue(
                entry=entry,
                candidate_entry_id=article.miniflux_entry_id,
                candidate_title=article.title,
                bi_score=candidate["bi_score"],
                article_a=article_a,
                article_b=article_b,
                error_type="openrouter_disabled",
                error="LLM_JUDGE_ENABLED=false",
            )
            self._mark_local_deferred(
                result=result,
                article=article,
                bi_score=candidate["bi_score"],
                reason="openrouter_disabled",
                queued=queued,
            )
            result.llm_judge_used = False
            result.llm_candidate_count = len(judge_candidates)
            result.llm_candidate_index = 1
            result.llm_error_type = "openrouter_disabled"
            result.llm_error = "LLM_JUDGE_ENABLED=false"
            if queued and active_metrics is not None:
                active_metrics["local_fallback_enqueued"] += 1
            return

        judge = get_llm_judge()
        result.llm_judge_used = True
        result.llm_candidate_count = len(judge_candidates)

        for index, candidate in enumerate(judge_candidates, start=1):
            article = candidate["article"]
            article_b = build_article_blob(article.title, candidate["stored_content"], settings.llm_judge_content_chars)
            response = judge.judge_pair(
                entry_id=entry.id,
                candidate_entry_id=article.miniflux_entry_id,
                bi_score=candidate["bi_score"],
                article_a=article_a,
                article_b=article_b,
            )
            self._record_llm_call(response)
            if active_metrics is not None:
                active_metrics["gray_zone_seconds"] += response.latency_seconds
            result.llm_answer = response.answer
            result.llm_parse_ok = response.parse_ok
            result.llm_retry_used = result.llm_retry_used or response.retry_used
            result.llm_latency_seconds = (result.llm_latency_seconds or 0.0) + response.latency_seconds
            result.llm_requested_model = response.requested_model
            result.llm_model = response.model
            result.llm_attempt_count = (result.llm_attempt_count or 0) + response.attempt_count
            result.llm_api_calls += response.api_calls
            result.llm_fallback_used = result.llm_fallback_used or response.fallback_used
            result.llm_candidate_index = index
            result.llm_error_type = response.error_type
            result.llm_error = response.error

            if not response.parse_ok:
                queued = get_local_fallback_manager().enqueue(
                    entry=entry,
                    candidate_entry_id=article.miniflux_entry_id,
                    candidate_title=article.title,
                    bi_score=candidate["bi_score"],
                    article_a=article_a,
                    article_b=article_b,
                    error_type=response.error_type,
                    error=response.error,
                )
                self._mark_local_deferred(
                    result=result,
                    article=article,
                    bi_score=candidate["bi_score"],
                    reason=response.error_type or "openrouter_failure",
                    queued=queued,
                )
                if queued and active_metrics is not None:
                    active_metrics["local_fallback_enqueued"] += 1
                self._record_llm_entry_outcome("failure", index)
                return

            if response.answer == "yes":
                logger.info(
                    f"Semantic duplicate detected (LLM judge): entry {entry.id} '{entry.title[:50]}...' "
                    f"matches {article.miniflux_entry_id} '{article.title[:50] if article.title else ''}...' "
                    f"(bi: {candidate['bi_score']:.3f})"
                )
                self._set_duplicate_result(
                    result=result,
                    article=article,
                    similarity_score=candidate["bi_score"],
                    detection_method="llm_judge",
                    decision_path="llm_accept",
                    decision_threshold=None,
                )
                self._record_llm_entry_outcome("accept", index)
                return

        result.top_match_id = top_match_article.miniflux_entry_id
        result.top_match_title = top_match_article.title
        result.similarity_score = top_score
        result.bi_encoder_score = top_score
        result.decision_path = "llm_reject"
        result.decision_threshold = None
        result.detection_method = "llm_reject"
        result.judgment_status = JUDGMENT_UNIQUE
        result.judgment_route = ROUTE_OPENROUTER
        self._record_llm_entry_outcome("reject", len(judge_candidates))
    
    def _mark_duplicate(self, entry_id: int, result: DedupResult) -> None:
        """
        Mark an entry as a duplicate in Miniflux.
        
        Args:
            entry_id: Entry to mark
            result: DedupResult with match information
        """
        try:
            # Mark as read
            self.miniflux.mark_as_read(entry_id)
            
            # Add duplicate label for visibility
            try:
                self.miniflux.add_label(entry_id, "duplicate")
            except Exception as e:
                logger.warning(f"Failed to add duplicate label to entry {entry_id}: {e}")
            
            logger.info(
                f"Marked entry {entry_id} as duplicate (matched {result.matched_entry_id}, "
                f"score: {result.similarity_score:.3f})"
            )
            
        except Exception as e:
            logger.error(f"Failed to mark entry {entry_id} as duplicate: {e}")
            raise
    
    def run_poll_cycle(self) -> Tuple[int, int]:
        """
        Run a full polling cycle over the recent lookback window.
        
        Returns:
            Tuple of (processed_count, duplicate_count)
        """
        logger.info("Starting poll cycle")
        runtime_metrics["last_poll_started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        runtime_metrics["last_poll_finished_at"] = None
        runtime_metrics["last_poll_error"] = None
        runtime_metrics["_active"] = _fresh_runtime_metrics()
        started = time.perf_counter()
        processed = 0
        skipped = 0
        failed = 0
        duplicates = 0

        try:
            entries = self.miniflux.get_recent_entries(
                lookback_hours=settings.poll_lookback_hours,
                page_size=settings.batch_size,
            )
            runtime_metrics["_active"]["entries_fetched"] = len(entries)

            if not entries:
                logger.info("No recent entries to process")
                return 0, 0

            logger.info(
                f"Processing {len(entries)} entries from the last "
                f"{settings.poll_lookback_hours} hours"
            )

            results = self.process_batch(entries)
            skipped = sum(1 for r in results if r.decision_path == "skipped")
            failed = sum(1 for r in results if r.decision_path == "processing_error")
            processed = len(results) - skipped - failed
            duplicates = sum(
                1 for r in results if r.is_duplicate and r.decision_path not in {"skipped", "processing_error"}
            )
            active = runtime_metrics["_active"]
            active["zone_a_duplicates"] = sum(1 for r in results if r.decision_path == "bi_encoder_high")
            active["stored_unique"] = sum(1 for r in results if r.decision_path == "stored_unique")
            active["llm_duplicates"] = sum(1 for r in results if r.decision_path == "llm_accept")
            active["llm_fail_open_uniques"] = sum(1 for r in results if r.decision_path == "llm_failure_unique")
            active["judgment_deferred_local"] = sum(
                1 for r in results if r.judgment_status == JUDGMENT_DEFERRED_LOCAL
            )
            active["unjudged_fail_open"] = sum(
                1 for r in results if r.judgment_status == JUDGMENT_UNJUDGED_FAIL_OPEN
            )

            logger.info(
                f"Poll cycle complete: {processed} processed, {skipped} skipped, "
                f"{failed} failed, {duplicates} duplicates found"
            )

            return processed, duplicates
        except Exception as e:
            runtime_metrics["last_poll_error"] = str(e)
            raise
        finally:
            elapsed = time.perf_counter() - started
            active = runtime_metrics.pop("_active", _fresh_runtime_metrics())
            runtime_metrics["last_poll_finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            runtime_metrics["last_poll_duration_seconds"] = round(elapsed, 3)
            runtime_metrics["last_poll_processed"] = processed
            runtime_metrics["last_poll_failed"] = failed
            runtime_metrics["last_poll_skipped"] = skipped
            runtime_metrics["last_poll_duplicates"] = duplicates
            runtime_metrics["last_poll_entries_fetched"] = active["entries_fetched"]
            runtime_metrics["last_poll_zone_a_duplicates"] = active["zone_a_duplicates"]
            runtime_metrics["last_poll_stored_unique"] = active["stored_unique"]
            runtime_metrics["last_poll_llm_duplicates"] = active["llm_duplicates"]
            runtime_metrics["last_poll_llm_fail_open_uniques"] = active["llm_fail_open_uniques"]
            runtime_metrics["last_poll_gray_zone_candidates"] = active["gray_zone_candidates"]
            runtime_metrics["last_poll_gray_zone_batches"] = active["gray_zone_batches"]
            runtime_metrics["last_poll_gray_zone_seconds"] = round(active["gray_zone_seconds"], 3)
            runtime_metrics["last_poll_gray_zone_avg_seconds"] = round(
                active["gray_zone_seconds"] / active["gray_zone_batches"], 3
            ) if active["gray_zone_batches"] else 0.0
            runtime_metrics["last_poll_llm_calls"] = active["llm_calls"]
            runtime_metrics["last_poll_llm_accepts"] = active["llm_accepts"]
            runtime_metrics["last_poll_llm_rejects"] = active["llm_rejects"]
            runtime_metrics["last_poll_llm_failures"] = active["llm_failures"]
            runtime_metrics["last_poll_llm_retries"] = active["llm_retries"]
            runtime_metrics["last_poll_llm_router_fallback_calls"] = active["llm_router_fallback_calls"]
            runtime_metrics["last_poll_llm_rate_limits"] = active["llm_rate_limits"]
            runtime_metrics["last_poll_llm_pool_calls"] = active["llm_pool_calls"]
            runtime_metrics["last_poll_llm_seconds"] = round(active["llm_seconds"], 3)
            runtime_metrics["last_poll_llm_avg_seconds"] = round(
                active["llm_seconds"] / active["llm_judged_entries"], 3
            ) if active["llm_judged_entries"] else 0.0
            runtime_metrics["last_poll_llm_avg_candidates"] = round(
                active["llm_candidates_total"] / active["llm_judged_entries"], 3
            ) if active["llm_judged_entries"] else 0.0
            runtime_metrics["last_poll_local_fallback_enqueued"] = active["local_fallback_enqueued"]
            runtime_metrics["last_poll_judgment_deferred_local"] = active["judgment_deferred_local"]
            runtime_metrics["last_poll_unjudged_fail_open"] = active["unjudged_fail_open"]


# Global deduplicator instance
_deduplicator: Optional[Deduplicator] = None


def get_deduplicator() -> Deduplicator:
    """
    Get or create the global deduplicator instance.
    
    Returns:
        Deduplicator instance
    """
    global _deduplicator
    if _deduplicator is None:
        _deduplicator = Deduplicator()
    return _deduplicator


def process_entry(entry: Entry) -> DedupResult:
    """
    Convenience function to process a single entry.
    
    Args:
        entry: Entry to process
        
    Returns:
        DedupResult
    """
    return get_deduplicator().process_entry(entry)


def run_poll_cycle() -> Tuple[int, int]:
    """
    Convenience function to run a poll cycle.
    
    Returns:
        Tuple of (processed_count, duplicate_count)
    """
    return get_deduplicator().run_poll_cycle()
