#!/usr/bin/env python3
"""
Focused tests for gray-zone LLM judgment semantics.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def load_deduplicator(settings, manager, judge_factory):
    modules = {}

    modules["sqlalchemy"] = types.ModuleType("sqlalchemy")
    modules["sqlalchemy.orm"] = types.ModuleType("sqlalchemy.orm")
    modules["sqlalchemy.orm"].Session = object

    modules["config"] = types.ModuleType("config")
    modules["config"].get_settings = lambda: settings

    modules["database"] = types.ModuleType("database")
    for name in (
        "get_db_context",
        "embedding_exists",
        "entry_processed",
        "mark_entry_processed",
        "lock_entry_processing",
        "find_exact_duplicate",
        "find_similar_articles",
        "store_embedding",
        "compute_content_hash",
        "get_article_content",
        "delete_embedding",
    ):
        setattr(modules["database"], name, lambda *args, **kwargs: None)

    modules["embedder"] = types.ModuleType("embedder")
    modules["embedder"].embed_text = lambda text: [0.0]
    modules["embedder"].get_embedder = lambda: object()

    modules["extractor"] = types.ModuleType("extractor")
    modules["extractor"].extract_article_text = lambda *args, **kwargs: ""
    modules["extractor"].generate_fallback_text = lambda title, content: content or title or ""
    modules["extractor"].rate_limited_extract = lambda url, content: content or ""

    modules["llm_judge"] = types.ModuleType("llm_judge")
    modules["llm_judge"].build_article_blob = (
        lambda title, content, chars: f"Title: {title or ''}\nContent: {(content or '')[:chars]}"
    )
    modules["llm_judge"].clean_text = lambda value: value or ""
    modules["llm_judge"].build_messages = lambda a, b: [{"role": "user", "content": a + b}]
    modules["llm_judge"].get_llm_judge = judge_factory

    modules["local_fallback"] = types.ModuleType("local_fallback")
    modules["local_fallback"].get_local_fallback_manager = lambda: manager

    modules["miniflux_client"] = types.ModuleType("miniflux_client")
    modules["miniflux_client"].Entry = SimpleNamespace
    modules["miniflux_client"].get_miniflux_client = lambda: object()

    modules["score_logger"] = types.ModuleType("score_logger")
    modules["score_logger"].log_article = lambda *args, **kwargs: None

    modules["source_priority"] = types.ModuleType("source_priority")
    modules["source_priority"].ACTION_WOULD_REPLACE_EXISTING = "would_replace_existing"
    modules["source_priority"].MODE_ENFORCE = "enforce"
    modules["source_priority"].audit_source_priority = lambda *args, **kwargs: None

    modules["thresholds"] = types.ModuleType("thresholds")
    modules["thresholds"].classify_score = (
        lambda score, lower, upper: "duplicate" if score >= upper else "unique" if score < lower else "gray_zone"
    )

    originals = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        path = Path(__file__).parents[1] / "deduper" / "deduplicator.py"
        spec = importlib.util.spec_from_file_location("deduplicator_semantics_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in originals.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class ManagerStub:
    def __init__(self, queued):
        self.queued = queued
        self.calls = []

    def enqueue(self, **kwargs):
        self.calls.append(kwargs)
        return self.queued


class JudgmentSemanticsTests(unittest.TestCase):
    def make_settings(self, llm_enabled=True):
        return SimpleNamespace(
            bi_encoder_lower_threshold=0.82,
            bi_encoder_upper_threshold=0.91,
            llm_judge_content_chars=1000,
            llm_judge_enabled=llm_enabled,
        )

    def make_entry(self):
        return SimpleNamespace(id=10, title="Entry", content="entry body", published_at=None)

    def make_candidate(self):
        article = SimpleNamespace(miniflux_entry_id=20, title="Candidate", feed_id=200)
        return [{"article": article, "bi_score": 0.86, "stored_content": "candidate body"}]

    def make_response(self, **overrides):
        fields = dict(
            answer="no", parse_ok=True, retry_used=False, latency_seconds=0.1,
            requested_model="model", model="model", attempt_count=1, api_calls=1,
            fallback_used=False, error_type=None, error=None, retry_count=0,
            router_api_calls=0, pool_api_calls=1, rate_limit_events=0,
        )
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def test_missing_gray_candidate_content_stays_unjudged_in_result_and_ledger(self):
        for content in (None, "", "   "):
            with self.subTest(content=content):
                manager = ManagerStub(queued=True)
                calls = []
                judge = SimpleNamespace(
                    judge_pair=lambda **kwargs: calls.append(kwargs) or self.make_response()
                )
                settings = self.make_settings()
                settings.lookback_days = 14
                module = load_deduplicator(settings, manager, lambda: judge)
                candidates = self.make_candidate()
                gray = SimpleNamespace(miniflux_entry_id=30, title="True top", feed_id=300)
                candidates.insert(0, {"article": gray, "bi_score": 0.88, "stored_content": content})
                module.find_similar_articles = lambda *args, **kwargs: [
                    (candidate["article"], candidate["bi_score"]) for candidate in candidates
                ]
                module.get_article_content = lambda db, entry_id: next(
                    candidate["stored_content"] for candidate in candidates
                    if candidate["article"].miniflux_entry_id == entry_id
                )
                records = []
                logs = []
                module.mark_entry_processed = lambda **kwargs: records.append(kwargs)
                module.log_article = lambda **kwargs: logs.append(kwargs)
                deduplicator = module.Deduplicator.__new__(module.Deduplicator)
                deduplicator._extract_text = lambda entry: ("entry body", "fallback")
                entry = self.make_entry()
                entry.feed_id = 100

                result = deduplicator.process_entry(entry, db=SimpleNamespace(rollback=lambda: None))

                self.assertEqual(result.judgment_status, "unjudged_fail_open")
                self.assertEqual(result.local_fallback_reason, "missing_candidate_content")
                self.assertEqual(result.top_match_id, 30)
                self.assertEqual(result.top_match_title, "True top")
                self.assertEqual(result.bi_encoder_score, 0.88)
                self.assertEqual(result.similarity_score, 0.88)
                self.assertEqual(records[0]["outcome"], "unjudged_fail_open")
                self.assertEqual(logs[0]["top_match_id"], 30)
                self.assertEqual(calls, [])
                self.assertEqual(manager.calls, [])

    def test_all_rejected_candidates_preserve_true_top_match(self):
        manager = ManagerStub(queued=False)
        judge = SimpleNamespace(judge_pair=lambda **kwargs: self.make_response())
        module = load_deduplicator(self.make_settings(), manager, lambda: judge)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        candidates = self.make_candidate()
        candidates.append({
            "article": SimpleNamespace(miniflux_entry_id=30, title="Lower", feed_id=300),
            "bi_score": 0.83, "stored_content": "lower body",
        })
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.86)

        deduplicator._resolve_with_llm(self.make_entry(), "entry body", candidates, result)

        self.assertEqual(result.judgment_status, "unique")
        self.assertEqual(result.top_match_id, 20)
        self.assertEqual(result.top_match_title, "Candidate")
        self.assertEqual(result.bi_encoder_score, 0.86)
        self.assertEqual(result.similarity_score, 0.86)

    def test_result_accumulates_work_over_evaluated_candidates(self):
        for final in ("accept", "reject", "failure"):
            with self.subTest(final=final):
                responses = iter([
                    self.make_response(
                        api_calls=2, attempt_count=2, latency_seconds=0.25,
                        retry_used=True, retry_count=1, fallback_used=True,
                    ),
                    self.make_response(
                        answer="yes" if final == "accept" else "no" if final == "reject" else None,
                        parse_ok=final != "failure", latency_seconds=0.5,
                        error_type="http_429" if final == "failure" else None,
                    ),
                ])
                judge = SimpleNamespace(judge_pair=lambda **kwargs: next(responses))
                module = load_deduplicator(self.make_settings(), ManagerStub(queued=True), lambda: judge)
                deduplicator = module.Deduplicator.__new__(module.Deduplicator)
                candidates = self.make_candidate()
                candidates[0]["bi_score"] = 0.88
                candidates.append({
                    "article": SimpleNamespace(miniflux_entry_id=30, title="Lower", feed_id=300),
                    "bi_score": 0.86, "stored_content": "lower body",
                })
                result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.88)
                module.runtime_metrics["_active"] = module._fresh_runtime_metrics()

                deduplicator._resolve_with_llm(self.make_entry(), "entry body", candidates, result)

                self.assertEqual(result.llm_api_calls, 3)
                self.assertEqual(result.llm_attempt_count, 3)
                self.assertEqual(result.llm_latency_seconds, 0.75)
                self.assertTrue(result.llm_retry_used)
                self.assertTrue(result.llm_fallback_used)
                self.assertEqual(result.llm_candidate_index, 2)
                self.assertEqual(module.runtime_metrics["_active"]["llm_calls"], 3)
                self.assertEqual(module.runtime_metrics["_active"]["llm_seconds"], 0.75)

    def test_openrouter_disabled_queues_local_without_calling_openrouter(self):
        manager = ManagerStub(queued=True)

        def fail_if_called():
            raise AssertionError("OpenRouter judge should not be instantiated")

        module = load_deduplicator(self.make_settings(llm_enabled=False), manager, fail_if_called)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.86)

        deduplicator._resolve_with_llm(
            self.make_entry(),
            "entry body",
            self.make_candidate(),
            result,
        )

        self.assertEqual(result.judgment_status, "deferred_local")
        self.assertEqual(result.judgment_route, "local_deferred")
        self.assertTrue(result.local_fallback_queued)
        self.assertEqual(result.local_fallback_reason, "openrouter_disabled")
        self.assertEqual(manager.calls[0]["error_type"], "openrouter_disabled")

    def test_openrouter_disabled_records_unjudged_when_local_enqueue_fails(self):
        manager = ManagerStub(queued=False)
        module = load_deduplicator(self.make_settings(llm_enabled=False), manager, lambda: object())
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.86)

        deduplicator._resolve_with_llm(
            self.make_entry(),
            "entry body",
            self.make_candidate(),
            result,
        )

        self.assertEqual(result.judgment_status, "unjudged_fail_open")
        self.assertEqual(result.judgment_route, "none")
        self.assertFalse(result.local_fallback_queued)

    def test_openrouter_reject_records_judged_unique(self):
        manager = ManagerStub(queued=False)
        response = SimpleNamespace(
            answer="no",
            parse_ok=True,
            retry_used=False,
            latency_seconds=0.1,
            requested_model="model",
            model="model",
            attempt_count=1,
            api_calls=1,
            fallback_used=False,
            error_type=None,
            error=None,
            retry_count=0,
            router_api_calls=0,
            pool_api_calls=1,
            rate_limit_events=0,
        )
        judge = SimpleNamespace(judge_pair=lambda **kwargs: response)
        module = load_deduplicator(self.make_settings(llm_enabled=True), manager, lambda: judge)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.86)

        deduplicator._resolve_with_llm(
            self.make_entry(),
            "entry body",
            self.make_candidate(),
            result,
        )

        self.assertEqual(result.decision_path, "llm_reject")
        self.assertEqual(result.judgment_status, "unique")
        self.assertEqual(result.judgment_route, "openrouter")

    def test_high_similarity_is_automatic_and_never_calls_llm(self):
        manager = ManagerStub(queued=False)

        def fail_if_called():
            raise AssertionError("LLM should not be called for the automatic high-score lane")

        module = load_deduplicator(self.make_settings(), manager, fail_if_called)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        candidate = self.make_candidate()
        candidate[0]["bi_score"] = 0.95
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.95)

        deduplicator._resolve_with_llm(self.make_entry(), "entry body", candidate, result)

        self.assertTrue(result.is_duplicate)
        self.assertEqual(result.decision_path, "bi_encoder_high")
        self.assertEqual(result.judgment_status, "duplicate")
        self.assertEqual(result.judgment_route, "bi_encoder")
        self.assertFalse(result.llm_judge_used)
        self.assertEqual(manager.calls, [])

    def test_nonretryable_openrouter_failure_records_unjudged(self):
        manager = ManagerStub(queued=False)
        response = SimpleNamespace(
            answer=None,
            parse_ok=False,
            retry_used=False,
            latency_seconds=0.1,
            requested_model="model",
            model=None,
            attempt_count=1,
            api_calls=1,
            fallback_used=False,
            error_type="http_4xx_nonretryable",
            error="bad request",
            retry_count=0,
            router_api_calls=0,
            pool_api_calls=1,
            rate_limit_events=0,
        )
        judge = SimpleNamespace(judge_pair=lambda **kwargs: response)
        module = load_deduplicator(self.make_settings(llm_enabled=True), manager, lambda: judge)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.86)

        deduplicator._resolve_with_llm(
            self.make_entry(),
            "entry body",
            self.make_candidate(),
            result,
        )

        self.assertEqual(result.decision_path, "llm_failure_unique")
        self.assertEqual(result.judgment_status, "unjudged_fail_open")
        self.assertEqual(result.judgment_route, "none")
        self.assertFalse(result.local_fallback_queued)
        self.assertEqual(result.local_fallback_reason, "http_4xx_nonretryable")

    def test_retryable_openrouter_failure_records_deferred_local(self):
        manager = ManagerStub(queued=True)
        response = SimpleNamespace(
            answer=None,
            parse_ok=False,
            retry_used=True,
            latency_seconds=0.1,
            requested_model="model",
            model=None,
            attempt_count=2,
            api_calls=2,
            fallback_used=False,
            error_type="http_429",
            error="rate limited",
            retry_count=1,
            router_api_calls=0,
            pool_api_calls=2,
            rate_limit_events=1,
        )
        judge = SimpleNamespace(judge_pair=lambda **kwargs: response)
        module = load_deduplicator(self.make_settings(llm_enabled=True), manager, lambda: judge)
        deduplicator = module.Deduplicator.__new__(module.Deduplicator)
        result = module.DedupResult(is_duplicate=False, entry_id=10, bi_encoder_score=0.86)

        deduplicator._resolve_with_llm(
            self.make_entry(),
            "entry body",
            self.make_candidate(),
            result,
        )

        self.assertEqual(result.decision_path, "llm_failure_unique")
        self.assertEqual(result.judgment_status, "deferred_local")
        self.assertEqual(result.judgment_route, "local_deferred")
        self.assertTrue(result.local_fallback_queued)
        self.assertEqual(result.local_fallback_reason, "http_429")


if __name__ == "__main__":
    unittest.main()
