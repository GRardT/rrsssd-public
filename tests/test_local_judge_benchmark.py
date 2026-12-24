"""Unit tests for the local llama.cpp benchmark harness."""

import sys
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace


BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "local_judge"
sys.path.insert(0, str(BENCHMARK_DIR))

import benchmark


def request_args(**overrides):
    values = {
        "prompt_profile": "production",
        "reasoning_mode": "off",
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "min_p": None,
        "repeat_penalty": None,
        "presence_penalty": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class BenchmarkHarnessTests(unittest.TestCase):
    def test_production_prompt_preserves_system_role(self):
        messages = benchmark.build_messages("A", "B", prompt_profile="production")
        self.assertEqual([message["role"] for message in messages], ["system", "user"])

    def test_user_only_prompt_moves_instructions_to_user(self):
        messages = benchmark.build_messages("A", "B", prompt_profile="user-only")
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("You compare two news stories", messages[0]["content"])
        self.assertIn("Story A:\nA", messages[0]["content"])

    def test_request_has_no_output_token_budget(self):
        row = {"article_a": "A", "article_b": "B"}
        payload = benchmark.build_request_payload(
            row,
            request_args(
                reasoning_mode="on",
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
            ),
        )
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(payload["temperature"], 0.6)
        self.assertEqual(payload["min_p"], 0.0)

    def test_auto_reasoning_does_not_force_template_switch(self):
        row = {"article_a": "A", "article_b": "B"}
        payload = benchmark.build_request_payload(row, request_args(reasoning_mode="auto"))
        self.assertNotIn("chat_template_kwargs", payload)

    def test_screening_batches_are_balanced_and_non_overlapping(self):
        rows = [
            {"sample_id": f"d{index}", "reference_label": True}
            for index in range(35)
        ] + [
            {"sample_id": f"u{index}", "reference_label": False}
            for index in range(25)
        ]
        ordered = benchmark.screening_order(rows)
        seen = set()
        for batch_index in range(5):
            batch = ordered[batch_index * 10:(batch_index + 1) * 10]
            self.assertEqual(sum(row["reference_label"] is True for row in batch), 5)
            self.assertEqual(sum(row["reference_label"] is False for row in batch), 5)
            self.assertFalse(seen.intersection(row["sample_id"] for row in batch))
            seen.update(row["sample_id"] for row in batch)
        self.assertEqual(len({row["sample_id"] for row in ordered}), 60)

    def test_output_diagnostics_flags_obvious_repetition(self):
        repeated = "alpha beta gamma delta " * 30
        diagnostics = benchmark.output_diagnostics(repeated, None)
        self.assertTrue(diagnostics["likely_repetition_loop"])
        self.assertGreater(diagnostics["repeated_4gram_ratio"], 0.35)

    def test_short_valid_answer_is_not_a_loop(self):
        diagnostics = benchmark.output_diagnostics("yes", None)
        self.assertFalse(diagnostics["likely_repetition_loop"])
        self.assertEqual(diagnostics["yes_mentions"], 1)

    def test_mutating_binary_answer_churn_is_a_loop(self):
        varied = " ".join(
            f"section{index} maybe yes and perhaps no because detail{index} changes"
            for index in range(180)
        )
        diagnostics = benchmark.output_diagnostics(varied, None)
        self.assertTrue(diagnostics["excessive_answer_churn"])
        self.assertTrue(diagnostics["likely_repetition_loop"])

    def test_long_unresolved_binary_ramble_is_a_loop(self):
        ramble = " ".join(f"detail{index} remains ambiguous" for index in range(450))
        diagnostics = benchmark.output_diagnostics(ramble, None)
        self.assertTrue(diagnostics["binary_non_answer_ramble"])
        self.assertTrue(diagnostics["likely_repetition_loop"])

    def test_long_separate_reasoning_is_not_a_content_ramble(self):
        reasoning = " ".join(f"detail{index} remains ambiguous" for index in range(450))
        diagnostics = benchmark.output_diagnostics("yes", reasoning)
        self.assertFalse(diagnostics["binary_non_answer_ramble"])

    def test_streaming_response_is_reassembled_without_max_tokens(self):
        events = [
            b'data: {"id":"chat-1","model":"test","choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"id":"chat-1","choices":[{"delta":{"content":"yes"}}]}\n',
            b'data: {"id":"chat-1","choices":[{"delta":{},"finish_reason":"stop"}]}\n',
            b'data: {"id":"chat-1","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":1},'
            b'"timings":{"prompt_per_second":100.0,"predicted_per_second":20.0}}\n',
            b'data: [DONE]\n',
        ]

        class FakeResponse:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def __iter__(self):
                return iter(events)

        def fake_urlopen(request, timeout):
            payload = benchmark.json.loads(request.data.decode("utf-8"))
            self.assertNotIn("max_tokens", payload)
            self.assertTrue(payload["stream"])
            return FakeResponse()

        args = request_args(
            url="http://127.0.0.1:8082/v1/chat/completions",
            timeout=30,
        )
        row = {"article_a": "A", "article_b": "B"}
        with mock.patch.object(benchmark.urllib.request, "urlopen", side_effect=fake_urlopen):
            result = benchmark.run_request(row, args)
        self.assertEqual(result["answer"], "yes")
        self.assertTrue(result["parse_ok"])
        self.assertEqual(result["usage"]["prompt_tokens"], 12)
        self.assertEqual(result["termination_reason"], "model_stop")


if __name__ == "__main__":
    unittest.main()
