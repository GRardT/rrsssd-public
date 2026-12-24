#!/usr/bin/env python3
"""Benchmark a local llama.cpp judge with real rrsssd article pairs."""

import argparse
import json
import math
import random
import re
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

from system_monitor import SystemMonitor, summarize_samples


DEFAULT_INPUT = Path("var/benchmarks/local_judge/corpus.jsonl")
DEFAULT_URL = "http://127.0.0.1:8082/v1/chat/completions"
SCREENING_SEED = 20260721
SAMPLING_ARGUMENTS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "repeat_penalty": "repeat_penalty",
    "presence_penalty": "presence_penalty",
}


def build_messages(
    article_a: str,
    article_b: str,
    prompt_profile: str = "production",
) -> List[Dict[str, str]]:
    """Build the production prompt or a narrowly scoped model-native variant."""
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
    if prompt_profile == "production":
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_profile == "user-only":
        return [{"role": "user", "content": f"{system}\n\n{user}"}]
    raise ValueError(f"Unknown prompt profile: {prompt_profile}")


def parse_llm_answer(content: str) -> Optional[str]:
    """Mirror the live deduper parser so parse-rate measurements are realistic."""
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
        if line.startswith("final:") or line.startswith("answer:"):
            value = line.split(":", 1)[1].strip().strip(" \t\r\n*`_\"'.,:;!?()[]{}<>")
            if value in {"yes", "no"}:
                return value
    match = re.search(r"\b(yes|no)\b\s*$", normalized)
    if match:
        return match.group(1)
    trailing_match = re.search(r"\b(yes|no)\b(?:[\s*`_\"'.,:;!?()\[\]{}<>-]*)$", normalized)
    return trailing_match.group(1) if trailing_match else None


def load_rows(path: Path) -> List[Dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def screening_order(rows: List[Dict], seed: int = SCREENING_SEED) -> List[Dict]:
    """Return a deterministic label-balanced order for staged screening."""
    duplicates = [row for row in rows if row.get("reference_label") is True]
    unique = [row for row in rows if row.get("reference_label") is False]
    random.Random(seed).shuffle(duplicates)
    random.Random(seed + 1).shuffle(unique)
    ordered: List[Dict] = []
    while duplicates or unique:
        if duplicates:
            ordered.append(duplicates.pop())
        if unique:
            ordered.append(unique.pop())
    return ordered


def select_corpus(rows: List[Dict], args) -> Tuple[List[Dict], Dict]:
    """Select either the original corpus prefix or one deterministic batch."""
    if args.batch is not None:
        ordered = screening_order(rows, seed=args.screening_seed)
        start = (args.batch - 1) * args.batch_size
        selected = ordered[start:start + args.batch_size]
        return selected, {
            "method": "deterministic_label_balanced_batch",
            "batch": args.batch,
            "batch_size": args.batch_size,
            "start_offset": start,
            "seed": args.screening_seed,
        }
    selected = rows[:args.limit] if args.limit else rows
    return selected, {
        "method": "original_order_prefix" if args.limit else "full_corpus",
        "limit": args.limit or None,
    }


def reasoning_template_kwargs(reasoning_mode: str) -> Optional[Dict[str, bool]]:
    """Map the benchmark mode to llama.cpp's request-level template control."""
    if reasoning_mode == "on":
        return {"enable_thinking": True}
    if reasoning_mode == "off":
        return {"enable_thinking": False}
    return None


def request_profile(args) -> Dict:
    """Return the exact per-request controls used for this run."""
    sampling = {
        payload_name: getattr(args, argument_name)
        for argument_name, payload_name in SAMPLING_ARGUMENTS.items()
        if getattr(args, argument_name) is not None
    }
    return {
        "configuration_label": args.configuration_label,
        "model_id": args.model_id,
        "quant": args.quant,
        "prompt_profile": args.prompt_profile,
        "reasoning_mode": args.reasoning_mode,
        "reasoning_support": args.reasoning_support,
        "context_size": args.context_size,
        "sampling": sampling,
        "max_tokens": None,
    }


def request_json(url: str, payload: Optional[Dict], timeout: int) -> Tuple[int, Dict]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            error_payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            error_payload = {"raw": body}
        return exc.code, error_payload


def server_metadata(chat_url: str) -> Dict:
    parts = urlsplit(chat_url)
    base = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    metadata: Dict = {"chat_url": chat_url}
    for name, path in (("health", "/health"), ("models", "/v1/models"), ("props", "/props")):
        try:
            status, payload = request_json(base + path, payload=None, timeout=10)
            metadata[name] = {"http_status": status, "payload": payload}
        except Exception as exc:
            metadata[name] = {"error": str(exc)}
    return metadata


def output_diagnostics(content: str, reasoning_content: Optional[str]) -> Dict:
    """Collect parser-independent signals for later semantic review."""
    raw_reasoning = reasoning_content or ""
    combined = f"{raw_reasoning}\n{content}".strip()
    words = re.findall(r"\b\w+\b", combined.lower())
    repeated_ngram_ratio = 0.0
    if len(words) >= 40:
        ngrams = [tuple(words[index:index + 4]) for index in range(len(words) - 3)]
        repeated = len(ngrams) - len(set(ngrams))
        repeated_ngram_ratio = repeated / len(ngrams) if ngrams else 0.0
    nonempty_lines = [line.strip() for line in combined.splitlines() if line.strip()]
    repeated_line_count = len(nonempty_lines) - len(set(nonempty_lines))
    yes_mentions = len(re.findall(r"\byes\b", combined.lower()))
    no_mentions = len(re.findall(r"\bno\b", combined.lower()))
    excessive_answer_churn = len(words) >= 1200 and yes_mentions + no_mentions >= 20
    binary_non_answer_ramble = (
        not raw_reasoning
        and len(words) >= 1200
        and parse_llm_answer(content) is None
    )
    likely_loop = (
        repeated_ngram_ratio >= 0.35
        or repeated_line_count >= 4
        or excessive_answer_churn
        or binary_non_answer_ramble
    )
    return {
        "content_characters": len(content),
        "reasoning_characters": len(raw_reasoning),
        "combined_words": len(words),
        "yes_mentions": yes_mentions,
        "no_mentions": no_mentions,
        "repeated_4gram_ratio": round(repeated_ngram_ratio, 6),
        "repeated_line_count": repeated_line_count,
        "excessive_answer_churn": excessive_answer_churn,
        "binary_non_answer_ramble": binary_non_answer_ramble,
        "likely_repetition_loop": likely_loop,
    }


def build_request_payload(row: Dict, args) -> Dict:
    """Build an auditable request without imposing an output-token budget."""
    payload: Dict = {
        "messages": build_messages(
            row["article_a"],
            row["article_b"],
            prompt_profile=args.prompt_profile,
        ),
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
    }
    template_kwargs = reasoning_template_kwargs(args.reasoning_mode)
    if template_kwargs is not None:
        payload["chat_template_kwargs"] = template_kwargs
    for argument_name, payload_name in SAMPLING_ARGUMENTS.items():
        value = getattr(args, argument_name)
        if value is not None:
            payload[payload_name] = value
    return payload


def request_reasoning_end(chat_url: str, completion_id: str, model: Optional[str]) -> Dict:
    """Ask current llama.cpp to end a detected looping reasoning block."""
    parts = urlsplit(chat_url)
    url = urlunsplit((parts.scheme, parts.netloc, "/v1/chat/completions/control", "", ""))
    payload: Dict = {"id": completion_id, "action": "reasoning_end"}
    if model:
        payload["model"] = model
    try:
        status, response = request_json(url, payload=payload, timeout=10)
        return {"http_status": status, "response": response}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def parse_sse_data(line: bytes) -> Optional[Dict]:
    """Parse one llama.cpp SSE data line, ignoring comments and terminators."""
    decoded = line.decode("utf-8", errors="replace").strip()
    if not decoded.startswith("data:"):
        return None
    data = decoded[5:].strip()
    if not data or data == "[DONE]":
        return None
    return json.loads(data)


def run_request(row: Dict, args) -> Dict:
    payload = build_request_payload(row, args)
    if args.reasoning_mode != "off":
        payload["reasoning_control"] = True
    started_epoch = time.time()
    started_perf = time.perf_counter()
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    completion_id: Optional[str] = None
    model: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Dict = {}
    timings: Dict = {}
    control_event: Optional[Dict] = None
    termination_reason = "model_stop"
    try:
        request = urllib.request.Request(
            args.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            http_status = response.status
            for line in response:
                elapsed = time.perf_counter() - started_perf
                if elapsed >= args.timeout:
                    termination_reason = "watchdog_timeout"
                    break
                event = parse_sse_data(line)
                if event is None:
                    continue
                completion_id = event.get("id") or completion_id
                model = event.get("model") or model
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("timings"):
                    timings = event["timings"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                content_delta = delta.get("content")
                reasoning_delta = delta.get("reasoning_content")
                if isinstance(content_delta, str):
                    content_parts.append(content_delta)
                if isinstance(reasoning_delta, str):
                    reasoning_parts.append(reasoning_delta)

                content = "".join(content_parts)
                reasoning_content = "".join(reasoning_parts)
                if control_event is None and len(reasoning_content) >= 500:
                    diagnostics = output_diagnostics("", reasoning_content)
                    if diagnostics["likely_repetition_loop"]:
                        if completion_id:
                            control_event = request_reasoning_end(args.url, completion_id, model)
                        else:
                            control_event = {"error": "missing completion id"}
                        control_event["trigger"] = diagnostics
                        if control_event.get("response", {}).get("success"):
                            termination_reason = "loop_reasoning_end_requested"
                        else:
                            termination_reason = "repetition_loop_abort"
                            break
                if len(content) >= 500:
                    diagnostics = output_diagnostics(content, None)
                    if diagnostics["likely_repetition_loop"]:
                        termination_reason = "repetition_loop_abort"
                        break

        elapsed = time.perf_counter() - started_perf
        content = "".join(content_parts)
        reasoning_content = "".join(reasoning_parts) or None
        answer = parse_llm_answer(content)
        return {
            "started_at_epoch": started_epoch,
            "finished_at_epoch": time.time(),
            "latency_seconds": round(elapsed, 6),
            "http_status": http_status,
            "error": None,
            "raw_output": content,
            "reasoning_content": reasoning_content,
            "output_diagnostics": output_diagnostics(content, reasoning_content),
            "loop_control_event": control_event,
            "answer": answer,
            "parse_ok": answer in {"yes", "no"},
            "semantic_review_needed": answer not in {"yes", "no"} and bool(content or reasoning_content),
            "predicted_duplicate": answer == "yes" if answer in {"yes", "no"} else None,
            "finish_reason": finish_reason,
            "termination_reason": termination_reason,
            "model": model,
            "usage": usage,
            "timings": timings,
        }
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started_perf
        body = exc.read().decode("utf-8", errors="replace")
        try:
            error = json.loads(body) if body else {}
        except json.JSONDecodeError:
            error = {"raw": body}
        return {
            "started_at_epoch": started_epoch,
            "finished_at_epoch": time.time(),
            "latency_seconds": round(elapsed, 6),
            "http_status": exc.code,
            "error": error,
            "termination_reason": "http_error",
            "parse_ok": False,
            "semantic_review_needed": False,
            "answer": None,
            "predicted_duplicate": None,
        }
    except Exception as exc:
        is_timeout = isinstance(exc, (TimeoutError, socket.timeout))
        if isinstance(exc, urllib.error.URLError):
            is_timeout = is_timeout or isinstance(exc.reason, (TimeoutError, socket.timeout))
        return {
            "started_at_epoch": started_epoch,
            "finished_at_epoch": time.time(),
            "latency_seconds": round(time.perf_counter() - started_perf, 6),
            "http_status": None,
            "error": f"{type(exc).__name__}: {exc}",
            "termination_reason": "watchdog_timeout" if is_timeout else "request_error",
            "parse_ok": False,
            "semantic_review_needed": False,
            "answer": None,
            "predicted_duplicate": None,
        }


def input_token_preflight(rows: List[Dict], args) -> Dict:
    """Count templated input tokens with the loaded model before generation."""
    parts = urlsplit(args.url)
    url = urlunsplit((parts.scheme, parts.netloc, "/v1/chat/completions/input_tokens", "", ""))
    counts: List[int] = []
    errors: List[Dict] = []
    for row in rows:
        payload = build_request_payload(row, args)
        payload.pop("stream", None)
        payload.pop("stream_options", None)
        payload.pop("timings_per_token", None)
        try:
            status, response = request_json(url, payload=payload, timeout=30)
            count = response.get("input_tokens") if status == 200 else None
            if isinstance(count, int):
                counts.append(count)
            else:
                errors.append({"sample_id": row["sample_id"], "http_status": status, "response": response})
        except Exception as exc:
            errors.append({"sample_id": row["sample_id"], "error": f"{type(exc).__name__}: {exc}"})
    result = {
        "endpoint": url,
        "attempted": len(rows),
        "counted": len(counts),
        "errors": errors,
        "input_tokens": metric_stats([float(value) for value in counts]),
    }
    if args.context_size is not None and counts:
        maximum = max(counts)
        result["configured_context_size"] = args.context_size
        result["minimum_generation_headroom"] = args.context_size - maximum
        if maximum >= args.context_size:
            raise RuntimeError(
                f"Largest prompt uses {maximum} tokens but configured context is {args.context_size}"
            )
    return result


def wait_for_safe_start(monitor: SystemMonitor, args) -> Dict:
    started = time.monotonic()
    while True:
        sample = monitor.latest() or {}
        temperature = sample.get("package_temp_c")
        load_1m = sample.get("load_1m")
        temperature_ok = args.max_start_temp is None or temperature is None or temperature <= args.max_start_temp
        load_ok = args.max_start_load is None or load_1m is None or load_1m <= args.max_start_load
        if temperature_ok and load_ok:
            return {
                "cooldown_seconds": time.monotonic() - started,
                "package_temp_c": temperature,
                "load_1m": load_1m,
                "cpu_busy_percent": sample.get("cpu_busy_percent"),
            }
        elapsed = time.monotonic() - started
        if elapsed >= args.cooldown_timeout:
            raise RuntimeError(
                "Timed out waiting for safe benchmark start: "
                f"temp={temperature}C load_1m={load_1m} "
                f"limits={args.max_start_temp}C/{args.max_start_load}"
            )
        load_display = f"{load_1m:.2f}" if load_1m is not None else "unknown"
        print(
            f"Cooling before next request: temp={temperature}C load_1m={load_display} "
            f"elapsed={elapsed:.0f}s",
            flush=True,
        )
        time.sleep(min(5.0, args.monitor_interval * 10))


def percentile(values: List[float], percent: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def metric_stats(values: List[float]) -> Dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 6),
        "p50": round(percentile(values, 0.50) or 0.0, 6),
        "p95": round(percentile(values, 0.95) or 0.0, 6),
        "max": round(max(values), 6),
    }


def summarize_results(rows: List[Dict], run_metadata: Optional[Dict] = None) -> Dict:
    tp = fp = tn = fn = 0
    parsed = errors = 0
    for row in rows:
        predicted = row.get("predicted_duplicate")
        expected = row.get("reference_label")
        if row.get("error") is not None:
            errors += 1
        if predicted is None:
            continue
        parsed += 1
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1
        else:
            tn += 1
    attempted = len(rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / parsed if parsed else 0.0
    effective_accuracy = (tp + tn) / attempted if attempted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    latencies = [float(row["latency_seconds"]) for row in rows if row.get("latency_seconds") is not None]
    prompt_rates = [
        float(row["timings"]["prompt_per_second"])
        for row in rows
        if row.get("timings", {}).get("prompt_per_second") is not None
    ]
    generation_rates = [
        float(row["timings"]["predicted_per_second"])
        for row in rows
        if row.get("timings", {}).get("predicted_per_second") is not None
    ]
    prompt_tokens = [
        float(row["usage"]["prompt_tokens"])
        for row in rows
        if row.get("usage", {}).get("prompt_tokens") is not None
    ]
    completion_tokens = [
        float(row["usage"]["completion_tokens"])
        for row in rows
        if row.get("usage", {}).get("completion_tokens") is not None
    ]
    reasoning_tokens = [
        float(row["usage"]["completion_tokens_details"]["reasoning_tokens"])
        for row in rows
        if row.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens") is not None
    ]
    output_characters = [
        float(row["output_diagnostics"]["content_characters"])
        for row in rows
        if row.get("output_diagnostics", {}).get("content_characters") is not None
    ]
    review_needed = sum(bool(row.get("semantic_review_needed")) for row in rows)
    likely_loops = sum(
        bool(row.get("output_diagnostics", {}).get("likely_repetition_loop"))
        for row in rows
    )
    watchdog_timeouts = sum(row.get("termination_reason") == "watchdog_timeout" for row in rows)
    summary = {
        "attempted": attempted,
        "parsed": parsed,
        "parse_rate": round(parsed / attempted, 6) if attempted else 0.0,
        "request_errors": errors,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy_parsed": round(accuracy, 6),
        "effective_accuracy": round(effective_accuracy, 6),
        "precision_duplicate": round(precision, 6),
        "recall_duplicate": round(recall, 6),
        "specificity_unique": round(specificity, 6),
        "balanced_accuracy": round((recall + specificity) / 2.0, 6),
        "f1_duplicate": round(f1, 6),
        "latency_seconds": metric_stats(latencies),
        "prompt_tokens_per_second": metric_stats(prompt_rates),
        "generation_tokens_per_second": metric_stats(generation_rates),
        "prompt_tokens": metric_stats(prompt_tokens),
        "completion_tokens": metric_stats(completion_tokens),
        "reasoning_tokens": metric_stats(reasoning_tokens),
        "output_characters": metric_stats(output_characters),
        "semantic_review_needed": review_needed,
        "likely_repetition_loops": likely_loops,
        "watchdog_timeouts": watchdog_timeouts,
    }
    if run_metadata is not None:
        summary["run"] = run_metadata
    return summary


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def summary_path_for(results_path: Path) -> Path:
    return results_path.with_name(results_path.stem + ".summary.json")


def run_benchmark(args) -> int:
    all_rows = load_rows(args.input)
    corpus, corpus_selection = select_corpus(all_rows, args)
    if not corpus:
        raise RuntimeError("Selected benchmark batch is empty")
    if any(row.get("label_status") != "reviewed" or row.get("reference_label") is None for row in corpus):
        raise RuntimeError("Every benchmark row must have a reviewed reference_label")

    profile = request_profile(args)
    server = server_metadata(args.url)
    preflight = input_token_preflight(corpus, args) if not args.skip_token_preflight else {"skipped": True}
    metadata = {
        "run_id": str(uuid.uuid4()),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": str(args.input),
        "corpus_total_pairs": len(all_rows),
        "input_pairs": len(corpus),
        "corpus_selection": corpus_selection,
        "repeats": args.repeats,
        "warmup_requests": args.warmup,
        "timeout_seconds": args.timeout,
        "request_profile": profile,
        "input_token_preflight": preflight,
        "monitor_interval_seconds": args.monitor_interval,
        "max_start_temp_c": args.max_start_temp,
        "max_start_load_1m": args.max_start_load,
        "cooldown_timeout_seconds": args.cooldown_timeout,
        "server": server,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    monitor = SystemMonitor(interval_seconds=args.monitor_interval)
    monitor.start()
    for index in range(min(args.warmup, len(corpus))):
        wait_for_safe_start(monitor, args)
        print(f"Warmup {index + 1}/{args.warmup}: {corpus[index]['sample_id']}")
        run_request(corpus[index], args)

    results: List[Dict] = []
    with args.output.open("w") as output_handle:
        for repeat in range(1, args.repeats + 1):
            for index, row in enumerate(corpus, start=1):
                safe_start = wait_for_safe_start(monitor, args)
                request_result = run_request(row, args)
                result = {
                    "run_id": metadata["run_id"],
                    "repeat": repeat,
                    "benchmark_index": index,
                    "sample_id": row["sample_id"],
                    "entry_id": row["entry_id"],
                    "candidate_entry_id": row["candidate_entry_id"],
                    "title_a": row["title_a"],
                    "title_b": row["title_b"],
                    "bi_score": row["bi_score"],
                    "reference_label": row["reference_label"],
                    "label_notes": row["label_notes"],
                    "configuration_label": args.configuration_label,
                    "request_profile": profile,
                    "prompt_profile": args.prompt_profile,
                    "reasoning_mode": args.reasoning_mode,
                    "reasoning_support": args.reasoning_support,
                    "pre_request_cooldown_seconds": round(safe_start["cooldown_seconds"], 6),
                    "pre_request_system": {
                        key: value
                        for key, value in safe_start.items()
                        if key != "cooldown_seconds"
                    },
                }
                result.update(request_result)
                result["correct"] = (
                    result["predicted_duplicate"] == result["reference_label"]
                    if result["predicted_duplicate"] is not None
                    else False
                )
                samples = monitor.between(result["started_at_epoch"], result["finished_at_epoch"])
                result["system"] = summarize_samples(samples)
                results.append(result)
                output_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_handle.flush()
                print(
                    f"[{repeat}:{index}/{len(corpus)}] {row['sample_id']} "
                    f"expected={'yes' if row['reference_label'] else 'no'} "
                    f"answer={result.get('answer')} correct={result['correct']} "
                    f"latency={result['latency_seconds']:.3f}s"
                )
    monitor.stop()
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata["system"] = summarize_samples(monitor.samples)
    summary = summarize_results(results, run_metadata=metadata)
    write_json(summary_path_for(args.output), summary)
    print_summary(summary, label=str(args.output))
    return 0


def print_summary(summary: Dict, label: str) -> None:
    latency = summary["latency_seconds"]
    generation = summary["generation_tokens_per_second"]
    system = summary.get("run", {}).get("system", {})
    matrix = summary["confusion_matrix"]
    print(f"\n{label}")
    print(
        f"accuracy={summary['effective_accuracy']:.3f} "
        f"balanced={summary['balanced_accuracy']:.3f} parse={summary['parse_rate']:.3f} "
        f"TP={matrix['tp']} FP={matrix['fp']} TN={matrix['tn']} FN={matrix['fn']}"
    )
    print(
        f"latency mean={latency['mean']}s p50={latency['p50']}s p95={latency['p95']}s "
        f"generation={generation['mean']} tok/s"
    )
    print(
        f"semantic-review={summary.get('semantic_review_needed', 0)} "
        f"loop-signals={summary.get('likely_repetition_loops', 0)} "
        f"watchdog-timeouts={summary.get('watchdog_timeouts', 0)}"
    )
    if system:
        print(
            f"CPU avg/max={system.get('cpu_busy_avg')}/{system.get('cpu_busy_max')}% "
            f"temp start/max/end={system.get('package_temp_start')}/"
            f"{system.get('package_temp_max')}/{system.get('package_temp_end')}C "
            f"RSS max={system.get('llama_rss_max')} MiB"
        )


def report_benchmarks(args) -> int:
    aggregate_rows: List[Dict] = []
    for path in args.inputs:
        if path.name.endswith(".summary.json"):
            if args.aggregate:
                raise ValueError("--aggregate requires JSONL result files, not summary JSON files")
            summary = json.loads(path.read_text())
        else:
            rows = load_rows(path)
            aggregate_rows.extend(rows)
            summary = summarize_results(rows)
        print_summary(summary, label=str(path))
    if args.aggregate:
        print_summary(summarize_results(aggregate_rows), label="aggregate")
    return 0


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run the real-pair benchmark")
    run_parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--url", default=DEFAULT_URL)
    run_parser.add_argument("--timeout", type=int, default=1800)
    run_parser.add_argument("--warmup", type=int, default=2)
    run_parser.add_argument("--repeats", type=int, default=1)
    run_parser.add_argument("--limit", type=int, default=0)
    run_parser.add_argument("--batch", type=positive_int)
    run_parser.add_argument("--batch-size", type=positive_int, default=10)
    run_parser.add_argument("--screening-seed", type=int, default=SCREENING_SEED)
    run_parser.add_argument("--configuration-label", required=True)
    run_parser.add_argument("--model-id")
    run_parser.add_argument("--quant")
    run_parser.add_argument("--context-size", type=positive_int)
    run_parser.add_argument("--prompt-profile", choices=("production", "user-only"), default="production")
    run_parser.add_argument("--reasoning-mode", choices=("on", "off", "auto"), default="off")
    run_parser.add_argument(
        "--reasoning-support",
        choices=("documented-switch", "forced-off-undocumented", "dedicated-reasoning", "non-reasoning"),
        default="non-reasoning",
    )
    run_parser.add_argument("--temperature", type=float)
    run_parser.add_argument("--top-p", type=float)
    run_parser.add_argument("--top-k", type=int)
    run_parser.add_argument("--min-p", type=float)
    run_parser.add_argument("--repeat-penalty", type=float)
    run_parser.add_argument("--presence-penalty", type=float)
    run_parser.add_argument("--skip-token-preflight", action="store_true")
    run_parser.add_argument("--monitor-interval", type=float, default=0.25)
    run_parser.add_argument("--max-start-temp", type=float, default=65.0)
    run_parser.add_argument("--max-start-load", type=float, default=2.5)
    run_parser.add_argument("--cooldown-timeout", type=int, default=900)
    report_parser = subparsers.add_parser("report", help="Report or compare benchmark results")
    report_parser.add_argument("inputs", nargs="+", type=Path)
    report_parser.add_argument(
        "--aggregate",
        action="store_true",
        help="also summarize all supplied JSONL batches as one cumulative run",
    )
    args = parser.parse_args()
    if args.command == "run" and args.batch is not None and args.limit:
        parser.error("--batch and --limit cannot be used together")
    return run_benchmark(args) if args.command == "run" else report_benchmarks(args)


if __name__ == "__main__":
    sys.exit(main())
