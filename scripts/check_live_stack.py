#!/usr/bin/env python3
"""
Validation helper for rrsssd.
This script is intentionally stdlib-only so it works on the host without extra packages.
"""

import argparse
import json
import os
import sys
import time
import socket
import urllib.error
import urllib.request


DEFAULT_DEDUPER_URL = "http://127.0.0.1:8800"
DEFAULT_MINIFLUX_URL = os.getenv("MINIFLUX_BASE_URL", "http://127.0.0.1:8380")


def request_json(url, method="GET", headers=None, timeout=15, retries=3):
    request = urllib.request.Request(url, method=method, headers=headers or {})
    last_error = None

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                return response.status, json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8")
            try:
                payload = json.loads(body) if body else {}
            except json.JSONDecodeError:
                payload = {"raw": body}
            return exc.code, payload
        except (urllib.error.URLError, ConnectionResetError, socket.timeout) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2)
                continue
            raise RuntimeError(f"request failed for {url}: {exc}") from exc

    raise RuntimeError(f"request failed for {url}: {last_error}")


def get_deduper_url():
    return os.getenv("DEDUPER_URL", DEFAULT_DEDUPER_URL).rstrip("/")


def get_miniflux_url():
    return os.getenv("MINIFLUX_URL", DEFAULT_MINIFLUX_URL).rstrip("/")


def get_miniflux_headers():
    token = os.getenv("MINIFLUX_API_TOKEN")
    if not token:
        raise RuntimeError("MINIFLUX_API_TOKEN not set")
    return {"X-Auth-Token": token}


def test_health():
    print("\n" + "=" * 60)
    print("TEST: Deduper Health")
    print("=" * 60)

    deduper_url = get_deduper_url()
    endpoints = [
        ("Health", f"{deduper_url}/health"),
        ("Stats", f"{deduper_url}/stats"),
        ("Config", f"{deduper_url}/config"),
    ]

    all_passed = True
    for name, url in endpoints:
        status, payload = request_json(url)
        if status == 200:
            print(f"  PASS {name}: {status}")
        else:
            print(f"  FAIL {name}: {status} -> {payload}")
            all_passed = False

    return all_passed


def test_miniflux():
    print("\n" + "=" * 60)
    print("TEST: Miniflux API")
    print("=" * 60)

    try:
        headers = get_miniflux_headers()
    except RuntimeError as exc:
        print(f"  FAIL: {exc}")
        return False

    status, payload = request_json(f"{get_miniflux_url()}/v1/me", headers=headers)
    if status != 200:
        print(f"  FAIL: {status} -> {payload}")
        return False

    username = payload.get("username", "unknown")
    print(f"  PASS: authenticated as {username}")
    return True


def test_smoke():
    print("\n" + "=" * 60)
    print("TEST: Poll Smoke")
    print("=" * 60)

    deduper_url = get_deduper_url()
    start = time.time()
    status, payload = request_json(f"{deduper_url}/poll", method="POST", timeout=300)
    elapsed = time.time() - start

    if status != 200:
        print(f"  FAIL: {status} -> {payload}")
        return False

    data = payload.get("data", {})
    print(
        f"  PASS: processed={data.get('processed', '?')} "
        f"duplicates={data.get('duplicates', '?')} elapsed={elapsed:.1f}s"
    )
    return True


def show_manual_eval_steps():
    print("\n" + "=" * 60)
    print("MANUAL EVALUATION HELPERS")
    print("=" * 60)
    print("1. Build a sample set from current logs:")
    print("   python scripts/evaluate_quality.py sample --output quality_sample.jsonl")
    print("2. Label each row with human_label=true/false and optional notes.")
    print("3. Produce an evaluation report:")
    print("   python scripts/evaluate_quality.py report --input quality_sample.jsonl")
    print("4. Review gray-zone decisions:")
    print("   python scripts/view_scores.py --near-miss --detail --limit 25")
    print("5. Generate a local fallback telemetry report:")
    print("   python scripts/report_local_fallback.py --hours 24")
    return True


def run_all_tests():
    results = {
        "Deduper Health": test_health(),
        "Miniflux API": test_miniflux(),
        "Poll Smoke": test_smoke(),
        "Manual Eval Helpers": show_manual_eval_steps(),
    }

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    failed = 0
    for test_name, passed in results.items():
        if passed:
            print(f"  PASS {test_name}")
        else:
            print(f"  FAIL {test_name}")
            failed += 1

    print(f"\nTotal: {len(results) - failed} passed, {failed} failed")
    return failed == 0


def main():
    parser = argparse.ArgumentParser(description="Validate rrsssd services and workflow")
    parser.add_argument(
        "--test",
        choices=["health", "miniflux", "smoke", "eval", "all"],
        default="all",
        help="Validation slice to run",
    )

    args = parser.parse_args()

    if args.test == "health":
        success = test_health()
    elif args.test == "miniflux":
        success = test_miniflux()
    elif args.test == "smoke":
        success = test_smoke()
    elif args.test == "eval":
        success = show_manual_eval_steps()
    else:
        success = run_all_tests()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
