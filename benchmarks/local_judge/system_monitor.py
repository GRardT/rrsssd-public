"""Low-overhead host monitoring for local llama-server benchmark runs."""

import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _read_cpu_times() -> Optional[Tuple[int, int]]:
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        values = [int(value) for value in fields]
    except (OSError, ValueError, IndexError):
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def _read_package_temp_c() -> Optional[float]:
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hwmon / "name").read_text().strip() != "coretemp":
                continue
        except OSError:
            continue
        fallback: Optional[float] = None
        for input_path in hwmon.glob("temp*_input"):
            label_path = input_path.with_name(input_path.name.replace("_input", "_label"))
            try:
                temperature = float(input_path.read_text().strip()) / 1000.0
                label = label_path.read_text().strip() if label_path.exists() else ""
            except (OSError, ValueError):
                continue
            if fallback is None:
                fallback = temperature
            if label.startswith("Package id"):
                return temperature
        return fallback
    return None


def _llama_server_pids() -> List[int]:
    pids: List[int] = []
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        try:
            cmdline = (proc_dir / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", errors="replace"
            )
        except OSError:
            continue
        if "llama-server" in cmdline:
            pids.append(int(proc_dir.name))
    return pids


def _read_llama_rss_mib() -> Optional[float]:
    rss_kib = 0
    found = False
    for pid in _llama_server_pids():
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss_kib += int(line.split()[1])
                    found = True
                    break
        except (OSError, ValueError, IndexError):
            continue
    return round(rss_kib / 1024.0, 3) if found else None


class SystemMonitor:
    """Sample CPU, load, package temperature, and llama-server RSS in a thread."""

    def __init__(self, interval_seconds: float = 0.25):
        self.interval_seconds = interval_seconds
        self.samples: List[Dict] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._previous_cpu: Optional[Tuple[int, int]] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._sample()
        self._thread = threading.Thread(target=self._run, name="llama-benchmark-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 4))
            self._thread = None
        self._sample()

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        now = time.time()
        cpu = _read_cpu_times()
        cpu_busy_percent: Optional[float] = None
        if cpu is not None and self._previous_cpu is not None:
            total_delta = cpu[0] - self._previous_cpu[0]
            idle_delta = cpu[1] - self._previous_cpu[1]
            if total_delta > 0:
                cpu_busy_percent = round(100.0 * (total_delta - idle_delta) / total_delta, 3)
        self._previous_cpu = cpu
        try:
            load_1m, load_5m, load_15m = os.getloadavg()
        except OSError:
            load_1m = load_5m = load_15m = None
        sample = {
            "timestamp": now,
            "cpu_busy_percent": cpu_busy_percent,
            "load_1m": load_1m,
            "load_5m": load_5m,
            "load_15m": load_15m,
            "package_temp_c": _read_package_temp_c(),
            "llama_rss_mib": _read_llama_rss_mib(),
        }
        with self._lock:
            self.samples.append(sample)

    def between(self, started_at: float, finished_at: float) -> List[Dict]:
        with self._lock:
            return [
                dict(sample)
                for sample in self.samples
                if started_at <= sample["timestamp"] <= finished_at
            ]

    def latest(self) -> Optional[Dict]:
        with self._lock:
            return dict(self.samples[-1]) if self.samples else None


def summarize_samples(samples: List[Dict]) -> Dict:
    summary: Dict = {"sample_count": len(samples)}
    for key in ("cpu_busy_percent", "load_1m", "package_temp_c", "llama_rss_mib"):
        values = [float(sample[key]) for sample in samples if sample.get(key) is not None]
        prefix = key.removesuffix("_percent").removesuffix("_c").removesuffix("_mib")
        if not values:
            summary[f"{prefix}_avg"] = None
            summary[f"{prefix}_max"] = None
            continue
        summary[f"{prefix}_avg"] = round(sum(values) / len(values), 3)
        summary[f"{prefix}_max"] = round(max(values), 3)
        summary[f"{prefix}_start"] = round(values[0], 3)
        summary[f"{prefix}_end"] = round(values[-1], 3)
    return summary
