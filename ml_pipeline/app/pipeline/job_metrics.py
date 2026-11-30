"""
job_metrics.py

Per-job logging of elapsed time, device (GPU/CPU) and resource usage.

A background thread samples GPU and CPU once a second while a job runs.
Nothing in here may ever fail a job: all monitoring errors are swallowed.
"""

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml
except ImportError:
    pynvml = None

_MB = 1024 * 1024


def describe_device(device) -> str:
    """'GPU (cuda:0)' / 'CPU' / 'unknown' for a torch device or device string."""
    if device is None:
        return "unknown"
    name = str(device)
    if name.startswith("cuda"):
        return f"GPU ({name})"
    return name.upper()


def ollama_device(model: str, generate_url: str = None) -> str:
    """Where Ollama currently holds `model`: GPU, CPU, a split, or not loaded."""
    try:
        import requests
        url = generate_url or os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
        base = url.split("/api/")[0]
        loaded = requests.get(f"{base}/api/ps", timeout=3).json().get("models") or []
        for m in loaded:
            if model in (m.get("name"), m.get("model")):
                size, vram = m.get("size") or 0, m.get("size_vram") or 0
                pct = round(100 * vram / size) if size else 0
                if pct >= 100:
                    return "GPU (100%)"
                return f"SPLIT ({pct}% GPU / {100 - pct}% CPU)" if pct > 0 else "CPU (0% GPU)"
        return f"NOT LOADED ({model})"
    except Exception as exc:
        return f"unknown ({type(exc).__name__})"


class JobMetrics:
    """Times a job's stages and samples resource usage until finish() is called."""

    def __init__(self, task_id, server_name="", interval: float = 1.0):
        self.task_id = task_id
        self.server_name = server_name
        self.status = "FAILED"  # callers overwrite this on success / retry
        self.stages = {}
        self.devices = {}
        self.video_seconds = 0.0
        self._t0 = self._last = time.perf_counter()
        self._started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self._samples = {"gpu": [], "gpu_mem": [], "cpu": [], "sys_cpu": [], "ram": []}
        self._interval = interval
        self._stop = threading.Event()
        self._finished = False
        self._thread = threading.Thread(target=self._run, name="job-metrics", daemon=True)
        self._thread.start()
        logger.info("[JOB START] task=%s server=%s", task_id, server_name)

    # ---------------- stage timing ----------------
    def mark(self, name):
        """Charge the time since the previous mark (or job start) to stage `name`."""
        now = time.perf_counter()
        self.stages[name] = self.stages.get(name, 0.0) + now - self._last
        self._last = now

    # ---------------- sampling ----------------
    def _run(self):
        proc = handle = None
        try:
            if psutil:
                proc = psutil.Process()
                proc.cpu_percent()       # first call only primes the counter
                psutil.cpu_percent()
        except Exception:
            proc = None
        try:
            if pynvml:
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            handle = None

        while not self._stop.wait(self._interval):
            s = self._samples
            try:
                if handle is not None:
                    s["gpu"].append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                    s["gpu_mem"].append(pynvml.nvmlDeviceGetMemoryInfo(handle).used / _MB)
            except Exception:
                handle = None
            try:
                if proc is not None:
                    s["cpu"].append(proc.cpu_percent())
                    s["sys_cpu"].append(psutil.cpu_percent())
                    s["ram"].append(proc.memory_info().rss / _MB)
            except Exception:
                proc = None

    def _stat(self, key, unit):
        vals = list(self._samples[key])
        if not vals:
            return "n/a"
        return f"avg {sum(vals) / len(vals):.0f}{unit} / peak {max(vals):.0f}{unit}"

    # ---------------- summary ----------------
    def finish(self):
        """Stop sampling and log the summary once. Never raises."""
        if self._finished:
            return
        self._finished = True
        try:
            self._stop.set()
            self._thread.join(timeout=2)
            total = time.perf_counter() - self._t0
            stages = " ".join(f"{k}={v:.1f}s" for k, v in self.stages.items()) or "none"
            other = total - sum(self.stages.values())
            devices = " | ".join(f"{k}={v}" for k, v in self.devices.items()) or "not reached"
            speed = ""
            if self.video_seconds:
                speed = f" | video {self.video_seconds:.0f}s ({self.video_seconds / total:.1f}x realtime)"
            tag = f"task={self.task_id}"
            logger.info("[JOB SUMMARY] %s server=%s status=%s", tag, self.server_name, self.status)
            logger.info("[JOB TIME] %s start=%s end=%s total=%.1fs%s",
                        tag, self._started_at, time.strftime("%Y-%m-%d %H:%M:%S"), total, speed)
            logger.info("[JOB STAGES] %s %s other=%.1fs", tag, stages, max(0.0, other))
            logger.info("[JOB DEVICE] %s %s", tag, devices)
            logger.info(
                "[JOB USAGE] %s GPU util %s | GPU memory (whole card) %s | "
                "worker CPU %s (100%% = 1 core) | system CPU %s | worker RAM %s | samples=%d",
                tag, self._stat("gpu", "%"), self._stat("gpu_mem", "MB"),
                self._stat("cpu", "%"), self._stat("sys_cpu", "%"), self._stat("ram", "MB"),
                len(self._samples["gpu"]) or len(self._samples["cpu"]),
            )
        except Exception as exc:
            logger.warning("[JOB SUMMARY] could not be written: %s", exc)
