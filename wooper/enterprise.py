"""
Wooper Enterprise Security, Concurrency, Configuration, and Observability Module:
  - EnterpriseConfig (JSON/env-based production configuration)
  - Bearer API Key Authentication (optional; open when no keys configured)
  - Per-Client Token-Bucket Rate Limiter (requests/minute -> HTTP 429)
  - Prometheus Text Exposition Metrics Registry (/metrics)
  - Structured JSON Audit Logging
"""
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set


@dataclass
class EnterpriseConfig:
    host: str = "0.0.0.0"
    port: int = 11435
    max_loaded_models: int = 4
    max_concurrent_requests: int = 16
    rate_limit_rpm: int = 0          # 0 = unlimited
    api_keys: List[str] = field(default_factory=list)
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    audit_log_path: Optional[str] = None

    @classmethod
    def from_env_and_file(cls, config_path: Optional[str | Path] = None) -> "EnterpriseConfig":
        data = {}
        if config_path and Path(config_path).exists():
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        env_keys = os.environ.get("WOOPER_API_KEYS", "").strip()
        if env_keys:
            data["api_keys"] = [k.strip() for k in env_keys.split(",") if k.strip()]
        if os.environ.get("WOOPER_MAX_MODELS"):
            data["max_loaded_models"] = int(os.environ["WOOPER_MAX_MODELS"])
        if os.environ.get("WOOPER_RATE_LIMIT_RPM"):
            data["rate_limit_rpm"] = int(os.environ["WOOPER_RATE_LIMIT_RPM"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class TokenBucketRateLimiter:
    """Thread-safe per-client token bucket rate limiter (requests per minute)."""
    def __init__(self, rpm: int):
        self.rpm = max(0, rpm)
        self._lock = threading.Lock()
        self._buckets: Dict[str, List[float]] = {}  # client_id -> [tokens, last_ts]

    def allow(self, client_id: str) -> bool:
        if self.rpm <= 0:
            return True
        now = time.monotonic()
        rate = self.rpm / 60.0
        with self._lock:
            b = self._buckets.get(client_id)
            if b is None:
                self._buckets[client_id] = [float(self.rpm - 1), now]
                return True
            tokens, last = b
            tokens = min(float(self.rpm), tokens + (now - last) * rate)
            if tokens < 1.0:
                b[0], b[1] = tokens, now
                return False
            b[0], b[1] = tokens - 1.0, now
            return True


class MetricsRegistry:
    """Thread-safe Prometheus-compatible metrics collector for enterprise monitoring."""
    def __init__(self):
        self._lock = threading.Lock()
        self.requests_total: Dict[str, int] = {}
        self.errors_total: Dict[str, int] = {}
        self.tokens_generated_total: int = 0
        self.latency_sum_sec: float = 0.0
        self.latency_count: int = 0
        self.active_requests: int = 0
        self.start_time: float = time.time()

    def inc_active(self):
        with self._lock:
            self.active_requests += 1

    def dec_active(self):
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)

    def record_request(self, endpoint: str, status: int, latency_sec: float, tokens: int = 0):
        with self._lock:
            key = f'{endpoint}|status="{status}"'
            self.requests_total[key] = self.requests_total.get(key, 0) + 1
            if status >= 400:
                self.errors_total[endpoint] = self.errors_total.get(endpoint, 0) + 1
            self.tokens_generated_total += max(0, tokens)
            self.latency_sum_sec += latency_sec
            self.latency_count += 1

    def export_prometheus(self, loaded_models: int, vram_free_gb: float, vram_total_gb: float, ram_avail_gb: float) -> str:
        with self._lock:
            lines = [
                "# HELP wooper_uptime_seconds Server uptime in seconds.",
                "# TYPE wooper_uptime_seconds gauge",
                f"wooper_uptime_seconds {time.time() - self.start_time:.2f}",
                "# HELP wooper_active_requests Currently in-flight inference requests.",
                "# TYPE wooper_active_requests gauge",
                f"wooper_active_requests {self.active_requests}",
                "# HELP wooper_loaded_models Number of models currently resident in memory.",
                "# TYPE wooper_loaded_models gauge",
                f"wooper_loaded_models {loaded_models}",
                "# HELP wooper_vram_used_gb GPU VRAM currently used in gigabytes.",
                "# TYPE wooper_vram_used_gb gauge",
                f"wooper_vram_used_gb {max(0.0, vram_total_gb - vram_free_gb):.3f}",
                "# HELP wooper_ram_avail_gb System RAM available in gigabytes.",
                "# TYPE wooper_ram_avail_gb gauge",
                f"wooper_ram_avail_gb {ram_avail_gb:.3f}",
                "# HELP wooper_tokens_generated_total Cumulative generated tokens.",
                "# TYPE wooper_tokens_generated_total counter",
                f"wooper_tokens_generated_total {self.tokens_generated_total}",
                "# HELP wooper_request_latency_seconds_sum Total inference latency in seconds.",
                "# TYPE wooper_request_latency_seconds_sum counter",
                f"wooper_request_latency_seconds_sum {self.latency_sum_sec:.4f}",
                "# HELP wooper_request_latency_seconds_count Total timed requests.",
                "# TYPE wooper_request_latency_seconds_count counter",
                f"wooper_request_latency_seconds_count {self.latency_count}",
                "# HELP wooper_requests_total Total HTTP requests by endpoint and status.",
                "# TYPE wooper_requests_total counter",
            ]
            for k, v in sorted(self.requests_total.items()):
                ep, st = k.split("|", 1)
                lines.append(f'wooper_requests_total{{endpoint="{ep}",{st}}} {v}')
            return "\n".join(lines) + "\n"


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12] if key else "anonymous"


def write_audit_event(log_path: Optional[str], event: dict):
    if not log_path:
        return
    try:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, separators=(",", ":")) + "\n")
    except Exception:
        pass
