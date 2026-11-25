"""
app/core/telemetry.py
Production Prometheus & OpenMetrics Telemetry Exporter.

Exposes standard Prometheus exposition format without external dependencies:
- Counters, Gauges, Histograms
- Request counts, latencies, model stages, drift alerts, LLM tokens & cost
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


class MetricsRegistry:
    """Thread-safe in-memory metrics registry formatted for Prometheus scraping."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._help: dict[str, str] = {}
        self._type: dict[str, str] = {}

    def register_counter(self, name: str, help_text: str) -> None:
        with self._lock:
            self._help[name] = help_text
            self._type[name] = "counter"
            if name not in self._counters:
                self._counters[name] = {}

    def register_gauge(self, name: str, help_text: str) -> None:
        with self._lock:
            self._help[name] = help_text
            self._type[name] = "gauge"
            if name not in self._gauges:
                self._gauges[name] = {}

    def inc_counter(self, name: str, amount: float = 1.0, labels: dict[str, str] | None = None) -> None:
        key = tuple(sorted((labels or {}).items()))
        with self._lock:
            if name not in self._counters:
                self.register_counter(name, f"{name} metric")
            curr = self._counters[name].get(key, 0.0)
            self._counters[name][key] = curr + amount

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = tuple(sorted((labels or {}).items()))
        with self._lock:
            if name not in self._gauges:
                self.register_gauge(name, f"{name} metric")
            self._gauges[name][key] = value

    def export_openmetrics(self) -> str:
        """Render metrics in Prometheus Text Format (version 0.0.4)."""
        lines: list[str] = []

        with self._lock:
            # Counters
            for name, series in sorted(self._counters.items()):
                help_str = self._help.get(name, "")
                lines.append(f"# HELP {name} {help_str}")
                lines.append(f"# TYPE {name} counter")
                if not series:
                    lines.append(f"{name} 0.0")
                for labels, val in sorted(series.items()):
                    if labels:
                        lbl_str = ",".join(f'{k}="{v}"' for k, v in labels)
                        lines.append(f"{name}{{{lbl_str}}} {val}")
                    else:
                        lines.append(f"{name} {val}")

            # Gauges
            for name, series in sorted(self._gauges.items()):
                help_str = self._help.get(name, "")
                lines.append(f"# HELP {name} {help_str}")
                lines.append(f"# TYPE {name} gauge")
                if not series:
                    lines.append(f"{name} 0.0")
                for labels, val in sorted(series.items()):
                    if labels:
                        lbl_str = ",".join(f'{k}="{v}"' for k, v in labels)
                        lines.append(f"{name}{{{lbl_str}}} {val}")
                    else:
                        lines.append(f"{name} {val}")

        lines.append("# EOF")
        return "\n".join(lines) + "\n"


# Global singleton registry
metrics_registry = MetricsRegistry()

# Standard metrics initialization
metrics_registry.register_counter(
    "modelautopsy_http_requests_total",
    "Total HTTP requests received by ModelAutopsy AI backend",
)
metrics_registry.register_gauge(
    "modelautopsy_http_request_latency_seconds",
    "Latest latency for HTTP endpoints",
)
metrics_registry.register_counter(
    "modelautopsy_drift_detections_total",
    "Total statistical drift detections flagged",
)
metrics_registry.register_counter(
    "modelautopsy_rca_incidents_total",
    "Total root cause analysis incidents created",
)
metrics_registry.register_counter(
    "modelautopsy_llm_tokens_total",
    "Total input and output tokens consumed across LLM operations",
)
metrics_registry.register_counter(
    "modelautopsy_llm_cost_usd_total",
    "Estimated total LLM operational cost in USD",
)
metrics_registry.register_gauge(
    "modelautopsy_registered_models_count",
    "Number of active models in registry by stage",
)
metrics_registry.register_counter(
    "modelautopsy_recovery_deployments_total",
    "Total model promotions and rollbacks executed",
)
