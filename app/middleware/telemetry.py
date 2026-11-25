"""
app/middleware/telemetry.py
Starlette middleware that records HTTP request counts and response latency into Prometheus metrics registry.
"""
from __future__ import annotations

import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.telemetry import metrics_registry


class PrometheusTelemetryMiddleware(BaseHTTPMiddleware):
    """Measures request count, status codes, and duration in seconds."""

    async def dispatch(self, request: Request, call_next) -> Response:
        # Don't meter the /metrics endpoint itself to avoid recursion noise
        path = request.url.path
        if path == "/metrics":
            return await call_next(request)

        method = request.method
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            status_code = str(response.status_code)
        except Exception:
            status_code = "500"
            raise
        finally:
            duration = time.perf_counter() - start_time
            # Normalize path for low-cardinality labels
            endpoint_group = path.split("/")[1] if path.startswith("/") and len(path.split("/")) > 1 else "root"
            endpoint_label = f"/{endpoint_group}"

            metrics_registry.inc_counter(
                "modelautopsy_http_requests_total",
                amount=1.0,
                labels={"method": method, "endpoint": endpoint_label, "status": status_code},
            )
            metrics_registry.set_gauge(
                "modelautopsy_http_request_latency_seconds",
                value=round(duration, 4),
                labels={"method": method, "endpoint": endpoint_label},
            )

        return response
