"""
app/realtime/__init__.py
Phase 10 — Real-Time WebSocket Streaming Engine.
"""
from app.realtime.connection_manager import WebSocketConnectionManager, ws_manager
from app.realtime.events import (
    emit_agent_thought,
    emit_agent_state_update,
    emit_training_progress,
    emit_drift_alert,
    emit_system_notification,
)
from app.realtime.router import router as realtime_router

__all__ = [
    "WebSocketConnectionManager",
    "ws_manager",
    "emit_agent_thought",
    "emit_agent_state_update",
    "emit_training_progress",
    "emit_drift_alert",
    "emit_system_notification",
    "realtime_router",
]
