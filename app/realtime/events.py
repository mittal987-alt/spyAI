"""
app/realtime/events.py
Typed event payloads and thread-safe dispatchers for WebSocket streaming.
"""
from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Any

from app.realtime.connection_manager import ws_manager

logger = logging.getLogger(__name__)


def _dispatch_coroutine(coro) -> None:
    """Safely execute or schedule an async coroutine from either async or sync callers."""
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(coro)
    except RuntimeError:
        # Check if ws_manager has an active event loop from connected clients
        mgr_loop = getattr(ws_manager, "_loop", None)
        if mgr_loop and mgr_loop.is_running():
            try:
                fut = asyncio.run_coroutine_threadsafe(coro, mgr_loop)
                # If sync caller in a test, let it complete with small timeout
                try:
                    fut.result(timeout=2.0)
                except Exception:
                    pass
                return
            except Exception as exc:
                logger.debug("Failed dispatching to ws_manager loop: %s", exc)

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(coro, loop)
            else:
                loop.run_until_complete(coro)
        except Exception as exc:
            try:
                coro.close()
            except Exception:
                pass
            logger.debug("Realtime event dispatch skipped (no active event loop): %s", exc)


def emit_agent_thought(
    session_id: str,
    agent_role: str,
    thought: str,
    step_index: int = 0,
    node: str | None = None,
    tool_call: dict[str, Any] | None = None,
) -> None:
    """Stream an agent's reasoning step, node transition, or tool call."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    message = {
        "type": "agent_thought",
        "session_id": session_id,
        "agent_role": agent_role,
        "thought": thought,
        "step_index": step_index,
        "node": node or agent_role,
        "tool_call": tool_call,
        "timestamp": now,
    }
    # Broadcast to specific session channel and global stream
    _dispatch_coroutine(ws_manager.broadcast_to_channel(f"agent:{session_id}", message))
    _dispatch_coroutine(ws_manager.broadcast_global(message))


def emit_agent_state_update(
    session_id: str,
    status: str,
    current_agent: str,
    plan: list[str] | None = None,
    human_approval_required: bool = False,
    approval_details: dict[str, Any] | None = None,
) -> None:
    """Stream a high-level state change in the multi-agent orchestration workflow."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    message = {
        "type": "agent_state_update",
        "session_id": session_id,
        "status": status,
        "current_agent": current_agent,
        "plan": plan or [],
        "human_approval_required": human_approval_required,
        "approval_details": approval_details,
        "timestamp": now,
    }
    _dispatch_coroutine(ws_manager.broadcast_to_channel(f"agent:{session_id}", message))
    _dispatch_coroutine(ws_manager.broadcast_global(message))


def emit_training_progress(
    run_id: str,
    epoch: int,
    total_epochs: int,
    loss: float,
    val_accuracy: float | None = None,
    status: str = "training",
    step_description: str | None = None,
) -> None:
    """Stream real-time training progress (epoch, loss, accuracy, status)."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    message = {
        "type": "training_progress",
        "run_id": run_id,
        "epoch": epoch,
        "total_epochs": total_epochs,
        "percent_complete": round((epoch / max(total_epochs, 1)) * 100, 1),
        "loss": round(loss, 5),
        "val_accuracy": round(val_accuracy, 4) if val_accuracy is not None else None,
        "status": status,
        "step_description": step_description or f"Epoch {epoch}/{total_epochs}",
        "timestamp": now,
    }
    _dispatch_coroutine(ws_manager.broadcast_to_channel(f"training:{run_id}", message))
    _dispatch_coroutine(ws_manager.broadcast_global(message))


def emit_drift_alert(
    model_name: str,
    feature: str,
    drift_score: float,
    p_value: float,
    severity: str = "warning",
) -> None:
    """Stream a high-priority statistical drift alert to all live subscribers."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    message = {
        "type": "drift_alert",
        "model_name": model_name,
        "feature": feature,
        "drift_score": round(drift_score, 4),
        "p_value": round(p_value, 6),
        "severity": severity,
        "timestamp": now,
    }
    _dispatch_coroutine(ws_manager.broadcast_global(message))


def emit_system_notification(
    title: str,
    message: str,
    level: str = "info",
    category: str = "platform",
) -> None:
    """Stream a broadcast system notification toast."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    payload = {
        "type": "system_notification",
        "title": title,
        "message": message,
        "level": level,
        "category": category,
        "timestamp": now,
    }
    _dispatch_coroutine(ws_manager.broadcast_global(payload))
