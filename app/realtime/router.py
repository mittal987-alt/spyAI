"""
app/realtime/router.py
FastAPI WebSocket routes and status endpoints for real-time streaming.
"""
from __future__ import annotations

import json
import logging
from typing import Any
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from app.realtime.connection_manager import ws_manager
from app.realtime.events import emit_system_notification

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Real-Time WebSockets"])


# ---------------------------------------------------------------------------
# General Live Stream WebSocket: /ws/live
# ---------------------------------------------------------------------------

@router.websocket("/ws/live")
async def websocket_live_stream(websocket: WebSocket):
    """
    Primary broadcast channel for live platform telemetry, instant drift alerts,
    and system-wide notifications.
    Supports client commands:
    - {"action": "ping"} -> replies {"type": "pong", "timestamp": ...}
    - {"action": "subscribe", "channel": "agent:wf-123"}
    - {"action": "unsubscribe", "channel": "agent:wf-123"}
    """
    await ws_manager.connect(websocket, channel="global")
    try:
        # Send initial connection confirmation
        await ws_manager.send_personal(
            websocket,
            {
                "type": "connection_established",
                "channel": "global",
                "message": "Connected to ModelAutopsy AI Live Stream",
            },
        )

        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except Exception:
                continue

            action = msg.get("action")
            if action == "ping":
                import time
                await ws_manager.send_personal(websocket, {"type": "pong", "timestamp": time.time()})
            elif action == "subscribe":
                target_channel = msg.get("channel")
                if target_channel:
                    await ws_manager.subscribe(websocket, target_channel)
                    await ws_manager.send_personal(
                        websocket,
                        {"type": "subscribed", "channel": target_channel},
                    )
            elif action == "unsubscribe":
                target_channel = msg.get("channel")
                if target_channel:
                    await ws_manager.unsubscribe(websocket, target_channel)
                    await ws_manager.send_personal(
                        websocket,
                        {"type": "unsubscribed", "channel": target_channel},
                    )
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception as exc:
        logger.debug("WebSocket client error in /ws/live: %s", exc)
        await ws_manager.disconnect(websocket)


# ---------------------------------------------------------------------------
# Dedicated Multi-Agent Stream: /ws/agent/{session_id}
# ---------------------------------------------------------------------------

@router.websocket("/ws/agent/{session_id}")
async def websocket_agent_stream(websocket: WebSocket, session_id: str):
    """
    Dedicated bidirectional WebSocket stream for a specific LangGraph multi-agent session.
    Streams agent thoughts, state transitions, tool executions, and approval gates.
    """
    channel = f"agent:{session_id}"
    await ws_manager.connect(websocket, channel=channel)
    try:
        # Check if workflow exists and push current snapshot
        from app.multi_agent.memory import get_workflow_state
        initial_state = get_workflow_state(session_id)

        await ws_manager.send_personal(
            websocket,
            {
                "type": "agent_stream_connected",
                "session_id": session_id,
                "channel": channel,
                "current_state": initial_state,
            },
        )

        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
                if msg.get("action") == "ping":
                    import time
                    await ws_manager.send_personal(websocket, {"type": "pong", "timestamp": time.time()})
            except Exception:
                pass
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception as exc:
        logger.debug("WebSocket client error in /ws/agent/%s: %s", session_id, exc)
        await ws_manager.disconnect(websocket)


# ---------------------------------------------------------------------------
# Dedicated Candidate Training Progress Stream: /ws/training/{run_id}
# ---------------------------------------------------------------------------

@router.websocket("/ws/training/{run_id}")
async def websocket_training_stream(websocket: WebSocket, run_id: str):
    """
    Dedicated WebSocket stream for tracking model retraining progress.
    Pushes live epoch loss, validation accuracy, and canary smoke tests.
    """
    channel = f"training:{run_id}"
    await ws_manager.connect(websocket, channel=channel)
    try:
        from app.recovery.tracker import get_run
        run_record = get_run(run_id)

        await ws_manager.send_personal(
            websocket,
            {
                "type": "training_stream_connected",
                "run_id": run_id,
                "channel": channel,
                "run_record": run_record,
            },
        )

        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
                if msg.get("action") == "ping":
                    import time
                    await ws_manager.send_personal(websocket, {"type": "pong", "timestamp": time.time()})
            except Exception:
                pass
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception as exc:
        logger.debug("WebSocket client error in /ws/training/%s: %s", run_id, exc)
        await ws_manager.disconnect(websocket)


# ---------------------------------------------------------------------------
# HTTP Diagnostics Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/v1/realtime/status", summary="Get WebSocket hub statistics")
def get_realtime_status():
    """Returns active connections, channel subscriber counts, and message metrics."""
    return ws_manager.get_stats()


@router.post("/api/v1/realtime/broadcast", summary="Dispatch a test broadcast notification")
def test_broadcast(title: str = "Test Alert", message: str = "Real-time WebSocket broadcasting verified", level: str = "info"):
    """Manually dispatch a broadcast event across the live stream for verification."""
    emit_system_notification(title=title, message=message, level=level)
    return {"status": "broadcast_queued", "title": title, "message": message}
