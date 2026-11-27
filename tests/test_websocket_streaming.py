"""
tests/test_websocket_streaming.py
Phase 10 — Real-Time WebSocket Streaming Test Suite.
Verifies connection lifecycle, pub/sub channels, agent thoughts, training progress,
drift alerts, and FastAPI WebSocket endpoints.
"""
from __future__ import annotations

import asyncio
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.realtime.connection_manager import WebSocketConnectionManager, ws_manager
from app.realtime.events import (
    emit_agent_state_update,
    emit_agent_thought,
    emit_drift_alert,
    emit_system_notification,
    emit_training_progress,
)


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# Unit tests: WebSocketConnectionManager
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_connection_manager_lifecycle():
    manager = WebSocketConnectionManager()
    stats = manager.get_stats()
    assert stats["active_connections_count"] == 0
    assert stats["active_channels_count"] == 0


# ---------------------------------------------------------------------------
# Integration tests: FastAPI WebSocket Endpoints
# ---------------------------------------------------------------------------

def test_websocket_live_stream_connect_and_ping(client):
    """Test connecting to /ws/live and sending ping command."""
    with client.websocket_connect("/ws/live") as websocket:
        data = websocket.receive_json()
        assert data["type"] == "connection_established"
        assert data["channel"] == "global"

        # Send ping
        websocket.send_json({"action": "ping"})
        response = websocket.receive_json()
        assert response["type"] == "pong"
        assert "timestamp" in response


def test_websocket_live_stream_subscribe_channel(client):
    """Test subscribing to an additional channel via client command."""
    with client.websocket_connect("/ws/live") as websocket:
        _ = websocket.receive_json()  # connection_established

        # Subscribe to agent session
        websocket.send_json({"action": "subscribe", "channel": "agent:wf-test-123"})
        res = websocket.receive_json()
        assert res["type"] == "subscribed"
        assert res["channel"] == "agent:wf-test-123"

        # Unsubscribe
        websocket.send_json({"action": "unsubscribe", "channel": "agent:wf-test-123"})
        res_unsub = websocket.receive_json()
        assert res_unsub["type"] == "unsubscribed"
        assert res_unsub["channel"] == "agent:wf-test-123"


def test_websocket_agent_stream_connect(client):
    """Test connecting to dedicated agent stream /ws/agent/{session_id}."""
    session_id = "wf-unit-test-session"
    with client.websocket_connect(f"/ws/agent/{session_id}") as websocket:
        data = websocket.receive_json()
        assert data["type"] == "agent_stream_connected"
        assert data["session_id"] == session_id
        assert data["channel"] == f"agent:{session_id}"

        # Ping
        websocket.send_json({"action": "ping"})
        pong = websocket.receive_json()
        assert pong["type"] == "pong"


def test_websocket_training_stream_connect(client):
    """Test connecting to candidate training stream /ws/training/{run_id}."""
    run_id = "run-unit-test-candidate"
    with client.websocket_connect(f"/ws/training/{run_id}") as websocket:
        data = websocket.receive_json()
        assert data["type"] == "training_stream_connected"
        assert data["run_id"] == run_id
        assert data["channel"] == f"training:{run_id}"


def test_realtime_status_endpoint(client):
    """Test GET /api/v1/realtime/status returns hub diagnostic metrics."""
    res = client.get("/api/v1/realtime/status")
    assert res.status_code == 200
    data = res.json()
    assert "uptime_seconds" in data
    assert "total_messages_dispatched" in data
    assert "active_channels_count" in data
    assert "active_connections_count" in data


def test_realtime_broadcast_endpoint(client):
    """Test POST /api/v1/realtime/broadcast triggers a message."""
    with client.websocket_connect("/ws/live") as websocket:
        _ = websocket.receive_json()  # connection_established

        # Trigger HTTP broadcast
        res = client.post(
            "/api/v1/realtime/broadcast",
            params={"title": "Test Title", "message": "Test Body", "level": "warning"},
        )
        assert res.status_code == 200

        # Connected WebSocket should receive the broadcast event
        msg = websocket.receive_json()
        assert msg["type"] == "system_notification"
        assert msg["title"] == "Test Title"
        assert msg["message"] == "Test Body"


def test_emit_agent_events_to_connected_client(client):
    """Test emitting agent thoughts to connected client."""
    session_id = "wf-stream-test"
    with client.websocket_connect(f"/ws/agent/{session_id}") as websocket:
        _ = websocket.receive_json()  # connection_established

        # Emit an agent thought
        emit_agent_thought(
            session_id=session_id,
            agent_role="diagnostic",
            thought="Investigating drift anomaly in feature X",
            step_index=2,
            node="diagnostic",
        )

        msg = websocket.receive_json()
        assert msg["type"] == "agent_thought"
        assert msg["session_id"] == session_id
        assert msg["agent_role"] == "diagnostic"
        assert "Investigating drift" in msg["thought"]


def test_emit_training_progress_to_connected_client(client):
    """Test emitting candidate retraining progress."""
    run_id = "run-progress-stream-test"
    with client.websocket_connect(f"/ws/training/{run_id}") as websocket:
        _ = websocket.receive_json()  # connection_established

        emit_training_progress(
            run_id=run_id,
            epoch=5,
            total_epochs=10,
            loss=0.12345,
            val_accuracy=0.942,
            status="training",
            step_description="Epoch 5 completed",
        )

        msg = websocket.receive_json()
        assert msg["type"] == "training_progress"
        assert msg["run_id"] == run_id
        assert msg["epoch"] == 5
        assert msg["percent_complete"] == 50.0
        assert msg["loss"] == 0.12345
        assert msg["val_accuracy"] == 0.942


def test_emit_drift_alert_broadcast(client):
    """Test broadcast of statistical drift alerts."""
    with client.websocket_connect("/ws/live") as websocket:
        _ = websocket.receive_json()

        emit_drift_alert(
            model_name="churn_predictor",
            feature="tenure_months",
            drift_score=0.45,
            p_value=0.00001,
            severity="high",
        )

        msg = websocket.receive_json()
        assert msg["type"] == "drift_alert"
        assert msg["model_name"] == "churn_predictor"
        assert msg["feature"] == "tenure_months"
        assert msg["severity"] == "high"
