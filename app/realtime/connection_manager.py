"""
app/realtime/connection_manager.py
Production WebSocket connection manager supporting channel-based subscriptions,
heartbeats, and broadcast message multiplexing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from typing import Any
from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


class WebSocketConnectionManager:
    """Thread-safe WebSocket hub supporting multi-channel subscriptions and broadcasts."""

    def __init__(self) -> None:
        # Maps channel name (e.g. "global", "agent:wf-123", "training:run-456") to sets of WebSockets
        self._channels: dict[str, set[WebSocket]] = defaultdict(set)
        # Reverse map for rapid cleanup on client disconnect
        self._socket_channels: dict[WebSocket, set[str]] = defaultdict(set)
        self._lock = asyncio.Lock()
        self._total_messages_dispatched = 0
        self._started_at = time.time()
        self._loop: asyncio.AbstractEventLoop | None = None

    async def connect(self, websocket: WebSocket, channel: str = "global") -> None:
        """Accept a websocket connection and register it to a channel."""
        await websocket.accept()
        self._loop = asyncio.get_running_loop()
        async with self._lock:
            self._channels[channel].add(websocket)
            self._socket_channels[websocket].add(channel)
        logger.debug("WebSocket client connected to channel '%s'. Total in channel: %d", channel, len(self._channels[channel]))

    async def subscribe(self, websocket: WebSocket, channel: str) -> None:
        """Subscribe an already-connected WebSocket to an additional channel."""
        async with self._lock:
            self._channels[channel].add(websocket)
            self._socket_channels[websocket].add(channel)
        logger.debug("WebSocket client subscribed to channel '%s'", channel)

    async def unsubscribe(self, websocket: WebSocket, channel: str) -> None:
        """Unsubscribe a WebSocket from a specific channel."""
        async with self._lock:
            if channel in self._channels:
                self._channels[channel].discard(websocket)
                if not self._channels[channel]:
                    del self._channels[channel]
            if websocket in self._socket_channels:
                self._socket_channels[websocket].discard(channel)

    async def disconnect(self, websocket: WebSocket) -> None:
        """Remove a disconnected WebSocket from all registered channels."""
        async with self._lock:
            subscribed_channels = list(self._socket_channels.get(websocket, []))
            for channel in subscribed_channels:
                if channel in self._channels:
                    self._channels[channel].discard(websocket)
                    if not self._channels[channel]:
                        del self._channels[channel]
            self._socket_channels.pop(websocket, None)
        logger.debug("WebSocket client disconnected and cleaned up from %d channels.", len(subscribed_channels))

    async def send_personal(self, websocket: WebSocket, message: dict[str, Any]) -> None:
        """Send a JSON message to a single specific client."""
        try:
            await websocket.send_json(message)
            self._total_messages_dispatched += 1
        except Exception as exc:
            logger.warning("Failed to send message to websocket client: %s", exc)

    async def broadcast_to_channel(self, channel: str, message: dict[str, Any]) -> int:
        """Broadcast a JSON message to all subscribers of a specific channel."""
        targets: list[WebSocket] = []
        async with self._lock:
            if channel in self._channels:
                targets = list(self._channels[channel])

        if not targets:
            return 0

        dead_sockets: list[WebSocket] = []
        sent_count = 0

        for ws in targets:
            try:
                await ws.send_json(message)
                sent_count += 1
            except Exception:
                dead_sockets.append(ws)

        if dead_sockets:
            for dead_ws in dead_sockets:
                await self.disconnect(dead_ws)

        self._total_messages_dispatched += sent_count
        return sent_count

    async def broadcast_global(self, message: dict[str, Any]) -> int:
        """Broadcast an event to the default 'global' channel."""
        return await self.broadcast_to_channel("global", message)

    def get_stats(self) -> dict[str, Any]:
        """Return diagnostic metrics for the WebSocket hub."""
        return {
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "total_messages_dispatched": self._total_messages_dispatched,
            "active_channels_count": len(self._channels),
            "active_connections_count": len(self._socket_channels),
            "channels": {channel: len(sockets) for channel, sockets in self._channels.items()},
        }


# Global singleton instance
ws_manager = WebSocketConnectionManager()
