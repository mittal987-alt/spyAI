/**
 * frontend/src/hooks/useWebSocket.ts
 * Robust, auto-reconnecting WebSocket hook supporting multi-channel pub/sub,
 * heartbeats, and message handling.
 */

import { useCallback, useEffect, useRef, useState } from "react";

export type WebSocketStatus = "connecting" | "connected" | "disconnected" | "error";

export interface WebSocketMessage {
  type: string;
  channel?: string;
  [key: string]: any;
}

interface UseWebSocketOptions {
  channel?: string; // defaults to "global"
  path?: string; // defaults to "/ws/live"
  onMessage?: (data: WebSocketMessage) => void;
  enabled?: boolean;
}

function getWebSocketUrl(path: string): string {
  const envBase = import.meta.env.VITE_API_BASE_URL;
  if (envBase) {
    const url = new URL(envBase);
    const wsProto = url.protocol === "https:" ? "wss:" : "ws:";
    return `${wsProto}//${url.host}${path}`;
  }
  const isSecure = window.location.protocol === "https:";
  const wsProto = isSecure ? "wss:" : "ws:";
  // If Vite dev server on port 5173, point directly to backend at port 8000
  const host = window.location.port === "5173" || window.location.port === "3000"
    ? `${window.location.hostname}:8000`
    : window.location.host;
  return `${wsProto}//${host}${path}`;
}

export function useWebSocket(options: UseWebSocketOptions = {}) {
  const { path = "/ws/live", channel = "global", onMessage, enabled = true } = options;
  const [status, setStatus] = useState<WebSocketStatus>("disconnected");
  const [lastMessage, setLastMessage] = useState<WebSocketMessage | null>(null);

  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pingIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const backoffRef = useRef(1000);
  const onMessageRef = useRef(onMessage);
  onMessageRef.current = onMessage;

  const sendMessage = useCallback((payload: Record<string, any>) => {
    if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify(payload));
    }
  }, []);

  const subscribe = useCallback(
    (targetChannel: string) => {
      sendMessage({ action: "subscribe", channel: targetChannel });
    },
    [sendMessage],
  );

  const unsubscribe = useCallback(
    (targetChannel: string) => {
      sendMessage({ action: "unsubscribe", channel: targetChannel });
    },
    [sendMessage],
  );

  const connect = useCallback(() => {
    if (!enabled) return;

    if (socketRef.current) {
      socketRef.current.close();
      socketRef.current = null;
    }

    setStatus("connecting");
    const wsUrl = getWebSocketUrl(path);

    try {
      const ws = new WebSocket(wsUrl);
      socketRef.current = ws;

      ws.onopen = () => {
        setStatus("connected");
        backoffRef.current = 1000;

        // If specific channel requested on global endpoint, subscribe
        if (channel !== "global" && path === "/ws/live") {
          ws.send(JSON.stringify({ action: "subscribe", channel }));
        }

        // Start ping interval to keep connection alive
        if (pingIntervalRef.current) clearInterval(pingIntervalRef.current);
        pingIntervalRef.current = setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ action: "ping" }));
          }
        }, 15000);
      };

      ws.onmessage = (event) => {
        try {
          const data: WebSocketMessage = JSON.parse(event.data);
          if (data.type === "pong") return; // ignore keepalive pong
          setLastMessage(data);
          if (onMessageRef.current) {
            onMessageRef.current(data);
          }
        } catch (err) {
          console.warn("Failed to parse WebSocket JSON payload:", event.data, err);
        }
      };

      ws.onerror = () => {
        setStatus("error");
      };

      ws.onclose = () => {
        setStatus("disconnected");
        if (pingIntervalRef.current) {
          clearInterval(pingIntervalRef.current);
          pingIntervalRef.current = null;
        }

        // Auto-reconnect with exponential backoff up to 10s
        if (enabled) {
          const timeout = Math.min(backoffRef.current, 10000);
          backoffRef.current = Math.min(backoffRef.current * 1.5, 10000);
          reconnectTimeoutRef.current = setTimeout(() => {
            connect();
          }, timeout);
        }
      };
    } catch {
      setStatus("error");
    }
  }, [enabled, path, channel]);

  useEffect(() => {
    connect();

    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (pingIntervalRef.current) clearInterval(pingIntervalRef.current);
      if (socketRef.current) {
        socketRef.current.close();
        socketRef.current = null;
      }
    };
  }, [connect]);

  return {
    status,
    isConnected: status === "connected",
    lastMessage,
    sendMessage,
    subscribe,
    unsubscribe,
    reconnect: connect,
  };
}
