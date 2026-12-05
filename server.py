"""Production ASGI entrypoint with transparent live-match recording.

Besides observing Battlesnake traffic, this wrapper exposes a tiny read-only
learning endpoint. The scheduled GitHub learner downloads completed replay data
before training, so Render's ephemeral filesystem is not the long-term store.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any

from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from main import app as tactical_app
from live_recorder import record_end, record_move, record_start
from replay_stream import replay_export_chunks


class LiveReplayMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("method") == "GET" and scope.get("path") == "/learning/replays":
            try:
                limit = max(1, min(500, int(os.getenv("BATTLESNAKE_REPLAY_EXPORT_LIMIT", "250"))))
            except ValueError:
                limit = 250
            await send({"type": "http.response.start", "status": 200, "headers": [
                (b"content-type", b"application/json"),
                (b"cache-control", b"no-store"),
            ]})
            async for chunk in iterate_in_threadpool(replay_export_chunks(limit)):
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return

        if scope.get("type") != "http" or scope.get("method") != "POST" or scope.get("path") not in {"/start", "/move", "/end"}:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        more = True
        while more:
            message = await receive()
            if message.get("type") == "http.disconnect":
                # The client cancelled before sending the complete body.
                return
            if message.get("type") != "http.request":
                continue
            chunks.append(message.get("body", b""))
            more = bool(message.get("more_body", False))
        request_body = b"".join(chunks)
        replayed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replayed
            if replayed:
                return {"type": "http.request", "body": b"", "more_body": False}
            replayed = True
            return {"type": "http.request", "body": request_body, "more_body": False}

        response_chunks: list[bytes] = []

        async def capture_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.body":
                response_chunks.append(message.get("body", b""))
            await send(message)

        started = time.monotonic()
        await self.app(scope, replay_receive, capture_send)
        latency_ms = (time.monotonic() - started) * 1000.0

        try:
            state = json.loads(request_body.decode("utf-8"))
            path = scope["path"]
            if path == "/start":
                await run_in_threadpool(record_start, state)
            elif path == "/end":
                await run_in_threadpool(record_end, state)
            else:
                response = json.loads(b"".join(response_chunks).decode("utf-8"))
                move = response.get("move")
                if move in {"up", "down", "left", "right"}:
                    await run_in_threadpool(record_move, state, move, latency_ms)
        except Exception:
            # Telemetry must never cost a live game.
            pass


app = LiveReplayMiddleware(tactical_app)
