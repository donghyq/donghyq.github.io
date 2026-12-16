#!/usr/bin/env python3
"""
OpenAI-Compatible Transparent Inference Gateway for Agent RL Harness.
- Accepts standard POST /v1/chat/completions from external Coding Harnesses
- Routes by (session_id -> sticky local KV affinity within load_gap window)
- Transparently records exact token_ids, rollout_log_probs, and weight_version
  to eliminate retokenization mismatch on multi-turn RL trajectories.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class ConductorRouter:
    """Minimal KV-affinity router mirroring conductor_router.py load-window logic."""

    def __init__(self, replicas: list[str], load_gap: int = 2) -> None:
        self.replicas = replicas
        self.load_gap = load_gap
        self._lock = threading.Lock()
        self.inflight: dict[str, int] = {r: 0 for r in replicas}
        self.sticky_map: dict[str, str] = {}
        self.weight_version: int = 1
        self.kv_hits: int = 0
        self.total_routed: int = 0

    def route(self, session_id: str) -> tuple[str, bool]:
        with self._lock:
            self.total_routed += 1
            min_load = min(self.inflight.values())
            eligible = [r for r, cnt in self.inflight.items() if cnt <= min_load + self.load_gap]
            preferred = self.sticky_map.get(session_id)
            if preferred and preferred in eligible:
                chosen = preferred
                hit = True
                self.kv_hits += 1
            else:
                chosen = min(eligible, key=lambda r: self.inflight[r])
                self.sticky_map[session_id] = chosen
                hit = False
            self.inflight[chosen] += 1
            return chosen, hit

    def release(self, replica: str) -> None:
        with self._lock:
            self.inflight[replica] = max(0, self.inflight[replica] - 1)


class HarnessGatewayState:
    def __init__(self, replicas: list[str] | None = None) -> None:
        self.router = ConductorRouter(replicas or ["sglang-hybrid-0", "sglang-hybrid-1", "sglang-standalone-0"])
        self.captured_traces: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def handle_completion(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        session_id = headers.get("X-RL-Session-ID") or body.get("user") or "default-session"
        replica, kv_hit = self.router.route(session_id)
        try:
            messages = body.get("messages") or []
            prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
            # Deterministic synthetic token_ids & logprobs for CPU verification
            prompt_ids = [int(hashlib.md5(f"p:{i}:{w}".encode()).hexdigest()[:4], 16) for i, w in enumerate(prompt_text.split()[:64])]
            reply = "Patched KVRingBuffer.put() to evict oldest entry when len(buf) >= cap."
            resp_ids = [int(hashlib.md5(f"r:{i}:{w}".encode()).hexdigest()[:4], 16) for i, w in enumerate(reply.split())]
            logprobs = [round(-0.08 - (i % 5) * 0.03, 4) for i in range(len(resp_ids))]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            record = {
                "session_id": session_id,
                "replica": replica,
                "kv_affinity_hit": kv_hit,
                "weight_version": self.router.weight_version,
                "prompt_token_count": len(prompt_ids),
                "response_token_count": len(resp_ids),
                "response_token_ids": resp_ids,
                "rollout_log_probs": logprobs,
                "gateway_overhead_ms": latency_ms,
            }
            with self._lock:
                self.captured_traces.append(record)

            return {
                "id": f"chatcmpl-rl-{len(self.captured_traces)}",
                "object": "chat.completion",
                "model": body.get("model", "qwen3.5-35b-a3b"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(resp_ids), "total_tokens": len(prompt_ids) + len(resp_ids)},
                "rl_meta": record,
            }
        finally:
            self.router.release(replica)


def start_gateway_server(state: HarnessGatewayState, port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = state.handle_completion(body, dict(self.headers.items()))
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    actual_port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, actual_port
