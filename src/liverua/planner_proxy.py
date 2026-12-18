"""Transparent OpenAI-compatible HTTP proxy for interrupting RUA Planner decoding mid-flight.

Note: This is an optional standalone, unit-tested mid-decode cancellation proxy
(not active by default inside the reported LIBERO-Live, RoboDojo, or real-robot
benchmark loops, which invoke the frozen planner directly at turn boundaries).

Unmodified turn-based RUAs (e.g., Fast-RUA, PEAR) call ``/v1/chat/completions``
synchronously and block for 1--4 s while decoding executable code. If the Streaming
Monitor detects a physical disturbance or a new human redirect *during* that decode
window, :class:`InterruptiblePlannerProxy`:

1. Upgrades the upstream vLLM / SGLang call to SSE (``stream=True``) while
   exposing a standard OpenAI ``/v1/chat/completions`` endpoint to the Frozen RUA Planner.
2. On :meth:`preempt_decode`, immediately shuts down the active upstream socket
   so vLLM aborts generation at the next decode step and releases KV cache.
3. Discards all stale partial tokens so the RUA's conversation history is never
   polluted by superseded plans.
4. Appends the updated semantic guidance (and optional fresh RGB observation)
   to the request's ``messages`` (preserving the prior prefix for vLLM APC
   prefix-cache reuse) and seamlessly re-runs generation before returning a
   clean completion to the unmodified RUA Planner client.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


@dataclass
class DecodePreemptSignal:
    """Payload injected by the Streaming Monitor when preempting an in-flight planner decode."""

    reason: str
    guidance: str
    speech: str = ""
    fresh_image_b64: str | None = None
    timestamp: float = 0.0


@dataclass
class DecodeProxyMetrics:
    """Runtime telemetry for RUA Planner decode-phase preemption."""

    total_requests: int = 0
    decode_preempts: int = 0
    discarded_chunks: int = 0
    last_abort_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "decode_preempts": self.decode_preempts,
            "discarded_chunks": self.discarded_chunks,
            "last_abort_ms": self.last_abort_ms,
        }


class _DecodeAborted(Exception):
    """Internal control-flow signal raised when an upstream SSE decode is canceled."""

    def __init__(self, signal: DecodePreemptSignal, discarded_chunks: int) -> None:
        super().__init__(signal.reason)
        self.signal = signal
        self.discarded_chunks = discarded_chunks


def _append_preempt_update(
    messages: list[dict[str, Any]],
    signal: DecodePreemptSignal,
) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` with the decode-preemption update appended."""
    updated = list(messages)
    text = (
        f"[DECODE_PREEMPTED] Previous in-flight planning was aborted before execution. "
        f"Reason={signal.reason}. "
        + (f"Monitor/Human: {signal.speech} " if signal.speech else "")
        + (f"Updated guidance: {signal.guidance} " if signal.guidance else "")
        + "Replan directly from the latest workspace state and ignore the superseded plan."
    )
    if signal.fresh_image_b64:
        content: Any = [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{signal.fresh_image_b64}"},
            },
        ]
    else:
        content = text
    updated.append({"role": "user", "content": content})
    return updated


class InterruptiblePlannerProxy:
    """Local OpenAI-compatible proxy enabling mid-decode cancellation for the Frozen RUA Planner.

    Point any unmodified RUA planner at ``proxy.api_base`` (e.g.,
    ``http://127.0.0.1:<port>/v1``). While a completion is in flight, the Streaming Monitor
    can call :meth:`preempt_decode` to abort the stale upstream SSE decode,
    discard partial tokens, and transparently re-plan with updated context.
    """

    def __init__(
        self,
        upstream_api_base: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_s: float = 120.0,
        max_restarts: int = 5,
    ) -> None:
        self.upstream_api_base = upstream_api_base.rstrip("/")
        parsed = urlparse(self.upstream_api_base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Unsupported upstream_api_base: {upstream_api_base!r}")
        self._upstream_scheme = parsed.scheme
        self._upstream_host = parsed.hostname
        self._upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._upstream_prefix = parsed.path.rstrip("/")
        self.timeout_s = timeout_s
        self.max_restarts = max_restarts

        self._lock = threading.Lock()
        self._in_flight = False
        self._cancel_evt = threading.Event()
        self._pending_signal: DecodePreemptSignal | None = None
        self._active_conn: http.client.HTTPConnection | None = None
        self._abort_requested_at: float | None = None
        self.metrics = DecodeProxyMetrics()

        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        self.host, self.port = self._server.server_address[:2]
        self._thread: threading.Thread | None = None

    @property
    def api_base(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def is_decoding(self) -> bool:
        with self._lock:
            return self._in_flight

    def start(self) -> "InterruptiblePlannerProxy":
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
                name="liverua-planner-proxy",
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._abort_active_socket()
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> "InterruptiblePlannerProxy":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def preempt_decode(
        self,
        reason: str,
        guidance: str,
        *,
        speech: str = "",
        fresh_image_b64: str | None = None,
    ) -> bool:
        """Abort the currently decoding RUA Planner request if one is in flight.

        Returns ``True`` if an in-flight decode was actively interrupted, or
        ``False`` if the planner was idle (no signal is queued when idle).
        """
        sig = DecodePreemptSignal(
            reason=reason,
            guidance=guidance,
            speech=speech,
            fresh_image_b64=fresh_image_b64,
            timestamp=time.perf_counter(),
        )
        with self._lock:
            if not self._in_flight:
                return False
            self._pending_signal = sig
            self._abort_requested_at = time.perf_counter()
            self._cancel_evt.set()
            conn = self._active_conn
        self._close_conn_immediately(conn)
        return True

    def _abort_active_socket(self) -> None:
        with self._lock:
            self._cancel_evt.set()
            conn = self._active_conn
        self._close_conn_immediately(conn)

    @staticmethod
    def _close_conn_immediately(conn: http.client.HTTPConnection | None) -> None:
        if conn is None:
            return
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        try:
            conn.close()
        except Exception:
            pass

    def _open_upstream_conn(self) -> http.client.HTTPConnection:
        if self._upstream_scheme == "https":
            return http.client.HTTPSConnection(
                self._upstream_host, self._upstream_port, timeout=self.timeout_s
            )
        return http.client.HTTPConnection(
            self._upstream_host, self._upstream_port, timeout=self.timeout_s
        )

    def _upstream_path(self, req_path: str) -> str:
        # Avoid duplicating /v1 when both upstream_api_base and req_path carry it.
        if self._upstream_prefix.endswith("/v1") and req_path.startswith("/v1"):
            return self._upstream_prefix + req_path[3:]
        return self._upstream_prefix + req_path

    def _stream_once(
        self,
        req_path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        """Run one upstream streaming chat-completion call, raising _DecodeAborted on cancel."""
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        body = json.dumps(stream_payload).encode("utf-8")

        conn = self._open_upstream_conn()
        with self._lock:
            self._active_conn = conn

        chunks_seen = 0
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        role = "assistant"
        finish_reason = "stop"
        comp_id = "chatcmpl-liverua"
        model_name = str(payload.get("model", ""))
        created = int(time.time())
        usage: dict[str, Any] | None = None

        try:
            if self._cancel_evt.is_set():
                sig = self._consume_pending_signal()
                raise _DecodeAborted(sig, 0)

            fwd_headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            auth = headers.get("Authorization")
            if auth:
                fwd_headers["Authorization"] = auth

            conn.request("POST", self._upstream_path(req_path), body=body, headers=fwd_headers)
            resp = conn.getresponse()
            if resp.status >= 400:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Upstream HTTP {resp.status}: {err_body[:400]}")

            content_type = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" not in content_type:
                raw_json = resp.read().decode("utf-8", errors="replace")
                if self._cancel_evt.is_set():
                    sig = self._consume_pending_signal()
                    raise _DecodeAborted(sig, chunks_seen)
                return json.loads(raw_json)

            while True:
                if self._cancel_evt.is_set():
                    sig = self._consume_pending_signal()
                    raise _DecodeAborted(sig, chunks_seen)
                raw_line = resp.readline()
                if not raw_line:
                    if self._cancel_evt.is_set():
                        sig = self._consume_pending_signal()
                        raise _DecodeAborted(sig, chunks_seen)
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                chunks_seen += 1
                if evt.get("id"):
                    comp_id = str(evt["id"])
                if evt.get("model"):
                    model_name = str(evt["model"])
                if evt.get("created"):
                    created = int(evt["created"])
                if evt.get("usage"):
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    if delta.get("role"):
                        role = str(delta["role"])
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(str(delta["reasoning_content"]))

            if self._cancel_evt.is_set():
                sig = self._consume_pending_signal()
                raise _DecodeAborted(sig, chunks_seen)

        except (OSError, http.client.HTTPException) as exc:
            if self._cancel_evt.is_set():
                sig = self._consume_pending_signal()
                raise _DecodeAborted(sig, chunks_seen) from exc
            raise
        finally:
            with self._lock:
                if self._active_conn is conn:
                    self._active_conn = None
            try:
                conn.close()
            except Exception:
                pass

        message: dict[str, Any] = {"role": role, "content": "".join(content_parts)}
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        result: dict[str, Any] = {
            "id": comp_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage is not None:
            result["usage"] = usage
        return result

    def _consume_pending_signal(self) -> DecodePreemptSignal:
        with self._lock:
            sig = self._pending_signal or DecodePreemptSignal(
                reason="decode_canceled", guidance=""
            )
            self._pending_signal = None
            self._cancel_evt.clear()
            if self._abort_requested_at is not None:
                self.metrics.last_abort_ms = round(
                    (time.perf_counter() - self._abort_requested_at) * 1000.0, 2
                )
                self._abort_requested_at = None
            return sig

    def handle_chat_completion(
        self,
        req_path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        """Serve one RUA Planner completion with transparent mid-decode abort & replan."""
        cur_payload = dict(payload)
        restarts = 0
        with self._lock:
            self.metrics.total_requests += 1
            self._in_flight = True
            self._cancel_evt.clear()
            self._pending_signal = None
            self._abort_requested_at = None

        try:
            while True:
                try:
                    result = self._stream_once(req_path, cur_payload, headers)
                    if restarts > 0:
                        result["liverua_decode_preempts"] = restarts
                    return result
                except _DecodeAborted as aborted:
                    restarts += 1
                    with self._lock:
                        self.metrics.decode_preempts += 1
                        self.metrics.discarded_chunks += aborted.discarded_chunks
                    if restarts > self.max_restarts:
                        raise RuntimeError(
                            f"Exceeded max_restarts ({self.max_restarts}) during decode preemption"
                        ) from aborted
                    cur_payload = dict(cur_payload)
                    cur_payload["messages"] = _append_preempt_update(
                        cur_payload.get("messages") or [], aborted.signal
                    )
        finally:
            with self._lock:
                self._in_flight = False
                self._active_conn = None
                self._cancel_evt.clear()
                self._pending_signal = None

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                conn = proxy._open_upstream_conn()
                try:
                    hdrs = {}
                    if self.headers.get("Authorization"):
                        hdrs["Authorization"] = self.headers["Authorization"]
                    conn.request("GET", proxy._upstream_path(self.path), headers=hdrs)
                    resp = conn.getresponse()
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header(
                        "Content-Type", resp.getheader("Content-Type") or "application/json"
                    )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                finally:
                    conn.close()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    err = json.dumps({"error": f"Invalid JSON: {exc}"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if self.path.rstrip("/").endswith("/chat/completions"):
                    try:
                        hdrs = {k: v for k, v in self.headers.items()}
                        res = proxy.handle_chat_completion(self.path, payload, hdrs)
                        out = json.dumps(res).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                    except Exception as exc:
                        err = json.dumps({"error": str(exc)}).encode("utf-8")
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                else:
                    err = json.dumps({"error": f"Unsupported POST path: {self.path}"}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

        return _Handler
