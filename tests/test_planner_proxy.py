"""Unit tests for InterruptiblePlannerProxy (RUA Planner mid-decode cancellation & re-prefill)."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from liverua.planner_proxy import InterruptiblePlannerProxy


class _MockVllmServer:
    """Minimal streaming OpenAI-compatible mock server to test real socket aborts."""

    def __init__(self, per_attempt_tokens: list[list[str]], token_delay_s: float = 0.05) -> None:
        self.per_attempt_tokens = per_attempt_tokens
        self.token_delay_s = token_delay_s
        self.received_payloads: list[dict[str, Any]] = []
        self.aborted_attempts: list[int] = []
        self.attempt_started_events: list[threading.Event] = [
            threading.Event() for _ in per_attempt_tokens
        ]
        self._lock = threading.Lock()
        self._attempt = 0

        mock = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                data = json.dumps({"data": [{"id": "fast-rua-27b-rl"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with mock._lock:
                    idx = mock._attempt
                    mock._attempt += 1
                    mock.received_payloads.append(payload)

                tokens = mock.per_attempt_tokens[min(idx, len(mock.per_attempt_tokens) - 1)]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                try:
                    for i, tok in enumerate(tokens):
                        chunk = {
                            "id": f"cmpl-attempt-{idx}",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": payload.get("model", "fast-rua-27b-rl"),
                            "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        if i == 1 and idx < len(mock.attempt_started_events):
                            mock.attempt_started_events[idx].set()
                        time.sleep(mock.token_delay_s)
                    done_chunk = {
                        "id": f"cmpl-attempt-{idx}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": payload.get("model", "fast-rua-27b-rl"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    with mock._lock:
                        mock.aborted_attempts.append(idx)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._srv.daemon_threads = True
        self.host, self.port = self._srv.server_address[:2]
        self._thread = threading.Thread(
            target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    @property
    def api_base(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def __enter__(self) -> "_MockVllmServer":
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


def _post_completion(api_base: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{api_base}/chat/completions",
        data=json.dumps({"model": "fast-rua-27b-rl", "messages": messages, "stream": False}).encode(
            "utf-8"
        ),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_normal_completion_and_models_passthrough() -> None:
    with _MockVllmServer([["arm.goto(", "bowl_xyz", ")"]], token_delay_s=0.01) as upstream:
        with InterruptiblePlannerProxy(upstream.api_base) as proxy:
            with urllib.request.urlopen(f"{proxy.api_base}/models", timeout=5.0) as r:
                models = json.loads(r.read().decode("utf-8"))
            assert models["data"][0]["id"] == "fast-rua-27b-rl"

            # Preempting while idle returns False and leaves next request untouched.
            assert proxy.preempt_decode("noop", "should be ignored") is False

            res = _post_completion(
                proxy.api_base, [{"role": "user", "content": "Pick up the bowl."}]
            )
            assert res["choices"][0]["message"]["content"] == "arm.goto(bowl_xyz)"
            assert "liverua_decode_preempts" not in res
            assert proxy.metrics.total_requests == 1
            assert proxy.metrics.decode_preempts == 0
            assert upstream.received_payloads[0]["stream"] is True


def test_mid_decode_preemption_aborts_stale_plan_and_replans() -> None:
    stale_tokens = ["STALE_", "OLD_", "BOWL_", "PLAN_", "NEVER_", "EXEC"]
    fresh_tokens = ["arm.goto(", "ketchup_xyz", ")"]
    with _MockVllmServer([stale_tokens, fresh_tokens], token_delay_s=0.12) as upstream:
        with InterruptiblePlannerProxy(upstream.api_base) as proxy:
            out_box: dict[str, Any] = {}

            def _call_s2() -> None:
                out_box["res"] = _post_completion(
                    proxy.api_base,
                    [
                        {"role": "system", "content": "You are Fast-RUA."},
                        {"role": "user", "content": "Pick up the bowl."},
                    ],
                )

            t = threading.Thread(target=_call_s2)
            t.start()

            assert upstream.attempt_started_events[0].wait(timeout=3.0)
            assert proxy.is_decoding is True

            fired = proxy.preempt_decode(
                reason="human_redirect",
                speech="Switching to the ketchup bottle.",
                guidance="Abort the bowl and pick up the ketchup bottle instead.",
                fresh_image_b64="AAAA",
            )
            assert fired is True

            t.join(timeout=5.0)
            assert not t.is_alive()

            res = out_box["res"]
            # Stale tokens must be completely discarded; only the replanned output is returned.
            assert res["choices"][0]["message"]["content"] == "arm.goto(ketchup_xyz)"
            assert res["liverua_decode_preempts"] == 1
            assert proxy.metrics.decode_preempts == 1
            assert proxy.metrics.discarded_chunks >= 1
            assert proxy.metrics.last_abort_ms is not None
            assert proxy.metrics.last_abort_ms < 250.0

            # Second attempt must preserve exact prior prefix (for vLLM APC) + append update.
            assert len(upstream.received_payloads) == 2
            msgs0 = upstream.received_payloads[0]["messages"]
            msgs1 = upstream.received_payloads[1]["messages"]
            assert msgs1[:2] == msgs0
            assert len(msgs1) == 3
            assert msgs1[2]["role"] == "user"
            assert isinstance(msgs1[2]["content"], list)
            assert "DECODE_PREEMPTED" in msgs1[2]["content"][0]["text"]
            assert "ketchup bottle" in msgs1[2]["content"][0]["text"]
            assert msgs1[2]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"


def test_double_mid_decode_preemption_coalesces_cleanly() -> None:
    attempts = [
        ["STALE_A1", "STALE_A2", "STALE_A3", "STALE_A4"],
        ["STALE_B1", "STALE_B2", "STALE_B3", "STALE_B4"],
        ["arm.goto(final_target)"],
    ]
    with _MockVllmServer(attempts, token_delay_s=0.12) as upstream:
        with InterruptiblePlannerProxy(upstream.api_base) as proxy:
            out_box: dict[str, Any] = {}
            t = threading.Thread(
                target=lambda: out_box.setdefault(
                    "res",
                    _post_completion(
                        proxy.api_base, [{"role": "user", "content": "Pick A."}]
                    ),
                )
            )
            t.start()

            assert upstream.attempt_started_events[0].wait(timeout=3.0)
            assert proxy.preempt_decode("human_redirect", "Switch to B.") is True

            assert upstream.attempt_started_events[1].wait(timeout=3.0)
            assert proxy.preempt_decode("human_redirect", "Actually switch to final_target.") is True

            t.join(timeout=5.0)
            assert out_box["res"]["choices"][0]["message"]["content"] == "arm.goto(final_target)"
            assert out_box["res"]["liverua_decode_preempts"] == 2
            assert proxy.metrics.decode_preempts == 2
            assert len(upstream.received_payloads) == 3
