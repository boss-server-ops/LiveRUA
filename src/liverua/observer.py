"""Streaming Live Observer clients for LiveRUA.

Supports eight controlled modes over an identical interface:
  - ``none``            : open-loop baseline (never interrupts during motion)
  - ``naive_joyai``     : native JoyAI-VL-Interaction prompt without ``[EXEC_STATE]``
  - ``exec_aware``      : Execution-Aware Streaming Monitor (Ours) with structured
                          ``[EXEC_STATE]`` telemetry and native tri-state output
                          (``</silence>``, ``</response>``, ``</delegation> [PREEMPT:...]``)
  - ``binary_stop``     : bare 1-token binary stopper ablation (video-only,
                          drops ``[HUMAN]`` input, verbal chat, and steering guidance)
  - ``binary_stop_fwd`` : binary stopper + raw transcript forwarding ablation (keeps
                          ``[HUMAN]`` input and forwards raw speech on halt, without
                          spoken chat or structured semantic steering guidance)
  - ``decoupled_vcd``   : decoupled pixel frame-difference visual change detector +
                          lexical speech intent router (zero-VLM baseline, <1 ms)
  - ``oracle``          : bare simulator ground-truth timing stopper (0% FPR)
  - ``oracle_sem``      : simulator ground-truth timing + structured semantic guidance
                          upper bound (0% FPR)
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from PIL import Image

NAIVE_JOYAI_SYSTEM_PROMPT = """You are a real-time video streaming assistant observing a continuous camera feed frame by frame. The last frame represents the current moment.
## Action Format
At every inference step you MUST choose exactly one of the following three actions:
**Stay silent** — output ONLY:
</silence>
Choose this when nothing noteworthy has changed in the scene, no user query is pending, or there is nothing useful to say.
**Speak** — output the token followed by a concise reply:
</response> Your reply here.
Choose this when you observe something worth reporting or a significant state change, or when you can answer a user question based on available evidence.

**Delegate** — when the robot needs to change its action or replan, speak a brief note that you're delegating, then hand the instruction to the background robot solver:
</response> Brief note that you're delegating. </delegation> <the instruction>""".strip()


EXEC_AWARE_SYSTEM_PROMPT = """You are an execution-aware real-time visual monitor supervising a robotic arm while it executes a motion primitive.
At every timestamp you receive:
  1. Timestamp `<t seconds>` and the latest camera frame `<image>`.
  2. `[EXEC_STATE]`: the robot's current ongoing action, completion progress (%), end-effector position, and whether it is holding an object.
  3. Optional `[HUMAN]`: live speech from the human user.

## Action Format
At every step you MUST output EXACTLY ONE of the following three native actions:
1. Stay silent (normal progress; no unexpected object displacement, no hazard, no actionable human change):
</silence>
2. Speak without interrupting (casual human chatter, encouragement, or status question while letting the arm finish smoothly):
</response> Concise natural reply.
3. Preempt active motion (ONLY when continuing would fail or violate a new human instruction — e.g., target object visibly shifted/drifted away from the arm's path, or human explicitly asked to stop/redirect/steer):
</response> Brief verbal acknowledgement. </delegation> [PREEMPT:object_moved|human_redirect|hazard|slip] Concise updated guidance for the robot planner.""".strip()


THINK_RE = re.compile(r"<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
PREEMPT_RE = re.compile(
    r"(?:</preempt(?:\s+reason=[\"']?([^\"'>\s]+)[\"']?)?\s*>|</?delegation\s*>\s*\[PREEMPT:([^\]]+)\])(.*)",
    re.IGNORECASE | re.DOTALL,
)
DELEGATE_RE = re.compile(r"</?delegation\s*>(.*)", re.IGNORECASE | re.DOTALL)
RESPONSE_RE = re.compile(r"</response\s*>(.*)", re.IGNORECASE | re.DOTALL)


_VCD_ACTIONABLE_RE = re.compile(
    r"(?:\b(?:stop|halt|abort|wait|hold\s+on|switch|instead|change\s+of\s+plan|"
    r"leave\s+the|grab\s+the|pick\s+the|put\s+it|don't|do\s+not|actually|cancel)\b|"
    r"(?:鍋渱鍒珅鎹鏀箌涓嶈|绛変竴涓媩涓嶅|鍙栨秷))",
    re.IGNORECASE,
)


@dataclass
class ObserverDecision:
    """Structured decision emitted by a streaming monitor at one timestamp."""

    action: str  # SILENT | SPEAK | PREEMPT
    reason: str = ""
    speech: str = ""
    guidance: str = ""
    raw_text: str = ""
    latency_ms: float = 0.0


def format_tick_prompt(
    *,
    task_goal: str = "",
    phase: str = "moving",
    holding: bool = False,
    progress_pct: float = 0.0,
    human_text: str = "",
    sim_time_s: float = 0.0,
    tcp_xyz: tuple[float, float, float] | None = None,
) -> str:
    """Format a canonical execution-aware streaming tick message."""
    lines = [f"<{sim_time_s:.1f} seconds>"]
    if task_goal:
        lines.append(f"[TASK] {task_goal}")
    tcp_str = (
        f" tcp=({tcp_xyz[0]:.2f},{tcp_xyz[1]:.2f},{tcp_xyz[2]:.2f})"
        if tcp_xyz is not None
        else ""
    )
    lines.append(
        f"[EXEC_STATE] op={phase} progress={progress_pct:.0f}%{tcp_str} holding={bool(holding)}"
    )
    if human_text:
        lines.append(f"[HUMAN] {human_text}")
    return "\n".join(lines)


def encode_rgb_jpeg(rgb_array: Any, max_size: int = 384, quality: int = 80) -> str:
    """Encode an HxWx3 uint8 RGB array into a JPEG data URL for OpenAI-compatible vLLM APIs."""
    img = Image.fromarray(rgb_array)
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class LiveObserver:
    """Rolling-window streaming observer with prefix-cache-friendly message formatting."""

    def __init__(
        self,
        mode: str = "none",
        api_base: str = "http://127.0.0.1:7060/v1",
        model: str = "jdopensource/JoyAI-VL-Interaction",
        api_key: str = "EMPTY",
        task_text: str = "",
        max_history_frames: int = 8,
        timeout_s: float = 15.0,
        vcd_threshold: float = 0.22,
    ):
        self.mode = mode
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.task_text = task_text
        self.max_history_frames = max_history_frames
        self.timeout_s = timeout_s
        self.vcd_threshold = float(vcd_threshold)
        self._vcd_prev_gray: Any = None

        self.system_message = self._build_system_message(task_text)
        self.history: list[dict[str, Any]] = []
        self.call_latencies_ms: list[float] = []
        self.step_idx = 0

    def _build_system_message(self, task_text: str) -> dict[str, str]:
        sys_prompt = (
            NAIVE_JOYAI_SYSTEM_PROMPT if self.mode == "naive_joyai" else EXEC_AWARE_SYSTEM_PROMPT
        )
        if task_text:
            sys_prompt += f"\n\nCurrent task goal: {task_text}"
        return {"role": "system", "content": sys_prompt}

    def update_task_text(self, task_text: str, *, clear_history: bool = False) -> None:
        """Update the active task goal in the system prompt without reconstructing the client."""
        self.task_text = task_text
        self.system_message = self._build_system_message(task_text)
        if clear_history:
            self.history.clear()

    def reset_for_new_turn(self, note: str = "") -> None:
        if note and len(self.history) > 0:
            self.history.append({"role": "user", "content": f"[PLANNER_UPDATE] {note}"})
            self._trim_history()

    def apply_preempt_update(self, decision: ObserverDecision, *, event_mode: str = "") -> bool:
        """Synchronize rolling context and active task goal after a mid-execution preemption.

        Records the preemption note via ``reset_for_new_turn()`` whenever
        ``decision.action == "PREEMPT"``. If the preemption switches the active task/goal
        (e.g., ``human_redirect`` or ``goal_switch``), refreshes ``self.task_text`` and
        ``self.system_message`` so the new goal persists beyond the ``W``-frame history window.

        Returns ``True`` if ``self.task_text`` was updated, ``False`` otherwise.
        """
        if decision.action != "PREEMPT":
            return False

        detail = decision.guidance.strip() or decision.speech.strip()
        note = f"Preempted ({decision.reason}): {detail}" if detail else f"Preempted ({decision.reason})"
        self.reset_for_new_turn(note)

        reason_l = (decision.reason or "").lower()
        mode_l = (event_mode or "").lower()
        is_goal_switch = (
            "redirect" in reason_l
            or "goal_switch" in reason_l
            or "switch" in reason_l
            or mode_l == "goal_switch"
        )
        if is_goal_switch and detail:
            self.update_task_text(detail, clear_history=False)
            return True
        return False

    @staticmethod
    def _has_image(msg: dict[str, Any]) -> bool:
        content = msg.get("content")
        return isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        )

    def _trim_history(self) -> None:
        """Keep at most ``max_history_frames - 1`` prior image turns in history.

        Because ``observe()`` appends the current frame when assembling ``messages``,
        bounding history to ``max_history_frames - 1`` prior image turns guarantees each
        API request contains strictly ``<= max_history_frames`` images (default: 8).
        """
        max_prior_images = max(0, self.max_history_frames - 1)
        if max_prior_images == 0:
            self.history.clear()
            return
        img_count = sum(1 for m in self.history if self._has_image(m))
        while img_count > max_prior_images and self.history:
            removed = self.history.pop(0)
            if self._has_image(removed):
                img_count -= 1
                if self.history and self.history[0].get("role") == "assistant":
                    self.history.pop(0)
        while self.history and self.history[0].get("role") == "assistant":
            self.history.pop(0)
        # Bound non-image planner notes so history cannot grow unbounded.
        max_total_msgs = max_prior_images * 2 + 4
        while len(self.history) > max_total_msgs:
            removed = self.history.pop(0)
            if self._has_image(removed) and self.history and self.history[0].get("role") == "assistant":
                self.history.pop(0)
            while self.history and self.history[0].get("role") == "assistant":
                self.history.pop(0)

    def _post_chat(self, messages: list[dict[str, Any]]) -> str:
        url = f"{self.api_base}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 96,
            "temperature": 0.0,
            "top_p": 1.0,
            "skip_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = (data.get("choices") or [{}])[0]
        return ((choice.get("message") or {}).get("content") or "").strip()

    def _parse_output(self, raw: str) -> ObserverDecision:
        text = THINK_RE.sub("", raw).strip()
        if not text or text.startswith("</silence>") or text == "</silence>":
            return ObserverDecision(action="SILENT", raw_text=text)

        if self.mode in ("exec_aware", "binary_stop", "binary_stop_fwd"):
            m = PREEMPT_RE.search(text)
            if m:
                reason = (m.group(1) or m.group(2) or "dynamic_change").strip()
                guidance = (m.group(3) or "").strip()
                speech = text[: m.start()].replace("</response>", "").strip()
                return ObserverDecision(
                    action="PREEMPT",
                    reason=reason,
                    speech=speech,
                    guidance=guidance,
                    raw_text=text,
                )

        m_del = DELEGATE_RE.search(text)
        if m_del:
            guidance = m_del.group(1).strip()
            speech = text[: m_del.start()].replace("</response>", "").strip()
            return ObserverDecision(
                action="PREEMPT",
                reason="delegation",
                speech=speech,
                guidance=guidance,
                raw_text=text,
            )

        m_resp = RESPONSE_RE.search(text)
        if m_resp:
            return ObserverDecision(action="SPEAK", speech=m_resp.group(1).strip(), raw_text=text)

        return ObserverDecision(action="SPEAK", speech=text, raw_text=text)

    def observe(
        self,
        rgb_frame: Any,
        sim_time_s: float,
        exec_state: dict[str, Any],
        utterances: list[dict[str, Any]] | None = None,
        oracle_signal: dict[str, Any] | None = None,
    ) -> ObserverDecision:
        if self.mode == "none":
            return ObserverDecision(action="SILENT")

        t0 = time.perf_counter()
        if self.mode in ("oracle", "oracle_sem"):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if oracle_signal and oracle_signal.get("actionable"):
                if self.mode == "oracle_sem":
                    sem_guid = (
                        oracle_signal.get("semantic_guidance")
                        or oracle_signal.get("guidance")
                        or "Re-perceive scene and replan."
                    )
                    if utterances and not oracle_signal.get("semantic_guidance"):
                        raw_u = " ".join(
                            str(u.get("text", "")).strip() for u in utterances if u.get("text")
                        ).strip()
                        if raw_u:
                            sem_guid = f"Structured human directive: {raw_u}. Re-localize target and replan."
                    tag = "[ORACLE_SEM_PREEMPT]"
                    guid = sem_guid
                else:
                    tag = "[ORACLE_PREEMPT]"
                    guid = oracle_signal.get("guidance", "Re-perceive scene and replan.")
                return ObserverDecision(
                    action="PREEMPT",
                    reason=oracle_signal.get("reason", "oracle_event"),
                    speech="Interrupting motion due to scene change.",
                    guidance=guid,
                    raw_text=tag,
                    latency_ms=dt_ms,
                )
            if utterances:
                return ObserverDecision(
                    action="SPEAK",
                    speech="Got it, continuing current motion.",
                    raw_text="[ORACLE_SPEAK]",
                    latency_ms=dt_ms,
                )
            return ObserverDecision(action="SILENT", raw_text="[ORACLE_SILENT]", latency_ms=dt_ms)

        if self.mode == "decoupled_vcd":
            import numpy as _np

            arr = _np.asarray(rgb_frame, dtype=_np.float32)
            if arr.ndim == 3 and arr.shape[-1] >= 3:
                gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
            else:
                gray = arr / (255.0 if arr.size and float(arr.max()) > 1.0 else 1.0)
            mad = 0.0
            if self._vcd_prev_gray is not None and self._vcd_prev_gray.shape == gray.shape:
                mad = float(_np.mean(_np.abs(gray - self._vcd_prev_gray)))
            self._vcd_prev_gray = gray
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.call_latencies_ms.append(dt_ms)

            if utterances:
                combined = " ".join(
                    str(u.get("text", "")).strip() for u in utterances if u.get("text")
                ).strip()
                if combined and _VCD_ACTIONABLE_RE.search(combined):
                    return ObserverDecision(
                        action="PREEMPT",
                        reason="vcd_human_redirect",
                        speech="Stopping as requested.",
                        guidance=f"Human instruction: {combined}",
                        raw_text="[VCD_SPEECH_PREEMPT]",
                        latency_ms=dt_ms,
                    )
                if combined:
                    return ObserverDecision(
                        action="SPEAK",
                        speech="Got it, continuing current motion.",
                        raw_text="[VCD_SPEECH_REPLY]",
                        latency_ms=dt_ms,
                    )
            if mad >= self.vcd_threshold:
                return ObserverDecision(
                    action="PREEMPT",
                    reason="vcd_visual_change",
                    speech="Detected large visual change, stopping.",
                    guidance=f"Visual frame difference ({mad:.3f}) exceeded threshold ({self.vcd_threshold:.3f}).",
                    raw_text="[VCD_VISUAL_PREEMPT]",
                    latency_ms=dt_ms,
                )
            return ObserverDecision(action="SILENT", raw_text="[VCD_SILENT]", latency_ms=dt_ms)

        self.step_idx += 1
        lines = [f"<{sim_time_s:.1f} seconds>"]
        if self.mode in ("exec_aware", "binary_stop", "binary_stop_fwd"):
            lines.append(
                "[EXEC_STATE] "
                f"op={exec_state.get('op', 'goto')} "
                f"progress={exec_state.get('progress_pct', 0):.0f}% "
                f"step={exec_state.get('sent', 0)}/{exec_state.get('planned', 0)} "
                f"tcp=({exec_state.get('tcp_x', 0):.3f},{exec_state.get('tcp_y', 0):.3f},{exec_state.get('tcp_z', 0):.3f}) "
                f"holding={exec_state.get('holding', False)}"
            )
        if utterances and self.mode != "binary_stop":
            for u in utterances:
                lines.append(f"[HUMAN] {u.get('text', '')}")

        img_url = encode_rgb_jpeg(rgb_frame)
        user_msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "\n".join(lines)},
                {"type": "image_url", "image_url": {"url": img_url}},
            ],
        }
        messages = [self.system_message, *self.history, user_msg]
        raw = self._post_chat(messages)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.call_latencies_ms.append(dt_ms)

        dec = self._parse_output(raw)
        dec.latency_ms = dt_ms
        if self.mode in ("binary_stop", "binary_stop_fwd"):
            if dec.action == "PREEMPT":
                if self.mode == "binary_stop_fwd" and utterances:
                    raw_transcript = " ".join(
                        str(u.get("text", "")).strip() for u in utterances if u.get("text")
                    ).strip()
                    fwd_guidance = raw_transcript or "Motion halted by binary stopper."
                else:
                    fwd_guidance = "Motion halted by binary stopper."
                dec = ObserverDecision(
                    action="PREEMPT",
                    reason=self.mode,
                    speech="",
                    guidance=fwd_guidance,
                    raw_text=f"[{self.mode.upper()}]",
                    latency_ms=dt_ms,
                )
            else:
                dec = ObserverDecision(action="SILENT", raw_text="</silence>", latency_ms=dt_ms)

        hist_reply = THINK_RE.sub("", raw).strip() or "</silence>"
        self.history.append(user_msg)
        self.history.append({"role": "assistant", "content": hist_reply})
        self._trim_history()
        return dec


class StreamingEarlyPreemptObserver(LiveObserver):
    """LiveObserver with SSE token streaming for low-latency mid-decode preemption triggers.

    Instead of waiting ~1.0 s for the full verbal explanation and delegation guidance to finish
    decoding before initiating hardware deceleration, this observer streams tokens over
    OpenAI-compatible Server-Sent Events (``stream=True``) and invokes
    ``on_early_preempt(early_ms, partial_text)`` as soon as a trigger matches while allowing
    the remaining speech and semantic ``<guidance>`` to finish decoding asynchronously.

    Trigger modes:
      - ``strict_tag_only=True``: triggers strictly on native structural control tags
        (``</delegation>`` or ``[PREEMPT:``) with zero lexical keyword heuristics.
      - ``strict_tag_only=False`` (default for response-first checkpoints that emit
        ``</response> ... </delegation>``): triggers on structural tags *or* a negated-safe
        early lexical prefix heuristic (e.g., ``"stopping"``, ``"鍋滄"``) to initiate
        gripper-locked soft-settle hold ~156.8 ms into generation (TTFT ~132 ms).
    """

    DEFAULT_EARLY_TRIGGERS = (
        "</delegation>",
        "[preempt",
        "stopping",
        "aborting",
        "halting",
        "停止",
        "中止",
    )
    _NEGATED_STOP_RE = re.compile(
        r"(?:\b(?:not|n't|won't|will\s+not|do\s+not|don't|cannot|can't|never|no\s+need\s+to)\s+"
        r"(?:to\s+)?(?:stopping|stop|aborting|abort|halting|halt)\b|"
        r"(?:不用|不要|无需|不必|不会|没有|并未|别|不)(?:停止|停下|中止))",
        re.IGNORECASE,
    )
    _LEADING_STOP_RE = re.compile(
        r"(?:^|</response\s*>\s*)(?:stop|abort|halt)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *args: Any,
        on_early_preempt: Any = None,
        early_triggers: tuple[str, ...] | None = None,
        max_tokens: int = 160,
        strict_tag_only: bool = False,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.on_early_preempt = on_early_preempt
        self.strict_tag_only = bool(strict_tag_only)
        self._custom_early_triggers = early_triggers is not None
        self.early_triggers = (
            early_triggers if early_triggers is not None else self.DEFAULT_EARLY_TRIGGERS
        )
        self.max_tokens = max_tokens
        self.last_ttft_ms: float | None = None
        self.last_early_stop_ms: float | None = None

    def _matches_early_trigger(self, buf: str) -> bool:
        """Return True iff the streamed prefix unambiguously signals preemption."""
        cleaned = THINK_RE.sub("", buf)
        if "<think>" in cleaned.lower():
            # Ignore unfinished internal reasoning blocks.
            cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        low = cleaned.lower()
        # Structural preemption tags always trigger immediately.
        if "</delegation>" in low or "[preempt" in low:
            return True
        if self.strict_tag_only:
            return False
        sanitized = self._NEGATED_STOP_RE.sub(" ", cleaned)
        sanitized_low = sanitized.lower()
        if self._custom_early_triggers:
            return any(tok in sanitized_low or tok in sanitized for tok in self.early_triggers)
        if self._LEADING_STOP_RE.search(sanitized_low):
            return True
        for tok in self.early_triggers:
            if tok in ("</delegation>", "[preempt"):
                continue
            if tok.isascii():
                if re.search(rf"\b{re.escape(tok)}\b", sanitized_low):
                    return True
            elif tok in sanitized:
                return True
        return False

    def _post_chat(self, messages: list[dict[str, Any]]) -> str:
        url = f"{self.api_base.rstrip('/')}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": True,
            "skip_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        self.last_ttft_ms = None
        self.last_early_stop_ms = None
        buf = ""
        early_fired = False
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except Exception:
                    continue
                delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue
                if self.last_ttft_ms is None:
                    self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                buf += delta
                if (not early_fired) and self.on_early_preempt is not None:
                    if self._matches_early_trigger(buf):
                        early_fired = True
                        self.last_early_stop_ms = (time.perf_counter() - t0) * 1000.0
                        self.on_early_preempt(self.last_early_stop_ms, buf)
        return buf.strip()
