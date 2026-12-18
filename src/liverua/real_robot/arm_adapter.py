"""Hardware-agnostic, non-blocking soft-preemption adapter for 6-DoF tabletop manipulators.

Implements the LiveRUA control-and-monitoring contract on a 20–100 Hz robot servo loop:
  - Streams Cartesian / joint waypoints at ``control_hz`` while dispatching ``LiveObserver``
    polls asynchronously on a dedicated background worker thread (when ``async_monitor=True``)
    so inference latency never stalls waypoint streaming.
  - On ``SPEAK``: dispatches ``tts_callback`` without halting the trajectory.
  - On ``PREEMPT``: cancels remaining waypoints on the very next control tick, commands a smooth
    velocity-damped hold at the current measured pose (never cutting motor torque), and returns
    a structured ``PreemptResult`` to unwind stale planner actions.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from liverua.observer import LiveObserver, ObserverDecision


class RobotHardwareInterface(Protocol):
    """Minimal hardware interface implemented by any 6-DoF tabletop arm SDK or mock driver."""

    def get_tcp_pose(self) -> tuple[float, float, float]: ...
    def is_holding(self) -> bool: ...
    def get_rgb_frame(self) -> np.ndarray: ...
    def send_waypoint(self, waypoint: np.ndarray) -> None: ...
    def hold_current_pose(self, duration_s: float = 0.2) -> None: ...


@dataclass
class PreemptResult:
    """Outcome of a single interruptible real-robot trajectory execution."""

    reached: bool
    preempted: bool
    steps_executed: int
    planned_steps: int
    reason: str = ""
    speech: str = ""
    guidance: str = ""
    speaks: int = 0


class ArmInterruptibleController:
    """Thread-safe, non-blocking trajectory executor supervised by ``LiveObserver``."""

    def __init__(
        self,
        hw: RobotHardwareInterface,
        observer: LiveObserver,
        control_hz: float = 20.0,
        monitor_hz: float = 2.0,
        tts_callback: Callable[[str], None] | None = None,
        settle_hold_s: float = 0.2,
        async_monitor: bool = True,
    ):
        self.hw = hw
        self.observer = observer
        self.control_hz = float(control_hz)
        self.monitor_interval = max(1, int(round(control_hz / max(0.1, monitor_hz))))
        self.tts_callback = tts_callback
        self.settle_hold_s = float(settle_hold_s)
        self.async_monitor = bool(async_monitor)
        self._utterance_lock = threading.Lock()
        self._pending_utterances: list[dict[str, Any]] = []
        self._t0 = time.monotonic()

    def push_human_utterance(self, text: str) -> None:
        """Feed live ASR transcripts into the monitor queue."""
        cleaned = text.strip()
        if not cleaned:
            return
        with self._utterance_lock:
            self._pending_utterances.append({"text": cleaned, "timestamp": time.monotonic()})

    def _pop_utterances(self) -> list[dict[str, Any]]:
        with self._utterance_lock:
            out = list(self._pending_utterances)
            self._pending_utterances.clear()
            return out

    def execute_trajectory(self, waypoints: list[np.ndarray], op: str = "goto") -> PreemptResult:
        """Execute ``waypoints`` at ``control_hz`` with live visual-verbal supervision.

        When ``async_monitor=True`` (default), monitor inference runs on a background worker
        thread so ``send_waypoint()`` never blocks waiting for HTTP completion. Set
        ``async_monitor=False`` for step-locked deterministic testing.
        """
        planned = len(waypoints)
        if planned == 0:
            return PreemptResult(reached=True, preempted=False, steps_executed=0, planned_steps=0)

        dt = 1.0 / self.control_hz
        state_lock = threading.Lock()
        shared: dict[str, Any] = {
            "speaks": 0,
            "preempt_dec": None,
            "in_flight": False,
        }
        worker_threads: list[threading.Thread] = []

        def _handle_decision(dec: ObserverDecision) -> None:
            if dec.action == "SPEAK":
                with state_lock:
                    shared["speaks"] += 1
                if self.tts_callback and dec.speech:
                    self.tts_callback(dec.speech)
            elif dec.action == "PREEMPT":
                with state_lock:
                    if shared["preempt_dec"] is None:
                        shared["preempt_dec"] = dec

        def _poll_once(rgb: Any, sim_t: float, exec_state: dict[str, Any], utts: list[dict[str, Any]]) -> None:
            try:
                dec = self.observer.observe(
                    rgb_frame=rgb,
                    sim_time_s=sim_t,
                    exec_state=exec_state,
                    utterances=utts,
                )
                _handle_decision(dec)
            finally:
                with state_lock:
                    shared["in_flight"] = False

        sent = 0
        for idx, wp in enumerate(waypoints):
            t_step = time.perf_counter()

            # Check whether an asynchronous preemption fired before issuing the next waypoint
            with state_lock:
                preempt_dec: ObserverDecision | None = shared["preempt_dec"]
            if preempt_dec is not None:
                self.hw.hold_current_pose(duration_s=self.settle_hold_s)
                if self.tts_callback and preempt_dec.speech:
                    self.tts_callback(preempt_dec.speech)
                return PreemptResult(
                    reached=False,
                    preempted=True,
                    steps_executed=sent,
                    planned_steps=planned,
                    reason=preempt_dec.reason,
                    speech=preempt_dec.speech,
                    guidance=preempt_dec.guidance,
                    speaks=int(shared["speaks"]),
                )

            self.hw.send_waypoint(wp)
            sent = idx + 1

            utts = self._pop_utterances()
            should_poll = (sent % self.monitor_interval == 0) or bool(utts)
            if self.observer.mode != "none" and should_poll and sent < planned:
                tcp_x, tcp_y, tcp_z = self.hw.get_tcp_pose()
                exec_state = {
                    "op": op,
                    "sent": sent,
                    "planned": planned,
                    "progress_pct": 100.0 * sent / planned,
                    "tcp_x": float(tcp_x),
                    "tcp_y": float(tcp_y),
                    "tcp_z": float(tcp_z),
                    "holding": bool(self.hw.is_holding()),
                }
                rgb = self.hw.get_rgb_frame()
                sim_t = time.monotonic() - self._t0
                if self.async_monitor:
                    with state_lock:
                        busy = bool(shared["in_flight"])
                        if not busy:
                            shared["in_flight"] = True
                    if not busy:
                        th = threading.Thread(
                            target=_poll_once,
                            args=(rgb, sim_t, exec_state, utts),
                            daemon=True,
                        )
                        worker_threads.append(th)
                        th.start()
                    elif utts:
                        # Re-queue utterances so nothing is lost while an inference tick is in flight
                        with self._utterance_lock:
                            self._pending_utterances = utts + self._pending_utterances
                else:
                    dec = self.observer.observe(
                        rgb_frame=rgb,
                        sim_time_s=sim_t,
                        exec_state=exec_state,
                        utterances=utts,
                    )
                    _handle_decision(dec)
                    with state_lock:
                        preempt_dec = shared["preempt_dec"]
                    if preempt_dec is not None:
                        self.hw.hold_current_pose(duration_s=self.settle_hold_s)
                        if self.tts_callback and preempt_dec.speech:
                            self.tts_callback(preempt_dec.speech)
                        return PreemptResult(
                            reached=False,
                            preempted=True,
                            steps_executed=sent,
                            planned_steps=planned,
                            reason=preempt_dec.reason,
                            speech=preempt_dec.speech,
                            guidance=preempt_dec.guidance,
                            speaks=int(shared["speaks"]),
                        )

            rem = dt - (time.perf_counter() - t_step)
            if rem > 0:
                time.sleep(rem)

        # Wait briefly for any in-flight monitor thread so clean completion doesn't race
        for th in worker_threads:
            th.join(timeout=0.5)
        with state_lock:
            preempt_dec = shared["preempt_dec"]
        if preempt_dec is not None:
            self.hw.hold_current_pose(duration_s=self.settle_hold_s)
            if self.tts_callback and preempt_dec.speech:
                self.tts_callback(preempt_dec.speech)
            return PreemptResult(
                reached=False,
                preempted=True,
                steps_executed=sent,
                planned_steps=planned,
                reason=preempt_dec.reason,
                speech=preempt_dec.speech,
                guidance=preempt_dec.guidance,
                speaks=int(shared["speaks"]),
            )

        return PreemptResult(
            reached=True,
            preempted=False,
            steps_executed=planned,
            planned_steps=planned,
            speaks=int(shared["speaks"]),
        )
