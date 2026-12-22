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
                self.observer.apply_preempt_update(preempt_dec)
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
                        self.observer.apply_preempt_update(preempt_dec)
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
            self.observer.apply_preempt_update(preempt_dec)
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


class PiperHardwareInterface:
    """Concrete ``RobotHardwareInterface`` for 6-DoF PiPER manipulators via ``piper_sdk``.

    Wraps ``piper_sdk.C_PiperInterface_V2`` over SocketCAN (e.g. ``can0``) with:
      - Safe Cartesian waypoint streaming (``[x_m, y_m, z_m, rx_deg, ry_deg, rz_deg]`` or
        ``[x_m, y_m, z_m]`` keeping current wrist orientation), converting meters -> 0.001 mm
        and degrees -> 0.001 deg per the official ``piper_sdk`` integer wire protocol.
      - Gripper-locked soft-settle hold (``hold_current_pose``): re-commands the live measured
        end-effector pose and current gripper opening at ``hold_hz`` so held objects are never
        dropped when a preemption arrives mid-transport.
      - Lazy ``piper_sdk`` import (or injectable ``sdk`` mock) so unit tests run without CAN hardware.
    """

    def __init__(
        self,
        can_name: str = "can0",
        camera_fn: Callable[[], np.ndarray] | None = None,
        speed_ratio: int = 30,
        gripper_closed_threshold_m: float = 0.045,
        hold_hz: float = 20.0,
        sdk: Any | None = None,
        auto_enable: bool = True,
    ):
        self.can_name = can_name
        self.camera_fn = camera_fn
        self.speed_ratio = int(max(1, min(100, speed_ratio)))
        self.gripper_closed_threshold_m = float(gripper_closed_threshold_m)
        self.hold_hz = float(hold_hz)
        self._last_rpy_deg: tuple[float, float, float] = (180.0, 0.0, 180.0)

        if sdk is not None:
            self.piper = sdk
        else:
            try:
                from piper_sdk import C_PiperInterface_V2
            except ImportError as exc:
                raise ImportError(
                    "piper_sdk is required for PiperHardwareInterface. "
                    "Install with `pip install piper_sdk` and bring up SocketCAN (e.g. can0)."
                ) from exc
            self.piper = C_PiperInterface_V2(can_name)
            self.piper.ConnectPort()
            if auto_enable:
                self.piper.EnableArm(7)
                self.piper.GripperCtrl(0, 1000, 0x01, 0)

    def _read_end_pose_raw(self) -> tuple[float, float, float, float, float, float]:
        msg = self.piper.GetArmEndPoseMsgs()
        ep = getattr(msg, "end_pose", msg)
        x_m = float(getattr(ep, "X_axis", 0)) / 1e6
        y_m = float(getattr(ep, "Y_axis", 0)) / 1e6
        z_m = float(getattr(ep, "Z_axis", 0)) / 1e6
        rx_deg = float(getattr(ep, "RX_axis", 180000)) / 1e3
        ry_deg = float(getattr(ep, "RY_axis", 0)) / 1e3
        rz_deg = float(getattr(ep, "RZ_axis", 180000)) / 1e3
        self._last_rpy_deg = (rx_deg, ry_deg, rz_deg)
        return (x_m, y_m, z_m, rx_deg, ry_deg, rz_deg)

    def _read_gripper_m(self) -> float:
        msg = self.piper.GetArmGripperMsgs()
        gs = getattr(msg, "gripper_state", msg)
        return float(getattr(gs, "grippers_angle", 0)) / 1e6

    def get_tcp_pose(self) -> tuple[float, float, float]:
        x_m, y_m, z_m, _, _, _ = self._read_end_pose_raw()
        return (x_m, y_m, z_m)

    def is_holding(self) -> bool:
        width_m = self._read_gripper_m()
        return 0.002 < width_m < self.gripper_closed_threshold_m

    def get_rgb_frame(self) -> np.ndarray:
        if self.camera_fn is None:
            raise RuntimeError(
                "No camera_fn supplied to PiperHardwareInterface; pass a callable returning an HxWx3 uint8 RGB frame."
            )
        return self.camera_fn()

    def send_waypoint(self, waypoint: np.ndarray) -> None:
        wp = np.asarray(waypoint, dtype=np.float64).reshape(-1)
        if wp.size < 3:
            raise ValueError(f"Expected waypoint with >=3 elements (x,y,z[,rx,ry,rz]), got shape {wp.shape}")
        x_um = int(round(float(wp[0]) * 1e6))
        y_um = int(round(float(wp[1]) * 1e6))
        z_um = int(round(float(wp[2]) * 1e6))
        if wp.size >= 6:
            rx_mdeg = int(round(float(wp[3]) * 1e3))
            ry_mdeg = int(round(float(wp[4]) * 1e3))
            rz_mdeg = int(round(float(wp[5]) * 1e3))
            self._last_rpy_deg = (float(wp[3]), float(wp[4]), float(wp[5]))
        else:
            rx_mdeg = int(round(self._last_rpy_deg[0] * 1e3))
            ry_mdeg = int(round(self._last_rpy_deg[1] * 1e3))
            rz_mdeg = int(round(self._last_rpy_deg[2] * 1e3))
        self.piper.MotionCtrl_2(0x01, 0x00, self.speed_ratio, 0x00)
        self.piper.EndPoseCtrl(x_um, y_um, z_um, rx_mdeg, ry_mdeg, rz_mdeg)

    def hold_current_pose(self, duration_s: float = 0.2) -> None:
        """Command a gripper-locked soft-settle pose hold without cutting motor torque."""
        x_m, y_m, z_m, rx_deg, ry_deg, rz_deg = self._read_end_pose_raw()
        grip_um = int(round(self._read_gripper_m() * 1e6))
        hold_wp = np.array([x_m, y_m, z_m, rx_deg, ry_deg, rz_deg], dtype=np.float64)
        steps = max(1, int(round(max(0.0, float(duration_s)) * self.hold_hz)))
        dt = 1.0 / self.hold_hz
        for _ in range(steps):
            self.send_waypoint(hold_wp)
            self.piper.GripperCtrl(grip_um, 1000, 0x01, 0)
            if duration_s > 0:
                time.sleep(dt)
