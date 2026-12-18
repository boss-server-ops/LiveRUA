"""Unit tests for the 6-DoF manipulator soft-preemption real-robot controller."""
from __future__ import annotations

import time

import numpy as np

from liverua.observer import LiveObserver
from liverua.real_robot.arm_adapter import ArmInterruptibleController


class _MockArmHW:
    def __init__(self) -> None:
        self.sent_wps: list[np.ndarray] = []
        self.sent_times: list[float] = []
        self.held_calls: int = 0
        self.holding: bool = False

    def get_tcp_pose(self) -> tuple[float, float, float]:
        return (0.35, 0.02, 0.18)

    def is_holding(self) -> bool:
        return self.holding

    def get_rgb_frame(self) -> np.ndarray:
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def send_waypoint(self, waypoint: np.ndarray) -> None:
        self.sent_wps.append(waypoint)
        self.sent_times.append(time.perf_counter())

    def hold_current_pose(self, duration_s: float = 0.2) -> None:
        self.held_calls += 1


def test_arm_soft_preempt_and_tts(monkeypatch) -> None:
    hw = _MockArmHW()
    obs = LiveObserver(mode="exec_aware")
    spoken: list[str] = []

    call_n = {"i": 0}

    def _fake_post(_msgs):
        call_n["i"] += 1
        if call_n["i"] == 1:
            return "</response> Continuing smoothly!"
        return "</response> Stopping right away. </delegation> [PREEMPT:human_redirect] Switch to mug."

    monkeypatch.setattr(obs, "_post_chat", _fake_post)
    ctrl = ArmInterruptibleController(
        hw=hw,
        observer=obs,
        control_hz=1000.0,
        monitor_hz=200.0,
        tts_callback=spoken.append,
        settle_hold_s=0.0,
        async_monitor=False,
    )
    wps = [np.zeros(6) for _ in range(25)]
    res = ctrl.execute_trajectory(wps)

    assert res.preempted is True
    assert res.reached is False
    assert res.steps_executed == 10
    assert res.reason == "human_redirect"
    assert "mug" in res.guidance
    assert hw.held_calls == 1
    assert len(spoken) == 2


def test_arm_async_monitor_does_not_block_waypoints(monkeypatch) -> None:
    """Verify async_monitor=True streams waypoints without stalling during slow 90 ms monitor calls."""
    hw = _MockArmHW()
    obs = LiveObserver(mode="exec_aware")

    def _slow_silent(_msgs):
        time.sleep(0.09)
        return "</silence>"

    monkeypatch.setattr(obs, "_post_chat", _slow_silent)
    ctrl = ArmInterruptibleController(
        hw=hw,
        observer=obs,
        control_hz=50.0,   # 20 ms nominal step
        monitor_hz=10.0,   # poll every 5 steps
        settle_hold_s=0.0,
        async_monitor=True,
    )
    wps = [np.zeros(6) for _ in range(12)]
    res = ctrl.execute_trajectory(wps)

    assert res.reached is True
    assert res.preempted is False
    assert len(hw.sent_times) == 12
    gaps_ms = [(hw.sent_times[i] - hw.sent_times[i - 1]) * 1000.0 for i in range(1, len(hw.sent_times))]
    # A synchronous 90 ms stall would show a >95 ms gap; async keeps every gap well below 60 ms
    assert max(gaps_ms) < 60.0
