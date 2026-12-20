"""Unit tests for LiveRUA RoboDojo offline stream helpers and closed-loop Isaac Sim hook."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np

from liverua.benches.robodojo.live_hook import _hold_action_from_snap, install_robodojo_live_hook


class _FakeSnap:
    def __init__(self, step: int):
        self.step = step
        self.images = {"head": np.zeros((32, 32, 4), dtype=np.uint8)}
        self.left_arm_q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.right_arm_q = np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6])
        self.left_ee_q = np.array([0.04])
        self.right_ee_q = np.array([0.04])


class _FakeDriver:
    def holding(self, side: str) -> bool:
        return side == "left"


def test_hold_action_from_snap_extracts_dual_arm_joints() -> None:
    act = _hold_action_from_snap(_FakeSnap(5))
    assert set(act.keys()) == {
        "left_arm_joint_state",
        "right_arm_joint_state",
        "left_ee_joint_state",
        "right_ee_joint_state",
    }
    assert len(act["left_arm_joint_state"]) == 6
    assert act["right_ee_joint_state"] == [0.04]


def test_robodojo_live_hook_soft_preempt_and_metrics(monkeypatch, tmp_path: Path) -> None:
    # Provide lightweight stub for rua_harness.kernel.host.CallFailed on CPU CI
    class _StubCallFailed(Exception):
        def __init__(self, kind: str, msg: str):
            super().__init__(f"{kind}: {msg}")
            self.kind = kind
            self.msg = msg

    fake_pkg = types.ModuleType("rua_harness")
    fake_kernel = types.ModuleType("rua_harness.kernel")
    fake_host_mod = types.ModuleType("rua_harness.kernel.host")
    fake_host_mod.CallFailed = _StubCallFailed  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rua_harness", fake_pkg)
    monkeypatch.setitem(sys.modules, "rua_harness.kernel", fake_kernel)
    monkeypatch.setitem(sys.modules, "rua_harness.kernel.host", fake_host_mod)

    metrics_file = tmp_path / "rd_metrics.json"
    monkeypatch.setenv("RT_OBSERVER_MODE", "oracle")
    monkeypatch.setenv("RT_EVENT_MODE", "human_bargein")
    monkeypatch.setenv("RT_TRIGGER_STEP", "4")
    monkeypatch.setenv("RT_MONITOR_INTERVAL", "2")
    monkeypatch.setenv("RT_METRICS_PATH", str(metrics_file))

    class _FakeHost:
        def __init__(self) -> None:
            self.snap = _FakeSnap(0)
            self.driver = _FakeDriver()
            self.actions_taken = 0
            self.attached: list[tuple] = []
            self.logged: list[dict] = []

        def act(self, action: dict) -> _FakeSnap:
            self.actions_taken += 1
            self.snap = _FakeSnap(self.actions_taken)
            return self.snap

        def attach(self, kind: str, img: np.ndarray, caption: str) -> None:
            self.attached.append((kind, img.shape, caption))

        def log(self, ev: dict) -> None:
            self.logged.append(ev)

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> str:
            for _ in range(10):
                self.act({"step": 1})
            return "done"

    # Patch LiveObserver.observe in oracle mode to simulate a barge-in preempt on event tick
    from liverua import observer as obs_mod

    orig_observe = obs_mod.LiveObserver.observe

    def _mock_observe(self, rgb_frame, sim_time_s, exec_state, utterances=None, oracle_signal=None):
        if utterances and any(u.get("actionable") for u in utterances):
            return obs_mod.ObserverDecision(
                action="PREEMPT",
                reason="human_redirect",
                speech="Stopping now.",
                guidance="Abort and re-check table.",
                raw_text="</response> Stopping now. </delegation> [PREEMPT:human_redirect] Abort.",
                latency_ms=42.0,
            )
        return orig_observe(self, rgb_frame, sim_time_s, exec_state, utterances=utterances, oracle_signal=None)

    monkeypatch.setattr(obs_mod.LiveObserver, "observe", _mock_observe)

    host = _FakeHost()
    install_robodojo_live_hook(host, task_text="Pick up the cup")

    raised = None
    try:
        host.dispatch("goto", (), {})
    except _StubCallFailed as exc:
        raised = exc

    assert raised is not None
    assert raised.kind == "Preempted"
    assert host.actions_taken == 4 + 5  # 4 motion steps + 5 soft-settle pose-hold steps
    assert len(host.attached) == 1 and host.attached[0][0] == "head"
    assert host.attached[0][1] == (32, 32, 3)  # RGBA stripped to RGB
    saved = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved["true_preempts"] == 1
    assert saved["false_preempts"] == 0
    assert saved["interruption_latencies_steps"] == [0]


def test_robodojo_eval_shift_episode():
    import numpy as np

    from liverua.benches.robodojo.eval_shift import eval_shift_episode
    from liverua.observer import LiveObserver

    obs = LiveObserver(mode="decoupled_vcd", vcd_threshold=0.2)
    clean_frames = [np.zeros((24, 24, 3), dtype=np.uint8) for _ in range(5)]
    res_clean = eval_shift_episode(clean_frames, obs, shift_frame_idx=None)
    assert res_clean["clean_ticks"] == 5
    assert res_clean["false_preempts"] == 0

    shifted_frames = [np.zeros((24, 24, 3), dtype=np.uint8) for _ in range(3)] + [
        np.full((24, 24, 3), 255, dtype=np.uint8) for _ in range(3)
    ]
    res_shift = eval_shift_episode(shifted_frames, obs, shift_frame_idx=3)
    assert res_shift["detected"] is True
    assert res_shift["false_preempts"] == 0
