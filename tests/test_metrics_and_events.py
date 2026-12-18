"""Unit tests for InterruptMetrics, DynamicEventSpec, and 3D Goal-Switch placement verification."""
from __future__ import annotations

import numpy as np

from liverua.events import DynamicEventSpec, verify_3d_placement
from liverua.interruptible import InterruptMetrics


def test_interrupt_metrics_accounting() -> None:
    m = InterruptMetrics(mode="exec_aware", event_mode="sudden_shift")
    m.total_monitor_calls = 10
    m.num_preempts = 1
    m.true_preempts = 1
    m.false_preempts = 0
    m.interruption_latencies_steps = [0, 7]
    m.observer_latencies_ms = [80.0, 90.0, 100.0]

    d = m.to_dict()
    assert d["false_preemption_rate"] == 0.0
    assert abs(d["mean_interruption_latency_steps"] - 3.5) < 1e-6
    assert abs(d["mean_interruption_latency_s"] - 0.175) < 1e-6
    assert abs(d["observer_latency_ms_p50"] - 90.0) < 1e-6


def test_verify_3d_placement_success_and_failure() -> None:
    plate = np.array([0.062, -0.010, 0.902])
    on_plate = np.array([0.071, -0.009, 0.920])
    ok, xy, dz = verify_3d_placement(on_plate, plate)
    assert ok is True
    assert xy < 0.02
    assert 0.0 < dz < 0.03

    hovering_too_high = np.array([0.062, -0.010, 1.16])
    ok_hi, _, _ = verify_3d_placement(hovering_too_high, plate)
    assert ok_hi is False

    far_away = np.array([0.30, 0.25, 0.91])
    ok_far, _, _ = verify_3d_placement(far_away, plate)
    assert ok_far is False


def test_dynamic_event_spec_defaults() -> None:
    spec = DynamicEventSpec(mode="moving_target", speed=0.08, start_step=10)
    assert spec.mode == "moving_target"
    assert spec.speed == 0.08
    assert spec.start_step == 10
    assert spec.alt_obj == ""


def test_goal_switch_exact_match_and_distinct_entities() -> None:
    """Regression for P1-03: bowl_blue_1 vs bowl must never resolve to the same entity."""
    from liverua.events import DynamicEventManager

    class _FakeObj:
        def __init__(self, root_body: str):
            self.joints: list[str] = []
            self.root_body = root_body

    class _FakeModel:
        def __init__(self, names: list[str]):
            self._names = names
            self.nbody = len(names)

        def body_name2id(self, name: str) -> int:
            return self._names.index(name)

        def body_id2name(self, bid: int) -> str:
            return self._names[bid]

    class _FakeData:
        def __init__(self, positions: list[list[float]]):
            self.body_xpos = np.array(positions, dtype=np.float64)

    class _FakeEnv:
        def __init__(self):
            self.objects_dict = {
                "bowl_blue_1": _FakeObj("bowl_blue_1_main"),
                "bowl": _FakeObj("bowl_main"),
            }
            self.sim = type(
                "Sim",
                (),
                {
                    "model": _FakeModel(["bowl_blue_1_main", "bowl_main"]),
                    "data": _FakeData([[0.0, 0.0, 0.90], [0.23, 0.0, 0.90]]),
                },
            )()

    mgr = DynamicEventManager(_FakeEnv(), DynamicEventSpec(mode="human_bargein", alt_obj="bowl_blue_1", alt_dst="bowl"))
    gs = mgr.check_goal_switch()
    assert gs is not None
    assert gs["alt_obj"] == "bowl_blue_1"
    assert gs["alt_dst"] == "bowl"
    assert gs["goal_switch_success"] is False
    assert abs(gs["xy_dist_m"] - 0.23) < 1e-4

    # Same-entity request must never score 0 m success
    mgr_same = DynamicEventManager(_FakeEnv(), DynamicEventSpec(mode="human_bargein", alt_obj="bowl", alt_dst="bowl"))
    gs_same = mgr_same.check_goal_switch()
    assert gs_same is not None
    assert gs_same["goal_switch_success"] is False
    assert gs_same["error"] in ("entity_not_found", "same_entity")

