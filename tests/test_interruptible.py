"""Unit tests for LiveRUA soft-settle preemption and Oracle 0%-FPR logic."""
from __future__ import annotations

import numpy as np

from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.observer import LiveObserver


def test_oracle_does_not_false_preempt_without_actionable_event() -> None:
    obs = LiveObserver(mode="oracle")
    dec = obs.observe(
        rgb_frame=np.zeros((32, 32, 3), dtype=np.uint8),
        sim_time_s=2.0,
        exec_state={"op": "goto", "sent": 20, "planned": 60, "progress_pct": 33.3, "holding": True},
        utterances=[],
        oracle_signal=None,
    )
    assert dec.action == "SILENT"


def test_event_manager_triggers_bargein_and_distractor_cleanly() -> None:
    class _DummySim:
        objects_dict: dict = {}

    ev_barge = DynamicEventManager(
        _DummySim(),
        DynamicEventSpec(mode="human_bargein", trigger_step=10, utterance="Wait, stop!"),
    )
    assert ev_barge.on_control_step(5) == []
    fired = ev_barge.on_control_step(10)
    assert len(fired) == 1
    assert fired[0].actionable is True
    assert ev_barge.triggered_actionable_steps == [10]
    utts = ev_barge.pop_utterances()
    assert len(utts) == 1 and utts[0]["text"] == "Wait, stop!"
    assert ev_barge.pop_utterances() == []

    ev_chat = DynamicEventManager(
        _DummySim(),
        DynamicEventSpec(mode="human_distractor", trigger_step=15, utterance="Looks good!"),
    )
    fired2 = ev_chat.on_control_step(15)
    assert len(fired2) == 1
    assert fired2[0].actionable is False
    assert ev_chat.triggered_actionable_steps == []
    assert ev_chat.triggered_distractor_steps == [15]
