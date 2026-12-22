"""Unit tests for LiveObserver parsing, <think> stripping, binary_stop, and oracle modes."""
from __future__ import annotations

import numpy as np

from liverua.observer import LiveObserver, ObserverDecision, StreamingEarlyPreemptObserver


def _dummy_rgb() -> np.ndarray:
    return np.zeros((64, 64, 3), dtype=np.uint8)


def test_parse_silence_and_think_stripping() -> None:
    obs = LiveObserver(mode="exec_aware")
    assert obs._parse_output("</silence>").action == "SILENT"
    assert obs._parse_output("<think>\n\n</think>\n\n</silence>").action == "SILENT"
    assert obs._parse_output("   ").action == "SILENT"


def test_parse_speak_without_preempt() -> None:
    obs = LiveObserver(mode="exec_aware")
    dec = obs._parse_output("</response> Thanks! Continuing the motion smoothly.")
    assert dec.action == "SPEAK"
    assert "Continuing the motion smoothly" in dec.speech


def test_parse_preempt_with_reason_and_guidance() -> None:
    obs = LiveObserver(mode="exec_aware")
    raw = (
        "<think></think></response> Stopping now, switching to the ketchup. "
        "</delegation> [PREEMPT:human_redirect] Abort chocolate pudding; pick ketchup instead."
    )
    dec = obs._parse_output(raw)
    assert dec.action == "PREEMPT"
    assert dec.reason == "human_redirect"
    assert "switching to the ketchup" in dec.speech
    assert "pick ketchup instead" in dec.guidance


def test_oracle_mode_decisions() -> None:
    obs = LiveObserver(mode="oracle")
    d_silent = obs.observe(_dummy_rgb(), 0.5, {"op": "goto"}, utterances=[], oracle_signal=None)
    assert d_silent.action == "SILENT"

    d_chat = obs.observe(
        _dummy_rgb(), 1.0, {"op": "goto"}, utterances=[{"text": "Looks good!"}], oracle_signal=None
    )
    assert d_chat.action == "SPEAK"

    d_preempt = obs.observe(
        _dummy_rgb(),
        1.5,
        {"op": "goto"},
        utterances=[],
        oracle_signal={"actionable": True, "reason": "object_moved", "guidance": "Re-localize bowl."},
    )
    assert d_preempt.action == "PREEMPT"
    assert d_preempt.reason == "object_moved"
    assert "Re-localize" in d_preempt.guidance


def test_binary_stop_strips_speech_and_guidance(monkeypatch) -> None:
    obs = LiveObserver(mode="binary_stop")

    monkeypatch.setattr(obs, "_post_chat", lambda msgs: "</response> Great job!")
    d_chat = obs.observe(_dummy_rgb(), 0.5, {"op": "goto"}, utterances=[{"text": "Nice!"}])
    assert d_chat.action == "SILENT"

    monkeypatch.setattr(
        obs,
        "_post_chat",
        lambda msgs: "</response> Stopping. </delegation> [PREEMPT:human_redirect] Pick ketchup.",
    )
    d_stop = obs.observe(_dummy_rgb(), 1.0, {"op": "goto"}, utterances=[{"text": "Switch to ketchup!"}])
    assert isinstance(d_stop, ObserverDecision)
    assert d_stop.action == "PREEMPT"
    assert d_stop.reason == "binary_stop"
    assert d_stop.speech == ""
    assert "ketchup" not in d_stop.guidance.lower()


def test_none_mode_always_silent() -> None:
    obs = LiveObserver(mode="none")
    dec = obs.observe(_dummy_rgb(), 0.5, {"op": "goto"}, utterances=[{"text": "Stop!"}])
    assert dec.action == "SILENT"


def test_streaming_early_preempt_fires_on_first_token(monkeypatch) -> None:
    import json
    import urllib.request

    fired: list[tuple[float, str]] = []

    class _FakeSSEResp:
        def __init__(self, tokens: list[str]):
            self._lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n".encode("utf-8")
                for tok in tokens
            ] + [b"data: [DONE]\n"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(self._lines)

    tokens = [
        "</response>",
        " Stopping",
        " now, putting the rook back.",
        " </delegation> [PREEMPT:human_redirect] Return rook to (1,9) and advance pawn.",
    ]
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=20.0: _FakeSSEResp(tokens))

    obs = StreamingEarlyPreemptObserver(
        mode="exec_aware",
        on_early_preempt=lambda ms, buf: fired.append((ms, buf)),
    )
    dec = obs.observe(_dummy_rgb(), 1.0, {"op": "goto", "holding": True}, utterances=[{"text": "Stop!"}])
    assert len(fired) == 1
    assert fired[0][1] == "</response> Stopping"
    assert obs.last_ttft_ms is not None
    assert obs.last_early_stop_ms is not None
    assert dec.action == "PREEMPT"
    assert dec.reason == "human_redirect"
    assert "Return rook" in dec.guidance


def test_rolling_window_strictly_caps_images_at_max_history_frames(monkeypatch) -> None:
    obs = LiveObserver(mode="exec_aware", max_history_frames=8)
    sent_image_counts: list[int] = []

    def _fake_post(messages):
        n_imgs = sum(
            1
            for m in messages
            if isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
        )
        sent_image_counts.append(n_imgs)
        return "</silence>"

    monkeypatch.setattr(obs, "_post_chat", _fake_post)
    for step in range(10):
        obs.observe(_dummy_rgb(), float(step) * 0.5, {"op": "goto"})

    assert sent_image_counts == [1, 2, 3, 4, 5, 6, 7, 8, 8, 8]


def test_binary_stop_fwd_keeps_human_input_and_forwards_transcript(monkeypatch) -> None:
    obs = LiveObserver(mode="binary_stop_fwd")
    captured_messages: list[list[dict]] = []

    def _fake_post(messages):
        captured_messages.append(messages)
        return "</response> Stopping now. </delegation> [PREEMPT:human_redirect] Structured semantic guidance."

    monkeypatch.setattr(obs, "_post_chat", _fake_post)
    dec = obs.observe(
        _dummy_rgb(),
        1.0,
        {"op": "goto"},
        utterances=[{"text": "Switch to the red mug instead."}],
    )
    user_parts = captured_messages[0][-1]["content"]
    user_text = next(p["text"] for p in user_parts if p["type"] == "text")
    assert "[HUMAN] Switch to the red mug instead." in user_text
    assert dec.action == "PREEMPT"
    assert dec.reason == "binary_stop_fwd"
    assert dec.speech == ""
    assert dec.guidance == "Switch to the red mug instead."


def test_streaming_early_preempt_ignores_negated_stop_chat(monkeypatch) -> None:
    import json
    import urllib.request

    fired: list[tuple[float, str]] = []

    class _FakeSSEResp:
        def __init__(self, tokens: list[str]):
            self._lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n".encode("utf-8")
                for tok in tokens
            ] + [b"data: [DONE]\n"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(self._lines)

    for tokens in (
        ["</response>", " I won't stop.", " Continuing smoothly."],
        ["</response>", " 不用停止，", "继续执行当前动作。"],
    ):
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=20.0, t=tokens: _FakeSSEResp(t))
        obs = StreamingEarlyPreemptObserver(
            mode="exec_aware",
            on_early_preempt=lambda ms, buf: fired.append((ms, buf)),
        )
        dec = obs.observe(_dummy_rgb(), 1.0, {"op": "goto"}, utterances=[{"text": "Keep going!"}])
        assert dec.action == "SPEAK"
    assert fired == []


def test_update_task_text_refreshes_system_prompt() -> None:
    obs = LiveObserver(mode="exec_aware", task_text="Pick the green cup")
    assert "Pick the green cup" in obs.system_message["content"]
    obs.update_task_text("Pick the red bowl")
    assert "Pick the red bowl" in obs.system_message["content"]
    assert "Pick the green cup" not in obs.system_message["content"]


def test_decoupled_vcd_visual_and_speech_routing():
    import numpy as np

    from liverua.observer import LiveObserver

    obs = LiveObserver(mode="decoupled_vcd", vcd_threshold=0.15)
    f0 = np.zeros((32, 32, 3), dtype=np.uint8)
    f1 = np.zeros((32, 32, 3), dtype=np.uint8)
    f_big = np.full((32, 32, 3), 255, dtype=np.uint8)

    # Identical clean frames -> SILENT
    assert obs.observe(f0, 0.5, {"op": "goto"}).action == "SILENT"
    assert obs.observe(f1, 1.0, {"op": "goto"}).action == "SILENT"
    # Casual chat -> SPEAK without stopping
    d_chat = obs.observe(f1, 1.5, {"op": "goto"}, utterances=[{"text": "Looks good, keep going!"}])
    assert d_chat.action == "SPEAK"
    # Actionable redirect -> PREEMPT
    d_stop = obs.observe(f1, 2.0, {"op": "goto"}, utterances=[{"text": "Wait, stop and grab the bowl instead."}])
    assert d_stop.action == "PREEMPT"
    assert d_stop.reason == "vcd_human_redirect"
    # Large frame jump -> visual PREEMPT
    d_vis = obs.observe(f_big, 2.5, {"op": "goto"})
    assert d_vis.action == "PREEMPT"
    assert d_vis.reason == "vcd_visual_change"


def test_oracle_sem_injects_structured_guidance():
    import numpy as np

    from liverua.observer import LiveObserver

    obs = LiveObserver(mode="oracle_sem")
    f = np.zeros((16, 16, 3), dtype=np.uint8)
    # Clean tick -> SILENT (0% FPR)
    assert obs.observe(f, 0.5, {"op": "goto"}).action == "SILENT"
    # Actionable oracle_signal with semantic_guidance -> PREEMPT with structured guidance
    dec = obs.observe(
        f,
        1.0,
        {"op": "goto"},
        utterances=[{"text": "Switch to the red mug"}],
        oracle_signal={"actionable": True, "reason": "goal_switch", "semantic_guidance": "Re-localize red mug and grasp it."},
    )
    assert dec.action == "PREEMPT"
    assert dec.raw_text == "[ORACLE_SEM_PREEMPT]"
    assert "red mug" in dec.guidance


def test_streaming_strict_tag_only_disables_keyword_heuristics():
    from liverua.observer import StreamingEarlyPreemptObserver

    obs_heur = StreamingEarlyPreemptObserver(mode="exec_aware", strict_tag_only=False)
    obs_strict = StreamingEarlyPreemptObserver(mode="exec_aware", strict_tag_only=True)

    # Keyword prefix triggers heuristic mode, NOT strict_tag_only mode
    assert obs_heur._matches_early_trigger("</response> Got it, stopping now.") is True
    assert obs_strict._matches_early_trigger("</response> Got it, stopping now.") is False
    assert obs_strict._matches_early_trigger("</response> 好的，立刻停止。") is False

    # Structural tags trigger BOTH modes immediately
    assert obs_strict._matches_early_trigger("</response> Got it. </delegation>") is True
    assert obs_strict._matches_early_trigger("</delegation> [PREEMPT:human_redirect]") is True


def test_apply_preempt_update_refreshes_goal_and_persists_past_window(monkeypatch) -> None:
    import numpy as np

    from liverua.observer import LiveObserver

    obs = LiveObserver(mode="exec_aware", task_text="Pick up the black bowl", max_history_frames=8)
    sent_payloads: list[list[dict]] = []

    def _fake_post(msgs):
        sent_payloads.append(msgs)
        if len(sent_payloads) == 1:
            return "</response> Switching now. </delegation> [PREEMPT:human_redirect] Pick up the ketchup bottle instead."
        return "</silence>"

    monkeypatch.setattr(obs, "_post_chat", _fake_post)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    # First frame triggers a human_redirect preemption
    dec = obs.observe(frame, 0.5, {"op": "goto", "sent": 5, "planned": 20})
    assert dec.action == "PREEMPT"
    updated = obs.apply_preempt_update(dec, event_mode="goal_switch")
    assert updated is True
    assert obs.task_text == "Pick up the ketchup bottle instead."
    assert "Current task goal: Pick up the ketchup bottle instead." in obs.system_message["content"]
    assert "black bowl" not in obs.system_message["content"]

    # Stream 12 additional frames (> max_history_frames=8) and verify the new goal persists in system prompt
    for step in range(1, 13):
        d = obs.observe(frame, 0.5 + step * 0.5, {"op": "goto", "sent": step, "planned": 20})
        assert d.action == "SILENT"

    assert len(sent_payloads) == 13
    last_sys = sent_payloads[-1][0]["content"]
    assert "Current task goal: Pick up the ketchup bottle instead." in last_sys
    assert "black bowl" not in last_sys


def test_apply_preempt_update_keeps_task_on_physical_disturbance(monkeypatch) -> None:
    import numpy as np

    from liverua.observer import LiveObserver

    obs = LiveObserver(mode="exec_aware", task_text="Pick up the black bowl", max_history_frames=8)
    monkeypatch.setattr(
        obs,
        "_post_chat",
        lambda _msgs: "</response> Bowl shifted. </delegation> [PREEMPT:object_moved] Re-localize black bowl and re-grasp.",
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    dec = obs.observe(frame, 0.5, {"op": "goto", "sent": 5, "planned": 20})
    assert dec.action == "PREEMPT"

    updated = obs.apply_preempt_update(dec, event_mode="sudden_shift")
    assert updated is False
    assert obs.task_text == "Pick up the black bowl"
    assert "Current task goal: Pick up the black bowl" in obs.system_message["content"]
    assert any(
        isinstance(m.get("content"), str) and "[PLANNER_UPDATE]" in m["content"] and "object_moved" in m["content"]
        for m in obs.history
    )
