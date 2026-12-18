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
