"""LiveRUA closed-loop interruptible hook for Ray-Traced Dual-Arm Isaac Sim RoboDojo.

Wraps ``rua_harness.robot.host.RobotHost`` during live RoboDojo episodes so that:
  1. Every ``monitor_interval`` physics steps during an active dual-arm motion primitive,
     the Streaming Monitor (``JoyAI-VL-Interaction`` + Frozen-ViT LoRA) observes the live ray-traced
     ``cam_head`` RGB frame + ``[EXEC_STATE]`` + optional mid-execution ``[HUMAN]`` speech.
  2. On ``PREEMPT``, executes 5 soft-settle pose-hold steps on both ARX X5 arms,
     attaches the fresh ray-traced ``cam_head`` image, logs real-time latency/FPR/recall
     telemetry, and raises ``CallFailed("Preempted", ...)`` so the Frozen RUA Planner (``Fast-RUA``)
     unwinds stale statements and replans immediately.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from liverua.observer import LiveObserver


class _LivePreemptExc(Exception):
    def __init__(self, dec: Any, sim_step: int, motion_steps: int):
        super().__init__(f"Preempted at step {sim_step}")
        self.dec = dec
        self.sim_step = sim_step
        self.motion_steps = motion_steps


def _hold_action_from_snap(snap: Any) -> dict[str, list[float]]:
    """Build a zero-delta joint-hold action for both ARX X5 arms."""
    act: dict[str, list[float]] = {}
    for side in ("left", "right"):
        arm_q = getattr(snap, f"{side}_arm_q", None)
        if arm_q is not None:
            act[f"{side}_arm_joint_state"] = [float(x) for x in np.asarray(arm_q).reshape(-1)]
        ee_q = getattr(snap, f"{side}_ee_q", None)
        if ee_q is not None:
            act[f"{side}_ee_joint_state"] = [float(x) for x in np.asarray(ee_q).reshape(-1)]
    return act


def install_robodojo_live_hook(host: Any, task_text: str = "") -> dict[str, Any]:
    """Attach the Streaming Monitor & mid-execution human event injection onto a RoboDojo RobotHost."""
    from rua_harness.kernel.host import CallFailed

    obs_mode = os.environ.get("RT_OBSERVER_MODE", "none")
    obs_api = os.environ.get("RT_OBSERVER_API_BASE", "http://127.0.0.1:7060/v1")
    obs_model = os.environ.get("RT_OBSERVER_MODEL", "rtrua_lora_v25")
    ev_mode = os.environ.get("RT_EVENT_MODE", "static")
    trigger_step = int(os.environ.get("RT_TRIGGER_STEP", "12"))
    utterance = os.environ.get("RT_UTTERANCE", "")
    monitor_interval = int(os.environ.get("RT_MONITOR_INTERVAL", "10"))
    metrics_path = os.environ.get("RT_METRICS_PATH", "")

    observer = LiveObserver(
        mode=obs_mode,
        api_base=obs_api,
        model=obs_model,
        task_text=task_text,
    )

    state: dict[str, Any] = {
        "in_motion": False,
        "motion_name": "",
        "motion_steps": 0,
        "episode_motion_steps": 0,
        "utterance_fired": False,
        "actionable_trigger_steps": [],
        "distractor_trigger_steps": [],
        "unhandled_actionable": [],
        "metrics": {
            "observer_mode": obs_mode,
            "observer_model": obs_model,
            "event_mode": ev_mode,
            "trigger_step": trigger_step,
            "utterance": utterance,
            "total_monitor_calls": 0,
            "num_preempts": 0,
            "true_preempts": 0,
            "false_preempts": 0,
            "speaks_without_preempt": 0,
            "interruption_latencies_steps": [],
            "observer_latencies_ms": [],
            "ticks": [],
        },
    }

    def _flush_metrics() -> None:
        if not metrics_path:
            return
        m = dict(state["metrics"])
        obs_ms = m["observer_latencies_ms"]
        m["false_preemption_rate"] = m["false_preempts"] / max(1, m["total_monitor_calls"])
        m["observer_latency_ms_mean"] = float(np.mean(obs_ms)) if obs_ms else None
        m["observer_latency_ms_p50"] = float(np.percentile(obs_ms, 50)) if obs_ms else None
        m["observer_latency_ms_p90"] = float(np.percentile(obs_ms, 90)) if obs_ms else None
        lats = m["interruption_latencies_steps"]
        m["mean_interruption_latency_steps"] = float(np.mean(lats)) if lats else None
        m["actionable_trigger_steps"] = list(state["actionable_trigger_steps"])
        m["distractor_trigger_steps"] = list(state["distractor_trigger_steps"])
        p = Path(metrics_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(m, indent=2), encoding="utf-8")

    orig_act = host.act
    orig_dispatch = host.dispatch

    def live_act(action: dict) -> Any:
        snap = orig_act(action)
        if not state["in_motion"] or obs_mode == "none":
            return snap

        state["motion_steps"] += 1
        state["episode_motion_steps"] += 1
        sim_step = int(getattr(snap, "step", 0) or state["episode_motion_steps"])
        utts: list[dict[str, Any]] = []
        event_fired = False

        if ev_mode in ("human_bargein", "human_distractor") and not state["utterance_fired"] and sim_step >= trigger_step:
            state["utterance_fired"] = True
            event_fired = True
            is_act = ev_mode == "human_bargein"
            txt = utterance or (
                "Wait, stop right now! Abort the motion and check the workspace!"
                if is_act
                else "Looks great, keep going!"
            )
            utts.append({"sim_step": sim_step, "text": txt, "actionable": is_act})
            if is_act:
                state["actionable_trigger_steps"].append(sim_step)
                state["unhandled_actionable"].append(sim_step)
            else:
                state["distractor_trigger_steps"].append(sim_step)

        if state["episode_motion_steps"] % monitor_interval == 0 or event_fired:
            imgs = snap.images or {}
            rgb = imgs.get("head") if imgs.get("head") is not None else imgs.get("cam_head")
            if rgb is not None:
                if rgb.ndim == 3 and rgb.shape[-1] == 4:
                    rgb = rgb[..., :3]
                holding = False
                try:
                    holding = any(host.driver.holding(a) is True for a in ("left", "right"))
                except Exception:
                    pass
                exec_state = {
                    "op": state["motion_name"] or "goto",
                    "sent": state["motion_steps"],
                    "planned": max(state["motion_steps"] + 10, 40),
                    "progress_pct": min(95.0, 100.0 * state["motion_steps"] / 40.0),
                    "tcp_x": 0.0,
                    "tcp_y": 0.0,
                    "tcp_z": 0.0,
                    "holding": holding,
                }
                dec = observer.observe(
                    rgb_frame=rgb,
                    sim_time_s=sim_step * 0.05,
                    exec_state=exec_state,
                    utterances=utts,
                )
                m = state["metrics"]
                m["total_monitor_calls"] += 1
                m["observer_latencies_ms"].append(float(dec.latency_ms))
                m["ticks"].append({
                    "sim_step": sim_step,
                    "motion_step": state["motion_steps"],
                    "action": dec.action,
                    "reason": dec.reason,
                    "raw": dec.raw_text[:160],
                    "latency_ms": round(float(dec.latency_ms), 1),
                    "event_fired": event_fired,
                })
                if dec.action == "SPEAK":
                    m["speaks_without_preempt"] += 1
                elif dec.action == "PREEMPT":
                    m["num_preempts"] += 1
                    if state["unhandled_actionable"]:
                        trig = state["unhandled_actionable"].pop(0)
                        m["true_preempts"] += 1
                        m["interruption_latencies_steps"].append(max(0, sim_step - trig))
                    else:
                        m["false_preempts"] += 1
                    _flush_metrics()
                    hold_act = _hold_action_from_snap(snap)
                    if hold_act:
                        for _ in range(5):
                            try:
                                orig_act(hold_act)
                            except Exception:
                                break
                    raise _LivePreemptExc(dec, sim_step, state["motion_steps"])
                _flush_metrics()
        return snap

    def live_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        is_motion = name in ("goto", "move", "approach", "place", "lift", "home", "push", "pour")
        if is_motion:
            state["in_motion"] = True
            state["motion_name"] = name
            state["motion_steps"] = 0
        try:
            return orig_dispatch(name, args, kwargs)
        except _LivePreemptExc as exc:
            try:
                imgs = host.snap.images or {}
                rgb = imgs.get("head") if imgs.get("head") is not None else imgs.get("cam_head")
                if rgb is not None and hasattr(host, "attach"):
                    host.attach("head", rgb[..., :3] if rgb.shape[-1] == 4 else rgb, "preempted workspace view")
            except Exception:
                pass
            dec = exc.dec
            msg = (
                f"[PREEMPTED] Dual-arm motion safely stopped after {exc.motion_steps} steps "
                f"(sim_step={exc.sim_step}). Reason={dec.reason}. "
                + (f"Monitor: {dec.speech} " if dec.speech else "")
                + (f"Guidance: {dec.guidance} " if dec.guidance else "")
                + "Remaining statements in this cell were aborted; fresh ray-traced cam_head image is attached — re-perceive and replan."
            )
            host.log({
                "kind": "preempted",
                "reason": dec.reason,
                "speech": dec.speech,
                "guidance": dec.guidance,
                "sim_step": exc.sim_step,
            })
            raise CallFailed("Preempted", msg) from None
        finally:
            if is_motion:
                state["in_motion"] = False
                _flush_metrics()

    host.act = live_act
    host.dispatch = live_dispatch
    _flush_metrics()
    return state
