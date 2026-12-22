"""Non-destructive interruptible execution hook for turn-based RUA motion primitives.

Wraps an Arm controller's 20 Hz ``follow()`` loop to:
  1. Advance deterministic dynamic events every control step.
  2. Poll ``LiveObserver`` periodically (default 2 Hz = every 10 steps) or on event ticks.
  3. On ``PREEMPT``, safely brake and hold the current end-effector pose (5-step soft settle),
     then return ``preempted=True`` with semantic guidance so the host unwinds remaining stale
     statements in the Python cell via ``CallFailed("Preempted", ...)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from liverua.events import DynamicEventManager
from liverua.observer import LiveObserver, ObserverDecision


@dataclass
class InterruptMetrics:
    """Episode-level telemetry for continuous perception and preemption evaluation."""

    mode: str
    event_mode: str
    total_monitor_calls: int = 0
    num_preempts: int = 0
    true_preempts: int = 0
    false_preempts: int = 0
    speaks_without_preempt: int = 0
    interruption_latencies_steps: list[int] = field(default_factory=list)
    observer_latencies_ms: list[float] = field(default_factory=list)
    preempt_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        obs_ms = self.observer_latencies_ms
        return {
            "observer_mode": self.mode,
            "event_mode": self.event_mode,
            "total_monitor_calls": self.total_monitor_calls,
            "num_preempts": self.num_preempts,
            "true_preempts": self.true_preempts,
            "false_preempts": self.false_preempts,
            "false_preemption_rate": self.false_preempts / max(1, self.total_monitor_calls),
            "speaks_without_preempt": self.speaks_without_preempt,
            "interruption_latencies_steps": list(self.interruption_latencies_steps),
            "mean_interruption_latency_steps": (
                float(np.mean(self.interruption_latencies_steps))
                if self.interruption_latencies_steps
                else None
            ),
            "mean_interruption_latency_s": (
                float(np.mean(self.interruption_latencies_steps)) * 0.05
                if self.interruption_latencies_steps
                else None
            ),
            "observer_latency_ms_p50": float(np.percentile(obs_ms, 50)) if obs_ms else None,
            "observer_latency_ms_p90": float(np.percentile(obs_ms, 90)) if obs_ms else None,
            "preempt_log": self.preempt_log,
        }


def install_interruptible_arm(
    arm: Any,
    event_mgr: DynamicEventManager,
    observer: LiveObserver,
    monitor_interval: int = 10,
    metrics: InterruptMetrics | None = None,
) -> InterruptMetrics:
    """Wrap ``arm.follow`` in-place with continuous perception and safe soft preemption."""
    if metrics is None:
        metrics = InterruptMetrics(mode=observer.mode, event_mode=event_mgr.spec.mode)

    orig_follow = arm.follow
    unhandled_actionable_step: list[int] = []

    def interruptible_follow(path, start, guard=True, strain=True):
        if observer.mode == "none" and event_mgr.spec.mode == "static":
            return orig_follow(path, start, guard=guard, strain=strain)

        from rua_harness.benches import arm as A

        goal_site = path[-1] if path else start
        arm.came_from = arm.sim.arm_joints()
        arm.integral[:] = 0.0
        steps, behind, blocked, alive = 0, 0, False, not arm.sim.over
        stretched, jammed, margin = False, False, arm.elbow.margin(arm.bend())
        preempted, preempt_dec = False, None

        planned = len(path)
        for i, pose in enumerate(path):
            if not alive:
                break
            before = path[i - 1] if i > 0 else start
            after = path[i + 1] if i + 1 < planned else pose
            alive = arm.step(arm.arm_command(before, pose, after))
            steps += 1

            tcp_world = None
            try:
                tcp_world = arm.sim.data.site_xpos[arm.sim.site_id].copy()
            except Exception:
                pass
            fired = event_mgr.on_control_step(arm.sim.steps, tcp_world=tcp_world)
            for ev in fired:
                if ev.actionable:
                    unhandled_actionable_step.append(ev.sim_step)

            if strain and arm.straining():
                jammed = True
                break
            stretched, margin = arm._stretching(margin)
            if guard and stretched:
                break
            stretched = False
            lag_m, lag_r = arm._lag(pose)
            if lag_m > A.VERY_FAR[0] or lag_r > A.VERY_FAR[1] or arm._not_keeping_up(lag_m, lag_r, before, after):
                behind += 1
            else:
                behind = 0
            if behind >= A.BLOCKED_STEPS:
                blocked = True
                break

            if observer.mode != "none" and (steps % monitor_interval == 0 or len(fired) > 0) and steps < planned:
                obs_pack = arm.sim.observe(["agentview"], robot_mask=False)
                rgb = obs_pack["images"]["agentview"]
                tcp = arm.sim.tcp()
                exec_state = {
                    "op": "goto",
                    "sent": steps,
                    "planned": planned,
                    "progress_pct": 100.0 * steps / max(1, planned),
                    "tcp_x": float(tcp[0, 3]),
                    "tcp_y": float(tcp[1, 3]),
                    "tcp_z": float(tcp[2, 3]),
                    "holding": bool(arm.grip_goal > 0.0 and arm.sim.finger_width() > 0.004),
                }
                utts = event_mgr.pop_utterances()

                oracle_sig = None
                if observer.mode == "oracle":
                    act_utt = [u for u in utts if u.get("actionable")]
                    if act_utt:
                        oracle_sig = {
                            "actionable": True,
                            "reason": "human_redirect",
                            "guidance": act_utt[-1].get("text", ""),
                        }
                    elif unhandled_actionable_step and event_mgr.spec.mode in ("sudden_shift", "moving_target"):
                        disp = event_mgr.target_displacement_since_last()
                        obj_lbl = (event_mgr._obj_name or "target object").replace("_", " ")
                        oracle_sig = {
                            "actionable": True,
                            "reason": "object_moved",
                            "guidance": f"Target {obj_lbl} shifted by ~{disp * 100:.0f} cm; re-perceive workspace and replan grasp.",
                        }

                dec: ObserverDecision = observer.observe(
                    rgb_frame=rgb,
                    sim_time_s=arm.sim.steps * A.DT,
                    exec_state=exec_state,
                    utterances=utts,
                    oracle_signal=oracle_sig,
                )
                metrics.total_monitor_calls += 1
                metrics.observer_latencies_ms.append(dec.latency_ms)
                metrics.preempt_log.append(
                    {
                        "kind": "monitor_tick",
                        "sim_step": arm.sim.steps,
                        "sent": steps,
                        "planned": planned,
                        "action": dec.action,
                        "reason": dec.reason,
                        "raw": dec.raw_text[:160],
                        "latency_ms": round(dec.latency_ms, 1),
                    }
                )

                if dec.action == "SPEAK":
                    metrics.speaks_without_preempt += 1
                elif dec.action == "PREEMPT":
                    preempted = True
                    preempt_dec = dec
                    metrics.num_preempts += 1
                    if unhandled_actionable_step:
                        trig = unhandled_actionable_step.pop(0)
                        metrics.true_preempts += 1
                        metrics.interruption_latencies_steps.append(max(0, arm.sim.steps - trig))
                    elif event_mgr.spec.mode == "moving_target" and event_mgr.target_displacement_since_last() >= 0.03:
                        metrics.true_preempts += 1
                    else:
                        metrics.false_preempts += 1

                    event_mgr.mark_observed()
                    observer.apply_preempt_update(dec, event_mode=event_mgr.spec.mode)
                    metrics.preempt_log.append(
                        {
                            "sim_step": arm.sim.steps,
                            "sent": steps,
                            "planned": planned,
                            "reason": dec.reason,
                            "speech": dec.speech,
                            "guidance": dec.guidance,
                            "latency_ms": dec.latency_ms,
                        }
                    )
                    break

        settled, stalled = 0, False
        if preempted:
            _, hold_now = arm.site_now()
            for _ in range(5):
                if not alive or arm.resting():
                    break
                alive = arm.step(arm.arm_command(hold_now, hold_now, hold_now))
                steps += 1
                settled += 1
            arm.integral[:] = 0.0
            _, arm.hold = arm.site_now()
            err_m, err_r = arm._lag(goal_site)
            _, now = arm.site_now()
            return {
                "moved": True,
                "reached": False,
                "blocked": False,
                "stretched": False,
                "jammed": False,
                "preempted": True,
                "preempt_reason": preempt_dec.reason if preempt_dec else "preempt",
                "preempt_speech": preempt_dec.speech if preempt_dec else "",
                "preempt_guidance": preempt_dec.guidance if preempt_dec else "",
                "steps": steps,
                "planned_steps": planned,
                "settled": settled,
                "stalled": False,
                "err_m": float(err_m),
                "err_deg": float(np.degrees(err_r)),
                "pose": now,
                "alive": alive,
            }

        if not blocked and not stretched and not jammed:
            for _ in range(A.SETTLE_STEPS):
                if not alive:
                    break
                lag_m, lag_r = arm._lag(goal_site)
                if lag_m < arm.settle_tol[0] and lag_r < arm.settle_tol[1] and (not arm.settle_rest or arm.resting()):
                    break
                alive = arm.step(arm.arm_command(goal_site, goal_site, goal_site))
                steps += 1
                settled += 1
        gave_way, (back, moved_gw) = 0, (False, 0.0)
        if jammed or stretched:
            gave_way, alive = arm.give_way(None if jammed else arm.came_from)
            back, moved_gw = arm.last_give_way
            steps += gave_way
        err_m, err_r = arm._lag(goal_site)
        reached = not blocked and not stretched and not jammed and err_m < A.ARRIVED[0] and err_r < A.ARRIVED[1]
        _, now = arm.site_now()
        arm.hold = now.copy()
        return {
            "moved": True,
            "reached": bool(reached),
            "blocked": bool(blocked),
            "stretched": bool(stretched),
            "jammed": bool(jammed),
            "preempted": False,
            "steps": steps,
            "planned_steps": planned,
            "settled": settled,
            "stalled": bool(stalled),
            "gave_way": int(gave_way > 0),
            "gave_way_back": bool(back),
            "gave_way_m": float(moved_gw),
            "err_m": float(err_m),
            "err_deg": float(np.degrees(err_r)),
            "pose": now,
            "alive": alive,
        }

    arm.follow = interruptible_follow
    return metrics
