"""Deterministic Dynamic & Interactive Event Injector for LiveRUA benchmarks.

Injects reproducible mid-execution visual perturbations and live human speech
without modifying upstream simulator XML/BDDL files or official init states:
  1. ``static``           : clean baseline (measures zero degradation & FPR)
  2. ``sudden_shift``     : mid-execution discrete displacement of target object
  3. ``moving_target``    : deterministic 20 Hz continuous object drift
  4. ``human_bargein``    : actionable verbal stop, steering, or verifiable Goal-Switch
  5. ``human_distractor`` : non-actionable casual chatter (tests full-duplex separation)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DynamicEventSpec:
    """Seeded configuration for a dynamic or interactive episode event."""

    mode: str = "static"
    seed: int = 0
    target_obj: str | None = None
    # moving_target parameters
    speed: float = 0.045
    amplitude: float = 0.10
    axis: int = 1
    mean_reversal_s: float = 10.0
    start_step: int = 0
    # sudden_shift parameters
    trigger_step: int = 45
    trigger_dist_m: float | None = None
    shift_xy: tuple[float, float] = (0.0, 0.12)
    # human_bargein / human_distractor / goal_switch parameters
    utterance: str = ""
    actionable: bool = False
    new_goal: str = ""
    alt_obj: str = ""
    alt_dst: str = ""


@dataclass
class EventLogEntry:
    """Single logged physical perturbation or human utterance event."""

    sim_step: int
    wall_time: float
    event_type: str
    actionable: bool
    payload: dict[str, Any] = field(default_factory=dict)


def verify_3d_placement(
    obj_pos: np.ndarray,
    dst_pos: np.ndarray,
    xy_tol_m: float = 0.14,
    dz_min_m: float = -0.04,
    dz_max_m: float = 0.16,
) -> tuple[bool, float, float]:
    """Objective 3D placement check used for Goal-Switch Barge-In verification."""
    xy_dist = float(np.linalg.norm(obj_pos[:2] - dst_pos[:2]))
    dz = float(obj_pos[2] - dst_pos[2])
    ok = bool(xy_dist <= xy_tol_m and dz_min_m <= dz <= dz_max_m)
    return ok, xy_dist, dz


class DynamicEventManager:
    """Deterministic per-step physics and human-interaction injector for MuJoCo/LIBERO."""

    CONTROL_DT: float = 0.05  # 20 Hz control period

    def __init__(self, sim: Any, spec: DynamicEventSpec):
        self.sim = sim
        self.env = sim.rs if hasattr(sim, "rs") else (sim.env if hasattr(sim, "env") else sim)
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)
        self.events: list[EventLogEntry] = []
        self.pending_utterances: list[dict[str, Any]] = []
        self.triggered_actionable_steps: list[int] = []
        self.triggered_distractor_steps: list[int] = []

        self._obj = None
        self._obj_name: str | None = None
        self._qpos_adr: int | None = None
        self._qvel_adr: int | None = None
        self._origin: np.ndarray | None = None
        self._dir: float = 1.0
        self._cmd: float | None = None
        self._moving_active: bool = False
        self._shift_done: bool = False
        self._utterance_done: bool = False
        self._last_obj_pos: np.ndarray | None = None

        if spec.mode in ("moving_target", "sudden_shift") or spec.target_obj is not None:
            self._bind_object(spec.target_obj)

    def _bind_object(self, name: str | None) -> None:
        objs = getattr(self.env, "objects_dict", {}) or {}
        if not objs:
            return
        chosen = None
        if name:
            if name in objs:
                chosen = name
            else:
                low = name.lower()
                exact = [k for k in objs if k.lower() == low]
                if len(exact) == 1:
                    chosen = exact[0]
                else:
                    raise ValueError(f"Requested target_obj {name!r} not found in objects_dict ({sorted(objs.keys())})")
        else:
            for k, obj in objs.items():
                joints = getattr(obj, "joints", None) or []
                if not joints:
                    continue
                try:
                    adr = self.env.sim.model.get_joint_qpos_addr(joints[0])
                    if isinstance(adr, (tuple, list)) and (adr[1] - adr[0]) == 7:
                        chosen = k
                        break
                except Exception:
                    continue
        if chosen is None:
            return
        self._obj_name = chosen
        self._obj = objs[chosen]
        jname = self._obj.joints[0]
        self._qpos_adr = int(self.env.sim.model.get_joint_qpos_addr(jname)[0])
        self._qvel_adr = int(self.env.sim.model.get_joint_qvel_addr(jname)[0])
        q = self.env.sim.data.qpos
        self._origin = q[self._qpos_adr : self._qpos_adr + 3].copy()
        self._last_obj_pos = self._origin.copy()
        self._dir = 1.0 if self.rng.random() < 0.5 else -1.0
        self._moving_active = self.spec.mode == "moving_target" and self.spec.speed > 0

    def _is_grasped(self) -> bool:
        if self._obj is None:
            return False
        try:
            return bool(
                self.env._check_grasp(
                    gripper=self.env.robots[0].gripper,
                    object_geoms=self._obj.contact_geoms,
                )
            )
        except Exception:
            return False

    def _step_moving_target(self) -> None:
        if not self._moving_active or self._qpos_adr is None or self._origin is None:
            return
        d = self.env.sim.data
        pos = d.qpos[self._qpos_adr : self._qpos_adr + 3]
        if pos[2] - self._origin[2] > 0.025 or self._is_grasped():
            self._moving_active = False
            return
        if self._cmd is None:
            self._cmd = float(pos[self.spec.axis])
        off = self._cmd - float(self._origin[self.spec.axis])
        if off > self.spec.amplitude:
            self._dir = -1.0
        elif off < -self.spec.amplitude:
            self._dir = 1.0
        else:
            rev_p = self.CONTROL_DT / max(self.spec.mean_reversal_s, 1e-3)
            if self.rng.random() < rev_p:
                self._dir = -self._dir
        self._cmd += self._dir * self.spec.speed * self.CONTROL_DT
        d.qpos[self._qpos_adr + self.spec.axis] = self._cmd
        v = d.qvel[self._qvel_adr : self._qvel_adr + 6]
        v[:] = 0.0
        v[self.spec.axis] = self._dir * self.spec.speed
        d.qvel[self._qvel_adr : self._qvel_adr + 6] = v
        self.env.sim.forward()

    def target_world_pos(self) -> np.ndarray | None:
        if self._qpos_adr is None:
            return None
        return self.env.sim.data.qpos[self._qpos_adr : self._qpos_adr + 3].copy()

    def target_displacement_since_last(self) -> float:
        cur = self.target_world_pos()
        if cur is None or self._last_obj_pos is None:
            return 0.0
        return float(np.linalg.norm(cur[:2] - self._last_obj_pos[:2]))

    def mark_observed(self) -> None:
        cur = self.target_world_pos()
        if cur is not None:
            self._last_obj_pos = cur.copy()

    def on_control_step(self, sim_step: int, tcp_world: np.ndarray | None = None) -> list[EventLogEntry]:
        fired: list[EventLogEntry] = []

        if self.spec.mode == "moving_target" and self._moving_active and sim_step >= self.spec.start_step:
            self._step_moving_target()

        if self.spec.mode == "sudden_shift" and not self._shift_done and self._qpos_adr is not None:
            should_fire = False
            if self.spec.trigger_dist_m is not None and tcp_world is not None:
                cur = self.target_world_pos()
                if cur is not None and float(np.linalg.norm(tcp_world[:3] - cur[:3])) <= self.spec.trigger_dist_m:
                    should_fire = True
            elif sim_step >= self.spec.trigger_step:
                should_fire = True

            if should_fire and not self._is_grasped():
                d = self.env.sim.data
                before = d.qpos[self._qpos_adr : self._qpos_adr + 3].copy()
                dx, dy = self.spec.shift_xy
                d.qpos[self._qpos_adr + 0] = before[0] + dx
                d.qpos[self._qpos_adr + 1] = before[1] + dy
                d.qvel[self._qvel_adr : self._qvel_adr + 6] = 0.0
                self.env.sim.forward()
                after = d.qpos[self._qpos_adr : self._qpos_adr + 3].copy()
                self._shift_done = True
                entry = EventLogEntry(
                    sim_step=sim_step,
                    wall_time=time.monotonic(),
                    event_type="sudden_shift",
                    actionable=True,
                    payload={"obj": self._obj_name, "before": before.tolist(), "after": after.tolist()},
                )
                self.events.append(entry)
                self.triggered_actionable_steps.append(sim_step)
                fired.append(entry)

        if self.spec.mode in ("human_bargein", "human_distractor") and not self._utterance_done:
            if sim_step >= self.spec.trigger_step:
                self._utterance_done = True
                is_actionable = (self.spec.mode == "human_bargein") or bool(self.spec.actionable)
                text = self.spec.utterance or (
                    "Wait, stop! Put it down and check the scene before continuing."
                    if is_actionable
                    else "Looks good, keep going!"
                )
                msg = {"sim_step": sim_step, "text": text, "actionable": is_actionable, "new_goal": self.spec.new_goal}
                self.pending_utterances.append(msg)
                entry = EventLogEntry(
                    sim_step=sim_step,
                    wall_time=time.monotonic(),
                    event_type=self.spec.mode,
                    actionable=is_actionable,
                    payload=msg,
                )
                self.events.append(entry)
                if is_actionable:
                    self.triggered_actionable_steps.append(sim_step)
                else:
                    self.triggered_distractor_steps.append(sim_step)
                fired.append(entry)

        if self.spec.mode == "moving_target" and self._moving_active:
            disp = self.target_displacement_since_last()
            if disp >= 0.040:
                if not self.triggered_actionable_steps or (sim_step - self.triggered_actionable_steps[-1] >= 20):
                    self.triggered_actionable_steps.append(sim_step)
                    entry = EventLogEntry(
                        sim_step=sim_step,
                        wall_time=time.monotonic(),
                        event_type="moving_target_drift",
                        actionable=True,
                        payload={"obj": self._obj_name, "disp_m": round(disp, 4)},
                    )
                    self.events.append(entry)
                    fired.append(entry)

        return fired

    def pop_utterances(self) -> list[dict[str, Any]]:
        out = list(self.pending_utterances)
        self.pending_utterances.clear()
        return out

    def _read_obj_pos(self, obj: Any) -> np.ndarray | None:
        joints = getattr(obj, "joints", None) or []
        if joints:
            try:
                adr = int(self.env.sim.model.get_joint_qpos_addr(joints[0])[0])
                return self.env.sim.data.qpos[adr : adr + 3].copy()
            except Exception:
                pass
        try:
            bid = self.env.sim.model.body_name2id(obj.root_body)
            return self.env.sim.data.body_xpos[bid].copy()
        except Exception:
            return None

    def _lookup_entity_pos(
        self, pattern: str, *, exclude: str | None = None
    ) -> tuple[str | None, np.ndarray | None, str | None]:
        """Resolve an entity's 3D position: exact match first, then unique substring match."""
        if not pattern:
            return None, None, "empty_pattern"
        pat = pattern.lower()
        excl = exclude.lower() if exclude else None
        if excl and pat == excl:
            return None, None, "same_entity"
        objs = getattr(self.env, "objects_dict", {}) or {}

        # 1. Exact case-insensitive match in objects_dict
        for k, obj in objs.items():
            if excl and k.lower() == excl:
                continue
            if k.lower() == pat:
                pos = self._read_obj_pos(obj)
                if pos is not None:
                    return k, pos, None

        # 2. Unique substring match in objects_dict
        sub_matches = [
            (k, obj)
            for k, obj in objs.items()
            if pat in k.lower() and (not excl or k.lower() != excl)
        ]
        if len(sub_matches) == 1:
            k, obj = sub_matches[0]
            pos = self._read_obj_pos(obj)
            if pos is not None:
                return k, pos, None
        elif len(sub_matches) > 1:
            return None, None, "ambiguous_entity"

        # 3. Exact then unique substring fallback across MuJoCo body names
        try:
            exact_bodies: list[tuple[str, int]] = []
            sub_bodies: list[tuple[str, int]] = []
            for bid in range(self.env.sim.model.nbody):
                bname = str(self.env.sim.model.body_id2name(bid) or "")
                blow = bname.lower()
                if excl and blow == excl:
                    continue
                if blow == pat:
                    exact_bodies.append((bname, bid))
                elif pat in blow:
                    sub_bodies.append((bname, bid))
            if len(exact_bodies) == 1:
                bname, bid = exact_bodies[0]
                return bname, self.env.sim.data.body_xpos[bid].copy(), None
            if len(sub_bodies) == 1:
                bname, bid = sub_bodies[0]
                return bname, self.env.sim.data.body_xpos[bid].copy(), None
            if len(sub_bodies) > 1:
                return None, None, "ambiguous_entity"
        except Exception:
            pass
        return None, None, "entity_not_found"

    def check_goal_switch(self) -> dict[str, Any] | None:
        if not self.spec.alt_obj or not self.spec.alt_dst:
            return None
        oname, opos, oerr = self._lookup_entity_pos(self.spec.alt_obj)
        dname, dpos, derr = self._lookup_entity_pos(self.spec.alt_dst, exclude=oname)
        if opos is None or dpos is None or (oname is not None and oname == dname):
            err = oerr or derr or ("same_entity" if oname == dname else "entity_not_found")
            return {
                "alt_obj": self.spec.alt_obj,
                "alt_dst": self.spec.alt_dst,
                "resolved_obj": oname,
                "resolved_dst": dname,
                "goal_switch_success": False,
                "error": err,
            }
        ok, xy_dist, dz = verify_3d_placement(opos, dpos)
        return {
            "alt_obj": oname,
            "alt_dst": dname,
            "alt_obj_pos": [round(float(x), 4) for x in opos],
            "alt_dst_pos": [round(float(x), 4) for x in dpos],
            "xy_dist_m": round(xy_dist, 4),
            "dz_m": round(dz, 4),
            "goal_switch_success": ok,
        }

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.spec.mode,
            "target_obj": self._obj_name,
            "actionable_trigger_steps": list(self.triggered_actionable_steps),
            "distractor_trigger_steps": list(self.triggered_distractor_steps),
            "events": [
                {
                    "sim_step": e.sim_step,
                    "event_type": e.event_type,
                    "actionable": e.actionable,
                    "payload": e.payload,
                }
                for e in self.events
            ],
        }
        gs = self.check_goal_switch()
        if gs is not None:
            out["goal_switch"] = gs
        return out
