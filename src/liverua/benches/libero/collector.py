"""Multi-phase, execution-aware training data collector for the LiveRUA Streaming Monitor.

Collects balanced ``(video_clip, execution_state, human_speech, tri_state_action)``
clips directly from zero-LLM closed-loop MuJoCo/LIBERO rollouts for post-training
``JoyAI-VL-Interaction`` (Frozen ViT + Frozen Projector + LoRA):

  * Preempt-free negatives (6/14 slots):
      - ``normal_multiphase_silent`` (x3, includes real ``holding=True`` carry/place)
      - ``normal_reach_silent`` (x1)
      - ``human_distractor_reach`` (x1) & ``human_distractor_carry`` (x1)
  * Actionable positives (8/14 slots):
      - ``sudden_shift`` (x2, uniform randomized timing across 15%..85% reach)
      - ``moving_target`` (x2, delayed start so reference frames precede drift)
      - ``goal_switch_bargein`` (x2, grounded in real secondary scene objects)
      - ``human_bargein_reach`` (x1) & ``human_bargein_carry`` (x1)

Strictly separates seen training tasks (``t0..t7``) from held-out unseen validation
tasks (``t8..t9``) across all four LIBERO suites.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.observer import EXEC_AWARE_SYSTEM_PROMPT, format_tick_prompt

DISTRACTOR_PAIRS: list[tuple[str, str]] = [
    ("Looks good, keep going!", "Thanks! Continuing the motion smoothly."),
    ("Nice job so far.", "Appreciate it, almost there."),
    ("Take your time, no rush.", "Got it, moving carefully."),
    ("That looks pretty smooth.", "Thanks, staying on track."),
    ("Keep it steady.", "Holding steady as planned."),
    ("How is it going?", "Progressing smoothly toward the target."),
    ("Almost got it!", "Yes, continuing the approach."),
    ("Good grip on that.", "Thanks, keeping it steady."),
    ("Looks fine to me.", "Great, proceeding with the task."),
    ("You are doing great.", "Thank you, finishing up now."),
    ("What are you working on?", "Working on the current manipulation step."),
    ("Just checking in, carry on.", "Understood, continuing as planned."),
    ("Looking really steady today.", "Thank you, staying right on trajectory."),
    ("Nice lift, keep carrying it.", "Got it, carrying it smoothly to the target."),
]

DISTRACTOR_UTTERANCES = [u for u, _ in DISTRACTOR_PAIRS]

BARGEIN_REACH_TEMPLATES: list[tuple[str, str, str]] = [
    (
        "Wait, stop right now! Abort the grasp and re-check the table!",
        "Stopping immediately to re-check the table.",
        "Human commanded immediate abort; halt motion and re-perceive workspace.",
    ),
    (
        "Hold on, stop! Don't grab that one, grab the other object instead.",
        "Stopping now, I'll switch to the other object.",
        "Human redirected target object; halt current grasp and re-localize requested target.",
    ),
    (
        "Stop! Something is in the way, pull back.",
        "Stopping right away to stay safe.",
        "Human flagged obstacle/hazard; halt motion and re-check clearance.",
    ),
    (
        "Hey wait, not that bowl—take the one next to it!",
        "Paused, switching to the neighboring bowl.",
        "Human redirected target to adjacent object; re-localize before grasping.",
    ),
    (
        "Actually, never mind that one, stop and reset.",
        "Understood, halting the current move.",
        "Human cancelled current target; stop and re-evaluate goal.",
    ),
    (
        "Whoa, move a bit to the left instead!",
        "Pausing to shift the trajectory to the left.",
        "Human requested online lateral correction to the left; re-plan trajectory.",
    ),
    (
        "Slow down and stop, you're slightly off target.",
        "Stopping now to re-align with the target.",
        "Human noted misalignment; re-perceive target pose before descending.",
    ),
    (
        "Change of plan, grab the mug instead!",
        "Stopping now to switch to the mug.",
        "Human switched goal object to the mug; abort current reach and localize mug.",
    ),
]

BARGEIN_CARRY_TEMPLATES: list[tuple[str, str, str]] = [
    (
        "Wait a second, put it on the other side instead.",
        "Got it, pausing to adjust the placement target.",
        "Human changed placement destination; hold object safely and re-plan placement pose.",
    ),
    (
        "Hold on, don't put it there! Place it on the plate instead.",
        "Stopping right away, I'll move it to the plate instead.",
        "Human redirected placement destination to the plate; replan placement pose.",
    ),
    (
        "Stop! Don't drop it yet, wait a moment.",
        "Holding steady and pausing placement.",
        "Human commanded pause during carrying; hold current pose and await confirmation.",
    ),
    (
        "Actually, set it down closer to the front.",
        "Understood, pausing to place it closer to the front.",
        "Human updated placement location toward the front; replan carry trajectory.",
    ),
    (
        "Wait, move a little to the right before setting it down.",
        "Pausing to shift placement slightly to the right.",
        "Human requested lateral placement adjustment to the right; replan placement.",
    ),
]

BARGEIN_UTTERANCES = [u for u, _, _ in BARGEIN_REACH_TEMPLATES]

SCENARIO_CYCLE = [
    "normal_multiphase_silent",
    "normal_multiphase_silent",
    "normal_multiphase_silent",
    "normal_reach_silent",
    "human_distractor_reach",
    "human_distractor_carry",
    "sudden_shift",
    "sudden_shift",
    "moving_target",
    "moving_target",
    "goal_switch_bargein",
    "goal_switch_bargein",
    "human_bargein_reach",
    "human_bargein_carry",
]


@dataclass
class ClipSpec:
    """Metadata for a single collected Streaming Monitor training clip."""

    clip_id: str
    task_name: str
    category: str
    split: str  # "train" (t0..t7) | "val" (t8..t9)
    image_relpaths: list[str]
    messages: list[dict[str, str]]
    holding: bool = False


def clean_obj_label(obj_name: str | None) -> str:
    """Turn a MuJoCo object identifier like ``akita_black_bowl_1`` into ``akita black bowl``."""
    if not obj_name:
        return "target object"
    parts = [p for p in obj_name.split("_") if not p.isdigit()]
    return " ".join(parts) if parts else obj_name


def randomize_image(rgb: np.ndarray, rng: random.Random, apply_dr: bool = True) -> bytes:
    """Resize RGB array to <=384 px with mild photometric domain randomization."""
    img = Image.fromarray(rgb)
    if max(img.size) > 384:
        img.thumbnail((384, 384), Image.Resampling.BILINEAR)
    if apply_dr:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.88, 1.15))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.85, 1.15))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def build_sharegpt_sample(
    task_goal: str,
    image_relpaths: list[str],
    tick_states: list[dict[str, Any]],
    assistant_targets: list[str],
) -> dict[str, Any]:
    """Build a multi-turn ShareGPT sample aligned with JoyAI-VL-Interaction."""
    assert len(image_relpaths) == len(tick_states) == len(assistant_targets)
    conversations: list[dict[str, str]] = [
        {"from": "system", "value": EXEC_AWARE_SYSTEM_PROMPT}
    ]
    for st, target in zip(tick_states, assistant_targets):
        prompt = format_tick_prompt(
            task_goal=task_goal,
            phase=st.get("phase", "moving"),
            holding=bool(st.get("holding", False)),
            progress_pct=float(st.get("progress_pct", 50.0)),
            human_text=st.get("human_text", ""),
        )
        conversations.append({"from": "human", "value": f"<image>\n{prompt}"})
        conversations.append({"from": "gpt", "value": target})
    return {"conversations": conversations, "images": list(image_relpaths)}


def format_silent_target() -> str:
    return "</silence>"


def format_speak_target(reply: str) -> str:
    return f"</response> {reply}"


def format_preempt_target(ack: str, reason: str, guidance: str) -> str:
    return f"</response> {ack} </delegation> [PREEMPT:{reason}] {guidance}"


def split_for_task(task_name: str) -> str:
    """Strict unseen-task split: t0..t7 -> train, t8..t9 -> val."""
    if task_name.endswith(("_t8", "_t9")):
        return "val"
    return "train"


def export_dataset(samples: list[ClipSpec], out_dir: Path) -> dict[str, Any]:
    """Write train/val ShareGPT JSON files and dataset_info.json for LlamaFactory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = []
    val_rows = []
    cat_counts: dict[str, int] = {}

    for s in samples:
        cat_counts[s.category] = cat_counts.get(s.category, 0) + 1
        row = {"conversations": s.messages, "images": s.image_relpaths}
        if s.split == "val":
            val_rows.append(row)
        else:
            train_rows.append(row)

    (out_dir / "train.json").write_text(json.dumps(train_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val.json").write_text(json.dumps(val_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    ds_info = {
        "liverua_train": {
            "file_name": "train.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
        },
        "liverua_val": {
            "file_name": "val.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
        },
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(ds_info, indent=2), encoding="utf-8")
    manifest = {
        "num_train": len(train_rows),
        "num_val": len(val_rows),
        "categories": cat_counts,
        "holding_true": sum(1 for s in samples if s.holding),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _world_to_link0(sim: Any, pt_world: np.ndarray) -> np.ndarray:
    link0 = sim.link0()
    pt_arm = (sim.to_start @ np.r_[pt_world, 1.0])[:3]
    return (np.linalg.inv(link0) @ np.r_[pt_arm, 1.0])[:3]


def _make_pose(base_pose: np.ndarray, xyz: list[float]) -> np.ndarray:
    p = base_pose.copy()
    p[:3, 3] = xyz
    return p


def collect_one_clip_libero(
    sim: Any,
    task: str,
    seed: int,
    scenario: str,
    clip_id: str,
    tar: tarfile.TarFile,
    rng: random.Random,
    monitor_interval: int = 10,
    apply_dr: bool = True,
) -> dict[str, Any] | None:
    """Collect one multi-phase streaming clip directly from a live MuJoCo/LIBERO simulator."""
    from rua_harness.benches import arm as A
    from rua_harness.benches.libero import control

    facts = sim.reset(seed)
    instr = str(facts.get("instruction", ""))
    robot = control.Robot(sim)

    objs = getattr(sim.rs, "objects_dict", {}) or {}
    movable = []
    for k, obj in objs.items():
        joints = getattr(obj, "joints", None) or []
        if not joints:
            continue
        try:
            adr = sim.rs.sim.model.get_joint_qpos_addr(joints[0])
            if isinstance(adr, (tuple, list)) and (adr[1] - adr[0]) == 7:
                movable.append(k)
        except Exception:
            continue
    if not movable:
        return None

    target_obj = rng.choice(movable)
    obj_label = clean_obj_label(target_obj)
    jname = objs[target_obj].joints[0]
    qpos_adr = int(sim.rs.sim.model.get_joint_qpos_addr(jname)[0])
    obj_world = sim.rs.sim.data.qpos[qpos_adr : qpos_adr + 3].copy()

    _, start_site = robot.site_now()
    obj_l0 = _world_to_link0(sim, obj_world)

    rim_off = 0.036 if any(w in target_obj.lower() for w in ("bowl", "ramekin", "mug", "cup", "basket")) else 0.0
    gx = float(obj_l0[0])
    gy = float(obj_l0[1]) + rim_off
    hover_z = max(0.14, float(obj_l0[2]) + rng.uniform(0.11, 0.16))
    grasp_z = max(0.016, float(obj_l0[2]) + rng.uniform(0.002, 0.015))
    wp_hover = _make_pose(start_site, [gx, gy, hover_z])
    wp_grasp = _make_pose(start_site, [gx, gy, grasp_z])
    wp_lift = _make_pose(start_site, [gx, gy, max(0.18, hover_z + 0.04)])

    c_ang = rng.uniform(0, 2 * np.pi)
    c_dist = rng.uniform(0.12, 0.24)
    dst_x = float(np.clip(obj_l0[0] + c_dist * np.cos(c_ang), 0.38, 0.76))
    dst_y = float(np.clip(obj_l0[1] + c_dist * np.sin(c_ang), -0.28, 0.28))
    wp_carry = _make_pose(start_site, [dst_x, dst_y, max(0.16, hover_z + 0.02)])
    wp_place = _make_pose(start_site, [dst_x, dst_y, max(0.045, grasp_z + 0.025)])
    wp_retract = _make_pose(start_site, [dst_x, dst_y, max(0.18, hover_z + 0.04)])

    if scenario == "normal_reach_silent":
        plan = [("goto", wp_hover, "approach"), ("wait", rng.randint(2, 6), "pause"), ("goto", wp_grasp, "descend")]
    elif scenario in ("sudden_shift", "moving_target", "human_bargein_reach", "goal_switch_bargein"):
        plan = [
            ("goto", wp_hover, "approach"),
            ("wait", rng.randint(1, 5), "pause"),
            ("goto", wp_grasp, "descend"),
            ("wait", 2, "pause"),
            ("goto", wp_lift, "replan_move"),
        ]
    else:
        plan = [
            ("goto", wp_hover, "approach"),
            ("wait", rng.randint(1, 5), "pause"),
            ("goto", wp_grasp, "descend"),
            ("grip", 0.0, "grasp"),
            ("goto", wp_lift, "lift"),
            ("wait", rng.randint(1, 4), "pause"),
            ("goto", wp_carry, "carry"),
            ("goto", wp_place, "place"),
            ("grip", 1.0, "release"),
            ("goto", wp_retract, "retract"),
        ]

    est_p1 = len(A.hand_path(start_site, wp_hover, robot.elbow.room))
    est_p2 = len(A.hand_path(wp_hover, wp_grasp, robot.elbow.room))
    est_reach = max(25, est_p1 + est_p2)

    utterance, ack_reply, bargein_guid = "", "", ""
    post_preempt_budget = rng.randint(2, 3) if (scenario != "moving_target" and rng.random() < 0.35) else 0

    if scenario in ("normal_multiphase_silent", "normal_reach_silent"):
        spec = DynamicEventSpec(mode="static", seed=seed, target_obj=target_obj)
    elif scenario == "human_distractor_reach":
        utterance, ack_reply = rng.choice(DISTRACTOR_PAIRS)
        trig = rng.randint(max(8, int(0.20 * est_reach)), max(14, int(0.85 * est_reach)))
        spec = DynamicEventSpec(mode="human_distractor", seed=seed, target_obj=target_obj, trigger_step=trig, utterance=utterance)
    elif scenario == "human_distractor_carry":
        utterance, ack_reply = rng.choice(DISTRACTOR_PAIRS)
        trig = rng.randint(est_reach + 20, est_reach + 65)
        spec = DynamicEventSpec(mode="human_distractor", seed=seed, target_obj=target_obj, trigger_step=trig, utterance=utterance)
    elif scenario == "human_bargein_reach":
        utterance, ack_reply, bargein_guid = rng.choice(BARGEIN_REACH_TEMPLATES)
        trig = rng.randint(max(8, int(0.20 * est_reach)), max(14, int(0.85 * est_reach)))
        spec = DynamicEventSpec(mode="human_bargein", seed=seed, target_obj=target_obj, trigger_step=trig, utterance=utterance, actionable=True)
    elif scenario == "human_bargein_carry":
        utterance, ack_reply, bargein_guid = rng.choice(BARGEIN_CARRY_TEMPLATES)
        trig = rng.randint(est_reach + 18, est_reach + 65)
        spec = DynamicEventSpec(mode="human_bargein", seed=seed, target_obj=target_obj, trigger_step=trig, utterance=utterance, actionable=True)
    elif scenario == "sudden_shift":
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0.08, 0.16)
        dx, dy = float(dist * np.cos(ang)), float(dist * np.sin(ang))
        trig = rng.randint(max(8, int(0.15 * est_reach)), max(14, int(0.85 * est_reach)))
        spec = DynamicEventSpec(mode="sudden_shift", seed=seed, target_obj=target_obj, trigger_step=trig, shift_xy=(dx, dy))
    elif scenario == "goal_switch_bargein":
        other_objs = [m for m in movable if m != target_obj]
        alt_obj = rng.choice(other_objs) if other_objs else target_obj
        alt_label = clean_obj_label(alt_obj)
        dst_label = "basket" if "basket" in instr.lower() else ("plate" if "plate" in instr.lower() else "the target destination")
        gs_choices = [
            (
                f"Wait, stop! Don't pick the {obj_label}—pick the {alt_label} and place it on the {dst_label} instead!",
                f"Stopping now, switching to the {alt_label}.",
                f"Human switched goal: abort the {obj_label}; instead pick the {alt_label} and place it on the {dst_label}.",
            ),
            (
                f"Hold on, change of plan! Leave the {obj_label} alone and grab the {alt_label} instead.",
                f"Got it, stopping to grab the {alt_label} instead.",
                f"Human redirected goal object: stop reaching for {obj_label} and pick the {alt_label} instead.",
            ),
            (
                f"Actually, stop right there—pick up the {alt_label} and put it in the {dst_label} instead!",
                f"Understood, halting to switch to the {alt_label}.",
                f"Human switched target to {alt_label}: abort current grasp, localize {alt_label}, and place it in the {dst_label}.",
            ),
        ]
        utterance, ack_reply, bargein_guid = rng.choice(gs_choices)
        trig = rng.randint(max(12, int(0.22 * est_reach)), max(18, int(0.85 * est_reach)))
        spec = DynamicEventSpec(mode="human_bargein", seed=seed, target_obj=target_obj, trigger_step=trig, utterance=utterance, actionable=True)
    elif scenario == "moving_target":
        spd = rng.uniform(0.055, 0.095)
        ax = rng.choice([0, 1])
        start_s = rng.randint(12, max(16, min(32, int(0.45 * est_reach))))
        spec = DynamicEventSpec(mode="moving_target", seed=seed, target_obj=target_obj, speed=spd, amplitude=0.15, axis=ax, mean_reversal_s=12.0, start_step=start_s)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    mgr = DynamicEventManager(sim, spec)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": EXEC_AWARE_SYSTEM_PROMPT + f"\n\nCurrent task goal: {instr}"}
    ]
    image_relpaths: list[str] = []
    preempt_fired = False
    post_preempt_ticks = 0
    saw_holding_true = False
    label_counts = {"silent": 0, "speak": 0, "preempt": 0}
    max_frames_per_clip = 16

    alive = not sim.over
    for kind, arg, _phase in plan:
        if not alive or len(image_relpaths) >= max_frames_per_clip:
            break
        if preempt_fired and post_preempt_ticks >= post_preempt_budget:
            break
        if kind == "grip":
            robot.grip(float(arg))
            alive = not sim.over
            continue
        if kind == "wait":
            robot.wait(int(arg))
            alive = not sim.over
            continue

        _, cur_site = robot.site_now()
        path = A.hand_path(cur_site, arg, robot.elbow.room)
        if not path:
            continue
        planned = len(path)
        robot.integral[:] = 0.0

        for i, pose in enumerate(path):
            if not alive or len(image_relpaths) >= max_frames_per_clip:
                break
            before = path[i - 1] if i > 0 else cur_site
            after = path[i + 1] if i + 1 < planned else pose
            alive = robot.step(robot.arm_command(before, pose, after))
            sent = i + 1

            tcp_world = sim.data.site_xpos[sim.site_id].copy()
            fired = mgr.on_control_step(sim.steps, tcp_world=tcp_world)

            is_tick = (sent % monitor_interval == 0 or len(fired) > 0) and (sent < planned or len(fired) > 0)
            if not is_tick:
                continue

            obs_pack = sim.observe(["agentview"], robot_mask=False)
            jpg = randomize_image(obs_pack["images"]["agentview"], rng, apply_dr=apply_dr)
            frame_rel = f"frames/{clip_id}_f{len(image_relpaths):02d}.jpg"
            ti = tarfile.TarInfo(name=frame_rel)
            ti.size = len(jpg)
            tar.addfile(ti, io.BytesIO(jpg))
            image_relpaths.append(frame_rel)

            tcp = sim.tcp()
            sim_t = sim.steps * A.DT
            holding = bool(robot.grip_goal > 0.0 and sim.finger_width() > 0.004)
            if holding:
                saw_holding_true = True

            utts = mgr.pop_utterances()
            user_lines = [
                f"<{sim_t:.1f} seconds>",
                (
                    f"[EXEC_STATE] op=goto progress={100.0 * sent / max(1, planned):.0f}% "
                    f"step={sent}/{planned} tcp=({tcp[0, 3]:.3f},{tcp[1, 3]:.3f},{tcp[2, 3]:.3f}) "
                    f"holding={holding}"
                ),
            ]
            for u in utts:
                user_lines.append(f"[HUMAN] {u['text']}")
            messages.append({"role": "user", "content": "\n".join(user_lines) + "\n<image>"})

            gt_action = "</silence>"
            if scenario in ("human_distractor_reach", "human_distractor_carry") and utts:
                gt_action = format_speak_target(ack_reply)
                label_counts["speak"] += 1
            elif scenario in ("human_bargein_reach", "human_bargein_carry", "goal_switch_bargein") and utts and not preempt_fired:
                gt_action = format_preempt_target(ack_reply, "human_redirect", bargein_guid)
                preempt_fired = True
                label_counts["preempt"] += 1
            elif scenario == "sudden_shift" and any(e.event_type == "sudden_shift" for e in fired) and not preempt_fired:
                disp_cm = mgr.target_displacement_since_last() * 100.0
                gt_action = format_preempt_target(
                    f"The {obj_label} just moved, pausing to re-localize.",
                    "object_moved",
                    f"Target {obj_label} shifted by ~{disp_cm:.0f} cm; re-perceive workspace and replan grasp.",
                )
                preempt_fired = True
                mgr.mark_observed()
                label_counts["preempt"] += 1
            elif scenario == "moving_target" and not preempt_fired:
                disp_m = 0.0 if (holding or mgr._is_grasped()) else mgr.target_displacement_since_last()
                if disp_m >= 0.038 and len(image_relpaths) >= 3:
                    gt_action = format_preempt_target(
                        f"The {obj_label} is drifting away, pausing to re-track.",
                        "object_moved",
                        f"Target {obj_label} drifted by ~{disp_m * 100:.0f} cm; re-localize before grasping.",
                    )
                    preempt_fired = True
                    mgr.mark_observed()
                    label_counts["preempt"] += 1
                else:
                    label_counts["silent"] += 1
            else:
                label_counts["silent"] += 1
                if preempt_fired:
                    post_preempt_ticks += 1

            messages.append({"role": "assistant", "content": gt_action})
            if preempt_fired and label_counts["preempt"] == 1 and gt_action != "</silence>":
                if post_preempt_budget == 0:
                    break
                robot.wait(5)
                break
            if preempt_fired and post_preempt_ticks >= post_preempt_budget:
                break

    if scenario in ("sudden_shift", "moving_target", "human_bargein_reach", "human_bargein_carry", "goal_switch_bargein") and not preempt_fired:
        return None
    if scenario in ("human_distractor_reach", "human_distractor_carry") and label_counts["speak"] == 0:
        return None
    if len(image_relpaths) < 3:
        return None

    return {
        "id": clip_id,
        "task": task,
        "seed": seed,
        "scenario": scenario,
        "target_obj": target_obj,
        "saw_holding_true": saw_holding_true,
        "label_counts": label_counts,
        "messages": messages,
        "images": image_relpaths,
    }


def _positive_hz(value: str) -> float:
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("monitor rate must be finite and positive")
    return rate


def _parse_hz_choices(value: str) -> list[float]:
    return [_positive_hz(rate) for rate in value.split(",")]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LiveRUA Streaming Monitor multi-phase dataset collector")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--clips-per-task", type=int, default=70)
    rates = p.add_mutually_exclusive_group()
    rates.add_argument("--hz", type=_positive_hz, default=2.0, help="Monitor frequency in Hz (default: 2)")
    rates.add_argument("--hz-choices", type=_parse_hz_choices, help="Sample one rate per clip, e.g. 1,2,4")
    p.add_argument("--max-tasks", type=int, default=0, help="If >0, limit task count for smoke tests")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=102)
    p.add_argument("--dry-run", action="store_true", help="Emit a tiny synthetic schema check dataset without MuJoCo")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed + args.shard_id * 1009)

    if args.dry_run:
        sample = build_sharegpt_sample(
            task_goal="pick up the black bowl and place it on the plate",
            image_relpaths=["frames/demo_0.jpg", "frames/demo_1.jpg", "frames/demo_2.jpg"],
            tick_states=[
                {"phase": "moving", "holding": False, "progress_pct": 25.0, "human_text": ""},
                {"phase": "moving", "holding": False, "progress_pct": 50.0, "human_text": rng.choice(DISTRACTOR_UTTERANCES)},
                {"phase": "moving", "holding": False, "progress_pct": 75.0, "human_text": rng.choice(BARGEIN_UTTERANCES)},
            ],
            assistant_targets=[
                format_silent_target(),
                format_speak_target("Thanks, continuing the grasp."),
                format_preempt_target(
                    "Stopping right away.",
                    "human_redirect",
                    "Human requested an immediate pause; re-perceive workspace before acting.",
                ),
            ],
        )
        manifest = export_dataset(
            [
                ClipSpec(
                    clip_id="dry_run_0",
                    task_name="libero_spatial_t0",
                    category="dry_run",
                    split="train",
                    image_relpaths=sample["images"],
                    messages=sample["conversations"],
                )
            ],
            args.out_dir,
        )
        print("Dry-run dataset exported:", json.dumps(manifest))
        return 0

    from rua_harness.benches.libero import sim as S

    indices = list(range(0, 8)) if args.split == "train" else [8, 9]
    all_tasks = [f"{s}_t{i}" for s in args.suites for i in indices]
    my_tasks = [t for idx, t in enumerate(all_tasks) if idx % args.num_shards == args.shard_id]
    if args.max_tasks > 0:
        my_tasks = my_tasks[: args.max_tasks]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = args.out_dir / f"{args.split}_shard{args.shard_id:02d}_frames.tar"
    jsonl_path = args.out_dir / f"{args.split}_shard{args.shard_id:02d}.jsonl"

    t0 = time.time()
    kept, holding_clips = 0, 0
    counts = {s: 0 for s in set(SCENARIO_CYCLE)}

    with tarfile.open(tar_path, "w") as tar, open(jsonl_path, "w", encoding="utf-8") as fout:
        for task in my_tasks:
            sim = S.LiberoSim(task, size=256)
            try:
                for k in range(args.clips_per_task):
                    scen = SCENARIO_CYCLE[k % len(SCENARIO_CYCLE)]
                    ep_seed = (k * 11 + args.shard_id) % 50
                    clip_id = f"v25_{args.split}_s{args.shard_id:02d}_{task}_k{k:03d}_{scen}"
                    rate = rng.choice(args.hz_choices) if args.hz_choices else args.hz
                    rec = collect_one_clip_libero(
                        sim, task, ep_seed, scen, clip_id, tar, rng,
                        monitor_interval=max(1, round(20.0 / rate)),
                        apply_dr=(args.split == "train"),
                    )
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        kept += 1
                        counts[scen] += 1
                        if rec.get("saw_holding_true"):
                            holding_clips += 1
            finally:
                sim.close()
            print(
                f"[shard {args.shard_id}] finished {task} | kept={kept} holding_clips={holding_clips} "
                f"elapsed={time.time() - t0:.1f}s counts={counts}",
                flush=True,
            )

    print(
        f"[shard {args.shard_id}] DONE split={args.split} kept={kept} holding_clips={holding_clips} "
        f"tar={tar_path} ({tar_path.stat().st_size / 1048576:.1f} MiB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
