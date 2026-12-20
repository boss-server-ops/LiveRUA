"""Zero-shot RoboDojo physical object-displacement (12 cm shift) evaluation harness.

Evaluates a frozen ``LiveObserver`` on paired clean vs. mid-execution 12 cm shifted
head-camera streams recorded from RoboDojo dual-arm trajectories, reporting:
  - ``shift_recall``: fraction of shifted episodes triggering ``PREEMPT`` at or after shift onset
  - ``clean_fpr``: false-preemption rate over all pre-shift and clean-episode monitor ticks
  - ``latency_p50_ms`` / ``latency_mean_ms``: monitor call latency statistics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from liverua.benches.robodojo.eval_stream import read_video_frames
from liverua.observer import LiveObserver


def eval_shift_episode(
    frames: list[np.ndarray],
    observer: LiveObserver,
    shift_frame_idx: int | None,
    dt_s: float = 0.5,
) -> dict[str, Any]:
    """Replay one RoboDojo episode (``shift_frame_idx=None`` for clean control)."""
    observer.history.clear()
    observer.step_idx = 0
    total = len(frames)
    clean_ticks = 0
    false_preempts = 0
    detected = False
    latencies: list[float] = []

    for idx, frame in enumerate(frames):
        progress = 100.0 * (idx + 1) / max(total, 1)
        dec = observer.observe(
            rgb_frame=frame,
            sim_time_s=(idx + 1) * dt_s,
            exec_state={
                "op": "goto",
                "sent": idx + 1,
                "planned": total,
                "progress_pct": progress,
                "tcp_x": 0.30,
                "tcp_y": 0.00,
                "tcp_z": 0.25,
                "holding": False,
            },
            utterances=None,
        )
        latencies.append(float(dec.latency_ms))
        is_clean = (shift_frame_idx is None) or (idx < shift_frame_idx)
        if is_clean:
            clean_ticks += 1
            if dec.action == "PREEMPT":
                false_preempts += 1
        elif dec.action == "PREEMPT":
            detected = True
            break

    return {
        "has_shift": shift_frame_idx is not None,
        "detected": detected,
        "clean_ticks": clean_ticks,
        "false_preempts": false_preempts,
        "latencies_ms": latencies,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="RoboDojo 12 cm object-displacement recall & FPR evaluator")
    ap.add_argument("--manifest-json", type=Path, required=True, help="JSON list of {video, shift_frame_idx, task}")
    ap.add_argument("--observer-mode", default="exec_aware")
    ap.add_argument("--api-base", default="http://127.0.0.1:7060/v1")
    ap.add_argument("--model", default="rtrua_lora_v25")
    ap.add_argument("--num-frames", type=int, default=12)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    entries = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    obs = LiveObserver(mode=args.observer_mode, api_base=args.api_base, model=args.model)

    per_ep: list[dict[str, Any]] = []
    total_shifts, total_det = 0, 0
    total_clean, total_fp = 0, 0
    all_lat: list[float] = []

    for item in entries:
        frames = read_video_frames(str(item["video"]), num_frames=args.num_frames)
        if not frames:
            continue
        obs.update_task_text(str(item.get("task", "")), clear_history=True)
        res = eval_shift_episode(frames, obs, item.get("shift_frame_idx"))
        res["task"] = item.get("task", "")
        per_ep.append(res)
        if res["has_shift"]:
            total_shifts += 1
            total_det += int(res["detected"])
        total_clean += res["clean_ticks"]
        total_fp += res["false_preempts"]
        all_lat.extend(res["latencies_ms"])

    summary = {
        "n_episodes": len(per_ep),
        "n_shift_episodes": total_shifts,
        "shift_detected": total_det,
        "shift_recall": (total_det / total_shifts) if total_shifts else 0.0,
        "clean_ticks": total_clean,
        "false_preempts": total_fp,
        "clean_fpr": (total_fp / total_clean) if total_clean else 0.0,
        "latency_p50_ms": float(np.median(all_lat)) if all_lat else 0.0,
        "latency_mean_ms": float(np.mean(all_lat)) if all_lat else 0.0,
        "episodes": per_ep,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
