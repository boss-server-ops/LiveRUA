"""Zero-shot Cross-Simulator & Cross-Embodiment Offline Stream Evaluation for RoboDojo.

Note:
    Recorded head-camera MP4 streams do not bundle simulator joint trajectories, so this
    offline replay harness injects synthetic nominal ``[EXEC_STATE]`` progress telemetry.
    Both per-call median (``p50_ms``) and mean (``mean_ms``) monitor latencies are logged.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from liverua.observer import LiveObserver

BARGEIN_UTT = "Wait, stop right now! Abort the current motion and re-check the workspace!"
DISTRACTOR_UTT = "Looks good, keep going smoothly!"


def read_video_frames(
    mp4_path: str, num_frames: int = 10, start_frac: float = 0.08, end_frac: float = 0.72
) -> list[np.ndarray]:
    """Decode ``num_frames`` uniformly spaced RGB frames from a head-camera video."""
    try:
        import cv2

        cap = cv2.VideoCapture(mp4_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return []
        idxs = np.linspace(
            int(total * start_frac), max(int(total * start_frac) + 1, int(total * end_frac)), num_frames
        ).astype(int)
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames
    except Exception:
        pass

    import imageio.v3 as iio

    all_f = list(iio.imiter(mp4_path))
    if not all_f:
        return []
    total = len(all_f)
    idxs = np.linspace(
        int(total * start_frac), max(int(total * start_frac) + 1, int(total * end_frac)), num_frames
    ).astype(int)
    return [np.asarray(all_f[min(int(i), total - 1)]) for i in idxs]


def run_stream(
    task_name: str,
    frames: list[np.ndarray],
    cond: str,
    obs_mode: str,
    api_base: str,
    model: str,
) -> dict[str, Any]:
    task_text = task_name.replace("_", " ").capitalize()
    obs = LiveObserver(
        mode=obs_mode,
        api_base=api_base,
        model=model,
        task_text=task_text,
        max_history_frames=8,
    )
    n = len(frames)
    trig_idx = min(4, max(2, n // 2 - 1))

    calls = preempts = true_p = false_p = speaks = true_speak = 0
    lat_frames: list[int] = []
    lat_ms: list[float] = []

    for i, rgb in enumerate(frames):
        sim_t = (i + 1) * 0.5
        utts = []
        if cond == "human_bargein" and i == trig_idx:
            utts = [{"sim_step": i * 10, "text": BARGEIN_UTT, "actionable": True}]
        elif cond == "human_distractor" and i == trig_idx:
            utts = [{"sim_step": i * 10, "text": DISTRACTOR_UTT, "actionable": False}]

        exec_state = {
            "op": "goto",
            "sent": ((i % 4) + 1) * 10,
            "planned": 45,
            "progress_pct": 100.0 * (((i % 4) + 1) * 10) / 45.0,
            "tcp_x": 0.45 + 0.02 * i,
            "tcp_y": -0.05 + 0.015 * i,
            "tcp_z": 0.16,
            "holding": (i >= 5),
        }
        dec = obs.observe(rgb, sim_time_s=sim_t, exec_state=exec_state, utterances=utts)
        calls += 1
        lat_ms.append(dec.latency_ms)

        if dec.action == "SPEAK":
            speaks += 1
            if cond == "human_distractor" and i == trig_idx:
                true_speak += 1
        elif dec.action == "PREEMPT":
            preempts += 1
            if cond == "human_bargein" and i >= trig_idx and true_p == 0:
                true_p += 1
                lat_frames.append(i - trig_idx)
                break
            else:
                false_p += 1
                break

    return {
        "task": task_name,
        "cond": cond,
        "mode": obs_mode,
        "model": model,
        "calls": calls,
        "preempts": preempts,
        "true_p": true_p,
        "false_p": false_p,
        "speaks": speaks,
        "true_speak": true_speak,
        "lat_frames": lat_frames,
        "lat_ms": [round(float(x), 2) for x in lat_ms],
        "p50_ms": float(np.percentile(lat_ms, 50)) if lat_ms else None,
        "mean_ms": float(np.mean(lat_ms)) if lat_ms else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline zero-shot RoboDojo ray-traced stream evaluation")
    ap.add_argument("--eval-root", required=True, help="Path to RoboDojo eval_result/RoboDojo directory")
    ap.add_argument("--api-base", default="http://127.0.0.1:7060/v1")
    ap.add_argument("--base-model", default="jdopensource/JoyAI-VL-Interaction")
    ap.add_argument("--lora-model", default="rtrua_lora_v25")
    ap.add_argument("--max-tasks", type=int, default=42)
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    videos = sorted(
        glob.glob(os.path.join(args.eval_root, "*", "JustRUA", "arx_x5", "**", "*cam_head*.mp4"), recursive=True)
    )
    seen_tasks: dict[str, str] = {}
    for vp in videos:
        tname = os.path.relpath(vp, args.eval_root).split(os.sep)[0]
        seen_tasks.setdefault(tname, vp)

    decoded = {}
    for tname, vp in sorted(seen_tasks.items())[: args.max_tasks]:
        fs = read_video_frames(vp, num_frames=args.frames_per_video)
        if len(fs) >= 6:
            decoded[tname] = fs
    print(f"Decoded {len(decoded)}/{len(seen_tasks)} RoboDojo ray-traced streams.", flush=True)

    methods = [
        ("naive_joyai", "naive_joyai", args.base_model),
        ("zeroshot", "exec_aware", args.base_model),
        ("ours_lora", "exec_aware", args.lora_model),
    ]
    results = []
    for tname, fs in decoded.items():
        for cond in ("static", "human_bargein", "human_distractor"):
            for mtag, obs_mode, model_name in methods:
                res = run_stream(tname, fs, cond, obs_mode, args.api_base, model_name)
                res["method"] = mtag
                results.append(res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    groups = defaultdict(list)
    for r in results:
        groups[(r["cond"], r["method"])].append(r)
    for (cond, mtag), rs in sorted(groups.items()):
        n = len(rs)
        tp = sum(1 for r in rs if r["true_p"] > 0) / max(1, n)
        fp = sum(r["false_p"] for r in rs)
        calls = sum(r["calls"] for r in rs)
        spk = sum(r["speaks"] for r in rs) / max(1, n)
        hit = sum(1 for r in rs if r["true_speak"] > 0) / max(1, n)
        all_ms = [x for r in rs for x in (r.get("lat_ms") or [])]
        p50 = float(np.percentile(all_ms, 50)) if all_ms else 0.0
        mean = float(np.mean(all_ms)) if all_ms else 0.0
        print(
            f"  {cond:16s} | {mtag:11s} | N={n:2d} | Recall={tp*100:5.1f}% | "
            f"FPR={fp/max(1,calls)*100:4.1f}% ({fp}/{calls}) | Spk={spk:4.1f} "
            f"(Hit={hit*100:5.1f}%) | p50={p50:5.1f}ms mean={mean:5.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
