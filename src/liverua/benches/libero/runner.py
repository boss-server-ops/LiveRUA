"""CLI runner for closed-loop LIBERO-Live & verifiable Goal-Switch evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LiveRUA closed-loop evaluation on LIBERO-Live")
    p.add_argument("--task", default="libero_spatial_t0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", default="libero")
    p.add_argument("--python", required=True, help="Path to LIBERO Python executable")
    p.add_argument("--egl", default="0")
    p.add_argument("--out", required=True)
    # Frozen RUA Planner (Fast-RUA) endpoint
    p.add_argument("--api-base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sam3-url", default="")
    p.add_argument("--depth", action="store_true", default=True)
    p.add_argument("--max-turns", type=int, default=25)
    p.add_argument("--budget-s", type=float, default=240.0)
    # Dynamic event config
    p.add_argument(
        "--event-mode",
        default="static",
        choices=["static", "moving_target", "sudden_shift", "human_bargein", "human_distractor"],
    )
    p.add_argument("--target-obj", default=None)
    p.add_argument("--speed", type=float, default=0.08)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--mean-reversal-s", type=float, default=12.0)
    p.add_argument("--trigger-step", type=int, default=35)
    p.add_argument("--trigger-dist-m", type=float, default=None)
    p.add_argument("--shift-dx", type=float, default=0.0)
    p.add_argument("--shift-dy", type=float, default=0.12)
    p.add_argument("--utterance", default="")
    p.add_argument("--alt-obj", default="")
    p.add_argument("--alt-dst", default="")
    # Streaming Monitor (LiveObserver) config
    p.add_argument(
        "--observer-mode",
        default="none",
        choices=["none", "naive_joyai", "exec_aware", "binary_stop", "binary_stop_fwd", "decoupled_vcd", "oracle", "oracle_sem"],
    )
    p.add_argument("--observer-api-base", default="http://127.0.0.1:7060/v1")
    p.add_argument("--observer-model", default="rtrua_lora_v25")
    p.add_argument("--monitor-interval", type=int, default=10)
    return p.parse_args()


def main() -> None:
    from rua_harness.benches import session as _bench_session
    from rua_harness.benches.libero.host import LiberoHost
    from rua_harness.benches.libero.session import LiberoSession
    from rua_harness.kernel.host import CallFailed
    from rua_harness.runtime.episode import Episode, Settings

    _orig_check_module = _bench_session.check_module
    _orig_server_env = _bench_session.server_env

    def _allow_rt_module(module: str) -> str:
        if module == "liverua.benches.libero.server":
            return module
        return _orig_check_module(module)

    def _rt_server_env(env_file=None, egl_device=None):
        env = _orig_server_env(env_file, egl_device)
        src_root = str(Path(__file__).resolve().parents[3])
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_root}:{cur_pp}" if cur_pp else src_root
        for k in (
            "RT_EVENT_SPEC_JSON",
            "RT_OBSERVER_SPEC_JSON",
            "RT_MONITOR_INTERVAL",
            "RT_METRICS_PATH",
            "NO_PROXY",
            "no_proxy",
        ):
            if k in os.environ:
                env[k] = os.environ[k]
        return env

    _bench_session.check_module = _allow_rt_module
    _bench_session.server_env = _rt_server_env

    class InterruptibleLiberoHost(LiberoHost):
        def _goto(
            self,
            xyz=None,
            *,
            by=None,
            pitch=None,
            yaw=None,
            roll=None,
            grip=None,
            speed=None,
            dry_run=False,
        ):
            orig_call = self._call
            captured: dict[str, Any] = {}

            def _wrapped_call(op, **kwargs):
                out = orig_call(op, **kwargs)
                if op == "goto":
                    captured["res"] = out.get("result", {})
                return out

            self._call = _wrapped_call
            try:
                move = super()._goto(
                    xyz=xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, speed=speed, dry_run=dry_run
                )
            finally:
                self._call = orig_call

            res = captured.get("res") or {}
            if res.get("preempted") and not dry_run:
                # The total includes hold steps taken after the path was interrupted.
                sent = int(res.get("steps", 0)) - int(res.get("settled", 0))
                planned = int(res.get("planned_steps", max(1, sent)))
                pct = 100.0 * sent / max(1, planned)
                reason = res.get("preempt_reason", "dynamic_change")
                speech = res.get("preempt_speech", "")
                guidance = res.get("preempt_guidance", "")
                try:
                    self._look("agentview")
                except Exception:
                    pass
                if "human_redirect" in str(reason).lower():
                    tail = (
                        "IMPORTANT: The human has updated the instruction mid-execution. "
                        "Remaining lines in this cell were aborted; follow the updated human instruction above "
                        "from the attached fresh workspace image (do NOT continue the superseded old target)."
                    )
                else:
                    tail = (
                        "Remaining lines in this cell were aborted to prevent stale execution; "
                        "fresh workspace image is attached — re-perceive and replan from current state."
                    )
                msg = (
                    f"[PREEMPTED] Motion stopped safely after {sent}/{planned} steps ({pct:.0f}%). "
                    f"Reason={reason}. "
                    + (f"Monitor/Human: {speech} " if speech else "")
                    + (f"Updated guidance: {guidance} " if guidance else "")
                    + tail
                )
                self.log(
                    {
                        "kind": "preempted",
                        "reason": reason,
                        "sent": sent,
                        "planned": planned,
                        "speech": speech,
                        "guidance": guidance,
                    }
                )
                raise CallFailed("Preempted", msg)
            return move

    class InterruptibleLiberoSession(LiberoSession):
        server_module = "liverua.benches.libero.server"
        host_class = InterruptibleLiberoHost

    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev_spec = {
        "mode": args.event_mode,
        "seed": args.seed,
        "target_obj": args.target_obj,
        "speed": args.speed,
        "start_step": args.start_step,
        "mean_reversal_s": args.mean_reversal_s,
        "trigger_step": args.trigger_step,
        "trigger_dist_m": args.trigger_dist_m,
        "shift_xy": [args.shift_dx, args.shift_dy],
        "utterance": args.utterance,
        "alt_obj": args.alt_obj,
        "alt_dst": args.alt_dst,
    }
    obs_spec = {
        "mode": args.observer_mode,
        "api_base": args.observer_api_base,
        "model": args.observer_model,
    }
    metrics_path = out_dir / f"{args.task}_s{args.seed}_{args.event_mode}_{args.observer_mode}_rt_metrics.json"
    os.environ["RT_EVENT_SPEC_JSON"] = json.dumps(ev_spec)
    os.environ["RT_OBSERVER_SPEC_JSON"] = json.dumps(obs_spec)
    os.environ["RT_MONITOR_INTERVAL"] = str(args.monitor_interval)
    os.environ["RT_METRICS_PATH"] = str(metrics_path)
    os.environ.setdefault("OPENAI_API_KEY", "local-eval")

    cfg = {
        "api": "openai",
        "api_base": args.api_base,
        "model": args.model,
        "sam3_url": args.sam3_url,
        "responses": False,
        "stream": False,
        "reasoning_effort": "",
        "depth": bool(args.depth),
        "max_turns": args.max_turns,
        "budget_s": args.budget_s,
        "images_max": int(os.environ.get("RT_IMAGES_MAX", "20")),
        "images_low": int(os.environ.get("RT_IMAGES_LOW", "14")),
    }
    info = {"task_name": args.task, "eval_seed": args.seed}
    session = InterruptibleLiberoSession(
        info, python=args.python, egl_device=str(args.egl), profile=args.profile
    )
    Episode(session, Settings.from_config(cfg), out_dir).run()
    print("DONE. RT metrics:", metrics_path)


if __name__ == "__main__":
    main()
